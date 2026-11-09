"""vllm_mask（pool の device mask・apply・バッチ制限）の検査。torch（CPU）だけを使い、vLLM は入れない。

vLLM 内部の差し込み（`moe_runner._forward_impl` の上書き）は、同じ呼出し形を toy モジュールで再現して検査する。
本物の vLLM へは GPU 環境でのみ差し込む（GPU 未実行のためこの段階では検証していない）。
"""
from __future__ import annotations

import pytest
import torch

from vtrino_vllm.errors import BlockError
from vtrino_vllm.vllm_mask import EXPERTS, LAYERS, PoolKey, PoolMask, apply_pool, check_single_pool


def _pool(seed: int = 0) -> torch.Tensor:
    """各層 10 本以上を満たす決定的な bool pool（層×expert）。"""
    g = torch.Generator().manual_seed(seed)
    scores = torch.rand((LAYERS, EXPERTS), generator=g)
    pool = torch.zeros((LAYERS, EXPERTS), dtype=torch.bool)
    pool.scatter_(1, scores.topk(12, dim=1).indices, True)
    return pool


def test_pool_mask_set_and_apply_sets_outside_pool_to_neg_inf() -> None:
    """pool 外の logit は -inf、pool 内は元の値。"""
    mask = PoolMask("cpu")
    pool = _pool(1)
    mask.set_pool(pool, PoolKey("r1", "prefill"))
    logits = torch.randn((3, EXPERTS), generator=torch.Generator().manual_seed(2))
    out = apply_pool(logits, mask, layer=5)
    assert torch.isneginf(out[:, ~pool[5]]).all()
    assert torch.equal(out[:, pool[5]], logits[:, pool[5]])


def test_topk_after_mask_never_selects_outside_pool() -> None:
    """mask 後の top-10 は pool 外を選ばない（mask 違反0）。"""
    mask = PoolMask("cpu")
    pool = _pool(3)
    mask.set_pool(pool, PoolKey("r1", "decode"))
    for layer in range(LAYERS):
        logits = torch.randn((16, EXPERTS), generator=torch.Generator().manual_seed(layer))
        ids = apply_pool(logits, mask, layer).topk(10, dim=1).indices
        assert pool[layer][ids].all()


def test_set_pool_is_in_place_and_keeps_tensor_address() -> None:
    """pool の更新は in-place（graph が捕まえた tensor のアドレスを変えない）。"""
    mask = PoolMask("cpu")
    address = mask.tensor.data_ptr()
    mask.set_pool(_pool(1), PoolKey("r1", "prefill"))
    assert mask.tensor.data_ptr() == address
    mask.set_pool(_pool(2), PoolKey("r2", "decode"))
    assert mask.tensor.data_ptr() == address
    assert mask.owner == PoolKey("r2", "decode")


def test_set_pool_rejects_wrong_shape_dtype_and_low_k() -> None:
    """形・dtype・層の K（10 本未満）を満たさない pool は BLOCK。"""
    mask = PoolMask("cpu")
    key = PoolKey("r1", "prefill")
    with pytest.raises(BlockError):
        mask.set_pool(torch.zeros((LAYERS, EXPERTS - 1), dtype=torch.bool), key)
    with pytest.raises(BlockError):
        mask.set_pool(torch.zeros((LAYERS, EXPERTS), dtype=torch.float32), key)
    low = _pool(1)
    low[7] = False
    low[7, :9] = True
    with pytest.raises(BlockError, match="K"):
        mask.set_pool(low, key)


def test_apply_blocks_when_no_pool_is_set() -> None:
    """pool 未設定での apply は BLOCK（黙って全許可・全禁止にしない）。"""
    mask = PoolMask("cpu")
    with pytest.raises(BlockError, match="未設定"):
        apply_pool(torch.zeros((1, EXPERTS)), mask, 0)


def test_clear_releases_pool_and_blocks_later_apply() -> None:
    """clear 後は pool が無くなり、以後の apply は BLOCK になる。"""
    mask = PoolMask("cpu")
    mask.set_pool(_pool(1), PoolKey("r1", "prefill"))
    mask.clear()
    assert mask.owner is None
    with pytest.raises(BlockError):
        apply_pool(torch.zeros((1, EXPERTS)), mask, 0)


def test_apply_rejects_bad_shape_and_layer() -> None:
    """logits の shape・層番号の範囲外を拒否する。"""
    mask = PoolMask("cpu")
    mask.set_pool(_pool(1), PoolKey("r1", "prefill"))
    with pytest.raises(BlockError):
        apply_pool(torch.zeros((2, EXPERTS + 1)), mask, 0)
    with pytest.raises(BlockError):
        apply_pool(torch.zeros((2, EXPERTS)), mask, LAYERS)


def test_check_single_pool_allows_one_request_or_identical_pools() -> None:
    """1 request、または同じ pool（同じ key）だけを通す。"""
    assert check_single_pool([]) is None
    key = PoolKey("r1", "decode")
    assert check_single_pool([key]) == key
    assert check_single_pool([key, key, key]) == key


def test_check_single_pool_blocks_mixed_pools() -> None:
    """異なる pool が1 batch に混在したら BLOCK（初回の制限）。"""
    with pytest.raises(BlockError, match="混在"):
        check_single_pool([PoolKey("r1", "prefill"), PoolKey("r2", "prefill")])
    with pytest.raises(BlockError, match="混在"):
        check_single_pool([PoolKey("r1", "prefill"), PoolKey("r1", "decode")])


def test_apply_under_cuda_graph_style_replay_uses_current_values() -> None:
    """graph 相当（同じ tensor を捕まえた関数を再実行）でも、pool 更新後の値を使う。

    実 CUDA graph は CPU では再現できないため、「tensor のアドレス固定＋値の更新」という性質だけを検査する。
    """
    mask = PoolMask("cpu")
    logits = torch.zeros((1, EXPERTS))
    captured = lambda: apply_pool(logits, mask, 0)
    mask.set_pool(_pool(1), PoolKey("r1", "prefill"))
    first = captured().clone()
    mask.set_pool(_pool(2), PoolKey("r2", "decode"))
    second = captured()
    assert not torch.equal(torch.isneginf(first), torch.isneginf(second))
