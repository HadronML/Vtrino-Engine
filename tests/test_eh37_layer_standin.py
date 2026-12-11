"""E-H37: 48 層別 GPU stand-in プリセット（hiq / balanced / fast）のパーサ・CUDA 融合 routing 検証。"""

from __future__ import annotations

import pytest
import torch

from vtrino_engine.backends.reference.ops import BF
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.dynamic_types import (
    LAYER_STANDIN_BALANCED,
    LAYER_STANDIN_FAST,
    LAYER_STANDIN_HIQ,
    parse_gpu_standin,
)


def test_parse_gpu_standin_presets_and_validation() -> None:
    assert parse_gpu_standin(0) == (0, None)
    assert parse_gpu_standin("0") == (0, None)
    assert parse_gpu_standin("off") == (0, None)
    assert parse_gpu_standin(4) == (4, None)
    assert parse_gpu_standin("4") == (4, None)
    assert parse_gpu_standin("hiq") == (0, LAYER_STANDIN_HIQ)
    assert parse_gpu_standin("balanced") == (0, LAYER_STANDIN_BALANCED)
    assert parse_gpu_standin("fast") == (0, LAYER_STANDIN_FAST)
    assert len(LAYER_STANDIN_HIQ) == 48 and abs(sum(LAYER_STANDIN_HIQ) / 48.0 - 3.0) < 1e-6
    assert len(LAYER_STANDIN_BALANCED) == 48 and len(LAYER_STANDIN_FAST) == 48
    custom = ",".join("2" if i % 2 else "4" for i in range(48))
    r, layers = parse_gpu_standin(custom)
    assert r == 0 and layers == tuple(2 if i % 2 else 4 for i in range(48))
    for bad in (-1, 10, "10", "unknown", "4,2,2", True):
        with pytest.raises(BlockError):
            parse_gpu_standin(bad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_eh37_layer_standin_matches_scalar_standin() -> None:
    """CUDA 融合 `k_device_block_route` の `layer_standin[L]` が各層のスカラー `standin_rank=K` と bit 一致する。"""
    from vtrino_engine.backends.torch_device.fused_routed_int8 import device_block_route_fused_cuda

    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(370)
    raw = torch.randn((4, 512), generator=gen, device=dev, dtype=BF) * 2.0
    resident_all = torch.zeros((48, 512), dtype=torch.bool, device=dev)
    resident_all[:, :120] = True
    slots_all = torch.full((48, 512), -1, dtype=torch.int64, device=dev)
    for l_idx in range(48):
        slots_all[l_idx, :120] = torch.arange(120, dtype=torch.int64, device=dev)
    row_table = torch.full((120,), -1, dtype=torch.int64, device=dev)
    row_table[:40] = torch.arange(40, dtype=torch.int64, device=dev)  # 先頭 40 個を GPU 常駐とする
    layer_st = torch.tensor(LAYER_STANDIN_HIQ, dtype=torch.int32, device=dev)

    def _run(layer: int, scalar_k: int, arr: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        used_io = torch.zeros((4,), dtype=torch.int64, device=dev)
        errors = torch.zeros((), dtype=torch.int64, device=dev)
        layer_t = torch.tensor([layer], dtype=torch.int64, device=dev)
        fields = {
            "ids": torch.zeros((48, 4, 10), dtype=torch.int64, device=dev),
            "weights": torch.zeros((48, 4, 10), dtype=torch.float32, device=dev),
            "token_loads": torch.zeros((48, 4, 3), dtype=torch.int64, device=dev),
            "used_ids": torch.zeros((48, 4, 10), dtype=torch.int64, device=dev),
            "used_out": torch.zeros((48, 4), dtype=torch.int64, device=dev),
            "loads": torch.zeros((48, 512), dtype=torch.bool, device=dev),
            "n_loads": torch.zeros((48,), dtype=torch.int64, device=dev),
            "added": torch.zeros((48, 4), dtype=torch.int64, device=dev),
            "forced": torch.zeros((48, 4), dtype=torch.bool, device=dev),
            "hits": torch.zeros((48, 4), dtype=torch.int64, device=dev),
            "misses": torch.zeros((48, 4), dtype=torch.int64, device=dev),
            "refilled": torch.zeros((48, 4), dtype=torch.int64, device=dev),
            "dropped": torch.zeros((48, 4), dtype=torch.float32, device=dev),
            "retention": torch.zeros((48, 4), dtype=torch.float64, device=dev),
            "lanes": torch.zeros((48, 4, 10), dtype=torch.int64, device=dev),
            "lane_probs": torch.zeros((48, 4, 10), dtype=torch.float32, device=dev),
            "keep": torch.zeros((48, 4, 10), dtype=torch.bool, device=dev),
        }
        rec = torch.zeros((48, 512 + 24), dtype=torch.int64, device=dev)
        ok = device_block_route_fused_cuda(
            raw, resident_all, used_io, slots_all, row_table, layer_t, errors, fields, rec,
            lmax=3, thr=0.015, token_cap=96, layer_cap=2,
            semantics_union=True, count_forced_in_used=True, standin_rank=scalar_k,
            layer_standin=arr,
        )
        assert ok
        return fields["ids"][layer].clone(), fields["loads"][layer].clone()

    for layer in (0, 1, 18, 38):  # K=4, K=2, K=6, K=6
        k_exp = LAYER_STANDIN_HIQ[layer]
        ids_ref, loads_ref = _run(layer, k_exp, None)
        ids_got, loads_got = _run(layer, 0, layer_st)
        assert torch.equal(ids_got, ids_ref)
        assert torch.equal(loads_got, loads_ref)
