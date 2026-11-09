"""vLLM の MoE 経路へ差し込む呼出し形の検査（CPU・偽の vLLM モジュール）。

検査するのは次の規則。実 vLLM の CUDA 経路は GPU でのみ動くため、ここでは呼出し順序・引数・SHA だけを見る。
- 共有置き場の対応表（層×expert → 置き場 index）を Marlin に渡す時は、`global_num_experts=512` を必ず明示し、
  `expert_map` は層ごとの対応表（512 幅）を使う。`w1` の先頭次元は置き場の slot 数（`E = w1.size(0)`）。
- 対応表に無い（pool 外の）論理 expert が topk に入ったら BLOCK（Marlin は −1 を黙って捨てるため）。
- mask 前の観測は、同じ差し込み位置（`_apply_quant_method` の入口、gate の直後）で router_logits から取る。
- 差し込み対象の SHA が期待と違えば BLOCK（登録は SHA 検査の後）。
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import torch

from vtrino_vllm.errors import BlockError
from vtrino_vllm.patches import PatchTarget, verify_patch_targets
from vtrino_vllm.vllm_shared import (
    FakeMarlin,
    SharedRoutedDispatch,
    check_topk_inside_pool,
    shared_marlin_call_kwargs,
)

LAYERS = 4
EXPERTS = 512
SLOTS = 40


def _map_for(layer: int) -> torch.Tensor:
    """層 layer の対応表（512 幅、pool 外は −1、pool 内は 0..SLOTS−1 の一意な値）。"""
    row = torch.full((EXPERTS,), -1, dtype=torch.int32)
    members = torch.arange(0, 20, dtype=torch.int64) + layer * 3
    row[members] = torch.arange(20, dtype=torch.int32)
    return row


def test_marlin_kwargs_pin_global_experts_to_logical_512_and_pass_expert_map() -> None:
    """Marlin の呼出し引数は global_num_experts=512 を明示し、expert_map は対応表（512 幅）を渡す。"""
    kwargs = shared_marlin_call_kwargs(expert_map=_map_for(0), logical_experts=EXPERTS)
    assert kwargs["global_num_experts"] == EXPERTS
    assert kwargs["expert_map"].shape == (EXPERTS,)
    assert kwargs["expert_map"].dtype == torch.int32


def test_marlin_kwargs_reject_map_of_wrong_width() -> None:
    """対応表の幅が論理 expert 数と違えば BLOCK（Marlin の E と取り違えない）。"""
    with pytest.raises(BlockError):
        shared_marlin_call_kwargs(expert_map=torch.zeros(SLOTS, dtype=torch.int32), logical_experts=EXPERTS)


def test_marlin_kwargs_reject_wrong_dtype() -> None:
    """対応表は int32 が必要（Marlin の kernel が int32 の前提）。"""
    with pytest.raises(BlockError):
        shared_marlin_call_kwargs(expert_map=torch.zeros(EXPERTS, dtype=torch.int64), logical_experts=EXPERTS)


def test_topk_inside_pool_passes_and_outside_is_blocked() -> None:
    """topk が対応表の内側（≥0）だけなら通る。pool 外（−1）を含めば BLOCK（黙って捨てさせない）。"""
    mapping = _map_for(0)
    inside = torch.tensor([[0, 5, 19]], dtype=torch.int64)
    check_topk_inside_pool(inside, mapping)
    outside = torch.tensor([[0, 300]], dtype=torch.int64)
    with pytest.raises(BlockError):
        check_topk_inside_pool(outside, mapping)


def test_fake_marlin_sees_slot_count_as_e_and_logical_map() -> None:
    """偽の Marlin は w1 の先頭次元を E と見なし、expert_map を論理 512 幅で受ける（実 kernel の前提の写し）。"""
    w1 = torch.zeros((SLOTS, 8, 16), dtype=torch.uint8)
    marlin = FakeMarlin()
    marlin.run(w1=w1, expert_map=_map_for(1), global_num_experts=EXPERTS)
    assert marlin.calls[-1]["E"] == SLOTS
    assert marlin.calls[-1]["global_num_experts"] == EXPERTS


def test_fake_marlin_rejects_global_num_experts_not_matching_map() -> None:
    """global_num_experts と対応表の幅が違う呼出しは BLOCK（E との取り違え防止）。"""
    marlin = FakeMarlin()
    with pytest.raises(BlockError):
        marlin.run(w1=torch.zeros((SLOTS, 8, 16)), expert_map=_map_for(1), global_num_experts=SLOTS)


def test_dispatch_routes_through_current_map_and_checks_topk() -> None:
    """dispatch は現在の対応表を読み、topk を検査してから Marlin を呼ぶ（順序: 検査 → 呼出し）。"""
    marlin = FakeMarlin()
    dispatch = SharedRoutedDispatch(marlin, logical_experts=EXPERTS, slots=SLOTS)
    dispatch.publish(torch.stack([_map_for(layer) for layer in range(LAYERS)]))
    inside_layer2 = torch.nonzero(_map_for(2) >= 0).flatten()[:3].reshape(1, 3).long()
    dispatch.run(layer=2, topk_ids=inside_layer2, w1=torch.zeros((SLOTS, 8, 16)))
    assert marlin.order == ["check", "marlin"]
    with pytest.raises(BlockError):
        dispatch.run(layer=2, topk_ids=torch.tensor([[400]]), w1=torch.zeros((SLOTS, 8, 16)))
    assert marlin.order == ["check", "marlin"]  # BLOCK 時は Marlin を呼ばず、検査も記録しない


def test_dispatch_rejects_publish_of_wrong_shape() -> None:
    """publish する対応表は 層×512 の int32 が必要。"""
    dispatch = SharedRoutedDispatch(FakeMarlin(), logical_experts=EXPERTS, slots=SLOTS)
    with pytest.raises(BlockError):
        dispatch.publish(torch.zeros((LAYERS, SLOTS), dtype=torch.int32))


def test_dispatch_map_address_is_fixed_across_publish() -> None:
    """publish は値の copy_ で行い、対応表のアドレスは変わらない（graph の再捕捉なしで読まれる前提）。"""
    dispatch = SharedRoutedDispatch(FakeMarlin(), logical_experts=EXPERTS, slots=SLOTS)
    dispatch.publish(torch.stack([_map_for(layer) for layer in range(LAYERS)]))
    address = dispatch.map_address
    new = torch.stack([_map_for(layer + 1) for layer in range(LAYERS)])
    dispatch.publish(new)
    assert dispatch.map_address == address
    assert torch.equal(dispatch.map_tensor, new)


def test_patch_target_sha_mismatch_blocks(tmp_path: Path) -> None:
    """差し込み対象の SHA が期待と違えば BLOCK。一致すれば通す。"""
    target = tmp_path / "runner" / "moe_runner.py"
    target.parent.mkdir()
    target.write_bytes(b"# toy\n")
    good = hashlib.sha256(b"# toy\n").hexdigest()
    verify_patch_targets(tmp_path, (PatchTarget("runner/moe_runner.py", good),))
    with pytest.raises(BlockError):
        verify_patch_targets(tmp_path, (PatchTarget("runner/moe_runner.py", "0" * 64),))


def test_real_moe_runner_sha_is_the_recorded_candidate() -> None:
    """記録済みの moe_runner.py の期待 SHA（部品A の候補）と、差し込みで使う値が一致する。"""
    from vtrino_vllm.patches import PART_A_CANDIDATE_TARGETS

    assert PART_A_CANDIDATE_TARGETS[0].sha256 == "2c6e1fffba1f4fd2e4c5d3981c4d26f7c0de802fc9c35865748b113c30235da5"
