"""部品B の残りの検査: メモリ計算との一致、ユニファイド経路（恒等対応表）、graph 両立の性質、転送時間の式。CPU のみ。

- メモリ: 部品0 の prompt_pool（budget × expert bytes）と、slot 方式の実サイズ（slot 合計 × expert bytes）が一致する。
- ユニファイド: 対応表は論理 expert 番号そのもの（恒等）で、slot を作らない。pool は mask だけで制限する。
- graph: 対応表・slot の重み・mask はアドレス固定、値の更新だけで変わる（CPU で性質を確認）。
- 転送時間: 差分 expert 数 × 1 expert の bytes ÷ PCIe 帯域、を式どおりに返す。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from vtrino_vllm.errors import BlockError
from vtrino_vllm.memory import Geometry, geometry_from_config
from vtrino_vllm.slot_pool import SlotCapacity, SlotPlan, apply_diff, diff_pool, expert_slot_map, plan_slot_capacity
from vtrino_vllm.transfer import transfer_seconds
from vtrino_vllm.unified import identity_map, unified_routed_mask

LAYERS = 48
EXPERTS = 512
BUDGET = 6300


def _pool_with_k(k_per_layer: list[int], seed: int) -> np.ndarray:
    """各層に指定の本数だけ expert を選んだ bool pool を決定的に作る（テスト内の共通部品）。"""
    rng = np.random.default_rng(seed)
    pool = np.zeros((LAYERS, EXPERTS), dtype=bool)
    for layer, k in enumerate(k_per_layer):
        pool[layer, rng.choice(EXPERTS, size=k, replace=False)] = True
    return pool


def _geometry(text_config: dict[str, object]) -> Geometry:
    """共通 fixture の寸法から Geometry を作る（実寸法）。"""
    return geometry_from_config(text_config)  # type: ignore[arg-type]


def test_slot_bytes_equal_budget_times_expert_bytes_of_memory_plan(text_config: dict[str, object]) -> None:
    """slot 方式の実サイズ（slot 合計×expert bytes）は部品0 の prompt_pool の式と一致する（メモリ計算と同じ）。"""
    geo = _geometry(text_config)
    cap = plan_slot_capacity(budget=BUDGET, layers=LAYERS, experts=EXPERTS, min_k=10)
    slot_bytes = cap.total * geo.expert_nvfp4_bytes
    assert slot_bytes == BUDGET * geo.expert_nvfp4_bytes


def test_slot_capacity_is_uniform_upper_bound_per_layer() -> None:
    """層ごとの容量は、その層の pool 本数の上限（K 下限 10 以上・全 expert 以下）を満たす。"""
    cap = plan_slot_capacity(budget=BUDGET, layers=LAYERS, experts=EXPERTS, min_k=10)
    assert min(cap.per_layer) >= 10
    assert max(cap.per_layer) <= EXPERTS
    assert cap.total == BUDGET


def test_unified_identity_map_is_logical_expert_number() -> None:
    """ユニファイド経路の対応表は恒等（論理 expert 番号そのまま）。slot を作らない。"""
    ident = identity_map(layers=LAYERS, experts=EXPERTS)
    assert ident.shape == (LAYERS, EXPERTS)
    assert ident.dtype == np.int32
    assert np.array_equal(ident[7], np.arange(EXPERTS, dtype=np.int32))


def test_unified_mask_only_limits_selection_without_slots() -> None:
    """ユニファイドでは mask（pool）だけで選択を制限し、pool 外の選択を BLOCK する。"""
    pool = _pool_with_k([10] * LAYERS, seed=21)
    mask = unified_routed_mask(pool)
    assert mask.dtype == torch.bool
    assert tuple(mask.shape) == (LAYERS, EXPERTS)
    assert np.array_equal(mask.numpy(), pool)


def test_unified_mask_rejects_pool_below_minimum_k() -> None:
    """ユニファイドでも K 下限（10）を満たさない pool は BLOCK する。"""
    with pytest.raises(BlockError):
        unified_routed_mask(_pool_with_k([9] + [10] * (LAYERS - 1), seed=22))


def test_slot_weight_tensor_address_is_fixed_and_values_update_in_place() -> None:
    """slot の重み tensor はアドレス固定。pool 切替えは値の更新（copy_）だけで行い、data_ptr が変わらない。"""
    cap = SlotCapacity(per_layer=(10,) * LAYERS)
    old = _pool_with_k([10] * LAYERS, seed=30)
    new = _pool_with_k([10] * LAYERS, seed=31)
    plan = SlotPlan.initial(old, cap)
    # 重み slot の代用: 層×slot×小さな次元の torch tensor（実際は expert のパック重み）。
    weights = torch.zeros((LAYERS, 10, 4))
    ptr = weights.data_ptr()
    for layer, row in enumerate(plan.slot_expert):
        for slot, expert in enumerate(row):
            weights[layer, slot].fill_(float(expert))
    diff = diff_pool(plan, new, cap)
    for move in diff.moves:
        weights[move.layer, move.slot].fill_(float(move.expert))
    assert weights.data_ptr() == ptr
    after = apply_diff(plan, diff)
    for layer in range(LAYERS):
        for slot, expert in enumerate(after.slot_expert[layer]):
            assert float(weights[layer, slot, 0]) == float(expert)


def test_slot_map_tensor_replay_reads_current_values_without_recapture() -> None:
    """graph の replay 相当: 対応表の tensor は同じアドレスのまま、値の更新後の読みが新しい対応を返す。"""
    cap = SlotCapacity(per_layer=(10,) * LAYERS)
    old = _pool_with_k([10] * LAYERS, seed=40)
    new = _pool_with_k([10] * LAYERS, seed=41)
    device_map = torch.from_numpy(expert_slot_map(old, cap).copy())
    ptr = device_map.data_ptr()

    def replay(map_: torch.Tensor, layer: int) -> torch.Tensor:
        """graph の中で読まれる処理の代用（値だけを読む）。"""
        return map_[layer].clone()

    before = replay(device_map, 0)
    new_map = torch.from_numpy(expert_slot_map(new, cap).copy())
    device_map.copy_(new_map)
    after = replay(device_map, 0)
    assert device_map.data_ptr() == ptr
    assert not torch.equal(before, after)
    assert torch.equal(after, new_map[0])


def test_transfer_seconds_formula_matches_bytes_over_bandwidth(text_config: dict[str, object]) -> None:
    """転送時間 = 差分 expert 数 × 1 expert bytes ÷ 帯域（式どおり）。"""
    geo = _geometry(text_config)
    per_expert = geo.expert_nvfp4_bytes
    seconds = transfer_seconds(experts=1000, bytes_per_expert=per_expert, bandwidth_gbps=25.0)
    assert seconds == pytest.approx(1000 * per_expert / (25.0 * 1e9))


def test_transfer_seconds_rejects_nonpositive_bandwidth() -> None:
    """帯域が 0 以下なら BLOCK（黙って無限大にしない）。"""
    with pytest.raises(BlockError):
        transfer_seconds(experts=1, bytes_per_expert=1, bandwidth_gbps=0.0)


def test_geometry_expert_bytes_is_positive(text_config: dict[str, object]) -> None:
    """1 expert の NVFP4 bytes は正（部品0 の式と同じ値を使う）。"""
    geo = _geometry(text_config)
    assert isinstance(geo, Geometry)
    assert geo.expert_nvfp4_bytes > 0
