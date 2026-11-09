"""routed の slot 方式（部品B）の純粋ロジックの検査。torch（CPU）と numpy だけを使い、vLLM・CUDA は入れない。

検査する性質:
- 層ごとの slot 容量（上限）の決め方と、その合計が budget と一致すること（メモリ計算と一致させる）。
- 論理 expert → slot の対応表（-1 は非所有）。pool 外の論理 expert は slot を持たない。
- pool 切替えの差分計算: 同じ expert は動かさない、追い出す slot は空き・不要 slot から選ぶ、転送量が最小。
- 対応表・差分の結果が決定的（同じ入力で同じ出力）。
"""

from __future__ import annotations

import numpy as np
import pytest

from vtrino_vllm.errors import BlockError
from vtrino_vllm.slot_pool import (
    SlotCapacity,
    SlotPlan,
    diff_pool,
    expert_slot_map,
    plan_slot_capacity,
)

LAYERS = 48
EXPERTS = 512


def _pool_with_k(k_per_layer: list[int], seed: int) -> np.ndarray:
    """各層に指定の本数だけ expert を選んだ bool pool を決定的に作る。"""
    rng = np.random.default_rng(seed)
    pool = np.zeros((LAYERS, EXPERTS), dtype=bool)
    for layer, k in enumerate(k_per_layer):
        pool[layer, rng.choice(EXPERTS, size=k, replace=False)] = True
    return pool


def test_capacity_sums_to_budget_and_respects_minimum() -> None:
    """層ごとの容量は各層 K≥10 を満たし、合計が budget と一致する（メモリ計算と同じ slot 数）。"""
    cap = plan_slot_capacity(budget=6300, layers=LAYERS, experts=EXPERTS, min_k=10)
    assert isinstance(cap, SlotCapacity)
    assert len(cap.per_layer) == LAYERS
    assert all(10 <= c <= EXPERTS for c in cap.per_layer)
    assert sum(cap.per_layer) == 6300


def test_capacity_rejects_budget_below_layer_minimum() -> None:
    """budget が層数×K 未満なら BLOCK（黙って K を下げない）。"""
    with pytest.raises(BlockError):
        plan_slot_capacity(budget=LAYERS * 10 - 1, layers=LAYERS, experts=EXPERTS, min_k=10)


def test_capacity_rejects_budget_above_full_expert_count() -> None:
    """budget が層数×全 expert を超えるなら BLOCK。"""
    with pytest.raises(BlockError):
        plan_slot_capacity(budget=LAYERS * EXPERTS + 1, layers=LAYERS, experts=EXPERTS, min_k=10)


def test_capacity_is_deterministic_and_uniform_for_even_budget() -> None:
    """予算が層で均等に割れるとき、全層同じ容量になる（決定的）。"""
    cap = plan_slot_capacity(budget=48 * 131, layers=LAYERS, experts=EXPERTS, min_k=10)
    assert cap.per_layer == (131,) * LAYERS
    assert plan_slot_capacity(budget=6300, layers=LAYERS, experts=EXPERTS, min_k=10) == plan_slot_capacity(
        budget=6300, layers=LAYERS, experts=EXPERTS, min_k=10
    )


def test_expert_slot_map_assigns_each_pool_expert_a_distinct_slot_in_range() -> None:
    """pool 内の expert は層ごとに異なる slot（0..容量−1）へ写り、pool 外は -1。"""
    k = [10 + (layer % 5) for layer in range(LAYERS)]
    pool = _pool_with_k(k, seed=7)
    cap = SlotCapacity(per_layer=(max(k),) * LAYERS)
    mapping = expert_slot_map(pool, cap)
    assert mapping.shape == (LAYERS, EXPERTS)
    assert mapping.dtype == np.int32
    for layer in range(LAYERS):
        inside = mapping[layer][pool[layer]]
        outside = mapping[layer][~pool[layer]]
        assert (outside == -1).all()
        assert sorted(inside.tolist()) == list(range(int(pool[layer].sum())))


def test_expert_slot_map_rejects_layer_exceeding_capacity() -> None:
    """pool の本数が層の容量を超えたら BLOCK（slot が足りない）。"""
    cap = SlotCapacity(per_layer=(10,) * LAYERS)
    pool = _pool_with_k([11] + [10] * (LAYERS - 1), seed=1)
    with pytest.raises(BlockError):
        expert_slot_map(pool, cap)


def test_expert_slot_map_rejects_pool_below_minimum_k() -> None:
    """層の K が 10 未満の pool は BLOCK（allocator の不変条件と同じ）。"""
    cap = SlotCapacity(per_layer=(20,) * LAYERS)
    pool = _pool_with_k([9] + [10] * (LAYERS - 1), seed=2)
    with pytest.raises(BlockError):
        expert_slot_map(pool, cap)


def test_diff_pool_keeps_experts_that_stay_and_moves_only_new_ones() -> None:
    """同じ expert は動かさない。新しく必要な expert だけを転送対象にする。"""
    cap = SlotCapacity(per_layer=(12,) * LAYERS)
    old = _pool_with_k([10] * LAYERS, seed=3)
    new = old.copy()
    # 層0 だけ 2 本入れ替える。
    kept = np.flatnonzero(old[0])[:8]
    new[0] = False
    new[0, kept] = True
    free = np.flatnonzero(~old[0])[:2]
    new[0, free] = True
    slots = SlotPlan.initial(old, cap)
    diff = diff_pool(slots, new, cap)
    layer0 = [m for m in diff.moves if m.layer == 0]
    assert sorted(m.expert for m in layer0) == sorted(free.tolist())
    assert all(m.expert not in set(kept.tolist()) for m in layer0)


def test_diff_pool_transfers_exactly_the_missing_experts() -> None:
    """転送数は（新 pool の expert）−（現 slot の expert）と一致する（重複転送・過不足なし）。"""
    cap = SlotCapacity(per_layer=(10,) * LAYERS)
    old = _pool_with_k([10] * LAYERS, seed=4)
    new = _pool_with_k([10] * LAYERS, seed=5)
    slots = SlotPlan.initial(old, cap)
    diff = diff_pool(slots, new, cap)
    expected = int((new & ~old).sum())
    assert len(diff.moves) == expected
    assert len({(m.layer, m.expert) for m in diff.moves}) == expected


def test_diff_pool_evicts_only_slots_not_in_new_pool() -> None:
    """追い出す expert は現 pool にあり新 pool に無いものだけ。新 pool の expert は追い出さない。"""
    cap = SlotCapacity(per_layer=(10,) * LAYERS)
    old = _pool_with_k([10] * LAYERS, seed=6)
    new = _pool_with_k([10] * LAYERS, seed=8)
    slots = SlotPlan.initial(old, cap)
    diff = diff_pool(slots, new, cap)
    assert diff.moves, "差分が必要な前提のテスト"
    for move in diff.moves:
        assert not old[move.layer, move.expert]
        assert new[move.layer, move.expert]
        if move.evict_expert is not None:
            assert old[move.layer, move.evict_expert]
            assert not new[move.layer, move.evict_expert]


def test_diff_pool_is_empty_when_pool_is_unchanged() -> None:
    """pool が変わらなければ転送は 0（同じ expert は動かさない）。"""
    cap = SlotCapacity(per_layer=(10,) * LAYERS)
    pool = _pool_with_k([10] * LAYERS, seed=9)
    slots = SlotPlan.initial(pool, cap)
    assert diff_pool(slots, pool.copy(), cap).moves == ()


def test_diff_pool_is_deterministic() -> None:
    """同じ入力から同じ差分（順序を含む）が出る。"""
    cap = SlotCapacity(per_layer=(10,) * LAYERS)
    old = _pool_with_k([10] * LAYERS, seed=10)
    new = _pool_with_k([10] * LAYERS, seed=11)
    slots = SlotPlan.initial(old, cap)
    first = diff_pool(slots, new, cap)
    second = diff_pool(slots, new, cap)
    assert first == second


def test_diff_pool_rejects_pool_larger_than_capacity() -> None:
    """新 pool が層の容量を超えるなら BLOCK（slot に入らない）。"""
    cap = SlotCapacity(per_layer=(10,) * LAYERS)
    slots = SlotPlan.initial(_pool_with_k([10] * LAYERS, seed=12), cap)
    with pytest.raises(BlockError):
        diff_pool(slots, _pool_with_k([11] + [10] * (LAYERS - 1), seed=13), cap)
