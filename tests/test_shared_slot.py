"""共有 slot 置き場（部品B2）の純粋ロジックの検査。torch・vLLM 非依存、numpy だけ。

検査する性質:
- 容量は層ごとではなく全層共有の1つの置き場（budget 個）。pool の層別本数は任意（K 下限のみ）。
- 対応表（層×expert → 置き場 index、pool 外 −1）は共有置き場を指す。値域は 0..budget−1。
- 差分: 同じ (層, expert) は動かさない。空き slot を先に使い、無ければ新 pool に無い expert の slot を追い出す。
- 層別本数が均等配分（131〜132）を大きく超える実 pool の形を受理する（旧設計は BLOCK していた）。
"""

from __future__ import annotations

import numpy as np
import pytest

from vtrino_engine.errors import BlockError
from vtrino_engine.routed.shared_slot import (
    SharedSlotPlan,
    SharedStore,
    apply_diff,
    diff_pool,
    slot_map,
)

LAYERS = 48
EXPERTS = 512
BUDGET = 6300


def _pool_with_counts(counts: list[int], seed: int) -> np.ndarray:
    """各層に指定の本数を決定的に選んだ bool pool（層別本数は任意）。"""
    rng = np.random.default_rng(seed)
    pool = np.zeros((LAYERS, EXPERTS), dtype=bool)
    for layer, k in enumerate(counts):
        pool[layer, rng.choice(EXPERTS, size=k, replace=False)] = True
    return pool


def _uneven_counts(total: int, seed: int) -> list[int]:
    """合計 total・各層 10 以上の偏った層別本数を決定的に作る（実 pool の形の代用）。"""
    rng = np.random.default_rng(seed)
    weights = rng.random(LAYERS) ** 3
    counts = np.full(LAYERS, 10, dtype=np.int64)
    extra = total - 10 * LAYERS
    alloc = np.floor(weights / weights.sum() * extra).astype(np.int64)
    counts += np.minimum(alloc, EXPERTS - 10)
    rest = total - int(counts.sum())
    order = np.argsort(-weights, kind="stable")
    for layer in order:
        if rest <= 0:
            break
        room = EXPERTS - int(counts[layer])
        take = min(room, rest)
        counts[layer] += take
        rest -= take
    assert int(counts.sum()) == total
    return [int(c) for c in counts]


def test_store_is_one_shared_budget_not_per_layer() -> None:
    """置き場は全層共有の budget 個。層別の容量を持たない。"""
    store = SharedStore(slots=BUDGET, layers=LAYERS, experts=EXPERTS, min_k=10)
    assert store.slots == BUDGET
    assert not hasattr(store, "per_layer")


def test_store_rejects_budget_outside_layer_range() -> None:
    """budget が 層数×K 未満・層数×expert 超は BLOCK（黙って範囲を変えない）。"""
    with pytest.raises(BlockError):
        SharedStore(slots=LAYERS * 10 - 1, layers=LAYERS, experts=EXPERTS, min_k=10)
    with pytest.raises(BlockError):
        SharedStore(slots=LAYERS * EXPERTS + 1, layers=LAYERS, experts=EXPERTS, min_k=10)


def test_uneven_real_shaped_pool_fits_shared_store() -> None:
    """層別本数が 131〜132 を大きく超える pool（実測の形）を受理する。旧の層均等容量ではここで BLOCK していた。"""
    counts = _uneven_counts(BUDGET, seed=1)
    assert max(counts) > 132 and min(counts) < 131
    store = SharedStore(slots=BUDGET, layers=LAYERS, experts=EXPERTS, min_k=10)
    plan = SharedSlotPlan.initial(_pool_with_counts(counts, seed=2), store)
    assert int((plan.slot_key >= 0).sum()) == BUDGET


def test_pool_below_minimum_k_is_rejected() -> None:
    """層の K が 10 未満の pool は BLOCK（allocator の不変条件と同じ）。"""
    store = SharedStore(slots=BUDGET, layers=LAYERS, experts=EXPERTS, min_k=10)
    counts = [9] + _uneven_counts(BUDGET - 9, seed=3)[1:]
    with pytest.raises(BlockError):
        SharedSlotPlan.initial(_pool_with_counts(counts, seed=4), store)


def test_pool_larger_than_store_is_rejected() -> None:
    """pool の総数が置き場の budget を超えたら BLOCK。"""
    store = SharedStore(slots=LAYERS * 10, layers=LAYERS, experts=EXPERTS, min_k=10)
    with pytest.raises(BlockError):
        SharedSlotPlan.initial(_pool_with_counts([11] + [10] * (LAYERS - 1), seed=5), store)


def test_slot_map_points_into_shared_store_and_is_minus_one_outside_pool() -> None:
    """対応表は共有置き場の index を返し、pool 外は −1。全 pool expert が一意の slot を持つ。"""
    counts = _uneven_counts(BUDGET, seed=6)
    pool = _pool_with_counts(counts, seed=7)
    store = SharedStore(slots=BUDGET, layers=LAYERS, experts=EXPERTS, min_k=10)
    plan = SharedSlotPlan.initial(pool, store)
    mapping = slot_map(plan)
    assert mapping.shape == (LAYERS, EXPERTS)
    assert mapping.dtype == np.int32
    assert (mapping[~pool] == -1).all()
    inside = mapping[pool]
    assert inside.min() >= 0 and inside.max() < BUDGET
    assert len(set(inside.tolist())) == int(pool.sum())


def test_diff_keeps_shared_experts_and_moves_only_new_ones() -> None:
    """同じ (層, expert) は動かさない。新 pool で新しく必要な expert だけを転送対象にする。"""
    old = _pool_with_counts(_uneven_counts(BUDGET, seed=10), seed=11)
    store = SharedStore(slots=BUDGET, layers=LAYERS, experts=EXPERTS, min_k=10)
    plan = SharedSlotPlan.initial(old, store)
    layer = 5
    current = np.flatnonzero(old[layer])
    outside = np.flatnonzero(~old[layer])[:2]
    new = old.copy()
    new[layer, current[-2:]] = False  # 2 本入れ替え（総数は変わらない）
    new[layer, outside] = True
    diff = diff_pool(plan, new, store)
    assert {(m.layer, m.expert) for m in diff.moves} == {(layer, int(e)) for e in outside}
    assert {m.evict for m in diff.moves} == {(layer, int(e)) for e in current[-2:]}
    for move in diff.moves:
        assert not old[move.layer, move.expert]
        assert new[move.layer, move.expert]


def test_diff_transfers_exactly_new_minus_current() -> None:
    """転送数 = （新 pool）−（現 slot）。重複転送・過不足なし。"""
    store = SharedStore(slots=BUDGET, layers=LAYERS, experts=EXPERTS, min_k=10)
    old = _pool_with_counts(_uneven_counts(BUDGET, seed=12), seed=13)
    new = _pool_with_counts(_uneven_counts(BUDGET, seed=14), seed=15)
    plan = SharedSlotPlan.initial(old, store)
    diff = diff_pool(plan, new, store)
    expected = int((new & ~old).sum())
    assert diff.count == expected
    assert len({(m.layer, m.expert) for m in diff.moves}) == expected


def test_eviction_targets_only_slots_outside_new_pool() -> None:
    """追い出す (層, expert) は旧 pool にあり新 pool に無いものだけ。新 pool の expert は追い出さない。"""
    store = SharedStore(slots=BUDGET, layers=LAYERS, experts=EXPERTS, min_k=10)
    old = _pool_with_counts(_uneven_counts(BUDGET, seed=16), seed=17)
    new = _pool_with_counts(_uneven_counts(BUDGET, seed=18), seed=19)
    plan = SharedSlotPlan.initial(old, store)
    diff = diff_pool(plan, new, store)
    assert diff.moves
    evicted = [m for m in diff.moves if m.evict is not None]
    assert evicted, "全入替えでは追い出しが必要"
    for move in evicted:
        layer, expert = move.evict  # type: ignore[misc]
        assert old[layer, expert]
        assert not new[layer, expert]


def test_diff_is_empty_when_pool_unchanged() -> None:
    """pool が変わらなければ転送 0。"""
    store = SharedStore(slots=BUDGET, layers=LAYERS, experts=EXPERTS, min_k=10)
    pool = _pool_with_counts(_uneven_counts(BUDGET, seed=20), seed=21)
    plan = SharedSlotPlan.initial(pool, store)
    assert diff_pool(plan, pool.copy(), store).moves == ()


def test_diff_is_deterministic() -> None:
    """同じ入力で同じ差分（順序含む）。"""
    store = SharedStore(slots=BUDGET, layers=LAYERS, experts=EXPERTS, min_k=10)
    old = _pool_with_counts(_uneven_counts(BUDGET, seed=22), seed=23)
    new = _pool_with_counts(_uneven_counts(BUDGET, seed=24), seed=25)
    plan = SharedSlotPlan.initial(old, store)
    assert diff_pool(plan, new, store) == diff_pool(plan, new, store)


def test_apply_diff_yields_the_new_pool_and_keeps_old_plan() -> None:
    """差分を適用すると新 pool の対応になり、元の計画は変わらない。"""
    store = SharedStore(slots=BUDGET, layers=LAYERS, experts=EXPERTS, min_k=10)
    old = _pool_with_counts(_uneven_counts(BUDGET, seed=26), seed=27)
    new = _pool_with_counts(_uneven_counts(BUDGET, seed=28), seed=29)
    plan = SharedSlotPlan.initial(old, store)
    before = plan.slot_key.copy()
    after = apply_diff(plan, diff_pool(plan, new, store))
    assert np.array_equal(plan.slot_key, before)
    mapping = slot_map(after)
    assert np.array_equal(mapping >= 0, new)
    assert len(set(mapping[new].tolist())) == int(new.sum())


def test_apply_diff_keeps_every_slot_of_a_kept_expert_fixed() -> None:
    """残る expert の slot 番号は差分で変わらない（同じ expert は動かさない）。"""
    store = SharedStore(slots=BUDGET, layers=LAYERS, experts=EXPERTS, min_k=10)
    old = _pool_with_counts(_uneven_counts(BUDGET, seed=30), seed=31)
    new = old.copy()
    plan = SharedSlotPlan.initial(old, store)
    before = slot_map(plan)
    after = apply_diff(plan, diff_pool(plan, new, store))
    assert np.array_equal(slot_map(after), before)
