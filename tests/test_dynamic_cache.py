"""動的 cache（routed の全部動的 cache、LRU）の状態機械の検査。CPU・numpy・bytes 無し（値は任意の object）。

規則（決定 2026-11-16）:
- 合計 capacity slot を全部動的 cache にする。初期化は decode router（D1）の utility の高い順（fill の並びは utility 低い順）。
- 追い出しの先頭は LRU の先頭（初期化で utility の最も低いもの）。使用した expert は末尾へ移す。LFU は採らない。
- 同じ (層, expert) の二重登録・常駐でない expert の使用・同じ呼出しで読んだ expert の追い出しは BLOCK（黙って読み替えない）。
"""

from __future__ import annotations

import numpy as np
import pytest

from vtrino_engine.errors import BlockError
from vtrino_engine.routed.dynamic import DynamicResident


def test_fill_keeps_given_order_and_first_admitted_is_evicted_first() -> None:
    """fill は与えた順（utility の低い順）を LRU の先頭から並べる。追い出しは先頭から。"""
    dyn = DynamicResident(capacity=3, layers=2, experts=8)
    dyn.fill([(0, 1), (0, 2), (1, 5)])
    assert dyn.order() == [(0, 1), (0, 2), (1, 5)]
    assert dyn.admit((1, 7)) == (0, 1)
    assert dyn.order() == [(0, 2), (1, 5), (1, 7)]


def test_touch_moves_to_mru_and_eviction_follows_lru() -> None:
    """使用（touch）した expert は末尾へ移り、追い出しの対象から遠ざかる。"""
    dyn = DynamicResident(capacity=3, layers=2, experts=8)
    dyn.fill([(0, 1), (0, 2), (1, 5)])
    dyn.touch([(0, 1)])
    assert dyn.order() == [(0, 2), (1, 5), (0, 1)]
    assert dyn.admit((1, 7)) == (0, 2)


def test_admit_present_or_touch_absent_is_blocked() -> None:
    """二重登録・未常駐の使用は BLOCK（黙って読み替えない）。"""
    dyn = DynamicResident(capacity=2, layers=1, experts=8)
    dyn.fill([(0, 1)])
    with pytest.raises(BlockError):
        dyn.admit((0, 1))
    with pytest.raises(BlockError):
        dyn.touch([(0, 3)])


def test_fill_over_capacity_and_duplicates_are_blocked() -> None:
    """容量超過・重複の初期化は BLOCK。"""
    dyn = DynamicResident(capacity=2, layers=1, experts=8)
    with pytest.raises(BlockError):
        dyn.fill([(0, 1), (0, 2), (0, 3)])
    with pytest.raises(BlockError):
        dyn.fill([(0, 1), (0, 1)])


def test_batch_cannot_evict_its_own_members_and_is_blocked_when_it_does_not_fit() -> None:
    """同じ呼出しで読む expert は互いに追い出さない。入りきらなければ BLOCK。"""
    dyn = DynamicResident(capacity=1, layers=1, experts=8)
    with pytest.raises(BlockError):
        dyn.admit_many([(0, 1), (0, 2)])


def test_resident_ids_per_layer_and_slot_reuse() -> None:
    """層ごとの常駐 expert ID（昇順）。追い出した slot は新しい expert が再利用する。"""
    dyn = DynamicResident(capacity=2, layers=2, experts=8)
    dyn.fill([(0, 4), (1, 2)])
    assert dyn.resident_ids(0) == (4,)
    assert dyn.resident_ids(1) == (2,)
    slot_before = dyn.slot_of((0, 4))
    dyn.admit((1, 6))  # (0,4) を追い出す
    assert dyn.slot_of((1, 6)) == slot_before


class _Loader:
    """読んだ回数と (層, expert) を数える loader。値は (層, expert) の tuple。"""

    def __init__(self) -> None:
        self.reads = 0

    def __call__(self, layer: int, expert: int) -> object:
        self.reads += 1
        return ("value", layer, expert)


def test_values_follow_admission_and_eviction_and_reads_are_counted() -> None:
    """読込みは loader の値を置き場に入れる。追い出し後は raw が None になる。"""
    loader = _Loader()
    dyn = DynamicResident(capacity=2, layers=2, experts=8, loader=loader, expert_bytes=4)
    dyn.fill([(0, 1), (1, 2)])
    assert loader.reads == 2 and dyn.loads == 2 and dyn.load_bytes == 8
    assert dyn.raw(0, 1) == ("value", 0, 1)
    dyn.admit_many([(1, 3)])  # (0,1) を追い出す
    assert dyn.raw(0, 1) is None
    assert dyn.raw(1, 3) == ("value", 1, 3)
    assert loader.reads == 3


def test_get_of_absent_expert_is_blocked() -> None:
    """常駐でない expert の値を黙って読まない。"""
    dyn = DynamicResident(capacity=2, layers=1, experts=8)
    dyn.fill([(0, 1)])
    assert dyn.get(0, 1) is None  # loader 無しの置き場は値を持たない（常駐の確認は contains で行う）
    assert dyn.contains((0, 1))
    with pytest.raises(BlockError):
        dyn.get(0, 2)


def test_pool_switch_loads_only_the_difference_and_keeps_retained_experts() -> None:
    """pool の切替えは差分だけ読む。残る expert は動かさず、新しい pool に無いものは追い出す。"""
    dyn = DynamicResident(capacity=2, layers=1, experts=8)
    dyn.fill([(0, 1), (0, 2)])
    loaded = dyn.pool_loader((), ((2, 3),))
    assert loaded == 1
    assert dyn.resident_ids(0) == (2, 3)


def test_utility_order_sets_eviction_order_after_a_switch() -> None:
    """切替えで set_order を与えると、常駐の並びは utility の低い順（追い出しの先頭）になる。"""
    dyn = DynamicResident(capacity=3, layers=1, experts=8)
    dyn.fill([(0, 1), (0, 2)])
    utility = np.zeros((1, 8))
    utility[0, [1, 2, 5]] = [0.1, 0.9, 0.5]  # 2 が最も高く、1 が最も低い
    dyn.set_order(utility)
    dyn.pool_loader((), ((1, 2, 5),))
    assert dyn.order() == [(0, 1), (0, 5), (0, 2)]


def test_snapshot_restore_round_trip_rebuilds_order_and_reloads_evicted_values() -> None:
    """checkpoint は順序だけを持ち、戻すときに追い出された値は loader で読み直す。"""
    loader = _Loader()
    dyn = DynamicResident(capacity=2, layers=1, experts=8, loader=loader)
    dyn.fill([(0, 1), (0, 2)])
    snap = dyn.snapshot()
    dyn.admit((0, 3))  # (0,1) を追い出す
    dyn.restore(snap)
    assert dyn.order() == [(0, 1), (0, 2)]
    assert dyn.raw(0, 1) == ("value", 0, 1)
    assert loader.reads == 4  # fill 2 回・admit 1 回・戻した時に (0,1) を読み直す 1 回


def test_capacity_layer_and_range_checks() -> None:
    """容量・層数・expert 範囲の違反は BLOCK。"""
    with pytest.raises(BlockError):
        DynamicResident(capacity=0, layers=1, experts=8)
    dyn = DynamicResident(capacity=1, layers=1, experts=8)
    with pytest.raises(BlockError):
        dyn.admit_many([(3, 1)])
    with pytest.raises(BlockError):
        dyn.admit_many([(0, 9)])
