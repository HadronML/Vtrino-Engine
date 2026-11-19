"""E-H8b 段 4: 2 段 cache の GPU 段の選び方（差し替え可能な口）と、turn 途中の固定。torch 非依存の純粋な検査。

決定（親、2026-11-19）:
- GPU 段に置く expert は、turn の始まりに D1 の有用度（utility）の上位から選ぶ。
- turn の途中は入れ替えない（PCIe の転送を毎 token 起こさない）。途中の変更は BLOCK する。
- 選び方は差し替え可能な口（LRU・使用回数・D1 の比較を後で行えるように、Policy を渡す）。
"""

from __future__ import annotations

import numpy as np
import pytest

from vtrino_engine.errors import BlockError
from vtrino_engine.routed.gpu_segment import GpuSegment, TopUtilityPolicy


def _utility(layers: int, experts: int, seed: int = 0) -> np.ndarray:
    """層×expert の有用度（決定的な乱数）。"""
    return np.random.default_rng(seed).random((layers, experts))


def test_top_utility_policy_picks_the_highest_utility_keys() -> None:
    """既定の方針は、有用度の高い順に capacity 件の (層, expert) を選ぶ（turn の始まりに 1 回）。"""
    u = np.zeros((2, 4))
    u[0, 1], u[1, 3], u[0, 2] = 0.9, 0.8, 0.7
    chosen = TopUtilityPolicy().choose(u, capacity=2)
    assert chosen == frozenset({(0, 1), (1, 3)})


def test_top_utility_policy_is_deterministic_on_ties() -> None:
    """同点は (層, expert) の小さい順で決める（同じ入力は同じ結果）。"""
    u = np.ones((2, 3))
    assert TopUtilityPolicy().choose(u, capacity=2) == TopUtilityPolicy().choose(u, capacity=2)
    assert TopUtilityPolicy().choose(u, capacity=2) == frozenset({(0, 0), (0, 1)})


def test_segment_is_fixed_for_the_whole_turn() -> None:
    """turn の途中は段を変えられない（begin_turn の後の set は BLOCK）。"""
    seg = GpuSegment(layers=2, experts=4, capacity=2, policy=TopUtilityPolicy())
    seg.begin_turn(_utility(2, 4, seed=1))
    before = seg.gpu_keys
    with pytest.raises(BlockError, match="turn"):
        seg.begin_turn(_utility(2, 4, seed=2))  # 同じ turn の中での再選択は BLOCK
    assert seg.gpu_keys == before


def test_segment_respects_the_capacity_and_is_a_frozen_set() -> None:
    """GPU 段の件数は capacity 以下。段の集合は不変（frozenset）。"""
    seg = GpuSegment(layers=2, experts=4, capacity=3, policy=TopUtilityPolicy())
    seg.begin_turn(_utility(2, 4, seed=3))
    assert len(seg.gpu_keys) == 3
    assert isinstance(seg.gpu_keys, frozenset)


def test_tier_of_follows_the_turn_start_selection() -> None:
    """(層, expert) の段は turn の始まりの選択で決まる（GPU なら \"gpu\"、それ以外は \"ram\"）。"""
    seg = GpuSegment(layers=2, experts=4, capacity=1, policy=TopUtilityPolicy())
    u = np.zeros((2, 4))
    u[1, 2] = 1.0
    seg.begin_turn(u)
    assert seg.tier_of((1, 2)) == "gpu"
    assert seg.tier_of((0, 0)) == "ram"


def test_a_policy_outside_the_contract_is_blocked() -> None:
    """差し替えの方針が件数を超える・範囲外を返したら BLOCK（黙って段を広げない）。"""

    class Bad:
        def choose(self, utility: np.ndarray, capacity: int) -> frozenset[tuple[int, int]]:
            return frozenset({(0, 0), (0, 1), (0, 2)})

    seg = GpuSegment(layers=2, experts=4, capacity=2, policy=Bad())  # type: ignore[arg-type]
    with pytest.raises(BlockError):
        seg.begin_turn(_utility(2, 4))


def test_negative_or_zero_capacity_gives_an_empty_gpu_segment() -> None:
    """capacity 0 は GPU 段が空（全て RAM 段）。負の値は BLOCK。"""
    seg = GpuSegment(layers=2, experts=4, capacity=0, policy=TopUtilityPolicy())
    seg.begin_turn(_utility(2, 4))
    assert seg.gpu_keys == frozenset()
    with pytest.raises(BlockError):
        GpuSegment(layers=2, experts=4, capacity=-1, policy=TopUtilityPolicy())
