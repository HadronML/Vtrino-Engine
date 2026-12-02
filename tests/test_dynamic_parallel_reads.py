"""E-H18 D1: 動的 cache の読みの並列化（値と並び・置き場の hook の順が、1 個ずつ読む従来と同じこと）。"""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest

from vtrino_engine.errors import BlockError
from vtrino_engine.routed.dynamic import DynamicResident

Key = tuple[int, int]


class _SlowLoader:
    """呼ばれた (層, expert) から決まる値を返す。読みの終わる順を逆にするため、expert 番号が小さいほど長く待つ。"""

    def __init__(self, fail: Key | None = None) -> None:
        self.fail = fail
        self.active = 0
        self.peak = 0
        self.lock = threading.Lock()

    def __call__(self, layer: int, expert: int) -> Any:
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        try:
            time.sleep(0.002 * (8 - expert % 8))
            if (layer, expert) == self.fail:
                raise BlockError(f"BLOCK cannot read routed file (test) {layer} {expert}")
            return ("bytes", layer, expert)
        finally:
            with self.lock:
                self.active -= 1


def _cache(workers: int, loader: _SlowLoader, places: list[tuple[int, int, int]]) -> DynamicResident:
    cache = DynamicResident(8, 2, 16, loader=loader, place=lambda slot, layer, expert: places.append((slot, layer, expert)),
                            reserve_slots=8)
    cache.set_parallel_reads(workers)
    return cache


def _run(workers: int) -> tuple[list[Any], list[tuple[int, int, int]], list[Key], int]:
    places: list[tuple[int, int, int]] = []
    loader = _SlowLoader()
    cache = _cache(workers, loader, places)
    cache.fill([(0, e) for e in range(4)])
    cache.admit_many([(1, e) for e in range(6)], protect=[(0, 3)])
    cache.begin_reserve(4)
    cache.reserve_keys([(0, 9), (1, 9), (0, 10)])
    values = [cache.get(layer, e) for layer, e in [(0, 9), (1, 9), (0, 10)]]
    cache.end_reserve()
    cache.pool_loader(None, (tuple(range(4, 8)), tuple(range(4))))
    return values, places, cache.order(), loader.peak


def test_parallel_reads_place_the_same_values_in_the_same_order() -> None:
    """8 本で読んでも、値・置き場の hook の (slot, 層, expert) の順・LRU の並びが 1 本と同じ。読みは実際に同時に走る。"""
    seq = _run(1)
    par = _run(8)
    assert par[:3] == seq[:3]
    assert seq[3] == 1 and par[3] >= 2


def test_failed_parallel_read_changes_nothing() -> None:
    """並列の読みの 1 件が失敗したら、予備にも常駐にも何も置かず、slot も取らない（例外はそのまま上げる）。"""
    places: list[tuple[int, int, int]] = []
    cache = _cache(4, _SlowLoader(fail=(1, 2)), places)
    cache.fill([(0, 0), (0, 1)])
    before = (cache.order(), len(places), cache.loads)
    with pytest.raises(BlockError, match="cannot read"):
        cache.admit_many([(1, 0), (1, 1), (1, 2), (1, 3)])
    assert (cache.order(), len(places), cache.loads) == before
    cache.begin_reserve(4)
    with pytest.raises(BlockError, match="cannot read"):
        cache.reserve_keys([(1, 1), (1, 2)])
    assert cache.reserve_count() == 0 and cache.occupied_slots() == {0, 1}


def test_read_workers_must_be_positive() -> None:
    cache = DynamicResident(2, 1, 4)
    with pytest.raises(BlockError, match="read workers"):
        cache.set_parallel_reads(0)
