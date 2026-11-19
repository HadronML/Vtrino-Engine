"""E-H8b: 手続き生成の memo と生成時間の計時（検査専用）。memo は値を変えず、2 回目以降の生成を省く。"""

from __future__ import annotations

from pathlib import Path

import pytest

from vtrino_engine.routed import procedural as proc
from vtrino_engine.routed.source import ExpertRecord, parse_offsets


def _source(hidden: int, intermediate: int, layers: int = 2, experts: int = 3) -> proc.ProceduralExpertSource:
    """小さい寸法の procedural source（表は offset 表から作る）。"""
    doc = proc.procedural_offsets(layers=layers, experts=experts, hidden=hidden, intermediate=intermediate)
    table: dict[tuple[int, int], ExpertRecord] = parse_offsets(doc, layers=layers, experts=experts, tensors_per_expert=9)
    return proc.ProceduralExpertSource(Path("/nonexistent"), table, hidden=hidden, intermediate=intermediate)


@pytest.fixture(autouse=True)
def _reset(monkeypatch: pytest.MonkeyPatch) -> None:
    """memo と計時を各テストの前に空にする（テスト間で混ざらないように）。"""
    monkeypatch.setattr(proc, "_MEMO", {})
    monkeypatch.setattr(proc, "_STATS", {"generation_seconds": 0.0, "generated": 0, "memo_hits": 0, "memo_bytes": 0})


def test_memo_returns_the_same_bytes_and_does_not_regenerate() -> None:
    """2 回目の読みは memo から返り、生成しない（生成回数 1、memo_hits 1）。値は同じ。"""
    src = _source(16, 16)
    first = src.read(1, 2)
    second = src.read(1, 2)
    assert first == second
    stats = proc.procedural_stats()
    assert stats["generated"] == 1
    assert stats["memo_hits"] == 1
    assert stats["generation_seconds"] > 0.0


def test_memo_matches_the_unmemoized_generation() -> None:
    """memo の値は、memo 無しの生成（procedural_expert_bytes）と bit 一致する。"""
    src = _source(16, 16)
    assert src.read(0, 1) == proc.procedural_expert_bytes(layer=0, expert=1, hidden=16, intermediate=16)


def test_memo_is_capped_and_past_the_cap_regenerates(monkeypatch: pytest.MonkeyPatch) -> None:
    """上限を超えたら memo せず、毎回生成する（値は同じ、memo_bytes は増えない）。"""
    monkeypatch.setenv("EA_PROC_MEMO_GB", "0")
    src = _source(16, 16)
    a = src.read(0, 0)
    b = src.read(0, 0)
    assert a == b
    stats = proc.procedural_stats()
    assert stats["generated"] == 2
    assert stats["memo_bytes"] == 0
