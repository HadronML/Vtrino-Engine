"""routing 観測 mass の集約（正本と同じ top-10 softmax・CPU）。"""

from __future__ import annotations

import numpy as np
import pytest

from vtrino_engine.errors import BlockError
from vtrino_engine.p2t import EXPERTS
from vtrino_engine.p2t.routing_observe import accumulate_top10


def test_accumulate_top10_uses_stable_order_on_ties() -> None:
    """同値は expert 番号の小さい順に top-10 に入る（正本の stable 降順と同じ）。"""
    logits = np.zeros((1, EXPERTS))
    logits[0, 0] = 1.0
    logits[0, 1] = 1.0
    logits[0, 5] = 0.5
    mass = np.zeros(EXPERTS)
    accumulate_top10(mass, logits)
    assert set(np.flatnonzero(mass)) == set(range(10))
    assert mass[0] == mass[1]
    assert mass[0] > mass[5] > mass[2]
    assert mass.sum() == pytest.approx(1.0)


def test_accumulate_top10_sums_per_token_and_accumulates_across_calls() -> None:
    """token ごとに重み和 1、呼出しをまたいで加算される。"""
    rng = np.random.default_rng(3)
    mass = np.zeros(EXPERTS)
    accumulate_top10(mass, rng.normal(size=(4, EXPERTS)))
    accumulate_top10(mass, rng.normal(size=(2, EXPERTS)))
    assert mass.sum() == pytest.approx(6.0)


def test_accumulate_top10_matches_reference_softmax() -> None:
    """上位 10 の softmax を直接計算した参照と一致する。"""
    rng = np.random.default_rng(7)
    logits = rng.normal(size=(1, EXPERTS))
    row = logits[0]
    order = sorted(range(EXPERTS), key=lambda i: (-row[i], i))[:10]
    vals = np.array([row[i] for i in order])
    ref = np.exp(vals - vals.max())
    ref = ref / ref.sum()
    mass = np.zeros(EXPERTS)
    accumulate_top10(mass, logits)
    np.testing.assert_allclose(mass[order], ref, rtol=1e-12)


@pytest.mark.parametrize(
    "logits",
    [np.zeros((1, 511)), np.zeros((0, EXPERTS)), np.full((1, EXPERTS), np.nan), np.zeros(EXPERTS)],
)
def test_accumulate_top10_blocks_bad_logits(logits: np.ndarray) -> None:
    """shape 違い・空・非有限・1次元は BLOCK する。"""
    with pytest.raises(BlockError):
        accumulate_top10(np.zeros(EXPERTS), logits)
