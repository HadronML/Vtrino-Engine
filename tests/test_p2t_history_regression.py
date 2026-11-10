"""履歴の二重正規化を防ぐ回帰検査。合成入力と任意の実配布重みだけをCPUで使う。"""
from __future__ import annotations

import importlib
import importlib.util
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vtrino_vllm.p2t import (
    EXPERTS,
    LAYERS,
    EpisodeHistory,
    HistoryTurn,
    P2TParams,
    allocate_pool,
    causal_history,
    d1h_utility,
    load_hf_d1h,
    load_hf_p1s,
    mixed_utility,
    toy_params,
)


def _mass(tokens: int, index: int) -> np.ndarray:
    """長さと分布が異なるraw massを作り、層和の丸めもそのまま比較する。"""
    raw = np.random.default_rng(index).random((LAYERS, EXPERTS)) + 0.01
    return raw * (tokens / raw.sum(axis=1, keepdims=True))


def test_history_uses_raw_mass_per_token_across_turns() -> None:
    """学習正本の式raw mass/tokensと各turnのEMA、utility、poolが一致する。"""
    params = toy_params()
    state = EpisodeHistory()
    expected = np.zeros((LAYERS, EXPERTS), np.float64)
    turns: list[HistoryTurn] = []
    for index, tokens in enumerate((3, 19, 7)):
        mass = _mass(tokens, index)
        state.observe(tokens=tokens, mass=mass, token_ids=tuple(range(tokens)))
        demand = mass / tokens
        expected = demand if not turns else 0.5 * demand + 0.5 * expected
        turns.append(HistoryTurn(index, tokens, tuple(range(tokens)), mass))
        np.testing.assert_array_equal(state.history, expected)
        actual, has = causal_history(index + 1, tuple(reversed(turns)))
        assert has
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(d1h_utility(mass, "xhigh", actual, has, params),
                                      d1h_utility(mass, "xhigh", expected, True, params))
        np.testing.assert_array_equal(allocate_pool(mixed_utility(mass, "xhigh", actual, has, params), 6300),
                                      allocate_pool(mixed_utility(mass, "xhigh", expected, True, params), 6300))


def test_toy_history_matches_training_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    """学習側の実クラスとも合成3turnで一致する。正本が無いCIでは理由付きskip。"""
    source = Path(__file__).resolve().parents[2] / "Vtrino-V1-Flash" / "src"
    if not source.is_dir():
        pytest.skip("隣接する学習正本が無いため式の常時検査のみ実施")
    monkeypatch.syspath_prepend(str(source))
    reference = importlib.import_module("vtrino.analysis.prouter_history_router")
    ours, theirs = EpisodeHistory(), reference.EpisodeHistory()
    for index, tokens in enumerate((3, 19, 7)):
        mass = _mass(tokens, index)
        ids = list(range(tokens))
        ours.observe(tokens=tokens, mass=mass, token_ids=tuple(ids))
        theirs.observe({"tokens": tokens, "selected_router_mass_sum": mass}, ids)
        np.testing.assert_array_equal(ours.history, theirs.history)
        assert ours.has == theirs.has


@pytest.mark.skipif(not os.environ.get("VTRINO_P2T_HF_ROOT"), reason="VTRINO_P2T_HF_ROOT 未指定（実配布重みopt-in）")
def test_real_multiturn_history_utility_and_pool_match_hf() -> None:
    """履歴を両実装で独立に更新し、実D1Hのraw/混合utilityと6300/8154 poolをビット比較する。"""
    root = Path(os.environ["VTRINO_P2T_HF_ROOT"])
    spec = importlib.util.spec_from_file_location("hf_history_regression", root / "D1H" / "inference.py")
    assert spec is not None and spec.loader is not None
    hf: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hf)
    router = hf.HistoryRouter(root / "D1H")
    params = P2TParams(load_hf_p1s(root / "P1s"), load_hf_d1h(root / "D1H"))
    ours, theirs = EpisodeHistory(), hf.EpisodeHistory()
    for index, tokens in enumerate((3, 19, 7)):
        mass = _mass(tokens, index)
        for effort in ("low", "medium", "non-thinking", "xhigh"):
            np.testing.assert_array_equal(d1h_utility(mass, effort, ours.history, ours.has, params),
                                          router.utility(mass, effort, theirs.history, theirs.has))
            utility = mixed_utility(mass, effort, ours.history, ours.has, params)
            expected = router.mixed_utility(mass, effort, theirs.history, theirs.has)
            np.testing.assert_array_equal(utility, expected)
            for budget in (6300, 8154):
                np.testing.assert_array_equal(allocate_pool(utility, budget), hf.allocate_pool(expected, budget))
        ours.observe(tokens=tokens, mass=mass, token_ids=tuple(range(tokens)))
        theirs.observe({"tokens": tokens, "selected_router_mass_sum": mass}, list(range(tokens)))
        np.testing.assert_array_equal(ours.history, theirs.history)
        assert ours.has == theirs.has
