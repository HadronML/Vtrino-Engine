"""PromptRouter-D1（decode の router）と P1s の区間入力の検査。CPU・toy 重み・opt-in の実配布。

- D1 の式は HF 配布 `PromptRouter-D1/inference.py` と同じ（prior[effort] + 層ごとの ridge、入力は prompt 全体の mass の L1 正規化の sqrt）。
  opt-in（`VTRINO_P2T_HF_ROOT` に hf-prouter の root を与えた時）は、同梱 inference.py と utility・pool をビット比較する。
- P1s の入力は、TurnStore の token prefix 一致で区間に切り替える（2 turn 目以降は新しい区間の token だけ）。
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

from vtrino_engine.p2t import (
    EFFORTS,
    EXPERTS,
    LAYERS,
    MIN_K,
    HistoryTurn,
    P2TParams,
    allocate_pool,
    d1_utility,
    load_hf_d1,
    prefill_pool,
    toy_params,
)
from vtrino_engine.p2t.request_flow import RequestFlow
from vtrino_engine.p2t.turn_store import TurnRecord, TurnStore

BUDGET = 5500


@pytest.fixture(scope="module")
def params() -> P2TParams:
    return toy_params()


def _mass(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.random((LAYERS, EXPERTS)) * 3.0


def test_d1_utility_matches_an_independent_transcription_of_the_export_formula(params: P2TParams) -> None:
    """D1 の utility は HF inference.py の式（prior[effort] + einsum(z, W)、z = [sqrt(L1 mass), effort one-hot, bias]）と一致する。"""
    d1 = params.d1
    assert d1 is not None
    for effort in EFFORTS:
        mass = _mass(3)
        x = mass / mass.sum(1, keepdims=True)
        meta = np.zeros(len(EFFORTS) + 1)
        meta[EFFORTS.index(effort)] = 1.0
        meta[-1] = 1.0
        z = np.concatenate([np.sqrt(x), np.tile(meta, (LAYERS, 1))], axis=1)
        expected = d1.prior[EFFORTS.index(effort)] + np.einsum("li,lie->le", z, d1.weights.astype(np.float64), optimize=False)
        np.testing.assert_array_equal(d1_utility(mass, effort, params), expected)


def test_d1_has_no_history_input_so_the_same_prompt_mass_gives_the_same_pool(params: P2TParams) -> None:
    """decode の pool は prompt 全体の mass と effort だけで決まる（過去 turn の有無・別モデルの turn に依らない）。"""
    store = TurnStore(max_records=4)
    prompt = tuple(range(1, 40))
    f1 = RequestFlow("a", store, params, prompt=prompt, effort="xhigh", cached_tokens=0, expects_past=False, budget=BUDGET)
    f2 = RequestFlow("b", store, params, prompt=prompt, effort="xhigh", cached_tokens=0, expects_past=True, budget=BUDGET)
    assert f1.has is False and f2.has is False
    f1.prefill_mass[:] = _mass(5)
    f2.prefill_mass[:] = _mass(5)
    d1 = d1_utility(_mass(5), "xhigh", params)
    expected = allocate_pool(d1, BUDGET, MIN_K)
    np.testing.assert_array_equal(allocate_pool(d1_utility(f1.prefill_mass, "xhigh", params), BUDGET, MIN_K), expected)
    np.testing.assert_array_equal(allocate_pool(d1_utility(f2.prefill_mass, "xhigh", params), BUDGET, MIN_K), expected)


def test_d1_pool_has_exact_budget_and_per_layer_minimum(params: P2TParams) -> None:
    """D1 の pool は予算 5,500 を正確に満たし、各層 K≥10 を確保する。"""
    pool = allocate_pool(d1_utility(_mass(7), "medium", params), BUDGET, MIN_K)
    assert int(pool.sum()) == BUDGET
    assert int(pool.sum(axis=1).min()) >= MIN_K


def test_real_d1_matches_the_shipped_inference_bit_for_bit() -> None:
    """opt-in: 配布の D1（hf-prouter/D1）の utility・pool が同梱 inference.py とビット一致する。"""
    root_env = os.environ.get("VTRINO_P2T_HF_ROOT")
    if not root_env:
        pytest.skip("VTRINO_P2T_HF_ROOT が未指定（実配布の D1 の検査は opt-in）")
    root = Path(root_env)
    spec = importlib.util.spec_from_file_location("hf_d1", root / "D1" / "inference.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    hf = module.DecodeRouter(root / "D1")
    d1 = load_hf_d1(root / "D1")
    params = P2TParams(p1s=toy_params().p1s, d1h=toy_params().d1h, d1=d1)
    for seed, effort in ((1, "low"), (2, "xhigh")):
        mass = _mass(seed)
        np.testing.assert_array_equal(d1_utility(mass, effort, params), hf.utility(mass, effort))
        np.testing.assert_array_equal(allocate_pool(d1_utility(mass, effort, params), BUDGET, MIN_K), hf.pool(mass, effort))


def test_p1s_input_is_the_whole_prompt_for_the_first_turn(params: P2TParams) -> None:
    """過去 turn が無い request は prompt 全体を P1s に入れる。"""
    store = TurnStore(max_records=4)
    prompt = tuple(range(10, 30))
    flow = RequestFlow("t1", store, params, prompt=prompt, effort="xhigh", cached_tokens=0, expects_past=False, budget=BUDGET)
    assert flow.p1s_source == "full" and flow.p1s_input_tokens == len(prompt)
    np.testing.assert_array_equal(flow.prefill_pool, prefill_pool(prompt, "xhigh", params, budget=BUDGET))


def test_p1s_input_is_only_the_new_segment_after_a_matching_prefix(params: P2TParams) -> None:
    """前 turn の記録の prefix と一致すれば、P1s に入るのは新しく来た区間の token だけ（一致しなければ全体）。"""
    store = TurnStore(max_records=4)
    first = tuple(range(10, 30))
    record = TurnRecord(
        turn_id="t1",
        prefix=np.asarray(first, dtype=np.int64),
        past_ids=(),
        turn=HistoryTurn(0, 2, (1, 2, 3), np.full((LAYERS, EXPERTS), 2.0 / EXPERTS)),
        cumulative_mass=np.full((LAYERS, EXPERTS), len(first) / EXPERTS),
        cumulative_tokens=len(first),
        cumulative_observed_tokens=len(first),
    )
    store.commit(record)
    second = (*first, 7, 8, 9)
    flow = RequestFlow("t2", store, params, prompt=second, effort="xhigh", cached_tokens=len(first), expects_past=True, budget=BUDGET)
    assert flow.p1s_source == "segment" and flow.p1s_input_tokens == 3
    np.testing.assert_array_equal(flow.prefill_pool, prefill_pool((7, 8, 9), "xhigh", params, budget=BUDGET))
    diverged = (*first[:5], 99, *first[6:], 7)
    other = RequestFlow("t3", store, params, prompt=diverged, effort="xhigh", cached_tokens=0, expects_past=True, budget=BUDGET)
    assert other.p1s_source == "full" and other.p1s_input_tokens == len(diverged)
