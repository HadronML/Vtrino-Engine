"""部品A3 の累積観測と template 写像を CPU の決定的 logit で検証する。"""

from __future__ import annotations

import logging
from dataclasses import replace

import numpy as np
import pytest

from vtrino_engine.errors import BlockError
from vtrino_engine.p2t import EXPERTS, LAYERS, P2TParams, toy_params
from vtrino_engine.p2t.effort import effort_from_chat_kwargs
from vtrino_engine.p2t.request_flow import RequestFlow
from vtrino_engine.p2t.routing_observe import accumulate_top10
from vtrino_engine.p2t.turn_store import TurnRecord, TurnStore

BUDGET = LAYERS * 10 + 1200


@pytest.fixture(scope="module")
def params() -> P2TParams:
    """既存の toy 重みを使う。"""
    return toy_params()


def _flow(store: TurnStore, params: P2TParams, prompt: tuple[int, ...], cached: int, index: int) -> RequestFlow:
    """同じ effort の request を作る。"""
    return RequestFlow(
        str(index), store, params, prompt=prompt, effort="xhigh", cached_tokens=cached, expects_past=index > 0, budget=BUDGET
    )


def _forward(flow: RequestFlow, positions: tuple[int, ...], token: int | None = None, *, shift: float = 0) -> None:
    """絶対位置ごとに同じ mask 前 logit を返す（shift は再計算分の変化を模擬）。"""
    flow.begin_forward(len(positions), None if token is None else (token,), token_positions=positions if token is None else None)
    for layer in range(LAYERS):
        x = np.sin(np.asarray(positions)[:, None] * 0.37 + np.arange(EXPERTS)[None, :] * 0.17 + layer + shift)
        flow.observe_layer(layer, x)
    flow.end_forward()


def _conversation(params: P2TParams, mode: str) -> tuple[list[np.ndarray], list[TurnRecord]]:
    """3 turn を cache 無し・完全 cache・端数 block 再計算で流す。"""
    store = TurnStore(8)
    prompt = (1, 2, 3, 4, 5)
    masses = []
    records = []
    for index in range(3):
        covered = 0 if not records else records[-1].cumulative_tokens
        cached = 0 if mode == "none" else covered if mode == "exact" else covered // 4 * 4
        flow = _flow(store, params, prompt, cached, index)
        # 境界を跨ぐ chunk と、記録内だけの chunk の双方を通す。
        chunk = len(prompt) if mode == "none" else 2
        for start in range(cached, len(prompt), chunk):
            _forward(flow, tuple(range(start, min(start + chunk, len(prompt)))))
        # 記録を使わない独立した全 prompt 一括集約とも比較する（経路同士だけの比較にしない）。
        reference = np.zeros((LAYERS, EXPERTS), np.float64)
        for layer in range(LAYERS):
            logits = np.sin(np.arange(len(prompt))[:, None] * 0.37 + np.arange(EXPERTS)[None, :] * 0.17 + layer)
            accumulate_top10(reference[layer], logits)
        np.testing.assert_allclose(flow.prefill_mass, reference, rtol=1e-12, atol=1e-12)
        masses.append(flow.prefill_mass.copy())
        np.testing.assert_allclose(flow.prefill_mass.sum(axis=1), len(prompt))
        generated = (50 + index, 60 + index, 99)
        for offset, token in enumerate(generated[:-1]):
            _forward(flow, (len(prompt) + offset,), token)
        record = flow.complete(generated=generated)
        assert record.cumulative_tokens == len(record.prefix) == len(prompt) + len(generated) - 1
        assert record.cumulative_observed_tokens == record.cumulative_tokens
        np.testing.assert_allclose(record.cumulative_mass, flow.prefill_mass + flow.decode_mass)
        np.testing.assert_allclose(record.cumulative_mass.sum(axis=1), len(record.prefix))
        np.testing.assert_array_equal(record.turn.mass, flow.decode_mass)
        # 同じcausal_historyの呼出し同士ではなく、学習正本のraw mass/tokensを独立に畳む。
        expected = np.zeros((LAYERS, EXPERTS), np.float64)
        for prior_index, prior in enumerate(records):
            demand = prior.turn.mass / prior.turn.decode_tokens
            expected = demand if prior_index == 0 else 0.5 * demand + 0.5 * expected
        np.testing.assert_array_equal(flow.history, expected)
        records.append(record)
        prompt = prompt + generated + (70 + index, 80 + index)
    return masses, records


@pytest.mark.parametrize("mode", ["exact", "block"])
def test_cache_and_no_cache_have_same_d1h_input(params: P2TParams, mode: str) -> None:
    """同一 logit の全 prompt 一括観測と各 cache 経路の D1H 入力が一致する。"""
    reference, records = _conversation(params, "none")
    actual, cached_records = _conversation(params, mode)
    for a, b in zip(reference, actual, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
    for a, b in zip(records, cached_records, strict=True):
        np.testing.assert_allclose(a.cumulative_mass, b.cumulative_mass, rtol=1e-12, atol=1e-12)


def _first(store: TurnStore, params: P2TParams) -> TurnRecord:
    """最終生成 token は未 forward のまま完了する。"""
    flow = _flow(store, params, (1, 2, 3, 4, 5), 0, 0)
    _forward(flow, (0, 1, 2, 3, 4))
    _forward(flow, (5,), 50)
    return flow.complete(generated=(50, 99))


def test_recomputed_prefix_does_not_change_mass(params: P2TParams) -> None:
    """記録内の再計算 logit が変わっても、その分は再加算しない。"""
    store = TurnStore(8)
    record = _first(store, params)
    flow = _flow(store, params, (1, 2, 3, 4, 5, 50, 99, 70), 4, 1)
    _forward(flow, (4, 5), shift=100)
    np.testing.assert_array_equal(flow.prefill_mass, record.cumulative_mass)
    _forward(flow, (6, 7))
    np.testing.assert_allclose(flow.prefill_mass.sum(axis=1), 8)


def test_cache_without_record_is_counted_and_not_blocked(params: P2TParams, caplog: pytest.LogCaptureFixture) -> None:
    """記録だけ退避された cache hit は部分観測と警告を残し D1H を決める。"""
    store = TurnStore(8)
    with caplog.at_level(logging.WARNING):
        flow = _flow(store, params, (1, 2, 3, 4, 5), 3, 1)
    assert not flow.has
    assert store.incomplete_prefill_lookups == 1
    assert "whole prompt" in caplog.text
    _forward(flow, (3, 4))
    assert flow.decode_pool is not None
    np.testing.assert_allclose(flow.prefill_mass.sum(axis=1), 2)
    record = flow.complete(generated=(99,))
    assert record.cumulative_tokens == 5
    assert record.cumulative_observed_tokens == 2
    # 不完全な記録を完全な累積として扱わず、cache 無しなら全体観測を回復する。
    second = _flow(store, params, (1, 2, 3, 4, 5, 99, 70), 0, 2)
    _forward(second, tuple(range(7)))
    np.testing.assert_allclose(second.prefill_mass.sum(axis=1), 7)
    assert second.complete(generated=(99,)).cumulative_observed_tokens == 7


def test_partial_cumulative_is_not_promoted_to_complete(params: P2TParams) -> None:
    """部分観測は次 turn でも明示し、cache が進んだ場合は取得済み mass を失わない。"""
    store = TurnStore(8)
    first = _flow(store, params, (1, 2, 3, 4, 5), 3, 1)
    _forward(first, (3, 4))
    record = first.complete(generated=(99,))
    second = _flow(store, params, (1, 2, 3, 4, 5, 99, 70), 5, 2)
    np.testing.assert_array_equal(second.prefill_mass, record.cumulative_mass)
    _forward(second, (5, 6))
    np.testing.assert_allclose(second.prefill_mass.sum(axis=1), 4)
    assert store.incomplete_prefill_lookups == 2
    assert second.complete(generated=(99,)).cumulative_observed_tokens == 4


def test_cache_longer_than_record_reports_gap(params: P2TParams, caplog: pytest.LogCaptureFixture) -> None:
    """cache が記録の観測範囲より先に進んだ場合も未観測区間を黙って完全にしない。"""
    store = TurnStore(8)
    _first(store, params)  # 6 token を観測済み。
    with caplog.at_level(logging.WARNING):
        flow = _flow(store, params, (1, 2, 3, 4, 5, 50, 99, 70, 80), 8, 1)
    _forward(flow, (8,))
    np.testing.assert_allclose(flow.prefill_mass.sum(axis=1), 7)
    assert store.incomplete_prefill_lookups == 1
    assert "2 cached tokens" in caplog.text
    assert flow.complete(generated=(99,)).cumulative_observed_tokens == 7


def test_recomputed_prefix_still_checks_bad_logits(params: P2TParams) -> None:
    """加算対象外の token も shape・非有限の検査は維持する。"""
    store = TurnStore(8)
    _first(store, params)
    flow = _flow(store, params, (1, 2, 3, 4, 5, 50, 99), 4, 1)
    flow.begin_forward(2, token_positions=(4, 5))
    logits = np.zeros((2, EXPERTS))
    logits[0, 0] = np.nan
    with pytest.raises(BlockError):
        flow.observe_layer(0, logits)


def test_broken_history_still_reuses_complete_cumulative(params: P2TParams) -> None:
    """decode 履歴の鎖が退避されても一致記録の完全な累積 mass は使える。"""
    store = TurnStore(2)
    first = _first(store, params)
    second = _flow(store, params, (1, 2, 3, 4, 5, 50, 99, 70), 6, 1)
    _forward(second, (6, 7))
    record = second.complete(generated=(99,))
    store._records.pop(first.turn_id)
    third = _flow(store, params, tuple(record.prefix.tolist()) + (99, 80), len(record.prefix), 2)
    assert not third.has
    _forward(third, (8, 9))
    np.testing.assert_allclose(third.prefill_mass.sum(axis=1), 10)
    assert store.incomplete_prefill_lookups == 0


@pytest.mark.parametrize("positions", [None, (0,), (1, 0), (0, 0), (0, 2), (True, 1), (-1, 0)])
def test_prefill_positions_fail_closed(params: P2TParams, positions: tuple[int, ...] | None) -> None:
    """欠落・shape・重複・順序・型・範囲外の位置を拒否する。"""
    flow = _flow(TurnStore(2), params, (1, 2), 0, 0)
    with pytest.raises(BlockError):
        flow.begin_forward(2, token_positions=positions)
    _forward(flow, (0, 1))  # 失敗した begin は状態を変えない。


def test_cumulative_schema_and_copy(params: P2TParams) -> None:
    """累積値は独立・read-only、prefix 長・観測数・shape・非有限の不整合は BLOCK。"""
    record = _first(TurnStore(2), params)
    assert not record.cumulative_mass.flags.writeable
    mass = record.cumulative_mass.copy()
    clone = replace(record, cumulative_mass=mass)
    mass[:] = 0
    np.testing.assert_array_equal(clone.cumulative_mass, record.cumulative_mass)
    bad = record.cumulative_mass.copy()
    bad[0, 0] = np.nan
    for kwargs in [
        {"cumulative_tokens": len(record.prefix) + 1},
        {"cumulative_observed_tokens": -1},
        {"cumulative_mass": np.zeros((1, EXPERTS))},
        {"cumulative_mass": bad},
        {"cumulative_mass": -record.cumulative_mass},
        {"cumulative_observed_tokens": 0},
    ]:
        with pytest.raises(BlockError):
            replace(record, **kwargs)


@pytest.mark.parametrize("effort", ["low", "medium", "xhigh", "high", "non-thinking", None, 3, {"bad": True}])
def test_non_thinking_ignores_effort_and_logs(effort: object, caplog: pytest.LogCaptureFixture) -> None:
    """template と同じく false のときは値を検証せず無視し、その事実をログに残す。"""
    with caplog.at_level(logging.INFO, logger="vtrino_engine.p2t.effort"):
        result = effort_from_chat_kwargs({"enable_thinking": False, "reasoning_effort": effort})
    assert result == "non-thinking"
    assert "reasoning_effort" in caplog.text and "ignore reasoning_effort" in caplog.text
