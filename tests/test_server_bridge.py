"""部品Eの転送・寿命・長さ契約をCPU toyで先行検証する。"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from vtrino_engine.config import VtrinoSettings
from vtrino_engine.errors import BlockError
from vtrino_engine.p2t import EXPERTS, LAYERS, toy_params
from vtrino_engine.p2t.turn_store import TurnStore
from vtrino_engine.server.contracts import (
    Completion,
    ForwardInput,
    RequestInfo,
    WorkerBridge,
    output_limit,
)


@pytest.fixture(scope="module")
def params() -> Any:
    """既存の決定的P2T重みを使う。"""
    return toy_params()


def request(**kwargs: Any) -> Any:
    """標準protocolの利用属性だけを持つ。"""
    values = {
        "chat_template_kwargs": None,
        "messages": [],
        "n": 1,
        "use_beam_search": False,
        "max_tokens": None,
        "max_completion_tokens": None,
    }
    values.update(kwargs)
    return SimpleNamespace(**values)


@pytest.mark.parametrize("a,b,expected", [(None, None, 65536), (16, None, 16), (65536, None, 65536), (999999, 4, 4)])
def test_output_limit(a: Any, b: Any, expected: int) -> None:
    """未指定は上限内の標準解決値、両方指定は標準と同じcompletion優先。"""
    assert output_limit(request(max_tokens=a, max_completion_tokens=b), 200000, VtrinoSettings()) == expected
    assert output_limit(request(), 17, VtrinoSettings()) == 17


@pytest.mark.parametrize("value", [65537, True, 0, -1])
def test_explicit_output_overflow_blocks_before_clamp(value: Any) -> None:
    """標準がcontext残量へ切り詰めても元の明示値を検査する。"""
    with pytest.raises(BlockError):
        output_limit(request(max_tokens=value), 1, VtrinoSettings())


def observe(bridge: WorkerBridge, item: ForwardInput, offset: float = 0) -> None:
    """prepare→全層観測→forward終了を標準runnerと同じ順に再現する。"""
    bridge.begin(item)
    for layer in range(LAYERS):
        logits = np.tile(np.arange(EXPERTS, dtype=np.float64), (len(item.tokens), 1)) + offset
        bridge.observe_layer(layer, logits)
    bridge.end()


def test_chunks_decode_complete_and_next_turn_cache(params: Any) -> None:
    """新規受付・chunk・decode・確定完了・次turnのcache照合を接続する。"""
    store = TurnStore(max_records=4)
    bridge = WorkerBridge(store, params, VtrinoSettings())
    bridge.accept(RequestInfo("a", (1, 2, 3, 4), "medium", False, 0, 10))
    observe(bridge, ForwardInput("a", 0, (1, 2)))
    assert len(store) == 0
    observe(bridge, ForwardInput("a", 2, (3, 4)))
    observe(bridge, ForwardInput("a", 4, (9,)))
    bridge.finish(Completion("a", "STOPPED", (9, 10)))
    assert len(store) == 1
    record = store.lookup((1, 2, 3, 4, 9, 10, 11), expects_past=True).matched_record
    assert record is not None
    np.testing.assert_allclose(record.cumulative_mass.sum(axis=1), 5)
    bridge.accept(RequestInfo("b", (1, 2, 3, 4, 9, 10, 11), "low", True, 4, 10))
    observe(bridge, ForwardInput("b", 4, (9, 10, 11)))
    bridge.finish(Completion("b", "LENGTH_CAPPED", (12,)))
    assert len(store) == 2
    assert store.incomplete_prefill_lookups == 0


def test_preempt_replay_retains_mass_and_decode_history(params: Any) -> None:
    """KV破棄後の再計算は絶対位置で除外し、完了まで同一flowを保持する。"""
    store = TurnStore(max_records=4)
    bridge = WorkerBridge(store, params, VtrinoSettings())
    info = RequestInfo("a", (1, 2, 3, 4), "xhigh", False, 0, 10)
    bridge.accept(info)
    observe(bridge, ForwardInput("a", 0, (1, 2, 3, 4)))
    observe(bridge, ForwardInput("a", 4, (9,)))
    flow = bridge.flows["a"]
    before = flow.prefill_mass.copy(), flow.decode_mass.copy()
    bridge.preempt("a")
    bridge.accept(info)
    bridge.begin(ForwardInput("a", 0, (1, 2, 3, 4, 9)))
    assert [(s.start, s.stop) for s in bridge.pool_spans()] == [(0, 4), (4, 5)]
    for layer in range(LAYERS):
        bridge.observe_layer(layer, np.zeros((5, EXPERTS)))
    bridge.end()
    np.testing.assert_array_equal(flow.prefill_mass, before[0])
    np.testing.assert_array_equal(flow.decode_mass, before[1])
    observe(bridge, ForwardInput("a", 5, (10,)))
    bridge.finish(Completion("a", "STOPPED", (9, 10, 11)))
    assert len(store) == 1
    record = store.lookup((1, 2, 3, 4, 9, 10, 11), expects_past=True).matched_record
    assert record is not None
    assert record.turn.decode_tokens == 2
    np.testing.assert_allclose(record.cumulative_mass.sum(axis=1), 6)


@pytest.mark.parametrize("status", ["CANCELLED", "FAILED", "IGNORED", "REPETITION"])
def test_non_success_never_commits(params: Any, status: str) -> None:
    """中断・失敗・loopは完了記録を作らない。"""
    store = TurnStore(max_records=4)
    bridge = WorkerBridge(store, params, VtrinoSettings())
    bridge.accept(RequestInfo("a", (1, 2), "xhigh", False, 0, 3))
    flow = bridge.flows["a"]
    bridge.finish(Completion("a", status, ()))
    assert flow.failure == status
    assert not bridge.flows and len(store) == 0


def test_gap_changed_replay_and_missing_layer_block(params: Any) -> None:
    """位置飛び・再計算token変更・観測層欠落を黙って通さない。"""
    bridge = WorkerBridge(TurnStore(max_records=2), params, VtrinoSettings())
    bridge.accept(RequestInfo("a", (1, 2, 3), "xhigh", False, 0, 3))
    with pytest.raises(BlockError):
        bridge.begin(ForwardInput("a", 1, (2,)))
    observe(bridge, ForwardInput("a", 0, (1, 2)))
    bridge.preempt("a")
    bridge.accept(RequestInfo("a", (1, 2, 3), "xhigh", False, 0, 3))
    with pytest.raises(BlockError):
        bridge.begin(ForwardInput("a", 0, (99,)))
    bridge.begin(ForwardInput("a", 0, (1, 2)))
    with pytest.raises(BlockError, match="all layers"):
        bridge.end()


def test_suspended_request_keeps_single_pool_ownership(params: Any) -> None:
    """保留中も所有権を維持し、別requestは受け付けず同一requestだけを再開する。"""
    store = TurnStore(max_records=4)
    bridge = WorkerBridge(store, params, VtrinoSettings())
    first = RequestInfo("a", (1, 2, 3, 4), "xhigh", False, 0, 3)
    bridge.accept(first)
    observe(bridge, ForwardInput("a", 0, (1, 2)))
    bridge.preempt("a")
    with pytest.raises(BlockError, match="one request at a time"):
        bridge.accept(RequestInfo("b", (5, 6), "low", False, 0, 3))
    bridge.accept(first)
    observe(bridge, ForwardInput("a", 0, (1, 2, 3, 4)))
    np.testing.assert_allclose(bridge.flows["a"].prefill_mass.sum(axis=1), 4)
    bridge.finish(Completion("a", "STOPPED", (8,)))
    assert len(store) == 1


@pytest.mark.parametrize("cached,max_tokens", [(0, 65537), (True, 3), (3, 3)])
def test_worker_rejects_invalid_request_limits(params: Any, cached: Any, max_tokens: int) -> None:
    """worker側もAPIを信頼せず上限・prefix cache境界を再検査する。"""
    bridge = WorkerBridge(TurnStore(max_records=2), params, VtrinoSettings())
    with pytest.raises(BlockError):
        bridge.accept(RequestInfo("a", (1, 2, 3), "xhigh", False, cached, max_tokens))
    assert not bridge.flows


def test_failure_drops_inflight_and_replay_nonfinite_is_rejected(params: Any) -> None:
    """新規観測をしない再計算にも有限性検査を行い、例外時は記録を破棄する。"""
    store = TurnStore(max_records=2)
    bridge = WorkerBridge(store, params, VtrinoSettings())
    info = RequestInfo("a", (1, 2), "xhigh", False, 0, 3)
    bridge.accept(info)
    observe(bridge, ForwardInput("a", 0, (1, 2)))
    flow = bridge.flows["a"]
    bridge.preempt("a")
    bridge.accept(info)
    bridge.begin(ForwardInput("a", 0, (1, 2)))
    with pytest.raises(BlockError):
        bridge.observe_layer(0, np.full((2, EXPERTS), np.nan))
    bridge.fail_all("toy runner例外")
    assert not bridge.flows and len(store) == 0
    assert flow.failure == "toy runner例外"
