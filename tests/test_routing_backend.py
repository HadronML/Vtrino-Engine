"""P2TRoutingBackend（部品B2 の RoutingBackend 実装）の検査。CPU・toy 重み・実 WorkerBridge を使う。

- P1s/D1H は配布形式 F の `prouter/` から読む（実配布が無い環境では toy の HF 形式 dir を書いて検査する）。
- 観測は全 48 層が揃ってから bridge へ渡す。欠けた層・重複層・shape 違いは BLOCK。
- prepare は bridge と一致する finish にだけ応じる（別 bridge への観測は BLOCK）。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from vtrino_engine.config import VtrinoSettings
from vtrino_engine.errors import BlockError
from vtrino_engine.p2t import EXPERTS, LAYERS, toy_params
from vtrino_engine.p2t.routing_backend import P2TRoutingBackend
from vtrino_engine.p2t.turn_store import TurnStore
from vtrino_engine.server.contracts import ForwardInput, RequestInfo, WorkerBridge


@pytest.fixture(scope="module")
def params() -> Any:
    """既存の決定的 toy 重み。"""
    return toy_params()


def _bridge_with_forward(params: Any) -> WorkerBridge:
    """1 request（prefill 4 token）の forward を開始した bridge を作る。"""
    bridge = WorkerBridge(TurnStore(max_records=4), params, VtrinoSettings())
    prompt = tuple(range(1, 5))
    bridge.accept(RequestInfo("r1", prompt, "low", False, 0, 4))
    bridge.begin(ForwardInput("r1", 0, prompt))
    return bridge


def test_prepare_then_finish_passes_all_layers_to_bridge(params: Any) -> None:
    """全層を stage した後の finish で、bridge の観測へ全層が渡る（順序は層番号の昇順）。"""
    bridge = _bridge_with_forward(params)
    backend = P2TRoutingBackend()
    backend.prepare(bridge)
    rng = np.random.default_rng(0)
    for layer in range(LAYERS):
        backend.stage_layer(layer, rng.standard_normal((4, EXPERTS)))
    seen: list[int] = []
    original = bridge.observe_layer

    def record(layer: int, logits: np.ndarray) -> None:
        seen.append(layer)
        original(layer, logits)

    bridge.observe_layer = record  # type: ignore[method-assign]
    backend.finish(bridge)
    assert seen == list(range(LAYERS))


def test_finish_blocks_when_a_layer_is_missing(params: Any) -> None:
    """欠けた層があれば finish は BLOCK（部分観測を黙って通さない）。"""
    bridge = _bridge_with_forward(params)
    backend = P2TRoutingBackend()
    backend.prepare(bridge)
    for layer in range(LAYERS - 1):
        backend.stage_layer(layer, np.zeros((4, EXPERTS)))
    with pytest.raises(BlockError, match="without observation"):
        backend.finish(bridge)


def test_stage_blocks_duplicate_layer_and_wrong_width(params: Any) -> None:
    """層の重複・expert 幅違いは BLOCK。"""
    bridge = _bridge_with_forward(params)
    backend = P2TRoutingBackend()
    backend.prepare(bridge)
    backend.stage_layer(0, np.zeros((4, EXPERTS)))
    with pytest.raises(BlockError):
        backend.stage_layer(0, np.zeros((4, EXPERTS)))
    with pytest.raises(BlockError):
        backend.stage_layer(1, np.zeros((4, EXPERTS - 1)))
    with pytest.raises(BlockError):
        backend.stage_layer(LAYERS, np.zeros((4, EXPERTS)))


def test_stage_before_prepare_is_blocked() -> None:
    """prepare の前の観測は BLOCK。"""
    backend = P2TRoutingBackend()
    with pytest.raises(BlockError):
        backend.stage_layer(0, np.zeros((1, EXPERTS)))


def test_finish_with_another_bridge_is_blocked(params: Any) -> None:
    """prepare と違う bridge で finish すると BLOCK（別 request の観測へ混ぜない）。"""
    bridge = _bridge_with_forward(params)
    other = _bridge_with_forward(params)
    backend = P2TRoutingBackend()
    backend.prepare(bridge)
    for layer in range(LAYERS):
        backend.stage_layer(layer, np.zeros((4, EXPERTS)))
    with pytest.raises(BlockError, match="mismatch"):
        backend.finish(other)


def test_finish_clears_state_so_second_finish_is_blocked(params: Any) -> None:
    """finish の後は状態を捨てる。もう一度の finish は prepare が無いので BLOCK。"""
    bridge = _bridge_with_forward(params)
    backend = P2TRoutingBackend()
    backend.prepare(bridge)
    for layer in range(LAYERS):
        backend.stage_layer(layer, np.zeros((4, EXPERTS)))
    backend.finish(bridge)
    with pytest.raises(BlockError):
        backend.finish(bridge)
