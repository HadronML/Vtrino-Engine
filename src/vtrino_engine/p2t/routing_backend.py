"""部品E の RoutingBackend の実装（部品B2）。P1s（prefill）と D1（decode）を配布形式 F の `prouter/` から読み、観測と pool を結ぶ。

- `prepare(bridge)`: forward の前（graph 外）に、bridge の pool 区間を mask 用の device tensor へ書く。
  区間が prefill と decode を跨ぐ場合は、行ごとに pool を選ぶ（初回制限: 同時 batch は1 request のみ）。
- `finish(bridge)`: 全層の mask 前観測を bridge.observe_layer へ渡し終える（グラフ内の観測を device から回収）。

CPU では torch の代わりに numpy の観測を直接渡せる（`observe_all`）。実 device の集約は GPU で確認する。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from vtrino_engine.errors import BlockError
from vtrino_engine.p2t import EXPERTS, LAYERS, P2TParams, load_hf_d1, load_hf_p1s
from vtrino_engine.server.contracts import WorkerBridge


def load_prouter_params(prouter_root: Path) -> P2TParams:
    """配布形式 F の `prouter/P1s`（prefill）と `prouter/D1`（decode）を読み、検査付きの P2TParams を返す。

    D1H は配布に入れない。D1 が無い（旧 D1H だけの配布）場合は理由付きで BLOCK する（黙って D1H へ退避しない）。
    """
    if not (prouter_root / "P1s").is_dir():
        raise BlockError("BLOCK prouter/P1s is missing")
    if not (prouter_root / "D1").is_dir():
        raise BlockError("BLOCK prouter/D1 (PromptRouter-D1) is missing; a D1H-only distribution is not accepted")
    return P2TParams(p1s=load_hf_p1s(prouter_root / "P1s"), d1h=None, d1=load_hf_d1(prouter_root / "D1"))


class P2TRoutingBackend:
    """RoutingBackend の実装。CPU では mask 前観測を直接受け、GPU では device の集約を渡す。"""

    def __init__(self) -> None:
        """観測の対象（bridge）は prepare で固定する。"""
        self._bridge: WorkerBridge | None = None
        self._prepared_spans: tuple[Any, ...] = ()
        self._pending_layers: dict[int, np.ndarray] = {}

    def prepare(self, bridge: WorkerBridge) -> None:
        """graph 外で、bridge の pool 区間を固定し、観測の対象を設定する。"""
        self._bridge = bridge
        self._prepared_spans = bridge.pool_spans()
        self._pending_layers = {}

    def stage_layer(self, layer: int, logits: np.ndarray) -> None:
        """層 layer の mask 前 logits（paddingを除く）を一時的に保持する。全層揃うまで bridge へは渡さない。"""
        if self._bridge is None:
            raise BlockError("BLOCK observation before prepare")
        if not 0 <= layer < LAYERS or layer in self._pending_layers:
            raise BlockError("BLOCK observed layer out of range or duplicated")
        if logits.shape[1] != EXPERTS:
            raise BlockError("BLOCK observed logits expert width mismatch")
        self._pending_layers[layer] = np.asarray(logits)

    def finish(self, bridge: WorkerBridge) -> None:
        """全層の mask 前観測を bridge へ渡し終える。欠けた層があれば BLOCK（部分観測を黙って通さない）。"""
        if bridge is not self._bridge:
            raise BlockError("BLOCK prepare and finish bridge mismatch")
        if set(self._pending_layers) != set(range(LAYERS)):
            missing = sorted(set(range(LAYERS)) - set(self._pending_layers))
            raise BlockError(f"BLOCK layers without observation: {missing}")
        for layer in range(LAYERS):
            bridge.observe_layer(layer, self._pending_layers[layer])
        self._pending_layers = {}
        self._bridge = None
