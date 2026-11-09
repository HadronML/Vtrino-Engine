"""mask 前 logits の観測（静的 buffer）と、`RoutingBackend` への受け渡し（部品B4、CUDA graph 対応の形）。

- 観測は `StaticObserver.observe` で `buffer[layer, :rows].copy_(logits)` だけを行う（graph の capture に残せる device 操作）。
  rows は呼出し時の logits の行数（graph では capture 時の定数）。dummy run・capture では begin が無くても copy する
  （capture された graph が観測を含むため）。
- 実 step の bookkeeping（層の重複・欠落、行数の検査）は begin〜readback の間だけ行う。
- `ObserverFeed` は `RoutingBackend`（prepare・finish）を満たす。prepare で「pool の切替え → 観測の token 数 → backend の対象」の
  順に固定する（すべて graph の外）。finish で違反 counter を検査し、buffer を読んで backend へ渡す。
- 有限性の検査は readback 時に行う（graph 内では同期を避けるため hook の検査を外す）。
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
import torch

from vtrino_vllm.errors import BlockError
from vtrino_vllm.p2t import EXPERTS, LAYERS
from vtrino_vllm.routed_switch import PoolSwitcher
from vtrino_vllm.server_bridge import WorkerBridge
from vtrino_vllm.vllm_marlin import read_violations
from vtrino_vllm.vllm_mask import PoolKey


class _Backend(Protocol):
    """ObserverFeed が使う backend の形（P2TRoutingBackend と同じ）。"""

    def prepare(self, bridge: WorkerBridge) -> None:
        """graph の外で対象を固定する。"""
        ...

    def stage_layer(self, layer: int, logits: np.ndarray) -> None:
        """層の観測を一時保持する。"""
        ...

    def finish(self, bridge: WorkerBridge) -> None:
        """全層を bridge へ渡し終える。"""
        ...


class StaticObserver:
    """層×最大行数×expert の静的 buffer（float32）。`MaskObserver` を満たす。"""

    def __init__(self, *, max_tokens: int, device: torch.device | str, layers: int = LAYERS, experts: int = EXPERTS) -> None:
        """buffer を確保する。max_tokens（vLLM の max_num_batched_tokens）を超える forward は BLOCK する。"""
        if max_tokens <= 0:
            raise BlockError("BLOCK 観測 buffer の token 数は正が必要")
        self._layers, self._experts, self._max = layers, experts, max_tokens
        self._buffer = torch.zeros((layers, max_tokens, experts), dtype=torch.float32, device=device)
        self._n = 0
        self._active = False
        self._rows: dict[int, int] = {}

    @property
    def buffer(self) -> torch.Tensor:
        """静的 buffer 本体（アドレスは固定）。"""
        return self._buffer

    def begin(self, n: int) -> None:
        """実 step の観測を開く（graph の外）。n は request の forward 行数（padding を含まない）。"""
        if not 0 < n <= self._max:
            raise BlockError(f"BLOCK 観測 token 数が範囲外: {n} は 1..{self._max}")
        self._n = n
        self._active = True
        self._rows = {}

    def observe(self, layer: int, logits: torch.Tensor) -> None:
        """層 layer の mask 前 logits（rows×expert、rows は padding を含む）を buffer へ copy する。

        copy は begin の有無によらず行う（dummy run・graph capture が観測を含むため）。bookkeeping は実 step の間だけ。
        """
        if not 0 <= layer < self._layers:
            raise BlockError("BLOCK 観測層が範囲外")
        if logits.dim() != 2 or logits.shape[1] != self._experts or not 0 < logits.shape[0] <= self._max:
            raise BlockError(f"BLOCK 観測 logits の形が不正: {tuple(logits.shape)}")
        rows = int(logits.shape[0])
        self._buffer[layer, :rows].copy_(logits.to(torch.float32))
        if self._active:
            if layer in self._rows:
                raise BlockError("BLOCK 観測層の重複")
            if rows < self._n:
                raise BlockError(f"BLOCK 観測行数が request の行数より少ない: {rows} < {self._n}")
            self._rows[layer] = rows

    def readback(self) -> np.ndarray:
        """全層の観測を CPU へ読む（graph の外・同期を伴う）。欠けた層・非有限は BLOCK。"""
        if not self._active:
            raise BlockError("BLOCK 観測を開いていない readback")
        if set(self._rows) != set(range(self._layers)):
            raise BlockError(f"BLOCK 観測されていない層がある: {sorted(set(range(self._layers)) - set(self._rows))}")
        out = self._buffer[:, : self._n].detach().cpu().numpy().astype(np.float64, copy=True)
        if not np.isfinite(out).all():
            raise BlockError("BLOCK 観測 logits が非有限（readback で検出）")
        return out

    def end(self) -> None:
        """実 step の観測を閉じる（readback の後）。"""
        self._active = False
        self._rows = {}


class ObserverFeed:
    """`RoutingBackend` の実装。pool の切替え・観測の受け渡し・違反 counter の検査を forward の境界（graph の外）で行う。"""

    def __init__(self, backend: _Backend, observer: StaticObserver, switcher: PoolSwitcher, violations: torch.Tensor) -> None:
        """backend（P2TRoutingBackend）・静的観測・pool 切替え・pool 外違反の counter（int64 の 0 次元）を受け取る。"""
        self._backend = backend
        self._observer = observer
        self._switcher = switcher
        self._violations = violations

    def prepare(self, bridge: WorkerBridge) -> None:
        """graph の外で、pool を切り替え（必要なら転送の完了を待つ）、観測の token 数と backend の対象を固定する。"""
        spans = bridge.pool_spans()
        self._switcher.apply_for_spans(spans, PoolKey(bridge.active_request_id(), "step"))
        self._observer.begin(max(span.stop for span in spans))
        self._backend.prepare(bridge)

    def finish(self, bridge: WorkerBridge) -> None:
        """forward の後（graph の外）で違反を検査し、静的 buffer を読んで全層を backend へ渡してから finish する。"""
        try:
            read_violations(self._violations)
            values = self._observer.readback()
            for layer in range(values.shape[0]):
                self._backend.stage_layer(layer, values[layer])
            self._backend.finish(bridge)
        finally:
            self._violations.zero_()
            self._observer.end()
