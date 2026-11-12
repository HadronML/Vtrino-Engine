"""単一requestの寿命・観測・終了を扱う共通契約。HTTP/計算backend非依存。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from vtrino_engine.config import VtrinoSettings
from vtrino_engine.errors import BlockError
from vtrino_engine.p2t import EFFORTS, EXPERTS, LAYERS, P2TParams
from vtrino_engine.p2t.request_flow import RequestFlow
from vtrino_engine.p2t.turn_store import TurnStore, token_array


def output_limit(request: Any, resolved: int, settings: VtrinoSettings) -> int:
    """元の明示値を標準のcontext切詰めより独立に検査し、未指定時だけ上限を解決する。"""
    explicit = request.max_completion_tokens if request.max_completion_tokens is not None else request.max_tokens
    if explicit is not None and (type(explicit) is not int or not 1 <= explicit <= settings.max_output_tokens):
        raise BlockError(f"BLOCK max_tokens/max_completion_tokens must be 1..{settings.max_output_tokens}")
    if type(resolved) is not int or resolved < 1:
        raise BlockError("BLOCK no context remaining for output")
    return min(resolved, settings.max_output_tokens, explicit if explicit is not None else resolved)


@dataclass(frozen=True)
class RequestInfo:
    """共通request受付と再開に使う不変情報。"""

    request_id: str
    prompt: tuple[int, ...]
    effort: str
    expects_past: bool
    cached_tokens: int
    max_tokens: int


@dataclass(frozen=True)
class ForwardInput:
    """schedulerのnum_computed_tokensを起点にした実token列。paddingは含めない。"""

    request_id: str
    start: int
    tokens: tuple[int, ...]


@dataclass(frozen=True)
class Completion:
    """schedulerで確定した終了理由と全生成token。中断を正常完了と推測しない。"""

    request_id: str
    status: str
    generated: tuple[int, ...]


@dataclass(frozen=True)
class PoolSpan:
    """同一poolを使う入力行の半開区間。resumeでprompt/decodeを跨ぐ場合は2区間。"""

    start: int
    stop: int
    pool: np.ndarray


@dataclass
class _State:
    """KVを捨てても失わない論理観測位置。"""

    info: RequestInfo
    flow: RequestFlow
    cursor: int
    decoded: list[int]
    suspended: bool = False


class WorkerBridge:
    """worker内の寿命管理。mask前観測は部品Bのbackendから呼び、再計算行を除外する。"""

    def __init__(self, store: TurnStore, params: P2TParams, settings: VtrinoSettings) -> None:
        """既存P2Tと揮発LRUを注入する。実重み取得や別の観測実装は持たない。"""
        self.store = store
        self.params = params
        self.settings = settings
        self._states: dict[str, _State] = {}
        self._active: tuple[_State, ForwardInput, int] | None = None
        self._layers: set[int] = set()

    def active_request_id(self) -> str:
        """実行中（begin 済み）の forward の request ID。forward の外では BLOCK（pool の所有者の決定に使う）。"""
        if self._active is None:
            raise BlockError("BLOCK cannot determine request ID without a forward")
        return self._active[1].request_id

    @property
    def flows(self) -> dict[str, RequestFlow]:
        """現存するflowの参照を返す。辞書の変更は内部状態に影響しない。"""
        return {key: state.flow for key, state in self._states.items()}

    def accept(self, info: RequestInfo) -> None:
        """初回受付で作り、preempt後の再受付では同じflow・累積・decode履歴を保持する。"""
        if self._active is not None:
            raise BlockError("BLOCK request accepted during forward")
        if info.effort not in EFFORTS or type(info.expects_past) is not bool:
            raise BlockError("BLOCK invalid worker P2T metadata")
        token_array(info.prompt)
        if type(info.max_tokens) is not int or not 1 <= info.max_tokens <= self.settings.max_output_tokens:
            raise BlockError("BLOCK worker max_tokens outside the output limit")
        if len(info.prompt) + info.max_tokens > self.settings.max_total_tokens:
            raise BlockError("BLOCK worker input + output outside the total limit")
        existing = self._states.get(info.request_id)
        if existing is not None:
            old = existing.info
            if (
                not existing.suspended
                or any(not state.suspended for key, state in self._states.items() if key != info.request_id)
                or (old.prompt, old.effort, old.expects_past, old.max_tokens)
                != (info.prompt, info.effort, info.expects_past, info.max_tokens)
                or type(info.cached_tokens) is not int
                or not 0 <= info.cached_tokens <= existing.cursor
            ):
                raise BlockError("BLOCK resume request identity/position mismatch")
            existing.suspended = False
            return
        if self._states:
            raise BlockError("BLOCK the dedicated engine allows only one request at a time, including pending ones; other requests wait in FIFO order")
        flow = RequestFlow(
            info.request_id,
            self.store,
            self.params,
            prompt=info.prompt,
            effort=info.effort,
            cached_tokens=info.cached_tokens,
            expects_past=info.expects_past,
            budget=self.settings.p2t_budget_slots,
        )
        self._states[info.request_id] = _State(info, flow, info.cached_tokens, [])

    def preempt(self, request_id: str) -> None:
        """KV破棄は観測の失敗にしない。同一flowを保留し、再計算を位置で除外する。"""
        if self._active is not None:
            raise BlockError("BLOCK preempt during forward")
        state = self._states.get(request_id)
        if state is not None:
            state.suspended = True

    def begin(self, item: ForwardInput) -> None:
        """実forwardの新規suffixだけをRequestFlowへ渡す。再計算tokenの同一性も検査する。"""
        if self._active is not None:
            raise BlockError("BLOCK previous forward has not finished")
        state = self._states.get(item.request_id)
        if state is None or state.suspended:
            raise BlockError("BLOCK request not accepted or still pending")
        token_array(item.tokens)
        if type(item.start) is not int or not 0 <= item.start <= state.cursor:
            raise BlockError("BLOCK token positions missing or out of range")
        prompt_len = len(state.info.prompt)
        for row, token in enumerate(item.tokens):
            pos = item.start + row
            if pos < prompt_len:
                expected = state.info.prompt[pos]
            elif pos < state.cursor:
                expected = state.decoded[pos - prompt_len]
            else:
                continue
            if token != expected:
                raise BlockError("BLOCK recomputed token does not match the existing token")
        skip = min(len(item.tokens), state.cursor - item.start)
        novel = item.tokens[skip:]
        if novel:
            if not state.flow.prefill_done:
                state.flow.begin_forward(len(novel), token_positions=tuple(range(state.cursor, state.cursor + len(novel))))
            else:
                state.flow.begin_forward(len(novel), token_ids=novel)
        self._active = state, item, skip
        self._layers = set()

    def pool_spans(self) -> tuple[PoolSpan, ...]:
        """mask配置用の行区間。再計算でも元のprefill/decodeのpoolを選ぶ。"""
        if self._active is None:
            raise BlockError("BLOCK no forward")
        state, item, _ = self._active
        boundary = max(0, min(len(item.tokens), len(state.info.prompt) - item.start))
        spans: list[PoolSpan] = []
        if boundary:
            spans.append(PoolSpan(0, boundary, state.flow.prefill_pool))
        if boundary < len(item.tokens):
            pool = state.flow.decode_pool
            if pool is None:
                raise BlockError("BLOCK decode position before prefill completion")
            spans.append(PoolSpan(boundary, len(item.tokens), pool))
        return tuple(spans)

    def observe_layer(self, layer: int, logits: np.ndarray) -> None:
        """paddingを除くmask前logitを受け、再計算行も検査して新規suffixだけ集約する。"""
        if self._active is None:
            raise BlockError("BLOCK no forward")
        state, item, skip = self._active
        x = np.asarray(logits)
        if type(layer) is not int or not 0 <= layer < LAYERS or layer in self._layers:
            raise BlockError("BLOCK observed layer duplicated or out of range")
        if x.shape != (len(item.tokens), EXPERTS) or not np.issubdtype(x.dtype, np.floating) or not np.all(np.isfinite(x)):
            raise BlockError("BLOCK invalid observed logits shape/dtype/finiteness")
        if skip < len(item.tokens):
            state.flow.observe_layer(layer, x[skip:])
        self._layers.add(layer)

    def end(self) -> None:
        """全層のforward成功後にだけ観測位置を進める。"""
        if self._active is None or self._layers != set(range(LAYERS)):
            raise BlockError("BLOCK no forward or observations for all layers")
        state, item, skip = self._active
        if skip < len(item.tokens):
            is_decode = state.flow.prefill_done
            state.flow.end_forward()
            if is_decode:
                state.decoded.extend(item.tokens[skip:])
            state.cursor = item.start + len(item.tokens)
        self._active = None

    def finish(self, event: Completion) -> None:
        """schedulerが確定した正常終了だけcommitする。未実行中断は何も保存しない。"""
        if self._active is not None:
            raise BlockError("BLOCK completion during forward")
        state = self._states.get(event.request_id)
        if state is None:
            return
        try:
            if event.status in {"STOPPED", "LENGTH_CAPPED"}:
                state.flow.complete(generated=event.generated)
            else:
                state.flow.fail(event.status)
        except BaseException:
            state.flow.fail("completion verification failed")
            raise
        finally:
            del self._states[event.request_id]

    def fail_all(self, reason: str) -> None:
        """runner例外で未完了記録を一切登録せず破棄する。"""
        for state in self._states.values():
            state.flow.fail(reason)
        self._states.clear()
        self._active = None
