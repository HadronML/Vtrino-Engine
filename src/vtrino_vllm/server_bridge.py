"""標準サーバからworkerへ渡す小さな契約とRequestFlow接続。vLLM非依存。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from vtrino_vllm.config import VtrinoSettings, require_kv_cache_dtype
from vtrino_vllm.effort import effort_from_chat_kwargs
from vtrino_vllm.errors import BlockError
from vtrino_vllm.p2t import EFFORTS, EXPERTS, LAYERS, P2TParams
from vtrino_vllm.request_flow import RequestFlow
from vtrino_vllm.turn_store import TurnStore, token_array

EFFORT_KEY = "vtrino_effort"
PAST_KEY = "vtrino_expects_past"


def output_limit(request: Any, resolved: int, settings: VtrinoSettings) -> int:
    """元の明示値を標準のcontext切詰めより独立に検査し、未指定時だけ上限を解決する。"""
    explicit = request.max_completion_tokens if request.max_completion_tokens is not None else request.max_tokens
    if explicit is not None and (type(explicit) is not int or not 1 <= explicit <= settings.max_output_tokens):
        raise BlockError(f"BLOCK max_tokens/max_completion_tokens は1..{settings.max_output_tokens}が必要")
    if type(resolved) is not int or resolved < 1:
        raise BlockError("BLOCK 出力用のcontext残量が無い")
    return min(resolved, settings.max_output_tokens, explicit if explicit is not None else resolved)


def attach_sampling_metadata(request: Any, sampling: Any) -> None:
    """解決済みtemplate kwargsをA3でeffortにし、標準extra_argsに載せる。samplingは変更しない。"""
    if request.n not in (None, 1) or request.use_beam_search:
        raise BlockError("BLOCK 部品E初回は n=1・beam search無効のみ対応")
    if any(key in (request.vllm_xargs or {}) for key in (EFFORT_KEY, PAST_KEY)):
        raise BlockError("BLOCK vtrino_* の内部request metadataは利用者から指定できない")
    kwargs = getattr(request, "_vtrino_effective_kwargs", request.chat_template_kwargs)
    effort = effort_from_chat_kwargs(kwargs)
    past = any((m.get("role") if isinstance(m, dict) else getattr(m, "role", None)) in {"assistant", "tool"} for m in request.messages)
    extra = dict(sampling.extra_args or {})
    extra[EFFORT_KEY] = effort
    extra[PAST_KEY] = int(past)
    sampling.extra_args = extra


def validate_server_config(config: Any, settings: VtrinoSettings) -> None:
    """実際に解決されたvLLM設定とVtrinoの容量・対応runnerを一致検査する。"""
    if config.model_config.max_model_len != settings.max_total_tokens:
        raise BlockError("BLOCK --max-model-len と max_total_tokens は完全一致が必要")
    if config.scheduler_config.max_num_seqs != 1 or settings.max_num_seqs != 1:
        raise BlockError("BLOCK 部品E初回の --max-num-seqs/max_num_seqs は1が必要")
    if not config.use_v2_model_runner:
        raise BlockError("BLOCK 部品EはV1 engineのModel Runner V2が必要")
    parallel = config.parallel_config
    if (parallel.tensor_parallel_size, parallel.pipeline_parallel_size, parallel.data_parallel_size) != (1, 1, 1):
        raise BlockError("BLOCK 部品E初回はTP1/PP1/DP1のみ対応")
    if config.speculative_config is not None or config.scheduler_config.async_scheduling is not False:
        raise BlockError("BLOCK 部品E初回はspeculative・async scheduling無効が必要")
    # kv_mode=bf16 は vLLM の KV を BF16 のまま使う。--kv-cache-dtype が fp8 等なら設定と実際が食い違うため BLOCK する。
    require_kv_cache_dtype(settings, config.cache_config.cache_dtype)


@dataclass(frozen=True)
class RequestInfo:
    """NewRequestDataから取り出す初回・resume用の不変情報。"""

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
            raise BlockError("BLOCK forwardが無いので request ID を決められない")
        return self._active[1].request_id

    @property
    def flows(self) -> dict[str, RequestFlow]:
        """現存するflowの参照を返す。辞書の変更は内部状態に影響しない。"""
        return {key: state.flow for key, state in self._states.items()}

    def accept(self, info: RequestInfo) -> None:
        """初回受付で作り、preempt後の再受付では同じflow・累積・decode履歴を保持する。"""
        if self._active is not None:
            raise BlockError("BLOCK forward中のrequest受付")
        if info.effort not in EFFORTS or type(info.expects_past) is not bool:
            raise BlockError("BLOCK workerのP2T metadataが不正")
        token_array(info.prompt)
        if type(info.max_tokens) is not int or not 1 <= info.max_tokens <= self.settings.max_output_tokens:
            raise BlockError("BLOCK workerのmax_tokensが出力上限外")
        if len(info.prompt) + info.max_tokens > self.settings.max_total_tokens:
            raise BlockError("BLOCK workerの入力＋出力が合計上限外")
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
                raise BlockError("BLOCK resumeのrequest identity/位置が不一致")
            existing.suspended = False
            return
        if any(not state.suspended for state in self._states.values()):
            raise BlockError("BLOCK 部品E初回は同時に走るrequestが1件のみ")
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
            raise BlockError("BLOCK forward中のpreempt")
        state = self._states.get(request_id)
        if state is not None:
            state.suspended = True

    def begin(self, item: ForwardInput) -> None:
        """実forwardの新規suffixだけをRequestFlowへ渡す。再計算tokenの同一性も検査する。"""
        if self._active is not None:
            raise BlockError("BLOCK 前のforwardが未終了")
        state = self._states.get(item.request_id)
        if state is None or state.suspended:
            raise BlockError("BLOCK 未受付または保留中のrequest")
        token_array(item.tokens)
        if type(item.start) is not int or not 0 <= item.start <= state.cursor:
            raise BlockError("BLOCK token位置に欠落・範囲外がある")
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
                raise BlockError("BLOCK 再計算tokenが既存のtokenと不一致")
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
            raise BlockError("BLOCK forwardが無い")
        state, item, _ = self._active
        boundary = max(0, min(len(item.tokens), len(state.info.prompt) - item.start))
        spans: list[PoolSpan] = []
        if boundary:
            spans.append(PoolSpan(0, boundary, state.flow.prefill_pool))
        if boundary < len(item.tokens):
            pool = state.flow.decode_pool
            if pool is None:
                raise BlockError("BLOCK prefill完了前にdecode位置がある")
            spans.append(PoolSpan(boundary, len(item.tokens), pool))
        return tuple(spans)

    def observe_layer(self, layer: int, logits: np.ndarray) -> None:
        """paddingを除くmask前logitを受け、再計算行も検査して新規suffixだけ集約する。"""
        if self._active is None:
            raise BlockError("BLOCK forwardが無い")
        state, item, skip = self._active
        x = np.asarray(logits)
        if type(layer) is not int or not 0 <= layer < LAYERS or layer in self._layers:
            raise BlockError("BLOCK 観測層の重複・範囲外")
        if x.shape != (len(item.tokens), EXPERTS) or not np.issubdtype(x.dtype, np.floating) or not np.all(np.isfinite(x)):
            raise BlockError("BLOCK 観測logitのshape/dtype/有限性が不正")
        if skip < len(item.tokens):
            state.flow.observe_layer(layer, x[skip:])
        self._layers.add(layer)

    def end(self) -> None:
        """全層のforward成功後にだけ観測位置を進める。"""
        if self._active is None or self._layers != set(range(LAYERS)):
            raise BlockError("BLOCK forwardまたは全層の観測が無い")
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
            raise BlockError("BLOCK forward中の完了")
        state = self._states.get(event.request_id)
        if state is None:
            return
        try:
            if event.status in {"FINISHED_STOPPED", "FINISHED_LENGTH_CAPPED"}:
                state.flow.complete(generated=event.generated)
            else:
                state.flow.fail(event.status)
        except BaseException:
            state.flow.fail("完了検証失敗")
            raise
        finally:
            del self._states[event.request_id]

    def fail_all(self, reason: str) -> None:
        """runner例外で未完了記録を一切登録せず破棄する。"""
        for state in self._states.values():
            state.flow.fail(reason)
        self._states.clear()
        self._active = None
