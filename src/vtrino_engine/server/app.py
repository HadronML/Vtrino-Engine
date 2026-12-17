"""OpenAI 互換 HTTP 層（標準ライブラリのみ・loopback 既定）。

再利用元: Vtrino-V1-Flash `src/vtrino/train/gb2_agent_api.py`（commit 1c73045）の HTTP 形式と SSE の組立て
（completion_chunks 150-167、ステータス写像 340-342、loopback bind 286）。学習側の journal・評価 hook・
public_response（scripts/vastai/p30_causal_proxy）は配布経路に持ち込まない（依存を切るため、写しは最小に留める）。

SSE は完了後の buffered 送信ではなく、scheduler の確定差分を順に送る（遅い client で無制限に溜めない: 送信は
1 chunk ずつ同期的に書き、切断は BrokenPipe/ConnectionReset で cancel に変換する）。
"""

from __future__ import annotations

import json
import queue
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from vtrino_engine.chat.parse import Delta
from vtrino_engine.chat.request import MAX_BODY_BYTES, MODEL_NAME, NormalizedRequest, RequestError, normalize_request
from vtrino_engine.engine import Engine, GenerationResult
from vtrino_engine.errors import BlockError, RequestLimitError
from vtrino_engine.scheduler import Cancelled, GenerationEvent, QueueFull, RequestHandle, Scheduler, SchedulerError, Timeout
from vtrino_engine.server.stats import RequestRecord, ServerStats


@dataclass(frozen=True)
class ServerConfig:
    """待受けの設定。既定は loopback のみ（外部公開は明示の指定が必要）。"""

    host: str = "127.0.0.1"
    port: int = 18085
    max_queue: int = 4
    request_timeout: float | None = None  # 既定は無制限（クライアント切断で自動キャンセル）。正数指定時のみ上限適用
    trim_after_request: bool = False  # E-H16a: 各 request の終わりに malloc_trim(0)（解放済みの領域を OS に返す）
    # A30 の教訓: engine が壊れたら HTTP だけ生き残らない。True なら障害の応答を返した後に server を止める（serve は非 0 で終了）
    exit_on_engine_failure: bool = False

    def __post_init__(self) -> None:
        """待ち上限と期限の妥当性を検査する。"""
        if type(self.max_queue) is not int or self.max_queue < 1:
            raise BlockError("BLOCK max_queue must be an integer ≥ 1")
        if self.request_timeout is not None and not self.request_timeout > 0:
            raise BlockError("BLOCK request_timeout must be None (unlimited) or a positive number")


class _App:
    """Engine と Scheduler を HTTP から使う薄い層。会話状態は Engine が持つ（ここでは持たない）。"""

    def __init__(self, engine: Engine, config: ServerConfig) -> None:
        """scheduler を1つだけ作る（同時実行 1）。"""
        self.engine = engine
        self.config = config
        self.scheduler = Scheduler(self._run, max_queue=config.max_queue)
        self.stats = ServerStats()  # U3: vtrino top・GET /v1/vtrino/stats（観測だけ）
        self._lock = threading.Lock()
        self._requests: dict[str, _Job] = {}
        # MLX のスレッド別ストリーム制約を守るため、全 request の generate を同一の常駐ワーカー 1 本で直列実行する
        self._gen_queue: queue.Queue[tuple[_Job, str, Callable[[], None], queue.Queue[object], dict[str, object]]] = queue.Queue()
        self._gen_thread = threading.Thread(target=self._gen_loop, name="vtrino-generate", daemon=True)
        self._gen_thread.start()

    def _gen_loop(self) -> None:
        while True:
            job, request_id, check, q, box = self._gen_queue.get()
            try:
                req = job.req
                box["result"] = self.engine.generate(
                    req.messages,
                    sampling=req.sampling,
                    max_tokens=req.max_tokens,
                    stop=req.stop,
                    request_id=request_id,
                    tools=req.tools_for_template,
                    template_kwargs=req.template_kwargs,
                    seed=req.seed,
                    check=check,
                    on_delta=q.put,
                    history_pool=req.history_pool,
                )
            except BaseException as exc:  # noqa: BLE001  生成スレッドの例外は呼出側（scheduler）へそのまま渡す
                box["error"] = exc
            finally:
                q.put(_DONE)

    def _run(self, request_id: str, prompt: tuple[int, ...], check: Callable[[], None]) -> Iterator[GenerationEvent]:
        """生成本体。Engine.generate は同期的なので常駐ワーカーで回し、差分を queue 経由で順に返す。

        cancel・timeout の検査（check）は生成スレッド側で token 境界ごとに呼ばれ、例外は呼出側へ伝える。
        """
        del prompt
        with self._lock:
            job = self._requests[request_id]
        q: queue.Queue[object] = queue.Queue()
        box: dict[str, object] = {}
        started = time.monotonic()
        first: float | None = None
        self._gen_queue.put((job, request_id, check, q, box))
        while True:
            item = q.get()
            if item is _DONE:
                break
            if first is None:
                first = time.monotonic() - started
            yield GenerationEvent(delta=item)
        self._record(request_id, job, box, time.monotonic() - started, first)
        if self.config.trim_after_request:
            from vtrino_engine import runtime_malloc

            runtime_malloc.trim()
        if "error" in box:
            raise box["error"]  # type: ignore[misc]
        job.result = box["result"]  # type: ignore[assignment]
        yield GenerationEvent(finished="done")

    def _record(self, request_id: str, job: _Job, box: dict[str, object], seconds: float, first: float | None) -> None:
        """終端した request の観測を統計へ（生成の結果には触れない）。"""
        result = box.get("result")
        if isinstance(result, GenerationResult):
            dynamic = result.p2t.dynamic if isinstance(result.p2t.dynamic, dict) else {}
            hit = dynamic.get("hit_rate")
            self.stats.record(RequestRecord(request_id=request_id, api=job.api, status="ok", prompt_tokens=result.usage.prompt_tokens,
                                            completion_tokens=result.usage.completion_tokens, seconds=round(seconds, 3),
                                            first_delta_seconds=None if first is None else round(first, 3), kv_path=result.cache.path,
                                            kv_reused_tokens=result.cache.reused_tokens,
                                            hit_rate=float(hit) if isinstance(hit, (int, float)) else None, finished_at=time.time(),
                                            prefill_tokens=result.cache.forwarded_tokens,
                                            prefill_seconds=None if result.prefill_seconds is None else round(result.prefill_seconds, 3)))
        else:
            self.stats.record(RequestRecord(request_id=request_id, api=job.api, status="failed", prompt_tokens=0, completion_tokens=0,
                                            seconds=round(seconds, 3), first_delta_seconds=None, kv_path=None, kv_reused_tokens=None,
                                            hit_rate=None, finished_at=time.time()))

    def memory(self) -> dict[str, Any]:
        """stats の軽い memory（host の RSS と、CUDA なら確保中の device memory）。census はしない。"""
        from vtrino_engine.diag.memory import process_memory

        out: dict[str, Any] = {}
        proc = process_memory()
        if proc.get("available"):
            for key in ("VmRSS", "RssAnon"):
                if isinstance(proc["status"].get(key), int):
                    out[key] = proc["status"][key]
        device = getattr(getattr(self.engine, "backend", None), "device", None)
        if getattr(device, "type", None) == "cuda":
            import torch

            out["cuda_allocated"] = int(torch.cuda.memory_allocated(device))
            out["cuda_reserved"] = int(torch.cuda.memory_reserved(device))
        elif type(getattr(self.engine, "backend", None)).__name__ == "MLXBackend":
            import mlx.core as mx

            out["mlx_active"] = int(mx.get_active_memory())
            out["mlx_peak"] = int(mx.get_peak_memory())
        return out

    def info(self) -> dict[str, Any]:
        """クライアント・CLI 向けの軽量メタ情報（モデル名・backend・文脈上限）。"""
        from vtrino_engine.routed.dynamic_types import LAYER_THRESHOLDS_FAST

        backend = getattr(self.engine, "backend", None)
        bname = type(backend).__name__ if backend is not None else "unknown"
        device = getattr(backend, "device", None)
        label_map = {
            "TorchDeviceBackend": "CUDA / PyTorch",
            "MLXBackend": "Apple Metal (MLX)",
            "ReferenceBackend": "CPU Reference",
        }
        policy = getattr(self.engine.config, "dynamic_policy", None)
        fast_mode = bool(policy is not None and policy.layer_thresholds == LAYER_THRESHOLDS_FAST)
        return {
            "model": MODEL_NAME,
            "backend": label_map.get(bname, bname),
            "device": str(device) if device is not None else None,
            "max_total_tokens": int(self.engine.config.max_total_tokens),
            "max_output_tokens": int(self.engine.config.max_output_tokens),
            "fast_mode": fast_mode,
            "non_routed_nvfp4": bool(getattr(self.engine.config, "non_routed_nvfp4", False)),
        }

    def submit(self, body: Any, *, api: str = "openai") -> tuple[str, NormalizedRequest, RequestHandle]:
        """request を検査して scheduler へ入れる。検査失敗は RequestError、待ち満杯は QueueFull。"""
        req = normalize_request(body, max_output_tokens=self.engine.config.max_output_tokens)
        request_id = "chatcmpl-" + uuid.uuid4().hex
        job = _Job(req, api=api)
        with self._lock:
            self._requests[request_id] = job
        try:
            handle = self.scheduler.submit(request_id, (1,), timeout=self.config.request_timeout)
        except BaseException:
            with self._lock:
                self._requests.pop(request_id, None)
            raise
        return request_id, req, handle

    def forget(self, request_id: str) -> None:
        """終端後に request の記録を捨てる。"""
        with self._lock:
            self._requests.pop(request_id, None)

    def job(self, request_id: str) -> _Job:
        """request の作業情報（終端後は result が入る）。"""
        with self._lock:
            return self._requests[request_id]


@dataclass
class _Job:
    """1 request の入力と結果。result は生成が正常終了した時だけ入る。"""

    req: NormalizedRequest
    result: GenerationResult | None = None
    api: str = "openai"


_DONE = object()


def make_server(engine: Engine, config: ServerConfig) -> ThreadingHTTPServer:
    """loopback だけで待ち受ける HTTP サーバを作る（serve_forever は呼出側）。"""
    app = _App(engine, config)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args: Any) -> None:
            return

        def _json(self, status: int, value: dict[str, Any]) -> None:
            raw = json.dumps(value, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _error(self, status: int, kind: str, message: str) -> None:
            self._json(status, {"error": {"message": message, "type": kind, "code": status}})

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            broken = app.scheduler.broken
            if path in ("/health", "/v1/models") and broken is not None:
                # A30: engine が止まった後も 200 を返して監視が気づけなかった。止まっていれば 503 と理由を返す
                self._json(503, {"status": "failed", "error": {"message": f"engine failure: {broken}", "type": "engine_failed", "code": 503}})
            elif path == "/health":
                self._json(200, {"status": "ok"})
            elif path == "/v1/models":
                self._json(200, {"object": "list", "data": [{"id": MODEL_NAME, "object": "model", "created": 0, "owned_by": "HadronML"}]})
            elif path == "/v1/vtrino/info":
                self._json(200, app.info())
            elif path == "/v1/vtrino/stats":
                self._json(200, app.stats.document(engine_failure=broken, memory=app.memory()))
            elif path == "/v1/vtrino/memory":
                # E-H16a: host の RSS の内訳（診断。census は Engine の object graph をたどるので重い。loopback だけで待ち受ける）
                from vtrino_engine.diag.memory import memory_report

                self._json(200, memory_report(app.engine, census=True))
            else:
                self._error(404, "not_found", "not found")

        def do_POST(self) -> None:
            if self.path in ("/v1/vtrino/profile/start", "/v1/vtrino/profile/stop"):
                self._profile()
                return
            if self.path == "/v1/messages":
                self._anthropic()
                return
            if self.path != "/v1/chat/completions":
                self._error(404, "not_found", "not found")
                return
            try:
                body = self._read_body()
                request_id, req, handle = app.submit(body)
            except RequestError as exc:
                self._error(400, "invalid_request", str(exc))
                return
            except QueueFull as exc:
                self._error(429, "queue_full", str(exc))
                return
            except SchedulerError as exc:
                self._error(503, "engine_unavailable", str(exc))
                return
            except (ValueError, json.JSONDecodeError) as exc:
                self._error(400, "invalid_request", f"BLOCK {exc}")
                return
            try:
                if req.stream:
                    self._stream(request_id, req, handle)
                else:
                    self._whole(request_id, req, handle)
            except (BrokenPipeError, ConnectionResetError):
                handle.cancel()
                self._drain(handle)
            finally:
                app.forget(request_id)
                if app.config.exit_on_engine_failure and app.scheduler.broken is not None:
                    # 障害の応答を返した後に server を止める（shutdown は別 thread から。serve_forever の thread を待たせない）
                    threading.Thread(target=self.server.shutdown, name="vtrino-shutdown", daemon=True).start()

        def _anthropic(self) -> None:
            """Anthropic Messages API（U2）。OpenAI 形へ変換して同じ検査・生成の経路を使い、応答を Anthropic 形にする。"""
            from vtrino_engine.server import anthropic as anth

            try:
                body = anth.openai_body(self._read_body())
                request_id, req, handle = app.submit(body, api="anthropic")
            except RequestError as exc:
                self._json(400, anth.error_body("invalid_request_error", str(exc)))
                return
            except QueueFull as exc:
                self._json(429, anth.error_body("rate_limit_error", str(exc)))
                return
            except SchedulerError as exc:
                self._json(503, anth.error_body("overloaded_error", str(exc)))
                return
            except (ValueError, json.JSONDecodeError) as exc:
                self._json(400, anth.error_body("invalid_request_error", f"BLOCK {exc}"))
                return
            try:
                if req.stream:
                    self._anthropic_stream(request_id, handle)
                else:
                    self._anthropic_whole(request_id, handle)
            except (BrokenPipeError, ConnectionResetError):
                handle.cancel()
                self._drain(handle)
            finally:
                app.forget(request_id)
                if app.config.exit_on_engine_failure and app.scheduler.broken is not None:
                    threading.Thread(target=self.server.shutdown, name="vtrino-shutdown", daemon=True).start()

        def _anthropic_whole(self, request_id: str, handle: RequestHandle) -> None:
            from vtrino_engine.server import anthropic as anth

            try:
                for _ in handle.events(timeout=app.config.request_timeout):
                    pass
            except Cancelled as exc:
                self._json(499, anth.error_body("api_error", f"cancelled: {exc}"))
                return
            except Timeout as exc:
                self._json(504, anth.error_body("api_error", f"timeout: {exc}"))
                return
            except RequestLimitError as exc:
                self._json(400, anth.error_body("invalid_request_error", f"context_length_exceeded: {exc}"))
                return
            except SchedulerError as exc:
                self._json(502, anth.error_body("api_error", str(exc)))
                return
            result = app.job(request_id).result
            if result is None:
                self._json(502, anth.error_body("api_error", "no generation result"))
                return
            self._json(200, anth.message_body(request_id, result))

        def _anthropic_stream(self, request_id: str, handle: RequestHandle) -> None:
            from vtrino_engine.server import anthropic as anth

            state = anth.StreamState(request_id)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            self._write(state.start())
            try:
                for event in handle.events(timeout=app.config.request_timeout):
                    if isinstance(event.delta, Delta):
                        for raw in state.delta(event.delta):
                            self._write(raw)
            except Cancelled:
                return
            except RequestLimitError as exc:
                self._write(anth.sse("error", anth.error_body("invalid_request_error", f"context_length_exceeded: {exc}")))
                return
            except (Timeout, SchedulerError) as exc:
                self._write(anth.sse("error", anth.error_body("api_error", str(exc))))
                return
            result = app.job(request_id).result
            if result is None:
                self._write(anth.sse("error", anth.error_body("api_error", "no generation result")))
                return
            for raw in state.finish(result):
                self._write(raw)

        def _profile(self) -> None:
            """E-H17: decode の内訳の計測の開始・停止（診断。loopback だけで待ち受ける）。"""
            from vtrino_engine.diag import profile as diag_profile

            try:
                body = self._read_body() if int(self.headers.get("Content-Length", "0")) > 0 else {}
                if self.path.endswith("/start"):
                    mode = body.get("mode", "layers") if isinstance(body, dict) else None
                    if not isinstance(mode, str):
                        raise ValueError("profile mode must be a string")
                    diag_profile.start(app.engine, mode=mode)
                    self._json(200, {"started": mode})
                else:
                    session = diag_profile.active()
                    if session is None:
                        self._error(409, "conflict", "no active profile session")
                        return
                    self._json(200, diag_profile.stop(session))
            except BlockError as exc:
                self._error(409, "conflict", str(exc))
            except (ValueError, json.JSONDecodeError) as exc:
                self._error(400, "invalid_request", f"BLOCK {exc}")

        def _read_body(self) -> Any:
            if self.headers.get("Transfer-Encoding"):
                raise ValueError("chunked requests are not supported")
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY_BYTES:
                raise ValueError("request size must be 1 to 8MiB")
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise ValueError("incomplete request body")
            return json.loads(raw.decode("utf-8"))

        def _drain(self, handle: RequestHandle) -> None:
            try:
                for _ in handle.events(timeout=app.config.request_timeout):
                    pass
            except (Cancelled, Timeout, SchedulerError):
                return

        def _whole(self, request_id: str, req: NormalizedRequest, handle: RequestHandle) -> None:
            try:
                for _ in handle.events(timeout=app.config.request_timeout):
                    pass
            except Cancelled as exc:
                self._error(499, "cancelled", str(exc))
                return
            except Timeout as exc:
                self._error(504, "timeout", str(exc))
                return
            except RequestLimitError as exc:
                self._json(400, {"error": {"message": str(exc), "type": "invalid_request_error", "code": "context_length_exceeded"}})
                return
            except SchedulerError as exc:
                self._error(502, "vtrino_engine_error", str(exc))
                return
            result = app.job(request_id).result
            if result is None:
                self._error(502, "vtrino_engine_error", "no generation result")
                return
            self._json(200, completion_body(request_id, result, req))

        def _stream(self, request_id: str, req: NormalizedRequest, handle: RequestHandle) -> None:
            created = int(time.time())
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            self._write(chunk_event(request_id, created, {"role": "assistant"}))
            try:
                for event in handle.events(timeout=app.config.request_timeout):
                    if isinstance(event.delta, Delta):
                        for raw in delta_events(request_id, created, event.delta):
                            self._write(raw)
            except Cancelled:
                return
            except Timeout:
                self._write(error_event("timeout"))
                return
            except RequestLimitError:
                self._write(error_event("context_length_exceeded"))
                return
            except SchedulerError:
                self._write(error_event("vtrino_engine_error"))
                return
            result = app.job(request_id).result
            if result is None:
                self._write(error_event("vtrino_engine_error"))
                return
            self._write(chunk_event(request_id, created, {}, finish=result.finish_reason,
                                    extra=_malformed_note(result)))
            if req.include_usage:
                self._write(usage_event(request_id, created, result))
            self._write(b"data: [DONE]\n\n")

        def _write(self, raw: bytes) -> None:
            self.wfile.write(raw)
            self.wfile.flush()

    server = ThreadingHTTPServer((config.host, config.port), Handler)
    # serve が終了時に engine 障害の有無を読む
    server.vtrino_app = app  # type: ignore[attr-defined]
    return server


def tool_call_id(request_id: str, index: int) -> str:
    """tool 呼び出しの id。会話の履歴の中で一意にするため request の id を含める。

    2026-11-28 実機（RTX 3060）: 以前は応答ごとに `call_{index}` を 0 から振っており、tool 呼び出しが 2 回ある会話を
    送り返すと、次の request が `BLOCK duplicate tool_call.id`（chat/request.py）で拒否された（agent は履歴をそのまま返す）。
    """
    return f"call_{request_id.removeprefix('chatcmpl-')}_{index}"


def completion_body(request_id: str, result: GenerationResult, req: NormalizedRequest) -> dict[str, Any]:
    """非 stream の応答（OpenAI chat.completion 形）。reasoning は reasoning_content に分ける。"""
    del req
    message: dict[str, Any] = {"role": "assistant", "content": result.content or None}
    if result.reasoning:
        message["reasoning_content"] = result.reasoning
    if result.calls:
        message["tool_calls"] = [
            {"id": tool_call_id(request_id, i), "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
            for i, c in enumerate(result.calls)
        ]
    body: dict[str, Any] = {
        "id": request_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MODEL_NAME,
        "choices": [{"index": 0, "message": message, "finish_reason": result.finish_reason}],
        "usage": {"prompt_tokens": result.usage.prompt_tokens, "completion_tokens": result.usage.completion_tokens,
                  "total_tokens": result.usage.total_tokens},
        "x_vtrino": {"kv_reused_tokens": result.cache.reused_tokens, "kv_path": result.cache.path,
                     "p2t_matched_turn": result.p2t.matched_turn_id, "p2t_has_history": result.p2t.has,
                     "history_pool": result.history_pool, "prefill_segments": len(result.p2t.segments),
                     "loaded_experts": result.p2t.loaded_experts, "dynamic_cache": result.p2t.dynamic,
                     "routing": result.p2t.routing,  # E-H12d: 検証 block の routing の経路名（Engine.routing_receipt）
                     # E-H13: 崩れた tool call を本文で返した時の理由（崩れ無しは null）
                     "tool_call_malformed": None if result.tool_call_malformed is None else {"reason": result.tool_call_malformed}},
    }
    if result.speculative is not None:
        body["x_vtrino"]["speculative"] = result.speculative
    return body


def _malformed_note(result: GenerationResult) -> dict[str, Any] | None:
    """E-H13: SSE の finish の chunk に付ける x_vtrino（崩れた tool call の時だけ。それ以外は None で key を付けない）。"""
    if result.tool_call_malformed is None:
        return None
    return {"x_vtrino": {"tool_call_malformed": {"reason": result.tool_call_malformed}}}


def chunk_event(request_id: str, created: int, delta: dict[str, Any], *, finish: str | None = None,
                extra: dict[str, Any] | None = None) -> bytes:
    """SSE の1 event（chat.completion.chunk）。extra は payload の最上位へ足す key（E-H13 の x_vtrino）。"""
    payload = {"id": request_id, "object": "chat.completion.chunk", "created": created, "model": MODEL_NAME,
               "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **(extra or {})}
    return b"data: " + json.dumps(payload, ensure_ascii=False).encode("utf-8") + b"\n\n"


def delta_events(request_id: str, created: int, delta: Delta) -> list[bytes]:
    """確定差分を OpenAI の delta へ変換する（reasoning_content・content・tool_calls）。"""
    events: list[bytes] = []
    if delta.reasoning:
        events.append(chunk_event(request_id, created, {"reasoning_content": delta.reasoning}))
    if delta.content:
        events.append(chunk_event(request_id, created, {"content": delta.content}))
    for index, call in enumerate(delta.calls):
        events.append(chunk_event(request_id, created, {"tool_calls": [{"index": index, "id": tool_call_id(request_id, index), "type": "function",
                                                                          "function": {"name": call.name, "arguments": call.arguments}}]}))
    return events


def usage_event(request_id: str, created: int, result: GenerationResult) -> bytes:
    """stream_options.include_usage の最後の usage event（choices は空）。"""
    payload = {"id": request_id, "object": "chat.completion.chunk", "created": created, "model": MODEL_NAME, "choices": [],
               "usage": {"prompt_tokens": result.usage.prompt_tokens, "completion_tokens": result.usage.completion_tokens,
                         "total_tokens": result.usage.total_tokens}}
    return b"data: " + json.dumps(payload, ensure_ascii=False).encode("utf-8") + b"\n\n"


def error_event(kind: str) -> bytes:
    """stream 途中の失敗（HTTP ステータスは既に 200 のため event で伝える）。"""
    payload = {"error": {"message": kind, "type": kind}}
    return b"data: " + json.dumps(payload, ensure_ascii=False).encode("utf-8") + b"\n\n"
