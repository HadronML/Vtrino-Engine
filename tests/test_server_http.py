"""OpenAI 互換 HTTP（非 stream・SSE・tool・reasoning・cancel・FIFO・queue 上限）を loopback で検査する。

toy 合成重み（48層・512 expert）と配布 template・合成 byte tokenizer を使う。SSE の chunk 列を組み直した結果が
非 stream の結果と一致することを確かめる。
"""

from __future__ import annotations

import http.client
import json
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from vtrino_engine.chat.template import ChatTemplate, ChatTokenizer
from vtrino_engine.engine import Engine, EngineConfig
from vtrino_engine.server.app import ServerConfig, make_server

TEMPLATE = Path(__file__).parent / "fixtures" / "chat" / "chat_template.jinja"
EOS = 248044


@pytest.fixture(scope="module")
def tokenizer(byte_tokenizer: ChatTokenizer) -> ChatTokenizer:
    """合成 byte tokenizer（conftest）を HTTP 検査の名前で使う。"""
    return byte_tokenizer


@pytest.fixture(scope="module")
def template() -> ChatTemplate:
    return ChatTemplate(TEMPLATE.read_text(encoding="utf-8"))


def _serve(tokenizer: ChatTokenizer, template: ChatTemplate, chooser: Callable[[int, tuple[int, ...]], int] | None, *,
           max_queue: int = 4, request_timeout: float = 60.0) -> tuple[Any, str]:
    cfg = EngineConfig(p2t_budget_slots=48 * 10 + 960, turn_store_max_records=8, max_total_tokens=4096, max_output_tokens=512,
                       speculative=None)
    engine = Engine.toy(tokenizer=tokenizer, template=template, config=cfg, chooser=chooser)
    server = make_server(engine, ServerConfig(host="127.0.0.1", port=0, max_queue=max_queue, request_timeout=request_timeout))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host, port = server.server_address[:2]
    return server, f"{host}:{port}"


def _post(addr: str, body: dict[str, Any]) -> tuple[int, dict[str, Any] | str]:
    conn = http.client.HTTPConnection(addr, timeout=60)
    conn.request("POST", "/v1/chat/completions", body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    res = conn.getresponse()
    raw = res.read().decode("utf-8")
    conn.close()
    return res.status, json.loads(raw)


def _sse_events(addr: str, body: dict[str, Any]) -> list[dict[str, Any] | str]:
    conn = http.client.HTTPConnection(addr, timeout=60)
    conn.request("POST", "/v1/chat/completions", body=json.dumps({**body, "stream": True}).encode(),
                 headers={"Content-Type": "application/json"})
    res = conn.getresponse()
    assert res.status == 200
    assert res.getheader("Content-Type", "").startswith("text/event-stream")
    raw = res.read().decode("utf-8")
    conn.close()
    events: list[dict[str, Any] | str] = []
    for block in raw.split("\n\n"):
        if not block.strip():
            continue
        assert block.startswith("data: ")
        payload = block[len("data: ") :]
        events.append(payload if payload == "[DONE]" else json.loads(payload))
    return events


def _rebuild(events: list[dict[str, Any] | str]) -> dict[str, Any]:
    """SSE の差分を組み直し、非 stream の message と同じ形にする。"""
    content, reasoning, calls, finish, usage = "", "", [], None, None
    for ev in events:
        if ev == "[DONE]":
            continue
        assert isinstance(ev, dict)
        if ev.get("usage") is not None:
            usage = ev["usage"]
        for choice in ev.get("choices", []):
            delta = choice.get("delta", {})
            content += delta.get("content") or ""
            reasoning += delta.get("reasoning_content") or ""
            calls += delta.get("tool_calls") or []
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
    return {"content": content, "reasoning_content": reasoning, "tool_calls": calls, "finish_reason": finish, "usage": usage}


def _text_script(text: str) -> Callable[[int, tuple[int, ...]], int]:
    ids = list(text.encode("utf-8"))

    def choose(i: int, _: tuple[int, ...]) -> int:
        return ids[i] if i < len(ids) else EOS

    return choose


def test_models_and_health_endpoints(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    server, addr = _serve(tokenizer, template, _text_script("ok"))
    try:
        conn = http.client.HTTPConnection(addr, timeout=10)
        conn.request("GET", "/v1/models")
        models = json.loads(conn.getresponse().read())
        assert models["data"][0]["id"] == "Vtrino-V1-Flash"
        conn.request("GET", "/health")
        assert json.loads(conn.getresponse().read()) == {"status": "ok"}
        conn.close()
    finally:
        server.shutdown()
        server.server_close()


def test_non_stream_result_has_openai_shape(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    server, addr = _serve(tokenizer, template, _text_script("答え"))
    try:
        status, body = _post(addr, {"model": "Vtrino-V1-Flash", "messages": [{"role": "user", "content": "x"}],
                                    "chat_template_kwargs": {"enable_thinking": False}})
        assert status == 200
        assert body["object"] == "chat.completion"
        choice = body["choices"][0]
        assert choice["finish_reason"] == "stop"
        assert choice["message"]["role"] == "assistant"
        assert choice["message"]["content"] == "答え"
        # 返す生成列は本文の token。EOS は含めない（usage も本文 token 数）。
        assert body["usage"]["completion_tokens"] == len("答え".encode())
        assert body["usage"]["total_tokens"] == body["usage"]["prompt_tokens"] + body["usage"]["completion_tokens"]
    finally:
        server.shutdown()
        server.server_close()


def test_reasoning_is_split_from_content(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    text = "まず考える\n</think>\n\n最終答え"
    server, addr = _serve(tokenizer, template, _text_script(text))
    try:
        _, body = _post(addr, {"model": "Vtrino-V1-Flash", "messages": [{"role": "user", "content": "x"}]})
        msg = body["choices"][0]["message"]
        assert msg["reasoning_content"] == "まず考える\n"
        assert msg["content"] == "最終答え"
    finally:
        server.shutdown()
        server.server_close()


def test_stream_chunks_match_non_stream(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    text = "考え\n</think>\n\n本文です"
    server, addr = _serve(tokenizer, template, _text_script(text))
    try:
        body = {"model": "Vtrino-V1-Flash", "messages": [{"role": "user", "content": "x"}]}
        _, whole = _post(addr, body)
        events = _sse_events(addr, {**body, "stream_options": {"include_usage": True}})
        assert events[-1] == "[DONE]"
        rebuilt = _rebuild(events)
        msg = whole["choices"][0]["message"]
        assert rebuilt["content"] == msg["content"] == "本文です"
        assert rebuilt["reasoning_content"] == msg["reasoning_content"] == "考え\n"
        assert rebuilt["finish_reason"] == whole["choices"][0]["finish_reason"] == "stop"
        assert rebuilt["usage"] == whole["usage"]
    finally:
        server.shutdown()
        server.server_close()


def test_tool_call_is_returned_as_openai_tool_calls(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    tool_text = ("調べます。\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\n東京\n</parameter>\n"
                 "</function>\n</tool_call>")
    server, addr = _serve(tokenizer, template, _text_script(tool_text))
    try:
        body = {"model": "Vtrino-V1-Flash", "messages": [{"role": "user", "content": "天気"}],
                "chat_template_kwargs": {"enable_thinking": False}, "max_tokens": 512,
                "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {
                    "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]}
        status, whole = _post(addr, body)
        assert status == 200
        choice = whole["choices"][0]
        assert choice["finish_reason"] == "tool_calls"
        call = choice["message"]["tool_calls"][0]
        assert call["type"] == "function" and call["function"]["name"] == "get_weather"
        assert json.loads(call["function"]["arguments"]) == {"city": "東京"}
        assert choice["message"]["content"] == "調べます。\n\n"
        events = _sse_events(addr, body)
        rebuilt = _rebuild(events)
        assert rebuilt["tool_calls"][0]["function"] == call["function"]
        assert rebuilt["finish_reason"] == "tool_calls"
    finally:
        server.shutdown()
        server.server_close()


def test_unknown_tool_output_is_returned_as_content_not_a_silent_drop(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    """E-H13（ユーザー決定 2026-11-21）: 未提示の tool の出力は engine を止めず、本文を content で返す（黙って捨てない）。"""
    bad = "<tool_call>\n<function=rm_all>\n</function>\n</tool_call>"
    server, addr = _serve(tokenizer, template, _text_script(bad))
    try:
        body = {"model": "Vtrino-V1-Flash", "messages": [{"role": "user", "content": "x"}],
                "chat_template_kwargs": {"enable_thinking": False}, "max_tokens": 512,
                "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {}}}]}
        status, out = _post(addr, body)
        assert status == 200 and isinstance(out, dict)
        assert out["choices"][0]["message"]["content"] == bad and "tool_calls" not in out["choices"][0]["message"]
        assert out["x_vtrino"]["tool_call_malformed"] == {"reason": "tool was not offered: rm_all"}
    finally:
        server.shutdown()
        server.server_close()


def test_invalid_request_is_400_with_reason(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    server, addr = _serve(tokenizer, template, _text_script("x"))
    try:
        status, out = _post(addr, {"model": "Vtrino-V1-Flash", "messages": [{"role": "user", "content": "x"}], "n": 2})
        assert status == 400
        assert "n" in out["error"]["message"]
    finally:
        server.shutdown()
        server.server_close()


def test_multi_turn_over_http_reuses_prefix(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    """client が前の応答（reasoning_content を含む）をそのまま返せば splice（決定「C」）、変えれば再描画。"""
    ids = list(b"A") + [248046]  # 通常の assistant turn は <|im_end|> で終わる（splice はこの時だけ）

    def script(i: int, _: tuple[int, ...]) -> int:
        return ids[min(i, len(ids) - 1)]

    server, addr = _serve(tokenizer, template, script)
    try:
        user1 = {"role": "user", "content": "一問目"}
        _, first = _post(addr, {"model": "Vtrino-V1-Flash", "messages": [user1]})
        echo = {k: v for k, v in first["choices"][0]["message"].items() if k in ("role", "content", "reasoning_content")}
        status, second = _post(addr, {"model": "Vtrino-V1-Flash", "messages": [user1, echo, {"role": "user", "content": "二問目"}]})
        assert status == 200
        assert second["usage"]["prompt_tokens"] > 0
        assert second["x_vtrino"]["kv_path"] == "splice"
        assert second["x_vtrino"]["kv_reused_tokens"] == first["usage"]["prompt_tokens"] + first["usage"]["completion_tokens"]
        assert second["x_vtrino"]["p2t_matched_turn"] == first["id"]
        assert second["x_vtrino"]["p2t_has_history"] is True
        edited = {**echo, "content": "別の答え"}
        status, third = _post(addr, {"model": "Vtrino-V1-Flash", "messages": [
            user1, echo, {"role": "user", "content": "二問目"}, edited, {"role": "user", "content": "三問目"}]})
        assert status == 200
        assert third["x_vtrino"]["kv_path"] != "splice"
    finally:
        server.shutdown()
        server.server_close()


def _slow_script(total: int) -> Callable[[int, tuple[int, ...]], int]:
    def choose(i: int, _: tuple[int, ...]) -> int:
        return 65 if i < total else EOS

    return choose


def test_queue_full_is_429_and_fifo_order_is_kept(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    gate = threading.Event()
    order: list[str] = []

    def gated(i: int, _: tuple[int, ...]) -> int:
        if i == 0:
            gate.wait(10)
        return 65 if i < 2 else EOS

    server, addr = _serve(tokenizer, template, gated, max_queue=1)
    results: dict[str, int] = {}

    def fire(name: str) -> None:
        status, _ = _post(addr, {"model": "Vtrino-V1-Flash", "messages": [{"role": "user", "content": name}]})
        results[name] = status
        order.append(name)

    try:
        first = threading.Thread(target=fire, args=("run",))
        first.start()
        threading.Event().wait(0.3)
        second = threading.Thread(target=fire, args=("wait",))
        second.start()
        threading.Event().wait(0.3)
        status, body = _post(addr, {"model": "Vtrino-V1-Flash", "messages": [{"role": "user", "content": "over"}]})
        assert status == 429
        assert body["error"]["code"] == 429
        gate.set()
        first.join(30)
        second.join(30)
        assert results["run"] == 200 and results["wait"] == 200
        assert order == ["run", "wait"]
    finally:
        gate.set()
        server.shutdown()
        server.server_close()


def test_client_disconnect_cancels_generation(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    produced: list[int] = []

    def endless(i: int, _: tuple[int, ...]) -> int:
        produced.append(i)
        return 65

    server, addr = _serve(tokenizer, template, endless)
    try:
        conn = http.client.HTTPConnection(addr, timeout=30)
        body = {"model": "Vtrino-V1-Flash", "messages": [{"role": "user", "content": "x"}], "stream": True, "max_tokens": 60}
        conn.request("POST", "/v1/chat/completions", body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        res = res_read_first(conn)
        assert res
        conn.close()  # 途中で切断
        threading.Event().wait(1.0)
        count = len(produced)
        threading.Event().wait(0.5)
        assert len(produced) == count, "切断後も生成が続いている"
        status, _ = _post(addr, {"model": "Vtrino-V1-Flash", "messages": [{"role": "user", "content": "次"}], "max_tokens": 2})
        assert status == 200
    finally:
        server.shutdown()
        server.server_close()


def res_read_first(conn: http.client.HTTPConnection) -> bytes:
    """SSE の最初の chunk だけを読む。"""
    res = conn.getresponse()
    return res.read1(64)


def _iter(events: list[dict[str, Any] | str]) -> Iterator[Any]:
    yield from events


def test_history_pool_reaches_engine_and_is_reported(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    """request の x_vtrino.history_pool が engine に届き、区間数と読込件数を x_vtrino に出す。"""
    ids = list(b"Z") + [248046]

    def script(i: int, _: tuple[int, ...]) -> int:
        return ids[min(i, len(ids) - 1)]

    server, addr = _serve(tokenizer, template, script)
    try:
        history = [{"role": "user", "content": "一"}, {"role": "assistant", "content": "甲"}, {"role": "user", "content": "二"}]
        _, c = _post(addr, {"model": "Vtrino-V1-Flash", "messages": history})
        assert c["x_vtrino"]["history_pool"] == "c" and c["x_vtrino"]["prefill_segments"] == 2
        _, b = _post(addr, {"model": "Vtrino-V1-Flash", "messages": [{"role": "user", "content": "別"}, *history[1:]],
                            "x_vtrino": {"history_pool": "b"}})
        assert b["x_vtrino"]["history_pool"] == "b" and b["x_vtrino"]["prefill_segments"] == 1
        assert isinstance(b["x_vtrino"]["loaded_experts"], int)
    finally:
        server.shutdown()
        server.server_close()


def _get(addr: str, path: str) -> tuple[int, dict[str, Any]]:
    conn = http.client.HTTPConnection(addr, timeout=10)
    conn.request("GET", path)
    res = conn.getresponse()
    body = json.loads(res.read())
    conn.close()
    return res.status, body


def test_engine_failure_turns_health_and_models_to_503_and_stops_the_server(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    """A30 の教訓: engine の生成が例外で止まったら、/health・/v1/models は 503 と理由を返し、以後の request も 503。
    exit_on_engine_failure なら障害の応答を返した後に server が止まる（serve は非 0 で終わる）。止まっていない時は従来どおり 200。"""

    def broken(i: int, _: tuple[int, ...]) -> int:
        raise RuntimeError("synthetic engine fault")

    cfg = EngineConfig(p2t_budget_slots=48 * 10 + 960, turn_store_max_records=8, max_total_tokens=4096, max_output_tokens=512,
                       speculative=None)
    engine = Engine.toy(tokenizer=tokenizer, template=template, config=cfg, chooser=broken)
    server = make_server(engine, ServerConfig(host="127.0.0.1", port=0, max_queue=4, request_timeout=60.0,
                                              exit_on_engine_failure=True))
    loop = threading.Thread(target=server.serve_forever, daemon=True)
    loop.start()
    host, port = server.server_address[:2]
    addr = f"{host}:{port}"
    try:
        assert _get(addr, "/health") == (200, {"status": "ok"})
        status, body = _post(addr, {"model": "Vtrino-V1-Flash", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4})
        assert status == 502 and "synthetic engine fault" in json.dumps(body)
        assert server.vtrino_app.scheduler.broken is not None  # type: ignore[attr-defined]
        loop.join(timeout=10)
        assert not loop.is_alive()  # 障害の応答の後に serve_forever が止まった
    finally:
        if loop.is_alive():
            server.shutdown()
        server.server_close()


def test_broken_scheduler_reports_503_on_health_and_models(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    """exit_on_engine_failure=False（既定）でも、止まった engine は /health・/v1/models で 503 と理由を返し、新しい request は 503。"""

    def broken(i: int, _: tuple[int, ...]) -> int:
        raise RuntimeError("synthetic engine fault")

    cfg = EngineConfig(p2t_budget_slots=48 * 10 + 960, turn_store_max_records=8, max_total_tokens=4096, max_output_tokens=512,
                       speculative=None)
    engine = Engine.toy(tokenizer=tokenizer, template=template, config=cfg, chooser=broken)
    server = make_server(engine, ServerConfig(host="127.0.0.1", port=0, max_queue=4, request_timeout=60.0))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host, port = server.server_address[:2]
    addr = f"{host}:{port}"
    try:
        status, _ = _post(addr, {"model": "Vtrino-V1-Flash", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4})
        assert status == 502
        for path in ("/health", "/v1/models"):
            code, body = _get(addr, path)
            assert code == 503 and body["status"] == "failed" and "synthetic engine fault" in body["error"]["message"]
        status, body = _post(addr, {"model": "Vtrino-V1-Flash", "messages": [{"role": "user", "content": "again"}], "max_tokens": 4})
        assert status == 503 and body["error"]["type"] == "engine_unavailable"
    finally:
        server.shutdown()
        server.server_close()
