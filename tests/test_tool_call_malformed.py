"""E-H13（ユーザー決定 2026-11-21）: 崩れた tool call はその request だけの扱い。engine・scheduler は止めない。

- 応答は 200。content に生成の本文（reasoning は従来どおり分ける）、tool_calls なし、finish_reason は通常どおり。
- 記録: `GenerationResult.tool_call_malformed`（理由）、`x_vtrino.tool_call_malformed`（非 stream の応答と stream の最後の chunk）、
  log（英語 `tool_call_malformed: request=... reason=... total=...`）、`Engine.tool_call_malformed_total`（崩れた回数）。
- stream（SSE）でも同じ規則。途中で流した差分を組み直すと非 stream の content と一致し、tool_calls の差分は出ない。
- 崩れの後の次の request は通る。本物の engine 障害（forward の BLOCK・非有限）は従来どおり scheduler を止める（以後 503）。
toy 合成重み・合成 byte tokenizer・配布 template（CPU）。
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tests.test_server_http import EOS, _post, _rebuild, _sse_events
from vtrino_engine.chat.template import ChatTemplate, ChatTokenizer
from vtrino_engine.engine import Engine, EngineConfig
from vtrino_engine.errors import BlockError
from vtrino_engine.server.app import ServerConfig, make_server

TEMPLATE = Path(__file__).parent / "fixtures" / "chat" / "chat_template.jinja"
STUDENT = "check\n</think>\n\n<tool_call>\n<function=bash\n</function\n"  # 学生 serve の実例（p2tv2-4、閉じの `>` 抜け）
GOOD = "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>"
BASH = {"type": "function", "function": {"name": "bash", "parameters": {
    "type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "integer"}}, "required": ["command"]}}}


@pytest.fixture(scope="module")
def tokenizer(byte_tokenizer: ChatTokenizer) -> ChatTokenizer:
    return byte_tokenizer


@pytest.fixture(scope="module")
def template() -> ChatTemplate:
    return ChatTemplate(TEMPLATE.read_text(encoding="utf-8"))


def _scripts(*texts: str) -> Callable[[int, tuple[int, ...]], int]:
    """request ごとに次の文字列を byte の token 列で出す（最後の文字列は以後くり返す）。"""
    state = {"n": -1}

    def choose(i: int, _: tuple[int, ...]) -> int:
        if i == 0:
            state["n"] += 1
        ids = list(texts[min(state["n"], len(texts) - 1)].encode("utf-8"))
        return ids[i] if i < len(ids) else EOS

    return choose


def _serve(tokenizer: ChatTokenizer, template: ChatTemplate, chooser: Callable[[int, tuple[int, ...]], int]) -> tuple[Any, str, Engine]:
    cfg = EngineConfig(p2t_budget_slots=48 * 10 + 960, turn_store_max_records=8, max_total_tokens=4096, max_output_tokens=512,
                       speculative=None)
    engine = Engine.toy(tokenizer=tokenizer, template=template, config=cfg, chooser=chooser)
    server = make_server(engine, ServerConfig(host="127.0.0.1", port=0, max_queue=4, request_timeout=60.0))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host, port = server.server_address[:2]
    return server, f"{host}:{port}", engine


def _body(*, thinking: bool = True) -> dict[str, Any]:
    return {"model": "Vtrino-V1-Flash", "messages": [{"role": "user", "content": "run"}], "max_tokens": 512,
            "chat_template_kwargs": {"enable_thinking": thinking}, "tools": [BASH]}


@pytest.mark.parametrize(("text", "thinking", "content", "reason"), [
    (STUDENT, True, "<tool_call>\n<function=bash\n</function\n", "tool_call is not closed"),
    ("<tool_call>\n<function=rm_all>\n</function>\n</tool_call>", False,
     "<tool_call>\n<function=rm_all>\n</function>\n</tool_call>", "tool was not offered: rm_all"),
    (("<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n<parameter=timeout>\nsoon\n</parameter>\n"
      "</function>\n</tool_call>"), False,
     ("<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n<parameter=timeout>\nsoon\n</parameter>\n"
      "</function>\n</tool_call>"), "timeout must be an integer: 'soon'"),
    ("調べます\n<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>", False,
     "調べます\n<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>", "tool_call is not closed"),
])
def test_malformed_tool_call_is_this_requests_content_and_the_next_request_runs(
        tokenizer: ChatTokenizer, template: ChatTemplate, caplog: pytest.LogCaptureFixture, text: str, thinking: bool,
        content: str, reason: str) -> None:
    server, addr, engine = _serve(tokenizer, template, _scripts(text, GOOD))
    try:
        with caplog.at_level(logging.WARNING, logger="vtrino_engine.engine"):
            status, out = _post(addr, _body(thinking=thinking))
        assert status == 200 and isinstance(out, dict)
        choice = out["choices"][0]
        assert choice["message"]["content"] == content
        assert "tool_calls" not in choice["message"]
        assert choice["finish_reason"] == "stop"
        if thinking:
            assert choice["message"]["reasoning_content"] == "check\n"
        assert out["x_vtrino"]["tool_call_malformed"] == {"reason": reason}
        assert engine.tool_call_malformed_total == 1
        logs = [r.getMessage() for r in caplog.records if r.getMessage().startswith("tool_call_malformed:")]
        assert len(logs) == 1 and f"reason={reason!r}" in logs[0] and "total=1" in logs[0]
        # 次の request（正しい tool call）は通る（scheduler は止まっていない）
        status, nxt = _post(addr, _body(thinking=False))
        assert status == 200 and isinstance(nxt, dict)
        assert nxt["choices"][0]["finish_reason"] == "tool_calls"
        assert json.loads(nxt["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]) == {"command": "ls"}
        assert nxt["x_vtrino"]["tool_call_malformed"] is None
    finally:
        server.shutdown()
        server.server_close()


def test_stream_follows_the_same_rule(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    """SSE: 途中で流した差分を組み直すと非 stream の content と同じ（tool_calls の差分なし）。最後の chunk に理由。"""
    server, addr, _engine = _serve(tokenizer, template, _scripts(STUDENT))
    try:
        _, whole = _post(addr, _body())
        assert isinstance(whole, dict)
        events = _sse_events(addr, _body())
        assert events[-1] == "[DONE]"
        rebuilt = _rebuild(events)
        msg = whole["choices"][0]["message"]
        assert rebuilt["content"] == msg["content"] == "<tool_call>\n<function=bash\n</function\n"
        assert rebuilt["reasoning_content"] == msg["reasoning_content"] == "check\n"
        assert rebuilt["tool_calls"] == [] and rebuilt["finish_reason"] == "stop"
        finals = [e for e in events if isinstance(e, dict) and e.get("choices") and e["choices"][0].get("finish_reason")]
        assert len(finals) == 1 and finals[0]["x_vtrino"] == {"tool_call_malformed": {"reason": "tool_call is not closed"}}
        # 崩れの後も stream・非 stream とも通る
        assert _post(addr, _body())[0] == 200
    finally:
        server.shutdown()
        server.server_close()


def test_stream_of_a_valid_call_has_no_malformed_note(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    server, addr, _engine = _serve(tokenizer, template, _scripts(GOOD))
    try:
        events = _sse_events(addr, _body(thinking=False))
        rebuilt = _rebuild(events)
        assert rebuilt["finish_reason"] == "tool_calls" and len(rebuilt["tool_calls"]) == 1
        finals = [e for e in events if isinstance(e, dict) and e.get("choices") and e["choices"][0].get("finish_reason")]
        assert "x_vtrino" not in finals[0]
    finally:
        server.shutdown()
        server.server_close()


def test_conversation_continues_after_a_malformed_call(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    """崩れた応答の本文を assistant の content としてそのまま返す次の turn は 200 で、KV を splice で再利用する（R1-2）。"""
    im_end = 248046  # 通常の assistant turn は <|im_end|> で終わる（splice はこの時だけ）
    ids = list(STUDENT.encode("utf-8")) + [im_end]

    def script(i: int, _: tuple[int, ...]) -> int:
        return ids[min(i, len(ids) - 1)]

    server, addr, engine = _serve(tokenizer, template, script)
    try:
        body = _body()
        status, first = _post(addr, body)
        assert status == 200 and isinstance(first, dict)
        assert first["x_vtrino"]["tool_call_malformed"] == {"reason": "tool_call is not closed"}
        echo = {k: v for k, v in first["choices"][0]["message"].items() if k in ("role", "content", "reasoning_content")}
        status, second = _post(addr, {**body, "messages": [*body["messages"], echo, {"role": "user", "content": "again"}]})
        assert status == 200 and isinstance(second, dict)
        assert second["x_vtrino"]["kv_path"] == "splice"
        assert engine.tool_call_malformed_total == 2  # 2 回目も同じ本文（script）なので崩れ、また数える
    finally:
        server.shutdown()
        server.server_close()


def test_length_finish_inside_an_unclosed_call_is_content(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    """max_tokens で tool_call の途中で終わっても、finish_reason は length のまま、本文を content で返す。"""
    server, addr, _engine = _serve(tokenizer, template, _scripts(GOOD))
    try:
        status, out = _post(addr, {**_body(thinking=False), "max_tokens": 30})
        assert status == 200 and isinstance(out, dict)
        choice = out["choices"][0]
        assert choice["finish_reason"] == "length"
        assert choice["message"]["content"] == GOOD[:30] and "tool_calls" not in choice["message"]
        assert out["x_vtrino"]["tool_call_malformed"] == {"reason": "tool_call is not closed"}
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("failure", [BlockError("BLOCK forward failed on the device"), ValueError("non-finite routed input")])
def test_a_real_engine_failure_still_stops_the_scheduler(tokenizer: ChatTokenizer, template: ChatTemplate,
                                                         failure: Exception) -> None:
    """本物の engine 障害（forward の BLOCK・非有限）は従来どおり: その request は 502、以後の request は 503。"""
    server, addr, engine = _serve(tokenizer, template, _scripts(STUDENT))
    try:
        assert _post(addr, _body())[0] == 200  # 崩れた tool call では止まらない

        def broken(*args: Any, **kwargs: Any) -> Any:
            raise failure

        engine.generate = broken  # type: ignore[method-assign]
        status, out = _post(addr, _body())
        assert status == 502 and isinstance(out, dict) and out["error"]["type"] == "vtrino_engine_error"
        status, out = _post(addr, _body())
        assert status == 503 and isinstance(out, dict) and out["error"]["type"] == "engine_unavailable"
    finally:
        server.shutdown()
        server.server_close()
