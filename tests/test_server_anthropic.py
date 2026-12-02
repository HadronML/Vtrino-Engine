"""Anthropic Messages API（`POST /v1/messages`、U2）を loopback で検査する。

OpenAI 形の経路（test_server_http）と同じ toy engine・合成 byte tokenizer を使う。応答の形（text・thinking・tool_use・stop_reason・usage）、
SSE の event 列を組み直した結果が非 stream と一致すること、履歴の tool_use・tool_result が受理されること、未対応の入力が
Anthropic の error 形の 400 になること（黙って捨てない）を確かめる。
"""

from __future__ import annotations

import http.client
import json
from typing import Any

import pytest

from tests.test_server_http import TEMPLATE, _serve, _text_script
from vtrino_engine.chat.template import ChatTemplate, ChatTokenizer
from vtrino_engine.server import anthropic as anth


@pytest.fixture(scope="module")
def tokenizer(byte_tokenizer: ChatTokenizer) -> ChatTokenizer:
    """合成 byte tokenizer（conftest）。"""
    return byte_tokenizer


@pytest.fixture(scope="module")
def template() -> ChatTemplate:
    return ChatTemplate(TEMPLATE.read_text(encoding="utf-8"))


TOOLS = [{"name": "get_weather", "description": "weather", "input_schema": {
    "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]
TOOL_TEXT = ("調べます。\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\n東京\n</parameter>\n</function>\n</tool_call>")


def _post(addr: str, body: dict[str, Any]) -> tuple[int, Any]:
    conn = http.client.HTTPConnection(addr, timeout=60)
    conn.request("POST", "/v1/messages", body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    res = conn.getresponse()
    raw = res.read().decode("utf-8")
    conn.close()
    if res.getheader("Content-Type", "").startswith("text/event-stream"):
        return res.status, raw
    return res.status, json.loads(raw)


def _events(raw: str) -> list[tuple[str, dict[str, Any]]]:
    out = []
    for block in raw.split("\n\n"):
        if not block.strip():
            continue
        name, data = block.split("\n", 1)
        assert name.startswith("event: ") and data.startswith("data: ")
        out.append((name[len("event: "):], json.loads(data[len("data: "):])))
    return out


def _rebuild(events: list[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
    """SSE を組み直して非 stream の message と同じ形にする（tool_use の input は partial_json を連結して読む）。"""
    blocks: dict[int, dict[str, Any]] = {}
    partial: dict[int, str] = {}
    stop = usage = None
    for name, data in events:
        if name == "content_block_start":
            blocks[data["index"]] = dict(data["content_block"])
        elif name == "content_block_delta":
            d = data["delta"]
            b = blocks[data["index"]]
            if d["type"] == "text_delta":
                b["text"] += d["text"]
            elif d["type"] == "thinking_delta":
                b["thinking"] += d["thinking"]
            else:
                partial[data["index"]] = partial.get(data["index"], "") + d["partial_json"]
        elif name == "message_delta":
            stop, usage = data["delta"]["stop_reason"], data["usage"]
    for i, text in partial.items():
        blocks[i]["input"] = json.loads(text)
    return {"content": [blocks[i] for i in sorted(blocks)], "stop_reason": stop, "usage": usage}


def test_text_and_thinking_blocks_and_stream_matches(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    server, addr = _serve(tokenizer, template, _text_script("考え\n</think>\n\n本文です"))
    try:
        body = {"model": "Vtrino-V1-Flash", "max_tokens": 256, "system": "be brief",
                "messages": [{"role": "user", "content": [{"type": "text", "text": "x"}]}]}
        status, whole = _post(addr, body)
        assert status == 200 and whole["type"] == "message" and whole["role"] == "assistant"
        assert whole["content"] == [{"type": "thinking", "thinking": "考え\n", "signature": ""}, {"type": "text", "text": "本文です"}]
        assert whole["stop_reason"] == "end_turn" and whole["usage"]["output_tokens"] > 0
        status, raw = _post(addr, {**body, "stream": True})
        events = _events(raw)
        assert next(n for n, _ in events) == "message_start" and events[-1][0] == "message_stop"
        rebuilt = _rebuild(events)
        assert rebuilt["content"] == whole["content"] and rebuilt["stop_reason"] == whole["stop_reason"]
        assert rebuilt["usage"] == whole["usage"]
    finally:
        server.shutdown()
        server.server_close()


def test_tool_use_round_trip(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    server, addr = _serve(tokenizer, template, _text_script(TOOL_TEXT))
    try:
        body = {"model": "Vtrino-V1-Flash", "max_tokens": 512, "thinking": {"type": "disabled"}, "tools": TOOLS,
                "messages": [{"role": "user", "content": "天気"}]}
        status, whole = _post(addr, body)
        assert status == 200 and whole["stop_reason"] == "tool_use"
        use = next(b for b in whole["content"] if b["type"] == "tool_use")
        assert use["name"] == "get_weather" and use["input"] == {"city": "東京"} and use["id"].startswith("toolu_")
        rebuilt = _rebuild(_events(_post(addr, {**body, "stream": True})[1]))
        assert next(b for b in rebuilt["content"] if b["type"] == "tool_use")["input"] == {"city": "東京"}
        # 履歴（assistant の tool_use と user の tool_result）を送り返しても受理される
        follow = {**body, "messages": [
            {"role": "user", "content": "天気"},
            {"role": "assistant", "content": whole["content"]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": use["id"], "content": "晴れ"},
                                         {"type": "text", "text": "ありがとう"}]}]}
        status, again = _post(addr, follow)
        assert status == 200 and again["type"] == "message"
    finally:
        server.shutdown()
        server.server_close()


def test_unsupported_input_is_an_anthropic_400(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    server, addr = _serve(tokenizer, template, _text_script("ok"))
    try:
        base = {"model": "Vtrino-V1-Flash", "max_tokens": 16, "messages": [{"role": "user", "content": "x"}]}
        cases = [
            {k: v for k, v in base.items() if k != "max_tokens"},
            {**base, "messages": [{"role": "user", "content": [{"type": "image", "source": {}}]}]},
            {**base, "service_tier": "auto"},
            {**base, "model": "claude-opus"},
        ]
        for body in cases:
            status, err = _post(addr, body)
            assert status == 400 and err["type"] == "error" and err["error"]["type"] == "invalid_request_error", body
    finally:
        server.shutdown()
        server.server_close()


def test_conversion_rules() -> None:
    """変換の単体: tool_choice・stop_sequences・thinking・tool_result の is_error。"""
    out = anth.openai_body({"model": "Vtrino-V1-Flash", "max_tokens": 8, "stop_sequences": ["END"], "tools": TOOLS,
                            "tool_choice": {"type": "any", "disable_parallel_tool_use": True}, "thinking": {"type": "enabled", "budget_tokens": 1024},
                            "messages": [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "is_error": True,
                                                                       "content": [{"type": "text", "text": "boom"}]}]}]})
    assert out["tool_choice"] == "required" and out["parallel_tool_calls"] is False and out["stop"] == ["END"]
    assert out["chat_template_kwargs"] == {"enable_thinking": True}
    assert out["messages"] == [{"role": "tool", "tool_call_id": "t1", "content": "[tool error] boom"}]
    assert anth.openai_body({"model": "Vtrino-V1-Flash", "max_tokens": 8, "tools": TOOLS, "tool_choice": {"type": "tool", "name": "get_weather"},
                             "messages": [{"role": "user", "content": "x"}]})["tool_choice"] == {"type": "function", "function": {"name": "get_weather"}}
