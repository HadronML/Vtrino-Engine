"""2026-11-28 実機（RTX 3060）で見つけた tool 呼び出しの id の重複の回帰テスト（CPU、HTTP を起動しない）。

以前は応答ごとに `call_{index}` を 0 から振っていた。tool 呼び出しが 2 回ある会話を agent がそのまま送り返すと、
次の request が `BLOCK duplicate tool_call.id` で拒否された。id には request の id を含め、会話の中で一意にする。
"""

from __future__ import annotations

import json

import pytest

from vtrino_engine.chat.request import RequestError, normalize_request
from vtrino_engine.server.app import delta_events, tool_call_id

TOOLS = [{"type": "function", "function": {"name": "bash", "description": "run",
                                           "parameters": {"type": "object", "properties": {"command": {"type": "string"}},
                                                          "required": ["command"]}}}]


def _call(call_id: str) -> dict[str, object]:
    return {"id": call_id, "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": "ls"})}}


def test_ids_of_two_responses_differ_and_the_history_is_accepted() -> None:
    a, b = tool_call_id("chatcmpl-aaa", 0), tool_call_id("chatcmpl-bbb", 0)
    assert a != b and a.startswith("call_") and b.startswith("call_")
    messages = [{"role": "user", "content": "count files"},
                {"role": "assistant", "content": None, "tool_calls": [_call(a)]},
                {"role": "tool", "tool_call_id": a, "content": "42"},
                {"role": "assistant", "content": None, "tool_calls": [_call(b)]},
                {"role": "tool", "tool_call_id": b, "content": "42"},
                {"role": "user", "content": "thanks"}]
    normalize_request({"model": "Vtrino-V1-Flash", "messages": messages, "tools": TOOLS})


def test_the_old_numbering_is_still_rejected_as_a_duplicate() -> None:
    """検査そのものは変えない（同じ id が 2 回あれば BLOCK）。"""
    messages = [{"role": "user", "content": "count files"},
                {"role": "assistant", "content": None, "tool_calls": [_call("call_0")]},
                {"role": "tool", "tool_call_id": "call_0", "content": "42"},
                {"role": "assistant", "content": None, "tool_calls": [_call("call_0")]},
                {"role": "tool", "tool_call_id": "call_0", "content": "42"}]
    with pytest.raises(RequestError, match="duplicate tool_call.id"):
        normalize_request({"model": "Vtrino-V1-Flash", "messages": messages, "tools": TOOLS})


def test_stream_and_non_stream_use_the_same_id() -> None:
    """SSE の delta の id も同じ規則（request の id を含む）。"""
    from vtrino_engine.chat.parse import Delta, ToolCall

    delta = Delta(reasoning="", content="", calls=(ToolCall("bash", json.dumps({"command": "ls"})),))
    events = delta_events("chatcmpl-ccc", 0, delta)
    payload = json.loads(events[0].removeprefix(b"data: ").strip())
    assert payload["choices"][0]["delta"]["tool_calls"][0]["id"] == tool_call_id("chatcmpl-ccc", 0)
