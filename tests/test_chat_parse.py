"""reasoning・content・tool_call の分離と、ストリーミング差分が最終結果と一致することを検査する（CPU・純 Python）。"""

from __future__ import annotations

import json
from typing import Any

import pytest

from vtrino_engine.chat.parse import Delta, OutputError, StreamParser, ToolCall, stop_cut, stop_holdback

TOOLS: dict[str, dict[str, Any]] = {
    "get_weather": {
        "type": "object",
        "properties": {"city": {"type": "string"}, "days": {"type": "integer"}, "metric": {"type": "boolean"}},
        "required": ["city"],
    },
}
CALL_TEXT = (
    "調べます。\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\n東京\n</parameter>\n"
    "<parameter=days>\n3\n</parameter>\n<parameter=metric>\ntrue\n</parameter>\n</function>\n</tool_call>"
)


def _run(text: str, *, thinking: bool, tools: dict[str, dict[str, Any]] | None, step: int = 1) -> tuple[Delta, list[Delta]]:
    """text を step 文字ずつ流し、全差分と finish の結果を返す。"""
    parser = StreamParser(thinking=thinking, tools=tools)
    deltas = [parser.feed(text[i : i + step]) for i in range(0, len(text), step)]
    deltas.append(parser.finish())
    return _sum(deltas), deltas


def _sum(deltas: list[Delta]) -> Delta:
    out = Delta()
    for d in deltas:
        out = Delta(out.reasoning + d.reasoning, out.content + d.content, (*out.calls, *d.calls))
    return out


def test_reasoning_is_split_at_think_close() -> None:
    total, _ = _run("考え中\n</think>\n\n答え", thinking=True, tools=None)
    assert total.reasoning == "考え中\n"
    assert total.content == "答え"
    assert total.calls == ()


def test_thinking_without_close_is_all_reasoning() -> None:
    total, _ = _run("途中で止まった", thinking=True, tools=None)
    assert (total.reasoning, total.content) == ("途中で止まった", "")


def test_without_thinking_think_tag_is_content() -> None:
    total, _ = _run("<think>x", thinking=False, tools=None)
    assert (total.reasoning, total.content) == ("", "<think>x")


def test_tool_call_is_parsed_with_schema_types() -> None:
    total, _ = _run(CALL_TEXT, thinking=False, tools=TOOLS)
    assert total.content == "調べます。\n\n"
    assert total.calls == (ToolCall("get_weather", json.dumps({"city": "東京", "days": 3, "metric": True}, ensure_ascii=False)),)


@pytest.mark.parametrize(
    "text",
    [
        "<tool_call>\n<function=rm_all>\n</function>\n</tool_call>",
        "<tool_call>\n<function=get_weather>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>",
        "<tool_call>\n<function=get_weather>\n<parameter=city>\n東京\n</parameter>\n<parameter=days>\nabc\n</parameter>\n</function>\n</tool_call>",
        "<tool_call>\n<function=get_weather>\n<parameter=city>\n東京\n</parameter>\n<parameter=zzz>\n1\n</parameter>\n</function>\n</tool_call>",
    ],
)
def test_invalid_tool_calls_are_rejected(text: str) -> None:
    """未知の tool、必須欠落、整数の不正、schema 外の引数はすべて明示エラー（黙って捨てない）。"""
    with pytest.raises(OutputError):
        _run(text, thinking=False, tools=TOOLS)


def test_unclosed_tool_call_is_error_only_at_finish() -> None:
    text = "<tool_call>\n<function=get_weather>\n<parameter=city>\n東京\n</parameter>\n</function>"
    parser = StreamParser(thinking=False, tools=TOOLS)
    partial = parser.feed(text)
    assert partial.calls == () and partial.content == ""
    with pytest.raises(OutputError):
        parser.finish()


def test_tools_disabled_keeps_tool_markup_as_text() -> None:
    total, _ = _run(CALL_TEXT, thinking=False, tools=None)
    assert total.calls == ()
    assert "<tool_call>" in total.content


@pytest.mark.parametrize("step", [1, 2, 5, 1000])
def test_stream_deltas_equal_for_any_chunking(step: int) -> None:
    """トークン境界がどこでも（1文字ずつ・まとめて）、差分の総和は同じ。"""
    text = "まず確認。\n</think>\n\n結論: 1+1=2"
    total, _ = _run(text, thinking=True, tools=None, step=step)
    assert (total.reasoning, total.content) == ("まず確認。\n", "結論: 1+1=2")


@pytest.mark.parametrize("step", [1, 3])
def test_stream_with_tool_call_equals_final(step: int) -> None:
    total, _ = _run(CALL_TEXT, thinking=False, tools=TOOLS, step=step)
    assert total.content == "調べます。\n\n"
    assert len(total.calls) == 1


def test_no_partial_marker_is_emitted_as_content() -> None:
    """<tool_call> の途中まで来た差分は content に出さず、続きで確定する。"""
    parser = StreamParser(thinking=False, tools=TOOLS)
    first = parser.feed("答え <tool_")
    assert first.content == "答え "
    second = parser.feed("call>\n<function=get_weather>\n<parameter=city>\n東京\n</parameter>\n</function>\n</tool_call>")
    assert second.calls and second.content == ""


def test_parallel_calls_are_both_returned() -> None:
    one = "<tool_call>\n<function=get_weather>\n<parameter=city>\n東京\n</parameter>\n</function>\n</tool_call>"
    total, _ = _run(one + one, thinking=False, tools=TOOLS)
    assert len(total.calls) == 2


def test_stop_cut_and_holdback() -> None:
    assert stop_cut("ab STOP cd", ("STOP",)) == 3
    assert stop_cut("ab", ("STOP",)) is None
    assert stop_holdback("abc<|", ("<|im_end|>",)) == 2
    assert stop_holdback("abc", ("<|im_end|>",)) == 0
