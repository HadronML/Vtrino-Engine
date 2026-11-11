"""配布 chat template の描画（既定 system・tools・reasoning・tool 結果）と、tokenizer の往復。"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from vtrino_engine.chat.template import ChatTemplate, ChatTokenizer, TemplateInputError

TEMPLATE = Path(__file__).parent / "fixtures" / "chat" / "chat_template.jinja"
DEFAULT_SYSTEM = "You are Vtrino-V1-Flash, a large language model developed by HadronML."
THINK_OPEN = "<|im_start|>assistant\n<think>\n"
IM_START = 248045
IM_END = 248046


@pytest.fixture(scope="module")
def template() -> ChatTemplate:
    return ChatTemplate(TEMPLATE.read_text(encoding="utf-8"))


def _render(template: ChatTemplate, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None, **kw: Any) -> str:
    return template.render(messages, tools=tools, kwargs={"enable_thinking": True, **kw})


def test_template_fixture_is_the_distributed_one() -> None:
    """配布 template（final-155/assets）と同じ SHA であることを固定する（別版への無言切替え防止）。"""
    import hashlib

    digest = hashlib.sha256(TEMPLATE.read_bytes()).hexdigest()
    assert digest == "7880780fbbfcc9b488bcce5ffcb911271319a998ffb29999a6cbf237b5667036"


def test_default_system_prompt_is_injected_when_system_is_absent(template: ChatTemplate) -> None:
    text = _render(template, [{"role": "user", "content": "こんにちは"}])
    assert text.startswith("<|im_start|>system\n")
    assert DEFAULT_SYSTEM in text
    assert text.endswith("<|im_start|>user\nこんにちは<|im_end|>\n" + THINK_OPEN)


def test_explicit_system_replaces_default_prompt(template: ChatTemplate) -> None:
    text = _render(template, [{"role": "system", "content": "短く答えよ"}, {"role": "user", "content": "x"}])
    assert DEFAULT_SYSTEM not in text
    assert "<|im_start|>system\n" in text and "短く答えよ<|im_end|>\n" in text
    assert "Reasoning effort" not in text or text.index("短く答えよ") > 0


def test_generation_prompt_thinking_on_and_off(template: ChatTemplate) -> None:
    msgs = [{"role": "user", "content": "x"}]
    assert _render(template, msgs).endswith(THINK_OPEN)
    off = template.render(msgs, tools=None, kwargs={"enable_thinking": False})
    assert off.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_reasoning_effort_is_rendered_and_invalid_is_rejected(template: ChatTemplate) -> None:
    msgs = [{"role": "user", "content": "x"}]
    assert "Reasoning effort is set to low." in _render(template, msgs, reasoning_effort="low")
    with pytest.raises(TemplateInputError):
        _render(template, msgs, reasoning_effort="high")


def test_tools_are_rendered_with_the_template_tojson_escaping(template: ChatTemplate) -> None:
    """配布 template の tojson は非 ASCII と <> を \\uXXXX へ逃がす（HF と同じ描画）。その形を固定する。"""
    tool = {"type": "function", "function": {"name": "get_weather", "description": "天気 <tokyo>", "parameters": {"type": "object"}}}
    text = _render(template, [{"role": "user", "content": "x"}], tools=[tool])
    assert '"name": "get_weather"' in text
    assert "\\u6c17 \\u003ctokyo\\u003e" in text


def test_assistant_tool_call_round_trip(template: ChatTemplate) -> None:
    msgs = [
        {"role": "user", "content": "x"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "調べる",
            "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": {"city": "東京"}}}],
        },
        {"role": "tool", "content": "晴れ"},
        {"role": "user", "content": "ありがとう"},
    ]
    text = _render(template, msgs, tools=[{"type": "function", "function": {"name": "get_weather", "parameters": {}}}])
    assert "<function=get_weather>" in text
    assert "<parameter=city>\n東京\n</parameter>" in text
    assert "<tool_response>\n晴れ\n</tool_response>" in text
    assert "<think>\n調べる\n</think>" in text


def test_system_not_first_is_rejected(template: ChatTemplate) -> None:
    with pytest.raises(TemplateInputError):
        _render(template, [{"role": "user", "content": "x"}, {"role": "system", "content": "後から"}])


def test_byte_tokenizer_round_trip_and_special_ids(byte_tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    text = _render(template, [{"role": "user", "content": "日本語 <tool_call>"}])
    ids = byte_tokenizer.encode(text)
    # system・user・生成プロンプトの 3 箇所に <|im_start|> が出る（既定 system あり）
    assert ids.count(IM_START) == 3 and IM_END in ids
    assert byte_tokenizer.decode(ids) == text


def test_incremental_decoder_emits_only_complete_text(byte_tokenizer: ChatTokenizer) -> None:
    """マルチバイト文字の途中 byte では出力を止め、完成した時点で一度に出す。"""
    from vtrino_engine.chat.template import IncrementalDecoder

    ids = byte_tokenizer.encode("あい")
    dec = IncrementalDecoder(byte_tokenizer)
    pieces = [dec.push(i) for i in ids]
    assert "".join(pieces) + dec.flush() == "あい"
    assert pieces[0] == ""  # 「あ」は3byte なので1byte目では何も出さない


def test_real_tokenizer_markers_are_single_ids() -> None:
    """実配布 tokenizer（opt-in: VTRINO_QWEN_TOKENIZER_DIR）で、会話の区切り・think・tool が単一 ID になる。"""
    raw = os.environ.get("VTRINO_QWEN_TOKENIZER_DIR")
    if not raw:
        pytest.skip("VTRINO_QWEN_TOKENIZER_DIR（配布 tokenizer のディレクトリ）未指定のため skip")
    tok = ChatTokenizer(Path(raw) / "tokenizer.json")
    assert tok.token_id("<|im_start|>") == IM_START
    assert tok.token_id("<|im_end|>") == IM_END
    assert tok.token_id("<think>") == 248068
    assert tok.token_id("</think>") == 248069
    assert tok.token_id("<tool_call>") == 248058
    assert tok.token_id("<|endoftext|>") == 248044
