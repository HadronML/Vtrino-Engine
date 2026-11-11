"""OpenAI 互換 request の正規化（既定値・未対応 field の明示拒否・effort と template の対応）。"""

from __future__ import annotations

from typing import Any

import pytest

from vtrino_engine.backends.base import Sampling
from vtrino_engine.chat.request import MODEL_NAME, RequestError, normalize_request

MSG = [{"role": "user", "content": "こんにちは"}]


def _body(**kw: Any) -> dict[str, Any]:
    return {"model": MODEL_NAME, "messages": MSG, **kw}


def test_defaults_are_thinking_on_with_engine_sampling() -> None:
    r = normalize_request(_body())
    assert r.template_kwargs == {"enable_thinking": True, "reasoning_effort": "xhigh"}
    assert r.effort == "xhigh"
    assert r.sampling == Sampling()
    assert r.stream is False and r.include_usage is False
    assert r.max_tokens is None and r.stop == ()


def test_non_thinking_does_not_switch_sampling_defaults() -> None:
    """思考なしでも既定 sampling を自動で変えない（2026-11-10 決定）。"""
    r = normalize_request(_body(reasoning_effort="none"))
    assert r.template_kwargs == {"enable_thinking": False}
    assert r.effort == "none"  # 要求名を保持し、template 値は template_kwargs で決まる
    assert r.sampling == Sampling()


@pytest.mark.parametrize(("given", "template_effort"), [("low", "low"), ("minimal", "low"), ("medium", "medium"), ("high", "xhigh")])
def test_effort_names_map_to_template_values(given: str, template_effort: str) -> None:
    r = normalize_request(_body(reasoning={"effort": given}))
    assert r.template_kwargs["reasoning_effort"] == template_effort


def test_sampling_fields_override_defaults() -> None:
    r = normalize_request(_body(temperature=0.6, top_p=0.9, top_k=-1, min_p=0.05, presence_penalty=0.0,
                                frequency_penalty=0.5, repetition_penalty=1.1, seed=7))
    assert (r.sampling.temperature, r.sampling.top_p, r.sampling.top_k, r.sampling.min_p) == (0.6, 0.9, 0, 0.05)
    assert (r.sampling.presence, r.sampling.frequency, r.sampling.repetition) == (0.0, 0.5, 1.1)
    assert r.seed == 7


@pytest.mark.parametrize(
    "extra",
    [
        {"n": 2},
        {"logprobs": True},
        {"response_format": {"type": "json_object"}},
        {"temperature": 3.0},
        {"top_p": 0.0},
        {"top_k": 0.5},
        {"max_tokens": 0},
        {"max_tokens": 65537},
        {"max_tokens": 5, "max_completion_tokens": 6},
        {"stream": "yes"},
        {"stream_options": {"include_usage": True}, "stream": False},
        {"reasoning_effort": "high", "reasoning": {"effort": "low"}},
        {"chat_template_kwargs": {"enable_thinking": True}, "reasoning_effort": "none"},
    ],
)
def test_invalid_or_unsupported_fields_are_rejected(extra: dict[str, Any]) -> None:
    with pytest.raises(RequestError):
        normalize_request(_body(**extra))


def test_unknown_top_level_field_and_model_are_rejected() -> None:
    with pytest.raises(RequestError):
        normalize_request(_body(frequency=1))
    with pytest.raises(RequestError):
        normalize_request({"model": "other", "messages": MSG})


def test_message_name_field_is_rejected_not_dropped() -> None:
    """template が描画しない field を黙って捨てない。"""
    with pytest.raises(RequestError):
        normalize_request(_body(messages=[{"role": "user", "content": "x", "name": "alice"}]))


def test_text_blocks_are_joined_and_images_rejected() -> None:
    r = normalize_request(_body(messages=[{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]))
    assert r.messages[0]["content"] == "ab"
    with pytest.raises(RequestError):
        normalize_request(_body(messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]))


def test_last_message_must_be_user_or_tool() -> None:
    with pytest.raises(RequestError):
        normalize_request(_body(messages=[{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]))


def test_tool_round_trip_requires_matching_results() -> None:
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
    assistant = {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"東京\"}"}}]}
    ok = normalize_request(_body(tools=tools, messages=[MSG[0], assistant, {"role": "tool", "tool_call_id": "c1", "content": "晴れ"}]))
    # OpenAI の arguments（JSON 文字列）は template 用に mapping へ変換する
    assert ok.messages[1]["tool_calls"][0]["function"]["arguments"] == {"city": "東京"}
    assert ok.tool_schemas == {"get_weather": {"type": "object"}}
    with pytest.raises(RequestError):
        normalize_request(_body(tools=tools, messages=[MSG[0], assistant, {"role": "tool", "tool_call_id": "zz", "content": "x"}]))
    with pytest.raises(RequestError):
        normalize_request(_body(tools=tools, messages=[MSG[0], assistant]))


def test_tool_choice_none_hides_tools_and_named_choice_is_checked() -> None:
    tools = [{"type": "function", "function": {"name": "a", "parameters": {}}}, {"type": "function", "function": {"name": "b", "parameters": {}}}]
    r = normalize_request(_body(tools=tools, tool_choice="none"))
    assert r.tool_schemas == {}
    named = normalize_request(_body(tools=tools, tool_choice={"type": "function", "function": {"name": "b"}}))
    assert named.tool_schemas == {"b": {}}
    with pytest.raises(RequestError):
        normalize_request(_body(tools=tools, tool_choice={"type": "function", "function": {"name": "zz"}}))
    with pytest.raises(RequestError):
        normalize_request(_body(tool_choice="required"))


def test_chat_template_kwargs_pass_through_and_must_be_scalars() -> None:
    r = normalize_request(_body(chat_template_kwargs={"preserve_thinking": False}))
    assert r.template_kwargs == {"enable_thinking": True, "reasoning_effort": "xhigh", "preserve_thinking": False}
    with pytest.raises(RequestError):
        normalize_request(_body(chat_template_kwargs={"preserve_thinking": {"x": 1}}))


def test_stream_options_and_stop_forms() -> None:
    r = normalize_request(_body(stream=True, stream_options={"include_usage": True}, stop="END"))
    assert r.stream and r.include_usage and r.stop == ("END",)
    r2 = normalize_request(_body(stop=["A", "B"]))
    assert r2.stop == ("A", "B")


def test_enable_thinking_false_alone_disables_thinking_without_conflict() -> None:
    """enable_thinking だけを明示すると、effort の既定（xhigh）と食い違っても拒否せず思考の有無に従う。"""
    r = normalize_request(_body(chat_template_kwargs={"enable_thinking": False}))
    assert r.template_kwargs == {"enable_thinking": False}
    assert r.effort == "none"


def test_enable_thinking_conflicts_only_with_an_explicit_effort() -> None:
    with pytest.raises(RequestError):
        normalize_request(_body(reasoning_effort="low", chat_template_kwargs={"enable_thinking": False}))


def test_x_vtrino_history_pool_is_validated() -> None:
    """KV の無い会話の pool の方式を request で選べる（a・b・c）。省略は None（engine 設定の既定）。語彙外・未知 key は 400。"""
    from vtrino_engine.chat.request import RequestError, normalize_request

    base = {"model": "Vtrino-V1-Flash", "messages": [{"role": "user", "content": "x"}]}
    assert normalize_request(base).history_pool is None
    assert normalize_request({**base, "x_vtrino": {"history_pool": "b"}}).history_pool == "b"
    for bad in ({"history_pool": "z"}, {"other": 1}, "c"):
        with pytest.raises(RequestError):
            normalize_request({**base, "x_vtrino": bad})
