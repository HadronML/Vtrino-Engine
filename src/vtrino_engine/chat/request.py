"""OpenAI 互換 request の正規化（検査・既定値の解決・template 入力の作成）。

未対応 field の黙った無視・切詰め・effort の暗黙退避は禁止し、明示の RequestError にする。
既定 sampling は backends/base.py の Sampling()（Qwen 推奨の思考あり＋presence 1.5）。思考なし用の既定値へは
自動で切り替えない（決定 2026-11-10）。
入力の検査規則は既存の学生 API（Vtrino-V1-Flash `src/vtrino/train/gb2_agent_api.py` の normalize_request）に
合わせる。ただし学習側の journal・評価 hook には依存しない（配布経路では持ち込まない）。
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field
from typing import Any

from vtrino_engine.backends.base import Sampling
from vtrino_engine.errors import BlockError

MODEL_NAME = "Vtrino-V1-Flash"
MAX_OUTPUT_LIMIT = 65_536
MAX_BODY_BYTES = 8 * 1024 * 1024
# reasoning_effort の受理語彙 → 思考の有無と template 値（学生 API の EFFORTS と同じ写像）。
EFFORTS: dict[str, str] = {
    "none": "non-thinking",
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "xhigh",
    "xhigh": "xhigh",
    "non-thinking": "non-thinking",
}
TOP_FIELDS = {
    "model", "messages", "tools", "tool_choice", "parallel_tool_calls", "reasoning_effort", "reasoning",
    "chat_template_kwargs", "max_tokens", "max_completion_tokens", "temperature", "top_p", "top_k", "min_p",
    "presence_penalty", "frequency_penalty", "repetition_penalty", "seed", "stop", "stream", "stream_options", "n", "user",
    "x_vtrino",
}
HISTORY_POOLS = ("a", "b", "c")
MESSAGE_FIELDS = {"role", "content", "tool_calls", "tool_call_id", "reasoning_content", "reasoning"}
ROLES = {"system", "developer", "user", "assistant", "tool"}


class RequestError(BlockError):
    """request の検査失敗（HTTP 400 相当）。理由を文字列で持つ。"""


@dataclass(frozen=True)
class NormalizedRequest:
    """検査済み request。engine と HTTP 層が使う形（表示用の原文は持たない）。"""

    messages: list[dict[str, Any]]
    tool_schemas: dict[str, dict[str, Any]]
    tool_order: tuple[str, ...]
    tools_for_template: list[dict[str, Any]] | None
    template_kwargs: dict[str, Any]
    effort: str
    sampling: Sampling
    seed: int | None
    max_tokens: int | None
    stop: tuple[str, ...]
    stream: bool
    include_usage: bool
    parallel_tool_calls: bool
    raw_body: dict[str, Any] = field(repr=False)
    history_pool: str | None = None  # x_vtrino.history_pool（KV の無い会話の pool の方式）。None は engine の既定


def _x_vtrino(value: Any) -> str | None:
    """vtrino 拡張（`x_vtrino`）。今は history_pool（a・b・c）だけ。未知 key・語彙外は 400。"""
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) - {"history_pool"}:
        raise RequestError("BLOCK x_vtrino must be an object with only {history_pool}")
    pool = value.get("history_pool")
    if pool is not None and pool not in HISTORY_POOLS:
        raise RequestError(f"BLOCK x_vtrino.history_pool must be {HISTORY_POOLS} one of")
    return pool


def _int(value: Any, name: str) -> int:
    """bool を除く整数だけを受け入れる。"""
    if type(value) is not int:
        raise RequestError(f"BLOCK {name} must be an integer")
    return value


def _number(value: Any, name: str, *, lo: float, hi: float) -> float:
    """有限な数（bool 除く）を範囲内で受け入れる。"""
    if type(value) not in (int, float) or not math.isfinite(float(value)) or not lo <= float(value) <= hi:
        raise RequestError(f"BLOCK {name} must be a finite number between {lo} and {hi}")
    return float(value)


def _message_content(content: Any) -> str:
    """文字列、null、または text block だけの配列を文字列にする（画像などは拒否）。"""
    if content is None or isinstance(content, str):
        return "" if content is None else content
    if not isinstance(content, list):
        raise RequestError("BLOCK invalid message content type")
    parts: list[str] = []
    for block in content:
        if not isinstance(block, dict) or set(block) != {"type", "text"} or block["type"] != "text" or not isinstance(block["text"], str):
            raise RequestError("BLOCK content blocks other than text are not supported")
        parts.append(block["text"])
    return "".join(parts)


def normalize_request(body: Any, *, max_output_tokens: int = MAX_OUTPUT_LIMIT) -> NormalizedRequest:
    """JSON 由来の request を検査し、engine 用の形にする。未対応・不正は RequestError。"""
    if not isinstance(body, dict):
        raise RequestError("BLOCK request body must be a JSON object")
    unknown = set(body) - TOP_FIELDS
    if unknown:
        raise RequestError(f"BLOCK unsupported field: {sorted(unknown)}")
    if body.get("model") != MODEL_NAME:
        raise RequestError(f"BLOCK model must be {MODEL_NAME} only")
    raw = copy.deepcopy(body)
    messages = _messages(raw.get("messages"))
    tool_schemas, tool_order, tools = _tools(raw.get("tools", []))
    choice = _tool_choice(raw.get("tool_choice", "auto" if tools else "none"), tool_order)
    if choice == "none":
        tool_schemas_for_template: dict[str, dict[str, Any]] = {}
    elif isinstance(choice, dict):
        name = choice["function"]["name"]
        tool_schemas_for_template = {name: tool_schemas[name]}
    else:
        tool_schemas_for_template = tool_schemas
    parallel = raw.get("parallel_tool_calls", True)
    if type(parallel) is not bool:
        raise RequestError("BLOCK parallel_tool_calls must be a boolean")
    extra = raw.get("chat_template_kwargs", {})
    if not isinstance(extra, dict):
        raise RequestError("BLOCK chat_template_kwargs must be an object")
    for key, value in extra.items():
        if not isinstance(value, (bool, int, str)):
            raise RequestError(f"BLOCK chat_template_kwargs.{key} must be a scalar")
    # enable_thinking だけが明示された時は思考の有無をそれに従わせる（effort は既定の xhigh に任せる）。
    # effort と enable_thinking の両方が明示され、思考の有無が食い違う時だけ拒否する。
    explicit_effort = raw.get("reasoning_effort") is not None or (
        isinstance(raw.get("reasoning"), dict) and raw["reasoning"].get("effort") is not None)
    effort_name, template_effort = _effort(raw)
    if "enable_thinking" in extra:
        wanted = bool(extra["enable_thinking"])
        if explicit_effort and wanted != (template_effort != "non-thinking"):
            raise RequestError("BLOCK enable_thinking and reasoning_effort conflict")
        if not explicit_effort:
            effort_name = "xhigh" if wanted else "none"
            template_effort = "xhigh" if wanted else "non-thinking"
    template_kwargs: dict[str, Any] = {"enable_thinking": template_effort != "non-thinking"}
    if template_effort != "non-thinking":
        template_kwargs["reasoning_effort"] = template_effort
    for key, value in extra.items():
        if key == "reasoning_effort" and value != template_kwargs.get("reasoning_effort"):
            raise RequestError("BLOCK chat_template_kwargs.reasoning_effort and reasoning_effort conflict")
        if key == "enable_thinking":
            continue
        template_kwargs[key] = value
    sampling, seed = _sampling(raw, template_effort)
    max_tokens = _max_tokens(raw, max_output_tokens)
    stop = _stop(raw.get("stop"))
    stream = raw.get("stream", False)
    if type(stream) is not bool:
        raise RequestError("BLOCK stream must be a boolean")
    n = raw.get("n", 1)
    if _int(n, "n") != 1:
        raise RequestError("BLOCK n must be 1")
    options = raw.get("stream_options", {})
    if not isinstance(options, dict) or set(options) - {"include_usage"}:
        raise RequestError("BLOCK stream_options accepts only include_usage")
    include_usage = options.get("include_usage", False)
    if type(include_usage) is not bool:
        raise RequestError("BLOCK include_usage must be a boolean")
    if options and not stream:
        raise RequestError("BLOCK stream_options can only be specified when stream=true")
    for unsupported in ("response_format", "logprobs", "top_logprobs", "logit_bias", "functions", "function_call"):
        if unsupported in raw:
            raise RequestError(f"BLOCK {unsupported} is not supported")
    history_pool = _x_vtrino(raw.get("x_vtrino"))
    return NormalizedRequest(
        history_pool=history_pool,
        messages=messages,
        tool_schemas=tool_schemas_for_template,
        tool_order=tool_order,
        tools_for_template=tools if choice != "none" and tools else None,
        template_kwargs=template_kwargs,
        effort=effort_name,
        sampling=sampling,
        seed=seed,
        max_tokens=max_tokens,
        stop=stop,
        stream=stream,
        include_usage=include_usage,
        parallel_tool_calls=parallel,
        raw_body=raw,
    )


def _messages(value: Any) -> list[dict[str, Any]]:
    """role・content・tool 結果の対応を検査し、template 用に arguments を mapping へ変換する。"""
    if not isinstance(value, list) or not value:
        raise RequestError("BLOCK messages must be a non-empty array")
    pending: set[str] = set()
    seen_calls: set[str] = set()
    out: list[dict[str, Any]] = []
    for index, m in enumerate(value):
        if not isinstance(m, dict) or m.get("role") not in ROLES:
            raise RequestError("BLOCK invalid message role")
        if set(m) - MESSAGE_FIELDS - {"name"}:
            raise RequestError(f"BLOCK unsupported message field: {sorted(set(m) - MESSAGE_FIELDS)}")
        if "name" in m:
            raise RequestError("BLOCK message.name is not supported (the template does not render it)")
        role = m["role"]
        if role == "tool":
            call_id = m.get("tool_call_id")
            if call_id not in pending:
                raise RequestError("BLOCK tool result tool_call_id does not match the preceding tool_calls")
            pending.remove(call_id)
        elif pending:
            raise RequestError("BLOCK another message arrived before all tool_calls results were in")
        content = _message_content(m.get("content"))
        item: dict[str, Any] = {"role": role, "content": content}
        if m.get("tool_calls"):
            if role != "assistant" or not isinstance(m["tool_calls"], list):
                raise RequestError("BLOCK tool_calls is only allowed as an assistant array")
            calls: list[dict[str, Any]] = []
            for call in m["tool_calls"]:
                if not isinstance(call, dict) or call.get("type") != "function" or not isinstance(call.get("id"), str):
                    raise RequestError("BLOCK tool_call must be of type function and have an id")
                function = call.get("function")
                if not isinstance(function, dict) or not isinstance(function.get("name"), str) or not isinstance(function.get("arguments"), str):
                    raise RequestError("BLOCK tool_call.function requires name and arguments (string)")
                if call["id"] in seen_calls:
                    raise RequestError("BLOCK duplicate tool_call.id")
                seen_calls.add(call["id"])
                pending.add(call["id"])
                try:
                    arguments = json.loads(function["arguments"])
                except json.JSONDecodeError as exc:
                    raise RequestError(f"BLOCK tool_call.arguments is not JSON: {exc}") from exc
                if not isinstance(arguments, dict):
                    raise RequestError("BLOCK tool_call.arguments must be a JSON object")
                calls.append({"type": "function", "function": {"name": function["name"], "arguments": arguments}})
            item["tool_calls"] = calls
        if role == "tool":
            item["content"] = content
            item["tool_call_id"] = m["tool_call_id"]
        reasoning = m.get("reasoning_content", m.get("reasoning"))
        if reasoning is not None:
            if not isinstance(reasoning, str):
                raise RequestError("BLOCK reasoning_content must be a string")
            item["reasoning_content"] = reasoning
        out.append(item)
        if index == len(value) - 1 and pending:
            raise RequestError("BLOCK tool results are incomplete before the last message")
    if value[-1]["role"] not in ("user", "tool"):
        raise RequestError("BLOCK the last message must be user or tool")
    if pending:
        raise RequestError("BLOCK missing tool results")
    return out


def _tools(value: Any) -> tuple[dict[str, dict[str, Any]], tuple[str, ...], list[dict[str, Any]]]:
    """function tool だけを受け、名前の重複と schema の形を検査する。"""
    if not isinstance(value, list):
        raise RequestError("BLOCK tools must be an array")
    schemas: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    listed: list[dict[str, Any]] = []
    for tool in value:
        if not isinstance(tool, dict) or tool.get("type") != "function" or not isinstance(tool.get("function"), dict):
            raise RequestError("BLOCK tools must all be of type function")
        function = tool["function"]
        name = function.get("name")
        if not isinstance(name, str) or not name:
            raise RequestError("BLOCK invalid tool name")
        if name in schemas:
            raise RequestError(f"BLOCK duplicate tool name: {name}")
        parameters = function.get("parameters", {})
        if not isinstance(parameters, dict):
            raise RequestError("BLOCK tool.parameters must be an object")
        schemas[name] = parameters
        order.append(name)
        listed.append(tool)
    return schemas, tuple(order), listed


def _tool_choice(value: Any, names: tuple[str, ...]) -> str | dict[str, Any]:
    """auto / none / required / 名指し（function）を受ける。未知の tool 名は拒否する。"""
    if isinstance(value, dict):
        if value.get("type") != "function" or not isinstance(value.get("function"), dict):
            raise RequestError("BLOCK tool_choice object must be of type function")
        name = value["function"].get("name")
        if name not in names:
            raise RequestError(f"BLOCK tool_choice tool name was not offered: {name}")
        return value
    if value == "required" and not names:
        raise RequestError("BLOCK tool_choice=required requires tools")
    if value not in ("auto", "none", "required"):
        raise RequestError("BLOCK tool_choice must be auto/none/required or a function specification")
    return str(value)


def _effort(raw: dict[str, Any]) -> tuple[str, str]:
    """reasoning_effort と reasoning.effort の矛盾を拒否し、語彙から (要求名, template 値) を得る。"""
    top = raw.get("reasoning_effort")
    reasoning = raw.get("reasoning", {})
    if not isinstance(reasoning, dict) or set(reasoning) - {"effort"}:
        raise RequestError("BLOCK reasoning accepts only effort")
    nested = reasoning.get("effort")
    if top is not None and nested is not None and top != nested:
        raise RequestError("BLOCK reasoning_effort and reasoning.effort conflict")
    name = nested if nested is not None else top
    if name is None:
        name = "xhigh"
    if not isinstance(name, str) or name not in EFFORTS:
        raise RequestError(f"BLOCK unsupported reasoning effort: {name!r}")
    return name, EFFORTS[name]


def _sampling(raw: dict[str, Any], template_effort: str) -> tuple[Sampling, int | None]:
    """既定の Sampling() に request の明示値だけを上書きする。範囲外は拒否する。"""
    base = Sampling()
    temperature = _number(raw.get("temperature", base.temperature), "temperature", lo=0.0, hi=2.0)
    top_p = _number(raw.get("top_p", base.top_p), "top_p", lo=1e-9, hi=1.0)
    min_p = _number(raw.get("min_p", base.min_p), "min_p", lo=0.0, hi=1.0)
    presence = _number(raw.get("presence_penalty", base.presence), "presence_penalty", lo=-2.0, hi=2.0)
    frequency = _number(raw.get("frequency_penalty", base.frequency), "frequency_penalty", lo=-2.0, hi=2.0)
    repetition = _number(raw.get("repetition_penalty", base.repetition), "repetition_penalty", lo=1e-9, hi=2.0)
    top_k_raw = raw.get("top_k", base.top_k)
    top_k = _int(top_k_raw, "top_k")
    if top_k == -1:
        top_k = 0
    elif top_k < 1:
        raise RequestError("BLOCK top_k must be -1 (disabled) or an integer ≥ 1")
    seed = raw.get("seed")
    if seed is not None:
        seed = _int(seed, "seed")
    sampling = Sampling(temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p, presence=presence,
                        frequency=frequency, repetition=repetition)
    return sampling, seed


def _max_tokens(raw: dict[str, Any], limit: int) -> int | None:
    """max_tokens と max_completion_tokens は同値でなければならない。範囲外は拒否する（黙って縮めない）。"""
    values = [raw[k] for k in ("max_tokens", "max_completion_tokens") if k in raw]
    if not values:
        return None
    first = _int(values[0], "max_tokens")
    if any(_int(v, "max_tokens") != first for v in values):
        raise RequestError("BLOCK max_tokens and max_completion_tokens conflict")
    if not 1 <= first <= min(limit, MAX_OUTPUT_LIMIT):
        raise RequestError(f"BLOCK max_tokens must be between 1 and{min(limit, MAX_OUTPUT_LIMIT)}")
    return first


def _stop(value: Any) -> tuple[str, ...]:
    """stop は文字列または空でない文字列の配列（最大4個）。"""
    if value is None:
        return ()
    items = [value] if isinstance(value, str) else value
    if not isinstance(items, list) or len(items) > 4 or any(not isinstance(s, str) or not s for s in items):
        raise RequestError("BLOCK stop must be a non-empty string (or an array of at most 4)")
    return tuple(items)
