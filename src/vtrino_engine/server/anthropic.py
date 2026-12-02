"""Anthropic Messages API（`POST /v1/messages`）の変換（標準ライブラリのみ）。

Claude Code など Anthropic 形の client からも使えるようにする（Strata の比較、UX の改善 U2）。生成・検査は OpenAI 形と同じ経路を使う:
Anthropic の body を OpenAI chat.completions の body へ変換し、既存の `normalize_request`（未対応 field は 400、黙った無視なし）で検査する。
応答は `GenerationResult` から Anthropic の message 形・SSE event 列を作る。

変換の規則（未対応は RequestError で 400。黙って捨てない）:
- system（文字列 か text block の配列）→ 先頭の system message。
- messages の content（文字列 か block の配列）:
  user の text → user message、user の tool_result → tool message（tool_use_id → tool_call_id、content は文字列 か text block）。
  assistant の text → content、tool_use → tool_calls（input は JSON 文字列の arguments）、thinking → reasoning_content。
  image・document などは非対応（400）。
- tools（name・description・input_schema）→ function tools。tool_choice（auto・any・tool・none）→ auto・required・function・none。
  tool_choice.disable_parallel_tool_use → parallel_tool_calls=false。
- thinking（{"type": "enabled", "budget_tokens": n} / {"type": "disabled"}）→ chat_template_kwargs.enable_thinking。budget は使わない
  （思考の長さは template の effort で決まる。budget を黙って守ったふりはしない: 受けるが max_tokens の上限だけが効く旨を docstring に明記）。
- max_tokens（必須）、temperature、top_p、top_k、stop_sequences（→ stop）、stream。metadata は user_id だけを受けて使わない。
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator
from typing import Any

from vtrino_engine.chat.parse import Delta
from vtrino_engine.chat.request import MODEL_NAME, RequestError
from vtrino_engine.engine import GenerationResult

TOP_FIELDS = {"model", "messages", "system", "max_tokens", "temperature", "top_p", "top_k", "stop_sequences", "stream",
              "tools", "tool_choice", "thinking", "metadata"}
_STOP_REASON = {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use"}


def _text_of(content: Any, where: str) -> str:
    """文字列、または text block だけの配列を文字列にする（他の block は 400）。"""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise RequestError(f"BLOCK {where} must be a string or an array of text blocks")
    parts: list[str] = []
    for block in content:
        if not isinstance(block, dict) or block.get("type") != "text" or not isinstance(block.get("text"), str):
            raise RequestError(f"BLOCK {where} supports only text blocks")
        parts.append(block["text"])
    return "".join(parts)


def _blocks(content: Any) -> list[dict[str, Any]]:
    """message の content を block の配列にそろえる（文字列は text block 1 個）。"""
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if not isinstance(content, list) or not content:
        raise RequestError("BLOCK message content must be a string or a non-empty array of blocks")
    for block in content:
        if not isinstance(block, dict) or not isinstance(block.get("type"), str):
            raise RequestError("BLOCK message content blocks must be objects with a type")
    return content


def _user_messages(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """user の block 列 → tool message（tool_result）と user message（text）。順序は保つ。"""
    out: list[dict[str, Any]] = []
    texts: list[str] = []

    def flush() -> None:
        if texts:
            out.append({"role": "user", "content": "".join(texts)})
            texts.clear()

    for block in blocks:
        kind = block["type"]
        if kind == "text":
            if not isinstance(block.get("text"), str):
                raise RequestError("BLOCK text block needs a text string")
            texts.append(block["text"])
        elif kind == "tool_result":
            flush()
            call_id = block.get("tool_use_id")
            if not isinstance(call_id, str) or not call_id:
                raise RequestError("BLOCK tool_result needs tool_use_id")
            body = block.get("content", "")
            text = _text_of(body, "tool_result.content")
            if block.get("is_error") is True:
                text = f"[tool error] {text}"
            out.append({"role": "tool", "tool_call_id": call_id, "content": text})
        else:
            raise RequestError(f"BLOCK user content block type {kind!r} is not supported")
    flush()
    return out


def _assistant_message(blocks: list[dict[str, Any]]) -> dict[str, Any]:
    """assistant の block 列 → 1 つの assistant message（content・tool_calls・reasoning_content）。"""
    text: list[str] = []
    thinking: list[str] = []
    calls: list[dict[str, Any]] = []
    for block in blocks:
        kind = block["type"]
        if kind == "text":
            if not isinstance(block.get("text"), str):
                raise RequestError("BLOCK text block needs a text string")
            text.append(block["text"])
        elif kind == "thinking":
            if not isinstance(block.get("thinking"), str):
                raise RequestError("BLOCK thinking block needs a thinking string")
            thinking.append(block["thinking"])
        elif kind == "redacted_thinking":
            raise RequestError("BLOCK redacted_thinking blocks are not supported")
        elif kind == "tool_use":
            call_id, name, args = block.get("id"), block.get("name"), block.get("input", {})
            if not isinstance(call_id, str) or not isinstance(name, str) or not isinstance(args, dict):
                raise RequestError("BLOCK tool_use needs id, name and an object input")
            calls.append({"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
        else:
            raise RequestError(f"BLOCK assistant content block type {kind!r} is not supported")
    message: dict[str, Any] = {"role": "assistant", "content": "".join(text) or None}
    if thinking:
        message["reasoning_content"] = "".join(thinking)
    if calls:
        message["tool_calls"] = calls
    return message


def _tool_choice(value: Any) -> tuple[Any, bool | None]:
    """Anthropic の tool_choice → (OpenAI の tool_choice, parallel_tool_calls)。"""
    if not isinstance(value, dict) or not isinstance(value.get("type"), str):
        raise RequestError("BLOCK tool_choice must be an object with a type")
    if set(value) - {"type", "name", "disable_parallel_tool_use"}:
        raise RequestError("BLOCK tool_choice accepts only type, name and disable_parallel_tool_use")
    parallel = None
    if "disable_parallel_tool_use" in value:
        if type(value["disable_parallel_tool_use"]) is not bool:
            raise RequestError("BLOCK tool_choice.disable_parallel_tool_use must be a boolean")
        parallel = not value["disable_parallel_tool_use"]
    kind = value["type"]
    if kind == "auto":
        return "auto", parallel
    if kind == "any":
        return "required", parallel
    if kind == "none":
        return "none", parallel
    if kind == "tool":
        if not isinstance(value.get("name"), str):
            raise RequestError("BLOCK tool_choice of type tool needs a name")
        return {"type": "function", "function": {"name": value["name"]}}, parallel
    raise RequestError(f"BLOCK tool_choice type {kind!r} is not supported")


def openai_body(body: Any) -> dict[str, Any]:
    """Anthropic Messages の body → OpenAI chat.completions の body（検査は呼出側の normalize_request が続けて行う）。"""
    if not isinstance(body, dict):
        raise RequestError("BLOCK request body must be a JSON object")
    unknown = set(body) - TOP_FIELDS
    if unknown:
        raise RequestError(f"BLOCK unsupported field: {sorted(unknown)}")
    if "max_tokens" not in body:
        raise RequestError("BLOCK max_tokens is required")
    messages: list[dict[str, Any]] = []
    if "system" in body:
        messages.append({"role": "system", "content": _text_of(body["system"], "system")})
    raw_messages = body.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        raise RequestError("BLOCK messages must be a non-empty array")
    for m in raw_messages:
        if not isinstance(m, dict) or set(m) - {"role", "content"} or m.get("role") not in ("user", "assistant"):
            raise RequestError("BLOCK each message needs role user/assistant and content only")
        blocks = _blocks(m.get("content"))
        if m["role"] == "user":
            messages.extend(_user_messages(blocks))
        else:
            messages.append(_assistant_message(blocks))
    out: dict[str, Any] = {"model": body.get("model"), "messages": messages, "max_tokens": body["max_tokens"]}
    for src, dst in (("temperature", "temperature"), ("top_p", "top_p"), ("top_k", "top_k"), ("stream", "stream")):
        if src in body:
            out[dst] = body[src]
    if "stop_sequences" in body:
        if not isinstance(body["stop_sequences"], list):
            raise RequestError("BLOCK stop_sequences must be an array of strings")
        out["stop"] = body["stop_sequences"]
    if "tools" in body:
        tools = body["tools"]
        if not isinstance(tools, list):
            raise RequestError("BLOCK tools must be an array")
        converted = []
        for tool in tools:
            if not isinstance(tool, dict) or set(tool) - {"name", "description", "input_schema"} or not isinstance(tool.get("name"), str):
                raise RequestError("BLOCK each tool accepts only name, description and input_schema")
            function: dict[str, Any] = {"name": tool["name"], "parameters": tool.get("input_schema", {"type": "object"})}
            if "description" in tool:
                function["description"] = tool["description"]
            converted.append({"type": "function", "function": function})
        out["tools"] = converted
    if "tool_choice" in body:
        choice, parallel = _tool_choice(body["tool_choice"])
        out["tool_choice"] = choice
        if parallel is not None:
            out["parallel_tool_calls"] = parallel
    if "thinking" in body:
        thinking = body["thinking"]
        if not isinstance(thinking, dict) or thinking.get("type") not in ("enabled", "disabled"):
            raise RequestError("BLOCK thinking must be {type: enabled|disabled}")
        if set(thinking) - {"type", "budget_tokens"}:
            raise RequestError("BLOCK thinking accepts only type and budget_tokens")
        out["chat_template_kwargs"] = {"enable_thinking": thinking["type"] == "enabled"}
    if "metadata" in body:
        meta = body["metadata"]
        if not isinstance(meta, dict) or set(meta) - {"user_id"}:
            raise RequestError("BLOCK metadata accepts only user_id")
    return out


def message_id(request_id: str) -> str:
    """Anthropic の message id（内部の request id と対応づける）。"""
    return "msg_" + request_id.removeprefix("chatcmpl-")


def tool_use_id(request_id: str, index: int) -> str:
    """tool_use の id（OpenAI 側の tool_call_id と同じ規則で会話の中で一意）。"""
    return f"toolu_{request_id.removeprefix('chatcmpl-')}_{index}"


def _stop_reason(result: GenerationResult) -> str:
    if result.finish_reason == "stop" and result.calls:
        return "tool_use"
    return _STOP_REASON.get(result.finish_reason, "end_turn")


def _parse_input(arguments: str) -> dict[str, Any]:
    """tool 呼出しの引数（JSON 文字列）を object にする。崩れていれば文字列のまま返さず 1 key に入れる（黙って捨てない）。"""
    try:
        value = json.loads(arguments)
    except json.JSONDecodeError:
        return {"_raw_arguments": arguments}
    return value if isinstance(value, dict) else {"_value": value}


def message_body(request_id: str, result: GenerationResult) -> dict[str, Any]:
    """非 stream の応答（Anthropic の message 形）。思考は thinking block、tool 呼出しは tool_use block。"""
    content: list[dict[str, Any]] = []
    if result.reasoning:
        content.append({"type": "thinking", "thinking": result.reasoning, "signature": ""})
    if result.content:
        content.append({"type": "text", "text": result.content})
    for i, call in enumerate(result.calls):
        content.append({"type": "tool_use", "id": tool_use_id(request_id, i), "name": call.name, "input": _parse_input(call.arguments)})
    return {"id": message_id(request_id), "type": "message", "role": "assistant", "model": MODEL_NAME, "content": content,
            "stop_reason": _stop_reason(result), "stop_sequence": None,
            "usage": {"input_tokens": result.usage.prompt_tokens, "output_tokens": result.usage.completion_tokens}}


def error_body(kind: str, message: str) -> dict[str, Any]:
    """Anthropic の error 形。"""
    return {"type": "error", "error": {"type": kind, "message": message}}


def sse(event: str, data: dict[str, Any]) -> bytes:
    """名前つきの SSE event 1 個。"""
    return f"event: {event}\ndata: ".encode() + json.dumps(data, ensure_ascii=False).encode("utf-8") + b"\n\n"


class StreamState:
    """stream の content block の開閉を追う（thinking → text → tool_use の順で、種類が変わったら前の block を閉じる）。"""

    def __init__(self, request_id: str) -> None:
        self.request_id = request_id
        self.index = -1
        self.kind: str | None = None
        self.tools = 0

    def start(self) -> bytes:
        return sse("message_start", {"type": "message_start", "message": {
            "id": message_id(self.request_id), "type": "message", "role": "assistant", "model": MODEL_NAME, "content": [],
            "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 0, "output_tokens": 0}}})

    def _close(self) -> list[bytes]:
        if self.kind is None:
            return []
        out = [sse("content_block_stop", {"type": "content_block_stop", "index": self.index})]
        self.kind = None
        return out

    def _open(self, kind: str, block: dict[str, Any]) -> list[bytes]:
        out = self._close()
        self.index += 1
        self.kind = kind
        out.append(sse("content_block_start", {"type": "content_block_start", "index": self.index, "content_block": block}))
        return out

    def delta(self, delta: Delta) -> Iterator[bytes]:
        """確定差分 1 個 → event 列。"""
        if delta.reasoning:
            if self.kind != "thinking":
                yield from self._open("thinking", {"type": "thinking", "thinking": "", "signature": ""})
            yield sse("content_block_delta", {"type": "content_block_delta", "index": self.index,
                                              "delta": {"type": "thinking_delta", "thinking": delta.reasoning}})
        if delta.content:
            if self.kind != "text":
                yield from self._open("text", {"type": "text", "text": ""})
            yield sse("content_block_delta", {"type": "content_block_delta", "index": self.index,
                                              "delta": {"type": "text_delta", "text": delta.content}})
        for call in delta.calls:
            yield from self._open("tool_use", {"type": "tool_use", "id": tool_use_id(self.request_id, self.tools), "name": call.name,
                                               "input": {}})
            self.tools += 1
            yield sse("content_block_delta", {"type": "content_block_delta", "index": self.index,
                                              "delta": {"type": "input_json_delta", "partial_json": call.arguments}})

    def finish(self, result: GenerationResult) -> Iterator[bytes]:
        """最後の block を閉じ、stop_reason と usage を送り、message_stop で終える。"""
        yield from self._close()
        yield sse("message_delta", {"type": "message_delta", "delta": {"stop_reason": _stop_reason(result), "stop_sequence": None},
                                    "usage": {"input_tokens": result.usage.prompt_tokens, "output_tokens": result.usage.completion_tokens}})
        yield sse("message_stop", {"type": "message_stop"})


def new_request_id() -> str:
    """内部の request id（OpenAI 経路と同じ形）。"""
    return "chatcmpl-" + uuid.uuid4().hex


__all__ = ["StreamState", "error_body", "message_body", "openai_body", "sse", "tool_use_id"]
