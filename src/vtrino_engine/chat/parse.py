"""出力の逐次解析: reasoning（<think>…</think>）と本文、qwen3_coder の XML tool call を分離する。

規則の出典:
- reasoning の分離: vLLM 0.31.0 `reasoning/qwen3_reasoning_parser.py` と同じ規則（テンプレートが <think> を生成
  プロンプトに入れるため、生成側は `</think>` までを reasoning とし、それ以降を本文にする）。学習側の
  `gb2_agent_api.py` の reasoning 分離とも同じ。
- tool call の XML 文法（`<tool_call>`・`<function=名>`・`<parameter=名>`・前後の改行の除去）:
  mlx-lm 0.31.1 `tool_parsers/qwen3_coder.py`（MIT、Copyright Apple Inc.、Qwen3-Coder の parser を改変）。
  値の型変換は schema の型で行い、schema に無い引数・型に合わない値は明示エラーにする（mlx-lm の
  ast.literal_eval による黙った推測はしない）。

逐次の規則: 差分（delta）は「確定した本文・reasoning」だけを出す。途中の tag の接頭辞（例 `<tool_`）は次の入力を待つ。

E-H13（ユーザー決定 2026-11-21）: tools がある時、最初の `<tool_call>` 以降（後に続く本文を含む）は finish まで保留し、finish で
まとめて解析する。崩れた tool call（未提示の tool・未完成・parameter の不整合・型違い）は、その出力だけの扱いにして、保留した本文を
そのまま content として返す（tool call は 1 つも返さない。正しい call が混ざっていても全体を本文にする。vLLM・学生 serve と同じ）。
理由は `StreamParser.malformed` に残す。後の call が崩れても先に流した call を取り消せないので、call の差分も finish まで出さない
（stream の途中の差分と最終の扱いが矛盾しない）。parser の使い方の誤り（finish の後の入力・finish 2 回）は従来どおり OutputError。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from vtrino_engine.errors import BlockError

THINK_CLOSE = "</think>"
CALL_OPEN = "<tool_call>"
CALL_CLOSE = "</tool_call>"
_FUNCTION_OPEN = re.compile(r"<function=([^>\n]+)>")
_PARAM_OPEN = re.compile(r"<parameter=([^>\n]+)>")
_INT_TYPES = ("integer", "int")
_NUM_TYPES = ("number", "float")
_BOOL_TYPES = ("boolean", "bool")
_STRING_TYPES = ("string", "str", "text")


class OutputError(BlockError):
    """モデル出力・parser の使い方の誤り（HTTP 502 相当）。黙って捨てない。"""


class _Malformed(OutputError):
    """E-H13: 出力の形式に由来する tool call の崩れ（その出力だけの扱い。finish が本文に替える）。文面は理由だけ。"""


@dataclass(frozen=True)
class ToolCall:
    """完成した tool call。arguments は JSON object の文字列（OpenAI と同じ形）。"""

    name: str
    arguments: str


@dataclass(frozen=True)
class Delta:
    """差分。reasoning と content は確定した文字列、calls は完成した tool call。"""

    reasoning: str = ""
    content: str = ""
    calls: tuple[ToolCall, ...] = ()


def stop_cut(text: str, stops: tuple[str, ...]) -> int | None:
    """最初に現れる stop 文字列の開始位置。無ければ None（最も早い一致を採る）。"""
    best: int | None = None
    for s in stops:
        i = text.find(s)
        if i >= 0 and (best is None or i < best):
            best = i
    return best


def stop_holdback(text: str, stops: tuple[str, ...]) -> int:
    """末尾が stop 文字列の接頭辞として続きうる長さ（その分は確定させず保留する）。"""
    keep = 0
    for s in stops:
        for k in range(min(len(s) - 1, len(text)), 0, -1):
            if text.endswith(s[:k]):
                keep = max(keep, k)
                break
    return keep


@dataclass
class StreamParser:
    """生成テキストを差分として逐次解析する。reasoning（任意）・本文・tool call の状態を持つ。"""

    thinking: bool
    tools: dict[str, dict[str, Any]] | None
    malformed: str | None = field(default=None, init=False)  # E-H13: 崩れた tool call の理由（finish の後に読む。None は崩れ無し）
    _buf: str = field(default="", init=False)
    _tail: str = field(default="", init=False)  # E-H13: 最初の <tool_call> 以降の保留（finish で解析する）
    _holding: bool = field(default=False, init=False)
    _reasoning_done: bool = field(default=False, init=False)
    _skip_separator: bool = field(default=False, init=False)
    _emitted_reasoning: int = field(default=0, init=False)
    _finished: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        """思考なしでは reasoning を作らない（`<think>` は本文の文字列として扱う）。"""
        self._reasoning_done = not self.thinking

    def feed(self, text: str) -> Delta:
        """新しい生成テキストを加え、確定した差分を返す。"""
        if self._finished:
            raise OutputError("BLOCK input after finish")
        self._buf += text
        return self._drain(final=False)

    def finish(self) -> Delta:
        """生成終了。reasoning の残りと保留した tool call を確定する。崩れた tool call は本文に替え、理由を `malformed` に残す。"""
        if self._finished:
            raise OutputError("BLOCK finish was called twice")
        self._finished = True
        return self._drain(final=True)

    def _drain(self, *, final: bool) -> Delta:
        reasoning, content = "", ""
        while True:
            if not self._reasoning_done:
                i = self._buf.find(THINK_CLOSE)
                if i >= 0:
                    reasoning += self._buf[:i]
                    self._buf = self._buf[i + len(THINK_CLOSE) :]
                    self._reasoning_done = True
                    self._skip_separator = True
                    continue
                keep = 0 if final else _partial_suffix(self._buf, THINK_CLOSE)
                reasoning += self._buf[: len(self._buf) - keep]
                self._buf = self._buf[len(self._buf) - keep :]
                break
            if self._skip_separator:
                # template が </think> の後に入れる区切り（改行）は本文に含めない（チャンク境界をまたいでも同じ）。
                stripped = self._buf.lstrip("\n")
                if stripped or final:
                    self._buf = stripped
                    self._skip_separator = False
                else:
                    self._buf = ""
                    break
            if self._holding:
                self._tail += self._buf
                self._buf = ""
                break
            if self.tools is not None and CALL_OPEN in self._buf:
                i = self._buf.find(CALL_OPEN)
                content += self._buf[:i]
                self._tail = self._buf[i:]  # 最初の <tool_call> 以降は finish まで保留する（E-H13）
                self._buf = ""
                self._holding = True
                break
            keep = 0 if final else (_partial_suffix(self._buf, CALL_OPEN) if self.tools is not None else 0)
            content += self._buf[: len(self._buf) - keep]
            self._buf = self._buf[len(self._buf) - keep :]
            break
        if final and self._buf:
            content += self._buf
            self._buf = ""
        calls: tuple[ToolCall, ...] = ()
        if final and self._holding:
            rest, calls = self._resolve(self._tail)
            content += rest
            self._tail = ""
        return Delta(reasoning=reasoning, content=content, calls=calls)

    def _resolve(self, tail: str) -> tuple[str, tuple[ToolCall, ...]]:
        """保留した部分（最初の <tool_call> 以降）を本文と tool call に分ける。崩れていれば全体を本文にし、理由を残す。"""
        content, calls, rest = "", [], tail
        try:
            while CALL_OPEN in rest:
                i = rest.find(CALL_OPEN)
                content += rest[:i]
                j = rest.find(CALL_CLOSE, i)
                if j < 0:
                    raise _Malformed("tool_call is not closed")
                calls.append(self._call(rest[i + len(CALL_OPEN) : j]))
                rest = rest[j + len(CALL_CLOSE) :]
        except _Malformed as exc:
            self.malformed = str(exc)
            return tail, ()
        return content + rest, tuple(calls)

    def _call(self, body: str) -> ToolCall:
        """`<function=名>…</function>` 1 個を schema に照らして JSON object にする。合わなければ `_Malformed`（理由）。"""
        assert self.tools is not None
        match = _FUNCTION_OPEN.search(body)
        if match is None or body[: match.start()].strip() or "</function>" not in body:
            raise _Malformed("tool_call <function=> is missing or not closed")
        name = match.group(1).strip()
        if name not in self.tools:
            raise _Malformed(f"tool was not offered: {name}")
        inner = body[match.end() : body.rfind("</function>")]
        if inner.strip() and not inner.lstrip().startswith("<parameter="):
            raise _Malformed("<function> contains something other than parameter")
        schema = self.tools[name]
        props = schema.get("properties", {}) if isinstance(schema, dict) else {}
        arguments: dict[str, Any] = {}
        for pm in _PARAM_OPEN.finditer(inner):
            end = inner.find("</parameter>", pm.end())
            if end < 0:
                raise _Malformed("<parameter> is not closed")
            key = pm.group(1).strip()
            if key in arguments:
                raise _Malformed(f"duplicate parameter: {key}")
            if props and key not in props:
                raise _Malformed(f"parameter not in schema: {key}")
            value = inner[pm.end() : end]
            value = value.removeprefix("\n")
            value = value.removesuffix("\n")
            arguments[key] = _typed(value, props.get(key, {}), key)
        for req in schema.get("required", []) if isinstance(schema, dict) else []:
            if req not in arguments:
                raise _Malformed(f"required parameter missing: {req}")
        return ToolCall(name, json.dumps(arguments, ensure_ascii=False))


def _typed(value: str, spec: Any, key: str) -> Any:
    """schema の型で値を変換する。変換できなければ `_Malformed`（黙って文字列にしない）。"""
    kind = spec.get("type") if isinstance(spec, dict) else None
    if kind is None or kind in _STRING_TYPES:
        return value
    if kind in _INT_TYPES:
        try:
            return int(value.strip())
        except ValueError as exc:
            raise _Malformed(f"{key} must be an integer: {value!r}") from exc
    if kind in _NUM_TYPES:
        try:
            x = float(value.strip())
        except ValueError as exc:
            raise _Malformed(f"{key} must be a number: {value!r}") from exc
        return int(x) if x.is_integer() and "." not in value else x
    if kind in _BOOL_TYPES:
        low = value.strip().lower()
        if low not in ("true", "false"):
            raise _Malformed(f"{key} must be true/false: {value!r}")
        return low == "true"
    if kind in ("object", "array"):
        try:
            return json.loads(value)
        except json.JSONDecodeError as exc:
            raise _Malformed(f"{key} must be JSON: {exc}") from exc
    if value.strip().lower() == "null":
        return None
    raise _Malformed(f"{key} type {kind!r} is not supported")


def _partial_suffix(text: str, token: str) -> int:
    """text の末尾が token の接頭辞として続きうる長さ（次の入力を待つ分）。"""
    for k in range(min(len(token) - 1, len(text)), 0, -1):
        if text.endswith(token[:k]):
            return k
    return 0


class Emitter:
    """差分列を累積し、最終テキストと一致することを検査する補助（テスト・SSE 組立ての確認用）。"""

    def __init__(self) -> None:
        """空の累積から始める。"""
        self.reasoning = ""
        self.content = ""
        self.calls: list[ToolCall] = []

    def add(self, delta: Delta) -> None:
        """差分を加える。"""
        self.reasoning += delta.reasoning
        self.content += delta.content
        self.calls.extend(delta.calls)
