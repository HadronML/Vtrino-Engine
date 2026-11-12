"""配布 chat template の描画と tokenizer（Jinja2 sandbox・tokenizers・CPU のみ・vLLM 非依存）。

template は配布の `chat_template.jinja`（既定 system prompt 入り）を正本として描画する。別の Qwen template へ
置換しない。tokenizer は配布の `tokenizer.json`（実重みと同じ形式）を読む。検査用には、同じ特殊 token の ID を持つ
byte 単位の合成 tokenizer を作る（実 vocab の再現ではない）。
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from jinja2 import TemplateError
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

from vtrino_engine.errors import BlockError

# 配布 tokenizer の特殊 token の ID（tokenizer.json の added_tokens と一致することを実機 readback で確認済み）。
SPECIAL_TOKENS: dict[str, int] = {
    "<|endoftext|>": 248044,
    "<|im_start|>": 248045,
    "<|im_end|>": 248046,
    "<tool_call>": 248058,
    "</tool_call>": 248059,
    "<tool_response>": 248066,
    "</tool_response>": 248067,
    "<think>": 248068,
    "</think>": 248069,
}


class TemplateInputError(BlockError):
    """template が拒否した入力（system の位置・effort の語彙外など）。"""


def _raise(message: str) -> None:
    """template の raise_exception。常に入力不正として扱う。"""
    raise TemplateInputError(f"BLOCK chat template: {message}")


class ChatTemplate:
    """配布 chat_template.jinja を sandbox で描画する。未定義変数・例外は明示エラー。"""

    def __init__(self, source: str) -> None:
        """template 本文を sandbox 環境へ登録する（raise_exception を有効にする）。"""
        self._env = ImmutableSandboxedEnvironment(trim_blocks=False, lstrip_blocks=False)
        self._env.globals["raise_exception"] = _raise
        self._template = self._env.from_string(source)

    def render(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, kwargs: Mapping[str, Any],
               *, add_generation_prompt: bool = True) -> str:
        """messages・tools・template の追加変数から描画する（既定は生成プロンプト付き）。失敗は TemplateInputError。

        add_generation_prompt=False は、直前の assistant 発話までの描画（複数 turn の token 列のつなぎ目の検査）に使う。
        """
        try:
            return self._template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt,
                                         **dict(kwargs))
        except TemplateError as exc:
            raise TemplateInputError(f"BLOCK chat template rejected the input: {exc}") from exc


class ChatTokenizer:
    """tokenizer.json の薄いラッパ。特殊 token を自動付与しない（template が全文を描画する）。"""

    def __init__(self, path: Path) -> None:
        """tokenizer.json を読む。無ければ BLOCK。"""
        if not path.is_file():
            raise BlockError(f"BLOCK tokenizer.json is missing: {path}")
        self._tok = Tokenizer.from_file(str(path))
        self._tok.no_padding()
        self._tok.no_truncation()

    def encode(self, text: str) -> tuple[int, ...]:
        """テキストを token ID 列にする。特殊 token の文字列は単一 ID になる。"""
        return tuple(self._tok.encode(text, add_special_tokens=False).ids)

    def decode(self, ids: tuple[int, ...] | list[int]) -> str:
        """token ID 列を文字列にする（特殊 token も文字列として出す）。"""
        return self._tok.decode(list(ids), skip_special_tokens=False)

    def token_id(self, token: str) -> int:
        """単一 token の ID。単一 token にならない時は BLOCK。"""
        ids = self.encode(token)
        if len(ids) != 1:
            raise BlockError(f"BLOCK {token!r} does not become a single token: {ids}")
        return ids[0]


class IncrementalDecoder:
    """生成 token を、UTF-8 の文字が完成した時点で文字列として返す。途中の byte は保留する。"""

    def __init__(self, tokenizer: ChatTokenizer) -> None:
        """空の状態で始める。"""
        self._tok = tokenizer
        self._ids: list[int] = []
        self._emitted = ""

    def push(self, token: int) -> str:
        """1 token を加え、新しく確定した文字列だけを返す。未完成の末尾（置換文字）は保留する。"""
        self._ids.append(token)
        text = self._tok.decode(self._ids)
        if text.endswith("\ufffd"):
            return ""
        delta = text[len(self._emitted) :]
        self._emitted = text
        return delta

    def flush(self) -> str:
        """終了時に残りを全て返す。"""
        text = self._tok.decode(self._ids)
        delta = text[len(self._emitted) :]
        self._emitted = text
        return delta


def build_byte_tokenizer(path: Path) -> None:
    """検査用の合成 tokenizer を書く: byte 単位（UTF-8 の1byte = 1 token）・merge なし・配布と同じ特殊 token ID。

    実 vocab の再現ではない。template・P2T 文脈・HTTP の経路を、実 ID 体系で小さく検査するための最小品。
    """
    from vtrino_engine.chat._bytes import byte_vocab

    vocab = byte_vocab()
    for content, token_id in SPECIAL_TOKENS.items():
        vocab[content] = token_id
    added = [
        {"id": i, "content": s, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True}
        for s, i in SPECIAL_TOKENS.items()
    ]
    spec: dict[str, Any] = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": [],
        },
    }
    path.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
