"""高速 kernel の差し込み口（hook）。今回は実装しない（名前と呼出し点だけを作る）。

- 既知の名前は3つ: `linear_fp8_marlin`（dense FP8 の Marlin 系 linear）、`gdn_fla`（FLA の GDN）、`qsa_triton`（Triton の QSA）。
- 登録は明示。未登録は参照（`ReferenceBackend`）を使い、`resolve` で「参照」と観測できる（silent fallback を見えるようにする）。
- 登録済みの hook が例外を投げたら、参照へ黙って戻さず BLOCK する。
- 本ファイルは torch を読まない（hook の中身は呼出し側が与える）。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from vtrino_engine.errors import BlockError

KNOWN_HOOKS: frozenset[str] = frozenset({"linear_fp8_marlin", "gdn_fla", "qsa_triton"})

Resolution = Literal["reference", "registered"]


class KernelHooks:
    """名前付きの差し込み口の登録簿。既定は空（全て参照）。"""

    def __init__(self, known: frozenset[str] = KNOWN_HOOKS) -> None:
        """登録を空で始める。known は backend ごとの語彙（既定は torch 系の3名）。"""
        self._known = known
        self._table: dict[str, Callable[..., Any]] = {}

    def register(self, name: str, fn: Callable[..., Any]) -> None:
        """既知の名前だけ登録できる（語彙外は BLOCK）。同名の二重登録も BLOCK する（黙って上書きしない）。"""
        if name not in self._known:
            raise BlockError(f"BLOCK unknown hook name: {name} (known: {sorted(self._known)})")
        if name in self._table:
            raise BlockError(f"BLOCK hook {name} is already registered (duplicate registration rejected)")
        self._table[name] = fn

    def resolve(self, name: str) -> Resolution:
        """登録が無ければ参照（reference）、あれば registered を返す。語彙外は BLOCK。"""
        if name not in self._known:
            raise BlockError(f"BLOCK unknown hook name: {name}")
        return "registered" if name in self._table else "reference"

    def call(self, name: str, *args: Any, **kwargs: Any) -> Any:
        """登録済みの hook を呼ぶ。失敗は参照へ戻さず、hook 名を付けて BLOCK する。"""
        if self.resolve(name) != "registered":
            raise BlockError(f"BLOCK hook {name} is not registered (callers should use the reference)")
        try:
            return self._table[name](*args, **kwargs)
        except Exception as exc:  # 理由を付けて明示的に止める（黙って参照へ戻さない）
            raise BlockError(f"BLOCK hook {name} failed: {exc}") from exc
