"""vLLM の general plugin の入口（骨組み）。実装は docs/spec-v1.md の順に足す。"""
from __future__ import annotations


def register() -> None:
    """vLLM が全 process で呼ぶ登録関数。未実装の機能は登録しない（黙った fallback はしない）。"""
    return
