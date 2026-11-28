"""元 checkpoint の index（weight_map）から、N-gram の build 入力に要る shard の集合を作る（E-H15-4 段 2d）。

判断 5: 全 shard は取らない。必要 tensor（N-gram の shard・scale・heads）を含む file だけを返す。
index が無い・必要 tensor が無い・weight_map が無い場合は BLOCK（推測しない）。
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from vtrino_engine.errors import BlockError


def ngram_shards(index: dict[str, Any], *, needed: Iterable[str]) -> tuple[str, ...]:
    """needed の各 tensor が入る shard file の、重複のない昇順の集合を返す。

    weight_map が無い・needed の tensor が index に無い場合は BLOCK。
    """
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict):
        raise BlockError("BLOCK source index has no weight_map object")
    wanted = set(needed)
    missing = sorted(n for n in wanted if n not in weight_map)
    if missing:
        raise BlockError(f"BLOCK source index missing needed tensors: {missing[:3]}")
    shards = {weight_map[n] for n in wanted}
    if not all(isinstance(s, str) and s for s in shards):
        raise BlockError("BLOCK source index shard names must be non-empty strings")
    return tuple(sorted(shards))
