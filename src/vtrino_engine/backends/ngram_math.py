"""N-gram 行 ID の純粋な式（torch 非依存）。CPU 参照・MLX の双方が同じ定義を使う。

式の出典は `reference/ops.py` の旧定義（上流 ga2_group.ngram_multipliers・ngram_row_ids と同じ 64bit 混合式）。
ここへ移しただけで式は変えていない（conformance の SHA で検査）。
"""

from __future__ import annotations

import math
from functools import lru_cache

from vtrino_engine.backends.base import Geometry

GAMMA = 0x9E3779B97F4A7C15
MASK64 = (1 << 64) - 1


@lru_cache(maxsize=64)  # E-H21: 純粋な関数（同じ引数は同じ値）。層・行ごとの再計算をやめる
def ngram_multipliers(seed: int, vocab: int, size: int) -> tuple[int, ...]:
    """上流 ga2_group.ngram_multipliers と同じ 64bit 混合式（layer index 0）。"""
    bound = max(1, (((1 << 63) - 1) // vocab) // 2)
    result = []
    for j in range(size):
        value = (seed + GAMMA * (j + 2)) & MASK64
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK64
        result.append(2 * (((value ^ (value >> 31)) & MASK64) % bound) + 1)
    return tuple(result)


@lru_cache(maxsize=64)  # E-H21: 試し割りの素数列を呼出しごとに作り直していた（decode の 1 forward で数十 ms）。値は同じ
def ngram_sizes(base: int, count: int) -> tuple[int, ...]:
    """base 以上の素数列（先頭 count 個）。上流 ngram_head_sizes と同じ。"""
    primes: list[int] = []
    candidate = base
    while len(primes) < count:
        if candidate >= 2 and all(candidate % d for d in range(2, math.isqrt(candidate) + 1)):
            primes.append(candidate)
        candidate += 1
    return tuple(primes)


def ngram_row_ids(cfg: Geometry, tokens: tuple[int, ...], history: list[int]) -> tuple[list[list[int]], list[int]]:
    """token 列の N-gram 全体行 ID（[token 数][heads]）と、更新後の履歴を返す。履歴は直前 ngram-1 個（EOS 埋め）。

    参照 backend の旧 `ngram_rows`（torch 版）と同じ逐次の式。履歴は呼出側が state に保存する。
    """
    heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram
    sizes = ngram_sizes(cfg.ngram_base, heads)
    offsets = [0]
    for s in sizes[:-1]:
        offsets.append(offsets[-1] + s)
    mults = ngram_multipliers(cfg.ngram_seed, cfg.vocab, cfg.ngram_size)
    hist = list(history)
    rows: list[list[int]] = []
    for token in tokens:
        row = [0] * heads
        previous = [token]
        for old in reversed(hist):
            if old == cfg.eos:
                break
            previous.append(old)
        previous += [cfg.eos] * (cfg.ngram_size - len(previous))
        for n in range(2, cfg.ngram_size + 1):
            mixed = 0
            for j in range(n):
                mixed ^= previous[j] * mults[j]
            start = (n - 2) * cfg.heads_per_ngram
            for head in range(start, start + cfg.heads_per_ngram):
                row[head] = mixed % sizes[head] + offsets[head]
        rows.append(row)
        hist = (hist + [token])[-(cfg.ngram_size - 1):]
    return rows, hist


__all__ = ["GAMMA", "MASK64", "ngram_multipliers", "ngram_row_ids", "ngram_sizes"]
