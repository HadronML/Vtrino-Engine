"""P2T v2 の検証 block の fixture を作る（V1-Flash の学習側 `block_replay` の出力だけ）。

実行は V1-Flash の `.venv-torch` で行う（学習側の式を正本として使う）。重みも raw trace も使わない。
toy の routing 記録（決定的な乱数、seed 固定）を作り、学習側 `block_replay` を union・causal、block 1・4・8 で再生し、
学習側が返す値（保持率・読込み/token・block あたり最大読込み）を JSON に書く。
学習側は block ごとの読込み列と LRU の並びを返さないため、それらは期待値にしない（自己参照を避ける）。

使い方: .venv-torch/bin/python <この script の絶対パス> <出力先ディレクトリ>
出力: block_toy.npz（記録と初期 cache の鍵）と block_toy.json（学習側の期待値）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

SEED = 20261117
LAYERS = 48
EXPERTS = 512
TOP = 10
TOKENS = 64
CAPACITY = 600


def _record(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """決定的な toy の routing 記録（uint16 の ID・float16 の確率）。層ごとに重複のない top-10、確率は降順。"""
    ids = np.zeros((TOKENS, LAYERS, TOP), np.uint16)
    probs = np.zeros((TOKENS, LAYERS, TOP), np.float16)
    for t in range(TOKENS):
        for layer in range(LAYERS):
            chosen = rng.choice(EXPERTS, size=TOP, replace=False)
            weights = np.sort(rng.random(TOP))[::-1]
            weights = weights / weights.sum() * np.float64(rng.uniform(0.3, 0.9))
            ids[t, layer] = chosen.astype(np.uint16)
            probs[t, layer] = weights.astype(np.float16)
    return ids, probs


def _initial(util: np.ndarray) -> list[tuple[int, int]]:
    """初期 cache は学習側 `_DynamicCache` が作る entries（順序込み、効用の低い順）をそのまま使う。"""
    from vtrino.analysis.prouter_token_replay import _DynamicCache

    cache = _DynamicCache(util, CAPACITY, "lru")
    return [(int(layer), int(expert)) for layer, expert in cache.entries]


def _utility(rng: np.random.Generator) -> np.ndarray:
    """初期効用（層×512）。乱数の消費を揃え、学習側 `_DynamicCache` の toy 経路（寸法明示）で初期集合を作る。"""
    util = rng.random((LAYERS, EXPERTS)).astype(np.float64)
    return util


def main() -> None:
    """記録・初期効用・学習側の初期 cache を保存し、学習側 block_replay の出力（期待値）を JSON に書く。"""
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    ids, probs = _record(rng)
    util = _utility(rng)
    initial = _initial(util)
    np.savez_compressed(out_dir / "block_toy.npz", expert_ids=ids, probabilities=probs, utilities=util,
                        initial_keys=np.asarray(initial, np.int32))

    from vtrino.analysis.prouter_prefetch_replay import block_replay
    from vtrino.analysis.prouter_token_replay import SparseRecording

    recording = SparseRecording(ids, probs, np.ones(TOKENS, np.uint8), num_experts=EXPERTS, layers=LAYERS, top_k=TOP)
    expected: dict[str, Any] = {}
    for semantics in ("union", "causal"):
        for block in (1, 4, 8):
            learn = block_replay(recording, util, block=block, semantics=semantics, capacity=CAPACITY)
            # 期待値は学習側が返す値だけ（block ごとの読込み列・LRU の並びは学習側が返さないので書かない）。
            expected[f"{semantics}-{block}"] = {
                "retention_mean": learn["retention"],
                "retention_p5": learn["retention_p5"],
                "retention_min": learn["retention_min"],
                "loads_per_token": learn["loads_per_token"],
                "loads_per_block_max": learn["loads_per_block_max"],
                "decode_tokens": learn["decode_tokens"],
            }
    (out_dir / "block_toy.json").write_text(json.dumps(expected, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(expected, indent=2))


if __name__ == "__main__":
    main()
