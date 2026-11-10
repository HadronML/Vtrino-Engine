"""実 P1s/D1H の重みで作った pool の層ごとの本数分布を測る（CPU・numpy のみ）。

入力は合成 token 列（決定的な乱数）と、D1H の mass に P1s の予測（正規化済み）を使う代理値。
実 prompt・実 routing 観測ではないため、結果は「本数の偏り」の桁を見るための測定に限る。

使い方: uv run python scripts/measure_pool_distribution.py <hf-prouter の root> <budget>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from vtrino_engine.p2t import EFFORTS, EXPERTS, LAYERS, MIN_K, allocate_pool, d1h_utility, load_hf_d1h, load_hf_p1s, p1s_utility

VOCAB = 248_320
PROMPT_LENGTHS = (512, 2048, 8192)


def summarize(pool: np.ndarray) -> dict[str, int]:
    """層ごとの本数の最大・最小・合計を返す。"""
    counts = pool.sum(axis=1)
    return {"min": int(counts.min()), "max": int(counts.max()), "total": int(counts.sum())}


def main() -> None:
    """実重みで prefill・decode の pool を作り、層ごとの本数を JSON で出す。"""
    root, budget = Path(sys.argv[1]), int(sys.argv[2])
    from vtrino_engine.p2t import P2TParams

    p1s = load_hf_p1s(root / "P1s")
    d1h = load_hf_d1h(root / "D1H")
    params = P2TParams(p1s=p1s, d1h=d1h)
    rng = np.random.default_rng(20261110)
    rows: list[dict[str, object]] = []
    for length in PROMPT_LENGTHS:
        for effort in EFFORTS:
            tokens = tuple(int(t) for t in rng.integers(0, VOCAB, size=length))
            util = p1s_utility(tokens, effort, params)
            pool = allocate_pool(util, budget, MIN_K)
            rows.append({"phase": "prefill", "length": length, "effort": effort, **summarize(pool)})
            mass = util * float(length)
            history = np.zeros((LAYERS, EXPERTS))
            dutil = d1h_utility(mass, effort, history, False, params)
            dpool = allocate_pool(dutil, budget, MIN_K)
            rows.append({"phase": "decode-first-turn", "length": length, "effort": effort, **summarize(dpool)})
    print(json.dumps({"budget": budget, "rows": rows}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
