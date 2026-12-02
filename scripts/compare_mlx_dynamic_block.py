"""E-H18: MLX の動的置き場の block 1 と 32 で、routed の出力がどれだけ違うか（実寸の合成重み、prefill の形）。

1 層の routed_moe を、行数 1〜1024・pool の expert 数を変えて block 1 と 32 で計算し、出力の差を測る:
- 一致した要素の割合、最大の絶対差、相対差（差のノルム ÷ 出力のノルム）、BF16 の 1 ulp に対する最大差の倍数。
本物の重み・48 層の積み上げは測れない（Mac 16GB に置けない）。1 層の差の大きさの目安だけ。
使い方: `uv run python scripts/compare_mlx_dynamic_block.py [--out result.json]`。

M2 の結果（2026-12-02）: 1 expert あたりの行数が約 7 以下（decode・検証 block の形）では全要素が一致。
約 27 行以上（prefill の形）で要素の 0.1〜0.2% が違い、相対差（L2）は 1.0〜1.6e-4（BF16 の丸めの大きさ）。
最大の ulp 倍数が大きいのは、打ち消しで 0 に近い要素で差を測っているため。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from bench_mlx_moe import _expert

HIDDEN = 2560


def main() -> int:
    import mlx.core as mx

    from vtrino_engine.backends.base import Route
    from vtrino_engine.backends.mlx.backend import MLXBackend
    from vtrino_engine.backends.mlx.dynamic_store import MLXDynamicStore

    parser = argparse.ArgumentParser(description="MLX dynamic store: routed output difference between block 1 and block 32")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    n_pool = 96  # 合成 expert の種類（同じ値を使い回さない。96 × 2.76MB ≈ 265MB を 2 組）
    pool = [_expert(np.random.default_rng(1000 + e)) for e in range(n_pool)]
    stores = {}
    for blk in (32, 1):
        st = MLXDynamicStore(capacity=n_pool, layers=48, experts=512, get_expert=lambda layer, e: pool[e], block=blk)
        st.resident.fill([(0, e) for e in np.random.default_rng(3).permutation(n_pool).tolist()])
        stores[blk] = st
    backend = MLXBackend()
    rows = []
    for n in (1, 8, 64, 256, 1024):
        for used in (16, 96):  # 1 層の pool の大きさ（少ないほど同じ expert を多くの行が使う）
            rng = np.random.default_rng(n * 7 + used)
            ids = np.stack([rng.choice(used, 10, replace=False) for _ in range(n)]).astype(np.int64)
            w = rng.dirichlet(np.ones(10), n).astype(np.float32)
            w /= w.sum(axis=1, keepdims=True)
            x = mx.array(rng.standard_normal((n, HIDDEN)).astype(np.float32)).astype(mx.bfloat16)
            route = Route(ids=ids, weights=w)
            o = {blk: np.array(backend.routed_moe(x, route, stores[blk].layer(0), {e: e for e in range(512)}).astype(mx.float32))
                 for blk in (32, 1)}
            a, b = o[32], o[1]
            diff = np.abs(a - b)
            ulp = np.maximum(np.abs(a), 1e-30) * 2.0**-7  # BF16 の 1 ulp（仮数 7 bit）
            row = {"tokens": n, "pool_experts": used, "rows_per_expert": round(n * 10 / used, 1),
                   "equal_fraction": round(float((a == b).mean()), 6), "max_abs": float(diff.max()),
                   "rel_l2": float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-30)),
                   "max_ulps": float((diff / ulp).max())}
            rows.append(row)
            print(f"tokens {n:5d} pool {used:3d} (rows/expert {row['rows_per_expert']:6.1f}): equal {row['equal_fraction']:.4f}  "
                  f"max_abs {row['max_abs']:.3e}  rel_l2 {row['rel_l2']:.3e}  max {row['max_ulps']:.1f} ulp")
    if args.out:
        Path(args.out).write_text(json.dumps({"schema": "vtrino.compare.mlx-dynamic-block.v1", "rows": rows}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
