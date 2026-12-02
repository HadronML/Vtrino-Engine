"""MLX の routed の部品の速さ（E-H18 の Apple 側、合成の重み・実寸）。

測るもの（Metal、1 層ぶん、実寸 hidden 2560・inter 640・NVFP4）:
1. `gather_qmm` による routed の計算（1 token × top-10、検証 block の 4・8 token × top-10）。
2. 動的置き場（`MLXDynamicStore`）の 1 expert の書込み（slot を含む block の作り直し）。block の大きさ 32 の今の方式。

メモリ: 置き場は block 4 個（100 slot × 約 2.76MB ≈ 276MB）だけ作る。Mac の 16GB でも軽い大きさ。
使い方: `uv run python scripts/bench_mlx_moe.py [--repeat 20] [--block 32]`。

M2（16GB）の結果（2026-12-02、合成の重み・実寸）:
- block 32（今の既定）: routed 1 token 1.9ms・8 token 6.5ms／1 層、expert 1 個の読込み 4.4ms、予備へ 3 個 14.3ms。
- block 1: routed 1.5ms・6.8ms（出力は block 32 と bit 一致）、読込み 0.73ms、予備へ 3 個 0.73ms。
- block 1・2 を既定にしない理由（2026-12-02 に原因を特定）:
  (1) MLX 0.32.4 の `gather_qmm`（nvfp4・sorted_indices=True）は、配列の expert が 1 個で多くの行が同じ expert を使う時、
      入力次元 16（scale の group が 1 個）だと scale 配列の末尾の先を読む。toy の寸法だけの問題で、末尾の先に E4M3 の NaN が
      あると出力が NaN になる（cache 上限 64MiB の下で allocator が古い buffer を再利用した時に出た）。実寸（2560・640）では起きない。
  (2) より重要: 1 回の呼出しの「expert 数あたりの行数」で kernel の経路が変わり、expert が 1 個の配列に 26 行を流すと
      sorted と unsorted の結果が bit で一致しない（実寸でも）。expert 32 個の配列では一致する。つまり block の大きさを変えると、
      多くの行が同じ expert を使う prefill の数値が変わりうる（decode の 1〜8 token では一致を確認済み）。
  → block を変えるのは値が変わる変更として扱い、既定は 32 のまま。
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from typing import Any

import numpy as np

HIDDEN, INTER, GROUP = 2560, 640, 16


def _expert(rng: np.random.Generator) -> dict[str, Any]:
    """配布の 1 expert（packed の nibble・E4M3 の block scale・FP32 の global）の合成値。"""
    out: dict[str, Any] = {}
    for proj, (o, i) in {"gate": (INTER, HIDDEN), "up": (INTER, HIDDEN), "down": (HIDDEN, INTER)}.items():
        out[proj] = rng.integers(0, 256, (o, i // 2), dtype=np.uint8)
        out[proj + ".scale"] = rng.integers(0x30, 0x40, (o, i // GROUP), dtype=np.uint8)
        out[proj + ".global"] = np.array([1.0], dtype=np.float32)
    return out


def main() -> int:
    import mlx.core as mx

    from vtrino_engine.backends.base import Route
    from vtrino_engine.backends.mlx.backend import MLXBackend
    from vtrino_engine.backends.mlx.dynamic_store import MLXDynamicStore

    parser = argparse.ArgumentParser(description="MLX routed MoE micro benchmark (real shape, synthetic weights)")
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--out", default=None)
    parser.add_argument("--block", type=int, default=32, help="slots per store block (RESIDENT_BLOCK is 32)")
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    pool = [_expert(rng) for _ in range(48)]
    store = MLXDynamicStore(capacity=96, layers=48, experts=512, get_expert=lambda layer, e: pool[e % len(pool)], block=args.block,
                            reserve_slots=4, expert_bytes=2_764_812)
    t0 = time.perf_counter()
    store.resident.fill([(0, e) for e in range(48)])
    _ = store.blocks
    fill_s = time.perf_counter() - t0
    # 1 expert の書込み（追い出し → 読込み → block の作り直し）
    times = []
    for k in range(args.repeat):
        t = time.perf_counter()
        store.resident.admit((1, k))
        _ = store.blocks  # 計算の直前の作り直し（まとめた作り直しの費用も含めて測る）
        mx.synchronize()
        times.append(time.perf_counter() - t)
    place_ms = 1e3 * float(np.median(times))
    # 検証 block の 1 層ぶんの読込み（予備へ 3 件を 1 回で）
    batch = []
    for k in range(args.repeat):
        store.resident.begin_reserve(3)
        t = time.perf_counter()
        store.resident.reserve_keys([(2, 3 * k), (2, 3 * k + 1), (2, 3 * k + 2)])
        _ = store.blocks
        mx.synchronize()
        batch.append(time.perf_counter() - t)
        store.resident.end_reserve()
    reserve3_ms = 1e3 * float(np.median(batch))
    backend = MLXBackend()
    layer = store.layer(0)
    rows = []
    for n in (1, 4, 8):
        ids = np.stack([rng.choice(48, 10, replace=False) for _ in range(n)]).astype(np.int64)
        w = np.full((n, 10), 0.1, dtype=np.float32)
        x = mx.array(rng.standard_normal((n, HIDDEN)).astype(np.float32)).astype(mx.bfloat16)
        route = Route(ids=ids, weights=w)
        out = backend.routed_moe(x, route, layer, {e: e for e in range(512)})
        mx.eval(out)
        t = time.perf_counter()
        for _ in range(args.repeat):
            out = backend.routed_moe(x, route, layer, {e: e for e in range(512)})
            mx.eval(out)
        sec = (time.perf_counter() - t) / args.repeat
        experts = len(np.unique(ids))
        gb = experts * 2.764812e-3
        rows.append({"tokens": n, "unique_experts": experts, "ms": round(sec * 1e3, 3), "weight_gb_per_s": round(gb / sec, 1)})
        print(f"routed_moe tokens {n}: {sec * 1e3:7.3f} ms  unique experts {experts:3d}  {gb / sec:6.1f} GB/s")
    print(f"dynamic store (block {args.block}): fill 48 = {fill_s * 1e3:.1f} ms, admit one median {place_ms:.2f} ms, "
          f"reserve 3 in one call median {reserve3_ms:.2f} ms")
    doc = {"schema": "vtrino.bench.mlx-moe.v1", "machine": platform.machine(), "platform": platform.platform(),
           "routed": rows, "store_fill_48_ms": round(fill_s * 1e3, 1), "store_admit_one_ms": round(place_ms, 3),
           "store_reserve3_ms": round(reserve3_ms, 3), "block": args.block}
    if args.out:
        with open(args.out, "w") as f:
            json.dump(doc, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
