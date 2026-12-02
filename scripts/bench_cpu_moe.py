"""RAM 段の CPU expert kernel（`vt_moe_raw_pairs`）だけを測る（E-H18 P1、速さの作り直しの基準値）。

実配布と同じ寸法（hidden 2560・inter 640、NVFP4、1 expert 2,764,812 byte に近い連続 byte 列）の合成 expert を作り、decode と検証 block の形
（行 1・4・8、層あたりの expert 数 6〜40）で `NativeMoE.routed_pairs_raw` を繰り返して、1 回の時間と expert の重みを読む実効帯域を出す。
Python の周り（host の計画・pinned・GPU への写し）は含まない（実機の `cpu_ram_pairs` 1 層 4.7ms のうち、kernel 自体の割合を切り分けるため）。

使い方: `python scripts/bench_cpu_moe.py [--threads N] [--repeat 20] [--out result.json]`。値の正しさは既存のテスト（bit 一致）が見るので、ここは時間だけ。
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from typing import Any

import numpy as np

HIDDEN, INTER = 2560, 640


def _layout() -> tuple[dict[str, int], int]:
    """9 tensor を順に詰めた offsets（16 byte 境界）。"""
    offsets: dict[str, int] = {}
    pos = 0
    for proj, out_dim, in_dim in (("gate", INTER, HIDDEN), ("up", INTER, HIDDEN), ("down", HIDDEN, INTER)):
        for key, size in ((proj, out_dim * in_dim // 2), (proj + ".scale", out_dim * in_dim // 16), (proj + ".global", 4)):
            offsets[key] = pos
            pos += (size + 15) // 16 * 16
    return offsets, pos


def make_experts(n: int, seed: int = 0) -> tuple[list[np.ndarray], dict[str, int]]:
    """有限な値の合成 expert（E4M3 の scale は 0x38 付近、global は 1）。"""
    offsets, nbytes = _layout()
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        raw = rng.integers(0, 256, nbytes, dtype=np.uint8)
        for proj in ("gate", "up", "down"):
            o = offsets[proj + ".scale"]
            size = (INTER * HIDDEN) // 16
            raw[o:o + size] = rng.integers(0x30, 0x40, size, dtype=np.uint8)  # 有限な E4M3（NaN の 0x7F・0xFF を避ける）
            raw[offsets[proj + ".global"]:offsets[proj + ".global"] + 4] = np.frombuffer(np.float32(1.0).tobytes(), np.uint8)
        out.append(raw)
    return out, offsets


def bench(threads: int | None, repeat: int) -> dict[str, Any]:
    import torch

    from vtrino_engine.backends.cpu.native import ExpertLayout, NativeMoE

    moe = NativeMoE.shared(threads=threads)
    experts, offsets = make_experts(48)
    layout = ExpertLayout.from_offsets(offsets, hidden=HIDDEN, inter=INTER)
    rows = []
    for n_rows in (1, 4, 8):
        for n_exp in (6, 9, 16, 40):
            rng = np.random.default_rng(n_rows * 100 + n_exp)
            chosen = rng.choice(len(experts), n_exp, replace=False)
            chosen.sort()
            bases = np.array([experts[i].ctypes.data for i in chosen], np.uint64)
            # 各 token は 10 個の expert のうちいくつかをこの段で使う。ここでは割当てを expert ごとに均等に配る
            per = [list(range(n_rows)) for _ in range(n_exp)]  # 全 token が全 expert を使う（検証 block の和集合に近い上側）
            if n_rows == 1:
                per = [[0] for _ in range(n_exp)]
            start = np.zeros(n_exp + 1, np.int32)
            tok_list: list[int] = []
            for k, toks in enumerate(per):
                tok_list.extend(toks)
                start[k + 1] = len(tok_list)
            tok = np.array(tok_list, np.int32)
            pair = np.arange(len(tok_list), dtype=np.int32)
            x = torch.randn(n_rows, HIDDEN).to(torch.bfloat16)
            moe.routed_pairs_raw(x, bases, start, tok, pair, layout, pairs=len(tok_list))  # 1 回目（page に触る）
            t0 = time.perf_counter()
            for _ in range(repeat):
                moe.routed_pairs_raw(x, bases, start, tok, pair, layout, pairs=len(tok_list))
            sec = (time.perf_counter() - t0) / repeat
            gb = n_exp * layout.nbytes / 1e9
            rows.append({"rows": n_rows, "experts": n_exp, "assignments": len(tok_list), "ms": round(sec * 1e3, 3),
                         "weight_gb_per_s": round(gb / sec, 2)})
            print(f"rows {n_rows:2d} experts {n_exp:3d}: {sec * 1e3:8.3f} ms  {gb / sec:7.2f} GB/s (weights read once per call)")
    return {"schema": "vtrino.bench.cpu-moe.v1", "machine": platform.machine(), "processor": platform.processor(),
            "threads": moe.threads, "path": moe.path, "expert_bytes": layout.nbytes, "repeat": repeat, "results": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark the RAM-tier CPU expert kernel alone")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    doc = bench(args.threads, args.repeat)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(doc, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
