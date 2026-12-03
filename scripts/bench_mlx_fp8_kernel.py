"""E-H18 B 段 3: FP8 を直接読む Metal kernel（`--mlx-fp8-kernel`）と従来の経路の時間・値の差（M2 などの Apple Silicon）。

合成の重み（E4M3 の全 code・2 の冪の block scale）で、実寸の dense の形を測る。実行:
    uv run python scripts/bench_mlx_fp8_kernel.py
"""
from __future__ import annotations

import time
from collections.abc import Callable

import mlx.core as mx
import numpy as np

from vtrino_engine.backends.mlx.backend import MLXBackend

SHAPES = ((8192, 2560), (2560, 4096), (12288, 2560), (2560, 8192))


def _timed(fn: Callable[[], mx.array], reps: int = 30) -> float:
    for _ in range(3):
        mx.eval(fn())
    t = time.perf_counter()
    for _ in range(reps):
        mx.eval(fn())
    return (time.perf_counter() - t) / reps * 1e3


def main() -> None:
    """形・行数ごとに、従来・kernel の時間（ms）、一致した要素の割合、最大の相対差を出す。"""
    rng = np.random.default_rng(0)
    off, on = MLXBackend(fp8_kernel=False), MLXBackend(fp8_kernel=True)
    for o, k in SHAPES:
        codes = rng.integers(0, 256, (o, k), dtype=np.uint8)
        codes[(codes & 0x7F) == 0x7F] -= 1
        scale = (2.0 ** rng.integers(-12, -6, (-(-o // 128), -(-k // 128)))).astype(np.float32)
        weights = {"w": mx.array(codes), "w.scale": mx.array(scale).astype(mx.bfloat16)}
        for n in (1, 4, 8):
            x = mx.array(rng.standard_normal((n, k)).astype(np.float32)).astype(mx.bfloat16)
            off.linear(x, weights, "w")
            on.linear(x, weights, "w")
            a = np.array(off.linear(x, weights, "w").astype(mx.float32))
            b = np.array(on.linear(x, weights, "w").astype(mx.float32))
            t_off = _timed(lambda x=x, weights=weights: off.linear(x, weights, "w"))
            t_on = _timed(lambda x=x, weights=weights: on.linear(x, weights, "w"))
            rel = float(np.abs(a - b).max() / max(float(np.abs(a).max()), 1e-30))
            print(f"{o:5d}x{k:<5d} rows {n}: reference {t_off:6.2f} ms  kernel {t_on:5.2f} ms ({o * k / t_on / 1e6:5.1f} GB/s FP8)  "
                  f"equal {float((a == b).mean()):.4f}  max rel {rel:.1e}")


if __name__ == "__main__":
    main()
