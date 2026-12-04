"""MLX の dense FP8（E4M3・block128 の BF16 scale）を直接読む Metal kernel（E-H18 B 段 3、既定 on）。

今の経路（`MLXBackend.linear`）は、tile ごとに BF16 の重みを復元して書き出してから matmul する。M2 で 8192×2560 に約 7ms
（FP8 換算 3GB/s）かかり、decode の non-routed（約 4GB）では 1 token 1 秒級になる見込み。
この kernel は重みを 1 回だけ読み、復元（BF16 へ丸めた値＝今の経路と同じ重み）と FP32 の積和を同時に行う。
積は厳密（BF16×BF16 は FP32 で厳密）だが、FP32 の加算の順が MLX の matmul と違うので、BF16 へ丸めた出力が稀に違う
（M2・合成重みで要素の 0.01〜0.12%、`scripts/bench_mlx_fp8_kernel.py`）。値は変わるが、ずれは許容範囲としてユーザーが既定 on に決めた（2026-12-03）。`--mlx-fp8-kernel off` で従来の経路。

前提（呼出側が守る）: 重みは検査済み（NaN code が無く、復元値が BF16 で厳密。`MLXBackend._exact_fp8` の記録がある）、
行数 ≤ MAX_TOKENS、入力次元は 4 の倍数、scale は [ceil(O/128), ceil(K/128)] の BF16。
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx

MAX_TOKENS = 8  # decode と検証 block（B ≤ 8）。これより多い行（prefill）は従来の経路
ROWS_PER_GROUP = 8  # 1 threadgroup の出力行数（1 行 = 1 simdgroup = 32 thread）

_SOURCE = r"""
    uint lane = thread_position_in_threadgroup.x % 32;
    uint row = threadgroup_position_in_grid.y * ROWS + thread_position_in_threadgroup.x / 32;
    if (row >= O) return;
    float acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    // small inputs may live in the constant address space, so take pointers as auto
    auto wr = codes + (ulong)row * (K / 4);  // codes is a uint32 view (4 codes per word)
    auto sr = scale + (ulong)(row / 128) * KB;
    for (uint k4 = lane; k4 < K / 4; k4 += 32) {
        uint k = k4 * 4;
        float s = float(sr[k / 128]);
        uint packed = wr[k4];
        float w[4];
        for (int j = 0; j < 4; ++j) {
            uint b = (packed >> (8 * j)) & 0xFF;
            float sign = (b & 0x80) ? -1.0f : 1.0f;
            uint e = (b >> 3) & 0xF;
            uint m = b & 0x7;
            float mag = e == 0 ? float(m) * 0.001953125f : (1.0f + float(m) * 0.125f) * exp2(float(int(e) - 7));
            w[j] = float(bfloat16_t(sign * mag * s));
        }
        for (int t = 0; t < NT; ++t) {
            auto xr = x + (ulong)t * K + k;
            acc[t] += float(xr[0]) * w[0] + float(xr[1]) * w[1] + float(xr[2]) * w[2] + float(xr[3]) * w[3];
        }
    }
    for (int t = 0; t < NT; ++t) {
        float v = simd_sum(acc[t]);
        if (lane == 0) out[(ulong)t * O + row] = static_cast<OutT>(v);
    }
"""

_kernel: Any = None


def supported(n: int, k: int) -> bool:
    """この kernel で計算できる形か（行数 1〜MAX_TOKENS、入力次元が 4 の倍数）。"""
    return 1 <= n <= MAX_TOKENS and k % 4 == 0 and k > 0


def fp8_linear(x: mx.array, codes: mx.array, scale: mx.array, *, out_dtype: mx.Dtype = mx.bfloat16) -> mx.array:
    """BF16[N,K] × FP8[O,K]ᵀ（block128 の BF16 scale）→ [N,O]。前提は module の docstring。

    out_dtype は BF16（`linear` と同じ丸め）か FP32（FP32 の和をそのまま返す。HC の mixer のように和を割ってから丸める式用）。
    """
    global _kernel
    if _kernel is None:
        _kernel = mx.fast.metal_kernel(name="vt_fp8_gemv", input_names=["x", "codes", "scale"], output_names=["out"], source=_SOURCE)
    n, k = x.shape
    o = codes.shape[0]
    if out_dtype not in (mx.bfloat16, mx.float32):
        raise ValueError("fp8_linear: out_dtype must be bfloat16 or float32")
    if not supported(n, k) or codes.shape[1] != k or tuple(scale.shape) != (-(-o // 128), -(-k // 128)):
        raise ValueError("fp8_linear: unsupported shape")
    out: mx.array = _kernel(inputs=[mx.contiguous(x), mx.contiguous(codes).view(mx.uint32), scale],
                            template=[("NT", n), ("O", o), ("K", k), ("KB", scale.shape[1]), ("ROWS", ROWS_PER_GROUP),
                                      ("OutT", out_dtype)],
                            grid=(32 * ROWS_PER_GROUP, -(-o // ROWS_PER_GROUP), 1), threadgroup=(32 * ROWS_PER_GROUP, 1, 1),
                            output_shapes=[(n, o)], output_dtypes=[out_dtype])[0]
    return out


__all__ = ["MAX_TOKENS", "fp8_linear", "supported"]
