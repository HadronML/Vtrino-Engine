"""MLX の dense FP8（E4M3・block128 の BF16 scale）を直接読む高速 Metal kernel（既定 on）。

枝分かれなしの整数ビット操作で E4M3FN を FP32 へ復元し（`exp2` 不使用）、`uint4`（16 byte 一括）と
`bfloat4` ベクトルロード・128 要素ブロック単位の scale 乗算で帯域を引き出す。
K が小さい形（`K < 512` または 16 の倍数でない形、例: HC up の K=320）は 4 byte 単位の `uint` 経路で全 32 lane を稼働させる。

前提（呼出側が守る）: 重みは検査済み（NaN code が無く、復元値が BF16 で厳密。`MLXBackend._exact_fp8` の記録がある）、
行数 ≤ MAX_TOKENS、入力次元は 4 の倍数、scale は [ceil(O/128), ceil(K/128)] の BF16。
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx

MAX_TOKENS = 8  # decode と検証 block（B ≤ 8）。これより多い行（prefill）は従来の経路
ROWS_PER_GROUP = 8  # 1 threadgroup の出力行数（1 行 = 1 simdgroup = 32 thread）

_HEADER = r"""
inline float dec_e4m3_fp32(uint b) {
    uint s = (b & 0x80u) << 24;
    uint e = (b >> 3) & 0xFu;
    uint m = b & 0x7u;
    float norm = as_type<float>(s | ((e + 120u) << 23) | (m << 20));
    float sub = as_type<float>(s | (118u << 23)) * float(m);
    return e == 0u ? sub : norm;
}
"""

# K が 16 の倍数かつ >= 512 向け（uint4 = 16 FP8 バイト一括ロード + bfloat4 入力ロード + scale 1 回/16 要素）
_SOURCE_VEC16 = r"""
    uint lane = thread_position_in_threadgroup.x & 31;
    uint sg = thread_position_in_threadgroup.x >> 5;
    uint row = threadgroup_position_in_grid.y * ROWS + sg;
    if (row >= O) return;

    float acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    auto wr = (const device uint4*)(codes + (ulong)row * (K >> 2));
    auto sr = scale + (ulong)(row >> 7) * KB;

    uint n16 = K >> 4;
    for (uint i16 = lane; i16 < n16; i16 += 32) {
        uint k = i16 << 4;
        float s = float(sr[k >> 7]);
        uint4 p = wr[i16];
        float4 w0(dec_e4m3_fp32(p.x & 0xFFu), dec_e4m3_fp32((p.x >> 8) & 0xFFu), dec_e4m3_fp32((p.x >> 16) & 0xFFu), dec_e4m3_fp32(p.x >> 24));
        float4 w1(dec_e4m3_fp32(p.y & 0xFFu), dec_e4m3_fp32((p.y >> 8) & 0xFFu), dec_e4m3_fp32((p.y >> 16) & 0xFFu), dec_e4m3_fp32(p.y >> 24));
        float4 w2(dec_e4m3_fp32(p.z & 0xFFu), dec_e4m3_fp32((p.z >> 8) & 0xFFu), dec_e4m3_fp32((p.z >> 16) & 0xFFu), dec_e4m3_fp32(p.z >> 24));
        float4 w3(dec_e4m3_fp32(p.w & 0xFFu), dec_e4m3_fp32((p.w >> 8) & 0xFFu), dec_e4m3_fp32((p.w >> 16) & 0xFFu), dec_e4m3_fp32(p.w >> 24));
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            auto xr = (const device bfloat4*)(x + (ulong)t * K + k);
            acc[t] = fma(s, dot(float4(xr[0]), w0) + dot(float4(xr[1]), w1)
                          + dot(float4(xr[2]), w2) + dot(float4(xr[3]), w3), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        float v = simd_sum(acc[t]);
        if (lane == 0) out[(ulong)t * O + row] = static_cast<OutT>(v);
    }
"""

# K < 512 または 16 非倍数向け（4 要素/スレッドで全 32 lane を稼働させる）
_SOURCE_VEC4 = r"""
    uint lane = thread_position_in_threadgroup.x & 31;
    uint sg = thread_position_in_threadgroup.x >> 5;
    uint row = threadgroup_position_in_grid.y * ROWS + sg;
    if (row >= O) return;

    float acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    auto wr = codes + (ulong)row * (K >> 2);
    auto sr = scale + (ulong)(row >> 7) * KB;

    uint n4 = K >> 2;
    for (uint k4 = lane; k4 < n4; k4 += 32) {
        uint k = k4 << 2;
        float s = float(sr[k >> 7]);
        uint packed = wr[k4];
        float4 w(dec_e4m3_fp32(packed & 0xFFu), dec_e4m3_fp32((packed >> 8) & 0xFFu),
                 dec_e4m3_fp32((packed >> 16) & 0xFFu), dec_e4m3_fp32(packed >> 24));
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            auto xr = (const device bfloat4*)(x + (ulong)t * K + k);
            acc[t] = fma(s, dot(float4(xr[0]), w), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        float v = simd_sum(acc[t]);
        if (lane == 0) out[(ulong)t * O + row] = static_cast<OutT>(v);
    }
"""

_kernel_v16: Any = None
_kernel_v4: Any = None


def supported(n: int, k: int) -> bool:
    """この kernel で計算できる形か（行数 1〜MAX_TOKENS、入力次元が 4 の倍数）。"""
    return 1 <= n <= MAX_TOKENS and k % 4 == 0 and k > 0


def fp8_linear(x: mx.array, codes: mx.array, scale: mx.array, *, out_dtype: mx.Dtype = mx.bfloat16) -> mx.array:
    """BF16[N,K] × FP8[O,K]ᵀ（block128 の BF16 scale）→ [N,O]。前提は module の docstring。

    out_dtype は BF16（`linear` と同じ丸め）か FP32（FP32 の和をそのまま返す。HC の mixer のように和を割ってから丸める式用）。
    """
    global _kernel_v16, _kernel_v4
    if _kernel_v16 is None:
        _kernel_v16 = mx.fast.metal_kernel(
            name="vt_fp8_gemv_v16", input_names=["x", "codes", "scale"], output_names=["out"],
            source=_SOURCE_VEC16, header=_HEADER,
        )
        _kernel_v4 = mx.fast.metal_kernel(
            name="vt_fp8_gemv_v4", input_names=["x", "codes", "scale"], output_names=["out"],
            source=_SOURCE_VEC4, header=_HEADER,
        )
    n, k = x.shape
    o = codes.shape[0]
    if out_dtype not in (mx.bfloat16, mx.float32):
        raise ValueError("fp8_linear: out_dtype must be bfloat16 or float32")
    if not supported(n, k) or codes.shape[1] != k or tuple(scale.shape) != (-(-o // 128), -(-k // 128)):
        raise ValueError("fp8_linear: unsupported shape")
    kernel = _kernel_v16 if (k >= 512 and k % 16 == 0) else _kernel_v4
    out: mx.array = kernel(
        inputs=[mx.contiguous(x), mx.contiguous(codes).view(mx.uint32), scale],
        template=[("NT", n), ("O", o), ("K", k), ("KB", scale.shape[1]), ("ROWS", ROWS_PER_GROUP), ("OutT", out_dtype)],
        grid=(32 * ROWS_PER_GROUP, -(-o // ROWS_PER_GROUP), 1),
        threadgroup=(32 * ROWS_PER_GROUP, 1, 1),
        output_shapes=[(n, o)],
        output_dtypes=[out_dtype],
    )[0]
    return out


__all__ = ["MAX_TOKENS", "fp8_linear", "supported"]
