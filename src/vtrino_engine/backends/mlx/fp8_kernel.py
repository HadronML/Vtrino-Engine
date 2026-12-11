"""MLX の dense FP8（E4M3・block128 の BF16 scale）を直接読む高速 Metal kernel（既定 on）。

256 要素の定数キャッシュ表 `E4M3_LUT[256]` と `uint4`（16 byte 一括ロード）＋ `bfloat4` ベクトルロード・
4 lane/row（1 warp で 8 行同時処理、2 段 `simd_shuffle_xor`）により、Apple Silicon のメモリ帯域と
キャッシュ局所性を引き出す（`K % 16 == 0` の全形状: HC down/up・GDN・Shared・lm_head すべてで 1.3–2.2× 高速化）。
`K` が 16 非倍数の小形状は 4 byte 単位の `uint` 経路で処理する。

前提（呼出側が守る）: 重みは検査済み（NaN code が無く、復元値が BF16 で厳密。`MLXBackend._exact_fp8` の記録がある）、
行数 ≤ MAX_TOKENS、入力次元は 4 の倍数、scale は [ceil(O/128), ceil(K/128)] の BF16。
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx

MAX_TOKENS = 8  # decode と検証 block（B ≤ 8）。これより多い行（prefill）は従来の経路
SUB4_ROWS_PER_GROUP = 32  # 128 thread ÷ 4 lane/row = 32 行/threadgroup
VEC4_ROWS_PER_GROUP = 8  # 16 非倍数用のフォールバック（1 行 = 1 warp = 32 thread）


def _build_e4m3_lut_header() -> str:
    vals: list[str] = []
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0xF
        man = b & 0x7
        if exp == 0:
            v = sign * (2.0 ** -9) * man
        elif exp == 15 and man == 7:
            v = 0.0
        else:
            v = sign * (2.0 ** (exp - 7)) * (1.0 + man / 8.0)
        vals.append(f"{float(v)!r}f")
    rows = ",\n    ".join(", ".join(vals[i:i + 8]) for i in range(0, 256, 8))
    return f"constant float E4M3_LUT[256] = {{\n    {rows}\n}};\n"


_HEADER = _build_e4m3_lut_header()

# K が 16 の倍数向け: 4 lane/row × uint4（16 FP8 バイト一括）× E4M3_LUT[256]
_SOURCE_SUB4_V16 = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & 3u;
    uint row = threadgroup_position_in_grid.y * ROWS + (tid >> 2u);
    if (row >= O) return;

    float acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    auto wr = (const device uint4*)(codes + (ulong)row * (K >> 2));
    auto sr = scale + (ulong)(row >> 7) * KB;

    uint n16 = K >> 4;
    for (uint i16 = sub_lane; i16 < n16; i16 += 4u) {
        uint k = i16 << 4;
        float s = float(sr[k >> 7]);
        uint4 p = wr[i16];
        float4 w0(E4M3_LUT[p.x & 0xFFu], E4M3_LUT[(p.x >> 8) & 0xFFu], E4M3_LUT[(p.x >> 16) & 0xFFu], E4M3_LUT[p.x >> 24]);
        float4 w1(E4M3_LUT[p.y & 0xFFu], E4M3_LUT[(p.y >> 8) & 0xFFu], E4M3_LUT[(p.y >> 16) & 0xFFu], E4M3_LUT[p.y >> 24]);
        float4 w2(E4M3_LUT[p.z & 0xFFu], E4M3_LUT[(p.z >> 8) & 0xFFu], E4M3_LUT[(p.z >> 16) & 0xFFu], E4M3_LUT[p.z >> 24]);
        float4 w3(E4M3_LUT[p.w & 0xFFu], E4M3_LUT[(p.w >> 8) & 0xFFu], E4M3_LUT[(p.w >> 16) & 0xFFu], E4M3_LUT[p.w >> 24]);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            auto xr = (const device bfloat4*)(x + (ulong)t * K + k);
            acc[t] = fma(s, dot(float4(xr[0]), w0) + dot(float4(xr[1]), w1)
                          + dot(float4(xr[2]), w2) + dot(float4(xr[3]), w3), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        float v = acc[t];
        v += simd_shuffle_xor(v, 1);
        v += simd_shuffle_xor(v, 2);
        if (sub_lane == 0u) out[(ulong)t * O + row] = static_cast<OutT>(v);
    }
"""

# K が 16 非倍数（4 の倍数）向けフォールバック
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
        float4 w(E4M3_LUT[packed & 0xFFu], E4M3_LUT[(packed >> 8) & 0xFFu],
                 E4M3_LUT[(packed >> 16) & 0xFFu], E4M3_LUT[packed >> 24]);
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

_kernel_sub4: Any = None
_kernel_v4: Any = None


def supported(n: int, k: int) -> bool:
    """この kernel で計算できる形か（行数 1〜MAX_TOKENS、入力次元が 4 の倍数）。"""
    return 1 <= n <= MAX_TOKENS and k % 4 == 0 and k > 0


def fp8_linear(x: mx.array, codes: mx.array, scale: mx.array, *, out_dtype: mx.Dtype = mx.bfloat16) -> mx.array:
    """BF16[N,K] × FP8[O,K]ᵀ（block128 の BF16 scale）→ [N,O]。前提は module の docstring。

    out_dtype は BF16（`linear` と同じ丸め）か FP32（FP32 の和をそのまま返す。HC の mixer のように和を割ってから丸める式用）。
    """
    global _kernel_sub4, _kernel_v4
    if _kernel_sub4 is None:
        _kernel_sub4 = mx.fast.metal_kernel(
            name="vt_fp8_gemv_sub4_v16", input_names=["x", "codes", "scale"], output_names=["out"],
            source=_SOURCE_SUB4_V16, header=_HEADER,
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
    if k % 16 == 0:
        rows = SUB4_ROWS_PER_GROUP
        out: mx.array = _kernel_sub4(
            inputs=[mx.contiguous(x), mx.contiguous(codes).view(mx.uint32), scale],
            template=[("NT", n), ("O", o), ("K", k), ("KB", scale.shape[1]), ("ROWS", rows), ("OutT", out_dtype)],
            grid=(128, -(-o // rows), 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(n, o)],
            output_dtypes=[out_dtype],
        )[0]
        return out
    rows = VEC4_ROWS_PER_GROUP
    out_v4: mx.array = _kernel_v4(
        inputs=[mx.contiguous(x), mx.contiguous(codes).view(mx.uint32), scale],
        template=[("NT", n), ("O", o), ("K", k), ("KB", scale.shape[1]), ("ROWS", rows), ("OutT", out_dtype)],
        grid=(32 * rows, -(-o // rows), 1),
        threadgroup=(32 * rows, 1, 1),
        output_shapes=[(n, o)],
        output_dtypes=[out_dtype],
    )[0]
    return out_v4


__all__ = ["MAX_TOKENS", "fp8_linear", "supported"]
