"""Apple Silicon 全世代（M1〜M6）向けの MLX カーネル実効帯域・方式比較マイクロベンチマーク（モデル不要・約 15 秒）。

使い方:
    uv run python scripts/bench_mlx_kernels.py [--json out.json]

測る項目:
1. GPU 情報（`mx.device_info()`）と BF16 `mx.matmul`（1.27 GB）の実効メモリ帯域上限（GB/s）
2. FP8 線形（`lm_head 248320×2560 = 635.7 MB`）を N=1, 4 で比較:
   - `cur_LUT_sub4`: 現行 `fp8_kernel.py`（`constant E4M3_LUT[256]`＋4×float4 同時保持）
   - `LowReg_LUT_sub4` / `LowReg_LUT_simd32`: `constant E4M3_LUT[256]`＋レジスタ削減（4 lanes / 32 lanes 完全コアレス）
   - `LowReg_TGLUT_sub4`: `threadgroup float tg_lut[256]` 共有メモリ LUT＋レジスタ削減
   - `LowReg_ALU_sub4` / `sub8` / `simd32`: LUT なし純 ALU ビット復元＋レジスタ削減
   - `deq_bf16_matmul`: Metal BF16 復元（2048 行タイル）＋MLX ネイティブ GEMM
3. NVFP4 MoE（48 層実寸・28 exp/層 = 3.70 GB @ N=4）を比較:
   - `cur_LUT_x5_s8`: 現行 `nvfp4_moe_kernel.py`（5 expert 同時・23 バッファ引数・LUT）
   - `cur_LUT_x1_s8`: 1 expert ずつ起動（6 バッファ引数・レジスタ/引数テーブル圧力の切り分け）
   - `LowReg_Mix_x5_s8`: 64B `E2M1_LUT[16]`＋`e4m3_alu`（1KB LUT 除去）
   - `LowReg_ALU_x5_s8`: LUT 完全ゼロ（純 ALU 復元）
   - `gather_qmm_blk1` / `gather_qmm_blk32`: MLX ネイティブ `mx.gather_qmm`
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from vtrino_engine.backends.mlx import fp8_kernel as fk
from vtrino_engine.backends.mlx import nvfp4_moe_kernel as nk
from vtrino_engine.backends.mlx.dynamic_store import MLXDynamicStore

_ALU_HEADER = r"""
inline float e4m3_alu(uint b) {
    uint mag = b & 0x7Fu;
    uint sgn = (b & 0x80u) << 24;
    float norm = as_type<float>(sgn | ((mag + 0x3C0u) << 20));
    float sub  = as_type<float>(sgn | as_type<uint>(float(mag) * 0.001953125f));
    return (mag >= 8u) ? norm : sub;
}
inline float4 e4m3_alu4(uint packed) {
    return float4(e4m3_alu(packed & 0xFFu), e4m3_alu((packed >> 8) & 0xFFu),
                  e4m3_alu((packed >> 16) & 0xFFu), e4m3_alu(packed >> 24));
}
inline float e2m1_alu(uint nib) {
    uint mag = nib & 7u;
    uint sgn = (nib & 8u) << 28;
    float norm = as_type<float>(sgn | ((mag + 0xFCu) << 22));
    float sub  = as_type<float>(sgn | as_type<uint>(float(mag) * 0.5f));
    return (mag >= 2u) ? norm : sub;
}
inline float4 e2m1_alu4_lo(uint p) {
    return float4(e2m1_alu(p & 15u), e2m1_alu((p >> 4) & 15u), e2m1_alu((p >> 8) & 15u), e2m1_alu((p >> 12) & 15u));
}
inline float4 e2m1_alu4_hi(uint p) {
    return float4(e2m1_alu((p >> 16) & 15u), e2m1_alu((p >> 20) & 15u), e2m1_alu((p >> 24) & 15u), e2m1_alu((p >> 28) & 15u));
}
constant float E2M1_SMALL[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
   -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f,
};
inline float4 e2m1_lut4_lo(uint p) {
    return float4(E2M1_SMALL[p & 15u], E2M1_SMALL[(p >> 4) & 15u], E2M1_SMALL[(p >> 8) & 15u], E2M1_SMALL[(p >> 12) & 15u]);
}
inline float4 e2m1_lut4_hi(uint p) {
    return float4(E2M1_SMALL[(p >> 16) & 15u], E2M1_SMALL[(p >> 20) & 15u], E2M1_SMALL[(p >> 24) & 15u], E2M1_SMALL[(p >> 28) & 15u]);
}
"""

_SRC_FP8_LOWREG_ALU = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & (LANES - 1u);
    uint row = threadgroup_position_in_grid.y * ROWS + (tid / LANES);
    if (row >= O) return;
    float acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    auto wr = (const device uint4*)(codes + (ulong)row * (K >> 2));
    auto sr = scale + (ulong)(row >> 7) * KB;
    uint n16 = K >> 4;
    for (uint i16 = sub_lane; i16 < n16; i16 += LANES) {
        uint k = i16 << 4;
        float s = float(sr[k >> 7]);
        uint4 p = wr[i16];
        { float4 w = e4m3_alu4(p.x); for (int t = 0; t < NT; ++t) acc[t] = fma(s, dot(float4(*((const device bfloat4*)(x + (ulong)t * K + k))), w), acc[t]); }
        { float4 w = e4m3_alu4(p.y); for (int t = 0; t < NT; ++t) acc[t] = fma(s, dot(float4(*((const device bfloat4*)(x + (ulong)t * K + k + 4u))), w), acc[t]); }
        { float4 w = e4m3_alu4(p.z); for (int t = 0; t < NT; ++t) acc[t] = fma(s, dot(float4(*((const device bfloat4*)(x + (ulong)t * K + k + 8u))), w), acc[t]); }
        { float4 w = e4m3_alu4(p.w); for (int t = 0; t < NT; ++t) acc[t] = fma(s, dot(float4(*((const device bfloat4*)(x + (ulong)t * K + k + 12u))), w), acc[t]); }
    }
    for (int t = 0; t < NT; ++t) {
        float v = acc[t];
        if (LANES >= 2u)  v += simd_shuffle_xor(v, 1);
        if (LANES >= 4u)  v += simd_shuffle_xor(v, 2);
        if (LANES >= 8u)  v += simd_shuffle_xor(v, 4);
        if (LANES >= 16u) v += simd_shuffle_xor(v, 8);
        if (LANES >= 32u) v += simd_shuffle_xor(v, 16);
        if (sub_lane == 0u) out[(ulong)t * O + row] = bfloat16_t(v);
    }
"""

_SRC_FP8_LOWREG_LUT = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & (LANES - 1u);
    uint row = threadgroup_position_in_grid.y * ROWS + (tid / LANES);
    if (row >= O) return;
    float acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    auto wr = (const device uint4*)(codes + (ulong)row * (K >> 2));
    auto sr = scale + (ulong)(row >> 7) * KB;
    uint n16 = K >> 4;
    for (uint i16 = sub_lane; i16 < n16; i16 += LANES) {
        uint k = i16 << 4;
        float s = float(sr[k >> 7]);
        uint4 p = wr[i16];
        { float4 w(E4M3_LUT[p.x & 0xFFu], E4M3_LUT[(p.x >> 8) & 0xFFu], E4M3_LUT[(p.x >> 16) & 0xFFu], E4M3_LUT[p.x >> 24]);
          for (int t = 0; t < NT; ++t) acc[t] = fma(s, dot(float4(*((const device bfloat4*)(x + (ulong)t * K + k))), w), acc[t]); }
        { float4 w(E4M3_LUT[p.y & 0xFFu], E4M3_LUT[(p.y >> 8) & 0xFFu], E4M3_LUT[(p.y >> 16) & 0xFFu], E4M3_LUT[p.y >> 24]);
          for (int t = 0; t < NT; ++t) acc[t] = fma(s, dot(float4(*((const device bfloat4*)(x + (ulong)t * K + k + 4u))), w), acc[t]); }
        { float4 w(E4M3_LUT[p.z & 0xFFu], E4M3_LUT[(p.z >> 8) & 0xFFu], E4M3_LUT[(p.z >> 16) & 0xFFu], E4M3_LUT[p.z >> 24]);
          for (int t = 0; t < NT; ++t) acc[t] = fma(s, dot(float4(*((const device bfloat4*)(x + (ulong)t * K + k + 8u))), w), acc[t]); }
        { float4 w(E4M3_LUT[p.w & 0xFFu], E4M3_LUT[(p.w >> 8) & 0xFFu], E4M3_LUT[(p.w >> 16) & 0xFFu], E4M3_LUT[p.w >> 24]);
          for (int t = 0; t < NT; ++t) acc[t] = fma(s, dot(float4(*((const device bfloat4*)(x + (ulong)t * K + k + 12u))), w), acc[t]); }
    }
    for (int t = 0; t < NT; ++t) {
        float v = acc[t];
        if (LANES >= 2u)  v += simd_shuffle_xor(v, 1);
        if (LANES >= 4u)  v += simd_shuffle_xor(v, 2);
        if (LANES >= 8u)  v += simd_shuffle_xor(v, 4);
        if (LANES >= 16u) v += simd_shuffle_xor(v, 8);
        if (LANES >= 32u) v += simd_shuffle_xor(v, 16);
        if (sub_lane == 0u) out[(ulong)t * O + row] = bfloat16_t(v);
    }
"""

_SRC_FP8_LOWREG_TGLUT = r"""
    threadgroup float tg_lut[256];
    uint tid = thread_position_in_threadgroup.x;
    tg_lut[tid] = E4M3_LUT[tid];
    tg_lut[tid + 128u] = E4M3_LUT[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sub_lane = tid & (LANES - 1u);
    uint row = threadgroup_position_in_grid.y * ROWS + (tid / LANES);
    if (row >= O) return;
    float acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    auto wr = (const device uint4*)(codes + (ulong)row * (K >> 2));
    auto sr = scale + (ulong)(row >> 7) * KB;
    uint n16 = K >> 4;
    for (uint i16 = sub_lane; i16 < n16; i16 += LANES) {
        uint k = i16 << 4;
        float s = float(sr[k >> 7]);
        uint4 p = wr[i16];
        { float4 w(tg_lut[p.x & 0xFFu], tg_lut[(p.x >> 8) & 0xFFu], tg_lut[(p.x >> 16) & 0xFFu], tg_lut[p.x >> 24]);
          for (int t = 0; t < NT; ++t) acc[t] = fma(s, dot(float4(*((const device bfloat4*)(x + (ulong)t * K + k))), w), acc[t]); }
        { float4 w(tg_lut[p.y & 0xFFu], tg_lut[(p.y >> 8) & 0xFFu], tg_lut[(p.y >> 16) & 0xFFu], tg_lut[p.y >> 24]);
          for (int t = 0; t < NT; ++t) acc[t] = fma(s, dot(float4(*((const device bfloat4*)(x + (ulong)t * K + k + 4u))), w), acc[t]); }
        { float4 w(tg_lut[p.z & 0xFFu], tg_lut[(p.z >> 8) & 0xFFu], tg_lut[(p.z >> 16) & 0xFFu], tg_lut[p.z >> 24]);
          for (int t = 0; t < NT; ++t) acc[t] = fma(s, dot(float4(*((const device bfloat4*)(x + (ulong)t * K + k + 8u))), w), acc[t]); }
        { float4 w(tg_lut[p.w & 0xFFu], tg_lut[(p.w >> 8) & 0xFFu], tg_lut[(p.w >> 16) & 0xFFu], tg_lut[p.w >> 24]);
          for (int t = 0; t < NT; ++t) acc[t] = fma(s, dot(float4(*((const device bfloat4*)(x + (ulong)t * K + k + 12u))), w), acc[t]); }
    }
    for (int t = 0; t < NT; ++t) {
        float v = acc[t];
        if (LANES >= 2u)  v += simd_shuffle_xor(v, 1);
        if (LANES >= 4u)  v += simd_shuffle_xor(v, 2);
        if (LANES >= 8u)  v += simd_shuffle_xor(v, 4);
        if (LANES >= 16u) v += simd_shuffle_xor(v, 8);
        if (LANES >= 32u) v += simd_shuffle_xor(v, 16);
        if (sub_lane == 0u) out[(ulong)t * O + row] = bfloat16_t(v);
    }
"""

_SRC_NVFP4_GU_X5_TMPL = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & (LANES - 1u);
    uint row = threadgroup_position_in_grid.y * ROWS + (tid / LANES);
    if (row >= OUT_I) return;
    uint e = threadgroup_position_in_grid.z;
    const device uint* w_g; const device uchar* s_g;
    const device uint* w_u; const device uchar* s_u;
    if (e == 0u)      { w_g = wg0; s_g = sg0; w_u = wu0; s_u = su0; }
    else if (e == 1u) { w_g = wg1; s_g = sg1; w_u = wu1; s_u = su1; }
    else if (e == 2u) { w_g = wg2; s_g = sg2; w_u = wu2; s_u = su2; }
    else if (e == 3u) { w_g = wg3; s_g = sg3; w_u = wu3; s_u = su3; }
    else              { w_g = wg4; s_g = sg4; w_u = wu4; s_u = su4; }

    uint tidx = tok_idx[e];
    auto xbase = (const device bfloat4*)(x + (ulong)tidx * K);
    auto gw = (const device uint2*)(w_g + (ulong)row * (K >> 3));
    auto uw = (const device uint2*)(w_u + (ulong)row * (K >> 3));
    auto gs = s_g + (ulong)row * (K >> 4);
    auto us = s_u + (ulong)row * (K >> 4);
    float acc_g = 0.0f, acc_u = 0.0f;
    uint ng = K >> 4;
    for (uint g = sub_lane; g < ng; g += LANES) {
        uint2 gp = gw[g];
        uint2 up = uw[g];
        float sg_v = e4m3_alu(uint(gs[g]));
        float su_v = e4m3_alu(uint(us[g]));
        auto xr = xbase + (g << 2);
        float4 xv = float4(xr[0]);
        float dg = dot(xv, E2M1_LO(gp.x)), du = dot(xv, E2M1_LO(up.x));
        xv = float4(xr[1]);
        dg += dot(xv, E2M1_HI(gp.x)); du += dot(xv, E2M1_HI(up.x));
        xv = float4(xr[2]);
        dg += dot(xv, E2M1_LO(gp.y)); du += dot(xv, E2M1_LO(up.y));
        xv = float4(xr[3]);
        dg += dot(xv, E2M1_HI(gp.y)); du += dot(xv, E2M1_HI(up.y));
        acc_g = fma(sg_v, dg, acc_g);
        acc_u = fma(su_v, du, acc_u);
    }
    if (LANES >= 2u)  { acc_g += simd_shuffle_xor(acc_g, 1); acc_u += simd_shuffle_xor(acc_u, 1); }
    if (LANES >= 4u)  { acc_g += simd_shuffle_xor(acc_g, 2); acc_u += simd_shuffle_xor(acc_u, 2); }
    if (LANES >= 8u)  { acc_g += simd_shuffle_xor(acc_g, 4); acc_u += simd_shuffle_xor(acc_u, 4); }
    if (LANES >= 16u) { acc_g += simd_shuffle_xor(acc_g, 8); acc_u += simd_shuffle_xor(acc_u, 8); }
    if (sub_lane == 0u) {
        float gbf = float(bfloat16_t(acc_g * (g_gu[2u * e] * (1.0f / 2688.0f))));
        float ubf = float(bfloat16_t(acc_u * (g_gu[2u * e + 1u] * (1.0f / 2688.0f))));
        float sv = float(bfloat16_t(gbf / (1.0f + metal::exp(-gbf))));
        out[(ulong)e * OUT_I + row] = bfloat16_t(sv * ubf);
    }
"""

_SRC_NVFP4_DN_X5_TMPL = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & (LANES - 1u);
    uint row = threadgroup_position_in_grid.y * ROWS + (tid / LANES);
    if (row >= OUT_H) return;
    uint e = threadgroup_position_in_grid.z;
    const device uint* w_d; const device uchar* s_d;
    if (e == 0u)      { w_d = wd0; s_d = sd0; }
    else if (e == 1u) { w_d = wd1; s_d = sd1; }
    else if (e == 2u) { w_d = wd2; s_d = sd2; }
    else if (e == 3u) { w_d = wd3; s_d = sd3; }
    else              { w_d = wd4; s_d = sd4; }

    auto xbase = (const device bfloat4*)(x + (ulong)e * K);
    auto dw = (const device uint2*)(w_d + (ulong)row * (K >> 3));
    auto ds = s_d + (ulong)row * (K >> 4);
    float acc = 0.0f;
    uint ng = K >> 4;
    for (uint g = sub_lane; g < ng; g += LANES) {
        uint2 dp = dw[g];
        float s_v = e4m3_alu(uint(ds[g]));
        auto xr = xbase + (g << 2);
        float d = dot(float4(xr[0]), E2M1_LO(dp.x))
                + dot(float4(xr[1]), E2M1_HI(dp.x))
                + dot(float4(xr[2]), E2M1_LO(dp.y))
                + dot(float4(xr[3]), E2M1_HI(dp.y));
        acc = fma(s_v, d, acc);
    }
    if (LANES >= 2u)  acc += simd_shuffle_xor(acc, 1);
    if (LANES >= 4u)  acc += simd_shuffle_xor(acc, 2);
    if (LANES >= 8u)  acc += simd_shuffle_xor(acc, 4);
    if (LANES >= 16u) acc += simd_shuffle_xor(acc, 8);
    if (sub_lane == 0u) {
        out[(ulong)e * OUT_H + row] = float(bfloat16_t(acc * (g_dn[e] * (1.0f / 2688.0f)))) * rw[e];
    }
"""


def _bench_ms(fn: Any, *, warm: int = 2, iters: int = 6) -> float:
    for _ in range(warm):
        res = fn()
        if isinstance(res, list):
            mx.eval(*res)
        else:
            mx.eval(res)
    mx.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        res = fn()
        if isinstance(res, list):
            mx.eval(*res)
        else:
            mx.eval(res)
    mx.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def _bench_bf16(rng: np.random.Generator, x1: mx.array, x4: mx.array) -> dict[str, Any]:
    w_bf = mx.array((rng.standard_normal((248320, 2560)) * 0.02).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(w_bf)
    t_bf1 = _bench_ms(lambda: mx.matmul(x1, w_bf.T), iters=5)
    t_bf4 = _bench_ms(lambda: mx.matmul(x4, w_bf.T), iters=5)
    return {
        "N1_ms": round(t_bf1, 2), "N1_GBps": round(1271.4 / t_bf1, 1),
        "N4_ms": round(t_bf4, 2), "N4_GBps": round(1271.4 / t_bf4, 1),
    }


def _bench_fp8(rng: np.random.Generator, x1: mx.array, x4: mx.array) -> dict[str, Any]:
    k_fp8_alu = mx.fast.metal_kernel(name="vt_b_fp8_alu", input_names=["x", "codes", "scale"], output_names=["out"],
                                     source=_SRC_FP8_LOWREG_ALU, header=_ALU_HEADER)
    k_fp8_lut = mx.fast.metal_kernel(name="vt_b_fp8_lut", input_names=["x", "codes", "scale"], output_names=["out"],
                                     source=_SRC_FP8_LOWREG_LUT, header=fk._HEADER)
    k_fp8_tg = mx.fast.metal_kernel(name="vt_b_fp8_tg", input_names=["x", "codes", "scale"], output_names=["out"],
                                    source=_SRC_FP8_LOWREG_TGLUT, header=fk._HEADER)
    o_lm, k_lm = 248320, 2560
    c_lm = mx.array(rng.integers(0x30, 0x38, (o_lm, k_lm), dtype=np.uint8))
    cu_lm = mx.contiguous(c_lm).view(mx.uint32)
    s_lm = mx.array(np.full((-(-o_lm // 128), -(-k_lm // 128)), 0.015625, dtype=np.float32)).astype(mx.bfloat16)
    mx.eval(c_lm, cu_lm, s_lm)

    ref_fp8 = fk.fp8_linear(x4, c_lm, s_lm, codes_u32=cu_lm)
    got_fp8 = k_fp8_alu(
        inputs=[x4, cu_lm, s_lm],
        template=[("NT", 4), ("O", o_lm), ("K", k_lm), ("KB", int(s_lm.shape[1])), ("ROWS", 32), ("LANES", 4)],
        grid=(128, -(-o_lm // 32), 1), threadgroup=(128, 1, 1),
        output_shapes=[(4, o_lm)], output_dtypes=[mx.bfloat16],
    )[0]
    mx.eval(ref_fp8, got_fp8)
    fp8_max_diff = float(mx.max(mx.abs(ref_fp8.astype(mx.float32) - got_fp8.astype(mx.float32))).item())

    def _run_deq_mm(xn: mx.array) -> mx.array:
        tile = 2048
        parts = []
        for r0 in range(0, o_lm, tile):
            r1 = min(r0 + tile, o_lm)
            w_t = fk.fp8_dequant_bf16(c_lm[r0:r1], s_lm[r0 // 128:-(-r1 // 128)], codes_u32=cu_lm[r0:r1])
            parts.append(mx.matmul(xn, w_t.T))
        return mx.concatenate(parts, axis=1)

    fp8_res: dict[str, Any] = {"alu_max_abs_diff": round(fp8_max_diff, 6)}
    for n, xn in ((1, x1), (4, x4)):
        rec: dict[str, Any] = {}
        t_cur = _bench_ms(lambda xn=xn: fk.fp8_linear(xn, c_lm, s_lm, codes_u32=cu_lm), iters=6)
        rec["cur_LUT_sub4"] = {"ms": round(t_cur, 2), "GBps": round(635.7 / t_cur, 1)}
        for label, kern, lanes in (
            ("LowReg_LUT_sub4", k_fp8_lut, 4),
            ("LowReg_LUT_simd32", k_fp8_lut, 32),
            ("LowReg_TGLUT_sub4", k_fp8_tg, 4),
            ("LowReg_ALU_sub4", k_fp8_alu, 4),
            ("LowReg_ALU_sub8", k_fp8_alu, 8),
            ("LowReg_ALU_simd32", k_fp8_alu, 32),
        ):
            rows = 128 // lanes
            t = _bench_ms(
                lambda xn=xn, kern=kern, lanes=lanes, rows=rows, n=n: kern(
                    inputs=[xn, cu_lm, s_lm],
                    template=[("NT", n), ("O", o_lm), ("K", k_lm), ("KB", int(s_lm.shape[1])), ("ROWS", rows), ("LANES", lanes)],
                    grid=(128, -(-o_lm // rows), 1), threadgroup=(128, 1, 1),
                    output_shapes=[(n, o_lm)], output_dtypes=[mx.bfloat16],
                )[0],
                iters=6,
            )
            rec[label] = {"ms": round(t, 2), "GBps": round(635.7 / t, 1)}
        t_deq = _bench_ms(lambda xn=xn: _run_deq_mm(xn), iters=4)
        rec["deq_bf16_matmul"] = {"ms": round(t_deq, 2), "GBps": round(635.7 / t_deq, 1)}
        fp8_res[f"lm_head_N{n}"] = rec
    return fp8_res


def run_bench() -> dict[str, Any]:
    """全カーネル候補を実寸で計測して JSON 互換辞書を返す。"""
    rng = np.random.default_rng(7)
    info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
    out: dict[str, Any] = {"device_info": {k: str(v) for k, v in info.items()}, "mlx_version": mx.__version__}

    x1 = mx.array((rng.standard_normal((1, 2560)) * 0.1).astype(np.float32)).astype(mx.bfloat16)
    x4 = mx.array((rng.standard_normal((4, 2560)) * 0.1).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(x1, x4)

    out["bf16_matmul_1.27GB"] = _bench_bf16(rng, x1, x4)
    mx.clear_cache()

    out["fp8_lm_head_636MB"] = _bench_fp8(rng, x1, x4)
    mx.clear_cache()

    # 3. NVFP4 MoE (32 experts ~88 MB, scaled to 48L x 28 exp = 3.70 GB)
    h, inter = 2560, 640
    exps = [{
        "gate": rng.integers(0, 256, (inter, h // 2), dtype=np.uint8),
        "gate.scale": rng.integers(0x30, 0x38, (inter, h // 16), dtype=np.uint8),
        "gate.global": np.array([0.5], dtype=np.float32),
        "up": rng.integers(0, 256, (inter, h // 2), dtype=np.uint8),
        "up.scale": rng.integers(0x30, 0x38, (inter, h // 16), dtype=np.uint8),
        "up.global": np.array([0.5], dtype=np.float32),
        "down": rng.integers(0, 256, (h, inter // 2), dtype=np.uint8),
        "down.scale": rng.integers(0x30, 0x38, (h, inter // 16), dtype=np.uint8),
        "down.global": np.array([0.5], dtype=np.float32),
    } for _ in range(32)]
    store1 = MLXDynamicStore(capacity=32, layers=48, experts=512, get_expert=lambda _l, e: exps[e], block=1, read_workers=1)
    store1.resident.fill([(0, e) for e in range(32)])
    blks1 = store1.blocks[:32]
    store32 = MLXDynamicStore(capacity=32, layers=48, experts=512, get_expert=lambda _l, e: exps[e], block=32, read_workers=1)
    store32.resident.fill([(0, e) for e in range(32)])
    blk32 = store32.blocks[0]

    gu_in = ["x", "tok_idx", "g_gu"] + [f"{p}{i}" for i in range(5) for p in ("wg", "sg", "wu", "su")]
    dn_in = ["x", "rw", "g_dn"] + [f"{p}{i}" for i in range(5) for p in ("wd", "sd")]

    def _make_nv_pair(tag: str, lo_fn: str, hi_fn: str) -> tuple[Any, Any]:
        gu_src = _SRC_NVFP4_GU_X5_TMPL.replace("E2M1_LO", lo_fn).replace("E2M1_HI", hi_fn)
        dn_src = _SRC_NVFP4_DN_X5_TMPL.replace("E2M1_LO", lo_fn).replace("E2M1_HI", hi_fn)
        return (
            mx.fast.metal_kernel(name=f"vt_b_nv_gu_{tag}", input_names=gu_in, output_names=["out"], source=gu_src, header=_ALU_HEADER),
            mx.fast.metal_kernel(name=f"vt_b_nv_dn_{tag}", input_names=dn_in, output_names=["out"], source=dn_src, header=_ALU_HEADER),
        )

    k_gu_alu, k_dn_alu = _make_nv_pair("alu", "e2m1_alu4_lo", "e2m1_alu4_hi")
    k_gu_mix, k_dn_mix = _make_nv_pair("mix", "e2m1_lut4_lo", "e2m1_lut4_hi")

    tidx5 = mx.array(np.array([0, 1, 2, 3, 0], dtype=np.uint32))
    rw5 = mx.array(np.full((5,), 0.1, dtype=np.float32))
    ggu = mx.array(np.full((10,), 0.5 * 2688.0, dtype=np.float32))
    gdn = mx.array(np.full((5,), 0.5 * 2688.0, dtype=np.float32))
    tidx1 = [mx.array(np.array([i % 4], dtype=np.uint32)) for i in range(4)]
    rw1 = mx.array(np.array([0.1], dtype=np.float32))
    mx.eval(tidx5, rw5, ggu, gdn, *tidx1, rw1)

    # 数値一致検証（cur_LUT_x5 vs LowReg_Mix_x5）
    bs0 = tuple(blks1[j] for j in range(5))
    ref_nv = nk.expert_ffn_weighted_x5(x4, tidx5, rw5, bs0)
    ig0 = [x4, tidx5, ggu] + [a for b_ in bs0 for a in (b_.w["gate"], b_.s["gate"], b_.w["up"], b_.s["up"])]
    mid0 = k_gu_mix(inputs=ig0, template=[("OUT_I", inter), ("K", h), ("ROWS", 16), ("LANES", 8)],
                    grid=(128, -(-inter // 16), 5), threadgroup=(128, 1, 1),
                    output_shapes=[(5, inter)], output_dtypes=[mx.bfloat16])[0]
    idn0 = [mid0, rw5, gdn] + [a for b_ in bs0 for a in (b_.w["down"], b_.s["down"])]
    got_nv = k_dn_mix(inputs=idn0, template=[("OUT_H", h), ("K", inter), ("ROWS", 16), ("LANES", 8)],
                      grid=(128, -(-h // 16), 5), threadgroup=(128, 1, 1),
                      output_shapes=[(5, h)], output_dtypes=[mx.float32])[0]
    mx.eval(ref_nv, got_nv)
    nv_max_diff = float(mx.max(mx.abs(ref_nv - got_nv)).item())

    # 250 experts (~687.5 MB per iter)
    moe_res: dict[str, Any] = {"mix_max_abs_diff": round(nv_max_diff, 6)}
    tidx24 = mx.array(np.arange(nk.BLOB_MULTI_EXP, dtype=np.uint32) % 4)
    rw24 = mx.array(np.full((nk.BLOB_MULTI_EXP,), 0.1, dtype=np.float32))
    mx.eval(tidx24, rw24)
    t_blob24 = _bench_ms(
        lambda: [nk.expert_ffn_weighted_blob_m1(
            x4, tidx24, rw24, [blks1[(i * nk.BLOB_MULTI_EXP + j) % 32] for j in range(nk.BLOB_MULTI_EXP)],
        ) for i in range(10)],
        iters=4,
    )
    moe_res["blob24_LowReg_LUT"] = {
        "ms_48Lx28": round(t_blob24 * (1344 / 240), 1),
        "GBps": round((240 * 2.7648) / t_blob24, 1),
    }
    t_cur_x5 = _bench_ms(
        lambda: [nk.expert_ffn_weighted_x5(x4, tidx5, rw5, tuple(blks1[(i * 5 + j) % 32] for j in range(5))) for i in range(50)],
        iters=4,
    )
    moe_res["cur_LUT_x5_s8"] = {"ms_48Lx28": round(t_cur_x5 * (1344 / 250), 1), "GBps": round(687.5 / t_cur_x5, 1)}

    t_cur_x1 = _bench_ms(
        lambda: [nk.expert_ffn_weighted(x4, tidx1[i & 3], rw1, blks1[i % 32]) for i in range(250)],
        iters=4,
    )
    moe_res["cur_LUT_x1_s8"] = {"ms_48Lx28": round(t_cur_x1 * (1344 / 250), 1), "GBps": round(687.5 / t_cur_x1, 1)}

    for label, k_gu, k_dn, lanes in (
        ("LowReg_Mix_x5_s8", k_gu_mix, k_dn_mix, 8),
        ("LowReg_ALU_x5_s8", k_gu_alu, k_dn_alu, 8),
    ):
        rows = 128 // lanes

        def _run_x5(k_gu: Any = k_gu, k_dn: Any = k_dn, lanes: int = lanes, rows: int = rows) -> list[mx.array]:
            outs: list[mx.array] = []
            for i in range(50):
                bs = [blks1[(i * 5 + j) % 32] for j in range(5)]
                ig = [x4, tidx5, ggu] + [a for b_ in bs for a in (b_.w["gate"], b_.s["gate"], b_.w["up"], b_.s["up"])]
                mid = k_gu(inputs=ig, template=[("OUT_I", inter), ("K", h), ("ROWS", rows), ("LANES", lanes)],
                           grid=(128, -(-inter // rows), 5), threadgroup=(128, 1, 1),
                           output_shapes=[(5, inter)], output_dtypes=[mx.bfloat16])[0]
                idn = [mid, rw5, gdn] + [a for b_ in bs for a in (b_.w["down"], b_.s["down"])]
                outs.append(k_dn(inputs=idn, template=[("OUT_H", h), ("K", inter), ("ROWS", rows), ("LANES", lanes)],
                                 grid=(128, -(-h // rows), 5), threadgroup=(128, 1, 1),
                                 output_shapes=[(5, h)], output_dtypes=[mx.float32])[0])
            return outs

        t_x5 = _bench_ms(_run_x5, iters=4)
        moe_res[label] = {"ms_48Lx28": round(t_x5 * (1344 / 250), 1), "GBps": round(687.5 / t_x5, 1)}

    # Apple native mx.gather_qmm (block=1: 250 single-expert calls)
    x1_q = x4[0:1, None, :]
    rhs1 = mx.array(np.array([0], dtype=np.uint32))
    mx.eval(x1_q, rhs1)

    def _run_qmm1() -> list[mx.array]:
        outs: list[mx.array] = []
        for i in range(250):
            b_ = blks1[i % 32]
            g = mx.gather_qmm(x1_q, b_.w["gate"], b_.s["gate"], None, rhs_indices=rhs1, transpose=True,
                              group_size=16, bits=4, mode="nvfp4", global_scale=b_.g["gate"], sorted_indices=True)
            u = mx.gather_qmm(x1_q, b_.w["up"], b_.s["up"], None, rhs_indices=rhs1, transpose=True,
                              group_size=16, bits=4, mode="nvfp4", global_scale=b_.g["up"], sorted_indices=True)
            m = (g.astype(mx.float32) * mx.sigmoid(g.astype(mx.float32))).astype(mx.bfloat16) * u
            outs.append(mx.gather_qmm(m, b_.w["down"], b_.s["down"], None, rhs_indices=rhs1, transpose=True,
                                      group_size=16, bits=4, mode="nvfp4", global_scale=b_.g["down"], sorted_indices=True))
        return outs

    t_qmm1 = _bench_ms(_run_qmm1, iters=3)
    moe_res["gather_qmm_blk1"] = {"ms_48Lx28": round(t_qmm1 * (1344 / 250), 1), "GBps": round(687.5 / t_qmm1, 1)}

    # Apple native mx.gather_qmm (block=32: 10 x 25-expert batched calls)
    assert blk32 is not None
    x25 = mx.take(x4, mx.array(np.arange(25, dtype=np.int64) % 4), axis=0)[:, None, :]
    rhs25 = mx.array(np.arange(25, dtype=np.uint32))
    mx.eval(x25, rhs25)

    def _run_qmm32() -> list[mx.array]:
        outs: list[mx.array] = []
        for _ in range(10):
            g = mx.gather_qmm(x25, blk32.w["gate"], blk32.s["gate"], None, rhs_indices=rhs25, transpose=True,
                              group_size=16, bits=4, mode="nvfp4", global_scale=blk32.g["gate"], sorted_indices=True)
            u = mx.gather_qmm(x25, blk32.w["up"], blk32.s["up"], None, rhs_indices=rhs25, transpose=True,
                              group_size=16, bits=4, mode="nvfp4", global_scale=blk32.g["up"], sorted_indices=True)
            m = (g.astype(mx.float32) * mx.sigmoid(g.astype(mx.float32))).astype(mx.bfloat16) * u
            outs.append(mx.gather_qmm(m, blk32.w["down"], blk32.s["down"], None, rhs_indices=rhs25, transpose=True,
                                      group_size=16, bits=4, mode="nvfp4", global_scale=blk32.g["down"], sorted_indices=True))
        return outs

    t_qmm32 = _bench_ms(_run_qmm32, iters=4)
    moe_res["gather_qmm_blk32"] = {"ms_48Lx28": round(t_qmm32 * (1344 / 250), 1), "GBps": round(687.5 / t_qmm32, 1)}
    out["nvfp4_moe_3.70GB"] = moe_res
    return out


def main(argv: list[str] | None = None) -> int:
    """引数を読み、結果を JSON 出力する。"""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--json", default=None)
    args = p.parse_args(argv)
    res = run_bench()
    text = json.dumps(res, ensure_ascii=False, indent=2)
    print(text)
    if args.json:
        Path(args.json).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
