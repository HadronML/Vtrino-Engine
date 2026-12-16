"""MLX の NVFP4 routed MoE（block=1・1〜8 token）および Drafter 線形向け融合 Metal カーネル。

1. `expert_ffn_weighted`: 1 expert の `gate`＋`up`＋`SiLU`（`vt_nvfp4_gate_up_silu`）と
   `down`＋route 重み乗算（`vt_nvfp4_down_weighted`）を 8 lane/row（16 行/threadgroup、`uint2` 一括読込、
   定数キャッシュ `E2M1_LUT[16]` / `E4M3_LUT[256]`、`gate`/`up` 間で `x` ロード共有）で実行する。
2. `nvfp4_linear_f32`: Drafter（`MLXPackedWeights`）の NVFP4 常駐線形重みを BF16 全展開せずに直接掛ける
   4 lane/row カーネル（`nvfp4_decode` と同じ BF16 重み丸めをレジスタ上で行い、`logits` 誤差 0 を維持）。
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx

from vtrino_engine.backends.mlx.fp8_kernel import _HEADER as _E4M3_LUT_HEADER

MAX_TOKENS = 12
MOE_ROWS_PER_GROUP = 16  # 128 thread ÷ 8 lane/row = 16 行/threadgroup
LIN_ROWS_PER_GROUP = 32  # 128 thread ÷ 4 lane/row = 32 行/threadgroup
BLOB_MULTI_EXP = 28  # 1-blob-per-expert 並列上限（[x, meta, b0..b27] + out = 31 == Metal 上限 31）

_E2M1_VALS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _build_e2m1_h2_lut() -> str:
    """256 通りの 2-nibble バイト対を厳密 FP16 ペア（1 KB 定数キャッシュ）へ事前展開する。"""
    entries = [f"half2({_E2M1_VALS[b & 15]!r}h, {_E2M1_VALS[b >> 4]!r}h)" for b in range(256)]
    rows = ",\n    ".join(", ".join(entries[i:i + 8]) for i in range(0, 256, 8))
    return (
        f"constant half2 E2M1_H2[256] = {{\n    {rows}\n}};\n"
        "static inline float4 e2m1_lut4_lo(uint w) {\n"
        "    half2 a = E2M1_H2[w & 255u];\n"
        "    half2 b = E2M1_H2[(w >> 8) & 255u];\n"
        "    return float4(float(a.x), float(a.y), float(b.x), float(b.y));\n"
        "}\n"
        "static inline float4 e2m1_lut4_hi(uint w) {\n"
        "    half2 a = E2M1_H2[(w >> 16) & 255u];\n"
        "    half2 b = E2M1_H2[w >> 24];\n"
        "    return float4(float(a.x), float(a.y), float(b.x), float(b.y));\n"
        "}\n"
    )


_HEADER = (
    r"""
constant float E2M1_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};
"""
    + _build_e2m1_h2_lut()
    + _E4M3_LUT_HEADER
)

_SRC_GATE_UP_SILU = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & 7u;
    uint row = threadgroup_position_in_grid.y * ROWS + (tid >> 3u);
    if (row >= OUT_I) return;

    uint tidx[NT];
    for (int t = 0; t < NT; ++t) tidx[t] = tok_idx[t];

    float acc_g[NT], acc_u[NT];
    for (int t = 0; t < NT; ++t) { acc_g[t] = 0.0f; acc_u[t] = 0.0f; }

    auto gw = (const device uint2*)(w_gate + (ulong)row * (K >> 3));
    auto uw = (const device uint2*)(w_up   + (ulong)row * (K >> 3));
    auto gs = s_gate + (ulong)row * (K >> 4);
    auto us = s_up   + (ulong)row * (K >> 4);

    uint ng = K >> 4;
    for (uint g = sub_lane; g < ng; g += 8u) {
        uint k = g << 4;
        uint2 gp = gw[g];
        float sg_v = E4M3_LUT[uint(gs[g])];
        float4 w0(E2M1_LUT[gp.x & 15u], E2M1_LUT[(gp.x >> 4) & 15u], E2M1_LUT[(gp.x >> 8) & 15u], E2M1_LUT[(gp.x >> 12) & 15u]);
        float4 w1(E2M1_LUT[(gp.x >> 16) & 15u], E2M1_LUT[(gp.x >> 20) & 15u], E2M1_LUT[(gp.x >> 24) & 15u], E2M1_LUT[(gp.x >> 28) & 15u]);
        float4 w2(E2M1_LUT[gp.y & 15u], E2M1_LUT[(gp.y >> 4) & 15u], E2M1_LUT[(gp.y >> 8) & 15u], E2M1_LUT[(gp.y >> 12) & 15u]);
        float4 w3(E2M1_LUT[(gp.y >> 16) & 15u], E2M1_LUT[(gp.y >> 20) & 15u], E2M1_LUT[(gp.y >> 24) & 15u], E2M1_LUT[(gp.y >> 28) & 15u]);

        uint2 up = uw[g];
        float su_v = E4M3_LUT[uint(us[g])];
        float4 u0(E2M1_LUT[up.x & 15u], E2M1_LUT[(up.x >> 4) & 15u], E2M1_LUT[(up.x >> 8) & 15u], E2M1_LUT[(up.x >> 12) & 15u]);
        float4 u1(E2M1_LUT[(up.x >> 16) & 15u], E2M1_LUT[(up.x >> 20) & 15u], E2M1_LUT[(up.x >> 24) & 15u], E2M1_LUT[(up.x >> 28) & 15u]);
        float4 u2(E2M1_LUT[up.y & 15u], E2M1_LUT[(up.y >> 4) & 15u], E2M1_LUT[(up.y >> 8) & 15u], E2M1_LUT[(up.y >> 12) & 15u]);
        float4 u3(E2M1_LUT[(up.y >> 16) & 15u], E2M1_LUT[(up.y >> 20) & 15u], E2M1_LUT[(up.y >> 24) & 15u], E2M1_LUT[(up.y >> 28) & 15u]);

        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            auto xr = (const device bfloat4*)(x + (ulong)tidx[t] * K + k);
            float4 x0 = float4(xr[0]), x1 = float4(xr[1]), x2 = float4(xr[2]), x3 = float4(xr[3]);
            acc_g[t] = fma(sg_v, dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3), acc_g[t]);
            acc_u[t] = fma(su_v, dot(x0, u0) + dot(x1, u1) + dot(x2, u2) + dot(x3, u3), acc_u[t]);
        }
    }
    float gg = g_gate[0] * (1.0f / 2688.0f);
    float gu = g_up[0] * (1.0f / 2688.0f);
    for (int t = 0; t < NT; ++t) {
        float gv = acc_g[t], uv = acc_u[t];
        gv += simd_shuffle_xor(gv, 1);
        gv += simd_shuffle_xor(gv, 2);
        gv += simd_shuffle_xor(gv, 4);
        uv += simd_shuffle_xor(uv, 1);
        uv += simd_shuffle_xor(uv, 2);
        uv += simd_shuffle_xor(uv, 4);
        if (sub_lane == 0u) {
            float gbf = float(bfloat16_t(gv * gg));
            float ubf = float(bfloat16_t(uv * gu));
            float sv = float(bfloat16_t(gbf / (1.0f + metal::exp(-gbf))));
            out[(ulong)t * OUT_I + row] = bfloat16_t(sv * ubf);
        }
    }
"""

_SRC_DOWN_WEIGHTED = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & 7u;
    uint row = threadgroup_position_in_grid.y * ROWS + (tid >> 3u);
    if (row >= OUT_H) return;

    float acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    auto dw = (const device uint2*)(w_down + (ulong)row * (K >> 3));
    auto ds = s_down + (ulong)row * (K >> 4);
    uint ng = K >> 4;
    for (uint g = sub_lane; g < ng; g += 8u) {
        uint k = g << 4;
        uint2 p = dw[g];
        float sd_v = E4M3_LUT[uint(ds[g])];
        float4 d0(E2M1_LUT[p.x & 15u], E2M1_LUT[(p.x >> 4) & 15u], E2M1_LUT[(p.x >> 8) & 15u], E2M1_LUT[(p.x >> 12) & 15u]);
        float4 d1(E2M1_LUT[(p.x >> 16) & 15u], E2M1_LUT[(p.x >> 20) & 15u], E2M1_LUT[(p.x >> 24) & 15u], E2M1_LUT[(p.x >> 28) & 15u]);
        float4 d2(E2M1_LUT[p.y & 15u], E2M1_LUT[(p.y >> 4) & 15u], E2M1_LUT[(p.y >> 8) & 15u], E2M1_LUT[(p.y >> 12) & 15u]);
        float4 d3(E2M1_LUT[(p.y >> 16) & 15u], E2M1_LUT[(p.y >> 20) & 15u], E2M1_LUT[(p.y >> 24) & 15u], E2M1_LUT[(p.y >> 28) & 15u]);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            auto xr = (const device bfloat4*)(x + (ulong)t * K + k);
            acc[t] = fma(sd_v, dot(float4(xr[0]), d0) + dot(float4(xr[1]), d1)
                          + dot(float4(xr[2]), d2) + dot(float4(xr[3]), d3), acc[t]);
        }
    }
    float gd = g_down[0] * (1.0f / 2688.0f);
    for (int t = 0; t < NT; ++t) {
        float v = acc[t];
        v += simd_shuffle_xor(v, 1);
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 4);
        if (sub_lane == 0u) out[(ulong)t * OUT_H + row] = float(bfloat16_t(v * gd)) * rw[t];
    }
"""

_SRC_LINEAR_F32 = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & (LANES - 1u);
    uint row = threadgroup_position_in_grid.y * ROWS + (tid / LANES);
    uint N = (uint)x_shape[0];
    uint t0 = threadgroup_position_in_grid.z * BT;
    if (row >= O || t0 >= N) return;

    float acc[BT];
    #pragma unroll
    for (uint ti = 0; ti < BT; ++ti) acc[ti] = 0.0f;

    float gl = g_scale[0];
    auto rw = (const device uint2*)(w + (ulong)row * (K >> 3));
    auto rs = s + (ulong)row * (K >> 4);
    uint ng = K >> 4;
    for (uint g = sub_lane; g < ng; g += LANES) {
        uint k = g << 4;
        uint2 p = rw[g];
        float mult = E4M3_LUT[uint(rs[g])] * gl;
        float4 w0(float(bfloat16_t(E2M1_LUT[p.x & 15u] * mult)),
                  float(bfloat16_t(E2M1_LUT[(p.x >> 4) & 15u] * mult)),
                  float(bfloat16_t(E2M1_LUT[(p.x >> 8) & 15u] * mult)),
                  float(bfloat16_t(E2M1_LUT[(p.x >> 12) & 15u] * mult)));
        float4 w1(float(bfloat16_t(E2M1_LUT[(p.x >> 16) & 15u] * mult)),
                  float(bfloat16_t(E2M1_LUT[(p.x >> 20) & 15u] * mult)),
                  float(bfloat16_t(E2M1_LUT[(p.x >> 24) & 15u] * mult)),
                  float(bfloat16_t(E2M1_LUT[(p.x >> 28) & 15u] * mult)));
        float4 w2(float(bfloat16_t(E2M1_LUT[p.y & 15u] * mult)),
                  float(bfloat16_t(E2M1_LUT[(p.y >> 4) & 15u] * mult)),
                  float(bfloat16_t(E2M1_LUT[(p.y >> 8) & 15u] * mult)),
                  float(bfloat16_t(E2M1_LUT[(p.y >> 12) & 15u] * mult)));
        float4 w3(float(bfloat16_t(E2M1_LUT[(p.y >> 16) & 15u] * mult)),
                  float(bfloat16_t(E2M1_LUT[(p.y >> 20) & 15u] * mult)),
                  float(bfloat16_t(E2M1_LUT[(p.y >> 24) & 15u] * mult)),
                  float(bfloat16_t(E2M1_LUT[(p.y >> 28) & 15u] * mult)));
        #pragma unroll
        for (uint ti = 0; ti < BT; ++ti) {
            uint t = t0 + ti;
            if (t < N) {
                auto xr = (const device float4*)(x + (ulong)t * K + k);
                acc[ti] += dot(xr[0], w0) + dot(xr[1], w1) + dot(xr[2], w2) + dot(xr[3], w3);
            }
        }
    }
    #pragma unroll
    for (uint ti = 0; ti < BT; ++ti) {
        uint t = t0 + ti;
        float v = acc[ti];
        if (LANES >= 2u)  v += simd_shuffle_xor(v, 1);
        if (LANES >= 4u)  v += simd_shuffle_xor(v, 2);
        if (LANES >= 8u)  v += simd_shuffle_xor(v, 4);
        if (LANES >= 16u) v += simd_shuffle_xor(v, 8);
        if (sub_lane == 0u && t < N) out[(ulong)t * O + row] = v;
    }
"""

_k_gu: Any = None
_k_dn: Any = None
_k_gu_x5: Any = None
_k_dn_x5: Any = None
_k_gu_var: Any = None
_k_dn_var: Any = None
_k_gu_blob_m1: Any = None
_k_dn_blob_m1: Any = None
_k_gu_blob_var4: Any = None
_k_dn_blob_var4: Any = None
_k_dn_blob_var4_4r_tgx: Any = None
_k_gu_blob_var: Any = None
_k_dn_blob_var: Any = None
_k_lin: Any = None
_k_gather_sum: Any = None
_k_gather_sum_hc: Any = None

_SRC_MOE_GATHER_SUM_BF16 = r"""
    uint h = thread_position_in_grid.x;
    uint t = thread_position_in_grid.y;
    if (h >= uint(H)) return;
    uint base = t * 10u;
    float acc = 0.0f;
    #pragma unroll
    for (uint r = 0u; r < 10u; ++r) {
        uint pk = br_packed[base + r];
        uint bi = pk >> 16;
        ulong off = (ulong)(pk & 0xFFFFu) * uint(H) + h;
        const device float* src = (bi == 0u) ? c0 : ((bi == 1u) ? c1 : ((bi == 2u) ? c2 : c3));
        acc += src[off];
    }
    out[(ulong)t * uint(H) + h] = bfloat16_t(acc);
"""

_SRC_MOE_GATHER_SUM_HC_COMBINE = r"""
    uint col = thread_position_in_grid.x;
    uint tok = thread_position_in_grid.y;
    if (col >= uint(H)) return;
    uint base = tok * 10u;
    float acc = 0.0f;
    #pragma unroll
    for (uint r = 0u; r < 10u; ++r) {
        uint pk = br_packed[base + r];
        uint bi = pk >> 16;
        ulong off = (ulong)(pk & 0xFFFFu) * uint(H) + col;
        const device float* src = (bi == 0u) ? c0 : ((bi == 1u) ? c1 : ((bi == 2u) ? c2 : c3));
        acc += src[off];
    }
    float routed_bf = float(bfloat16_t(acc));
    float moe_bf = float(bfloat16_t(routed_bf + float(shared[(ulong)tok * uint(H) + col])));
    ulong sbase = (ulong)tok * (uint(STREAMS) * uint(H)) + col;
    ulong ibase = (ulong)tok * uint(STREAMS);
    #pragma unroll
    for (uint s = 0u; s < uint(STREAMS); ++s) {
        float sv = float(stream[sbase + (ulong)s * uint(H)]);
        float cv = float(coef[ibase + s]);
        out[sbase + (ulong)s * uint(H)] = bfloat16_t(sv + moe_bf * cv);
    }
"""

MULTI_EXP = 5  # 非 blob フォールバック時の 1 カーネル並列 expert 数上限

_BLOB_SELECT_SRC = (
    "    const device uchar* blob = b0;\n"
    + "    switch (e) {\n"
    + "".join(f"        case {i}u: blob = b{i}; break;\n" for i in range(BLOB_MULTI_EXP))
    + "        default: blob = b0; break;\n"
    + "    }\n"
)

# 1-blob-per-expert 並列カーネル（1..24 expert・m=1 専用・LowReg LUT・128B キャッシュライン整合対応）
_SRC_GATE_UP_SILU_BLOB_M1 = (
    r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & (LANES - 1u);
    uint row = threadgroup_position_in_grid.y * ROWS + (tid / LANES);
    if (row >= OUT_I) return;
    uint e = threadgroup_position_in_grid.z;
"""
    + _BLOB_SELECT_SRC
    + r"""
    const device uint* w_g = (const device uint*)(blob + (ulong)OFF_WG);
    const device uchar* s_g = blob + (ulong)OFF_SG;
    const device uint* w_u = (const device uint*)(blob + (ulong)OFF_WU);
    const device uchar* s_u = blob + (ulong)OFF_SU;
    float gg_raw = *(const device float*)(blob + (ulong)OFF_GG);
    float gu_raw = *(const device float*)(blob + (ulong)OFF_GU);

    uint tidx = tok_idx[e];
    auto xbase = (const device bfloat4*)(x + (ulong)tidx * K);
    auto gw = (const device uint2*)(w_g + (ulong)row * (K >> 3));
    const device uint* uw = w_u + (ulong)row * (K >> 3);
    auto gs = s_g + (ulong)row * (K >> 4);
    auto us = s_u + (ulong)row * (K >> 4);

    float acc_g = 0.0f, acc_u = 0.0f;
    uint ng = K >> 4;
    for (uint g = sub_lane; g < ng; g += LANES) {
        uint2 gp = gw[g];
        uint ux = uw[g << 1], uy = uw[(g << 1) + 1u];
        float sg_v = E4M3_LUT[uint(gs[g])];
        float su_v = E4M3_LUT[uint(us[g])];
        auto xr = xbase + (g << 2);
        float4 xv = float4(xr[0]);
        float dg = dot(xv, e2m1_lut4_lo(gp.x));
        float du = dot(xv, e2m1_lut4_lo(ux));
        xv = float4(xr[1]);
        dg += dot(xv, e2m1_lut4_hi(gp.x));
        du += dot(xv, e2m1_lut4_hi(ux));
        xv = float4(xr[2]);
        dg += dot(xv, e2m1_lut4_lo(gp.y));
        du += dot(xv, e2m1_lut4_lo(uy));
        xv = float4(xr[3]);
        dg += dot(xv, e2m1_lut4_hi(gp.y));
        du += dot(xv, e2m1_lut4_hi(uy));
        acc_g = fma(sg_v, dg, acc_g);
        acc_u = fma(su_v, du, acc_u);
    }
    if (LANES >= 2u)  { acc_g += simd_shuffle_xor(acc_g, 1);  acc_u += simd_shuffle_xor(acc_u, 1); }
    if (LANES >= 4u)  { acc_g += simd_shuffle_xor(acc_g, 2);  acc_u += simd_shuffle_xor(acc_u, 2); }
    if (LANES >= 8u)  { acc_g += simd_shuffle_xor(acc_g, 4);  acc_u += simd_shuffle_xor(acc_u, 4); }
    if (LANES >= 16u) { acc_g += simd_shuffle_xor(acc_g, 8);  acc_u += simd_shuffle_xor(acc_u, 8); }
    if (LANES >= 32u) { acc_g += simd_shuffle_xor(acc_g, 16); acc_u += simd_shuffle_xor(acc_u, 16); }
    if (sub_lane == 0u) {
        float gg = (G_RAW != 0) ? gg_raw : (gg_raw * (1.0f / 2688.0f));
        float gu = (G_RAW != 0) ? gu_raw : (gu_raw * (1.0f / 2688.0f));
        float gbf = float(bfloat16_t(acc_g * gg));
        float ubf = float(bfloat16_t(acc_u * gu));
        float sv = float(bfloat16_t(gbf / (1.0f + metal::exp(-gbf))));
        out[(ulong)e * OUT_I + row] = bfloat16_t(sv * ubf);
    }
"""
)

_SRC_DOWN_WEIGHTED_BLOB_M1 = (
    r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & (LANES - 1u);
    uint row = threadgroup_position_in_grid.y * ROWS + (tid / LANES);
    if (row >= OUT_H) return;
    uint e = threadgroup_position_in_grid.z;
"""
    + _BLOB_SELECT_SRC
    + r"""
    const device uint* w_d = (const device uint*)(blob + (ulong)OFF_WD);
    const device uchar* s_d = blob + (ulong)OFF_SD;
    float gd_raw = *(const device float*)(blob + (ulong)OFF_GD);

    auto xbase = (const device bfloat4*)(x + (ulong)e * K);
    auto dw = (const device uint2*)(w_d + (ulong)row * (K >> 3));
    auto ds = s_d + (ulong)row * (K >> 4);

    float acc = 0.0f;
    uint ng = K >> 4;
    for (uint g = sub_lane; g < ng; g += LANES) {
        uint2 dp = dw[g];
        float s_v = E4M3_LUT[uint(ds[g])];
        auto xr = xbase + (g << 2);
        float d = dot(float4(xr[0]), e2m1_lut4_lo(dp.x))
                + dot(float4(xr[1]), e2m1_lut4_hi(dp.x))
                + dot(float4(xr[2]), e2m1_lut4_lo(dp.y))
                + dot(float4(xr[3]), e2m1_lut4_hi(dp.y));
        acc = fma(s_v, d, acc);
    }
    if (LANES >= 2u)  acc += simd_shuffle_xor(acc, 1);
    if (LANES >= 4u)  acc += simd_shuffle_xor(acc, 2);
    if (LANES >= 8u)  acc += simd_shuffle_xor(acc, 4);
    if (LANES >= 16u) acc += simd_shuffle_xor(acc, 8);
    if (LANES >= 32u) acc += simd_shuffle_xor(acc, 16);
    if (sub_lane == 0u) {
        float gd = (G_RAW != 0) ? gd_raw : (gd_raw * (1.0f / 2688.0f));
        out[(ulong)e * OUT_H + row] = float(bfloat16_t(acc * gd)) * rw[e];
    }
"""
)

# 1-blob-per-expert 可変 m (1..4) スカラーレジスタ展開カーネル（動的添字によるスタック退避を完全排除）
_SRC_GATE_UP_SILU_BLOB_VAR4 = (
    r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & (LANES - 1u);
    uint row = threadgroup_position_in_grid.y * ROWS + (tid / LANES);
    if (row >= OUT_I) return;
    uint e = threadgroup_position_in_grid.z;
"""
    + _BLOB_SELECT_SRC
    + r"""
    const device uint* w_g = (const device uint*)(blob + (ulong)OFF_WG);
    const device uchar* s_g = blob + (ulong)OFF_SG;
    const device uint* w_u = (const device uint*)(blob + (ulong)OFF_WU);
    const device uchar* s_u = blob + (ulong)OFF_SU;
    float gg_raw = *(const device float*)(blob + (ulong)OFF_GG);
    float gu_raw = *(const device float*)(blob + (ulong)OFF_GU);

    uint data_off = meta[0];
    uint o0 = meta[1u + e];
    uint m = meta[2u + e] - o0;
    uint t0 = meta[data_off + o0];
    uint t1 = (MAX_M >= 2 && m > 1u) ? meta[data_off + o0 + 1u] : t0;
    uint t2 = (MAX_M >= 3 && m > 2u) ? meta[data_off + o0 + 2u] : t0;
    uint t3 = (MAX_M >= 4 && m > 3u) ? meta[data_off + o0 + 3u] : t0;

    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;

    auto gw = (const device uint2*)(w_g + (ulong)row * (K >> 3));
    const device uint* uw = w_u + (ulong)row * (K >> 3);
    auto gs = s_g + (ulong)row * (K >> 4);
    auto us = s_u + (ulong)row * (K >> 4);

    auto xb0 = (const device bfloat4*)(x + (ulong)t0 * K);
    auto xb1 = (const device bfloat4*)(x + (ulong)t1 * K);
    auto xb2 = (const device bfloat4*)(x + (ulong)t2 * K);
    auto xb3 = (const device bfloat4*)(x + (ulong)t3 * K);

    uint ng = K >> 4;
    for (uint g = sub_lane; g < ng; g += LANES) {
        uint2 gp = gw[g];
        uint ux = uw[g << 1], uy = uw[(g << 1) + 1u];
        float sg_v = E4M3_LUT[uint(gs[g])];
        float su_v = E4M3_LUT[uint(us[g])];
        uint k4 = g << 2;
        float4 g0 = e2m1_lut4_lo(gp.x), g1 = e2m1_lut4_hi(gp.x);
        float4 g2 = e2m1_lut4_lo(gp.y), g3 = e2m1_lut4_hi(gp.y);
        float4 u0 = e2m1_lut4_lo(ux), u1 = e2m1_lut4_hi(ux);
        float4 u2 = e2m1_lut4_lo(uy), u3 = e2m1_lut4_hi(uy);
        {
            float4 xv = float4(xb0[k4]); float dg = dot(xv, g0), du = dot(xv, u0);
            xv = float4(xb0[k4 + 1u]); dg += dot(xv, g1); du += dot(xv, u1);
            xv = float4(xb0[k4 + 2u]); dg += dot(xv, g2); du += dot(xv, u2);
            xv = float4(xb0[k4 + 3u]); dg += dot(xv, g3); du += dot(xv, u3);
            ag0 = fma(sg_v, dg, ag0); au0 = fma(su_v, du, au0);
        }
        if (MAX_M >= 2 && m > 1u) {
            float4 xv = float4(xb1[k4]); float dg = dot(xv, g0), du = dot(xv, u0);
            xv = float4(xb1[k4 + 1u]); dg += dot(xv, g1); du += dot(xv, u1);
            xv = float4(xb1[k4 + 2u]); dg += dot(xv, g2); du += dot(xv, u2);
            xv = float4(xb1[k4 + 3u]); dg += dot(xv, g3); du += dot(xv, u3);
            ag1 = fma(sg_v, dg, ag1); au1 = fma(su_v, du, au1);
        }
        if (MAX_M >= 3 && m > 2u) {
            float4 xv = float4(xb2[k4]); float dg = dot(xv, g0), du = dot(xv, u0);
            xv = float4(xb2[k4 + 1u]); dg += dot(xv, g1); du += dot(xv, u1);
            xv = float4(xb2[k4 + 2u]); dg += dot(xv, g2); du += dot(xv, u2);
            xv = float4(xb2[k4 + 3u]); dg += dot(xv, g3); du += dot(xv, u3);
            ag2 = fma(sg_v, dg, ag2); au2 = fma(su_v, du, au2);
        }
        if (MAX_M >= 4 && m > 3u) {
            float4 xv = float4(xb3[k4]); float dg = dot(xv, g0), du = dot(xv, u0);
            xv = float4(xb3[k4 + 1u]); dg += dot(xv, g1); du += dot(xv, u1);
            xv = float4(xb3[k4 + 2u]); dg += dot(xv, g2); du += dot(xv, u2);
            xv = float4(xb3[k4 + 3u]); dg += dot(xv, g3); du += dot(xv, u3);
            ag3 = fma(sg_v, dg, ag3); au3 = fma(su_v, du, au3);
        }
    }
    float gg = (G_RAW != 0) ? gg_raw : (gg_raw * (1.0f / 2688.0f));
    float gu = (G_RAW != 0) ? gu_raw : (gu_raw * (1.0f / 2688.0f));
    #define VT_RED_GU(ag, au, idx) \
        if (LANES >= 2u)  { ag += simd_shuffle_xor(ag, 1);  au += simd_shuffle_xor(au, 1); } \
        if (LANES >= 4u)  { ag += simd_shuffle_xor(ag, 2);  au += simd_shuffle_xor(au, 2); } \
        if (LANES >= 8u)  { ag += simd_shuffle_xor(ag, 4);  au += simd_shuffle_xor(au, 4); } \
        if (LANES >= 16u) { ag += simd_shuffle_xor(ag, 8);  au += simd_shuffle_xor(au, 8); } \
        if (LANES >= 32u) { ag += simd_shuffle_xor(ag, 16); au += simd_shuffle_xor(au, 16); } \
        if (sub_lane == 0u) { \
            float gbf = float(bfloat16_t(ag * gg)); \
            float ubf = float(bfloat16_t(au * gu)); \
            float sv = float(bfloat16_t(gbf / (1.0f + metal::exp(-gbf)))); \
            out[(ulong)(o0 + idx) * OUT_I + row] = bfloat16_t(sv * ubf); \
        }
    VT_RED_GU(ag0, au0, 0u)
    if (MAX_M >= 2 && m > 1u) { VT_RED_GU(ag1, au1, 1u) }
    if (MAX_M >= 3 && m > 2u) { VT_RED_GU(ag2, au2, 2u) }
    if (MAX_M >= 4 && m > 3u) { VT_RED_GU(ag3, au3, 3u) }
    #undef VT_RED_GU
"""
)

_SRC_DOWN_WEIGHTED_BLOB_VAR4 = (
    r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & (LANES - 1u);
    uint row = threadgroup_position_in_grid.y * ROWS + (tid / LANES);
    if (row >= OUT_H) return;
    uint e = threadgroup_position_in_grid.z;
"""
    + _BLOB_SELECT_SRC
    + r"""
    const device uint* w_d = (const device uint*)(blob + (ulong)OFF_WD);
    const device uchar* s_d = blob + (ulong)OFF_SD;
    float gd_raw = *(const device float*)(blob + (ulong)OFF_GD);

    uint data_off = meta[0];
    uint o0 = meta[1u + e];
    uint m = meta[2u + e] - o0;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    auto dw = (const device uint2*)(w_d + (ulong)row * (K >> 3));
    auto ds = s_d + (ulong)row * (K >> 4);
    auto xb0 = (const device bfloat4*)(x + (ulong)o0 * K);
    auto xb1 = (const device bfloat4*)(x + (ulong)(o0 + 1u) * K);
    auto xb2 = (const device bfloat4*)(x + (ulong)(o0 + 2u) * K);
    auto xb3 = (const device bfloat4*)(x + (ulong)(o0 + 3u) * K);

    uint ng = K >> 4;
    for (uint g = sub_lane; g < ng; g += LANES) {
        uint2 dp = dw[g];
        float s_v = E4M3_LUT[uint(ds[g])];
        uint k4 = g << 2;
        float4 w0 = e2m1_lut4_lo(dp.x), w1 = e2m1_lut4_hi(dp.x);
        float4 w2 = e2m1_lut4_lo(dp.y), w3 = e2m1_lut4_hi(dp.y);
        a0 = fma(s_v, dot(float4(xb0[k4]), w0) + dot(float4(xb0[k4 + 1u]), w1)
                    + dot(float4(xb0[k4 + 2u]), w2) + dot(float4(xb0[k4 + 3u]), w3), a0);
        if (MAX_M >= 2 && m > 1u) {
            a1 = fma(s_v, dot(float4(xb1[k4]), w0) + dot(float4(xb1[k4 + 1u]), w1)
                        + dot(float4(xb1[k4 + 2u]), w2) + dot(float4(xb1[k4 + 3u]), w3), a1);
        }
        if (MAX_M >= 3 && m > 2u) {
            a2 = fma(s_v, dot(float4(xb2[k4]), w0) + dot(float4(xb2[k4 + 1u]), w1)
                        + dot(float4(xb2[k4 + 2u]), w2) + dot(float4(xb2[k4 + 3u]), w3), a2);
        }
        if (MAX_M >= 4 && m > 3u) {
            a3 = fma(s_v, dot(float4(xb3[k4]), w0) + dot(float4(xb3[k4 + 1u]), w1)
                        + dot(float4(xb3[k4 + 2u]), w2) + dot(float4(xb3[k4 + 3u]), w3), a3);
        }
    }
    float gd = (G_RAW != 0) ? gd_raw : (gd_raw * (1.0f / 2688.0f));
    #define VT_RED_DN(ac, idx) \
        if (LANES >= 2u)  ac += simd_shuffle_xor(ac, 1); \
        if (LANES >= 4u)  ac += simd_shuffle_xor(ac, 2); \
        if (LANES >= 8u)  ac += simd_shuffle_xor(ac, 4); \
        if (LANES >= 16u) ac += simd_shuffle_xor(ac, 8); \
        if (LANES >= 32u) ac += simd_shuffle_xor(ac, 16); \
        if (sub_lane == 0u) out[(ulong)(o0 + idx) * OUT_H + row] = float(bfloat16_t(ac * gd)) * as_type<float>(meta[data_off + o0 + idx]);
    VT_RED_DN(a0, 0u)
    if (MAX_M >= 2 && m > 1u) { VT_RED_DN(a1, 1u) }
    if (MAX_M >= 3 && m > 2u) { VT_RED_DN(a2, 2u) }
    if (MAX_M >= 4 && m > 3u) { VT_RED_DN(a3, 3u) }
    #undef VT_RED_DN
"""
)

# 4 行/スレッド + threadgroup 共有 x（K<=1024・OUT_H%4==0 向け: x の DRAM 再読込ゼロ + float4 結合書出し、bit 完全一致）
_SRC_DOWN_WEIGHTED_BLOB_VAR4_4R_TGX = (
    r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & (LANES - 1u);
    uint row0 = (threadgroup_position_in_grid.y * ROWS + (tid / LANES)) * 4u;
    uint e = threadgroup_position_in_grid.z;
    uint data_off = meta[0];
    uint o0 = meta[1u + e];
    uint m = meta[2u + e] - o0;
    threadgroup bfloat4 xs[MAX_M][K >> 2];
    uint k4_tot = uint(K) >> 2;
    for (uint t = 0u; t < m; ++t) {
        auto xb = (const device bfloat4*)(x + (ulong)(o0 + t) * K);
        for (uint idx = tid; idx < k4_tot; idx += 128u) xs[t][idx] = xb[idx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row0 >= OUT_H) return;
"""
    + _BLOB_SELECT_SRC
    + r"""
    const device uint* w_d = (const device uint*)(blob + (ulong)OFF_WD);
    const device uchar* s_d = blob + (ulong)OFF_SD;
    float gd_raw = *(const device float*)(blob + (ulong)OFF_GD);
    uint sw = K >> 3, ss = K >> 4;
    auto dw0 = (const device uint2*)(w_d + (ulong)(row0 + 0u) * sw);
    auto dw1 = (const device uint2*)(w_d + (ulong)(row0 + 1u) * sw);
    auto dw2 = (const device uint2*)(w_d + (ulong)(row0 + 2u) * sw);
    auto dw3 = (const device uint2*)(w_d + (ulong)(row0 + 3u) * sw);
    auto ds0 = s_d + (ulong)(row0 + 0u) * ss;
    auto ds1 = s_d + (ulong)(row0 + 1u) * ss;
    auto ds2 = s_d + (ulong)(row0 + 2u) * ss;
    auto ds3 = s_d + (ulong)(row0 + 3u) * ss;
    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    for (uint g = sub_lane; g < ss; g += LANES) {
        uint k4 = g << 2;
        uint2 p0 = dw0[g]; float s0 = E4M3_LUT[uint(ds0[g])];
        uint2 p1 = dw1[g]; float s1 = E4M3_LUT[uint(ds1[g])];
        uint2 p2 = dw2[g]; float s2 = E4M3_LUT[uint(ds2[g])];
        uint2 p3 = dw3[g]; float s3 = E4M3_LUT[uint(ds3[g])];
        float4 x0 = float4(xs[0][k4]), x1 = float4(xs[0][k4 + 1u]), x2 = float4(xs[0][k4 + 2u]), x3 = float4(xs[0][k4 + 3u]);
        {
            float4 w0 = e2m1_lut4_lo(p0.x), w1 = e2m1_lut4_hi(p0.x), w2 = e2m1_lut4_lo(p0.y), w3 = e2m1_lut4_hi(p0.y);
            a0.x = fma(s0, dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3), a0.x);
            if (MAX_M >= 2 && m > 1u) a1.x = fma(s0, dot(float4(xs[1][k4]), w0) + dot(float4(xs[1][k4 + 1u]), w1) + dot(float4(xs[1][k4 + 2u]), w2) + dot(float4(xs[1][k4 + 3u]), w3), a1.x);
            if (MAX_M >= 3 && m > 2u) a2.x = fma(s0, dot(float4(xs[2][k4]), w0) + dot(float4(xs[2][k4 + 1u]), w1) + dot(float4(xs[2][k4 + 2u]), w2) + dot(float4(xs[2][k4 + 3u]), w3), a2.x);
            if (MAX_M >= 4 && m > 3u) a3.x = fma(s0, dot(float4(xs[3][k4]), w0) + dot(float4(xs[3][k4 + 1u]), w1) + dot(float4(xs[3][k4 + 2u]), w2) + dot(float4(xs[3][k4 + 3u]), w3), a3.x);
        }
        {
            float4 w0 = e2m1_lut4_lo(p1.x), w1 = e2m1_lut4_hi(p1.x), w2 = e2m1_lut4_lo(p1.y), w3 = e2m1_lut4_hi(p1.y);
            a0.y = fma(s1, dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3), a0.y);
            if (MAX_M >= 2 && m > 1u) a1.y = fma(s1, dot(float4(xs[1][k4]), w0) + dot(float4(xs[1][k4 + 1u]), w1) + dot(float4(xs[1][k4 + 2u]), w2) + dot(float4(xs[1][k4 + 3u]), w3), a1.y);
            if (MAX_M >= 3 && m > 2u) a2.y = fma(s1, dot(float4(xs[2][k4]), w0) + dot(float4(xs[2][k4 + 1u]), w1) + dot(float4(xs[2][k4 + 2u]), w2) + dot(float4(xs[2][k4 + 3u]), w3), a2.y);
            if (MAX_M >= 4 && m > 3u) a3.y = fma(s1, dot(float4(xs[3][k4]), w0) + dot(float4(xs[3][k4 + 1u]), w1) + dot(float4(xs[3][k4 + 2u]), w2) + dot(float4(xs[3][k4 + 3u]), w3), a3.y);
        }
        {
            float4 w0 = e2m1_lut4_lo(p2.x), w1 = e2m1_lut4_hi(p2.x), w2 = e2m1_lut4_lo(p2.y), w3 = e2m1_lut4_hi(p2.y);
            a0.z = fma(s2, dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3), a0.z);
            if (MAX_M >= 2 && m > 1u) a1.z = fma(s2, dot(float4(xs[1][k4]), w0) + dot(float4(xs[1][k4 + 1u]), w1) + dot(float4(xs[1][k4 + 2u]), w2) + dot(float4(xs[1][k4 + 3u]), w3), a1.z);
            if (MAX_M >= 3 && m > 2u) a2.z = fma(s2, dot(float4(xs[2][k4]), w0) + dot(float4(xs[2][k4 + 1u]), w1) + dot(float4(xs[2][k4 + 2u]), w2) + dot(float4(xs[2][k4 + 3u]), w3), a2.z);
            if (MAX_M >= 4 && m > 3u) a3.z = fma(s2, dot(float4(xs[3][k4]), w0) + dot(float4(xs[3][k4 + 1u]), w1) + dot(float4(xs[3][k4 + 2u]), w2) + dot(float4(xs[3][k4 + 3u]), w3), a3.z);
        }
        {
            float4 w0 = e2m1_lut4_lo(p3.x), w1 = e2m1_lut4_hi(p3.x), w2 = e2m1_lut4_lo(p3.y), w3 = e2m1_lut4_hi(p3.y);
            a0.w = fma(s3, dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3), a0.w);
            if (MAX_M >= 2 && m > 1u) a1.w = fma(s3, dot(float4(xs[1][k4]), w0) + dot(float4(xs[1][k4 + 1u]), w1) + dot(float4(xs[1][k4 + 2u]), w2) + dot(float4(xs[1][k4 + 3u]), w3), a1.w);
            if (MAX_M >= 3 && m > 2u) a2.w = fma(s3, dot(float4(xs[2][k4]), w0) + dot(float4(xs[2][k4 + 1u]), w1) + dot(float4(xs[2][k4 + 2u]), w2) + dot(float4(xs[2][k4 + 3u]), w3), a2.w);
            if (MAX_M >= 4 && m > 3u) a3.w = fma(s3, dot(float4(xs[3][k4]), w0) + dot(float4(xs[3][k4 + 1u]), w1) + dot(float4(xs[3][k4 + 2u]), w2) + dot(float4(xs[3][k4 + 3u]), w3), a3.w);
        }
    }
    float gd = (G_RAW != 0) ? gd_raw : (gd_raw * (1.0f / 2688.0f));
    #define VT_ST4_DN(a, idx) \
        if (LANES >= 2u)  a += simd_shuffle_xor(a, 1); \
        if (LANES >= 4u)  a += simd_shuffle_xor(a, 2); \
        if (LANES >= 8u)  a += simd_shuffle_xor(a, 4); \
        if (LANES >= 16u) a += simd_shuffle_xor(a, 8); \
        if (sub_lane == 0u) { \
            float rwt = as_type<float>(meta[data_off + o0 + idx]); \
            *(device float4*)(out + (ulong)(o0 + idx) * OUT_H + row0) = float4( \
                float(bfloat16_t(a.x * gd)) * rwt, float(bfloat16_t(a.y * gd)) * rwt, \
                float(bfloat16_t(a.z * gd)) * rwt, float(bfloat16_t(a.w * gd)) * rwt); \
        }
    VT_ST4_DN(a0, 0u)
    if (MAX_M >= 2 && m > 1u) { VT_ST4_DN(a1, 1u) }
    if (MAX_M >= 3 && m > 2u) { VT_ST4_DN(a2, 2u) }
    if (MAX_M >= 4 && m > 3u) { VT_ST4_DN(a3, 3u) }
    #undef VT_ST4_DN
"""
)

# 1-blob-per-expert 可変 m 並列カーネル（1..24 expert・1..MAX_TOKENS token）
_SRC_GATE_UP_SILU_BLOB_VAR = (
    r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & (LANES - 1u);
    uint row = threadgroup_position_in_grid.y * ROWS + (tid / LANES);
    if (row >= OUT_I) return;
    uint e = threadgroup_position_in_grid.z;
"""
    + _BLOB_SELECT_SRC
    + r"""
    const device uint* w_g = (const device uint*)(blob + (ulong)OFF_WG);
    const device uchar* s_g = blob + (ulong)OFF_SG;
    const device uint* w_u = (const device uint*)(blob + (ulong)OFF_WU);
    const device uchar* s_u = blob + (ulong)OFF_SU;
    float gg_raw = *(const device float*)(blob + (ulong)OFF_GG);
    float gu_raw = *(const device float*)(blob + (ulong)OFF_GU);

    uint data_off = meta[0];
    uint o0 = meta[1u + e];
    uint m = meta[2u + e] - o0;
    uint tidx[MAX_M];
    float acc_g[MAX_M], acc_u[MAX_M];
    for (uint t = 0u; t < m; ++t) { tidx[t] = meta[data_off + o0 + t]; acc_g[t] = 0.0f; acc_u[t] = 0.0f; }

    auto gw = (const device uint2*)(w_g + (ulong)row * (K >> 3));
    const device uint* uw = w_u + (ulong)row * (K >> 3);
    auto gs = s_g + (ulong)row * (K >> 4);
    auto us = s_u + (ulong)row * (K >> 4);

    uint ng = K >> 4;
    for (uint g = sub_lane; g < ng; g += LANES) {
        uint k = g << 4;
        uint2 gp = gw[g];
        uint ux = uw[g << 1], uy = uw[(g << 1) + 1u];
        float sg_v = E4M3_LUT[uint(gs[g])];
        float su_v = E4M3_LUT[uint(us[g])];
        float4 g0 = e2m1_lut4_lo(gp.x), g1 = e2m1_lut4_hi(gp.x);
        float4 g2 = e2m1_lut4_lo(gp.y), g3 = e2m1_lut4_hi(gp.y);
        float4 u0 = e2m1_lut4_lo(ux), u1 = e2m1_lut4_hi(ux);
        float4 u2 = e2m1_lut4_lo(uy), u3 = e2m1_lut4_hi(uy);
        for (uint t = 0u; t < m; ++t) {
            auto xr = (const device bfloat4*)(x + (ulong)tidx[t] * K + k);
            float4 x0 = float4(xr[0]), x1 = float4(xr[1]), x2 = float4(xr[2]), x3 = float4(xr[3]);
            acc_g[t] = fma(sg_v, dot(x0, g0) + dot(x1, g1) + dot(x2, g2) + dot(x3, g3), acc_g[t]);
            acc_u[t] = fma(su_v, dot(x0, u0) + dot(x1, u1) + dot(x2, u2) + dot(x3, u3), acc_u[t]);
        }
    }
    float gg = (G_RAW != 0) ? gg_raw : (gg_raw * (1.0f / 2688.0f));
    float gu = (G_RAW != 0) ? gu_raw : (gu_raw * (1.0f / 2688.0f));
    for (uint t = 0u; t < m; ++t) {
        float gv_v = acc_g[t], uv_v = acc_u[t];
        if (LANES >= 2u)  { gv_v += simd_shuffle_xor(gv_v, 1);  uv_v += simd_shuffle_xor(uv_v, 1); }
        if (LANES >= 4u)  { gv_v += simd_shuffle_xor(gv_v, 2);  uv_v += simd_shuffle_xor(uv_v, 2); }
        if (LANES >= 8u)  { gv_v += simd_shuffle_xor(gv_v, 4);  uv_v += simd_shuffle_xor(uv_v, 4); }
        if (LANES >= 16u) { gv_v += simd_shuffle_xor(gv_v, 8);  uv_v += simd_shuffle_xor(uv_v, 8); }
        if (LANES >= 32u) { gv_v += simd_shuffle_xor(gv_v, 16); uv_v += simd_shuffle_xor(uv_v, 16); }
        if (sub_lane == 0u) {
            float gbf = float(bfloat16_t(gv_v * gg));
            float ubf = float(bfloat16_t(uv_v * gu));
            float sv = float(bfloat16_t(gbf / (1.0f + metal::exp(-gbf))));
            out[(ulong)(o0 + t) * OUT_I + row] = bfloat16_t(sv * ubf);
        }
    }
"""
)

_SRC_DOWN_WEIGHTED_BLOB_VAR = (
    r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & (LANES - 1u);
    uint row = threadgroup_position_in_grid.y * ROWS + (tid / LANES);
    if (row >= OUT_H) return;
    uint e = threadgroup_position_in_grid.z;
"""
    + _BLOB_SELECT_SRC
    + r"""
    const device uint* w_d = (const device uint*)(blob + (ulong)OFF_WD);
    const device uchar* s_d = blob + (ulong)OFF_SD;
    float gd_raw = *(const device float*)(blob + (ulong)OFF_GD);

    uint data_off = meta[0];
    uint o0 = meta[1u + e];
    uint m = meta[2u + e] - o0;
    float acc[MAX_M];
    for (uint t = 0u; t < m; ++t) acc[t] = 0.0f;

    auto dw = (const device uint2*)(w_d + (ulong)row * (K >> 3));
    auto ds = s_d + (ulong)row * (K >> 4);

    uint ng = K >> 4;
    for (uint g = sub_lane; g < ng; g += LANES) {
        uint k = g << 4;
        uint2 dp = dw[g];
        float s_v = E4M3_LUT[uint(ds[g])];
        float4 w0 = e2m1_lut4_lo(dp.x), w1 = e2m1_lut4_hi(dp.x);
        float4 w2 = e2m1_lut4_lo(dp.y), w3 = e2m1_lut4_hi(dp.y);
        for (uint t = 0u; t < m; ++t) {
            auto xr = (const device bfloat4*)(x + (ulong)(o0 + t) * K + k);
            acc[t] = fma(s_v, dot(float4(xr[0]), w0) + dot(float4(xr[1]), w1)
                            + dot(float4(xr[2]), w2) + dot(float4(xr[3]), w3), acc[t]);
        }
    }
    float gd = (G_RAW != 0) ? gd_raw : (gd_raw * (1.0f / 2688.0f));
    for (uint t = 0u; t < m; ++t) {
        float v = acc[t];
        if (LANES >= 2u)  v += simd_shuffle_xor(v, 1);
        if (LANES >= 4u)  v += simd_shuffle_xor(v, 2);
        if (LANES >= 8u)  v += simd_shuffle_xor(v, 4);
        if (LANES >= 16u) v += simd_shuffle_xor(v, 8);
        if (LANES >= 32u) v += simd_shuffle_xor(v, 16);
        if (sub_lane == 0u) out[(ulong)(o0 + t) * OUT_H + row] = float(bfloat16_t(v * gd)) * as_type<float>(meta[data_off + o0 + t]);
    }
"""
)


def _choose_nvfp4_lanes(k: int) -> int:
    """M1〜M6 共通の 128B キャッシュライン整合 lane 数（K>=1024 は 16 lane×uint2=128B、それ未満は 8 lane）。"""
    return 16 if k >= 1024 else 8


def _bucket_max_m(max_m: int) -> int:
    """Metal PSO コンパイル数を抑えるため MAX_M テンプレート引数を {1, 2, 4, 8, 12} へ丸める。"""
    for cap in (1, 2, 4, 8, MAX_TOKENS):
        if max_m <= cap:
            return cap
    return MAX_TOKENS

# 任意本数（2..5）・可変 m（1..MAX_TOKENS）の並列バッチカーネル（`expert_ffn_weighted` と bit 完全一致）
_SRC_GATE_UP_SILU_VAR = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & 7u;
    uint row = threadgroup_position_in_grid.y * ROWS + (tid >> 3u);
    if (row >= OUT_I) return;
    uint e = threadgroup_position_in_grid.z;

    const device uint* w_g; const device uchar* s_g;
    const device uint* w_u; const device uchar* s_u;
    if (e == 0u)      { w_g = wg0; s_g = sg0; w_u = wu0; s_u = su0; }
    else if (e == 1u) { w_g = wg1; s_g = sg1; w_u = wu1; s_u = su1; }
    else if (e == 2u) { w_g = wg2; s_g = sg2; w_u = wu2; s_u = su2; }
    else if (e == 3u) { w_g = wg3; s_g = sg3; w_u = wu3; s_u = su3; }
    else              { w_g = wg4; s_g = sg4; w_u = wu4; s_u = su4; }

    uint o0 = offsets[e];
    uint m = offsets[e + 1u] - o0;
    uint tidx[MAX_M];
    float acc_g[MAX_M], acc_u[MAX_M];
    for (uint t = 0u; t < m; ++t) { tidx[t] = tok_idx[o0 + t]; acc_g[t] = 0.0f; acc_u[t] = 0.0f; }

    auto gw = (const device uint2*)(w_g + (ulong)row * (K >> 3));
    auto uw = (const device uint2*)(w_u + (ulong)row * (K >> 3));
    auto gs = s_g + (ulong)row * (K >> 4);
    auto us = s_u + (ulong)row * (K >> 4);

    uint ng = K >> 4;
    for (uint g = sub_lane; g < ng; g += 8u) {
        uint k = g << 4;
        uint2 gp = gw[g];
        uint2 up = uw[g];
        float sg_v = E4M3_LUT[uint(gs[g])];
        float su_v = E4M3_LUT[uint(us[g])];
        float4 gw0(E2M1_LUT[gp.x & 15u], E2M1_LUT[(gp.x >> 4) & 15u], E2M1_LUT[(gp.x >> 8) & 15u], E2M1_LUT[(gp.x >> 12) & 15u]);
        float4 gw1(E2M1_LUT[(gp.x >> 16) & 15u], E2M1_LUT[(gp.x >> 20) & 15u], E2M1_LUT[(gp.x >> 24) & 15u], E2M1_LUT[(gp.x >> 28) & 15u]);
        float4 gw2(E2M1_LUT[gp.y & 15u], E2M1_LUT[(gp.y >> 4) & 15u], E2M1_LUT[(gp.y >> 8) & 15u], E2M1_LUT[(gp.y >> 12) & 15u]);
        float4 gw3(E2M1_LUT[(gp.y >> 16) & 15u], E2M1_LUT[(gp.y >> 20) & 15u], E2M1_LUT[(gp.y >> 24) & 15u], E2M1_LUT[(gp.y >> 28) & 15u]);
        float4 uw0(E2M1_LUT[up.x & 15u], E2M1_LUT[(up.x >> 4) & 15u], E2M1_LUT[(up.x >> 8) & 15u], E2M1_LUT[(up.x >> 12) & 15u]);
        float4 uw1(E2M1_LUT[(up.x >> 16) & 15u], E2M1_LUT[(up.x >> 20) & 15u], E2M1_LUT[(up.x >> 24) & 15u], E2M1_LUT[(up.x >> 28) & 15u]);
        float4 uw2(E2M1_LUT[up.y & 15u], E2M1_LUT[(up.y >> 4) & 15u], E2M1_LUT[(up.y >> 8) & 15u], E2M1_LUT[(up.y >> 12) & 15u]);
        float4 uw3(E2M1_LUT[(up.y >> 16) & 15u], E2M1_LUT[(up.y >> 20) & 15u], E2M1_LUT[(up.y >> 24) & 15u], E2M1_LUT[(up.y >> 28) & 15u]);
        for (uint t = 0u; t < m; ++t) {
            auto xr = (const device bfloat4*)(x + (ulong)tidx[t] * K + k);
            float4 x0 = float4(xr[0]), x1 = float4(xr[1]), x2 = float4(xr[2]), x3 = float4(xr[3]);
            acc_g[t] = fma(sg_v, dot(x0, gw0) + dot(x1, gw1) + dot(x2, gw2) + dot(x3, gw3), acc_g[t]);
            acc_u[t] = fma(su_v, dot(x0, uw0) + dot(x1, uw1) + dot(x2, uw2) + dot(x3, uw3), acc_u[t]);
        }
    }
    float gg = g_gu[2u * e] * (1.0f / 2688.0f);
    float gu = g_gu[2u * e + 1u] * (1.0f / 2688.0f);
    for (uint t = 0u; t < m; ++t) {
        float gv = acc_g[t], uv = acc_u[t];
        gv += simd_shuffle_xor(gv, 1); gv += simd_shuffle_xor(gv, 2); gv += simd_shuffle_xor(gv, 4);
        uv += simd_shuffle_xor(uv, 1); uv += simd_shuffle_xor(uv, 2); uv += simd_shuffle_xor(uv, 4);
        if (sub_lane == 0u) {
            float gbf = float(bfloat16_t(gv * gg));
            float ubf = float(bfloat16_t(uv * gu));
            float sv = float(bfloat16_t(gbf / (1.0f + metal::exp(-gbf))));
            out[(ulong)(o0 + t) * OUT_I + row] = bfloat16_t(sv * ubf);
        }
    }
"""

_SRC_DOWN_WEIGHTED_VAR = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & 7u;
    uint row = threadgroup_position_in_grid.y * ROWS + (tid >> 3u);
    if (row >= OUT_H) return;
    uint e = threadgroup_position_in_grid.z;

    const device uint* w_d; const device uchar* s_d;
    if (e == 0u)      { w_d = wd0; s_d = sd0; }
    else if (e == 1u) { w_d = wd1; s_d = sd1; }
    else if (e == 2u) { w_d = wd2; s_d = sd2; }
    else if (e == 3u) { w_d = wd3; s_d = sd3; }
    else              { w_d = wd4; s_d = sd4; }

    uint o0 = offsets[e];
    uint m = offsets[e + 1u] - o0;
    float acc[MAX_M];
    for (uint t = 0u; t < m; ++t) acc[t] = 0.0f;

    auto dw = (const device uint2*)(w_d + (ulong)row * (K >> 3));
    auto ds = s_d + (ulong)row * (K >> 4);

    uint ng = K >> 4;
    for (uint g = sub_lane; g < ng; g += 8u) {
        uint k = g << 4;
        uint2 dp = dw[g];
        float s_v = E4M3_LUT[uint(ds[g])];
        float4 w0(E2M1_LUT[dp.x & 15u], E2M1_LUT[(dp.x >> 4) & 15u], E2M1_LUT[(dp.x >> 8) & 15u], E2M1_LUT[(dp.x >> 12) & 15u]);
        float4 w1(E2M1_LUT[(dp.x >> 16) & 15u], E2M1_LUT[(dp.x >> 20) & 15u], E2M1_LUT[(dp.x >> 24) & 15u], E2M1_LUT[(dp.x >> 28) & 15u]);
        float4 w2(E2M1_LUT[dp.y & 15u], E2M1_LUT[(dp.y >> 4) & 15u], E2M1_LUT[(dp.y >> 8) & 15u], E2M1_LUT[(dp.y >> 12) & 15u]);
        float4 w3(E2M1_LUT[(dp.y >> 16) & 15u], E2M1_LUT[(dp.y >> 20) & 15u], E2M1_LUT[(dp.y >> 24) & 15u], E2M1_LUT[(dp.y >> 28) & 15u]);
        for (uint t = 0u; t < m; ++t) {
            auto xr = (const device bfloat4*)(x + (ulong)(o0 + t) * K + k);
            acc[t] = fma(s_v, dot(float4(xr[0]), w0) + dot(float4(xr[1]), w1) + dot(float4(xr[2]), w2) + dot(float4(xr[3]), w3), acc[t]);
        }
    }
    float gd = g_dn[e] * (1.0f / 2688.0f);
    for (uint t = 0u; t < m; ++t) {
        float v = acc[t];
        v += simd_shuffle_xor(v, 1); v += simd_shuffle_xor(v, 2); v += simd_shuffle_xor(v, 4);
        if (sub_lane == 0u) out[(ulong)(o0 + t) * OUT_H + row] = float(bfloat16_t(v * gd)) * rw[o0 + t];
    }
"""

_SRC_GATE_UP_SILU_X5 = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & 7u;
    uint row = threadgroup_position_in_grid.y * ROWS + (tid >> 3u);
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
    for (uint g = sub_lane; g < ng; g += 8u) {
        uint2 gp = gw[g];
        uint2 up = uw[g];
        float sg_v = E4M3_LUT[uint(gs[g])];
        float su_v = E4M3_LUT[uint(us[g])];
        auto xr = xbase + (g << 2);
        float4 x0 = float4(xr[0]), x1 = float4(xr[1]), x2 = float4(xr[2]), x3 = float4(xr[3]);
        float4 gw0(E2M1_LUT[gp.x & 15u], E2M1_LUT[(gp.x >> 4) & 15u], E2M1_LUT[(gp.x >> 8) & 15u], E2M1_LUT[(gp.x >> 12) & 15u]);
        float4 gw1(E2M1_LUT[(gp.x >> 16) & 15u], E2M1_LUT[(gp.x >> 20) & 15u], E2M1_LUT[(gp.x >> 24) & 15u], E2M1_LUT[(gp.x >> 28) & 15u]);
        float4 gw2(E2M1_LUT[gp.y & 15u], E2M1_LUT[(gp.y >> 4) & 15u], E2M1_LUT[(gp.y >> 8) & 15u], E2M1_LUT[(gp.y >> 12) & 15u]);
        float4 gw3(E2M1_LUT[(gp.y >> 16) & 15u], E2M1_LUT[(gp.y >> 20) & 15u], E2M1_LUT[(gp.y >> 24) & 15u], E2M1_LUT[(gp.y >> 28) & 15u]);
        acc_g = fma(sg_v, dot(x0, gw0) + dot(x1, gw1) + dot(x2, gw2) + dot(x3, gw3), acc_g);
        float4 uw0(E2M1_LUT[up.x & 15u], E2M1_LUT[(up.x >> 4) & 15u], E2M1_LUT[(up.x >> 8) & 15u], E2M1_LUT[(up.x >> 12) & 15u]);
        float4 uw1(E2M1_LUT[(up.x >> 16) & 15u], E2M1_LUT[(up.x >> 20) & 15u], E2M1_LUT[(up.x >> 24) & 15u], E2M1_LUT[(up.x >> 28) & 15u]);
        float4 uw2(E2M1_LUT[up.y & 15u], E2M1_LUT[(up.y >> 4) & 15u], E2M1_LUT[(up.y >> 8) & 15u], E2M1_LUT[(up.y >> 12) & 15u]);
        float4 uw3(E2M1_LUT[(up.y >> 16) & 15u], E2M1_LUT[(up.y >> 20) & 15u], E2M1_LUT[(up.y >> 24) & 15u], E2M1_LUT[(up.y >> 28) & 15u]);
        acc_u = fma(su_v, dot(x0, uw0) + dot(x1, uw1) + dot(x2, uw2) + dot(x3, uw3), acc_u);
    }
    acc_g += simd_shuffle_xor(acc_g, 1); acc_g += simd_shuffle_xor(acc_g, 2); acc_g += simd_shuffle_xor(acc_g, 4);
    acc_u += simd_shuffle_xor(acc_u, 1); acc_u += simd_shuffle_xor(acc_u, 2); acc_u += simd_shuffle_xor(acc_u, 4);
    if (sub_lane == 0u) {
        float gbf = float(bfloat16_t(acc_g * (g_gu[2u * e] * (1.0f / 2688.0f))));
        float ubf = float(bfloat16_t(acc_u * (g_gu[2u * e + 1u] * (1.0f / 2688.0f))));
        float sv = float(bfloat16_t(gbf / (1.0f + metal::exp(-gbf))));
        out[(ulong)e * OUT_I + row] = bfloat16_t(sv * ubf);
    }
"""

_SRC_DOWN_WEIGHTED_X5 = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & 7u;
    uint row = threadgroup_position_in_grid.y * ROWS + (tid >> 3u);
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
    for (uint g = sub_lane; g < ng; g += 8u) {
        uint2 dp = dw[g];
        float s_v = E4M3_LUT[uint(ds[g])];
        auto xr = xbase + (g << 2);
        float4 w0(E2M1_LUT[dp.x & 15u], E2M1_LUT[(dp.x >> 4) & 15u], E2M1_LUT[(dp.x >> 8) & 15u], E2M1_LUT[(dp.x >> 12) & 15u]);
        float4 w1(E2M1_LUT[(dp.x >> 16) & 15u], E2M1_LUT[(dp.x >> 20) & 15u], E2M1_LUT[(dp.x >> 24) & 15u], E2M1_LUT[(dp.x >> 28) & 15u]);
        float4 w2(E2M1_LUT[dp.y & 15u], E2M1_LUT[(dp.y >> 4) & 15u], E2M1_LUT[(dp.y >> 8) & 15u], E2M1_LUT[(dp.y >> 12) & 15u]);
        float4 w3(E2M1_LUT[(dp.y >> 16) & 15u], E2M1_LUT[(dp.y >> 20) & 15u], E2M1_LUT[(dp.y >> 24) & 15u], E2M1_LUT[(dp.y >> 28) & 15u]);
        acc = fma(s_v, dot(float4(xr[0]), w0) + dot(float4(xr[1]), w1) + dot(float4(xr[2]), w2) + dot(float4(xr[3]), w3), acc);
    }
    acc += simd_shuffle_xor(acc, 1); acc += simd_shuffle_xor(acc, 2); acc += simd_shuffle_xor(acc, 4);
    if (sub_lane == 0u) {
        out[(ulong)e * OUT_H + row] = float(bfloat16_t(acc * (g_dn[e] * (1.0f / 2688.0f)))) * rw[e];
    }
"""


def supported(n: int, hidden: int, inter: int) -> bool:
    """この融合 NVFP4 カーネルで処理できる形か（1〜MAX_TOKENS 行、hidden・inter が 16 の倍数）。"""
    return 1 <= n <= MAX_TOKENS and hidden >= 16 and inter >= 16 and hidden % 16 == 0 and inter % 16 == 0


def expert_ffn_weighted(
    x_contig: mx.array,
    tok_idx_u32: mx.array,
    weights_f32: mx.array,
    blk: Any,
) -> mx.array:
    """1 expert（`block=1` の `_Block`）に対し、指定 token 列の `down(silu(gate(x)) * up(x)) * rw` を FP32[M, H] で返す。"""
    global _k_gu, _k_dn
    if _k_gu is None:
        _k_gu = mx.fast.metal_kernel(
            name="vt_nvfp4_gate_up_silu_s8",
            input_names=["x", "tok_idx", "w_gate", "s_gate", "g_gate", "w_up", "s_up", "g_up"],
            output_names=["out"],
            source=_SRC_GATE_UP_SILU,
            header=_HEADER,
        )
        _k_dn = mx.fast.metal_kernel(
            name="vt_nvfp4_down_weighted_s8",
            input_names=["x", "w_down", "s_down", "g_down", "rw"],
            output_names=["out"],
            source=_SRC_DOWN_WEIGHTED,
            header=_HEADER,
        )
    m = int(tok_idx_u32.shape[0])
    w_gate = blk.w["gate"]
    w_down = blk.w["down"]
    inter = int(w_gate.shape[1])
    hidden = int(w_down.shape[1])
    if not supported(m, hidden, inter):
        raise ValueError("nvfp4_moe_kernel: unsupported shape")
    mid: mx.array = _k_gu(
        inputs=[
            x_contig,
            tok_idx_u32,
            w_gate,
            blk.s["gate"],
            blk.g["gate"],
            blk.w["up"],
            blk.s["up"],
            blk.g["up"],
        ],
        template=[("NT", m), ("OUT_I", inter), ("K", hidden), ("ROWS", MOE_ROWS_PER_GROUP)],
        grid=(128, -(-inter // MOE_ROWS_PER_GROUP), 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(m, inter)],
        output_dtypes=[mx.bfloat16],
    )[0]
    out: mx.array = _k_dn(
        inputs=[
            mid,
            w_down,
            blk.s["down"],
            blk.g["down"],
            weights_f32,
        ],
        template=[("NT", m), ("OUT_H", hidden), ("K", inter), ("ROWS", MOE_ROWS_PER_GROUP)],
        grid=(128, -(-hidden // MOE_ROWS_PER_GROUP), 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(m, hidden)],
        output_dtypes=[mx.float32],
    )[0]
    return out


def expert_ffn_weighted_x5(
    x_contig: mx.array,
    tok_idx_u32: mx.array,
    weights_f32: mx.array,
    blks: tuple[Any, Any, Any, Any, Any],
) -> mx.array:
    """m=1 の 5 expert（`block=1` の `_Block` 5 個）を `grid.z=5` の 2 カーネル起動で並列実行し FP32[5, H] を返す。"""
    global _k_gu_x5, _k_dn_x5
    if _k_gu_x5 is None:
        gu_in = ["x", "tok_idx", "g_gu"] + [f"{p}{i}" for i in range(MULTI_EXP) for p in ("wg", "sg", "wu", "su")]
        dn_in = ["x", "rw", "g_dn"] + [f"{p}{i}" for i in range(MULTI_EXP) for p in ("wd", "sd")]
        _k_gu_x5 = mx.fast.metal_kernel(
            name="vt_nvfp4_gate_up_silu_x5_s8",
            input_names=gu_in,
            output_names=["out"],
            source=_SRC_GATE_UP_SILU_X5,
            header=_HEADER,
        )
        _k_dn_x5 = mx.fast.metal_kernel(
            name="vt_nvfp4_down_weighted_x5_s8",
            input_names=dn_in,
            output_names=["out"],
            source=_SRC_DOWN_WEIGHTED_X5,
            header=_HEADER,
        )
    inter = int(blks[0].w["gate"].shape[1])
    hidden = int(blks[0].w["down"].shape[1])
    if all(blk.g_f is not None for blk in blks):
        g_gu = mx.array([v for blk in blks for v in (blk.g_f["gate"], blk.g_f["up"])], dtype=mx.float32)
        g_dn = mx.array([blk.g_f["down"] for blk in blks], dtype=mx.float32)
    else:
        g_gu = mx.concatenate([a for blk in blks for a in (blk.g["gate"], blk.g["up"])], axis=0)
        g_dn = mx.concatenate([blk.g["down"] for blk in blks], axis=0)
    inp_g: list[mx.array] = [x_contig, tok_idx_u32, g_gu]
    for blk in blks:
        inp_g.extend((blk.w["gate"], blk.s["gate"], blk.w["up"], blk.s["up"]))
    mid: mx.array = _k_gu_x5(
        inputs=inp_g,
        template=[("OUT_I", inter), ("K", hidden), ("ROWS", MOE_ROWS_PER_GROUP)],
        grid=(128, -(-inter // MOE_ROWS_PER_GROUP), MULTI_EXP),
        threadgroup=(128, 1, 1),
        output_shapes=[(MULTI_EXP, inter)],
        output_dtypes=[mx.bfloat16],
    )[0]
    inp_d: list[mx.array] = [mid, weights_f32, g_dn]
    for blk in blks:
        inp_d.extend((blk.w["down"], blk.s["down"]))
    out: mx.array = _k_dn_x5(
        inputs=inp_d,
        template=[("OUT_H", hidden), ("K", inter), ("ROWS", MOE_ROWS_PER_GROUP)],
        grid=(128, -(-hidden // MOE_ROWS_PER_GROUP), MULTI_EXP),
        threadgroup=(128, 1, 1),
        output_shapes=[(MULTI_EXP, hidden)],
        output_dtypes=[mx.float32],
    )[0]
    return out


def expert_ffn_weighted_batch(
    x_contig: mx.array,
    tok_idx_u32: mx.array,
    weights_f32: mx.array,
    offsets_u32: mx.array,
    blks: list[Any],
    *,
    max_m: int,
) -> mx.array:
    """2..5 本の可変 m（1..MAX_TOKENS）expert を `grid.z=len(blks)` の 2 カーネル起動で並列実行し FP32[M_total, H] を返す。"""
    global _k_gu_var, _k_dn_var
    if _k_gu_var is None:
        gu_in = ["x", "tok_idx", "offsets", "g_gu"] + [f"{p}{i}" for i in range(MULTI_EXP) for p in ("wg", "sg", "wu", "su")]
        dn_in = ["x", "rw", "offsets", "g_dn"] + [f"{p}{i}" for i in range(MULTI_EXP) for p in ("wd", "sd")]
        _k_gu_var = mx.fast.metal_kernel(
            name="vt_nvfp4_gate_up_silu_var_s8",
            input_names=gu_in,
            output_names=["out"],
            source=_SRC_GATE_UP_SILU_VAR,
            header=_HEADER,
        )
        _k_dn_var = mx.fast.metal_kernel(
            name="vt_nvfp4_down_weighted_var_s8",
            input_names=dn_in,
            output_names=["out"],
            source=_SRC_DOWN_WEIGHTED_VAR,
            header=_HEADER,
        )
    k_exp = len(blks)
    if not (1 <= k_exp <= MULTI_EXP and 1 <= max_m <= MAX_TOKENS):
        raise ValueError("expert_ffn_weighted_batch: invalid k_exp or max_m")
    inter = int(blks[0].w["gate"].shape[1])
    hidden = int(blks[0].w["down"].shape[1])
    m_tot = int(tok_idx_u32.shape[0])
    if all(blk.g_f is not None for blk in blks):
        g_gu = mx.array([v for blk in blks for v in (blk.g_f["gate"], blk.g_f["up"])], dtype=mx.float32)
        g_dn = mx.array([blk.g_f["down"] for blk in blks], dtype=mx.float32)
    else:
        g_gu = mx.concatenate([a for blk in blks for a in (blk.g["gate"], blk.g["up"])], axis=0)
        g_dn = mx.concatenate([blk.g["down"] for blk in blks], axis=0)
    pad = blks + [blks[0]] * (MULTI_EXP - k_exp)
    inp_g: list[mx.array] = [x_contig, tok_idx_u32, offsets_u32, g_gu]
    for blk in pad:
        inp_g.extend((blk.w["gate"], blk.s["gate"], blk.w["up"], blk.s["up"]))
    mid: mx.array = _k_gu_var(
        inputs=inp_g,
        template=[("MAX_M", max_m), ("OUT_I", inter), ("K", hidden), ("ROWS", MOE_ROWS_PER_GROUP)],
        grid=(128, -(-inter // MOE_ROWS_PER_GROUP), k_exp),
        threadgroup=(128, 1, 1),
        output_shapes=[(m_tot, inter)],
        output_dtypes=[mx.bfloat16],
    )[0]
    inp_d: list[mx.array] = [mid, weights_f32, offsets_u32, g_dn]
    for blk in pad:
        inp_d.extend((blk.w["down"], blk.s["down"]))
    out: mx.array = _k_dn_var(
        inputs=inp_d,
        template=[("MAX_M", max_m), ("OUT_H", hidden), ("K", inter), ("ROWS", MOE_ROWS_PER_GROUP)],
        grid=(128, -(-hidden // MOE_ROWS_PER_GROUP), k_exp),
        threadgroup=(128, 1, 1),
        output_shapes=[(m_tot, hidden)],
        output_dtypes=[mx.float32],
    )[0]
    return out


_BLOB_TPL_CACHE: dict[tuple[int, int, bool], tuple[Any, Any, int, int, int, int, int, bool]] = {}


def _get_blob_tpl(lay: Any, max_m_t: int, use_var4: bool) -> tuple[Any, Any, int, int, int, int, int, bool]:
    key = (id(lay), max_m_t, use_var4)
    hit = _BLOB_TPL_CACHE.get(key)
    if hit is not None:
        return hit
    inter = lay.w_shapes["gate"][0]
    hidden = lay.w_shapes["down"][0]
    if not supported(max(1, max_m_t), hidden, inter) or lay.w_shapes["gate"][1] * 8 != hidden or lay.w_shapes["down"][1] * 8 != inter:
        raise ValueError("expert_ffn_weighted_blob: unsupported shape")
    l_gu = _choose_nvfp4_lanes(hidden)
    r_gu = 128 // l_gu
    l_dn = _choose_nvfp4_lanes(inter)
    r_dn = 128 // l_dn
    off_gg, off_gu, off_gd = lay.g_offsets()
    g_raw = 1 if lay.g_is_raw else 0
    if max_m_t == 0:
        tpl_gu = [
            ("OUT_I", inter), ("K", hidden), ("ROWS", r_gu), ("LANES", l_gu),
            ("OFF_WG", lay.off_wg), ("OFF_SG", lay.off_sg),
            ("OFF_WU", lay.off_wu), ("OFF_SU", lay.off_su),
            ("OFF_GG", off_gg), ("OFF_GU", off_gu), ("G_RAW", g_raw),
        ]
        tpl_dn = [
            ("OUT_H", hidden), ("K", inter), ("ROWS", r_dn), ("LANES", l_dn),
            ("OFF_WD", lay.off_wd), ("OFF_SD", lay.off_sd),
            ("OFF_GD", off_gd), ("G_RAW", g_raw),
        ]
        use_4r_tgx = False
        dn_gy = -(-hidden // r_dn)
    else:
        tpl_gu = [
            ("MAX_M", max_m_t), ("OUT_I", inter), ("K", hidden), ("ROWS", r_gu), ("LANES", l_gu),
            ("OFF_WG", lay.off_wg), ("OFF_SG", lay.off_sg),
            ("OFF_WU", lay.off_wu), ("OFF_SU", lay.off_su),
            ("OFF_GG", off_gg), ("OFF_GU", off_gu), ("G_RAW", g_raw),
        ]
        tpl_dn = [
            ("MAX_M", max_m_t), ("OUT_H", hidden), ("K", inter), ("ROWS", r_dn), ("LANES", l_dn),
            ("OFF_WD", lay.off_wd), ("OFF_SD", lay.off_sd),
            ("OFF_GD", off_gd), ("G_RAW", g_raw),
        ]
        use_4r_tgx = use_var4 and hidden % 4 == 0 and inter <= 1024 and l_dn <= 16
        dn_gy = -(-(hidden // 4) // r_dn) if use_4r_tgx else -(-hidden // r_dn)
    gu_gy = -(-inter // r_gu)
    res = (tpl_gu, tpl_dn, inter, hidden, gu_gy, dn_gy, r_dn, use_4r_tgx)
    if len(_BLOB_TPL_CACHE) < 64:
        _BLOB_TPL_CACHE[key] = res
    return res


def expert_ffn_weighted_blob_m1(
    x_contig: mx.array,
    tok_idx_u32: mx.array,
    weights_f32: mx.array,
    blks: list[Any],
) -> mx.array:
    """1..28 本の m=1 expert（1-blob `_Block`）を 2 カーネル起動で並列実行し FP32[len(blks), H] を返す。"""
    global _k_gu_blob_m1, _k_dn_blob_m1
    if _k_gu_blob_m1 is None:
        blob_names = [f"b{i}" for i in range(BLOB_MULTI_EXP)]
        _k_gu_blob_m1 = mx.fast.metal_kernel(
            name="vt_nvfp4_gate_up_silu_blob_m1",
            input_names=["x", "tok_idx", *blob_names],
            output_names=["out"],
            source=_SRC_GATE_UP_SILU_BLOB_M1,
            header=_HEADER,
        )
        _k_dn_blob_m1 = mx.fast.metal_kernel(
            name="vt_nvfp4_down_weighted_blob_m1",
            input_names=["x", "rw", *blob_names],
            output_names=["out"],
            source=_SRC_DOWN_WEIGHTED_BLOB_M1,
            header=_HEADER,
        )
    k_exp = len(blks)
    if not (1 <= k_exp <= BLOB_MULTI_EXP):
        raise ValueError("expert_ffn_weighted_blob_m1: invalid k_exp")
    lay = blks[0].blob_layout
    if lay is None or any(blk.blob is None or (blk.blob_layout is not lay and blk.blob_layout != lay) for blk in blks):
        raise ValueError("expert_ffn_weighted_blob_m1: all blocks must share a packed blob layout")
    tpl_gu, tpl_dn, inter, hidden, gu_gy, dn_gy, _r_dn, _ = _get_blob_tpl(lay, 0, False)
    blobs: list[mx.array] = [blk.blob for blk in blks]
    if k_exp < BLOB_MULTI_EXP:
        blobs.extend([blobs[0]] * (BLOB_MULTI_EXP - k_exp))
    mid: mx.array = _k_gu_blob_m1(
        inputs=[x_contig, tok_idx_u32, *blobs],
        template=tpl_gu,
        grid=(128, gu_gy, k_exp),
        threadgroup=(128, 1, 1),
        output_shapes=[(k_exp, inter)],
        output_dtypes=[mx.bfloat16],
    )[0]
    out: mx.array = _k_dn_blob_m1(
        inputs=[mid, weights_f32, *blobs],
        template=tpl_dn,
        grid=(128, dn_gy, k_exp),
        threadgroup=(128, 1, 1),
        output_shapes=[(k_exp, hidden)],
        output_dtypes=[mx.float32],
    )[0]
    return out


def expert_ffn_weighted_blob_batch(
    x_contig: mx.array,
    tok_idx_u32: mx.array | None,
    weights_f32: mx.array | None,
    offsets_u32: mx.array | None,
    blks: list[Any],
    *,
    max_m: int,
    meta_gu_u32: mx.array | None = None,
    meta_dn_u32: mx.array | None = None,
    m_tot: int | None = None,
) -> mx.array:
    """1..28 本の可変 m（1..MAX_TOKENS）expert（1-blob `_Block`）を 2 カーネル起動で並列実行し FP32[M_total, H] を返す。"""
    global _k_gu_blob_var4, _k_dn_blob_var4, _k_dn_blob_var4_4r_tgx, _k_gu_blob_var, _k_dn_blob_var
    use_var4 = max_m <= 4
    if use_var4:
        if _k_gu_blob_var4 is None:
            blob_names = [f"b{i}" for i in range(BLOB_MULTI_EXP)]
            _k_gu_blob_var4 = mx.fast.metal_kernel(
                name="vt_nvfp4_gate_up_silu_blob_var4",
                input_names=["x", "meta", *blob_names],
                output_names=["out"],
                source=_SRC_GATE_UP_SILU_BLOB_VAR4,
                header=_HEADER,
            )
            _k_dn_blob_var4 = mx.fast.metal_kernel(
                name="vt_nvfp4_down_weighted_blob_var4",
                input_names=["x", "meta", *blob_names],
                output_names=["out"],
                source=_SRC_DOWN_WEIGHTED_BLOB_VAR4,
                header=_HEADER,
            )
            _k_dn_blob_var4_4r_tgx = mx.fast.metal_kernel(
                name="vt_nvfp4_down_weighted_blob_var4_4r_tgx",
                input_names=["x", "meta", *blob_names],
                output_names=["out"],
                source=_SRC_DOWN_WEIGHTED_BLOB_VAR4_4R_TGX,
                header=_HEADER,
            )
        k_gu, k_dn = _k_gu_blob_var4, _k_dn_blob_var4
    else:
        if _k_gu_blob_var is None:
            blob_names = [f"b{i}" for i in range(BLOB_MULTI_EXP)]
            _k_gu_blob_var = mx.fast.metal_kernel(
                name="vt_nvfp4_gate_up_silu_blob_var",
                input_names=["x", "meta", *blob_names],
                output_names=["out"],
                source=_SRC_GATE_UP_SILU_BLOB_VAR,
                header=_HEADER,
            )
            _k_dn_blob_var = mx.fast.metal_kernel(
                name="vt_nvfp4_down_weighted_blob_var",
                input_names=["x", "meta", *blob_names],
                output_names=["out"],
                source=_SRC_DOWN_WEIGHTED_BLOB_VAR,
                header=_HEADER,
            )
        k_gu, k_dn = _k_gu_blob_var, _k_dn_blob_var
    k_exp = len(blks)
    if not (1 <= k_exp <= BLOB_MULTI_EXP and 1 <= max_m <= MAX_TOKENS):
        raise ValueError("expert_ffn_weighted_blob_batch: invalid k_exp or max_m")
    lay = blks[0].blob_layout
    if lay is None or any(blk.blob is None or (blk.blob_layout is not lay and blk.blob_layout != lay) for blk in blks):
        raise ValueError("expert_ffn_weighted_blob_batch: all blocks must share a packed blob layout")
    max_m_t = max_m if use_var4 else _bucket_max_m(max_m)
    tpl_gu, tpl_dn, inter, hidden, gu_gy, dn_gy, _r_dn, use_4r_tgx = _get_blob_tpl(lay, max_m_t, use_var4)
    if meta_gu_u32 is None or meta_dn_u32 is None or m_tot is None:
        if tok_idx_u32 is None or weights_f32 is None or offsets_u32 is None:
            raise ValueError("expert_ffn_weighted_blob_batch: missing tok_idx/weights/offsets")
        if int(offsets_u32.shape[0]) != k_exp + 1:
            raise ValueError("expert_ffn_weighted_blob_batch: offsets length must be len(blks) + 1")
        m_tot = int(tok_idx_u32.shape[0])
        hdr = mx.array([k_exp + 2], dtype=mx.uint32)
        meta_gu_u32 = mx.concatenate([hdr, offsets_u32.astype(mx.uint32), tok_idx_u32.astype(mx.uint32)], axis=0)
        meta_dn_u32 = mx.concatenate([hdr, offsets_u32.astype(mx.uint32), weights_f32.astype(mx.float32).view(mx.uint32)], axis=0)
    blobs: list[mx.array] = [blk.blob for blk in blks]
    if k_exp < BLOB_MULTI_EXP:
        blobs.extend([blobs[0]] * (BLOB_MULTI_EXP - k_exp))
    mid: mx.array = k_gu(
        inputs=[x_contig, meta_gu_u32, *blobs],
        template=tpl_gu,
        grid=(128, gu_gy, k_exp),
        threadgroup=(128, 1, 1),
        output_shapes=[(m_tot, inter)],
        output_dtypes=[mx.bfloat16],
    )[0]
    dn_kern = _k_dn_blob_var4_4r_tgx if (use_4r_tgx and _k_dn_blob_var4_4r_tgx is not None) else k_dn
    out: mx.array = dn_kern(
        inputs=[mid, meta_dn_u32, *blobs],
        template=tpl_dn,
        grid=(128, dn_gy, k_exp),
        threadgroup=(128, 1, 1),
        output_shapes=[(m_tot, hidden)],
        output_dtypes=[mx.float32],
    )[0]
    return out


def moe_gather_sum_bf16(
    contribs: list[mx.array],
    buf_id_u32: mx.array,
    row_id_u32: mx.array | None,
    n_tokens: int,
) -> mx.array:
    """1〜4 本の FP32 寄与配列から logical ID 昇順（r=0..9）で直接加算し BF16[N, H] を 1 カーネルで返す。"""
    global _k_gather_sum
    if _k_gather_sum is None:
        _k_gather_sum = mx.fast.metal_kernel(
            name="vt_moe_gather_sum_bf16",
            input_names=["c0", "c1", "c2", "c3", "br_packed"],
            output_names=["out"],
            source=_SRC_MOE_GATHER_SUM_BF16,
        )
    if not (1 <= len(contribs) <= 4):
        raise ValueError("moe_gather_sum_bf16 expects 1..4 contrib buffers")
    h = int(contribs[0].shape[1])
    padded = list(contribs)
    while len(padded) < 4:
        padded.append(contribs[0])
    br_packed = buf_id_u32 if row_id_u32 is None else ((buf_id_u32.astype(mx.uint32) << 16) | row_id_u32.astype(mx.uint32))
    out: mx.array = _k_gather_sum(
        inputs=[*padded, br_packed],
        template=[("H", h)],
        grid=(h, n_tokens, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n_tokens, h)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out


def moe_gather_sum_hc_combine(
    contribs: list[mx.array],
    buf_id_u32: mx.array,
    row_id_u32: mx.array | None,
    shared: mx.array,
    stream: mx.array,
    coef: mx.array,
    n_tokens: int,
    streams: int,
) -> mx.array:
    """`moe_gather_sum_bf16` + `add(routed, shared)` + `hc_combine(stream, moe, coef)` を 1 カーネル融合（bit 完全一致）。"""
    global _k_gather_sum_hc
    if _k_gather_sum_hc is None:
        _k_gather_sum_hc = mx.fast.metal_kernel(
            name="vt_moe_gather_sum_hc_combine",
            input_names=["c0", "c1", "c2", "c3", "br_packed", "shared", "stream", "coef"],
            output_names=["out"],
            source=_SRC_MOE_GATHER_SUM_HC_COMBINE,
        )
    if not (1 <= len(contribs) <= 4):
        raise ValueError("moe_gather_sum_hc_combine expects 1..4 contrib buffers")
    h = int(contribs[0].shape[1])
    padded = list(contribs)
    while len(padded) < 4:
        padded.append(contribs[0])
    br_packed = buf_id_u32 if row_id_u32 is None else ((buf_id_u32.astype(mx.uint32) << 16) | row_id_u32.astype(mx.uint32))
    out: mx.array = _k_gather_sum_hc(
        inputs=[*padded, br_packed, mx.contiguous(shared), mx.contiguous(stream), mx.contiguous(coef)],
        template=[("H", h), ("STREAMS", streams)],
        grid=(h, n_tokens, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n_tokens, streams * h)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out


def nvfp4_linear_f32(x: mx.array, w_u32: mx.array, scale: mx.array, g_scale: mx.array) -> mx.array:
    """FP32[N, K] × NVFP4[O, K]ᵀ（`nvfp4_decode` と同じ BF16 重み丸め）→ FP32[N, O]（BF16 全展開なし）。

    N は実行時 `x_shape[0]` で受け（PSO 再コンパイルを廃止）、BT は `{1, 2, 4, 8}` へ丸め、
    `K >= 1024` では 16 lane/row（128B キャッシュライン整合）で Apple Silicon の実効帯域を引き出す。
    """
    global _k_lin
    if _k_lin is None:
        _k_lin = mx.fast.metal_kernel(
            name="vt_nvfp4_linear_f32_v2",
            input_names=["x", "w", "s", "g_scale"],
            output_names=["out"],
            source=_SRC_LINEAR_F32,
            header=_HEADER,
        )
    n, k = int(x.shape[0]), int(x.shape[1])
    o = int(w_u32.shape[0])
    if n < 1 or k < 16 or k % 16 != 0:
        raise ValueError("nvfp4_linear_f32: unsupported shape")
    bt = 1 if n == 1 else (2 if n == 2 else (4 if n <= 4 else 8))
    lanes = 16 if k >= 1024 else 4
    rows_per_group = 128 // lanes
    out: mx.array = _k_lin(
        inputs=[mx.contiguous(x.astype(mx.float32)), w_u32, scale, mx.contiguous(g_scale.astype(mx.float32)).reshape(1)],
        template=[("O", o), ("K", k), ("BT", bt), ("LANES", lanes), ("ROWS", rows_per_group)],
        grid=(128, -(-o // rows_per_group), -(-n // bt)),
        threadgroup=(128, 1, 1),
        output_shapes=[(n, o)],
        output_dtypes=[mx.float32],
    )[0]
    return out


__all__ = [
    "BLOB_MULTI_EXP",
    "MAX_TOKENS",
    "MULTI_EXP",
    "expert_ffn_weighted",
    "expert_ffn_weighted_batch",
    "expert_ffn_weighted_blob_batch",
    "expert_ffn_weighted_blob_m1",
    "expert_ffn_weighted_x5",
    "moe_gather_sum_bf16",
    "moe_gather_sum_hc_combine",
    "nvfp4_linear_f32",
    "supported",
]
