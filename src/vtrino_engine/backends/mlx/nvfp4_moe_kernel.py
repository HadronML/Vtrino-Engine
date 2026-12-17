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
_k_gu_blob_var4_2r: Any = None
_k_dn_blob_var4: Any = None
_k_dn_blob_var4_4r_tgx: Any = None
_k_gu_blob_var: Any = None
_k_dn_blob_var: Any = None
_k_gu_blob_gemm32: Any = None
_k_dn_blob_gemm32: Any = None
_k_lin: Any = None
_k_gather_sum: Any = None
_k_gather_sum_hc: Any = None
_k_gather_sum_cat: Any = None
_k_gather_sum_cat_hc: Any = None
_k_gather_sum_multi8: Any = None
_k_gather_sum_multi8_hc: Any = None
_k_gu_arena_var4: Any = None
_k_gu_arena_var4_2r: Any = None
_k_dn_arena_var4: Any = None
_k_dn_arena_var4_4r_tgx: Any = None
_k_gu_arena_var: Any = None
_k_dn_arena_var: Any = None
_k_dn_arena_var_2r_tgx: Any = None
_k_gather_sum_arena_hc: Any = None
_k_gather_sum_arena_miss_hc: Any = None
_k_gu_arena_m1: Any = None
_k_dn_arena_m1: Any = None
_k_gu_arena_b_var4: Any = None
_k_gu_arena_b_var4_2r: Any = None
_k_dn_arena_b_var4: Any = None
_k_dn_arena_b_var4_4r_tgx: Any = None
_k_gu_arena_b_var: Any = None
_k_dn_arena_b_var: Any = None
_k_gu_arena_gemm32: Any = None
_k_dn_arena_gemm32: Any = None

ARENA_MAX_CHUNKS = 16


def _arena_select_from(expr: str) -> str:
    return (
        f"    uint arena_idx = {expr};\n"
        "    uint a_chunk = arena_idx >> uint(CHUNK_SHIFT);\n"
        "    ulong a_off = (ulong)(arena_idx & ((1u << uint(CHUNK_SHIFT)) - 1u)) * (ulong)SLOT_STRIDE;\n"
        "    const device uchar* blob = c0;\n"
        "    switch (a_chunk) {\n"
        + "".join(f"        case {i}u: blob = c{i}; break;\n" for i in range(ARENA_MAX_CHUNKS))
        + "        default: blob = c0; break;\n"
        + "    }\n"
        + "    blob += a_off;\n"
    )


_ARENA_SELECT_SRC = _arena_select_from("plan[2u + e]")

# GPU 自律アリーナ MoE（hit 層: plan[1]==0 なら 1 起動で top-10 厳密順加算+shared+hc_combine 完結、miss/fallback は即 return）
_SRC_MOE_GATHER_SUM_ARENA_HC_COMBINE = r"""
    if (plan[1] != 0u) return;
    uint col4 = thread_position_in_grid.x;
    uint tok = thread_position_in_grid.y;
    uint h4 = uint(H) >> 2;
    if (col4 >= h4) return;
    uint pair_base = 3u + 4u * uint(MAX_P) + tok * 10u;
    float4 acc = float4(0.0f);
    #pragma unroll
    for (uint r = 0u; r < 10u; ++r) {
        uint p = plan[pair_base + r];
        acc += ((const device float4*)(res_contribs + (ulong)p * uint(H)))[col4];
    }
    float4 routed_bf = float4(bfloat4(acc));
    float4 sh_v = float4(((const device bfloat4*)(shared + (ulong)tok * uint(H)))[col4]);
    float4 moe_bf = float4(bfloat4(routed_bf + sh_v));
    ulong sbase = (ulong)tok * (uint(STREAMS) * uint(H));
    ulong ibase = (ulong)tok * uint(STREAMS);
    #pragma unroll
    for (uint s = 0u; s < uint(STREAMS); ++s) {
        float cv = float(coef[ibase + s]);
        float4 sv = float4(((const device bfloat4*)(stream + sbase + (ulong)s * uint(H)))[col4]);
        ((device bfloat4*)(out + sbase + (ulong)s * uint(H)))[col4] = bfloat4(sv + moe_bf * cv);
    }
"""

# miss 層マージ: 事前完了済み res_contribs と遅延ロード miss_contribs を logical ID 昇順 r=0..9 で厳密順加算+shared+hc_combine
_SRC_MOE_GATHER_SUM_ARENA_MISS_HC_COMBINE = r"""
    uint col4 = thread_position_in_grid.x;
    uint tok = thread_position_in_grid.y;
    uint h4 = uint(H) >> 2;
    if (col4 >= h4) return;
    uint pair_off = tok * 10u;
    uint pair_base = 3u + 4u * uint(MAX_P) + pair_off;
    float4 acc = float4(0.0f);
    #pragma unroll
    for (uint r = 0u; r < 10u; ++r) {
        uint p = plan[pair_base + r];
        if (p != 0xFFFFFFFFu) {
            acc += ((const device float4*)(res_contribs + (ulong)p * uint(H)))[col4];
        } else {
            uint mp = miss_pair_idx[pair_off + r];
            acc += ((const device float4*)(miss_contribs + (ulong)mp * uint(H)))[col4];
        }
    }
    float4 routed_bf = float4(bfloat4(acc));
    float4 sh_v = float4(((const device bfloat4*)(shared + (ulong)tok * uint(H)))[col4]);
    float4 moe_bf = float4(bfloat4(routed_bf + sh_v));
    ulong sbase = (ulong)tok * (uint(STREAMS) * uint(H));
    ulong ibase = (ulong)tok * uint(STREAMS);
    #pragma unroll
    for (uint s = 0u; s < uint(STREAMS); ++s) {
        float cv = float(coef[ibase + s]);
        float4 sv = float4(((const device bfloat4*)(stream + sbase + (ulong)s * uint(H)))[col4]);
        ((device bfloat4*)(out + sbase + (ulong)s * uint(H)))[col4] = bfloat4(sv + moe_bf * cv);
    }
"""

# GPU 自律アリーナ NVFP4 gate+up+SiLU（var4 / var4_2r / var8+）: plan[0] を超える e は即 return
_SRC_GU_ARENA_VAR4 = (
    r"""
    uint e = threadgroup_position_in_grid.z;
    if (e >= plan[0]) return;
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & (LANES - 1u);
    uint row = threadgroup_position_in_grid.y * ROWS + (tid / LANES);
    if (row >= OUT_I) return;
"""
    + _ARENA_SELECT_SRC
    + r"""
    const device uint* w_g = (const device uint*)(blob + (ulong)OFF_WG);
    const device uchar* s_g = blob + (ulong)OFF_SG;
    const device uint* w_u = (const device uint*)(blob + (ulong)OFF_WU);
    const device uchar* s_u = blob + (ulong)OFF_SU;
    float gg_raw = *(const device float*)(blob + (ulong)OFF_GG);
    float gu_raw = *(const device float*)(blob + (ulong)OFF_GU);

    uint offs_base = 2u + uint(MAX_P);
    uint tok_base = 3u + 2u * uint(MAX_P);
    uint o0 = plan[offs_base + e];
    uint m = plan[offs_base + e + 1u] - o0;
    if (m == 0u) return;
    uint t0 = plan[tok_base + o0];
    uint t1 = (MAX_M >= 2 && m > 1u) ? plan[tok_base + o0 + 1u] : t0;
    uint t2 = (MAX_M >= 3 && m > 2u) ? plan[tok_base + o0 + 2u] : t0;
    uint t3 = (MAX_M >= 4 && m > 3u) ? plan[tok_base + o0 + 3u] : t0;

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
    #define VT_RED_AGU(ag, au, idx) \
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
    VT_RED_AGU(ag0, au0, 0u)
    if (MAX_M >= 2 && m > 1u) { VT_RED_AGU(ag1, au1, 1u) }
    if (MAX_M >= 3 && m > 2u) { VT_RED_AGU(ag2, au2, 2u) }
    if (MAX_M >= 4 && m > 3u) { VT_RED_AGU(ag3, au3, 3u) }
    #undef VT_RED_AGU
"""
)

_SRC_GU_ARENA_VAR4_2R = (
    r"""
    uint e = threadgroup_position_in_grid.z;
    if (e >= plan[0]) return;
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & (LANES - 1u);
    uint row0 = (threadgroup_position_in_grid.y * ROWS + (tid / LANES)) * 2u;
    if (row0 >= OUT_I) return;
"""
    + _ARENA_SELECT_SRC
    + r"""
    const device uint* w_g = (const device uint*)(blob + (ulong)OFF_WG);
    const device uchar* s_g = blob + (ulong)OFF_SG;
    const device uint* w_u = (const device uint*)(blob + (ulong)OFF_WU);
    const device uchar* s_u = blob + (ulong)OFF_SU;
    float gg_raw = *(const device float*)(blob + (ulong)OFF_GG);
    float gu_raw = *(const device float*)(blob + (ulong)OFF_GU);

    uint offs_base = 2u + uint(MAX_P);
    uint tok_base = 3u + 2u * uint(MAX_P);
    uint o0 = plan[offs_base + e];
    uint m = plan[offs_base + e + 1u] - o0;
    if (m == 0u) return;
    uint t0 = plan[tok_base + o0];
    uint t1 = (MAX_M >= 2 && m > 1u) ? plan[tok_base + o0 + 1u] : t0;
    uint t2 = (MAX_M >= 3 && m > 2u) ? plan[tok_base + o0 + 2u] : t0;
    uint t3 = (MAX_M >= 4 && m > 3u) ? plan[tok_base + o0 + 3u] : t0;

    float2 ag0 = float2(0.0f), ag1 = float2(0.0f), ag2 = float2(0.0f), ag3 = float2(0.0f);
    float2 au0 = float2(0.0f), au1 = float2(0.0f), au2 = float2(0.0f), au3 = float2(0.0f);

    uint sw = K >> 3, ss = K >> 4;
    auto gw0 = (const device uint2*)(w_g + (ulong)(row0 + 0u) * sw);
    auto gw1 = (const device uint2*)(w_g + (ulong)(row0 + 1u) * sw);
    const device uint* uw0 = w_u + (ulong)(row0 + 0u) * sw;
    const device uint* uw1 = w_u + (ulong)(row0 + 1u) * sw;
    auto gs0 = s_g + (ulong)(row0 + 0u) * ss;
    auto gs1 = s_g + (ulong)(row0 + 1u) * ss;
    auto us0 = s_u + (ulong)(row0 + 0u) * ss;
    auto us1 = s_u + (ulong)(row0 + 1u) * ss;

    auto xb0 = (const device uint4*)(x + (ulong)t0 * K);
    auto xb1 = (const device uint4*)(x + (ulong)t1 * K);
    auto xb2 = (const device uint4*)(x + (ulong)t2 * K);
    auto xb3 = (const device uint4*)(x + (ulong)t3 * K);

    for (uint g = sub_lane; g < ss; g += LANES) {
        uint k8 = g << 1;
        uint2 gp0 = gw0[g], gp1 = gw1[g];
        uint ux0 = uw0[g << 1], uy0 = uw0[(g << 1) + 1u];
        uint ux1 = uw1[g << 1], uy1 = uw1[(g << 1) + 1u];
        float sg0 = E4M3_LUT[uint(gs0[g])], sg1 = E4M3_LUT[uint(gs1[g])];
        float su0 = E4M3_LUT[uint(us0[g])], su1 = E4M3_LUT[uint(us1[g])];

        #define VT_AGU2_TOK(xb, ag, au) { \
            uint4 xa = xb[k8], xb_ = xb[k8 + 1u]; \
            float4 x0 = float4(as_type<bfloat4>(xa.xy)), x1 = float4(as_type<bfloat4>(xa.zw)); \
            float4 x2 = float4(as_type<bfloat4>(xb_.xy)), x3 = float4(as_type<bfloat4>(xb_.zw)); \
            ag.x = fma(sg0, dot(x0, e2m1_lut4_lo(gp0.x)) + dot(x1, e2m1_lut4_hi(gp0.x)) + dot(x2, e2m1_lut4_lo(gp0.y)) + dot(x3, e2m1_lut4_hi(gp0.y)), ag.x); \
            au.x = fma(su0, dot(x0, e2m1_lut4_lo(ux0))   + dot(x1, e2m1_lut4_hi(ux0))   + dot(x2, e2m1_lut4_lo(uy0))   + dot(x3, e2m1_lut4_hi(uy0)),   au.x); \
            ag.y = fma(sg1, dot(x0, e2m1_lut4_lo(gp1.x)) + dot(x1, e2m1_lut4_hi(gp1.x)) + dot(x2, e2m1_lut4_lo(gp1.y)) + dot(x3, e2m1_lut4_hi(gp1.y)), ag.y); \
            au.y = fma(su1, dot(x0, e2m1_lut4_lo(ux1))   + dot(x1, e2m1_lut4_hi(ux1))   + dot(x2, e2m1_lut4_lo(uy1))   + dot(x3, e2m1_lut4_hi(uy1)),   au.y); \
        }
        VT_AGU2_TOK(xb0, ag0, au0)
        if (MAX_M >= 2 && m > 1u) VT_AGU2_TOK(xb1, ag1, au1)
        if (MAX_M >= 3 && m > 2u) VT_AGU2_TOK(xb2, ag2, au2)
        if (MAX_M >= 4 && m > 3u) VT_AGU2_TOK(xb3, ag3, au3)
        #undef VT_AGU2_TOK
    }
    float gg = (G_RAW != 0) ? gg_raw : (gg_raw * (1.0f / 2688.0f));
    float gu = (G_RAW != 0) ? gu_raw : (gu_raw * (1.0f / 2688.0f));
    #define VT_RED_AGU2(ag, au, idx) \
        if (LANES >= 2u)  { ag += simd_shuffle_xor(ag, 1);  au += simd_shuffle_xor(au, 1); } \
        if (LANES >= 4u)  { ag += simd_shuffle_xor(ag, 2);  au += simd_shuffle_xor(au, 2); } \
        if (LANES >= 8u)  { ag += simd_shuffle_xor(ag, 4);  au += simd_shuffle_xor(au, 4); } \
        if (LANES >= 16u) { ag += simd_shuffle_xor(ag, 8);  au += simd_shuffle_xor(au, 8); } \
        if (sub_lane == 0u) { \
            float g0 = float(bfloat16_t(ag.x * gg)), u0 = float(bfloat16_t(au.x * gu)); \
            float g1 = float(bfloat16_t(ag.y * gg)), u1 = float(bfloat16_t(au.y * gu)); \
            out[(ulong)(o0 + idx) * OUT_I + row0 + 0u] = bfloat16_t(float(bfloat16_t(g0 / (1.0f + metal::exp(-g0)))) * u0); \
            out[(ulong)(o0 + idx) * OUT_I + row0 + 1u] = bfloat16_t(float(bfloat16_t(g1 / (1.0f + metal::exp(-g1)))) * u1); \
        }
    VT_RED_AGU2(ag0, au0, 0u)
    if (MAX_M >= 2 && m > 1u) { VT_RED_AGU2(ag1, au1, 1u) }
    if (MAX_M >= 3 && m > 2u) { VT_RED_AGU2(ag2, au2, 2u) }
    if (MAX_M >= 4 && m > 3u) { VT_RED_AGU2(ag3, au3, 3u) }
    #undef VT_RED_AGU2
"""
)

_SRC_DN_ARENA_VAR4 = (
    r"""
    uint e = threadgroup_position_in_grid.z;
    if (e >= plan[0]) return;
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & (LANES - 1u);
    uint row = threadgroup_position_in_grid.y * ROWS + (tid / LANES);
    if (row >= OUT_H) return;
"""
    + _ARENA_SELECT_SRC
    + r"""
    const device uint* w_d = (const device uint*)(blob + (ulong)OFF_WD);
    const device uchar* s_d = blob + (ulong)OFF_SD;
    float gd_raw = *(const device float*)(blob + (ulong)OFF_GD);

    uint offs_base = 2u + uint(MAX_P);
    uint rw_base = 3u + 3u * uint(MAX_P);
    uint o0 = plan[offs_base + e];
    uint m = plan[offs_base + e + 1u] - o0;
    if (m == 0u) return;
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
    #define VT_RED_ADN(ac, idx) \
        if (LANES >= 2u)  ac += simd_shuffle_xor(ac, 1); \
        if (LANES >= 4u)  ac += simd_shuffle_xor(ac, 2); \
        if (LANES >= 8u)  ac += simd_shuffle_xor(ac, 4); \
        if (LANES >= 16u) ac += simd_shuffle_xor(ac, 8); \
        if (LANES >= 32u) ac += simd_shuffle_xor(ac, 16); \
        if (sub_lane == 0u) out[(ulong)(o0 + idx) * OUT_H + row] = float(bfloat16_t(ac * gd)) * as_type<float>(plan[rw_base + o0 + idx]);
    VT_RED_ADN(a0, 0u)
    if (MAX_M >= 2 && m > 1u) { VT_RED_ADN(a1, 1u) }
    if (MAX_M >= 3 && m > 2u) { VT_RED_ADN(a2, 2u) }
    if (MAX_M >= 4 && m > 3u) { VT_RED_ADN(a3, 3u) }
    #undef VT_RED_ADN
"""
)

_SRC_DN_ARENA_VAR4_4R_TGX = (
    r"""
    uint e = threadgroup_position_in_grid.z;
    if (e >= plan[0]) return;
    uint offs_base = 2u + uint(MAX_P);
    uint rw_base = 3u + 3u * uint(MAX_P);
    uint o0 = plan[offs_base + e];
    uint m = plan[offs_base + e + 1u] - o0;
    if (m == 0u) return;
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & (LANES - 1u);
    uint row0 = (threadgroup_position_in_grid.y * ROWS + (tid / LANES)) * 4u;
    threadgroup bfloat4 xs[MAX_M][K >> 2];
    uint k4_tot = uint(K) >> 2;
    for (uint t = 0u; t < m; ++t) {
        auto xb = (const device bfloat4*)(x + (ulong)(o0 + t) * K);
        for (uint idx = tid; idx < k4_tot; idx += 128u) xs[t][idx] = xb[idx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row0 >= OUT_H) return;
"""
    + _ARENA_SELECT_SRC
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
        #define VT_ADN4_TOK(ti, acc) { \
            float4 x0 = float4(xs[ti][k4]), x1 = float4(xs[ti][k4 + 1u]), x2 = float4(xs[ti][k4 + 2u]), x3 = float4(xs[ti][k4 + 3u]); \
            acc.x = fma(s0, dot(x0, e2m1_lut4_lo(p0.x)) + dot(x1, e2m1_lut4_hi(p0.x)) + dot(x2, e2m1_lut4_lo(p0.y)) + dot(x3, e2m1_lut4_hi(p0.y)), acc.x); \
            acc.y = fma(s1, dot(x0, e2m1_lut4_lo(p1.x)) + dot(x1, e2m1_lut4_hi(p1.x)) + dot(x2, e2m1_lut4_lo(p1.y)) + dot(x3, e2m1_lut4_hi(p1.y)), acc.y); \
            acc.z = fma(s2, dot(x0, e2m1_lut4_lo(p2.x)) + dot(x1, e2m1_lut4_hi(p2.x)) + dot(x2, e2m1_lut4_lo(p2.y)) + dot(x3, e2m1_lut4_hi(p2.y)), acc.z); \
            acc.w = fma(s3, dot(x0, e2m1_lut4_lo(p3.x)) + dot(x1, e2m1_lut4_hi(p3.x)) + dot(x2, e2m1_lut4_lo(p3.y)) + dot(x3, e2m1_lut4_hi(p3.y)), acc.w); \
        }
        VT_ADN4_TOK(0, a0)
        if (MAX_M >= 2 && m > 1u) VT_ADN4_TOK(1, a1)
        if (MAX_M >= 3 && m > 2u) VT_ADN4_TOK(2, a2)
        if (MAX_M >= 4 && m > 3u) VT_ADN4_TOK(3, a3)
        #undef VT_ADN4_TOK
    }
    float gd = (G_RAW != 0) ? gd_raw : (gd_raw * (1.0f / 2688.0f));
    #define VT_ST4_ADN(a, idx) \
        if (LANES >= 2u)  a += simd_shuffle_xor(a, 1); \
        if (LANES >= 4u)  a += simd_shuffle_xor(a, 2); \
        if (LANES >= 8u)  a += simd_shuffle_xor(a, 4); \
        if (LANES >= 16u) a += simd_shuffle_xor(a, 8); \
        if (sub_lane == 0u) { \
            float rwt = as_type<float>(plan[rw_base + o0 + idx]); \
            *(device float4*)(out + (ulong)(o0 + idx) * OUT_H + row0) = float4( \
                float(bfloat16_t(a.x * gd)) * rwt, float(bfloat16_t(a.y * gd)) * rwt, \
                float(bfloat16_t(a.z * gd)) * rwt, float(bfloat16_t(a.w * gd)) * rwt); \
        }
    VT_ST4_ADN(a0, 0u)
    if (MAX_M >= 2 && m > 1u) { VT_ST4_ADN(a1, 1u) }
    if (MAX_M >= 3 && m > 2u) { VT_ST4_ADN(a2, 2u) }
    if (MAX_M >= 4 && m > 3u) { VT_ST4_ADN(a3, 3u) }
    #undef VT_ST4_ADN
"""
)

# B=5..12 向けアリーナカーネル（128-bit uint4 x ロード + down 2r threadgroup 共有 x）
_SRC_GU_ARENA_VAR = (
    r"""
    uint e = threadgroup_position_in_grid.z;
    if (e >= plan[0]) return;
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & (LANES - 1u);
    uint row = threadgroup_position_in_grid.y * ROWS + (tid / LANES);
    if (row >= OUT_I) return;
"""
    + _ARENA_SELECT_SRC
    + r"""
    const device uint* w_g = (const device uint*)(blob + (ulong)OFF_WG);
    const device uchar* s_g = blob + (ulong)OFF_SG;
    const device uint* w_u = (const device uint*)(blob + (ulong)OFF_WU);
    const device uchar* s_u = blob + (ulong)OFF_SU;
    float gg_raw = *(const device float*)(blob + (ulong)OFF_GG);
    float gu_raw = *(const device float*)(blob + (ulong)OFF_GU);

    uint offs_base = 2u + uint(MAX_P);
    uint tok_base = 3u + 2u * uint(MAX_P);
    uint o0 = plan[offs_base + e];
    uint m = plan[offs_base + e + 1u] - o0;
    if (m == 0u) return;
    uint tidx[MAX_M];
    float acc_g[MAX_M], acc_u[MAX_M];
    for (uint t = 0u; t < m; ++t) { tidx[t] = plan[tok_base + o0 + t]; acc_g[t] = 0.0f; acc_u[t] = 0.0f; }

    auto gw = (const device uint2*)(w_g + (ulong)row * (K >> 3));
    const device uint* uw = w_u + (ulong)row * (K >> 3);
    auto gs = s_g + (ulong)row * (K >> 4);
    auto us = s_u + (ulong)row * (K >> 4);

    uint ng = K >> 4;
    for (uint g = sub_lane; g < ng; g += LANES) {
        uint k8 = g << 1;
        uint2 gp = gw[g];
        uint ux = uw[g << 1], uy = uw[(g << 1) + 1u];
        float sg_v = E4M3_LUT[uint(gs[g])];
        float su_v = E4M3_LUT[uint(us[g])];
        float4 g0 = e2m1_lut4_lo(gp.x), g1 = e2m1_lut4_hi(gp.x);
        float4 g2 = e2m1_lut4_lo(gp.y), g3 = e2m1_lut4_hi(gp.y);
        float4 u0 = e2m1_lut4_lo(ux), u1 = e2m1_lut4_hi(ux);
        float4 u2 = e2m1_lut4_lo(uy), u3 = e2m1_lut4_hi(uy);
        for (uint t = 0u; t < m; ++t) {
            auto xb = (const device uint4*)(x + (ulong)tidx[t] * K);
            uint4 xa = xb[k8], xb_ = xb[k8 + 1u];
            float4 x0 = float4(as_type<bfloat4>(xa.xy)), x1 = float4(as_type<bfloat4>(xa.zw));
            float4 x2 = float4(as_type<bfloat4>(xb_.xy)), x3 = float4(as_type<bfloat4>(xb_.zw));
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

_SRC_DN_ARENA_VAR = (
    r"""
    uint e = threadgroup_position_in_grid.z;
    if (e >= plan[0]) return;
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & (LANES - 1u);
    uint row = threadgroup_position_in_grid.y * ROWS + (tid / LANES);
    if (row >= OUT_H) return;
"""
    + _ARENA_SELECT_SRC
    + r"""
    const device uint* w_d = (const device uint*)(blob + (ulong)OFF_WD);
    const device uchar* s_d = blob + (ulong)OFF_SD;
    float gd_raw = *(const device float*)(blob + (ulong)OFF_GD);

    uint offs_base = 2u + uint(MAX_P);
    uint rw_base = 3u + 3u * uint(MAX_P);
    uint o0 = plan[offs_base + e];
    uint m = plan[offs_base + e + 1u] - o0;
    if (m == 0u) return;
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
        if (sub_lane == 0u) out[(ulong)(o0 + t) * OUT_H + row] = float(bfloat16_t(v * gd)) * as_type<float>(plan[rw_base + o0 + t]);
    }
"""
)

_SRC_DN_ARENA_VAR_2R_TGX = (
    r"""
    uint e = threadgroup_position_in_grid.z;
    if (e >= plan[0]) return;
    uint offs_base = 2u + uint(MAX_P);
    uint rw_base = 3u + 3u * uint(MAX_P);
    uint o0 = plan[offs_base + e];
    uint m = plan[offs_base + e + 1u] - o0;
    if (m == 0u) return;
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & (LANES - 1u);
    uint row0 = (threadgroup_position_in_grid.y * ROWS + (tid / LANES)) * 2u;
    threadgroup bfloat4 xs[MAX_M][K >> 2];
    uint k4_tot = uint(K) >> 2;
    for (uint t = 0u; t < m; ++t) {
        auto xb = (const device bfloat4*)(x + (ulong)(o0 + t) * K);
        for (uint idx = tid; idx < k4_tot; idx += 128u) xs[t][idx] = xb[idx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row0 >= OUT_H) return;
"""
    + _ARENA_SELECT_SRC
    + r"""
    const device uint* w_d = (const device uint*)(blob + (ulong)OFF_WD);
    const device uchar* s_d = blob + (ulong)OFF_SD;
    float gd_raw = *(const device float*)(blob + (ulong)OFF_GD);
    uint sw = K >> 3, ss = K >> 4;
    auto dw0 = (const device uint2*)(w_d + (ulong)(row0 + 0u) * sw);
    auto dw1 = (const device uint2*)(w_d + (ulong)(row0 + 1u) * sw);
    auto ds0 = s_d + (ulong)(row0 + 0u) * ss;
    auto ds1 = s_d + (ulong)(row0 + 1u) * ss;
    float2 acc[MAX_M];
    for (uint t = 0u; t < m; ++t) acc[t] = float2(0.0f);
    for (uint g = sub_lane; g < ss; g += LANES) {
        uint k4 = g << 2;
        uint2 p0 = dw0[g]; float s0 = E4M3_LUT[uint(ds0[g])];
        uint2 p1 = dw1[g]; float s1 = E4M3_LUT[uint(ds1[g])];
        float4 w00 = e2m1_lut4_lo(p0.x), w01 = e2m1_lut4_hi(p0.x);
        float4 w02 = e2m1_lut4_lo(p0.y), w03 = e2m1_lut4_hi(p0.y);
        float4 w10 = e2m1_lut4_lo(p1.x), w11 = e2m1_lut4_hi(p1.x);
        float4 w12 = e2m1_lut4_lo(p1.y), w13 = e2m1_lut4_hi(p1.y);
        for (uint t = 0u; t < m; ++t) {
            float4 x0 = float4(xs[t][k4]), x1 = float4(xs[t][k4 + 1u]);
            float4 x2 = float4(xs[t][k4 + 2u]), x3 = float4(xs[t][k4 + 3u]);
            acc[t].x = fma(s0, dot(x0, w00) + dot(x1, w01) + dot(x2, w02) + dot(x3, w03), acc[t].x);
            acc[t].y = fma(s1, dot(x0, w10) + dot(x1, w11) + dot(x2, w12) + dot(x3, w13), acc[t].y);
        }
    }
    float gd = (G_RAW != 0) ? gd_raw : (gd_raw * (1.0f / 2688.0f));
    for (uint t = 0u; t < m; ++t) {
        float2 a = acc[t];
        if (LANES >= 2u)  a += simd_shuffle_xor(a, 1);
        if (LANES >= 4u)  a += simd_shuffle_xor(a, 2);
        if (LANES >= 8u)  a += simd_shuffle_xor(a, 4);
        if (LANES >= 16u) a += simd_shuffle_xor(a, 8);
        if (sub_lane == 0u) {
            float rwt = as_type<float>(plan[rw_base + o0 + t]);
            *(device float2*)(out + (ulong)(o0 + t) * OUT_H + row0) = float2(
                float(bfloat16_t(a.x * gd)) * rwt,
                float(bfloat16_t(a.y * gd)) * rwt);
        }
    }
"""
)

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

# prefill（任意トークン数）向け: 単一 cat[M, H] から float4 で直接 top-10 厳密順加算し 262 MB mx.take 展開を排除
_SRC_MOE_GATHER_SUM_CAT_BF16 = r"""
    uint col4 = thread_position_in_grid.x;
    uint tok = thread_position_in_grid.y;
    uint h4 = uint(H) >> 2;
    if (col4 >= h4) return;
    ulong base = (ulong)tok * 10u;
    float4 acc = float4(0.0f);
    #pragma unroll
    for (uint r = 0u; r < 10u; ++r) {
        uint idx = uint(inv_idx[base + r]);
        acc += ((const device float4*)(cat + (ulong)idx * uint(H)))[col4];
    }
    ((device bfloat4*)(out + (ulong)tok * uint(H)))[col4] = bfloat4(acc);
"""

_SRC_MOE_GATHER_SUM_CAT_HC_COMBINE = r"""
    uint col4 = thread_position_in_grid.x;
    uint tok = thread_position_in_grid.y;
    uint h4 = uint(H) >> 2;
    if (col4 >= h4) return;
    ulong base = (ulong)tok * 10u;
    float4 acc = float4(0.0f);
    #pragma unroll
    for (uint r = 0u; r < 10u; ++r) {
        uint idx = uint(inv_idx[base + r]);
        acc += ((const device float4*)(cat + (ulong)idx * uint(H)))[col4];
    }
    float4 routed_bf = float4(bfloat4(acc));
    float4 sh_v = float4(((const device bfloat4*)(shared + (ulong)tok * uint(H)))[col4]);
    float4 moe_bf = float4(bfloat4(routed_bf + sh_v));
    ulong sbase = (ulong)tok * (uint(STREAMS) * uint(H));
    ulong ibase = (ulong)tok * uint(STREAMS);
    #pragma unroll
    for (uint s = 0u; s < uint(STREAMS); ++s) {
        float cv = float(coef[ibase + s]);
        float4 sv = float4(((const device bfloat4*)(stream + sbase + (ulong)s * uint(H)))[col4]);
        ((device bfloat4*)(out + sbase + (ulong)s * uint(H)))[col4] = bfloat4(sv + moe_bf * cv);
    }
"""

# Multi-buffer float4 gather-sum for prefill (1..8 FP32 contrib buffers, zero mx.concatenate).
# br_packed layout: bits[31:29] = buffer index (0..7), bits[28:0] = row index (< 536M rows).
_SRC_MOE_GATHER_SUM_MULTI8_BF16 = r"""
    uint col4 = thread_position_in_grid.x;
    uint tok = thread_position_in_grid.y;
    uint h4 = uint(H) >> 2;
    if (col4 >= h4) return;
    ulong base = (ulong)tok * 10u;
    float4 acc = float4(0.0f);
    #pragma unroll
    for (uint r = 0u; r < 10u; ++r) {
        uint pk = br_packed[base + r];
        uint bi = pk >> 29u;
        ulong row = (ulong)(pk & 0x1FFFFFFFu);
        const device float* src;
        switch (bi) {
            case 0u: src = c0; break;
            case 1u: src = c1; break;
            case 2u: src = c2; break;
            case 3u: src = c3; break;
            case 4u: src = c4; break;
            case 5u: src = c5; break;
            case 6u: src = c6; break;
            default: src = c7; break;
        }
        acc += ((const device float4*)(src + row * uint(H)))[col4];
    }
    ((device bfloat4*)(out + (ulong)tok * uint(H)))[col4] = bfloat4(acc);
"""

_SRC_MOE_GATHER_SUM_MULTI8_HC_COMBINE = r"""
    uint col4 = thread_position_in_grid.x;
    uint tok = thread_position_in_grid.y;
    uint h4 = uint(H) >> 2;
    if (col4 >= h4) return;
    ulong base = (ulong)tok * 10u;
    float4 acc = float4(0.0f);
    #pragma unroll
    for (uint r = 0u; r < 10u; ++r) {
        uint pk = br_packed[base + r];
        uint bi = pk >> 29u;
        ulong row = (ulong)(pk & 0x1FFFFFFFu);
        const device float* src;
        switch (bi) {
            case 0u: src = c0; break;
            case 1u: src = c1; break;
            case 2u: src = c2; break;
            case 3u: src = c3; break;
            case 4u: src = c4; break;
            case 5u: src = c5; break;
            case 6u: src = c6; break;
            default: src = c7; break;
        }
        acc += ((const device float4*)(src + row * uint(H)))[col4];
    }
    float4 routed_bf = float4(bfloat4(acc));
    float4 sh_v = float4(((const device bfloat4*)(shared + (ulong)tok * uint(H)))[col4]);
    float4 moe_bf = float4(bfloat4(routed_bf + sh_v));
    ulong sbase = (ulong)tok * (uint(STREAMS) * uint(H));
    ulong ibase = (ulong)tok * uint(STREAMS);
    #pragma unroll
    for (uint s = 0u; s < uint(STREAMS); ++s) {
        float cv = float(coef[ibase + s]);
        float4 sv = float4(((const device bfloat4*)(stream + sbase + (ulong)s * uint(H)))[col4]);
        ((device bfloat4*)(out + sbase + (ulong)s * uint(H)))[col4] = bfloat4(sv + moe_bf * cv);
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

# 2 行/スレッド + 128-bit uint4 x ロード + 低レジスタ共有（OUT_I%2==0・K%16==0・LANES<=16 向け、bit 完全一致）
_SRC_GATE_UP_SILU_BLOB_VAR4_2R = (
    r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & (LANES - 1u);
    uint row0 = (threadgroup_position_in_grid.y * ROWS + (tid / LANES)) * 2u;
    if (row0 >= OUT_I) return;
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

    float2 ag0 = float2(0.0f), ag1 = float2(0.0f), ag2 = float2(0.0f), ag3 = float2(0.0f);
    float2 au0 = float2(0.0f), au1 = float2(0.0f), au2 = float2(0.0f), au3 = float2(0.0f);

    uint sw = K >> 3, ss = K >> 4;
    auto gw0 = (const device uint2*)(w_g + (ulong)(row0 + 0u) * sw);
    auto gw1 = (const device uint2*)(w_g + (ulong)(row0 + 1u) * sw);
    const device uint* uw0 = w_u + (ulong)(row0 + 0u) * sw;
    const device uint* uw1 = w_u + (ulong)(row0 + 1u) * sw;
    auto gs0 = s_g + (ulong)(row0 + 0u) * ss;
    auto gs1 = s_g + (ulong)(row0 + 1u) * ss;
    auto us0 = s_u + (ulong)(row0 + 0u) * ss;
    auto us1 = s_u + (ulong)(row0 + 1u) * ss;

    auto xb0 = (const device uint4*)(x + (ulong)t0 * K);
    auto xb1 = (const device uint4*)(x + (ulong)t1 * K);
    auto xb2 = (const device uint4*)(x + (ulong)t2 * K);
    auto xb3 = (const device uint4*)(x + (ulong)t3 * K);

    for (uint g = sub_lane; g < ss; g += LANES) {
        uint k8 = g << 1;
        uint2 gp0 = gw0[g], gp1 = gw1[g];
        uint ux0 = uw0[g << 1], uy0 = uw0[(g << 1) + 1u];
        uint ux1 = uw1[g << 1], uy1 = uw1[(g << 1) + 1u];
        float sg0 = E4M3_LUT[uint(gs0[g])], sg1 = E4M3_LUT[uint(gs1[g])];
        float su0 = E4M3_LUT[uint(us0[g])], su1 = E4M3_LUT[uint(us1[g])];

        #define VT_GU2_TOK(xb, ag, au) { \
            uint4 xa = xb[k8], xb_ = xb[k8 + 1u]; \
            float4 x0 = float4(as_type<bfloat4>(xa.xy)), x1 = float4(as_type<bfloat4>(xa.zw)); \
            float4 x2 = float4(as_type<bfloat4>(xb_.xy)), x3 = float4(as_type<bfloat4>(xb_.zw)); \
            ag.x = fma(sg0, dot(x0, e2m1_lut4_lo(gp0.x)) + dot(x1, e2m1_lut4_hi(gp0.x)) + dot(x2, e2m1_lut4_lo(gp0.y)) + dot(x3, e2m1_lut4_hi(gp0.y)), ag.x); \
            au.x = fma(su0, dot(x0, e2m1_lut4_lo(ux0))   + dot(x1, e2m1_lut4_hi(ux0))   + dot(x2, e2m1_lut4_lo(uy0))   + dot(x3, e2m1_lut4_hi(uy0)),   au.x); \
            ag.y = fma(sg1, dot(x0, e2m1_lut4_lo(gp1.x)) + dot(x1, e2m1_lut4_hi(gp1.x)) + dot(x2, e2m1_lut4_lo(gp1.y)) + dot(x3, e2m1_lut4_hi(gp1.y)), ag.y); \
            au.y = fma(su1, dot(x0, e2m1_lut4_lo(ux1))   + dot(x1, e2m1_lut4_hi(ux1))   + dot(x2, e2m1_lut4_lo(uy1))   + dot(x3, e2m1_lut4_hi(uy1)),   au.y); \
        }
        VT_GU2_TOK(xb0, ag0, au0)
        if (MAX_M >= 2 && m > 1u) VT_GU2_TOK(xb1, ag1, au1)
        if (MAX_M >= 3 && m > 2u) VT_GU2_TOK(xb2, ag2, au2)
        if (MAX_M >= 4 && m > 3u) VT_GU2_TOK(xb3, ag3, au3)
        #undef VT_GU2_TOK
    }
    float gg = (G_RAW != 0) ? gg_raw : (gg_raw * (1.0f / 2688.0f));
    float gu = (G_RAW != 0) ? gu_raw : (gu_raw * (1.0f / 2688.0f));
    #define VT_RED_GU2(ag, au, idx) \
        if (LANES >= 2u)  { ag += simd_shuffle_xor(ag, 1);  au += simd_shuffle_xor(au, 1); } \
        if (LANES >= 4u)  { ag += simd_shuffle_xor(ag, 2);  au += simd_shuffle_xor(au, 2); } \
        if (LANES >= 8u)  { ag += simd_shuffle_xor(ag, 4);  au += simd_shuffle_xor(au, 4); } \
        if (LANES >= 16u) { ag += simd_shuffle_xor(ag, 8);  au += simd_shuffle_xor(au, 8); } \
        if (sub_lane == 0u) { \
            float g0 = float(bfloat16_t(ag.x * gg)), u0 = float(bfloat16_t(au.x * gu)); \
            float g1 = float(bfloat16_t(ag.y * gg)), u1 = float(bfloat16_t(au.y * gu)); \
            out[(ulong)(o0 + idx) * OUT_I + row0 + 0u] = bfloat16_t(float(bfloat16_t(g0 / (1.0f + metal::exp(-g0)))) * u0); \
            out[(ulong)(o0 + idx) * OUT_I + row0 + 1u] = bfloat16_t(float(bfloat16_t(g1 / (1.0f + metal::exp(-g1)))) * u1); \
        }
    VT_RED_GU2(ag0, au0, 0u)
    if (MAX_M >= 2 && m > 1u) { VT_RED_GU2(ag1, au1, 1u) }
    if (MAX_M >= 3 && m > 2u) { VT_RED_GU2(ag2, au2, 2u) }
    if (MAX_M >= 4 && m > 3u) { VT_RED_GU2(ag3, au3, 3u) }
    #undef VT_RED_GU2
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
        #define VT_DN4_TOK(ti, acc) { \
            float4 x0 = float4(xs[ti][k4]), x1 = float4(xs[ti][k4 + 1u]), x2 = float4(xs[ti][k4 + 2u]), x3 = float4(xs[ti][k4 + 3u]); \
            acc.x = fma(s0, dot(x0, e2m1_lut4_lo(p0.x)) + dot(x1, e2m1_lut4_hi(p0.x)) + dot(x2, e2m1_lut4_lo(p0.y)) + dot(x3, e2m1_lut4_hi(p0.y)), acc.x); \
            acc.y = fma(s1, dot(x0, e2m1_lut4_lo(p1.x)) + dot(x1, e2m1_lut4_hi(p1.x)) + dot(x2, e2m1_lut4_lo(p1.y)) + dot(x3, e2m1_lut4_hi(p1.y)), acc.y); \
            acc.z = fma(s2, dot(x0, e2m1_lut4_lo(p2.x)) + dot(x1, e2m1_lut4_hi(p2.x)) + dot(x2, e2m1_lut4_lo(p2.y)) + dot(x3, e2m1_lut4_hi(p2.y)), acc.z); \
            acc.w = fma(s3, dot(x0, e2m1_lut4_lo(p3.x)) + dot(x1, e2m1_lut4_hi(p3.x)) + dot(x2, e2m1_lut4_lo(p3.y)) + dot(x3, e2m1_lut4_hi(p3.y)), acc.w); \
        }
        VT_DN4_TOK(0, a0)
        if (MAX_M >= 2 && m > 1u) VT_DN4_TOK(1, a1)
        if (MAX_M >= 3 && m > 2u) VT_DN4_TOK(2, a2)
        if (MAX_M >= 4 && m > 3u) VT_DN4_TOK(3, a3)
        #undef VT_DN4_TOK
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

# prefill 中〜大規模 span（m>=13）向け 1-blob マルチ expert 並列 simdgroup_matrix<bfloat,8,8> -> float8x8 GEMM:
# - gate+up+SwiGLU を 1 起動に融合（x は tok_idx 直接 gather・mx.take ゼロ・NVFP4 復元バッファ 0 B）
# - down+rw 乗算を 1 起動に融合（BF16 丸め後に FP32 route 重み乗算して直接出力）
# - 8 KB smem オーバーレイ（2 simdgroup = 64 thread、4 TG/core 高占有率）で最大 28 expert を 1 起動並列化
_SRC_GU_SWIGLU_BLOB_GEMM_32 = (
    r"""
    constexpr uint BM = 32u, BN = 32u, BK = 32u, STRIDE = 40u;
    uint tid = thread_position_in_threadgroup.x;
    uint sg = simdgroup_index_in_threadgroup;
    uint tg_n = threadgroup_position_in_grid.x;
    uint tg_ty = threadgroup_position_in_grid.y;

    uint tile_off = meta[0];
    uint data_off = meta[1];
    uint tm_pk = meta[tile_off + tg_ty];
    uint e = tm_pk >> 16;
    uint m0 = (tm_pk & 0xFFFFu) * BM;
    uint o0 = meta[2u + e];
    uint m_e = meta[3u + e] - o0;
    uint n0 = tg_n * BN;
"""
    + _BLOB_SELECT_SRC
    + r"""
    const device uint* w_g = (const device uint*)(blob + (ulong)OFF_WG);
    const device uchar* s_g = blob + (ulong)OFF_SG;
    const device uint* w_u = (const device uint*)(blob + (ulong)OFF_WU);
    const device uchar* s_u = blob + (ulong)OFF_SU;
    float gg_raw = *(const device float*)(blob + (ulong)OFF_GG);
    float gu_raw = *(const device float*)(blob + (ulong)OFF_GU);
    float gg = (G_RAW != 0) ? gg_raw : (gg_raw * (1.0f / 2688.0f));
    float gu = (G_RAW != 0) ? gu_raw : (gu_raw * (1.0f / 2688.0f));

    threadgroup uint smem[2048];
    threadgroup bfloat* sA  = (threadgroup bfloat*)smem;
    threadgroup bfloat* sBG = (threadgroup bfloat*)(smem + 640);
    threadgroup bfloat* sBU = (threadgroup bfloat*)(smem + 1280);

    simdgroup_matrix<float, 8, 8> accG[4][2], accU[4][2];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            accG[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            accU[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint sg_c = sg * 16u;
    uint k_u32 = uint(K) >> 3;
    uint k_s = uint(K) >> 4;

    uint a_r0 = tid >> 2;
    uint a_col = (tid & 3u) << 3;
    bool av0 = (m0 + a_r0) < m_e;
    bool av1 = (m0 + a_r0 + 16u) < m_e;
    ulong ab0 = av0 ? ((ulong)meta[data_off + o0 + m0 + a_r0] * uint(K) + a_col) : 0ul;
    ulong ab1 = av1 ? ((ulong)meta[data_off + o0 + m0 + a_r0 + 16u] * uint(K) + a_col) : 0ul;

    bool is_up = (tid >= 32u);
    uint b_row = tid & 31u;
    bool b_valid = (n0 + b_row) < uint(OUT_I);
    ulong bw_b = (ulong)(n0 + b_row) * k_u32;
    ulong bs_b = (ulong)(n0 + b_row) * k_s;
    const device uint* w_ptr = is_up ? w_u : w_g;
    const device uchar* s_ptr = is_up ? s_u : s_g;
    float g_eff = is_up ? gu : gg;
    threadgroup bfloat* dstB = (is_up ? sBU : sBG) + b_row * STRIDE;

    for (uint k = 0u; k < uint(K); k += BK) {
        *(threadgroup uint4*)(sA + a_r0 * STRIDE + a_col) = av0 ? *(const device uint4*)(x + ab0 + k) : uint4(0);
        *(threadgroup uint4*)(sA + (a_r0 + 16u) * STRIDE + a_col) = av1 ? *(const device uint4*)(x + ab1 + k) : uint4(0);

        if (b_valid) {
            ulong uo = bw_b + (k >> 3);
            ulong so = bs_b + (k >> 4);
            uint w0 = w_ptr[uo], w1 = w_ptr[uo + 1u], w2 = w_ptr[uo + 2u], w3 = w_ptr[uo + 3u];
            float sc0 = E4M3_LUT[uint(s_ptr[so])] * g_eff;
            float sc1 = E4M3_LUT[uint(s_ptr[so + 1u])] * g_eff;
            *(threadgroup bfloat4*)(dstB +  0) = bfloat4(bfloat(E2M1_LUT[w0&15u]*sc0), bfloat(E2M1_LUT[(w0>>4)&15u]*sc0), bfloat(E2M1_LUT[(w0>>8)&15u]*sc0), bfloat(E2M1_LUT[(w0>>12)&15u]*sc0));
            *(threadgroup bfloat4*)(dstB +  4) = bfloat4(bfloat(E2M1_LUT[(w0>>16)&15u]*sc0), bfloat(E2M1_LUT[(w0>>20)&15u]*sc0), bfloat(E2M1_LUT[(w0>>24)&15u]*sc0), bfloat(E2M1_LUT[(w0>>28)&15u]*sc0));
            *(threadgroup bfloat4*)(dstB +  8) = bfloat4(bfloat(E2M1_LUT[w1&15u]*sc0), bfloat(E2M1_LUT[(w1>>4)&15u]*sc0), bfloat(E2M1_LUT[(w1>>8)&15u]*sc0), bfloat(E2M1_LUT[(w1>>12)&15u]*sc0));
            *(threadgroup bfloat4*)(dstB + 12) = bfloat4(bfloat(E2M1_LUT[(w1>>16)&15u]*sc0), bfloat(E2M1_LUT[(w1>>20)&15u]*sc0), bfloat(E2M1_LUT[(w1>>24)&15u]*sc0), bfloat(E2M1_LUT[(w1>>28)&15u]*sc0));
            *(threadgroup bfloat4*)(dstB + 16) = bfloat4(bfloat(E2M1_LUT[w2&15u]*sc1), bfloat(E2M1_LUT[(w2>>4)&15u]*sc1), bfloat(E2M1_LUT[(w2>>8)&15u]*sc1), bfloat(E2M1_LUT[(w2>>12)&15u]*sc1));
            *(threadgroup bfloat4*)(dstB + 20) = bfloat4(bfloat(E2M1_LUT[(w2>>16)&15u]*sc1), bfloat(E2M1_LUT[(w2>>20)&15u]*sc1), bfloat(E2M1_LUT[(w2>>24)&15u]*sc1), bfloat(E2M1_LUT[(w2>>28)&15u]*sc1));
            *(threadgroup bfloat4*)(dstB + 24) = bfloat4(bfloat(E2M1_LUT[w3&15u]*sc1), bfloat(E2M1_LUT[(w3>>4)&15u]*sc1), bfloat(E2M1_LUT[(w3>>8)&15u]*sc1), bfloat(E2M1_LUT[(w3>>12)&15u]*sc1));
            *(threadgroup bfloat4*)(dstB + 28) = bfloat4(bfloat(E2M1_LUT[(w3>>16)&15u]*sc1), bfloat(E2M1_LUT[(w3>>20)&15u]*sc1), bfloat(E2M1_LUT[(w3>>24)&15u]*sc1), bfloat(E2M1_LUT[(w3>>28)&15u]*sc1));
        } else {
            *(threadgroup uint4*)(dstB +  0) = uint4(0);
            *(threadgroup uint4*)(dstB +  8) = uint4(0);
            *(threadgroup uint4*)(dstB + 16) = uint4(0);
            *(threadgroup uint4*)(dstB + 24) = uint4(0);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_matrix<bfloat, 8, 8> ma[4], mbg[2], mbu[2];
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) simdgroup_load(ma[i], sA + (i * 8u) * STRIDE + kk, STRIDE);
            simdgroup_load(mbg[0], sBG + (sg_c + 0u) * STRIDE + kk, STRIDE, 0, true);
            simdgroup_load(mbg[1], sBG + (sg_c + 8u) * STRIDE + kk, STRIDE, 0, true);
            simdgroup_load(mbu[0], sBU + (sg_c + 0u) * STRIDE + kk, STRIDE, 0, true);
            simdgroup_load(mbu[1], sBU + (sg_c + 8u) * STRIDE + kk, STRIDE, 0, true);
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                simdgroup_multiply_accumulate(accG[i][0], ma[i], mbg[0], accG[i][0]);
                simdgroup_multiply_accumulate(accG[i][1], ma[i], mbg[1], accG[i][1]);
                simdgroup_multiply_accumulate(accU[i][0], ma[i], mbu[0], accU[i][0]);
                simdgroup_multiply_accumulate(accU[i][1], ma[i], mbu[1], accU[i][1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sG = (threadgroup float*)smem;
    threadgroup float* sU = (threadgroup float*)(smem + 1024);
    for (uint i = 0u; i < 4u; ++i) {
        for (uint j = 0u; j < 2u; ++j) {
            simdgroup_store(accG[i][j], sG + (i * 8u) * BN + (sg_c + j * 8u), BN);
            simdgroup_store(accU[i][j], sU + (i * 8u) * BN + (sg_c + j * 8u), BN);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < BM * BN; idx += 64u) {
        uint r = idx >> 5u;
        uint c = idx & 31u;
        if (m0 + r < m_e && n0 + c < uint(OUT_I)) {
            float gv = float(bfloat16_t(sG[idx]));
            float uv = float(bfloat16_t(sU[idx]));
            float sv = float(bfloat16_t(gv / (1.0f + metal::exp(-gv))));
            out[(ulong)(o0 + m0 + r) * uint(OUT_I) + (n0 + c)] = bfloat16_t(sv * uv);
        }
    }
"""
)

_SRC_DOWN_RW_BLOB_GEMM_32 = (
    r"""
    constexpr uint BM = 32u, BN = 64u, BK = 32u, STRIDE = 40u;
    uint tid = thread_position_in_threadgroup.x;
    uint sg = simdgroup_index_in_threadgroup;
    uint tg_n = threadgroup_position_in_grid.x;
    uint tg_ty = threadgroup_position_in_grid.y;

    uint tile_off = meta[0];
    uint data_off = meta[1];
    uint tm_pk = meta[tile_off + tg_ty];
    uint e = tm_pk >> 16;
    uint m0 = (tm_pk & 0xFFFFu) * BM;
    uint o0 = meta[2u + e];
    uint m_e = meta[3u + e] - o0;
    uint n0 = tg_n * BN;
"""
    + _BLOB_SELECT_SRC
    + r"""
    const device uint* w_d = (const device uint*)(blob + (ulong)OFF_WD);
    const device uchar* s_d = blob + (ulong)OFF_SD;
    float gd_raw = *(const device float*)(blob + (ulong)OFF_GD);
    float gd = (G_RAW != 0) ? gd_raw : (gd_raw * (1.0f / 2688.0f));

    threadgroup uint smem[2048];
    threadgroup bfloat* sA = (threadgroup bfloat*)smem;
    threadgroup bfloat* sB = (threadgroup bfloat*)(smem + 640);

    simdgroup_matrix<float, 8, 8> acc[4][4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint sg_c = sg * 32u;
    uint k_u32 = uint(K) >> 3;
    uint k_s = uint(K) >> 4;

    uint a_r0 = tid >> 2;
    uint a_col = (tid & 3u) << 3;
    bool av0 = (m0 + a_r0) < m_e;
    bool av1 = (m0 + a_r0 + 16u) < m_e;
    ulong ab0 = (ulong)(o0 + m0 + a_r0) * uint(K) + a_col;
    ulong ab1 = (ulong)(o0 + m0 + a_r0 + 16u) * uint(K) + a_col;

    uint b_row = tid;
    bool b_valid = (n0 + b_row) < uint(OUT_H);
    ulong bw_b = (ulong)(n0 + b_row) * k_u32;
    ulong bs_b = (ulong)(n0 + b_row) * k_s;

    for (uint k = 0u; k < uint(K); k += BK) {
        *(threadgroup uint4*)(sA + a_r0 * STRIDE + a_col) = av0 ? *(const device uint4*)(x + ab0 + k) : uint4(0);
        *(threadgroup uint4*)(sA + (a_r0 + 16u) * STRIDE + a_col) = av1 ? *(const device uint4*)(x + ab1 + k) : uint4(0);

        threadgroup bfloat* dstB = sB + b_row * STRIDE;
        if (b_valid) {
            ulong uo = bw_b + (k >> 3);
            ulong so = bs_b + (k >> 4);
            uint w0 = w_d[uo], w1 = w_d[uo + 1u], w2 = w_d[uo + 2u], w3 = w_d[uo + 3u];
            float sc0 = E4M3_LUT[uint(s_d[so])] * gd;
            float sc1 = E4M3_LUT[uint(s_d[so + 1u])] * gd;
            *(threadgroup bfloat4*)(dstB +  0) = bfloat4(bfloat(E2M1_LUT[w0&15u]*sc0), bfloat(E2M1_LUT[(w0>>4)&15u]*sc0), bfloat(E2M1_LUT[(w0>>8)&15u]*sc0), bfloat(E2M1_LUT[(w0>>12)&15u]*sc0));
            *(threadgroup bfloat4*)(dstB +  4) = bfloat4(bfloat(E2M1_LUT[(w0>>16)&15u]*sc0), bfloat(E2M1_LUT[(w0>>20)&15u]*sc0), bfloat(E2M1_LUT[(w0>>24)&15u]*sc0), bfloat(E2M1_LUT[(w0>>28)&15u]*sc0));
            *(threadgroup bfloat4*)(dstB +  8) = bfloat4(bfloat(E2M1_LUT[w1&15u]*sc0), bfloat(E2M1_LUT[(w1>>4)&15u]*sc0), bfloat(E2M1_LUT[(w1>>8)&15u]*sc0), bfloat(E2M1_LUT[(w1>>12)&15u]*sc0));
            *(threadgroup bfloat4*)(dstB + 12) = bfloat4(bfloat(E2M1_LUT[(w1>>16)&15u]*sc0), bfloat(E2M1_LUT[(w1>>20)&15u]*sc0), bfloat(E2M1_LUT[(w1>>24)&15u]*sc0), bfloat(E2M1_LUT[(w1>>28)&15u]*sc0));
            *(threadgroup bfloat4*)(dstB + 16) = bfloat4(bfloat(E2M1_LUT[w2&15u]*sc1), bfloat(E2M1_LUT[(w2>>4)&15u]*sc1), bfloat(E2M1_LUT[(w2>>8)&15u]*sc1), bfloat(E2M1_LUT[(w2>>12)&15u]*sc1));
            *(threadgroup bfloat4*)(dstB + 20) = bfloat4(bfloat(E2M1_LUT[(w2>>16)&15u]*sc1), bfloat(E2M1_LUT[(w2>>20)&15u]*sc1), bfloat(E2M1_LUT[(w2>>24)&15u]*sc1), bfloat(E2M1_LUT[(w2>>28)&15u]*sc1));
            *(threadgroup bfloat4*)(dstB + 24) = bfloat4(bfloat(E2M1_LUT[w3&15u]*sc1), bfloat(E2M1_LUT[(w3>>4)&15u]*sc1), bfloat(E2M1_LUT[(w3>>8)&15u]*sc1), bfloat(E2M1_LUT[(w3>>12)&15u]*sc1));
            *(threadgroup bfloat4*)(dstB + 28) = bfloat4(bfloat(E2M1_LUT[(w3>>16)&15u]*sc1), bfloat(E2M1_LUT[(w3>>20)&15u]*sc1), bfloat(E2M1_LUT[(w3>>24)&15u]*sc1), bfloat(E2M1_LUT[(w3>>28)&15u]*sc1));
        } else {
            *(threadgroup uint4*)(dstB +  0) = uint4(0);
            *(threadgroup uint4*)(dstB +  8) = uint4(0);
            *(threadgroup uint4*)(dstB + 16) = uint4(0);
            *(threadgroup uint4*)(dstB + 24) = uint4(0);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_matrix<bfloat, 8, 8> ma[4], mb[4];
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) simdgroup_load(ma[i], sA + (i * 8u) * STRIDE + kk, STRIDE);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) simdgroup_load(mb[j], sB + (sg_c + j * 8u) * STRIDE + kk, STRIDE, 0, true);
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sC = (threadgroup float*)smem;
    for (uint i = 0u; i < 4u; ++i) {
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_store(acc[i][j], sC + (i * 8u) * BN + (sg_c + j * 8u), BN);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < BM * BN; idx += 64u) {
        uint r = idx >> 6u;
        uint c = idx & 63u;
        if (m0 + r < m_e && n0 + c < uint(OUT_H)) {
            float rw_v = as_type<float>(meta[data_off + o0 + m0 + r]);
            out[(ulong)(o0 + m0 + r) * uint(OUT_H) + (n0 + c)] = float(bfloat16_t(sC[idx])) * rw_v;
        }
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


_BLOB_TPL_CACHE: dict[tuple[int, int, bool], tuple[Any, Any, int, int, int, int, int, bool, bool]] = {}


def _get_blob_tpl(lay: Any, max_m_t: int, use_var4: bool) -> tuple[Any, Any, int, int, int, int, int, bool, bool]:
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
    use_gu_2r = False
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
        use_gu_2r = use_var4 and inter % 2 == 0 and hidden % 16 == 0 and l_gu <= 16
        use_4r_tgx = use_var4 and hidden % 4 == 0 and inter <= 1024 and l_dn <= 16
        dn_gy = -(-(hidden // 4) // r_dn) if use_4r_tgx else -(-hidden // r_dn)
    gu_gy = -(-(inter // 2) // r_gu) if use_gu_2r else -(-inter // r_gu)
    res = (tpl_gu, tpl_dn, inter, hidden, gu_gy, dn_gy, r_dn, use_4r_tgx, use_gu_2r)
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
    tpl_gu, tpl_dn, inter, hidden, gu_gy, dn_gy, _r_dn, _, _ = _get_blob_tpl(lay, 0, False)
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
    global _k_gu_blob_var4, _k_gu_blob_var4_2r, _k_dn_blob_var4, _k_dn_blob_var4_4r_tgx, _k_gu_blob_var, _k_dn_blob_var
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
            _k_gu_blob_var4_2r = mx.fast.metal_kernel(
                name="vt_nvfp4_gate_up_silu_blob_var4_2r",
                input_names=["x", "meta", *blob_names],
                output_names=["out"],
                source=_SRC_GATE_UP_SILU_BLOB_VAR4_2R,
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
    tpl_gu, tpl_dn, inter, hidden, gu_gy, dn_gy, _r_dn, use_4r_tgx, use_gu_2r = _get_blob_tpl(lay, max_m_t, use_var4)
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
    gu_kern = _k_gu_blob_var4_2r if (use_gu_2r and _k_gu_blob_var4_2r is not None) else k_gu
    mid: mx.array = gu_kern(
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


BLOB_GEMM_MAX_M = 65536  # prefill 1-blob/arena simdgroup_matrix<bfloat,8,8> GEMM (beats deq+matmul through M=2048+)


def supported_blob_gemm(hidden: int, inter: int) -> bool:
    """prefill 向け 1-blob NVFP4 bfloat8x8 GEMM に対応するか（hidden/inter が 32 の倍数かつ Metal GPU）。"""
    return (
        hidden >= 32
        and inter >= 32
        and hidden % 32 == 0
        and inter % 32 == 0
        and mx.default_device().type == mx.DeviceType.gpu
    )


def expert_ffn_weighted_blob_gemm_batch(
    x_contig: mx.array,
    meta_gu_u32: mx.array,
    meta_dn_u32: mx.array,
    blks: list[Any],
    *,
    n_tiles: int,
    m_tot: int,
) -> mx.array:
    """1..28 本の prefill expert（1-blob `_Block`）を 2 回の simdgroup_matrix<bfloat,8,8> 起動で並列実行し FP32[M_tot, H] を返す。"""
    global _k_gu_blob_gemm32, _k_dn_blob_gemm32
    if _k_gu_blob_gemm32 is None:
        blob_names = [f"b{i}" for i in range(BLOB_MULTI_EXP)]
        _k_gu_blob_gemm32 = mx.fast.metal_kernel(
            name="vt_nvfp4_gu_swiglu_blob_gemm32",
            input_names=["x", "meta", *blob_names],
            output_names=["out"],
            source=_SRC_GU_SWIGLU_BLOB_GEMM_32,
            header=_HEADER,
        )
        _k_dn_blob_gemm32 = mx.fast.metal_kernel(
            name="vt_nvfp4_down_rw_blob_gemm32",
            input_names=["x", "meta", *blob_names],
            output_names=["out"],
            source=_SRC_DOWN_RW_BLOB_GEMM_32,
            header=_HEADER,
        )
    k_exp = len(blks)
    if not (1 <= k_exp <= BLOB_MULTI_EXP) or n_tiles < 1 or m_tot < 1:
        raise ValueError("expert_ffn_weighted_blob_gemm_batch: invalid batch size")
    lay = blks[0].blob_layout
    if lay is None or any(blk.blob is None or (blk.blob_layout is not lay and blk.blob_layout != lay) for blk in blks):
        raise ValueError("expert_ffn_weighted_blob_gemm_batch: all blocks must share a packed blob layout")
    inter = lay.w_shapes["gate"][0]
    hidden = lay.w_shapes["down"][0]
    if not supported_blob_gemm(hidden, inter) or lay.w_shapes["gate"][1] * 8 != hidden or lay.w_shapes["down"][1] * 8 != inter:
        raise ValueError("expert_ffn_weighted_blob_gemm_batch: unsupported shape")
    off_gg, off_gu, off_gd = lay.g_offsets()
    g_raw = 1 if lay.g_is_raw else 0
    tpl_gu = [
        ("OUT_I", inter), ("K", hidden),
        ("OFF_WG", lay.off_wg), ("OFF_SG", lay.off_sg),
        ("OFF_WU", lay.off_wu), ("OFF_SU", lay.off_su),
        ("OFF_GG", off_gg), ("OFF_GU", off_gu), ("G_RAW", g_raw),
    ]
    tpl_dn = [
        ("OUT_H", hidden), ("K", inter),
        ("OFF_WD", lay.off_wd), ("OFF_SD", lay.off_sd),
        ("OFF_GD", off_gd), ("G_RAW", g_raw),
    ]
    blobs: list[mx.array] = [blk.blob for blk in blks]
    if k_exp < BLOB_MULTI_EXP:
        blobs.extend([blobs[0]] * (BLOB_MULTI_EXP - k_exp))
    mid: mx.array = _k_gu_blob_gemm32(
        inputs=[x_contig, meta_gu_u32, *blobs],
        template=tpl_gu,
        grid=(-(-inter // 32) * 64, n_tiles, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(m_tot, inter)],
        output_dtypes=[mx.bfloat16],
    )[0]
    out: mx.array = _k_dn_blob_gemm32(
        inputs=[mid, meta_dn_u32, *blobs],
        template=tpl_dn,
        grid=(-(-hidden // 64) * 64, n_tiles, 1),
        threadgroup=(64, 1, 1),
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


def moe_gather_sum_cat_bf16(cat: mx.array, inv_idx: mx.array, n_tokens: int) -> mx.array:
    """prefill 向け: 単一 FP32 配列 `cat[M, H]` から logical ID 昇順（r=0..9）で float4 直接加算し BF16[N, H] を返す。"""
    global _k_gather_sum_cat
    if _k_gather_sum_cat is None:
        _k_gather_sum_cat = mx.fast.metal_kernel(
            name="vt_moe_gather_sum_cat_bf16",
            input_names=["cat", "inv_idx"],
            output_names=["out"],
            source=_SRC_MOE_GATHER_SUM_CAT_BF16,
        )
    h = int(cat.shape[1])
    out: mx.array = _k_gather_sum_cat(
        inputs=[mx.contiguous(cat), mx.contiguous(inv_idx)],
        template=[("H", h)],
        grid=(h // 4, n_tokens, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n_tokens, h)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out


def moe_gather_sum_cat_hc_combine(
    cat: mx.array,
    inv_idx: mx.array,
    shared: mx.array,
    stream: mx.array,
    coef: mx.array,
    n_tokens: int,
    streams: int,
) -> mx.array:
    """prefill 向け: `cat[M, H]` の top-10 直接加算＋`shared` 加算＋`hc_combine` を float4 1 カーネル融合（mx.take ゼロ）。"""
    global _k_gather_sum_cat_hc
    if _k_gather_sum_cat_hc is None:
        _k_gather_sum_cat_hc = mx.fast.metal_kernel(
            name="vt_moe_gather_sum_cat_hc_combine",
            input_names=["cat", "inv_idx", "shared", "stream", "coef"],
            output_names=["out"],
            source=_SRC_MOE_GATHER_SUM_CAT_HC_COMBINE,
        )
    h = int(cat.shape[1])
    out: mx.array = _k_gather_sum_cat_hc(
        inputs=[mx.contiguous(cat), mx.contiguous(inv_idx), mx.contiguous(shared), mx.contiguous(stream), mx.contiguous(coef)],
        template=[("H", h), ("STREAMS", streams)],
        grid=(h // 4, n_tokens, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n_tokens, streams * h)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out


def moe_gather_sum_multi8_bf16(
    contribs: list[mx.array],
    br_packed: mx.array,
    n_tokens: int,
) -> mx.array:
    """Prefill multi-buffer float4 top-10 sum across 1..8 FP32 buffers without `mx.concatenate`."""
    global _k_gather_sum_multi8
    if _k_gather_sum_multi8 is None:
        _k_gather_sum_multi8 = mx.fast.metal_kernel(
            name="vt_moe_gather_sum_multi8_bf16",
            input_names=["c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7", "br_packed"],
            output_names=["out"],
            source=_SRC_MOE_GATHER_SUM_MULTI8_BF16,
        )
    if not (1 <= len(contribs) <= 8):
        raise ValueError("moe_gather_sum_multi8_bf16 expects 1..8 contrib buffers")
    h = int(contribs[0].shape[1])
    padded = [mx.contiguous(c) for c in contribs]
    while len(padded) < 8:
        padded.append(padded[0])
    out: mx.array = _k_gather_sum_multi8(
        inputs=[*padded, mx.contiguous(br_packed)],
        template=[("H", h)],
        grid=(h // 4, n_tokens, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n_tokens, h)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out


def moe_gather_sum_multi8_hc_combine(
    contribs: list[mx.array],
    br_packed: mx.array,
    shared: mx.array,
    stream: mx.array,
    coef: mx.array,
    n_tokens: int,
    streams: int,
) -> mx.array:
    """Prefill multi-buffer float4 top-10 sum + shared + hc_combine across 1..8 FP32 buffers without `mx.concatenate`."""
    global _k_gather_sum_multi8_hc
    if _k_gather_sum_multi8_hc is None:
        _k_gather_sum_multi8_hc = mx.fast.metal_kernel(
            name="vt_moe_gather_sum_multi8_hc_combine",
            input_names=["c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7", "br_packed", "shared", "stream", "coef"],
            output_names=["out"],
            source=_SRC_MOE_GATHER_SUM_MULTI8_HC_COMBINE,
        )
    if not (1 <= len(contribs) <= 8):
        raise ValueError("moe_gather_sum_multi8_hc_combine expects 1..8 contrib buffers")
    h = int(contribs[0].shape[1])
    padded = [mx.contiguous(c) for c in contribs]
    while len(padded) < 8:
        padded.append(padded[0])
    out: mx.array = _k_gather_sum_multi8_hc(
        inputs=[*padded, mx.contiguous(br_packed), mx.contiguous(shared), mx.contiguous(stream), mx.contiguous(coef)],
        template=[("H", h), ("STREAMS", streams)],
        grid=(h // 4, n_tokens, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n_tokens, streams * h)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out


_ARENA_TPL_CACHE: dict[tuple[int, int, int, int, int, bool], tuple[Any, Any, int, int, int, int, bool, bool, bool]] = {}


def _get_arena_tpl(
    lay: Any,
    max_m_t: int,
    max_p: int,
    chunk_shift: int,
    slot_stride: int,
    use_var4: bool,
) -> tuple[Any, Any, int, int, int, int, bool, bool, bool]:
    key = (id(lay), max_m_t, max_p, chunk_shift, slot_stride, use_var4)
    hit = _ARENA_TPL_CACHE.get(key)
    if hit is not None:
        return hit
    inter = lay.w_shapes["gate"][0]
    hidden = lay.w_shapes["down"][0]
    if not supported(max(1, max_m_t), hidden, inter) or lay.w_shapes["gate"][1] * 8 != hidden or lay.w_shapes["down"][1] * 8 != inter:
        raise ValueError("expert_ffn_weighted_arena_gpu: unsupported shape")
    l_gu = _choose_nvfp4_lanes(hidden)
    r_gu = 128 // l_gu
    l_dn = _choose_nvfp4_lanes(inter)
    r_dn = 128 // l_dn
    off_gg, off_gu, off_gd = lay.g_offsets()
    g_raw = 1 if lay.g_is_raw else 0
    tpl_gu = [
        ("MAX_M", max_m_t), ("MAX_P", max_p), ("CHUNK_SHIFT", chunk_shift), ("SLOT_STRIDE", slot_stride),
        ("OUT_I", inter), ("K", hidden), ("ROWS", r_gu), ("LANES", l_gu),
        ("OFF_WG", lay.off_wg), ("OFF_SG", lay.off_sg),
        ("OFF_WU", lay.off_wu), ("OFF_SU", lay.off_su),
        ("OFF_GG", off_gg), ("OFF_GU", off_gu), ("G_RAW", g_raw),
    ]
    tpl_dn = [
        ("MAX_M", max_m_t), ("MAX_P", max_p), ("CHUNK_SHIFT", chunk_shift), ("SLOT_STRIDE", slot_stride),
        ("OUT_H", hidden), ("K", inter), ("ROWS", r_dn), ("LANES", l_dn),
        ("OFF_WD", lay.off_wd), ("OFF_SD", lay.off_sd),
        ("OFF_GD", off_gd), ("G_RAW", g_raw),
    ]
    use_gu_2r = use_var4 and inter % 2 == 0 and hidden % 16 == 0 and l_gu <= 16
    use_4r_tgx = use_var4 and hidden % 4 == 0 and inter <= 1024 and l_dn <= 16
    use_2r_tgx = (not use_var4) and max_m_t <= 8 and hidden % 2 == 0 and inter <= 1024 and l_dn <= 16
    gu_gy = -(-(inter // 2) // r_gu) if use_gu_2r else -(-inter // r_gu)
    if use_4r_tgx:
        dn_gy = -(-(hidden // 4) // r_dn)
    elif use_2r_tgx:
        dn_gy = -(-(hidden // 2) // r_dn)
    else:
        dn_gy = -(-hidden // r_dn)
    res = (tpl_gu, tpl_dn, inter, hidden, gu_gy, dn_gy, use_gu_2r, use_4r_tgx, use_2r_tgx)
    if len(_ARENA_TPL_CACHE) < 64:
        _ARENA_TPL_CACHE[key] = res
    return res


def expert_ffn_weighted_arena_gpu(
    x_contig: mx.array,
    plan_u32: mx.array,
    chunks16: list[mx.array],
    layout: Any,
    *,
    chunk_shift: int,
    slot_stride: int,
    max_p: int,
    max_m: int,
    k_dispatch: int | None = None,
    out_rows: int | None = None,
) -> mx.array:
    """統一 Metal アリーナ（16 チャンク）と GPU 計画 `plan_u32` から全常駐（または欠損）expert の FFN 寄与を 2 起動で計算する。"""
    global _k_gu_arena_var4, _k_gu_arena_var4_2r, _k_dn_arena_var4, _k_dn_arena_var4_4r_tgx
    global _k_gu_arena_var, _k_dn_arena_var, _k_dn_arena_var_2r_tgx
    if len(chunks16) != ARENA_MAX_CHUNKS:
        raise ValueError(f"expert_ffn_weighted_arena_gpu expects {ARENA_MAX_CHUNKS} chunk arrays")
    if not (1 <= max_m <= MAX_TOKENS):
        raise ValueError("expert_ffn_weighted_arena_gpu: invalid max_m")
    use_var4 = max_m <= 4
    chunk_names = [f"c{i}" for i in range(ARENA_MAX_CHUNKS)]
    if use_var4:
        if _k_gu_arena_var4 is None:
            _k_gu_arena_var4 = mx.fast.metal_kernel(
                name="vt_nvfp4_gu_arena_var4",
                input_names=["x", "plan", *chunk_names],
                output_names=["out"],
                source=_SRC_GU_ARENA_VAR4,
                header=_HEADER,
            )
            _k_gu_arena_var4_2r = mx.fast.metal_kernel(
                name="vt_nvfp4_gu_arena_var4_2r",
                input_names=["x", "plan", *chunk_names],
                output_names=["out"],
                source=_SRC_GU_ARENA_VAR4_2R,
                header=_HEADER,
            )
            _k_dn_arena_var4 = mx.fast.metal_kernel(
                name="vt_nvfp4_dn_arena_var4",
                input_names=["x", "plan", *chunk_names],
                output_names=["out"],
                source=_SRC_DN_ARENA_VAR4,
                header=_HEADER,
            )
            _k_dn_arena_var4_4r_tgx = mx.fast.metal_kernel(
                name="vt_nvfp4_dn_arena_var4_4r_tgx",
                input_names=["x", "plan", *chunk_names],
                output_names=["out"],
                source=_SRC_DN_ARENA_VAR4_4R_TGX,
                header=_HEADER,
            )
        k_gu, k_dn = _k_gu_arena_var4, _k_dn_arena_var4
    else:
        if _k_gu_arena_var is None:
            _k_gu_arena_var = mx.fast.metal_kernel(
                name="vt_nvfp4_gu_arena_var",
                input_names=["x", "plan", *chunk_names],
                output_names=["out"],
                source=_SRC_GU_ARENA_VAR,
                header=_HEADER,
            )
            _k_dn_arena_var = mx.fast.metal_kernel(
                name="vt_nvfp4_dn_arena_var",
                input_names=["x", "plan", *chunk_names],
                output_names=["out"],
                source=_SRC_DN_ARENA_VAR,
                header=_HEADER,
            )
            _k_dn_arena_var_2r_tgx = mx.fast.metal_kernel(
                name="vt_nvfp4_dn_arena_var_2r_tgx",
                input_names=["x", "plan", *chunk_names],
                output_names=["out"],
                source=_SRC_DN_ARENA_VAR_2R_TGX,
                header=_HEADER,
            )
        k_gu, k_dn = _k_gu_arena_var, _k_dn_arena_var
    max_m_t = max_m if use_var4 else _bucket_max_m(max_m)
    tpl_gu, tpl_dn, inter, hidden, gu_gy, dn_gy, use_gu_2r, use_4r_tgx, use_2r_tgx = _get_arena_tpl(
        layout, max_m_t, max_p, chunk_shift, slot_stride, use_var4
    )
    kz = max_p if k_dispatch is None else int(k_dispatch)
    rows = max_p if out_rows is None else int(out_rows)
    gu_kern = _k_gu_arena_var4_2r if (use_gu_2r and _k_gu_arena_var4_2r is not None) else k_gu
    mid: mx.array = gu_kern(
        inputs=[x_contig, plan_u32, *chunks16],
        template=tpl_gu,
        grid=(128, gu_gy, kz),
        threadgroup=(128, 1, 1),
        output_shapes=[(rows, inter)],
        output_dtypes=[mx.bfloat16],
    )[0]
    if use_4r_tgx and _k_dn_arena_var4_4r_tgx is not None:
        dn_kern = _k_dn_arena_var4_4r_tgx
    elif use_2r_tgx and _k_dn_arena_var_2r_tgx is not None:
        dn_kern = _k_dn_arena_var_2r_tgx
    else:
        dn_kern = k_dn
    out: mx.array = dn_kern(
        inputs=[mid, plan_u32, *chunks16],
        template=tpl_dn,
        grid=(128, dn_gy, kz),
        threadgroup=(128, 1, 1),
        output_shapes=[(rows, hidden)],
        output_dtypes=[mx.float32],
    )[0]
    return out


def moe_gather_sum_arena_hc_combine(
    res_contribs: mx.array,
    plan_u32: mx.array,
    shared: mx.array,
    stream: mx.array,
    coef: mx.array,
    n_tokens: int,
    streams: int,
    max_p: int,
) -> mx.array:
    """hit 層向け GPU 自律 combine: `plan[1]==0` のとき `res_contribs` + `shared` + `hc_combine` を 1 起動完結。"""
    global _k_gather_sum_arena_hc
    if _k_gather_sum_arena_hc is None:
        _k_gather_sum_arena_hc = mx.fast.metal_kernel(
            name="vt_moe_gather_sum_arena_hc_combine",
            input_names=["res_contribs", "plan", "shared", "stream", "coef"],
            output_names=["out"],
            source=_SRC_MOE_GATHER_SUM_ARENA_HC_COMBINE,
        )
    h = int(res_contribs.shape[1])
    out: mx.array = _k_gather_sum_arena_hc(
        inputs=[res_contribs, plan_u32, mx.contiguous(shared), mx.contiguous(stream), mx.contiguous(coef)],
        template=[("H", h), ("STREAMS", streams), ("MAX_P", max_p)],
        grid=(h // 4, n_tokens, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n_tokens, streams * h)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out


def moe_gather_sum_arena_miss_hc_combine(
    res_contribs: mx.array,
    miss_contribs: mx.array,
    plan_u32: mx.array,
    miss_pair_idx_u32: mx.array,
    shared: mx.array,
    stream: mx.array,
    coef: mx.array,
    n_tokens: int,
    streams: int,
    max_p: int,
) -> mx.array:
    """miss 層向け 1 起動マージ: `res_contribs` + `miss_contribs` を logical ID 昇順加算し `shared` + `hc_combine` を完結。"""
    global _k_gather_sum_arena_miss_hc
    if _k_gather_sum_arena_miss_hc is None:
        _k_gather_sum_arena_miss_hc = mx.fast.metal_kernel(
            name="vt_moe_gather_sum_arena_miss_hc_combine",
            input_names=["res_contribs", "miss_contribs", "plan", "miss_pair_idx", "shared", "stream", "coef"],
            output_names=["out"],
            source=_SRC_MOE_GATHER_SUM_ARENA_MISS_HC_COMBINE,
        )
    h = int(res_contribs.shape[1])
    out: mx.array = _k_gather_sum_arena_miss_hc(
        inputs=[
            res_contribs,
            miss_contribs,
            plan_u32,
            mx.contiguous(miss_pair_idx_u32),
            mx.contiguous(shared),
            mx.contiguous(stream),
            mx.contiguous(coef),
        ],
        template=[("H", h), ("STREAMS", streams), ("MAX_P", max_p)],
        grid=(h // 4, n_tokens, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n_tokens, streams * h)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out


def _to_arena_var_src(src: str) -> str:
    old_meta = "    uint data_off = meta[0];\n    uint o0 = meta[1u + e];\n    uint m = meta[2u + e] - o0;"
    new_meta = "    uint data_off = meta[1];\n    uint o0 = meta[2u + e];\n    uint m = meta[3u + e] - o0;"
    assert _BLOB_SELECT_SRC in src and old_meta in src
    return src.replace(_BLOB_SELECT_SRC, _arena_select_from("meta[meta[0] + e]")).replace(old_meta, new_meta)


def _to_arena_gemm_src(src: str) -> str:
    old_offs = "    uint o0 = meta[2u + e];\n    uint m_e = meta[3u + e] - o0;"
    new_offs = "    uint o0 = meta[3u + e];\n    uint m_e = meta[4u + e] - o0;"
    assert _BLOB_SELECT_SRC in src and old_offs in src
    return src.replace(_BLOB_SELECT_SRC, _arena_select_from("meta[meta[2] + e]")).replace(old_offs, new_offs)


def expert_ffn_weighted_arena_m1(
    x_contig: mx.array,
    tok_idx_u32: mx.array,
    weights_f32: mx.array,
    arena_idxs_u32: mx.array,
    chunks16: list[mx.array],
    layout: Any,
    *,
    chunk_shift: int,
    slot_stride: int,
) -> mx.array:
    """任意本数の m=1 expert を統一アリーナ（16 チャンク）から 2 起動で並列実行（28 本上限・row_view 複製ゼロ）。"""
    global _k_gu_arena_m1, _k_dn_arena_m1
    if len(chunks16) != ARENA_MAX_CHUNKS:
        raise ValueError(f"expert_ffn_weighted_arena_m1 expects {ARENA_MAX_CHUNKS} chunk arrays")
    if _k_gu_arena_m1 is None:
        chunk_names = [f"c{i}" for i in range(ARENA_MAX_CHUNKS)]
        sel = _arena_select_from("arena_idxs[e]")
        _k_gu_arena_m1 = mx.fast.metal_kernel(
            name="vt_nvfp4_gu_arena_m1",
            input_names=["x", "tok_idx", "arena_idxs", *chunk_names],
            output_names=["out"],
            source=_SRC_GATE_UP_SILU_BLOB_M1.replace(_BLOB_SELECT_SRC, sel),
            header=_HEADER,
        )
        _k_dn_arena_m1 = mx.fast.metal_kernel(
            name="vt_nvfp4_dn_arena_m1",
            input_names=["x", "rw", "arena_idxs", *chunk_names],
            output_names=["out"],
            source=_SRC_DOWN_WEIGHTED_BLOB_M1.replace(_BLOB_SELECT_SRC, sel),
            header=_HEADER,
        )
    k_exp = int(arena_idxs_u32.shape[0])
    if k_exp < 1:
        raise ValueError("expert_ffn_weighted_arena_m1: invalid k_exp")
    tpl_gu_b, tpl_dn_b, inter, hidden, gu_gy, dn_gy, _r_dn, _, _ = _get_blob_tpl(layout, 0, False)
    extra = [("CHUNK_SHIFT", chunk_shift), ("SLOT_STRIDE", slot_stride)]
    mid: mx.array = _k_gu_arena_m1(
        inputs=[x_contig, tok_idx_u32, arena_idxs_u32, *chunks16],
        template=[*tpl_gu_b, *extra],
        grid=(128, gu_gy, k_exp),
        threadgroup=(128, 1, 1),
        output_shapes=[(k_exp, inter)],
        output_dtypes=[mx.bfloat16],
    )[0]
    out: mx.array = _k_dn_arena_m1(
        inputs=[mid, weights_f32, arena_idxs_u32, *chunks16],
        template=[*tpl_dn_b, *extra],
        grid=(128, dn_gy, k_exp),
        threadgroup=(128, 1, 1),
        output_shapes=[(k_exp, hidden)],
        output_dtypes=[mx.float32],
    )[0]
    return out


def expert_ffn_weighted_arena_var_batch(
    x_contig: mx.array,
    meta_gu_u32: mx.array,
    meta_dn_u32: mx.array,
    chunks16: list[mx.array],
    layout: Any,
    *,
    chunk_shift: int,
    slot_stride: int,
    k_exp: int,
    m_tot: int,
    max_m: int,
) -> mx.array:
    """任意本数の可変 m（1..MAX_TOKENS）expert を統一アリーナから 2 起動で並列実行（28 本上限・row_view 複製ゼロ）。"""
    global _k_gu_arena_b_var4, _k_gu_arena_b_var4_2r, _k_dn_arena_b_var4, _k_dn_arena_b_var4_4r_tgx
    global _k_gu_arena_b_var, _k_dn_arena_b_var
    if len(chunks16) != ARENA_MAX_CHUNKS:
        raise ValueError(f"expert_ffn_weighted_arena_var_batch expects {ARENA_MAX_CHUNKS} chunk arrays")
    if k_exp < 1 or not (1 <= max_m <= MAX_TOKENS):
        raise ValueError("expert_ffn_weighted_arena_var_batch: invalid k_exp or max_m")
    use_var4 = max_m <= 4
    chunk_names = [f"c{i}" for i in range(ARENA_MAX_CHUNKS)]
    if use_var4:
        if _k_gu_arena_b_var4 is None:
            _k_gu_arena_b_var4 = mx.fast.metal_kernel(
                name="vt_nvfp4_gu_arena_b_var4",
                input_names=["x", "meta", *chunk_names],
                output_names=["out"],
                source=_to_arena_var_src(_SRC_GATE_UP_SILU_BLOB_VAR4),
                header=_HEADER,
            )
            _k_gu_arena_b_var4_2r = mx.fast.metal_kernel(
                name="vt_nvfp4_gu_arena_b_var4_2r",
                input_names=["x", "meta", *chunk_names],
                output_names=["out"],
                source=_to_arena_var_src(_SRC_GATE_UP_SILU_BLOB_VAR4_2R),
                header=_HEADER,
            )
            _k_dn_arena_b_var4 = mx.fast.metal_kernel(
                name="vt_nvfp4_dn_arena_b_var4",
                input_names=["x", "meta", *chunk_names],
                output_names=["out"],
                source=_to_arena_var_src(_SRC_DOWN_WEIGHTED_BLOB_VAR4),
                header=_HEADER,
            )
            _k_dn_arena_b_var4_4r_tgx = mx.fast.metal_kernel(
                name="vt_nvfp4_dn_arena_b_var4_4r_tgx",
                input_names=["x", "meta", *chunk_names],
                output_names=["out"],
                source=_to_arena_var_src(_SRC_DOWN_WEIGHTED_BLOB_VAR4_4R_TGX),
                header=_HEADER,
            )
        k_gu, k_dn = _k_gu_arena_b_var4, _k_dn_arena_b_var4
    else:
        if _k_gu_arena_b_var is None:
            _k_gu_arena_b_var = mx.fast.metal_kernel(
                name="vt_nvfp4_gu_arena_b_var",
                input_names=["x", "meta", *chunk_names],
                output_names=["out"],
                source=_to_arena_var_src(_SRC_GATE_UP_SILU_BLOB_VAR),
                header=_HEADER,
            )
            _k_dn_arena_b_var = mx.fast.metal_kernel(
                name="vt_nvfp4_dn_arena_b_var",
                input_names=["x", "meta", *chunk_names],
                output_names=["out"],
                source=_to_arena_var_src(_SRC_DOWN_WEIGHTED_BLOB_VAR),
                header=_HEADER,
            )
        k_gu, k_dn = _k_gu_arena_b_var, _k_dn_arena_b_var
    max_m_t = max_m if use_var4 else _bucket_max_m(max_m)
    tpl_gu_b, tpl_dn_b, inter, hidden, gu_gy, dn_gy, _r_dn, use_4r_tgx, use_gu_2r = _get_blob_tpl(layout, max_m_t, use_var4)
    extra = [("CHUNK_SHIFT", chunk_shift), ("SLOT_STRIDE", slot_stride)]
    gu_kern = _k_gu_arena_b_var4_2r if (use_gu_2r and _k_gu_arena_b_var4_2r is not None) else k_gu
    mid: mx.array = gu_kern(
        inputs=[x_contig, meta_gu_u32, *chunks16],
        template=[*tpl_gu_b, *extra],
        grid=(128, gu_gy, k_exp),
        threadgroup=(128, 1, 1),
        output_shapes=[(m_tot, inter)],
        output_dtypes=[mx.bfloat16],
    )[0]
    dn_kern = _k_dn_arena_b_var4_4r_tgx if (use_4r_tgx and _k_dn_arena_b_var4_4r_tgx is not None) else k_dn
    out: mx.array = dn_kern(
        inputs=[mid, meta_dn_u32, *chunks16],
        template=[*tpl_dn_b, *extra],
        grid=(128, dn_gy, k_exp),
        threadgroup=(128, 1, 1),
        output_shapes=[(m_tot, hidden)],
        output_dtypes=[mx.float32],
    )[0]
    return out


def expert_ffn_weighted_arena_gemm_batch(
    x_contig: mx.array,
    meta_gu_u32: mx.array,
    meta_dn_u32: mx.array,
    chunks16: list[mx.array],
    layout: Any,
    *,
    chunk_shift: int,
    slot_stride: int,
    n_tiles: int,
    m_tot: int,
) -> mx.array:
    """prefill 向け任意本数の expert を統一アリーナから simdgroup_matrix<bfloat,8,8> 2 起動で並列実行（28 本上限・row_view 複製ゼロ）。"""
    global _k_gu_arena_gemm32, _k_dn_arena_gemm32
    if len(chunks16) != ARENA_MAX_CHUNKS:
        raise ValueError(f"expert_ffn_weighted_arena_gemm_batch expects {ARENA_MAX_CHUNKS} chunk arrays")
    if _k_gu_arena_gemm32 is None:
        chunk_names = [f"c{i}" for i in range(ARENA_MAX_CHUNKS)]
        _k_gu_arena_gemm32 = mx.fast.metal_kernel(
            name="vt_nvfp4_gu_swiglu_arena_gemm32",
            input_names=["x", "meta", *chunk_names],
            output_names=["out"],
            source=_to_arena_gemm_src(_SRC_GU_SWIGLU_BLOB_GEMM_32),
            header=_HEADER,
        )
        _k_dn_arena_gemm32 = mx.fast.metal_kernel(
            name="vt_nvfp4_down_rw_arena_gemm32",
            input_names=["x", "meta", *chunk_names],
            output_names=["out"],
            source=_to_arena_gemm_src(_SRC_DOWN_RW_BLOB_GEMM_32),
            header=_HEADER,
        )
    if n_tiles < 1 or m_tot < 1:
        raise ValueError("expert_ffn_weighted_arena_gemm_batch: invalid batch size")
    inter = layout.w_shapes["gate"][0]
    hidden = layout.w_shapes["down"][0]
    if not supported_blob_gemm(hidden, inter) or layout.w_shapes["gate"][1] * 8 != hidden or layout.w_shapes["down"][1] * 8 != inter:
        raise ValueError("expert_ffn_weighted_arena_gemm_batch: unsupported shape")
    off_gg, off_gu, off_gd = layout.g_offsets()
    g_raw = 1 if layout.g_is_raw else 0
    tpl_gu = [
        ("OUT_I", inter), ("K", hidden), ("CHUNK_SHIFT", chunk_shift), ("SLOT_STRIDE", slot_stride),
        ("OFF_WG", layout.off_wg), ("OFF_SG", layout.off_sg),
        ("OFF_WU", layout.off_wu), ("OFF_SU", layout.off_su),
        ("OFF_GG", off_gg), ("OFF_GU", off_gu), ("G_RAW", g_raw),
    ]
    tpl_dn = [
        ("OUT_H", hidden), ("K", inter), ("CHUNK_SHIFT", chunk_shift), ("SLOT_STRIDE", slot_stride),
        ("OFF_WD", layout.off_wd), ("OFF_SD", layout.off_sd),
        ("OFF_GD", off_gd), ("G_RAW", g_raw),
    ]
    mid: mx.array = _k_gu_arena_gemm32(
        inputs=[x_contig, meta_gu_u32, *chunks16],
        template=tpl_gu,
        grid=(-(-inter // 32) * 64, n_tiles, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(m_tot, inter)],
        output_dtypes=[mx.bfloat16],
    )[0]
    out: mx.array = _k_dn_arena_gemm32(
        inputs=[mid, meta_dn_u32, *chunks16],
        template=tpl_dn,
        grid=(-(-hidden // 64) * 64, n_tiles, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(m_tot, hidden)],
        output_dtypes=[mx.float32],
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
    "ARENA_MAX_CHUNKS",
    "BLOB_GEMM_MAX_M",
    "BLOB_MULTI_EXP",
    "MAX_TOKENS",
    "MULTI_EXP",
    "expert_ffn_weighted",
    "expert_ffn_weighted_arena_gemm_batch",
    "expert_ffn_weighted_arena_gpu",
    "expert_ffn_weighted_arena_m1",
    "expert_ffn_weighted_arena_var_batch",
    "expert_ffn_weighted_batch",
    "expert_ffn_weighted_blob_batch",
    "expert_ffn_weighted_blob_gemm_batch",
    "expert_ffn_weighted_blob_m1",
    "expert_ffn_weighted_x5",
    "moe_gather_sum_arena_hc_combine",
    "moe_gather_sum_arena_miss_hc_combine",
    "moe_gather_sum_bf16",
    "moe_gather_sum_cat_bf16",
    "moe_gather_sum_cat_hc_combine",
    "moe_gather_sum_hc_combine",
    "moe_gather_sum_multi8_bf16",
    "moe_gather_sum_multi8_hc_combine",
    "nvfp4_linear_f32",
    "supported",
    "supported_blob_gemm",
]
