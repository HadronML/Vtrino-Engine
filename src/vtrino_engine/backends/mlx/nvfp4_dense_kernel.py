"""Fused Metal kernels for NVFP4 non-routed dense weights (`non-routed-nvfp4/`).

Uses the exact ModelOpt 2-level NVFP4 format shared by `routed/` and `drafter/`:
- `w_u32`: `uint32[O, K // 8]` (zero-copy view of `uint8[O, K // 2]` packed E2M1 nibbles, even element in low nibble)
- `scale`: `uint8[O, K // 16]` (raw E4M3FN group-16 block scales)
- `g_scale`: `float32[1]` (tensor-wise global scale `amax / 2688.0`, so `val = e2m1 * e4m3 * g_scale[0]`)
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx

from vtrino_engine.backends.mlx.nvfp4_moe_kernel import _HEADER

MAX_TOKENS = 8
TG_THREADS = 128


def _pow2_lanes(ng: int, cap: int) -> int:
    lanes = min(cap, 32)
    while lanes > 1 and lanes > ng:
        lanes >>= 1
    return max(1, lanes)


def supported(n: int, k: int) -> bool:
    """Return True if shape `(n, k)` is supported by the NVFP4 decode kernels."""
    return 1 <= n <= MAX_TOKENS and k > 0 and k % 16 == 0


_SOURCE_VERIFY_SCALES = r"""
    const uint tid = thread_position_in_grid.x;
    if (tid == 0u) {
        const float g = gs[0];
        if (!metal::isfinite(g) || g <= 0.0f) {
            atomic_store_explicit(bad, 1u, memory_order_relaxed);
            return;
        }
    }
    if (tid >= NS) return;
    const uint c = uint(sc[tid]);
    if ((c & 0x7Fu) == 0x7Fu) {
        atomic_store_explicit(bad, 1u, memory_order_relaxed);
    }
"""

_SOURCE_NV_DEQ_BF16 = r"""
    const uint g = thread_position_in_grid.x;
    const uint row = thread_position_in_grid.y;
    const uint ng = K >> 4;
    if (g >= ng || row >= O) return;
    const uint2 p = ((const device uint2*)(w + (ulong)row * (K >> 3)))[g];
    const float s = float(E4M3_H[uint(sc[(ulong)row * ng + g])]) * gs[0];
    auto dst = (device bfloat4*)(out + (ulong)row * K + (g << 4));
    dst[0] = bfloat4(e2m1_lut4_lo(p.x) * s);
    dst[1] = bfloat4(e2m1_lut4_hi(p.x) * s);
    dst[2] = bfloat4(e2m1_lut4_lo(p.y) * s);
    dst[3] = bfloat4(e2m1_lut4_hi(p.y) * s);
"""

_SOURCE_NV_2R = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & (LANES - 1u);
    uint row0 = (threadgroup_position_in_grid.y * ROWS + (tid / LANES)) * 2u;
    if (row0 >= O) return;
    float2 acc[NT];
    const device uint4* xp[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { acc[t] = float2(0.0f); xp[t] = (const device uint4*)(x + (ulong)t * K); }
    uint sw = K >> 3, ss = K >> 4;
    auto w0 = (const device uint2*)(w + (ulong)(row0 + 0u) * sw);
    auto w1 = (const device uint2*)(w + (ulong)(row0 + 1u) * sw);
    auto s0 = sc + (ulong)(row0 + 0u) * ss;
    auto s1 = sc + (ulong)(row0 + 1u) * ss;
    for (uint g = sub_lane; g < ss; g += LANES) {
        uint k8 = g << 1;
        uint2 p0 = w0[g], p1 = w1[g];
        float sv0 = float(E4M3_H[uint(s0[g])]);
        float sv1 = float(E4M3_H[uint(s1[g])]);
        float4 a0 = e2m1_lut4_lo(p0.x), a1 = e2m1_lut4_hi(p0.x), a2 = e2m1_lut4_lo(p0.y), a3 = e2m1_lut4_hi(p0.y);
        float4 b0 = e2m1_lut4_lo(p1.x), b1 = e2m1_lut4_hi(p1.x), b2 = e2m1_lut4_lo(p1.y), b3 = e2m1_lut4_hi(p1.y);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            uint4 u0 = xp[t][k8], u1 = xp[t][k8 + 1u];
            float4 x0 = float4(as_type<bfloat4>(u0.xy)), x1 = float4(as_type<bfloat4>(u0.zw));
            float4 x2 = float4(as_type<bfloat4>(u1.xy)), x3 = float4(as_type<bfloat4>(u1.zw));
            acc[t].x = fma(sv0, dot(x0, a0) + dot(x1, a1) + dot(x2, a2) + dot(x3, a3), acc[t].x);
            acc[t].y = fma(sv1, dot(x0, b0) + dot(x1, b1) + dot(x2, b2) + dot(x3, b3), acc[t].y);
        }
    }
    float gsv = gs[0];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float2 v = acc[t];
        if (LANES >= 2u)  v += simd_shuffle_xor(v, 1);
        if (LANES >= 4u)  v += simd_shuffle_xor(v, 2);
        if (LANES >= 8u)  v += simd_shuffle_xor(v, 4);
        if (LANES >= 16u) v += simd_shuffle_xor(v, 8);
        if (sub_lane == 0u) {
            out[(ulong)t * O + row0 + 0u] = static_cast<OutT>(v.x * gsv);
            out[(ulong)t * O + row0 + 1u] = static_cast<OutT>(v.y * gsv);
        }
    }
"""

_SOURCE_NV_PAIR_2R = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & (LANES - 1u);
    uint grow0 = (threadgroup_position_in_grid.y * ROWS + (tid / LANES)) * 2u;
    if (grow0 >= O1 + O2) return;
    bool is2 = grow0 >= O1;
    uint row0 = is2 ? (grow0 - O1) : grow0;
    const device uint* wp = is2 ? w2 : w1;
    const device uchar* sp = is2 ? sc2 : sc1;
    float gsv = is2 ? gs2[0] : gs1[0];
    float2 acc[NT];
    const device uint4* xp[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { acc[t] = float2(0.0f); xp[t] = (const device uint4*)(x + (ulong)t * K); }
    uint sw = K >> 3, ss = K >> 4;
    auto wr0 = (const device uint2*)(wp + (ulong)(row0 + 0u) * sw);
    auto wr1 = (const device uint2*)(wp + (ulong)(row0 + 1u) * sw);
    auto s0 = sp + (ulong)(row0 + 0u) * ss;
    auto s1 = sp + (ulong)(row0 + 1u) * ss;
    for (uint g = sub_lane; g < ss; g += LANES) {
        uint k8 = g << 1;
        uint2 p0 = wr0[g], p1 = wr1[g];
        float sv0 = float(E4M3_H[uint(s0[g])]);
        float sv1 = float(E4M3_H[uint(s1[g])]);
        float4 a0 = e2m1_lut4_lo(p0.x), a1 = e2m1_lut4_hi(p0.x), a2 = e2m1_lut4_lo(p0.y), a3 = e2m1_lut4_hi(p0.y);
        float4 b0 = e2m1_lut4_lo(p1.x), b1 = e2m1_lut4_hi(p1.x), b2 = e2m1_lut4_lo(p1.y), b3 = e2m1_lut4_hi(p1.y);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            uint4 u0 = xp[t][k8], u1 = xp[t][k8 + 1u];
            float4 x0 = float4(as_type<bfloat4>(u0.xy)), x1 = float4(as_type<bfloat4>(u0.zw));
            float4 x2 = float4(as_type<bfloat4>(u1.xy)), x3 = float4(as_type<bfloat4>(u1.zw));
            acc[t].x = fma(sv0, dot(x0, a0) + dot(x1, a1) + dot(x2, a2) + dot(x3, a3), acc[t].x);
            acc[t].y = fma(sv1, dot(x0, b0) + dot(x1, b1) + dot(x2, b2) + dot(x3, b3), acc[t].y);
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float2 v = acc[t];
        if (LANES >= 2u)  v += simd_shuffle_xor(v, 1);
        if (LANES >= 4u)  v += simd_shuffle_xor(v, 2);
        if (LANES >= 8u)  v += simd_shuffle_xor(v, 4);
        if (LANES >= 16u) v += simd_shuffle_xor(v, 8);
        if (sub_lane == 0u) {
            if (!is2) {
                out1[(ulong)t * O1 + row0 + 0u] = bfloat16_t(v.x * gsv);
                out1[(ulong)t * O1 + row0 + 1u] = bfloat16_t(v.y * gsv);
            } else {
                out2[(ulong)t * O2 + row0 + 0u] = bfloat16_t(v.x * gsv);
                out2[(ulong)t * O2 + row0 + 1u] = bfloat16_t(v.y * gsv);
            }
        }
    }
"""

_SOURCE_NV_TRIPLE_2R = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & (LANES - 1u);
    uint grow0 = (threadgroup_position_in_grid.y * ROWS + (tid / LANES)) * 2u;
    uint o12 = O1 + O2;
    if (grow0 >= o12 + O3) return;
    uint which = (grow0 < O1) ? 0u : ((grow0 < o12) ? 1u : 2u);
    uint row0 = (which == 0u) ? grow0 : ((which == 1u) ? (grow0 - O1) : (grow0 - o12));
    const device uint* wp = (which == 0u) ? w1 : ((which == 1u) ? w2 : w3);
    const device uchar* sp = (which == 0u) ? sc1 : ((which == 1u) ? sc2 : sc3);
    float gsv = (which == 0u) ? gs1[0] : ((which == 1u) ? gs2[0] : gs3[0]);
    float2 acc[NT];
    const device uint4* xp[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { acc[t] = float2(0.0f); xp[t] = (const device uint4*)(x + (ulong)t * K); }
    uint sw = K >> 3, ss = K >> 4;
    auto wr0 = (const device uint2*)(wp + (ulong)(row0 + 0u) * sw);
    auto wr1 = (const device uint2*)(wp + (ulong)(row0 + 1u) * sw);
    auto s0 = sp + (ulong)(row0 + 0u) * ss;
    auto s1 = sp + (ulong)(row0 + 1u) * ss;
    for (uint g = sub_lane; g < ss; g += LANES) {
        uint k8 = g << 1;
        uint2 p0 = wr0[g], p1 = wr1[g];
        float sv0 = float(E4M3_H[uint(s0[g])]);
        float sv1 = float(E4M3_H[uint(s1[g])]);
        float4 a0 = e2m1_lut4_lo(p0.x), a1 = e2m1_lut4_hi(p0.x), a2 = e2m1_lut4_lo(p0.y), a3 = e2m1_lut4_hi(p0.y);
        float4 b0 = e2m1_lut4_lo(p1.x), b1 = e2m1_lut4_hi(p1.x), b2 = e2m1_lut4_lo(p1.y), b3 = e2m1_lut4_hi(p1.y);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            uint4 u0 = xp[t][k8], u1 = xp[t][k8 + 1u];
            float4 x0 = float4(as_type<bfloat4>(u0.xy)), x1 = float4(as_type<bfloat4>(u0.zw));
            float4 x2 = float4(as_type<bfloat4>(u1.xy)), x3 = float4(as_type<bfloat4>(u1.zw));
            acc[t].x = fma(sv0, dot(x0, a0) + dot(x1, a1) + dot(x2, a2) + dot(x3, a3), acc[t].x);
            acc[t].y = fma(sv1, dot(x0, b0) + dot(x1, b1) + dot(x2, b2) + dot(x3, b3), acc[t].y);
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float2 v = acc[t];
        if (LANES >= 2u)  v += simd_shuffle_xor(v, 1);
        if (LANES >= 4u)  v += simd_shuffle_xor(v, 2);
        if (LANES >= 8u)  v += simd_shuffle_xor(v, 4);
        if (LANES >= 16u) v += simd_shuffle_xor(v, 8);
        if (sub_lane == 0u) {
            if (which == 0u) {
                out1[(ulong)t * O1 + row0 + 0u] = bfloat16_t(v.x * gsv);
                out1[(ulong)t * O1 + row0 + 1u] = bfloat16_t(v.y * gsv);
            } else if (which == 1u) {
                out2[(ulong)t * O2 + row0 + 0u] = bfloat16_t(v.x * gsv);
                out2[(ulong)t * O2 + row0 + 1u] = bfloat16_t(v.y * gsv);
            } else {
                out3[(ulong)t * O3 + row0 + 0u] = bfloat16_t(v.x * gsv);
                out3[(ulong)t * O3 + row0 + 1u] = bfloat16_t(v.y * gsv);
            }
        }
    }
"""

_SOURCE_NV_HC_DOWN = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & (LANES - 1u);
    uint row0 = (threadgroup_position_in_grid.y * ROWS + (tid / LANES)) * 2u;
    if (row0 >= O) return;
    float2 acc[NT];
    const device uint4* xp[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { acc[t] = float2(0.0f); xp[t] = (const device uint4*)(x + (ulong)t * K); }
    uint sw = K >> 3, ss = K >> 4;
    auto w0 = (const device uint2*)(w + (ulong)(row0 + 0u) * sw);
    auto w1 = (const device uint2*)(w + (ulong)(row0 + 1u) * sw);
    auto s0 = sc + (ulong)(row0 + 0u) * ss;
    auto s1 = sc + (ulong)(row0 + 1u) * ss;
    for (uint g = sub_lane; g < ss; g += LANES) {
        uint k8 = g << 1;
        uint2 p0 = w0[g], p1 = w1[g];
        float sv0 = float(E4M3_H[uint(s0[g])]);
        float sv1 = float(E4M3_H[uint(s1[g])]);
        float4 a0 = e2m1_lut4_lo(p0.x), a1 = e2m1_lut4_hi(p0.x), a2 = e2m1_lut4_lo(p0.y), a3 = e2m1_lut4_hi(p0.y);
        float4 b0 = e2m1_lut4_lo(p1.x), b1 = e2m1_lut4_hi(p1.x), b2 = e2m1_lut4_lo(p1.y), b3 = e2m1_lut4_hi(p1.y);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            uint4 u0 = xp[t][k8], u1 = xp[t][k8 + 1u];
            float4 x0 = float4(as_type<bfloat4>(u0.xy)), x1 = float4(as_type<bfloat4>(u0.zw));
            float4 x2 = float4(as_type<bfloat4>(u1.xy)), x3 = float4(as_type<bfloat4>(u1.zw));
            acc[t].x = fma(sv0, dot(x0, a0) + dot(x1, a1) + dot(x2, a2) + dot(x3, a3), acc[t].x);
            acc[t].y = fma(sv1, dot(x0, b0) + dot(x1, b1) + dot(x2, b2) + dot(x3, b3), acc[t].y);
        }
    }
    float mult = gs[0] / float(STREAMS);
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float2 v = acc[t];
        if (LANES >= 2u)  v += simd_shuffle_xor(v, 1);
        if (LANES >= 4u)  v += simd_shuffle_xor(v, 2);
        if (LANES >= 8u)  v += simd_shuffle_xor(v, 4);
        if (LANES >= 16u) v += simd_shuffle_xor(v, 8);
        if (LANES >= 32u) v += simd_shuffle_xor(v, 16);
        if (sub_lane == 0u) {
            float b0 = float(bfloat16_t(v.x * mult)), b1 = float(bfloat16_t(v.y * mult));
            out[(ulong)t * O + row0 + 0u] = bfloat16_t(b0 / (1.0f + metal::exp(-b0)));
            out[(ulong)t * O + row0 + 1u] = bfloat16_t(b1 / (1.0f + metal::exp(-b1)));
        }
    }
"""

_SOURCE_NV_HC_DOWN_INJ = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint tgy = threadgroup_position_in_grid.y;
    if (tgy >= G_DOWN) {
        uint s = tgy - G_DOWN;
        uint lane = tid & 31u, warp = tid >> 5u;
        const device uint4* wp = (const device uint4*)(w_inj + (ulong)s * K);
        float acc[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
        uint n8 = K >> 3;
        for (uint i = tid; i < n8; i += TG) {
            uint4 wu = wp[i];
            float4 w0 = float4(as_type<bfloat4>(wu.xy)), w1 = float4(as_type<bfloat4>(wu.zw));
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                uint4 xu = ((const device uint4*)(x + (ulong)t * K))[i];
                acc[t] += dot(float4(as_type<bfloat4>(xu.xy)), w0) + dot(float4(as_type<bfloat4>(xu.zw)), w1);
            }
        }
        threadgroup float sm[NT][4];
        #pragma unroll
        for (int t = 0; t < NT; ++t) { float sv = simd_sum(acc[t]); if (lane == 0u) sm[t][warp] = sv; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < uint(NT)) {
            float tot = sm[tid][0];
            if (TG >= 64u) tot += sm[tid][1];
            if (TG >= 128u) tot += sm[tid][2] + sm[tid][3];
            float v = float(bfloat16_t(tot / float(STREAMS)));
            out_inj[tid * uint(STREAMS) + s] = bfloat16_t(2.0f / (1.0f + metal::exp(-v)));
        }
        return;
    }
    uint sub_lane = tid & (LANES - 1u);
    uint row0 = (tgy * ROWS + (tid / LANES)) * 2u;
    if (row0 >= O) return;
    float2 acc[NT];
    const device uint4* xp[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { acc[t] = float2(0.0f); xp[t] = (const device uint4*)(x + (ulong)t * K); }
    uint sw = K >> 3, ss = K >> 4;
    auto w0 = (const device uint2*)(w + (ulong)(row0 + 0u) * sw);
    auto w1 = (const device uint2*)(w + (ulong)(row0 + 1u) * sw);
    auto s0 = sc + (ulong)(row0 + 0u) * ss;
    auto s1 = sc + (ulong)(row0 + 1u) * ss;
    for (uint g = sub_lane; g < ss; g += LANES) {
        uint k8 = g << 1;
        uint2 p0 = w0[g], p1 = w1[g];
        float sv0 = float(E4M3_H[uint(s0[g])]);
        float sv1 = float(E4M3_H[uint(s1[g])]);
        float4 a0 = e2m1_lut4_lo(p0.x), a1 = e2m1_lut4_hi(p0.x), a2 = e2m1_lut4_lo(p0.y), a3 = e2m1_lut4_hi(p0.y);
        float4 b0 = e2m1_lut4_lo(p1.x), b1 = e2m1_lut4_hi(p1.x), b2 = e2m1_lut4_lo(p1.y), b3 = e2m1_lut4_hi(p1.y);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            uint4 u0 = xp[t][k8], u1 = xp[t][k8 + 1u];
            float4 x0 = float4(as_type<bfloat4>(u0.xy)), x1 = float4(as_type<bfloat4>(u0.zw));
            float4 x2 = float4(as_type<bfloat4>(u1.xy)), x3 = float4(as_type<bfloat4>(u1.zw));
            acc[t].x = fma(sv0, dot(x0, a0) + dot(x1, a1) + dot(x2, a2) + dot(x3, a3), acc[t].x);
            acc[t].y = fma(sv1, dot(x0, b0) + dot(x1, b1) + dot(x2, b2) + dot(x3, b3), acc[t].y);
        }
    }
    float mult = gs[0] / float(STREAMS);
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float2 v = acc[t];
        if (LANES >= 2u)  v += simd_shuffle_xor(v, 1);
        if (LANES >= 4u)  v += simd_shuffle_xor(v, 2);
        if (LANES >= 8u)  v += simd_shuffle_xor(v, 4);
        if (LANES >= 16u) v += simd_shuffle_xor(v, 8);
        if (LANES >= 32u) v += simd_shuffle_xor(v, 16);
        if (sub_lane == 0u) {
            float b0 = float(bfloat16_t(v.x * mult)), b1 = float(bfloat16_t(v.y * mult));
            out_down[(ulong)t * O + row0 + 0u] = bfloat16_t(b0 / (1.0f + metal::exp(-b0)));
            out_down[(ulong)t * O + row0 + 1u] = bfloat16_t(b1 / (1.0f + metal::exp(-b1)));
        }
    }
"""

_SOURCE_NV_HC_UP_MIX = r"""
    uint tid = thread_position_in_threadgroup.x;
    threadgroup bfloat4 xs[NT][K >> 2];
    uint k4_tot = uint(K) >> 2;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        auto xb = (const device bfloat4*)(x + (ulong)t * K);
        for (uint i = tid; i < k4_tot; i += TG) xs[t][i] = xb[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sub_lane = tid & (LANES - 1u);
    uint h0 = (threadgroup_position_in_grid.y * ROWS + (tid / LANES)) * 2u;
    if (h0 >= H) return;
    float2 sum_h[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) sum_h[t] = float2(0.0f);
    uint sw = K >> 3, ss = K >> 4;
    float gsv = gs[0];
    for (uint s_i = 0u; s_i < STREAMS; ++s_i) {
        uint row0 = s_i * H + h0;
        auto w0 = (const device uint2*)(w + (ulong)(row0 + 0u) * sw);
        auto w1 = (const device uint2*)(w + (ulong)(row0 + 1u) * sw);
        auto s0 = sc + (ulong)(row0 + 0u) * ss;
        auto s1 = sc + (ulong)(row0 + 1u) * ss;
        float2 acc[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = float2(0.0f);
        for (uint g = sub_lane; g < ss; g += LANES) {
            uint k4 = g << 2;
            uint2 p0 = w0[g], p1 = w1[g];
            float sv0 = float(E4M3_H[uint(s0[g])]);
            float sv1 = float(E4M3_H[uint(s1[g])]);
            float4 a0 = e2m1_lut4_lo(p0.x), a1 = e2m1_lut4_hi(p0.x), a2 = e2m1_lut4_lo(p0.y), a3 = e2m1_lut4_hi(p0.y);
            float4 b0 = e2m1_lut4_lo(p1.x), b1 = e2m1_lut4_hi(p1.x), b2 = e2m1_lut4_lo(p1.y), b3 = e2m1_lut4_hi(p1.y);
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                float4 x0 = float4(xs[t][k4]), x1 = float4(xs[t][k4 + 1u]);
                float4 x2 = float4(xs[t][k4 + 2u]), x3 = float4(xs[t][k4 + 3u]);
                acc[t].x = fma(sv0, dot(x0, a0) + dot(x1, a1) + dot(x2, a2) + dot(x3, a3), acc[t].x);
                acc[t].y = fma(sv1, dot(x0, b0) + dot(x1, b1) + dot(x2, b2) + dot(x3, b3), acc[t].y);
            }
        }
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            float2 v = acc[t];
            if (LANES >= 2u) v += simd_shuffle_xor(v, 1);
            if (LANES >= 4u) v += simd_shuffle_xor(v, 2);
            if (LANES >= 8u) v += simd_shuffle_xor(v, 4);
            if (sub_lane == 0u) {
                float b0 = float(bfloat16_t(v.x * gsv)), b1 = float(bfloat16_t(v.y * gsv));
                float sig0 = float(bfloat16_t(1.0f / (1.0f + metal::exp(-b0))));
                float sig1 = float(bfloat16_t(1.0f / (1.0f + metal::exp(-b1))));
                sum_h[t].x += sig0 * float(normed[(ulong)t * (STREAMS * H) + row0 + 0u]);
                sum_h[t].y += sig1 * float(normed[(ulong)t * (STREAMS * H) + row0 + 1u]);
            }
        }
    }
    if (sub_lane == 0u) {
        float inv_s = 1.0f / float(STREAMS);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            out[(ulong)t * H + h0 + 0u] = bfloat16_t(sum_h[t].x * inv_s);
            out[(ulong)t * H + h0 + 1u] = bfloat16_t(sum_h[t].y * inv_s);
        }
    }
"""

_SOURCE_NV_SWIGLU_GATE = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint tgy = threadgroup_position_in_grid.y;
    if (tgy >= G_SWIGLU) {
        uint lane = tid & 31u, warp = tid >> 5u;
        const device uint4* wp = (const device uint4*)(w_gate);
        float acc[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
        uint n8 = K >> 3;
        for (uint i = tid; i < n8; i += 128u) {
            uint4 wu = wp[i];
            float4 w0 = float4(as_type<bfloat4>(wu.xy)), w1 = float4(as_type<bfloat4>(wu.zw));
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                uint4 xu = ((const device uint4*)(x + (ulong)t * K))[i];
                acc[t] += dot(float4(as_type<bfloat4>(xu.xy)), w0) + dot(float4(as_type<bfloat4>(xu.zw)), w1);
            }
        }
        threadgroup float sm[NT][4];
        #pragma unroll
        for (int t = 0; t < NT; ++t) { float sv = simd_sum(acc[t]); if (lane == 0u) sm[t][warp] = sv; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < uint(NT)) {
            float gbf = float(bfloat16_t(sm[tid][0] + sm[tid][1] + sm[tid][2] + sm[tid][3]));
            gate_sig[tid] = 1.0f / (1.0f + metal::exp(-gbf));
        }
        return;
    }
    uint sub_lane = tid & (LANES - 1u);
    uint row = tgy * ROWS + (tid / LANES);
    if (row >= O) return;
    float ag[NT], au[NT];
    const device uint4* xp[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { ag[t] = 0.0f; au[t] = 0.0f; xp[t] = (const device uint4*)(x + (ulong)t * K); }
    uint sw = K >> 3, ss = K >> 4;
    auto wg = (const device uint2*)(w_g + (ulong)row * sw);
    auto wu = (const device uint2*)(w_u + (ulong)row * sw);
    auto sg = s_g + (ulong)row * ss;
    auto su = s_u + (ulong)row * ss;
    for (uint g = sub_lane; g < ss; g += LANES) {
        uint k8 = g << 1;
        uint2 pg = wg[g], pu = wu[g];
        float svg = float(E4M3_H[uint(sg[g])]);
        float svu = float(E4M3_H[uint(su[g])]);
        float4 g0 = e2m1_lut4_lo(pg.x), g1 = e2m1_lut4_hi(pg.x), g2 = e2m1_lut4_lo(pg.y), g3 = e2m1_lut4_hi(pg.y);
        float4 u0 = e2m1_lut4_lo(pu.x), u1 = e2m1_lut4_hi(pu.x), u2 = e2m1_lut4_lo(pu.y), u3 = e2m1_lut4_hi(pu.y);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            uint4 xu0 = xp[t][k8], xu1 = xp[t][k8 + 1u];
            float4 x0 = float4(as_type<bfloat4>(xu0.xy)), x1 = float4(as_type<bfloat4>(xu0.zw));
            float4 x2 = float4(as_type<bfloat4>(xu1.xy)), x3 = float4(as_type<bfloat4>(xu1.zw));
            ag[t] = fma(svg, dot(x0, g0) + dot(x1, g1) + dot(x2, g2) + dot(x3, g3), ag[t]);
            au[t] = fma(svu, dot(x0, u0) + dot(x1, u1) + dot(x2, u2) + dot(x3, u3), au[t]);
        }
    }
    float gsg = gs_g[0], gsu = gs_u[0];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float gv = ag[t], uv = au[t];
        if (LANES >= 2u)  { gv += simd_shuffle_xor(gv, 1); uv += simd_shuffle_xor(uv, 1); }
        if (LANES >= 4u)  { gv += simd_shuffle_xor(gv, 2); uv += simd_shuffle_xor(uv, 2); }
        if (LANES >= 8u)  { gv += simd_shuffle_xor(gv, 4); uv += simd_shuffle_xor(uv, 4); }
        if (LANES >= 16u) { gv += simd_shuffle_xor(gv, 8); uv += simd_shuffle_xor(uv, 8); }
        if (sub_lane == 0u) {
            float gbf = float(bfloat16_t(gv * gsg));
            float ubf = float(bfloat16_t(uv * gsu));
            float sv = float(bfloat16_t(gbf / (1.0f + metal::exp(-gbf))));
            out[(ulong)t * O + row] = bfloat16_t(sv * ubf);
        }
    }
"""

_SOURCE_NV_LINEAR_GATED_2R = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & (LANES - 1u);
    uint row0 = (threadgroup_position_in_grid.y * ROWS + (tid / LANES)) * 2u;
    if (row0 >= O) return;
    float2 acc[NT];
    const device uint4* xp[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { acc[t] = float2(0.0f); xp[t] = (const device uint4*)(x + (ulong)t * K); }
    uint sw = K >> 3, ss = K >> 4;
    auto w0 = (const device uint2*)(w + (ulong)(row0 + 0u) * sw);
    auto w1 = (const device uint2*)(w + (ulong)(row0 + 1u) * sw);
    auto s0 = sc + (ulong)(row0 + 0u) * ss;
    auto s1 = sc + (ulong)(row0 + 1u) * ss;
    for (uint g = sub_lane; g < ss; g += LANES) {
        uint k8 = g << 1;
        uint2 p0 = w0[g], p1 = w1[g];
        float sv0 = float(E4M3_H[uint(s0[g])]);
        float sv1 = float(E4M3_H[uint(s1[g])]);
        float4 a0 = e2m1_lut4_lo(p0.x), a1 = e2m1_lut4_hi(p0.x), a2 = e2m1_lut4_lo(p0.y), a3 = e2m1_lut4_hi(p0.y);
        float4 b0 = e2m1_lut4_lo(p1.x), b1 = e2m1_lut4_hi(p1.x), b2 = e2m1_lut4_lo(p1.y), b3 = e2m1_lut4_hi(p1.y);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            uint4 u0 = xp[t][k8], u1 = xp[t][k8 + 1u];
            float4 x0 = float4(as_type<bfloat4>(u0.xy)), x1 = float4(as_type<bfloat4>(u0.zw));
            float4 x2 = float4(as_type<bfloat4>(u1.xy)), x3 = float4(as_type<bfloat4>(u1.zw));
            acc[t].x = fma(sv0, dot(x0, a0) + dot(x1, a1) + dot(x2, a2) + dot(x3, a3), acc[t].x);
            acc[t].y = fma(sv1, dot(x0, b0) + dot(x1, b1) + dot(x2, b2) + dot(x3, b3), acc[t].y);
        }
    }
    float gsv = gs[0];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float2 v = acc[t];
        if (LANES >= 2u) v += simd_shuffle_xor(v, 1);
        if (LANES >= 4u) v += simd_shuffle_xor(v, 2);
        if (LANES >= 8u) v += simd_shuffle_xor(v, 4);
        if (sub_lane == 0u) {
            float gsig = gate_sig[t];
            out[(ulong)t * O + row0 + 0u] = bfloat16_t(float(bfloat16_t(v.x * gsv)) * gsig);
            out[(ulong)t * O + row0 + 1u] = bfloat16_t(float(bfloat16_t(v.y * gsv)) * gsig);
        }
    }
"""

_k_verify: Any = None
_k_deq: Any = None
_k_2r: Any = None
_k_pair: Any = None
_k_triple: Any = None
_k_hcd: Any = None
_k_hcd_inj: Any = None
_k_hcu: Any = None
_k_shg: Any = None
_k_shd: Any = None


def nvfp4_verify_scales(scale: mx.array, g_scale: mx.array) -> mx.array:
    """Check in 1 GPU dispatch that no E4M3 block scale is NaN and global scale is finite positive (`uint32[1]`: 0=ok)."""
    global _k_verify
    if _k_verify is None:
        _k_verify = mx.fast.metal_kernel(
            name="vt_nvfp4_verify_scales",
            input_names=["sc", "gs"],
            output_names=["bad"],
            atomic_outputs=True,
            source=_SOURCE_VERIFY_SCALES,
        )
    ns = int(scale.size)
    grid_x = ((max(1, ns) + 255) // 256) * 256
    out: mx.array = _k_verify(
        inputs=[mx.contiguous(scale).reshape(-1), mx.contiguous(g_scale).reshape(1)],
        template=[("NS", ns)],
        grid=(grid_x, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1,)],
        output_dtypes=[mx.uint32],
        init_value=0,
    )[0]
    return out


def nvfp4_dequant_bf16(w_u32: mx.array, scale: mx.array, g_scale: mx.array, *, o: int, k: int) -> mx.array:
    """Dequantize verified NVFP4 dense matrix to BF16[O, K] with global scale folded (bit-exact vs `nvfp4_decode`)."""
    global _k_deq
    if _k_deq is None:
        _k_deq = mx.fast.metal_kernel(
            name="vt_nvfp4_dense_deq_bf16",
            input_names=["w", "sc", "gs"],
            output_names=["out"],
            source=_SOURCE_NV_DEQ_BF16,
            header=_HEADER,
        )
    if o <= 0 or k <= 0 or k % 16 != 0:
        raise ValueError("nvfp4_dequant_bf16: unsupported shape")
    ng = k // 16
    out: mx.array = _k_deq(
        inputs=[w_u32, scale, g_scale],
        template=[("O", o), ("K", k)],
        grid=(ng, o, 1),
        threadgroup=(min(32, ng), min(4, o), 1),
        output_shapes=[(o, k)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out


def nvfp4_linear(
    x: mx.array,
    w_u32: mx.array,
    scale: mx.array,
    g_scale: mx.array,
    *,
    o: int,
    k: int,
    out_dtype: mx.Dtype = mx.bfloat16,
) -> mx.array:
    """BF16[N, K] x NVFP4[O, K]^T -> [N, O] for decode `1 <= N <= MAX_TOKENS`."""
    global _k_2r
    if _k_2r is None:
        _k_2r = mx.fast.metal_kernel(
            name="vt_nvfp4_dense_2r",
            input_names=["x", "w", "sc", "gs"],
            output_names=["out"],
            source=_SOURCE_NV_2R,
            header=_HEADER,
        )
    n = int(x.shape[0])
    if out_dtype not in (mx.bfloat16, mx.float32):
        raise ValueError("nvfp4_linear: out_dtype must be bfloat16 or float32")
    if not supported(n, k) or o <= 0:
        raise ValueError("nvfp4_linear: unsupported shape")
    if 2 <= n <= 4 and o % 2 == 0 and ((o >= 4096 and k >= 2048) or o >= 100_000):
        lanes = _pow2_lanes(k // 16, 16)
        rows = TG_THREADS // lanes
        out_2r: mx.array = _k_2r(
            inputs=[mx.contiguous(x), w_u32, scale, g_scale],
            template=[("NT", n), ("O", o), ("K", k), ("ROWS", rows), ("LANES", lanes), ("OutT", out_dtype)],
            grid=(TG_THREADS, -(-(o // 2) // rows), 1),
            threadgroup=(TG_THREADS, 1, 1),
            output_shapes=[(n, o)],
            output_dtypes=[out_dtype],
        )[0]
        return out_2r
    y = mx.quantized_matmul(mx.contiguous(x), w_u32, scale, transpose=True, group_size=16, bits=4, mode="nvfp4")
    if out_dtype == mx.float32:
        return y.astype(mx.float32) * g_scale[0]
    return (y.astype(mx.float32) * g_scale[0]).astype(mx.bfloat16)


def nvfp4_linear_pair(
    x: mx.array,
    w1: mx.array,
    s1: mx.array,
    g1: mx.array,
    w2: mx.array,
    s2: mx.array,
    g2: mx.array,
    *,
    o1: int,
    o2: int,
    k: int,
) -> tuple[mx.array, mx.array]:
    """Fused 2-matrix NVFP4 linear projection sharing input `x[N, K]` in 1 launch."""
    global _k_pair
    if _k_pair is None:
        _k_pair = mx.fast.metal_kernel(
            name="vt_nvfp4_dense_pair_2r",
            input_names=["x", "w1", "sc1", "gs1", "w2", "sc2", "gs2"],
            output_names=["out1", "out2"],
            source=_SOURCE_NV_PAIR_2R,
            header=_HEADER,
        )
    n = int(x.shape[0])
    if not supported(n, k) or o1 <= 0 or o2 <= 0 or o1 % 2 != 0 or o2 % 2 != 0:
        raise ValueError("nvfp4_linear_pair: unsupported shape")
    lanes = _pow2_lanes(k // 16, 16 if k >= 2048 else 8)
    rows = TG_THREADS // lanes
    outs = _k_pair(
        inputs=[mx.contiguous(x), w1, s1, g1, w2, s2, g2],
        template=[("NT", n), ("O1", o1), ("O2", o2), ("K", k), ("ROWS", rows), ("LANES", lanes)],
        grid=(TG_THREADS, -(-((o1 + o2) // 2) // rows), 1),
        threadgroup=(TG_THREADS, 1, 1),
        output_shapes=[(n, o1), (n, o2)],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
    )
    return outs[0], outs[1]


def nvfp4_linear_triple(
    x: mx.array,
    w1: mx.array,
    s1: mx.array,
    g1: mx.array,
    w2: mx.array,
    s2: mx.array,
    g2: mx.array,
    w3: mx.array,
    s3: mx.array,
    g3: mx.array,
    *,
    o1: int,
    o2: int,
    o3: int,
    k: int,
) -> tuple[mx.array, mx.array, mx.array]:
    """Fused 3-matrix NVFP4 linear projection sharing input `x[N, K]` in 1 launch."""
    global _k_triple
    if _k_triple is None:
        _k_triple = mx.fast.metal_kernel(
            name="vt_nvfp4_dense_triple_2r",
            input_names=["x", "w1", "sc1", "gs1", "w2", "sc2", "gs2", "w3", "sc3", "gs3"],
            output_names=["out1", "out2", "out3"],
            source=_SOURCE_NV_TRIPLE_2R,
            header=_HEADER,
        )
    n = int(x.shape[0])
    if not supported(n, k) or o1 <= 0 or o2 <= 0 or o3 <= 0 or o1 % 2 != 0 or o2 % 2 != 0 or o3 % 2 != 0:
        raise ValueError("nvfp4_linear_triple: unsupported shape")
    lanes = _pow2_lanes(k // 16, 16 if k >= 2048 else 8)
    rows = TG_THREADS // lanes
    outs = _k_triple(
        inputs=[mx.contiguous(x), w1, s1, g1, w2, s2, g2, w3, s3, g3],
        template=[("NT", n), ("O1", o1), ("O2", o2), ("O3", o3), ("K", k), ("ROWS", rows), ("LANES", lanes)],
        grid=(TG_THREADS, -(-((o1 + o2 + o3) // 2) // rows), 1),
        threadgroup=(TG_THREADS, 1, 1),
        output_shapes=[(n, o1), (n, o2), (n, o3)],
        output_dtypes=[mx.bfloat16, mx.bfloat16, mx.bfloat16],
    )
    return outs[0], outs[1], outs[2]


def nvfp4_hc_down_silu(
    x: mx.array,
    w_u32: mx.array,
    scale: mx.array,
    g_scale: mx.array,
    *,
    o: int,
    k: int,
    streams: int,
) -> mx.array:
    """Fused HC down projection + `/streams` + BF16 + SiLU for NVFP4."""
    global _k_hcd
    if _k_hcd is None:
        _k_hcd = mx.fast.metal_kernel(
            name="vt_nvfp4_hc_down_silu",
            input_names=["x", "w", "sc", "gs"],
            output_names=["out"],
            source=_SOURCE_NV_HC_DOWN,
            header=_HEADER,
        )
    n = int(x.shape[0])
    if not supported(n, k) or o <= 0 or o % 2 != 0 or streams <= 0:
        raise ValueError("nvfp4_hc_down_silu: unsupported shape")
    tg, lanes = (64, 32) if (o <= 512 and k >= 8192) else (TG_THREADS, _pow2_lanes(k // 16, 16))
    rows = tg // lanes
    out: mx.array = _k_hcd(
        inputs=[mx.contiguous(x), w_u32, scale, g_scale],
        template=[("NT", n), ("O", o), ("K", k), ("ROWS", rows), ("LANES", lanes), ("STREAMS", streams)],
        grid=(tg, -(-(o // 2) // rows), 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(n, o)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out


def nvfp4_hc_down_silu_inject(
    x: mx.array,
    w_u32: mx.array,
    scale: mx.array,
    g_scale: mx.array,
    w_inj: mx.array,
    *,
    o: int,
    k: int,
    streams: int,
) -> tuple[mx.array, mx.array]:
    """Fused HC down + SiLU and BF16 `block_inject` + `2*sigmoid` in 1 Metal launch."""
    global _k_hcd_inj
    if _k_hcd_inj is None:
        _k_hcd_inj = mx.fast.metal_kernel(
            name="vt_nvfp4_hc_down_silu_inject",
            input_names=["x", "w", "sc", "gs", "w_inj"],
            output_names=["out_down", "out_inj"],
            source=_SOURCE_NV_HC_DOWN_INJ,
            header=_HEADER,
        )
    n = int(x.shape[0])
    if not supported(n, k) or o <= 0 or o % 2 != 0 or streams <= 0:
        raise ValueError("nvfp4_hc_down_silu_inject: unsupported shape")
    tg, lanes = (64, 32) if (o <= 512 and k >= 8192) else (TG_THREADS, _pow2_lanes(k // 16, 16))
    rows = tg // lanes
    g_down = -(-(o // 2) // rows)
    outs = _k_hcd_inj(
        inputs=[mx.contiguous(x), w_u32, scale, g_scale, mx.contiguous(w_inj)],
        template=[
            ("NT", n), ("O", o), ("K", k), ("ROWS", rows), ("LANES", lanes),
            ("STREAMS", streams), ("G_DOWN", g_down), ("TG", tg),
        ],
        grid=(tg, g_down + streams, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(n, o), (n, streams)],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
    )
    return outs[0], outs[1]


def nvfp4_hc_up_mix(
    x: mx.array,
    w_u32: mx.array,
    scale: mx.array,
    g_scale: mx.array,
    normed: mx.array,
    *,
    hidden: int,
    k: int,
    streams: int,
) -> mx.array:
    """Fused HC up projection + sigmoid + stream mean using threadgroup-shared input `x` (`K <= 512`)."""
    global _k_hcu
    if _k_hcu is None:
        _k_hcu = mx.fast.metal_kernel(
            name="vt_nvfp4_hc_up_mix",
            input_names=["x", "w", "sc", "gs", "normed"],
            output_names=["out"],
            source=_SOURCE_NV_HC_UP_MIX,
            header=_HEADER,
        )
    n = int(x.shape[0])
    if not supported(n, k) or hidden <= 0 or hidden % 2 != 0 or k > 512 or streams <= 0:
        raise ValueError("nvfp4_hc_up_mix: unsupported shape")
    tg = 64
    lanes = _pow2_lanes(k // 16, 2)
    rows = tg // lanes
    out: mx.array = _k_hcu(
        inputs=[mx.contiguous(x), w_u32, scale, g_scale, mx.contiguous(normed)],
        template=[
            ("NT", n), ("H", hidden), ("K", k), ("ROWS", rows),
            ("LANES", lanes), ("STREAMS", streams), ("TG", tg),
        ],
        grid=(tg, -(-(hidden // 2) // rows), 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(n, hidden)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out


def nvfp4_swiglu_with_gate(
    x: mx.array,
    w_g: mx.array,
    s_g: mx.array,
    g_g: mx.array,
    w_u: mx.array,
    s_u: mx.array,
    g_u: mx.array,
    w_scalar_gate: mx.array,
    *,
    o: int,
    k: int,
) -> tuple[mx.array, mx.array]:
    """Fused shared_expert NVFP4 gate+up+SiLU and BF16 scalar sigmoid gate in 1 launch."""
    global _k_shg
    if _k_shg is None:
        _k_shg = mx.fast.metal_kernel(
            name="vt_nvfp4_swiglu_with_gate",
            input_names=["x", "w_g", "s_g", "gs_g", "w_u", "s_u", "gs_u", "w_gate"],
            output_names=["out", "gate_sig"],
            source=_SOURCE_NV_SWIGLU_GATE,
            header=_HEADER,
        )
    n = int(x.shape[0])
    if not supported(n, k) or o <= 0:
        raise ValueError("nvfp4_swiglu_with_gate: unsupported shape")
    lanes = _pow2_lanes(k // 16, 8)
    rows = TG_THREADS // lanes
    g_sw = -(-o // rows)
    outs = _k_shg(
        inputs=[mx.contiguous(x), w_g, s_g, g_g, w_u, s_u, g_u, mx.contiguous(w_scalar_gate)],
        template=[("NT", n), ("O", o), ("K", k), ("ROWS", rows), ("LANES", lanes), ("G_SWIGLU", g_sw)],
        grid=(TG_THREADS, g_sw + 1, 1),
        threadgroup=(TG_THREADS, 1, 1),
        output_shapes=[(n, o), (n,)],
        output_dtypes=[mx.bfloat16, mx.float32],
    )
    return outs[0], outs[1]


def nvfp4_linear_gated(
    x: mx.array,
    w_u32: mx.array,
    scale: mx.array,
    g_scale: mx.array,
    gate_sig: mx.array,
    *,
    o: int,
    k: int,
) -> mx.array:
    """Fused shared_expert NVFP4 down projection scaled by row-wise `gate_sig[N]`."""
    global _k_shd
    if _k_shd is None:
        _k_shd = mx.fast.metal_kernel(
            name="vt_nvfp4_linear_gated_2r",
            input_names=["x", "w", "sc", "gs", "gate_sig"],
            output_names=["out"],
            source=_SOURCE_NV_LINEAR_GATED_2R,
            header=_HEADER,
        )
    n = int(x.shape[0])
    if not supported(n, k) or o <= 0 or o % 2 != 0:
        raise ValueError("nvfp4_linear_gated: unsupported shape")
    lanes = _pow2_lanes(k // 16, 4)
    rows = TG_THREADS // lanes
    out: mx.array = _k_shd(
        inputs=[mx.contiguous(x), w_u32, scale, g_scale, mx.contiguous(gate_sig)],
        template=[("NT", n), ("O", o), ("K", k), ("ROWS", rows), ("LANES", lanes)],
        grid=(TG_THREADS, -(-(o // 2) // rows), 1),
        threadgroup=(TG_THREADS, 1, 1),
        output_shapes=[(n, o)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out


__all__ = [
    "MAX_TOKENS",
    "nvfp4_dequant_bf16",
    "nvfp4_hc_down_silu",
    "nvfp4_hc_down_silu_inject",
    "nvfp4_hc_up_mix",
    "nvfp4_linear",
    "nvfp4_linear_gated",
    "nvfp4_linear_pair",
    "nvfp4_linear_triple",
    "nvfp4_swiglu_with_gate",
    "nvfp4_verify_scales",
    "supported",
]
