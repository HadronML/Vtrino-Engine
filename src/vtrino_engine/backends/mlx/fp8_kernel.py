"""MLX の dense FP8（E4M3・block128 の BF16 scale）を直接読む高速 Metal kernel（既定 on）。

256 要素の定数キャッシュ表 `E4M3_LUT[256]` と `uint4`（16 byte 一括ロード）・低レジスタ設計（1 回 1 `float4` ずつ復元し
レジスタスピルを防止）・形状適応 `LANES`（`K < 1024` は 4 lane、`K >= 1024` は Apple Silicon の 128B キャッシュライン＝
FP8 block128 単位に一致する 8 lane、`O <= 1024 && K >= 4096` は 16 lane）により、M1〜M6 全世代で高実効帯域を引き出す。
`K` が 16 非倍数の小形状は 4 byte 単位の `uint` 経路で処理する。

前提（呼出側が守る）: 重みは検査済み（NaN code が無く、復元値が BF16 で厳密。`MLXBackend._exact_fp8` の記録がある）、
行数 ≤ MAX_TOKENS、入力次元は 4 の倍数、scale は [ceil(O/128), ceil(K/128)] の BF16。
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx

MAX_TOKENS = 8  # decode と検証 block（B ≤ 8）。これより多い行（prefill）は従来の経路
TG_THREADS = 128  # 4 SIMD group / threadgroup（M1〜M6 共通の最適スレッドグループ幅）
VEC4_ROWS_PER_GROUP = 8  # 16 非倍数用のフォールバック（1 行 = 1 warp = 32 thread）


def _choose_lanes(o: int, k: int) -> int:
    """出力行数 `o`・入力次元 `k`（16 の倍数）に応じて M1〜M6 全世代で高帯域な 1 行あたりレーン数（4/8/16）を返す。"""
    n16 = k >> 4
    if k < 512 or n16 < 8:
        return 4
    if o <= 1024 and k >= 4096 and n16 >= 16:
        return 16
    return 8


def _build_e4m3_lut_header() -> str:
    vals: list[str] = []
    vals_h: list[str] = []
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
        vals_h.append(f"{float(v)!r}h")
    rows = ",\n    ".join(", ".join(vals[i:i + 8]) for i in range(0, 256, 8))
    rows_h = ",\n    ".join(", ".join(vals_h[i:i + 8]) for i in range(0, 256, 8))
    return (
        f"constant float E4M3_LUT[256] = {{\n    {rows}\n}};\n"
        f"constant half E4M3_H[256] = {{\n    {rows_h}\n}};\n"
        "inline float4 e4m3_lut4(uint p) {\n"
        "    return float4(E4M3_LUT[p & 0xFFu], E4M3_LUT[(p >> 8) & 0xFFu],\n"
        "                  E4M3_LUT[(p >> 16) & 0xFFu], E4M3_LUT[p >> 24]);\n"
        "}\n"
        "inline float4 e4m3_h4(uint p) {\n"
        "    return float4(float(E4M3_H[p & 0xFFu]), float(E4M3_H[(p >> 8) & 0xFFu]),\n"
        "                  float(E4M3_H[(p >> 16) & 0xFFu]), float(E4M3_H[p >> 24]));\n"
        "}\n"
    )


_HEADER = _build_e4m3_lut_header()

# K が 16 の倍数向け: 低レジスタ＋適応 LANES（4/8/16）× uint4（16 FP8 バイト一括）× E4M3_LUT[256]
_SOURCE_LOWREG_V16 = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & (LANES - 1u);
    uint row = threadgroup_position_in_grid.y * ROWS + (tid / LANES);
    if (row >= O) return;

    float acc[NT];
    const device bfloat4* xp[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc[t] = 0.0f;
        xp[t] = (const device bfloat4*)(x + (ulong)t * K);
    }

    auto wr = (const device uint4*)(codes + (ulong)row * (K >> 2));
    auto sr = scale + (ulong)(row >> 7) * KB;

    uint n16 = K >> 4;
    for (uint i16 = sub_lane; i16 < n16; i16 += LANES) {
        uint k4 = i16 << 2;
        float s = float(sr[i16 >> 3]);
        uint4 p = wr[i16];
        float d[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) d[t] = 0.0f;
        { float4 w = e4m3_lut4(p.x);
          #pragma unroll
          for (int t = 0; t < NT; ++t) d[t] += dot(float4(xp[t][k4]), w); }
        { float4 w = e4m3_lut4(p.y);
          #pragma unroll
          for (int t = 0; t < NT; ++t) d[t] += dot(float4(xp[t][k4 + 1u]), w); }
        { float4 w = e4m3_lut4(p.z);
          #pragma unroll
          for (int t = 0; t < NT; ++t) d[t] += dot(float4(xp[t][k4 + 2u]), w); }
        { float4 w = e4m3_lut4(p.w);
          #pragma unroll
          for (int t = 0; t < NT; ++t) d[t] += dot(float4(xp[t][k4 + 3u]), w); }
        #pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = fma(s, d[t], acc[t]);
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float v = acc[t];
        if (LANES >= 2u)  v += simd_shuffle_xor(v, 1);
        if (LANES >= 4u)  v += simd_shuffle_xor(v, 2);
        if (LANES >= 8u)  v += simd_shuffle_xor(v, 4);
        if (LANES >= 16u) v += simd_shuffle_xor(v, 8);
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
        float4 w = e4m3_lut4(wr[k4]);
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
_kernel_v16_2r: Any = None
_kernel_v16_4r: Any = None
_kernel_v4: Any = None
_kernel_swiglu: Any = None
_kernel_swiglu_gate: Any = None
_kernel_linear_gated: Any = None
_kernel_linear_gated_2r: Any = None
_kernel_linear_pair: Any = None
_kernel_linear_pair_4r: Any = None
_kernel_linear_triple: Any = None
_kernel_linear_triple_4r: Any = None
_kernel_deq_bf16: Any = None
_kernel_hc_down: Any = None
_kernel_hc_down_inj: Any = None
_kernel_hc_down_inj_2r: Any = None
_kernel_hc_up_mix: Any = None
_kernel_hc_up_mix_2r: Any = None
_kernel_group_rms: Any = None
_kernel_group_rms_u4: Any = None
_kernel_hc_comb_grms_u4: Any = None
_kernel_cnm_predict: Any = None
_kernel_cnm_predict_u4: Any = None
_kernel_cnm_blend_u4: Any = None
_eps_f32_cache: dict[float, mx.array] = {}
_cnm_blend_params_cache: dict[tuple[float, float, float], mx.array] = {}


def _eps_arr(eps: float) -> mx.array:
    arr = _eps_f32_cache.get(eps)
    if arr is None:
        arr = mx.array([eps], dtype=mx.float32)
        if len(_eps_f32_cache) < 16:
            _eps_f32_cache[eps] = arr
    return arr


_SOURCE_GROUP_RMS_U4 = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint gy = threadgroup_position_in_grid.y;
    uint tok = gy / STREAMS;
    uint s = gy - tok * STREAMS;
    ulong base = ((ulong)tok * STREAMS + s) * H;
    ulong wbase = (ulong)s * H;
    auto xp = (const device uint4*)(x + base);
    auto wp = (const device uint4*)(w + wbase);
    auto op = (device uint4*)(out + base);
    uint h8 = H >> 3;
    uint4 r0 = uint4(0u), r1 = uint4(0u);
    float ss = 0.0f;
    if (tid < h8) {
        r0 = xp[tid];
        float4 v0 = float4(as_type<bfloat4>(r0.xy));
        float4 v1 = float4(as_type<bfloat4>(r0.zw));
        ss += dot(v0, v0) + dot(v1, v1);
    }
    if (tid + 256u < h8) {
        r1 = xp[tid + 256u];
        float4 v0 = float4(as_type<bfloat4>(r1.xy));
        float4 v1 = float4(as_type<bfloat4>(r1.zw));
        ss += dot(v0, v0) + dot(v1, v1);
    }
    ss = simd_sum(ss);
    threadgroup float red[8];
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) red[warp] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
    float inv = metal::rsqrt(tot / float(H) + eps[0]);
    if (tid < h8) {
        uint4 wu = wp[tid];
        float4 w0 = 1.0f + float4(as_type<bfloat4>(wu.xy));
        float4 w1 = 1.0f + float4(as_type<bfloat4>(wu.zw));
        uint4 ou;
        ou.xy = as_type<uint2>(bfloat4(float4(as_type<bfloat4>(r0.xy)) * inv * w0));
        ou.zw = as_type<uint2>(bfloat4(float4(as_type<bfloat4>(r0.zw)) * inv * w1));
        op[tid] = ou;
    }
    if (tid + 256u < h8) {
        uint4 wu = wp[tid + 256u];
        float4 w0 = 1.0f + float4(as_type<bfloat4>(wu.xy));
        float4 w1 = 1.0f + float4(as_type<bfloat4>(wu.zw));
        uint4 ou;
        ou.xy = as_type<uint2>(bfloat4(float4(as_type<bfloat4>(r1.xy)) * inv * w0));
        ou.zw = as_type<uint2>(bfloat4(float4(as_type<bfloat4>(r1.zw)) * inv * w1));
        op[tid + 256u] = ou;
    }
"""

_SOURCE_HC_COMBINE_GROUP_RMS_U4 = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint gy = threadgroup_position_in_grid.y;
    uint tok = gy / STREAMS;
    uint s = gy - tok * STREAMS;
    ulong base = ((ulong)tok * STREAMS + s) * H;
    ulong ybase = (ulong)tok * H;
    ulong wbase = (ulong)s * H;
    float cv = float(coef[(ulong)tok * STREAMS + s]);
    auto sp = (const device uint4*)(stream + base);
    auto yp = (const device uint4*)(sub + ybase);
    auto wp = (const device uint4*)(w + wbase);
    auto hp = (device uint4*)(h_out + base);
    auto np = (device uint4*)(normed + base);
    uint h8 = H >> 3;
    float4 v0a = float4(0.0f), v0b = float4(0.0f), v1a = float4(0.0f), v1b = float4(0.0f);
    float ss = 0.0f;
    if (tid < h8) {
        uint4 su = sp[tid], yu = yp[tid];
        bfloat4 b0 = bfloat4(float4(as_type<bfloat4>(su.xy)) + float4(as_type<bfloat4>(yu.xy)) * cv);
        bfloat4 b1 = bfloat4(float4(as_type<bfloat4>(su.zw)) + float4(as_type<bfloat4>(yu.zw)) * cv);
        uint4 hu;
        hu.xy = as_type<uint2>(b0);
        hu.zw = as_type<uint2>(b1);
        hp[tid] = hu;
        v0a = float4(b0);
        v0b = float4(b1);
        ss += dot(v0a, v0a) + dot(v0b, v0b);
    }
    if (tid + 256u < h8) {
        uint4 su = sp[tid + 256u], yu = yp[tid + 256u];
        bfloat4 b0 = bfloat4(float4(as_type<bfloat4>(su.xy)) + float4(as_type<bfloat4>(yu.xy)) * cv);
        bfloat4 b1 = bfloat4(float4(as_type<bfloat4>(su.zw)) + float4(as_type<bfloat4>(yu.zw)) * cv);
        uint4 hu;
        hu.xy = as_type<uint2>(b0);
        hu.zw = as_type<uint2>(b1);
        hp[tid + 256u] = hu;
        v1a = float4(b0);
        v1b = float4(b1);
        ss += dot(v1a, v1a) + dot(v1b, v1b);
    }
    ss = simd_sum(ss);
    threadgroup float red[8];
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) red[warp] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
    float inv = metal::rsqrt(tot / float(H) + eps[0]);
    if (tid < h8) {
        uint4 wu = wp[tid];
        float4 w0 = 1.0f + float4(as_type<bfloat4>(wu.xy));
        float4 w1 = 1.0f + float4(as_type<bfloat4>(wu.zw));
        uint4 ou;
        ou.xy = as_type<uint2>(bfloat4(v0a * inv * w0));
        ou.zw = as_type<uint2>(bfloat4(v0b * inv * w1));
        np[tid] = ou;
    }
    if (tid + 256u < h8) {
        uint4 wu = wp[tid + 256u];
        float4 w0 = 1.0f + float4(as_type<bfloat4>(wu.xy));
        float4 w1 = 1.0f + float4(as_type<bfloat4>(wu.zw));
        uint4 ou;
        ou.xy = as_type<uint2>(bfloat4(v1a * inv * w0));
        ou.zw = as_type<uint2>(bfloat4(v1b * inv * w1));
        np[tid + 256u] = ou;
    }
"""

_SOURCE_CNM_BLEND_U4 = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint tok = threadgroup_position_in_grid.y;
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    uint h8 = H >> 3;
    threadgroup float red[8][8];
    float inv[8];
    for (uint s = 0u; s < STREAMS; ++s) {
        auto xp = (const device uint4*)(x + ((ulong)tok * STREAMS + s) * H);
        float ss = 0.0f;
        for (uint i = tid; i < h8; i += 256u) {
            uint4 u = xp[i];
            float4 v0 = float4(as_type<bfloat4>(u.xy));
            float4 v1 = float4(as_type<bfloat4>(u.zw));
            ss += dot(v0, v0) + dot(v1, v1);
        }
        ss = simd_sum(ss);
        if (lane == 0u) red[s][warp] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 0u; s < STREAMS; ++s) {
        float tot = red[s][0] + red[s][1] + red[s][2] + red[s][3] + red[s][4] + red[s][5] + red[s][6] + red[s][7];
        inv[s] = metal::rsqrt(tot / float(H) + params[0]);
    }
    auto mp = (const device uint4*)(mm + (ulong)tok * H);
    auto op = (device uint4*)(out + (ulong)tok * H);
    float sc = params[1] / float(STREAMS);
    float bm = params[2];
    for (uint i = tid; i < h8; i += 256u) {
        float4 a0 = float4(0.0f), a1 = float4(0.0f);
        for (uint s = 0u; s < STREAMS; ++s) {
            uint4 xu = ((const device uint4*)(x + ((ulong)tok * STREAMS + s) * H))[i];
            uint4 wu = ((const device uint4*)(w + (ulong)s * H))[i];
            float4 x0 = float4(as_type<bfloat4>(xu.xy)), x1 = float4(as_type<bfloat4>(xu.zw));
            float4 w0 = 1.0f + float4(as_type<bfloat4>(wu.xy)), w1 = 1.0f + float4(as_type<bfloat4>(wu.zw));
            a0 += x0 * inv[s] * w0;
            a1 += x1 * inv[s] * w1;
        }
        uint4 mu = mp[i];
        float4 m0 = float4(as_type<bfloat4>(mu.xy)), m1 = float4(as_type<bfloat4>(mu.zw));
        uint4 out_u;
        out_u.xy = as_type<uint2>(bfloat4(a0 * sc + m0 * bm));
        out_u.zw = as_type<uint2>(bfloat4(a1 * sc + m1 * bm));
        op[i] = out_u;
    }
"""

_SOURCE_CNM_PREDICT_U4 = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint tok = threadgroup_position_in_grid.y;
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    uint h8 = H >> 3;
    threadgroup float red[8][8];
    float inv[8];
    for (uint s = 0u; s < STREAMS; ++s) {
        auto xp = (const device uint4*)(x + ((ulong)tok * STREAMS + s) * H);
        float ss = 0.0f;
        for (uint i = tid; i < h8; i += 256u) {
            uint4 u = xp[i];
            float4 v0 = float4(as_type<bfloat4>(u.xy));
            float4 v1 = float4(as_type<bfloat4>(u.zw));
            ss += dot(v0, v0) + dot(v1, v1);
        }
        ss = simd_sum(ss);
        if (lane == 0u) red[s][warp] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 0u; s < STREAMS; ++s) {
        float tot = red[s][0] + red[s][1] + red[s][2] + red[s][3] + red[s][4] + red[s][5] + red[s][6] + red[s][7];
        inv[s] = metal::rsqrt(tot / float(H) + eps[0]);
    }
    auto op = (device uint4*)(out + (ulong)tok * H);
    float scale = 0.72f / float(STREAMS);
    for (uint i = tid; i < h8; i += 256u) {
        float4 a0 = float4(0.0f), a1 = float4(0.0f);
        for (uint s = 0u; s < STREAMS; ++s) {
            uint4 xu = ((const device uint4*)(x + ((ulong)tok * STREAMS + s) * H))[i];
            uint4 wu = ((const device uint4*)(w + (ulong)s * H))[i];
            float4 x0 = float4(as_type<bfloat4>(xu.xy)), x1 = float4(as_type<bfloat4>(xu.zw));
            float4 w0 = 1.0f + float4(as_type<bfloat4>(wu.xy)), w1 = 1.0f + float4(as_type<bfloat4>(wu.zw));
            a0 += x0 * inv[s] * w0;
            a1 += x1 * inv[s] * w1;
        }
        uint4 out_u;
        out_u.xy = as_type<uint2>(bfloat4(a0 * scale));
        out_u.zw = as_type<uint2>(bfloat4(a1 * scale));
        op[i] = out_u;
    }
"""

_SOURCE_GROUP_RMS_BF16 = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint s = threadgroup_position_in_grid.y;
    uint tok = threadgroup_position_in_grid.z;
    uint base = (tok * STREAMS + s) * H;
    uint wbase = s * H;
    auto xp = (const device bfloat4*)(x + base);
    auto wp = (const device bfloat4*)(w + wbase);
    auto op = (device bfloat4*)(out + base);
    uint h4 = H >> 2;
    float ss = 0.0f;
    for (uint i = tid; i < h4; i += TG) {
        float4 v = float4(xp[i]);
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    threadgroup float red[8];
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) red[warp] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint k = 0u; k < (TG >> 5); ++k) tot += red[k];
    float inv = metal::rsqrt(tot / float(H) + eps[0]);
    for (uint i = tid; i < h4; i += TG) {
        float4 v = float4(xp[i]);
        float4 wv = 1.0f + float4(wp[i]);
        op[i] = bfloat4(v * inv * wv);
    }
"""

_SOURCE_CNM_PREDICT_BF16 = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint tok = threadgroup_position_in_grid.y;
    uint h4 = H >> 2;
    threadgroup float red[8][8];
    uint warp = tid >> 5;
    uint lane = tid & 31u;
    float inv[8];
    for (uint s = 0u; s < STREAMS; ++s) {
        auto xp = (const device bfloat4*)(x + (tok * STREAMS + s) * H);
        float ss = 0.0f;
        for (uint i = tid; i < h4; i += TG) {
            float4 v = float4(xp[i]);
            ss += dot(v, v);
        }
        ss = simd_sum(ss);
        if (lane == 0u) red[s][warp] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 0u; s < STREAMS; ++s) {
        float tot = 0.0f;
        for (uint k = 0u; k < (TG >> 5); ++k) tot += red[s][k];
        inv[s] = metal::rsqrt(tot / float(H) + eps[0]);
    }
    auto op = (device bfloat4*)(out + tok * H);
    float scale = 0.72f / float(STREAMS);
    for (uint i = tid; i < h4; i += TG) {
        float4 acc = float4(0.0f);
        for (uint s = 0u; s < STREAMS; ++s) {
            auto xp = (const device bfloat4*)(x + (tok * STREAMS + s) * H);
            auto wp = (const device bfloat4*)(w + s * H);
            acc += float4(xp[i]) * inv[s] * (1.0f + float4(wp[i]));
        }
        op[i] = bfloat4(acc * scale);
    }
"""

# 大形状（2<=NT<=4・O%128==0・2048<=K<=4096）向け 4 行/スレッド + uint4 x 共有 + 512B half LUT（16 lane）
_SOURCE_4ROW_LR_H16 = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & 15u;
    uint row0 = (threadgroup_position_in_grid.y * 8u + (tid >> 4u)) * 4u;
    if (row0 >= O) return;
    float4 acc[NT];
    const device uint4* xp[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { acc[t] = float4(0.0f); xp[t] = (const device uint4*)(x + (ulong)t * K); }
    uint sw = K >> 2;
    auto wr0 = (const device uint4*)(codes + (ulong)(row0 + 0u) * sw);
    auto wr1 = (const device uint4*)(codes + (ulong)(row0 + 1u) * sw);
    auto wr2 = (const device uint4*)(codes + (ulong)(row0 + 2u) * sw);
    auto wr3 = (const device uint4*)(codes + (ulong)(row0 + 3u) * sw);
    auto sr = scale + (ulong)(row0 >> 7) * KB;
    uint n16 = K >> 4;
    for (uint i16 = sub_lane; i16 < n16; i16 += 16u) {
        uint k8 = i16 << 1;
        float s = float(sr[i16 >> 3]);
        uint4 p0 = wr0[i16], p1 = wr1[i16], p2 = wr2[i16], p3 = wr3[i16];
        float4 x0[NT], x1[NT], x2[NT], x3[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            uint4 xu0 = xp[t][k8], xu1 = xp[t][k8 + 1u];
            x0[t] = float4(as_type<bfloat4>(xu0.xy)); x1[t] = float4(as_type<bfloat4>(xu0.zw));
            x2[t] = float4(as_type<bfloat4>(xu1.xy)); x3[t] = float4(as_type<bfloat4>(xu1.zw));
        }
        { float4 wa = e4m3_h4(p0.x), wb = e4m3_h4(p0.y), wc = e4m3_h4(p0.z), wd = e4m3_h4(p0.w);
          #pragma unroll
          for (int t = 0; t < NT; ++t) acc[t].x = fma(s, dot(x0[t], wa) + dot(x1[t], wb) + dot(x2[t], wc) + dot(x3[t], wd), acc[t].x); }
        { float4 wa = e4m3_h4(p1.x), wb = e4m3_h4(p1.y), wc = e4m3_h4(p1.z), wd = e4m3_h4(p1.w);
          #pragma unroll
          for (int t = 0; t < NT; ++t) acc[t].y = fma(s, dot(x0[t], wa) + dot(x1[t], wb) + dot(x2[t], wc) + dot(x3[t], wd), acc[t].y); }
        { float4 wa = e4m3_h4(p2.x), wb = e4m3_h4(p2.y), wc = e4m3_h4(p2.z), wd = e4m3_h4(p2.w);
          #pragma unroll
          for (int t = 0; t < NT; ++t) acc[t].z = fma(s, dot(x0[t], wa) + dot(x1[t], wb) + dot(x2[t], wc) + dot(x3[t], wd), acc[t].z); }
        { float4 wa = e4m3_h4(p3.x), wb = e4m3_h4(p3.y), wc = e4m3_h4(p3.z), wd = e4m3_h4(p3.w);
          #pragma unroll
          for (int t = 0; t < NT; ++t) acc[t].w = fma(s, dot(x0[t], wa) + dot(x1[t], wb) + dot(x2[t], wc) + dot(x3[t], wd), acc[t].w); }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float4 v = acc[t];
        v += simd_shuffle_xor(v, 1); v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 4); v += simd_shuffle_xor(v, 8);
        if (sub_lane == 0u) {
            out[(ulong)t * O + row0 + 0u] = static_cast<OutT>(v.x);
            out[(ulong)t * O + row0 + 1u] = static_cast<OutT>(v.y);
            out[(ulong)t * O + row0 + 2u] = static_cast<OutT>(v.z);
            out[(ulong)t * O + row0 + 3u] = static_cast<OutT>(v.w);
        }
    }
"""

_SOURCE_LINEAR_PAIR_4R = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & 15u;
    uint grow0 = (threadgroup_position_in_grid.y * 8u + (tid >> 4u)) * 4u;
    if (grow0 >= O1 + O2) return;
    bool is2 = grow0 >= O1;
    uint row0 = is2 ? (grow0 - O1) : grow0;
    const device uint* c_ptr = is2 ? c2 : c1;
    uint sw = K >> 2;
    auto wr0 = (const device uint4*)(c_ptr + (ulong)(row0 + 0u) * sw);
    auto wr1 = (const device uint4*)(c_ptr + (ulong)(row0 + 1u) * sw);
    auto wr2 = (const device uint4*)(c_ptr + (ulong)(row0 + 2u) * sw);
    auto wr3 = (const device uint4*)(c_ptr + (ulong)(row0 + 3u) * sw);
    ulong s_base = (ulong)(row0 >> 7) * KB;
    float4 acc[NT];
    const device uint4* xp[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { acc[t] = float4(0.0f); xp[t] = (const device uint4*)(x + (ulong)t * K); }
    uint n16 = K >> 4;
    for (uint i16 = sub_lane; i16 < n16; i16 += 16u) {
        uint k8 = i16 << 1;
        ulong si = s_base + (i16 >> 3);
        float s = float(is2 ? s2[si] : s1[si]);
        uint4 p0 = wr0[i16], p1 = wr1[i16], p2 = wr2[i16], p3 = wr3[i16];
        float4 x0[NT], x1[NT], x2[NT], x3[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            uint4 xu0 = xp[t][k8], xu1 = xp[t][k8 + 1u];
            x0[t] = float4(as_type<bfloat4>(xu0.xy)); x1[t] = float4(as_type<bfloat4>(xu0.zw));
            x2[t] = float4(as_type<bfloat4>(xu1.xy)); x3[t] = float4(as_type<bfloat4>(xu1.zw));
        }
        { float4 wa = e4m3_h4(p0.x), wb = e4m3_h4(p0.y), wc = e4m3_h4(p0.z), wd = e4m3_h4(p0.w);
          #pragma unroll
          for (int t = 0; t < NT; ++t) acc[t].x = fma(s, dot(x0[t], wa) + dot(x1[t], wb) + dot(x2[t], wc) + dot(x3[t], wd), acc[t].x); }
        { float4 wa = e4m3_h4(p1.x), wb = e4m3_h4(p1.y), wc = e4m3_h4(p1.z), wd = e4m3_h4(p1.w);
          #pragma unroll
          for (int t = 0; t < NT; ++t) acc[t].y = fma(s, dot(x0[t], wa) + dot(x1[t], wb) + dot(x2[t], wc) + dot(x3[t], wd), acc[t].y); }
        { float4 wa = e4m3_h4(p2.x), wb = e4m3_h4(p2.y), wc = e4m3_h4(p2.z), wd = e4m3_h4(p2.w);
          #pragma unroll
          for (int t = 0; t < NT; ++t) acc[t].z = fma(s, dot(x0[t], wa) + dot(x1[t], wb) + dot(x2[t], wc) + dot(x3[t], wd), acc[t].z); }
        { float4 wa = e4m3_h4(p3.x), wb = e4m3_h4(p3.y), wc = e4m3_h4(p3.z), wd = e4m3_h4(p3.w);
          #pragma unroll
          for (int t = 0; t < NT; ++t) acc[t].w = fma(s, dot(x0[t], wa) + dot(x1[t], wb) + dot(x2[t], wc) + dot(x3[t], wd), acc[t].w); }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float4 v = acc[t];
        v += simd_shuffle_xor(v, 1); v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 4); v += simd_shuffle_xor(v, 8);
        if (sub_lane == 0u) {
            if (!is2) {
                ulong ob = (ulong)t * O1 + row0;
                out1[ob + 0u] = bfloat16_t(v.x); out1[ob + 1u] = bfloat16_t(v.y);
                out1[ob + 2u] = bfloat16_t(v.z); out1[ob + 3u] = bfloat16_t(v.w);
            } else {
                ulong ob = (ulong)t * O2 + row0;
                out2[ob + 0u] = bfloat16_t(v.x); out2[ob + 1u] = bfloat16_t(v.y);
                out2[ob + 2u] = bfloat16_t(v.z); out2[ob + 3u] = bfloat16_t(v.w);
            }
        }
    }
"""

_SOURCE_LINEAR_TRIPLE_4R = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & 15u;
    uint grow0 = (threadgroup_position_in_grid.y * 8u + (tid >> 4u)) * 4u;
    uint o12 = O1 + O2;
    if (grow0 >= o12 + O3) return;
    uint which = (grow0 < O1) ? 0u : ((grow0 < o12) ? 1u : 2u);
    uint row0 = (which == 0u) ? grow0 : ((which == 1u) ? (grow0 - O1) : (grow0 - o12));
    const device uint* c_ptr = (which == 0u) ? c1 : ((which == 1u) ? c2 : c3);
    uint sw = K >> 2;
    auto wr0 = (const device uint4*)(c_ptr + (ulong)(row0 + 0u) * sw);
    auto wr1 = (const device uint4*)(c_ptr + (ulong)(row0 + 1u) * sw);
    auto wr2 = (const device uint4*)(c_ptr + (ulong)(row0 + 2u) * sw);
    auto wr3 = (const device uint4*)(c_ptr + (ulong)(row0 + 3u) * sw);
    ulong s_base = (ulong)(row0 >> 7) * KB;
    float4 acc[NT];
    const device uint4* xp[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { acc[t] = float4(0.0f); xp[t] = (const device uint4*)(x + (ulong)t * K); }
    uint n16 = K >> 4;
    for (uint i16 = sub_lane; i16 < n16; i16 += 16u) {
        uint k8 = i16 << 1;
        ulong si = s_base + (i16 >> 3);
        float s = float((which == 0u) ? s1[si] : ((which == 1u) ? s2[si] : s3[si]));
        uint4 p0 = wr0[i16], p1 = wr1[i16], p2 = wr2[i16], p3 = wr3[i16];
        float4 x0[NT], x1[NT], x2[NT], x3[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            uint4 xu0 = xp[t][k8], xu1 = xp[t][k8 + 1u];
            x0[t] = float4(as_type<bfloat4>(xu0.xy)); x1[t] = float4(as_type<bfloat4>(xu0.zw));
            x2[t] = float4(as_type<bfloat4>(xu1.xy)); x3[t] = float4(as_type<bfloat4>(xu1.zw));
        }
        { float4 wa = e4m3_h4(p0.x), wb = e4m3_h4(p0.y), wc = e4m3_h4(p0.z), wd = e4m3_h4(p0.w);
          #pragma unroll
          for (int t = 0; t < NT; ++t) acc[t].x = fma(s, dot(x0[t], wa) + dot(x1[t], wb) + dot(x2[t], wc) + dot(x3[t], wd), acc[t].x); }
        { float4 wa = e4m3_h4(p1.x), wb = e4m3_h4(p1.y), wc = e4m3_h4(p1.z), wd = e4m3_h4(p1.w);
          #pragma unroll
          for (int t = 0; t < NT; ++t) acc[t].y = fma(s, dot(x0[t], wa) + dot(x1[t], wb) + dot(x2[t], wc) + dot(x3[t], wd), acc[t].y); }
        { float4 wa = e4m3_h4(p2.x), wb = e4m3_h4(p2.y), wc = e4m3_h4(p2.z), wd = e4m3_h4(p2.w);
          #pragma unroll
          for (int t = 0; t < NT; ++t) acc[t].z = fma(s, dot(x0[t], wa) + dot(x1[t], wb) + dot(x2[t], wc) + dot(x3[t], wd), acc[t].z); }
        { float4 wa = e4m3_h4(p3.x), wb = e4m3_h4(p3.y), wc = e4m3_h4(p3.z), wd = e4m3_h4(p3.w);
          #pragma unroll
          for (int t = 0; t < NT; ++t) acc[t].w = fma(s, dot(x0[t], wa) + dot(x1[t], wb) + dot(x2[t], wc) + dot(x3[t], wd), acc[t].w); }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float4 v = acc[t];
        v += simd_shuffle_xor(v, 1); v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 4); v += simd_shuffle_xor(v, 8);
        if (sub_lane == 0u) {
            if (which == 0u) {
                ulong ob = (ulong)t * O1 + row0;
                out1[ob + 0u] = bfloat16_t(v.x); out1[ob + 1u] = bfloat16_t(v.y);
                out1[ob + 2u] = bfloat16_t(v.z); out1[ob + 3u] = bfloat16_t(v.w);
            } else if (which == 1u) {
                ulong ob = (ulong)t * O2 + row0;
                out2[ob + 0u] = bfloat16_t(v.x); out2[ob + 1u] = bfloat16_t(v.y);
                out2[ob + 2u] = bfloat16_t(v.z); out2[ob + 3u] = bfloat16_t(v.w);
            } else {
                ulong ob = (ulong)t * O3 + row0;
                out3[ob + 0u] = bfloat16_t(v.x); out3[ob + 1u] = bfloat16_t(v.y);
                out3[ob + 2u] = bfloat16_t(v.z); out3[ob + 3u] = bfloat16_t(v.w);
            }
        }
    }
"""

# HC down_proj + block_inject 融合: 同一入力 normed 上で down/STREAMS->SiLU と 2*sigmoid(normed@w_inj/STREAMS) を 1 launch で計算
_SOURCE_HC_DOWN_SILU_INJECT = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint tgy = threadgroup_position_in_grid.y;
    if (tgy >= G_DOWN) {
        uint s_idx = tgy - G_DOWN;
        if (s_idx >= STREAMS) return;
        uint lane = tid & 31u, warp = tid >> 5u;
        const device bfloat4* wp = (const device bfloat4*)(w_inj + (ulong)s_idx * K);
        float acc[NT];
        const device bfloat4* xp[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            acc[t] = 0.0f;
            xp[t] = (const device bfloat4*)(x + (ulong)t * K);
        }
        uint n4 = K >> 2;
        for (uint i = tid; i < n4; i += 128u) {
            float4 wv = float4(wp[i]);
            #pragma unroll
            for (int t = 0; t < NT; ++t) acc[t] += dot(float4(xp[t][i]), wv);
        }
        threadgroup float sm[NT][4];
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            float sv = simd_sum(acc[t]);
            if (lane == 0u) sm[t][warp] = sv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < uint(NT)) {
            float tot = sm[tid][0] + sm[tid][1] + sm[tid][2] + sm[tid][3];
            float lg = float(bfloat16_t(tot * (1.0f / float(STREAMS))));
            out_inj[(ulong)tid * uint(STREAMS) + s_idx] = bfloat16_t(2.0f / (1.0f + metal::exp(-lg)));
        }
        return;
    }
    uint sub_lane = tid & (LANES - 1u);
    uint row = tgy * ROWS + (tid / LANES);
    if (row >= O) return;
    float acc[NT];
    const device bfloat4* xp[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc[t] = 0.0f;
        xp[t] = (const device bfloat4*)(x + (ulong)t * K);
    }
    auto wr = (const device uint4*)(codes + (ulong)row * (K >> 2));
    auto sr = scale + (ulong)(row >> 7) * KB;
    uint n16 = K >> 4;
    for (uint i16 = sub_lane; i16 < n16; i16 += LANES) {
        uint k4 = i16 << 2;
        float s = float(sr[i16 >> 3]);
        uint4 p = wr[i16];
        float d[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) d[t] = 0.0f;
        { float4 w = e4m3_lut4(p.x);
          #pragma unroll
          for (int t = 0; t < NT; ++t) d[t] += dot(float4(xp[t][k4]), w); }
        { float4 w = e4m3_lut4(p.y);
          #pragma unroll
          for (int t = 0; t < NT; ++t) d[t] += dot(float4(xp[t][k4 + 1u]), w); }
        { float4 w = e4m3_lut4(p.z);
          #pragma unroll
          for (int t = 0; t < NT; ++t) d[t] += dot(float4(xp[t][k4 + 2u]), w); }
        { float4 w = e4m3_lut4(p.w);
          #pragma unroll
          for (int t = 0; t < NT; ++t) d[t] += dot(float4(xp[t][k4 + 3u]), w); }
        #pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = fma(s, d[t], acc[t]);
    }
    float inv_c = 1.0f / float(STREAMS);
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float v = acc[t];
        if (LANES >= 2u)  v += simd_shuffle_xor(v, 1);
        if (LANES >= 4u)  v += simd_shuffle_xor(v, 2);
        if (LANES >= 8u)  v += simd_shuffle_xor(v, 4);
        if (LANES >= 16u) v += simd_shuffle_xor(v, 8);
        if (sub_lane == 0u) {
            float z = float(bfloat16_t(v * inv_c));
            out_down[(ulong)t * O + row] = bfloat16_t(z / (1.0f + metal::exp(-z)));
        }
    }
"""

# 2 行列ゼロコピー融合 FP8 線形（GDN in_proj_qkv + in_proj_z 向け。重みコピー無し・1 launch で全帯域活用）
_SOURCE_LINEAR_PAIR = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & (LANES - 1u);
    uint grow = threadgroup_position_in_grid.y * ROWS + (tid / LANES);
    if (grow >= O1 + O2) return;
    bool is2 = grow >= O1;
    uint row = is2 ? (grow - O1) : grow;
    const device uint4* wr = (const device uint4*)((is2 ? c2 : c1) + (ulong)row * (K >> 2));
    ulong s_base = (ulong)(row >> 7) * KB;
    float acc[NT];
    const device bfloat4* xp[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc[t] = 0.0f;
        xp[t] = (const device bfloat4*)(x + (ulong)t * K);
    }
    uint n16 = K >> 4;
    for (uint i16 = sub_lane; i16 < n16; i16 += LANES) {
        uint k4 = i16 << 2;
        float s = float(is2 ? s2[s_base + (i16 >> 3)] : s1[s_base + (i16 >> 3)]);
        uint4 p = wr[i16];
        float d[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) d[t] = 0.0f;
        { float4 w = e4m3_lut4(p.x);
          #pragma unroll
          for (int t = 0; t < NT; ++t) d[t] += dot(float4(xp[t][k4]), w); }
        { float4 w = e4m3_lut4(p.y);
          #pragma unroll
          for (int t = 0; t < NT; ++t) d[t] += dot(float4(xp[t][k4 + 1u]), w); }
        { float4 w = e4m3_lut4(p.z);
          #pragma unroll
          for (int t = 0; t < NT; ++t) d[t] += dot(float4(xp[t][k4 + 2u]), w); }
        { float4 w = e4m3_lut4(p.w);
          #pragma unroll
          for (int t = 0; t < NT; ++t) d[t] += dot(float4(xp[t][k4 + 3u]), w); }
        #pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = fma(s, d[t], acc[t]);
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float v = acc[t];
        if (LANES >= 2u)  v += simd_shuffle_xor(v, 1);
        if (LANES >= 4u)  v += simd_shuffle_xor(v, 2);
        if (LANES >= 8u)  v += simd_shuffle_xor(v, 4);
        if (LANES >= 16u) v += simd_shuffle_xor(v, 8);
        if (sub_lane == 0u) {
            if (!is2) out1[(ulong)t * O1 + row] = bfloat16_t(v);
            else      out2[(ulong)t * O2 + row] = bfloat16_t(v);
        }
    }
"""

# 3 行列ゼロコピー融合 FP8 線形（QSA q_proj + k_proj + v_proj 向け。3 launch → 1 launch・重みコピー無し）
_SOURCE_LINEAR_TRIPLE = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & (LANES - 1u);
    uint grow = threadgroup_position_in_grid.y * ROWS + (tid / LANES);
    uint o12 = O1 + O2;
    if (grow >= o12 + O3) return;
    uint which = (grow < O1) ? 0u : ((grow < o12) ? 1u : 2u);
    uint row = (which == 0u) ? grow : ((which == 1u) ? (grow - O1) : (grow - o12));
    const device uint* c_ptr = (which == 0u) ? c1 : ((which == 1u) ? c2 : c3);
    const device uint4* wr = (const device uint4*)(c_ptr + (ulong)row * (K >> 2));
    ulong s_base = (ulong)(row >> 7) * KB;
    float acc[NT];
    const device bfloat4* xp[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc[t] = 0.0f;
        xp[t] = (const device bfloat4*)(x + (ulong)t * K);
    }
    uint n16 = K >> 4;
    for (uint i16 = sub_lane; i16 < n16; i16 += LANES) {
        uint k4 = i16 << 2;
        ulong si = s_base + (i16 >> 3);
        float s = float((which == 0u) ? s1[si] : ((which == 1u) ? s2[si] : s3[si]));
        uint4 p = wr[i16];
        float d[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) d[t] = 0.0f;
        { float4 w = e4m3_lut4(p.x);
          #pragma unroll
          for (int t = 0; t < NT; ++t) d[t] += dot(float4(xp[t][k4]), w); }
        { float4 w = e4m3_lut4(p.y);
          #pragma unroll
          for (int t = 0; t < NT; ++t) d[t] += dot(float4(xp[t][k4 + 1u]), w); }
        { float4 w = e4m3_lut4(p.z);
          #pragma unroll
          for (int t = 0; t < NT; ++t) d[t] += dot(float4(xp[t][k4 + 2u]), w); }
        { float4 w = e4m3_lut4(p.w);
          #pragma unroll
          for (int t = 0; t < NT; ++t) d[t] += dot(float4(xp[t][k4 + 3u]), w); }
        #pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = fma(s, d[t], acc[t]);
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float v = acc[t];
        if (LANES >= 2u)  v += simd_shuffle_xor(v, 1);
        if (LANES >= 4u)  v += simd_shuffle_xor(v, 2);
        if (LANES >= 8u)  v += simd_shuffle_xor(v, 4);
        if (LANES >= 16u) v += simd_shuffle_xor(v, 8);
        if (sub_lane == 0u) {
            if (which == 0u)      out1[(ulong)t * O1 + row] = bfloat16_t(v);
            else if (which == 1u) out2[(ulong)t * O2 + row] = bfloat16_t(v);
            else                  out3[(ulong)t * O3 + row] = bfloat16_t(v);
        }
    }
"""

# shared_expert gate+up+SiLU と scalar_gate (sigmoid(x @ w_gate)) の 1 launch 融合
_SOURCE_SWIGLU_WITH_GATE = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint tgy = threadgroup_position_in_grid.y;
    if (tgy >= G_SWIGLU) {
        uint lane = tid & 31u, warp = tid >> 5u;
        const device bfloat4* wp = (const device bfloat4*)(w_gate);
        float acc[NT];
        const device bfloat4* xp[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            acc[t] = 0.0f;
            xp[t] = (const device bfloat4*)(x + (ulong)t * K);
        }
        uint n4 = K >> 2;
        for (uint i = tid; i < n4; i += 128u) {
            float4 wv = float4(wp[i]);
            #pragma unroll
            for (int t = 0; t < NT; ++t) acc[t] += dot(float4(xp[t][i]), wv);
        }
        threadgroup float sm[NT][4];
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            float sv = simd_sum(acc[t]);
            if (lane == 0u) sm[t][warp] = sv;
        }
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
    float acc_g[NT], acc_u[NT];
    const device bfloat4* xp[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc_g[t] = 0.0f;
        acc_u[t] = 0.0f;
        xp[t] = (const device bfloat4*)(x + (ulong)t * K);
    }
    auto wg = (const device uint4*)(c_gate + (ulong)row * (K >> 2));
    auto wu = (const device uint4*)(c_up   + (ulong)row * (K >> 2));
    auto sg = s_gate + (ulong)(row >> 7) * KB;
    auto su = s_up   + (ulong)(row >> 7) * KB;
    uint n16 = K >> 4;
    for (uint i16 = sub_lane; i16 < n16; i16 += LANES) {
        uint k4 = i16 << 2;
        float sv_g = float(sg[i16 >> 3]);
        float sv_u = float(su[i16 >> 3]);
        uint4 pg = wg[i16];
        uint4 pu = wu[i16];
        float dg[NT], du[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) { dg[t] = 0.0f; du[t] = 0.0f; }
        { float4 gw = e4m3_h4(pg.x), uw = e4m3_h4(pu.x);
          #pragma unroll
          for (int t = 0; t < NT; ++t) { float4 xv = float4(xp[t][k4]); dg[t] += dot(xv, gw); du[t] += dot(xv, uw); } }
        { float4 gw = e4m3_h4(pg.y), uw = e4m3_h4(pu.y);
          #pragma unroll
          for (int t = 0; t < NT; ++t) { float4 xv = float4(xp[t][k4 + 1u]); dg[t] += dot(xv, gw); du[t] += dot(xv, uw); } }
        { float4 gw = e4m3_h4(pg.z), uw = e4m3_h4(pu.z);
          #pragma unroll
          for (int t = 0; t < NT; ++t) { float4 xv = float4(xp[t][k4 + 2u]); dg[t] += dot(xv, gw); du[t] += dot(xv, uw); } }
        { float4 gw = e4m3_h4(pg.w), uw = e4m3_h4(pu.w);
          #pragma unroll
          for (int t = 0; t < NT; ++t) { float4 xv = float4(xp[t][k4 + 3u]); dg[t] += dot(xv, gw); du[t] += dot(xv, uw); } }
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            acc_g[t] = fma(sv_g, dg[t], acc_g[t]);
            acc_u[t] = fma(sv_u, du[t], acc_u[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float gv = acc_g[t], uv = acc_u[t];
        if (LANES >= 2u)  { gv += simd_shuffle_xor(gv, 1); uv += simd_shuffle_xor(uv, 1); }
        if (LANES >= 4u)  { gv += simd_shuffle_xor(gv, 2); uv += simd_shuffle_xor(uv, 2); }
        if (LANES >= 8u)  { gv += simd_shuffle_xor(gv, 4); uv += simd_shuffle_xor(uv, 4); }
        if (LANES >= 16u) { gv += simd_shuffle_xor(gv, 8); uv += simd_shuffle_xor(uv, 8); }
        if (sub_lane == 0u) {
            float gbf = float(bfloat16_t(gv));
            float ubf = float(bfloat16_t(uv));
            float sv = float(bfloat16_t(gbf / (1.0f + metal::exp(-gbf))));
            out[(ulong)t * O + row] = bfloat16_t(sv * ubf);
        }
    }
"""

# shared_expert down_proj + 行スカラー gate_sig 乗算の 1 launch 融合（`fp8_linear` + `_shared_scale_c` と bit 完全一致）
_SOURCE_LINEAR_GATED = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & (LANES - 1u);
    uint row = threadgroup_position_in_grid.y * ROWS + (tid / LANES);
    if (row >= O) return;
    float acc[NT];
    const device bfloat4* xp[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc[t] = 0.0f;
        xp[t] = (const device bfloat4*)(x + (ulong)t * K);
    }
    auto wr = (const device uint4*)(codes + (ulong)row * (K >> 2));
    auto sr = scale + (ulong)(row >> 7) * KB;
    uint n16 = K >> 4;
    for (uint i16 = sub_lane; i16 < n16; i16 += LANES) {
        uint k4 = i16 << 2;
        float s = float(sr[i16 >> 3]);
        uint4 p = wr[i16];
        float d[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) d[t] = 0.0f;
        { float4 w = e4m3_lut4(p.x);
          #pragma unroll
          for (int t = 0; t < NT; ++t) d[t] += dot(float4(xp[t][k4]), w); }
        { float4 w = e4m3_lut4(p.y);
          #pragma unroll
          for (int t = 0; t < NT; ++t) d[t] += dot(float4(xp[t][k4 + 1u]), w); }
        { float4 w = e4m3_lut4(p.z);
          #pragma unroll
          for (int t = 0; t < NT; ++t) d[t] += dot(float4(xp[t][k4 + 2u]), w); }
        { float4 w = e4m3_lut4(p.w);
          #pragma unroll
          for (int t = 0; t < NT; ++t) d[t] += dot(float4(xp[t][k4 + 3u]), w); }
        #pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = fma(s, d[t], acc[t]);
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float v = acc[t];
        if (LANES >= 2u)  v += simd_shuffle_xor(v, 1);
        if (LANES >= 4u)  v += simd_shuffle_xor(v, 2);
        if (LANES >= 8u)  v += simd_shuffle_xor(v, 4);
        if (LANES >= 16u) v += simd_shuffle_xor(v, 8);
        if (sub_lane == 0u) {
            float dbf = float(bfloat16_t(v));
            out[(ulong)t * O + row] = bfloat16_t(dbf * gate_sig[t]);
        }
    }
"""

# 2 行/スレッド + half E4M3_H[256] 汎用 FP8 GEMV（lm_head・gdn_out・qsa_out 等で M4 実効帯域 80〜99.9 GB/s）
_SOURCE_2ROW_LR_H16 = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & (LANES - 1u);
    uint row0 = (threadgroup_position_in_grid.y * ROWS + (tid / LANES)) * 2u;
    if (row0 >= O) return;
    float2 acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = float2(0.0f);
    uint k4_stride = K >> 2;
    auto w0 = (const device uint4*)(codes + (ulong)(row0 + 0u) * k4_stride);
    auto w1 = (const device uint4*)(codes + (ulong)(row0 + 1u) * k4_stride);
    auto sr = scale + (ulong)(row0 >> 7) * KB;
    uint n16 = K >> 4;
    for (uint i16 = sub_lane; i16 < n16; i16 += LANES) {
        uint k4 = i16 << 2;
        float s = float(sr[i16 >> 3]);
        uint4 p0 = w0[i16], p1 = w1[i16];
        float4 u00 = e4m3_h4(p0.x), u01 = e4m3_h4(p0.y), u02 = e4m3_h4(p0.z), u03 = e4m3_h4(p0.w);
        float4 u10 = e4m3_h4(p1.x), u11 = e4m3_h4(p1.y), u12 = e4m3_h4(p1.z), u13 = e4m3_h4(p1.w);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            auto xr = (const device bfloat4*)(x + (ulong)t * K);
            float4 x0 = float4(xr[k4]), x1 = float4(xr[k4 + 1u]), x2 = float4(xr[k4 + 2u]), x3 = float4(xr[k4 + 3u]);
            acc[t].x = fma(s, dot(x0, u00) + dot(x1, u01) + dot(x2, u02) + dot(x3, u03), acc[t].x);
            acc[t].y = fma(s, dot(x0, u10) + dot(x1, u11) + dot(x2, u12) + dot(x3, u13), acc[t].y);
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
            out[(ulong)t * O + row0 + 0u] = static_cast<OutT>(v.x);
            out[(ulong)t * O + row0 + 1u] = static_cast<OutT>(v.y);
        }
    }
"""

# shared_expert down_proj 向け 2 行/スレッド + half E4M3_H（bit 完全一致）
_SOURCE_LINEAR_GATED_2R = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & (LANES - 1u);
    uint row0 = (threadgroup_position_in_grid.y * ROWS + (tid / LANES)) * 2u;
    if (row0 >= O) return;
    float2 acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = float2(0.0f);
    uint ks = K >> 2;
    auto w0 = (const device uint4*)(codes + (ulong)(row0 + 0u) * ks);
    auto w1 = (const device uint4*)(codes + (ulong)(row0 + 1u) * ks);
    auto sr = scale + (ulong)(row0 >> 7) * KB;
    uint n16 = K >> 4;
    for (uint i16 = sub_lane; i16 < n16; i16 += LANES) {
        uint k4 = i16 << 2;
        float s = float(sr[i16 >> 3]);
        uint4 p0 = w0[i16], p1 = w1[i16];
        float4 u00 = e4m3_h4(p0.x), u01 = e4m3_h4(p0.y), u02 = e4m3_h4(p0.z), u03 = e4m3_h4(p0.w);
        float4 u10 = e4m3_h4(p1.x), u11 = e4m3_h4(p1.y), u12 = e4m3_h4(p1.z), u13 = e4m3_h4(p1.w);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            auto xr = (const device bfloat4*)(x + (ulong)t * K);
            float4 x0 = float4(xr[k4]), x1 = float4(xr[k4 + 1u]), x2 = float4(xr[k4 + 2u]), x3 = float4(xr[k4 + 3u]);
            acc[t].x = fma(s, dot(x0, u00) + dot(x1, u01) + dot(x2, u02) + dot(x3, u03), acc[t].x);
            acc[t].y = fma(s, dot(x0, u10) + dot(x1, u11) + dot(x2, u12) + dot(x3, u13), acc[t].y);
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
            float gs = gate_sig[t];
            out[(ulong)t * O + row0 + 0u] = bfloat16_t(float(bfloat16_t(v.x)) * gs);
            out[(ulong)t * O + row0 + 1u] = bfloat16_t(float(bfloat16_t(v.y)) * gs);
        }
    }
"""

# HC down_proj + inject 融合 2 行/スレッド + half E4M3_H（bit 完全一致）
_SOURCE_HC_DOWN_SILU_INJECT_2R = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint tgy = threadgroup_position_in_grid.y;
    if (tgy >= G_DOWN) {
        uint s = tgy - G_DOWN;
        uint lane = tid & 31u, warp = tid >> 5u;
        const device bfloat4* wp = (const device bfloat4*)(w_inj + (ulong)s * K);
        float acc[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
        uint n4 = K >> 2;
        for (uint i = tid; i < n4; i += 128u) {
            float4 wv = float4(wp[i]);
            #pragma unroll
            for (int t = 0; t < NT; ++t) acc[t] += dot(float4(((const device bfloat4*)(x + (ulong)t * K))[i]), wv);
        }
        threadgroup float sm[NT][4];
        #pragma unroll
        for (int t = 0; t < NT; ++t) { float sv = simd_sum(acc[t]); if (lane == 0u) sm[t][warp] = sv; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < uint(NT)) {
            float v = float(bfloat16_t((sm[tid][0] + sm[tid][1] + sm[tid][2] + sm[tid][3]) / float(STREAMS)));
            out_inj[tid * uint(STREAMS) + s] = bfloat16_t(2.0f / (1.0f + metal::exp(-v)));
        }
        return;
    }
    uint sub_lane = tid & (LANES - 1u);
    uint row0 = (tgy * ROWS + (tid / LANES)) * 2u;
    if (row0 >= O) return;
    float2 acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = float2(0.0f);
    uint ks = K >> 2;
    auto w0 = (const device uint4*)(codes + (ulong)(row0 + 0u) * ks);
    auto w1 = (const device uint4*)(codes + (ulong)(row0 + 1u) * ks);
    auto sr = scale + (ulong)(row0 >> 7) * KB;
    uint n16 = K >> 4;
    for (uint i16 = sub_lane; i16 < n16; i16 += LANES) {
        uint k4 = i16 << 2;
        float s = float(sr[i16 >> 3]);
        uint4 p0 = w0[i16], p1 = w1[i16];
        float4 u00 = e4m3_h4(p0.x), u01 = e4m3_h4(p0.y), u02 = e4m3_h4(p0.z), u03 = e4m3_h4(p0.w);
        float4 u10 = e4m3_h4(p1.x), u11 = e4m3_h4(p1.y), u12 = e4m3_h4(p1.z), u13 = e4m3_h4(p1.w);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            auto xr = (const device bfloat4*)(x + (ulong)t * K);
            float4 x0 = float4(xr[k4]), x1 = float4(xr[k4 + 1u]), x2 = float4(xr[k4 + 2u]), x3 = float4(xr[k4 + 3u]);
            acc[t].x = fma(s, dot(x0, u00) + dot(x1, u01) + dot(x2, u02) + dot(x3, u03), acc[t].x);
            acc[t].y = fma(s, dot(x0, u10) + dot(x1, u11) + dot(x2, u12) + dot(x3, u13), acc[t].y);
        }
    }
    float inv_st = 1.0f / float(STREAMS);
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float2 v = acc[t];
        if (LANES >= 2u)  v += simd_shuffle_xor(v, 1);
        if (LANES >= 4u)  v += simd_shuffle_xor(v, 2);
        if (LANES >= 8u)  v += simd_shuffle_xor(v, 4);
        if (LANES >= 16u) v += simd_shuffle_xor(v, 8);
        if (sub_lane == 0u) {
            float b0 = float(bfloat16_t(v.x * inv_st)), b1 = float(bfloat16_t(v.y * inv_st));
            out_down[(ulong)t * O + row0 + 0u] = bfloat16_t(b0 / (1.0f + metal::exp(-b0)));
            out_down[(ulong)t * O + row0 + 1u] = bfloat16_t(b1 / (1.0f + metal::exp(-b1)));
        }
    }
"""

# HC up_proj + sigmoid + stream 平均 2 行/スレッド + threadgroup 共有 x + half E4M3_H（K<=512 向け: M4 実測 93.9 GB/s）
_SOURCE_HC_UP_MIX_2R_TGX = r"""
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
    uint n16 = K >> 4;
    for (uint s_i = 0u; s_i < STREAMS; ++s_i) {
        uint row0 = s_i * H + h0;
        auto w0 = (const device uint4*)(codes + (ulong)(row0 + 0u) * (K >> 2));
        auto w1 = (const device uint4*)(codes + (ulong)(row0 + 1u) * (K >> 2));
        auto sr = scale + (ulong)(row0 >> 7) * KB;
        float2 acc[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = float2(0.0f);
        for (uint i16 = sub_lane; i16 < n16; i16 += LANES) {
            uint k4 = i16 << 2;
            float sc = float(sr[i16 >> 3]);
            uint4 p0 = w0[i16], p1 = w1[i16];
            float4 u00 = e4m3_h4(p0.x), u01 = e4m3_h4(p0.y), u02 = e4m3_h4(p0.z), u03 = e4m3_h4(p0.w);
            float4 u10 = e4m3_h4(p1.x), u11 = e4m3_h4(p1.y), u12 = e4m3_h4(p1.z), u13 = e4m3_h4(p1.w);
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                float4 x0 = float4(xs[t][k4]), x1 = float4(xs[t][k4 + 1u]), x2 = float4(xs[t][k4 + 2u]), x3 = float4(xs[t][k4 + 3u]);
                acc[t].x = fma(sc, dot(x0, u00) + dot(x1, u01) + dot(x2, u02) + dot(x3, u03), acc[t].x);
                acc[t].y = fma(sc, dot(x0, u10) + dot(x1, u11) + dot(x2, u12) + dot(x3, u13), acc[t].y);
            }
        }
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            float2 v = acc[t];
            if (LANES >= 2u)  v += simd_shuffle_xor(v, 1);
            if (LANES >= 4u)  v += simd_shuffle_xor(v, 2);
            if (LANES >= 8u)  v += simd_shuffle_xor(v, 4);
            if (sub_lane == 0u) {
                float b0 = float(bfloat16_t(v.x)), b1 = float(bfloat16_t(v.y));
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

# HC down_proj 融合: FP8 matmul / STREAMS -> BF16 -> SiLU -> BF16（`fp8_linear` + `_hc_down_silu_c` と bit 完全一致）
_SOURCE_HC_DOWN_SILU = r"""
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
        float d[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) d[t] = 0.0f;
        { float4 w = e4m3_lut4(p.x);
          #pragma unroll
          for (int t = 0; t < NT; ++t) d[t] += dot(float4(*((const device bfloat4*)(x + (ulong)t * K + k))), w); }
        { float4 w = e4m3_lut4(p.y);
          #pragma unroll
          for (int t = 0; t < NT; ++t) d[t] += dot(float4(*((const device bfloat4*)(x + (ulong)t * K + k + 4u))), w); }
        { float4 w = e4m3_lut4(p.z);
          #pragma unroll
          for (int t = 0; t < NT; ++t) d[t] += dot(float4(*((const device bfloat4*)(x + (ulong)t * K + k + 8u))), w); }
        { float4 w = e4m3_lut4(p.w);
          #pragma unroll
          for (int t = 0; t < NT; ++t) d[t] += dot(float4(*((const device bfloat4*)(x + (ulong)t * K + k + 12u))), w); }
        #pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = fma(s, d[t], acc[t]);
    }
    float inv_c = 1.0f / float(STREAMS);
    for (int t = 0; t < NT; ++t) {
        float v = acc[t];
        if (LANES >= 2u)  v += simd_shuffle_xor(v, 1);
        if (LANES >= 4u)  v += simd_shuffle_xor(v, 2);
        if (LANES >= 8u)  v += simd_shuffle_xor(v, 4);
        if (LANES >= 16u) v += simd_shuffle_xor(v, 8);
        if (sub_lane == 0u) {
            float z = float(bfloat16_t(v * inv_c));
            out[(ulong)t * O + row] = bfloat16_t(z / (1.0f + metal::exp(-z)));
        }
    }
"""

# HC up_proj + sigmoid + stream 平均を 1 カーネル融合（中間 [N, C*H] を書き出さず `fp8_linear` + `_hc_mix_post_c` と bit 完全一致）
_SOURCE_HC_UP_MIX = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & (LANES - 1u);
    uint h = threadgroup_position_in_grid.y * ROWS + (tid / LANES);
    if (h >= H) return;
    float sum_h[NT];
    const device uint4* xp[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        sum_h[t] = 0.0f;
        xp[t] = (const device uint4*)(x + (ulong)t * K);
    }
    uint n16 = K >> 4;
    for (uint c = 0u; c < STREAMS; ++c) {
        uint row = c * H + h;
        float acc[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
        auto wr = (const device uint4*)(codes + (ulong)row * (K >> 2));
        auto sr = scale + (ulong)(row >> 7) * KB;
        for (uint i16 = sub_lane; i16 < n16; i16 += LANES) {
            uint k8 = i16 << 1;
            float s = float(sr[i16 >> 3]);
            uint4 p = wr[i16];
            float d[NT];
            #pragma unroll
            for (int t = 0; t < NT; ++t) d[t] = 0.0f;
            { float4 wa = e4m3_lut4(p.x), wb = e4m3_lut4(p.y);
              #pragma unroll
              for (int t = 0; t < NT; ++t) {
                  uint4 xu0 = xp[t][k8];
                  d[t] += dot(float4(as_type<bfloat4>(xu0.xy)), wa) + dot(float4(as_type<bfloat4>(xu0.zw)), wb);
              } }
            { float4 wc = e4m3_lut4(p.z), wd = e4m3_lut4(p.w);
              #pragma unroll
              for (int t = 0; t < NT; ++t) {
                  uint4 xu1 = xp[t][k8 + 1u];
                  d[t] += dot(float4(as_type<bfloat4>(xu1.xy)), wc) + dot(float4(as_type<bfloat4>(xu1.zw)), wd);
              } }
            #pragma unroll
            for (int t = 0; t < NT; ++t) acc[t] = fma(s, d[t], acc[t]);
        }
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            float v = acc[t];
            if (LANES >= 2u)  v += simd_shuffle_xor(v, 1);
            if (LANES >= 4u)  v += simd_shuffle_xor(v, 2);
            if (LANES >= 8u)  v += simd_shuffle_xor(v, 4);
            if (LANES >= 16u) v += simd_shuffle_xor(v, 8);
            if (sub_lane == 0u) {
                float mp = float(bfloat16_t(v));
                float sig = float(bfloat16_t(1.0f / (1.0f + metal::exp(-mp))));
                float nm = float(normed[(ulong)t * (STREAMS * H) + row]);
                sum_h[t] += sig * nm;
            }
        }
    }
    if (sub_lane == 0u) {
        float inv_c = 1.0f / float(STREAMS);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            out[(ulong)t * H + h] = bfloat16_t(sum_h[t] * inv_c);
        }
    }
"""

# shared_expert 向け: gate + up + SiLU * up を 1 カーネルで融合（低レジスタ・x の読込共有＋中間配列・起動数削減）
_SOURCE_SWIGLU_V16 = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & (LANES - 1u);
    uint row = threadgroup_position_in_grid.y * ROWS + (tid / LANES);
    if (row >= O) return;

    float acc_g[NT], acc_u[NT];
    for (int t = 0; t < NT; ++t) { acc_g[t] = 0.0f; acc_u[t] = 0.0f; }

    auto wg = (const device uint4*)(c_gate + (ulong)row * (K >> 2));
    auto wu = (const device uint4*)(c_up   + (ulong)row * (K >> 2));
    auto sg = s_gate + (ulong)(row >> 7) * KB;
    auto su = s_up   + (ulong)(row >> 7) * KB;

    uint n16 = K >> 4;
    for (uint i16 = sub_lane; i16 < n16; i16 += LANES) {
        uint k = i16 << 4;
        float sv_g = float(sg[k >> 7]);
        float sv_u = float(su[k >> 7]);
        uint4 pg = wg[i16];
        uint4 pu = wu[i16];
        float dg[NT], du[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) { dg[t] = 0.0f; du[t] = 0.0f; }
        { float4 gw = e4m3_lut4(pg.x), uw = e4m3_lut4(pu.x);
          #pragma unroll
          for (int t = 0; t < NT; ++t) { float4 xv = float4(*((const device bfloat4*)(x + (ulong)t * K + k))); dg[t] += dot(xv, gw); du[t] += dot(xv, uw); } }
        { float4 gw = e4m3_lut4(pg.y), uw = e4m3_lut4(pu.y);
          #pragma unroll
          for (int t = 0; t < NT; ++t) { float4 xv = float4(*((const device bfloat4*)(x + (ulong)t * K + k + 4u))); dg[t] += dot(xv, gw); du[t] += dot(xv, uw); } }
        { float4 gw = e4m3_lut4(pg.z), uw = e4m3_lut4(pu.z);
          #pragma unroll
          for (int t = 0; t < NT; ++t) { float4 xv = float4(*((const device bfloat4*)(x + (ulong)t * K + k + 8u))); dg[t] += dot(xv, gw); du[t] += dot(xv, uw); } }
        { float4 gw = e4m3_lut4(pg.w), uw = e4m3_lut4(pu.w);
          #pragma unroll
          for (int t = 0; t < NT; ++t) { float4 xv = float4(*((const device bfloat4*)(x + (ulong)t * K + k + 12u))); dg[t] += dot(xv, gw); du[t] += dot(xv, uw); } }
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            acc_g[t] = fma(sv_g, dg[t], acc_g[t]);
            acc_u[t] = fma(sv_u, du[t], acc_u[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        float gv = acc_g[t], uv = acc_u[t];
        if (LANES >= 2u)  { gv += simd_shuffle_xor(gv, 1); uv += simd_shuffle_xor(uv, 1); }
        if (LANES >= 4u)  { gv += simd_shuffle_xor(gv, 2); uv += simd_shuffle_xor(uv, 2); }
        if (LANES >= 8u)  { gv += simd_shuffle_xor(gv, 4); uv += simd_shuffle_xor(uv, 4); }
        if (LANES >= 16u) { gv += simd_shuffle_xor(gv, 8); uv += simd_shuffle_xor(uv, 8); }
        if (sub_lane == 0u) {
            float gbf = float(bfloat16_t(gv));
            float ubf = float(bfloat16_t(uv));
            float sv = float(bfloat16_t(gbf / (1.0f + metal::exp(-gbf))));
            out[(ulong)t * O + row] = bfloat16_t(sv * ubf);
        }
    }
"""

# prefill / _dense_bf16 向け: E4M3 block128 → BF16 直接復元カーネル（uint4 一括・E4M3_LUT[256]・dequant_bf16_trusted と bit 完全一致）
_SOURCE_DEQ_BF16 = r"""
    uint col16 = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    if (col16 >= (K >> 4) || row >= O) return;
    uint k = col16 << 4;
    float s = float(scale[(ulong)(row >> 7) * KB + (k >> 7)]);
    uint4 p = ((const device uint4*)(codes + (ulong)row * (K >> 2)))[col16];
    auto dst = (device bfloat4*)(out + (ulong)row * K + k);
    dst[0] = bfloat4(e4m3_lut4(p.x) * s);
    dst[1] = bfloat4(e4m3_lut4(p.y) * s);
    dst[2] = bfloat4(e4m3_lut4(p.z) * s);
    dst[3] = bfloat4(e4m3_lut4(p.w) * s);
"""


def supported(n: int, k: int) -> bool:
    """この kernel で計算できる形か（行数 1〜MAX_TOKENS、入力次元が 4 の倍数）。"""
    return 1 <= n <= MAX_TOKENS and k % 4 == 0 and k > 0


def fp8_linear(
    x: mx.array,
    codes: mx.array,
    scale: mx.array,
    *,
    out_dtype: mx.Dtype = mx.bfloat16,
    codes_u32: mx.array | None = None,
) -> mx.array:
    """BF16[N,K] × FP8[O,K]ᵀ（block128 の BF16 scale）→ [N,O]。前提は module の docstring。

    out_dtype は BF16（`linear` と同じ丸め）か FP32（FP32 の和をそのまま返す。HC の mixer のように和を割ってから丸める式用）。
    `codes_u32` が渡されれば毎回の `mx.contiguous(codes).view(mx.uint32)` を省く。
    """
    global _kernel_v16, _kernel_v16_2r, _kernel_v16_4r, _kernel_v4
    if _kernel_v16 is None:
        _kernel_v16 = mx.fast.metal_kernel(
            name="vt_fp8_gemv_lr_v16", input_names=["x", "codes", "scale"], output_names=["out"],
            source=_SOURCE_LOWREG_V16, header=_HEADER,
        )
        _kernel_v16_2r = mx.fast.metal_kernel(
            name="vt_fp8_gemv_2r_h16", input_names=["x", "codes", "scale"], output_names=["out"],
            source=_SOURCE_2ROW_LR_H16, header=_HEADER,
        )
        _kernel_v16_4r = mx.fast.metal_kernel(
            name="vt_fp8_gemv_4r_h16", input_names=["x", "codes", "scale"], output_names=["out"],
            source=_SOURCE_4ROW_LR_H16, header=_HEADER,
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
    cu32 = codes_u32 if codes_u32 is not None else mx.contiguous(codes).view(mx.uint32)
    if k % 16 == 0:
        if 2 <= n <= 4 and o % 128 == 0 and ((o >= 100_000 and k >= 2048) or (o >= 2048 and k >= 4096)):
            lanes_2r = 16 if (o < 100_000 and k == 4096) else 8
            rows_2r = TG_THREADS // lanes_2r
            out_2r: mx.array = _kernel_v16_2r(
                inputs=[mx.contiguous(x), cu32, scale],
                template=[
                    ("NT", n), ("O", o), ("K", k), ("KB", scale.shape[1]),
                    ("ROWS", rows_2r), ("LANES", lanes_2r), ("OutT", out_dtype),
                ],
                grid=(TG_THREADS, -(-(o // 2) // rows_2r), 1),
                threadgroup=(TG_THREADS, 1, 1),
                output_shapes=[(n, o)],
                output_dtypes=[out_dtype],
            )[0]
            return out_2r
        if 2 <= n <= 4 and o >= 4096 and o % 128 == 0 and 2048 <= k <= 4096:
            out_4r: mx.array = _kernel_v16_4r(
                inputs=[mx.contiguous(x), cu32, scale],
                template=[("NT", n), ("O", o), ("K", k), ("KB", scale.shape[1]), ("OutT", out_dtype)],
                grid=(TG_THREADS, -(-(o // 4) // 8), 1),
                threadgroup=(TG_THREADS, 1, 1),
                output_shapes=[(n, o)],
                output_dtypes=[out_dtype],
            )[0]
            return out_4r
        lanes = _choose_lanes(o, k)
        rows = TG_THREADS // lanes
        out: mx.array = _kernel_v16(
            inputs=[mx.contiguous(x), cu32, scale],
            template=[("NT", n), ("O", o), ("K", k), ("KB", scale.shape[1]), ("ROWS", rows), ("LANES", lanes), ("OutT", out_dtype)],
            grid=(TG_THREADS, -(-o // rows), 1),
            threadgroup=(TG_THREADS, 1, 1),
            output_shapes=[(n, o)],
            output_dtypes=[out_dtype],
        )[0]
        return out
    rows = VEC4_ROWS_PER_GROUP
    out_v4: mx.array = _kernel_v4(
        inputs=[mx.contiguous(x), cu32, scale],
        template=[("NT", n), ("O", o), ("K", k), ("KB", scale.shape[1]), ("ROWS", rows), ("OutT", out_dtype)],
        grid=(32 * rows, -(-o // rows), 1),
        threadgroup=(32 * rows, 1, 1),
        output_shapes=[(n, o)],
        output_dtypes=[out_dtype],
    )[0]
    return out_v4


def fp8_swiglu(
    x: mx.array,
    c_gate_u32: mx.array,
    s_gate: mx.array,
    c_up_u32: mx.array,
    s_up: mx.array,
    *,
    o: int,
    k: int,
) -> mx.array:
    """BF16[N,K] → `BF16(SiLU(BF16(x @ gateᵀ)) * BF16(x @ upᵀ))` を 1 カーネルで融合（`shared_expert` 向け）。"""
    global _kernel_swiglu
    if _kernel_swiglu is None:
        _kernel_swiglu = mx.fast.metal_kernel(
            name="vt_fp8_swiglu_lr_v16",
            input_names=["x", "c_gate", "s_gate", "c_up", "s_up"],
            output_names=["out"],
            source=_SOURCE_SWIGLU_V16,
            header=_HEADER,
        )
    n = int(x.shape[0])
    if not (1 <= n <= MAX_TOKENS and k % 16 == 0 and k > 0):
        raise ValueError("fp8_swiglu: unsupported shape")
    lanes = _choose_lanes(o, k)
    rows = TG_THREADS // lanes
    out: mx.array = _kernel_swiglu(
        inputs=[mx.contiguous(x), c_gate_u32, s_gate, c_up_u32, s_up],
        template=[("NT", n), ("O", o), ("K", k), ("KB", int(s_gate.shape[1])), ("ROWS", rows), ("LANES", lanes)],
        grid=(TG_THREADS, -(-o // rows), 1),
        threadgroup=(TG_THREADS, 1, 1),
        output_shapes=[(n, o)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out


def fp8_dequant_bf16(codes: mx.array, scale: mx.array, *, codes_u32: mx.array | None = None) -> mx.array:
    """検査済み E4M3 block128 行列を BF16[O, K] へ直接復元する（`K % 16 == 0`、`dequant_bf16_trusted` と bit 完全一致）。"""
    global _kernel_deq_bf16
    if _kernel_deq_bf16 is None:
        _kernel_deq_bf16 = mx.fast.metal_kernel(
            name="vt_fp8_deq_bf16_v16",
            input_names=["codes", "scale"],
            output_names=["out"],
            source=_SOURCE_DEQ_BF16,
            header=_HEADER,
        )
    o, k = int(codes.shape[0]), int(codes.shape[1])
    if k % 16 != 0 or k <= 0 or o <= 0 or tuple(scale.shape) != (-(-o // 128), -(-k // 128)):
        raise ValueError("fp8_dequant_bf16: unsupported shape")
    cu32 = codes_u32 if codes_u32 is not None else mx.contiguous(codes).view(mx.uint32)
    out: mx.array = _kernel_deq_bf16(
        inputs=[cu32, scale],
        template=[("O", o), ("K", k), ("KB", int(scale.shape[1]))],
        grid=(k // 16, o, 1),
        threadgroup=(min(32, k // 16), min(4, o), 1),
        output_shapes=[(o, k)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out


def fp8_hc_down_silu(
    x: mx.array,
    codes_u32: mx.array,
    scale: mx.array,
    *,
    o: int,
    k: int,
    streams: int,
) -> mx.array:
    """HC down 射影＋`/streams`→BF16→SiLU→BF16 を 1 カーネルで融合（`fp8_linear` + `_hc_down_silu_c` と bit 完全一致）。"""
    global _kernel_hc_down
    if _kernel_hc_down is None:
        _kernel_hc_down = mx.fast.metal_kernel(
            name="vt_fp8_hc_down_silu_lr_v16",
            input_names=["x", "codes", "scale"],
            output_names=["out"],
            source=_SOURCE_HC_DOWN_SILU,
            header=_HEADER,
        )
    n = int(x.shape[0])
    if not (1 <= n <= MAX_TOKENS and k % 16 == 0 and k > 0 and streams > 0):
        raise ValueError("fp8_hc_down_silu: unsupported shape")
    lanes = _choose_lanes(o, k)
    rows = TG_THREADS // lanes
    out: mx.array = _kernel_hc_down(
        inputs=[mx.contiguous(x), codes_u32, scale],
        template=[("NT", n), ("O", o), ("K", k), ("KB", int(scale.shape[1])), ("ROWS", rows), ("LANES", lanes), ("STREAMS", streams)],
        grid=(TG_THREADS, -(-o // rows), 1),
        threadgroup=(TG_THREADS, 1, 1),
        output_shapes=[(n, o)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out


def fp8_hc_up_mix(
    x: mx.array,
    codes_u32: mx.array,
    scale: mx.array,
    normed: mx.array,
    *,
    hidden: int,
    k: int,
    streams: int,
) -> mx.array:
    """HC up 射影＋sigmoid＋stream 平均を 1 カーネルで融合（`fp8_linear` + `_hc_mix_post_c` と bit 完全一致）。"""
    global _kernel_hc_up_mix, _kernel_hc_up_mix_2r
    if _kernel_hc_up_mix is None:
        _kernel_hc_up_mix = mx.fast.metal_kernel(
            name="vt_fp8_hc_up_mix_lr_v16",
            input_names=["x", "codes", "scale", "normed"],
            output_names=["out"],
            source=_SOURCE_HC_UP_MIX,
            header=_HEADER,
        )
        _kernel_hc_up_mix_2r = mx.fast.metal_kernel(
            name="vt_fp8_hc_up_mix_2r_tgx",
            input_names=["x", "codes", "scale", "normed"],
            output_names=["out"],
            source=_SOURCE_HC_UP_MIX_2R_TGX,
            header=_HEADER,
        )
    n = int(x.shape[0])
    if not (1 <= n <= MAX_TOKENS and k % 16 == 0 and k > 0 and hidden > 0 and streams > 0):
        raise ValueError("fp8_hc_up_mix: unsupported shape")
    if 2 <= n <= 4 and k <= 512 and hidden >= 512 and hidden % 2 == 0 and (hidden % 128 == 0):
        tg2, lanes2 = 64, 2
        rows2 = tg2 // lanes2
        out2: mx.array = _kernel_hc_up_mix_2r(
            inputs=[mx.contiguous(x), codes_u32, scale, mx.contiguous(normed)],
            template=[
                ("NT", n), ("H", hidden), ("K", k), ("KB", int(scale.shape[1])),
                ("ROWS", rows2), ("LANES", lanes2), ("STREAMS", streams), ("TG", tg2),
            ],
            grid=(tg2, -(-(hidden // 2) // rows2), 1),
            threadgroup=(tg2, 1, 1),
            output_shapes=[(n, hidden)],
            output_dtypes=[mx.bfloat16],
        )[0]
        return out2
    lanes = _choose_lanes(streams * hidden, k)
    tg = 64 if (k < 1024 and hidden >= 512 and lanes <= 4) else TG_THREADS
    rows = tg // lanes
    out: mx.array = _kernel_hc_up_mix(
        inputs=[mx.contiguous(x), codes_u32, scale, mx.contiguous(normed)],
        template=[("NT", n), ("H", hidden), ("K", k), ("KB", int(scale.shape[1])), ("ROWS", rows), ("LANES", lanes), ("STREAMS", streams)],
        grid=(tg, -(-hidden // rows), 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(n, hidden)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out


def fp8_hc_down_silu_inject(
    x: mx.array,
    codes_u32: mx.array,
    scale: mx.array,
    w_inj: mx.array,
    *,
    o: int,
    k: int,
    streams: int,
) -> tuple[mx.array, mx.array]:
    """HC down 射影＋SiLU と block_inject 射影＋2*sigmoid を 1 カーネルで融合（`fp8_hc_down_silu` + `_hc_inject_c` と bit 完全一致）。"""
    global _kernel_hc_down_inj, _kernel_hc_down_inj_2r
    if _kernel_hc_down_inj is None:
        _kernel_hc_down_inj = mx.fast.metal_kernel(
            name="vt_fp8_hc_down_silu_inject_v16",
            input_names=["x", "codes", "scale", "w_inj"],
            output_names=["out_down", "out_inj"],
            source=_SOURCE_HC_DOWN_SILU_INJECT,
            header=_HEADER,
        )
        _kernel_hc_down_inj_2r = mx.fast.metal_kernel(
            name="vt_fp8_hc_down_silu_inject_2r_h16",
            input_names=["x", "codes", "scale", "w_inj"],
            output_names=["out_down", "out_inj"],
            source=_SOURCE_HC_DOWN_SILU_INJECT_2R,
            header=_HEADER,
        )
    n = int(x.shape[0])
    if not (1 <= n <= MAX_TOKENS and k % 16 == 0 and k > 0 and streams > 0):
        raise ValueError("fp8_hc_down_silu_inject: unsupported shape")
    if 2 <= n <= 4 and o >= 128 and o % 2 == 0 and k >= 4096:
        lanes2 = 8
        rows2 = TG_THREADS // lanes2
        g_down2 = -(-(o // 2) // rows2)
        outs2 = _kernel_hc_down_inj_2r(
            inputs=[mx.contiguous(x), codes_u32, scale, mx.contiguous(w_inj)],
            template=[
                ("NT", n), ("O", o), ("K", k), ("KB", int(scale.shape[1])),
                ("ROWS", rows2), ("LANES", lanes2), ("STREAMS", streams), ("G_DOWN", g_down2),
            ],
            grid=(TG_THREADS, g_down2 + streams, 1),
            threadgroup=(TG_THREADS, 1, 1),
            output_shapes=[(n, o), (n, streams)],
            output_dtypes=[mx.bfloat16, mx.bfloat16],
        )
        return outs2[0], outs2[1]
    lanes = _choose_lanes(o, k)
    rows = TG_THREADS // lanes
    g_down = -(-o // rows)
    outs = _kernel_hc_down_inj(
        inputs=[mx.contiguous(x), codes_u32, scale, mx.contiguous(w_inj)],
        template=[
            ("NT", n), ("O", o), ("K", k), ("KB", int(scale.shape[1])),
            ("ROWS", rows), ("LANES", lanes), ("STREAMS", streams), ("G_DOWN", g_down),
        ],
        grid=(TG_THREADS, g_down + streams, 1),
        threadgroup=(TG_THREADS, 1, 1),
        output_shapes=[(n, o), (n, streams)],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
    )
    return outs[0], outs[1]


def fp8_linear_pair(
    x: mx.array,
    c1_u32: mx.array,
    s1: mx.array,
    c2_u32: mx.array,
    s2: mx.array,
    *,
    o1: int,
    o2: int,
    k: int,
) -> tuple[mx.array, mx.array]:
    """同一入力 `x[N,K]` に対する 2 本の FP8 線形（BF16 出力）を重みコピー無し 1 launch で計算する。"""
    global _kernel_linear_pair, _kernel_linear_pair_4r
    if _kernel_linear_pair is None:
        _kernel_linear_pair = mx.fast.metal_kernel(
            name="vt_fp8_linear_pair_v16",
            input_names=["x", "c1", "s1", "c2", "s2"],
            output_names=["out1", "out2"],
            source=_SOURCE_LINEAR_PAIR,
            header=_HEADER,
        )
        _kernel_linear_pair_4r = mx.fast.metal_kernel(
            name="vt_fp8_linear_pair_4r_h16",
            input_names=["x", "c1", "s1", "c2", "s2"],
            output_names=["out1", "out2"],
            source=_SOURCE_LINEAR_PAIR_4R,
            header=_HEADER,
        )
    n = int(x.shape[0])
    if not (1 <= n <= MAX_TOKENS and k % 16 == 0 and k > 0 and o1 > 0 and o2 > 0):
        raise ValueError("fp8_linear_pair: unsupported shape")
    if 2 <= n <= 4 and (o1 + o2) >= 8192 and o1 % 128 == 0 and o2 % 128 == 0 and 2048 <= k <= 4096:
        outs4 = _kernel_linear_pair_4r(
            inputs=[mx.contiguous(x), c1_u32, s1, c2_u32, s2],
            template=[("NT", n), ("O1", o1), ("O2", o2), ("K", k), ("KB", int(s1.shape[1]))],
            grid=(TG_THREADS, -(-((o1 + o2) // 4) // 8), 1),
            threadgroup=(TG_THREADS, 1, 1),
            output_shapes=[(n, o1), (n, o2)],
            output_dtypes=[mx.bfloat16, mx.bfloat16],
        )
        return outs4[0], outs4[1]
    lanes = _choose_lanes(o1 + o2, k)
    rows = TG_THREADS // lanes
    outs = _kernel_linear_pair(
        inputs=[mx.contiguous(x), c1_u32, s1, c2_u32, s2],
        template=[
            ("NT", n), ("O1", o1), ("O2", o2), ("K", k),
            ("KB", int(s1.shape[1])), ("ROWS", rows), ("LANES", lanes),
        ],
        grid=(TG_THREADS, -(-(o1 + o2) // rows), 1),
        threadgroup=(TG_THREADS, 1, 1),
        output_shapes=[(n, o1), (n, o2)],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
    )
    return outs[0], outs[1]


def fp8_linear_triple(
    x: mx.array,
    c1_u32: mx.array,
    s1: mx.array,
    c2_u32: mx.array,
    s2: mx.array,
    c3_u32: mx.array,
    s3: mx.array,
    *,
    o1: int,
    o2: int,
    o3: int,
    k: int,
) -> tuple[mx.array, mx.array, mx.array]:
    """同一入力 `x[N,K]` に対する 3 本の FP8 線形（BF16 出力）を重みコピー無し 1 launch で計算する。"""
    global _kernel_linear_triple, _kernel_linear_triple_4r
    if _kernel_linear_triple is None:
        _kernel_linear_triple = mx.fast.metal_kernel(
            name="vt_fp8_linear_triple_v16",
            input_names=["x", "c1", "s1", "c2", "s2", "c3", "s3"],
            output_names=["out1", "out2", "out3"],
            source=_SOURCE_LINEAR_TRIPLE,
            header=_HEADER,
        )
        _kernel_linear_triple_4r = mx.fast.metal_kernel(
            name="vt_fp8_linear_triple_4r_h16",
            input_names=["x", "c1", "s1", "c2", "s2", "c3", "s3"],
            output_names=["out1", "out2", "out3"],
            source=_SOURCE_LINEAR_TRIPLE_4R,
            header=_HEADER,
        )
    n = int(x.shape[0])
    if not (1 <= n <= MAX_TOKENS and k % 16 == 0 and k > 0 and o1 > 0 and o2 > 0 and o3 > 0):
        raise ValueError("fp8_linear_triple: unsupported shape")
    if 2 <= n <= 4 and (o1 + o2 + o3) >= 8192 and o1 % 128 == 0 and o2 % 128 == 0 and o3 % 128 == 0 and 2048 <= k <= 4096:
        outs4 = _kernel_linear_triple_4r(
            inputs=[mx.contiguous(x), c1_u32, s1, c2_u32, s2, c3_u32, s3],
            template=[("NT", n), ("O1", o1), ("O2", o2), ("O3", o3), ("K", k), ("KB", int(s1.shape[1]))],
            grid=(TG_THREADS, -(-((o1 + o2 + o3) // 4) // 8), 1),
            threadgroup=(TG_THREADS, 1, 1),
            output_shapes=[(n, o1), (n, o2), (n, o3)],
            output_dtypes=[mx.bfloat16, mx.bfloat16, mx.bfloat16],
        )
        return outs4[0], outs4[1], outs4[2]
    lanes = _choose_lanes(o1 + o2 + o3, k)
    rows = TG_THREADS // lanes
    outs = _kernel_linear_triple(
        inputs=[mx.contiguous(x), c1_u32, s1, c2_u32, s2, c3_u32, s3],
        template=[
            ("NT", n), ("O1", o1), ("O2", o2), ("O3", o3), ("K", k),
            ("KB", int(s1.shape[1])), ("ROWS", rows), ("LANES", lanes),
        ],
        grid=(TG_THREADS, -(-(o1 + o2 + o3) // rows), 1),
        threadgroup=(TG_THREADS, 1, 1),
        output_shapes=[(n, o1), (n, o2), (n, o3)],
        output_dtypes=[mx.bfloat16, mx.bfloat16, mx.bfloat16],
    )
    return outs[0], outs[1], outs[2]


def fp8_swiglu_with_gate(
    x: mx.array,
    c_gate_u32: mx.array,
    s_gate: mx.array,
    c_up_u32: mx.array,
    s_up: mx.array,
    w_scalar_gate: mx.array,
    *,
    o: int,
    k: int,
) -> tuple[mx.array, mx.array]:
    """shared_expert の SwiGLU と `sigmoid(BF16(x @ w_scalar_gateᵀ))` を 1 launch で融合する。"""
    global _kernel_swiglu_gate
    if _kernel_swiglu_gate is None:
        _kernel_swiglu_gate = mx.fast.metal_kernel(
            name="vt_fp8_swiglu_with_gate_v16",
            input_names=["x", "c_gate", "s_gate", "c_up", "s_up", "w_gate"],
            output_names=["out", "gate_sig"],
            source=_SOURCE_SWIGLU_WITH_GATE,
            header=_HEADER,
        )
    n = int(x.shape[0])
    if not (1 <= n <= MAX_TOKENS and k % 16 == 0 and k > 0):
        raise ValueError("fp8_swiglu_with_gate: unsupported shape")
    lanes = _choose_lanes(o, k)
    rows = TG_THREADS // lanes
    g_sw = -(-o // rows)
    outs = _kernel_swiglu_gate(
        inputs=[mx.contiguous(x), c_gate_u32, s_gate, c_up_u32, s_up, mx.contiguous(w_scalar_gate)],
        template=[
            ("NT", n), ("O", o), ("K", k), ("KB", int(s_gate.shape[1])),
            ("ROWS", rows), ("LANES", lanes), ("G_SWIGLU", g_sw),
        ],
        grid=(TG_THREADS, g_sw + 1, 1),
        threadgroup=(TG_THREADS, 1, 1),
        output_shapes=[(n, o), (n,)],
        output_dtypes=[mx.bfloat16, mx.float32],
    )
    return outs[0], outs[1]


def fp8_linear_gated(
    x: mx.array,
    codes_u32: mx.array,
    scale: mx.array,
    gate_sig: mx.array,
    *,
    o: int,
    k: int,
) -> mx.array:
    """FP8 線形（BF16 丸め）に行スカラー `gate_sig[N]` を掛け BF16 で返す（`fp8_linear` + `_shared_scale_c` と bit 完全一致）。"""
    global _kernel_linear_gated, _kernel_linear_gated_2r
    if _kernel_linear_gated is None:
        _kernel_linear_gated = mx.fast.metal_kernel(
            name="vt_fp8_linear_gated_v16",
            input_names=["x", "codes", "scale", "gate_sig"],
            output_names=["out"],
            source=_SOURCE_LINEAR_GATED,
            header=_HEADER,
        )
        _kernel_linear_gated_2r = mx.fast.metal_kernel(
            name="vt_fp8_linear_gated_2r_h16",
            input_names=["x", "codes", "scale", "gate_sig"],
            output_names=["out"],
            source=_SOURCE_LINEAR_GATED_2R,
            header=_HEADER,
        )
    n = int(x.shape[0])
    if not (1 <= n <= MAX_TOKENS and k % 16 == 0 and k > 0):
        raise ValueError("fp8_linear_gated: unsupported shape")
    lanes = _choose_lanes(o, k)
    rows = TG_THREADS // lanes
    if 2 <= n <= 4 and o >= 1024 and o % 128 == 0:
        out2: mx.array = _kernel_linear_gated_2r(
            inputs=[mx.contiguous(x), codes_u32, scale, mx.contiguous(gate_sig)],
            template=[("NT", n), ("O", o), ("K", k), ("KB", int(scale.shape[1])), ("ROWS", rows), ("LANES", lanes)],
            grid=(TG_THREADS, -(-(o // 2) // rows), 1),
            threadgroup=(TG_THREADS, 1, 1),
            output_shapes=[(n, o)],
            output_dtypes=[mx.bfloat16],
        )[0]
        return out2
    out: mx.array = _kernel_linear_gated(
        inputs=[mx.contiguous(x), codes_u32, scale, mx.contiguous(gate_sig)],
        template=[("NT", n), ("O", o), ("K", k), ("KB", int(scale.shape[1])), ("ROWS", rows), ("LANES", lanes)],
        grid=(TG_THREADS, -(-o // rows), 1),
        threadgroup=(TG_THREADS, 1, 1),
        output_shapes=[(n, o)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out


def group_rms_bf16(x: mx.array, weight: mx.array, *, group: int, eps: float) -> mx.array:
    """group 単位の Gemma RMSNorm (`1+w`) を 1-launch Metal カーネルで実行する（`_group_rms_fast_c` と bit 完全一致）。"""
    global _kernel_group_rms, _kernel_group_rms_u4
    n, width = int(x.shape[0]), int(x.shape[1])
    streams = width // group
    w_bf = weight if weight.dtype == mx.bfloat16 else weight.astype(mx.bfloat16)
    if group % 8 == 0 and 64 <= group <= 4096:
        if _kernel_group_rms_u4 is None:
            _kernel_group_rms_u4 = mx.fast.metal_kernel(
                name="vt_group_rms_u4",
                input_names=["x", "w", "eps"],
                output_names=["out"],
                source=_SOURCE_GROUP_RMS_U4,
            )
        out_u4: mx.array = _kernel_group_rms_u4(
            inputs=[mx.contiguous(x), mx.contiguous(w_bf), _eps_arr(eps)],
            template=[("STREAMS", streams), ("H", group)],
            grid=(256, streams * n, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n, width)],
            output_dtypes=[mx.bfloat16],
        )[0]
        return out_u4
    if _kernel_group_rms is None:
        _kernel_group_rms = mx.fast.metal_kernel(
            name="vt_group_rms_bf16",
            input_names=["x", "w", "eps"],
            output_names=["out"],
            source=_SOURCE_GROUP_RMS_BF16,
        )
    tg = 128
    out: mx.array = _kernel_group_rms(
        inputs=[mx.contiguous(x), mx.contiguous(w_bf), _eps_arr(eps)],
        template=[("STREAMS", streams), ("H", group), ("TG", tg)],
        grid=(tg, streams, n),
        threadgroup=(tg, 1, 1),
        output_shapes=[(n, width)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out


def hc_combine_group_rms_bf16(
    stream: mx.array,
    sub: mx.array,
    coef: mx.array,
    weight: mx.array,
    *,
    streams: int,
    hidden: int,
    eps: float,
) -> tuple[mx.array, mx.array]:
    """`hc_combine(stream, sub, coef)` と直後の `group_rms_bf16(h_out, weight)` を 1-launch で融合し `(h_out, normed)` を返す。"""
    global _kernel_hc_comb_grms_u4
    if hidden % 8 != 0 or not (64 <= hidden <= 4096):
        raise ValueError("hc_combine_group_rms_bf16: unsupported hidden dimension")
    if _kernel_hc_comb_grms_u4 is None:
        _kernel_hc_comb_grms_u4 = mx.fast.metal_kernel(
            name="vt_hc_combine_group_rms_u4",
            input_names=["stream", "sub", "coef", "w", "eps"],
            output_names=["h_out", "normed"],
            source=_SOURCE_HC_COMBINE_GROUP_RMS_U4,
        )
    n = int(stream.shape[0])
    width = streams * hidden
    w_bf = weight if weight.dtype == mx.bfloat16 else weight.astype(mx.bfloat16)
    outs = _kernel_hc_comb_grms_u4(
        inputs=[mx.contiguous(stream), mx.contiguous(sub), mx.contiguous(coef), mx.contiguous(w_bf), _eps_arr(eps)],
        template=[("CoefT", coef.dtype), ("STREAMS", streams), ("H", hidden)],
        grid=(256, streams * n, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n, width), (n, width)],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
    )
    return outs[0], outs[1]


def cnm_predict_bf16(
    x: mx.array,
    weight: mx.array,
    *,
    streams: int,
    hidden: int,
    eps: float,
    mixed_m: mx.array | None = None,
    cnm_weight: float = 0.45,
    mixed_weight: float = 0.45,
) -> mx.array:
    """次層先読み用入力を 1-launch Metal カーネルで生成する（値・routing 不変）。

    `mixed_m` 指定時（通常 decode）は `cnm_weight * mean_stream(group_rms(x, w)) + mixed_weight * mixed_m` を
    1 カーネルで融合計算して先読み精度と SSD 効率を高める。未指定時は従来の `0.72 * mean_stream(group_rms(x, w))`。
    """
    global _kernel_cnm_predict, _kernel_cnm_predict_u4, _kernel_cnm_blend_u4
    n = int(x.shape[0])
    w_bf = weight if weight.dtype == mx.bfloat16 else weight.astype(mx.bfloat16)
    if mixed_m is not None and hidden % 8 == 0 and hidden >= 64 and mixed_m.dtype == mx.bfloat16:
        if _kernel_cnm_blend_u4 is None:
            _kernel_cnm_blend_u4 = mx.fast.metal_kernel(
                name="vt_cnm_blend_u4",
                input_names=["x", "mm", "w", "params"],
                output_names=["out"],
                source=_SOURCE_CNM_BLEND_U4,
            )
        pkey = (float(eps), float(cnm_weight), float(mixed_weight))
        p_arr = _cnm_blend_params_cache.get(pkey)
        if p_arr is None:
            p_arr = mx.array([pkey[0], pkey[1], pkey[2]], dtype=mx.float32)
            if len(_cnm_blend_params_cache) < 16:
                _cnm_blend_params_cache[pkey] = p_arr
        out_b: mx.array = _kernel_cnm_blend_u4(
            inputs=[mx.contiguous(x), mx.contiguous(mixed_m), mx.contiguous(w_bf), p_arr],
            template=[("STREAMS", streams), ("H", hidden)],
            grid=(256, n, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n, hidden)],
            output_dtypes=[mx.bfloat16],
        )[0]
        return out_b
    if hidden % 8 == 0 and hidden >= 64:
        if _kernel_cnm_predict_u4 is None:
            _kernel_cnm_predict_u4 = mx.fast.metal_kernel(
                name="vt_cnm_predict_u4",
                input_names=["x", "w", "eps"],
                output_names=["out"],
                source=_SOURCE_CNM_PREDICT_U4,
            )
        out_u4: mx.array = _kernel_cnm_predict_u4(
            inputs=[mx.contiguous(x), mx.contiguous(w_bf), _eps_arr(eps)],
            template=[("STREAMS", streams), ("H", hidden)],
            grid=(256, n, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n, hidden)],
            output_dtypes=[mx.bfloat16],
        )[0]
        return out_u4
    if _kernel_cnm_predict is None:
        _kernel_cnm_predict = mx.fast.metal_kernel(
            name="vt_cnm_predict_bf16",
            input_names=["x", "w", "eps"],
            output_names=["out"],
            source=_SOURCE_CNM_PREDICT_BF16,
        )
    tg = 128
    out: mx.array = _kernel_cnm_predict(
        inputs=[mx.contiguous(x), mx.contiguous(w_bf), _eps_arr(eps)],
        template=[("STREAMS", streams), ("H", hidden), ("TG", tg)],
        grid=(tg, n, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(n, hidden)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out


_SOURCE_VERIFY_EXACT_BF16 = r"""
    const uint tid = thread_position_in_grid.x;
    const uint k4 = K >> 2;
    const uint n4 = O * k4;
    if (tid >= n4) return;
    const uint row = tid / k4;
    const uint col4 = tid - row * k4;
    const uint ks = (K + 127u) >> 7;
    const float s = float(scale[(row >> 7) * ks + (col4 >> 5)]);
    if (!metal::isfinite(s)) {
        atomic_store_explicit(bad, 1u, memory_order_relaxed);
        return;
    }
    const uint packed = codes_u32[tid];
    #pragma unroll
    for (uint b = 0u; b < 4u; ++b) {
        const uint c = (packed >> (b * 8u)) & 0xFFu;
        const uint body = c & 0x7Fu;
        if (body == 0x7Fu) {
            atomic_store_explicit(bad, 1u, memory_order_relaxed);
            return;
        }
        const uint exp = body >> 3;
        const uint mant = body & 7u;
        const float mag = (exp == 0u)
            ? (float(mant) * 0.001953125f)
            : metal::ldexp(1.0f + float(mant) * 0.125f, int(exp) - 7);
        const float f = ((c & 0x80u) != 0u) ? -mag : mag;
        const float v = f * s;
        if (!(float(bfloat16_t(v)) == v)) {
            atomic_store_explicit(bad, 1u, memory_order_relaxed);
            return;
        }
    }
"""

_kernel_verify_exact: Any = None


def fp8_verify_exact_bf16(codes_u32: mx.array, scale: mx.array, *, o: int, k: int) -> mx.array:
    """FP8 重み全要素が非 NaN かつ BF16 で厳密表現可能かを 1-launch Metal カーネルで検査する（戻り値 uint32[1]: 0=合格, 1=不合格）。"""
    global _kernel_verify_exact
    if _kernel_verify_exact is None:
        _kernel_verify_exact = mx.fast.metal_kernel(
            name="vt_fp8_verify_exact_bf16",
            input_names=["codes_u32", "scale"],
            output_names=["bad"],
            atomic_outputs=True,
            source=_SOURCE_VERIFY_EXACT_BF16,
        )
    if k <= 0 or k % 4 != 0 or o <= 0:
        raise ValueError("fp8_verify_exact_bf16: unsupported shape")
    n4 = o * (k // 4)
    grid_x = ((n4 + 255) // 256) * 256
    out: mx.array = _kernel_verify_exact(
        inputs=[codes_u32, mx.contiguous(scale)],
        template=[("O", o), ("K", k)],
        grid=(grid_x, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1,)],
        output_dtypes=[mx.uint32],
        init_value=0,
    )[0]
    return out


_SOURCE_HC_MIX_POST_BF16 = r"""
    const uint c4 = thread_position_in_grid.x;
    const uint tok = thread_position_in_grid.y;
    const uint h4 = uint(HIDDEN) >> 2u;
    const uint n = uconsts[0];
    if (c4 >= h4 || tok >= n) return;
    const ulong row_base = (ulong)tok * uint(STREAMS) * uint(HIDDEN);
    float4 acc = float4(0.0f);
    #pragma unroll
    for (uint s = 0u; s < uint(STREAMS); ++s) {
        const ulong off = row_base + (ulong)s * uint(HIDDEN) + (c4 << 2u);
        const float4 mp = float4(*(const device bfloat4*)(mix_pre + off));
        const float4 nm = float4(*(const device bfloat4*)(normed + off));
        const float4 sg = float4(bfloat4(1.0f / (1.0f + metal::exp(-mp))));
        acc += sg * nm;
    }
    const float inv_s = 1.0f / float(STREAMS);
    *(device bfloat4*)(out + (ulong)tok * uint(HIDDEN) + (c4 << 2u)) = bfloat4(acc * inv_s);
"""

_kernel_hc_mix_post: Any = None


def hc_mix_post_bf16(mix_pre: mx.array, normed: mx.array, *, streams: int, hidden: int) -> mx.array:
    """HC mix post-projection sigmoid + BF16 round + stream mean as 1 coalesced bfloat4 Metal kernel (bit-exact)."""
    global _kernel_hc_mix_post
    if _kernel_hc_mix_post is None:
        _kernel_hc_mix_post = mx.fast.metal_kernel(
            name="vt_hc_mix_post_bf16",
            input_names=["mix_pre", "normed", "uconsts"],
            output_names=["out"],
            source=_SOURCE_HC_MIX_POST_BF16,
        )
    n = int(mix_pre.shape[0])
    h4 = hidden // 4
    tg_x = 128 if h4 >= 128 else (64 if h4 >= 64 else max(1, h4))
    out: mx.array = _kernel_hc_mix_post(
        inputs=[mx.contiguous(mix_pre), mx.contiguous(normed), mx.array([n], dtype=mx.uint32)],
        template=[("STREAMS", streams), ("HIDDEN", hidden)],
        grid=(h4, n, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(n, hidden)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out


__all__ = [
    "MAX_TOKENS",
    "cnm_predict_bf16",
    "fp8_dequant_bf16",
    "fp8_hc_down_silu",
    "fp8_hc_down_silu_inject",
    "fp8_hc_up_mix",
    "fp8_linear",
    "fp8_linear_gated",
    "fp8_linear_pair",
    "fp8_linear_triple",
    "fp8_swiglu",
    "fp8_swiglu_with_gate",
    "fp8_verify_exact_bf16",
    "group_rms_bf16",
    "hc_combine_group_rms_bf16",
    "hc_mix_post_bf16",
    "supported",
]
