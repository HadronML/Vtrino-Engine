"""MLX の GDN（gated delta rule）の decode・検証 block 用 1-launch 融合 Metal kernel（`--mlx-gdn-kernel`）。

`MLXBackend.gdn` / `gdn_rows_capture` の線形（in_proj_qkv・a・b・z・out_proj）の間にある要素ごとの演算・再帰・
RMSNorm×sigmoid(z) を **1 head = 1 threadgroup（256 thread = 8 warp × 32 float4 列）の単一 Metal kernel** へ完全融合する:
- 1 warp の 32 lane が全 128 列（32 float4 = 512B 連続）を覆うため、`q/k/v` の conv・L2 正規化を 1 回だけ計算し、
  出力 `o` に対する RMSNorm × `norm_w` × `sigmoid(z)` も warp 0 の 1 回の `simd_sum` でインライン完了する（stage 2 起動・中間 `o_out` バッファを完全廃止）。
- `gdn_fused` は最終状態 `s_out` のみ、`gdn_fused_capture` は各位置の独立した状態 `s0..s{N-1}`、`gdn_advance_state` は
  部分採用（k < N）時の k ステップ後状態 `s_out` を同一加算順で計算し 3 経路の bit 完全一致を保つ。

式は `MLXBackend.gdn`（と参照の 1 token 再帰）と同じだが、FP32 の加算順が chunk 版と違うため値は bit 一致しない
（FP64 の真値への近さは同程度。`tests/test_mlx_gdn_kernel.py`）。
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx

MAX_ROWS = 15  # decode・検証 block（B ≤ 8）と、その余裕。これより多い行は従来の chunk 版
DIM = 128  # key・value の head 次元（実寸）。kernel は 128 固定
_NW = 8  # 1 head あたり 8 warp（256 thread = 8 行チャンク × 32 float4 列）
_TG = _NW * 32  # 256
_RPER = DIM // _NW  # 16 行/warp（float4 sc[16]）


def _build_fused_source(capture_n: int) -> str:
    if capture_n > 0:
        ptrs = ", ".join(f"(device float4*)s{t}" for t in range(capture_n))
        s_decl = f"device float4* const s_outs[{capture_n}] = {{ {ptrs} }};"
        store_step = "s_outs[t][s_base4 + r * 32u] = sv;"
        store_end = ""
    else:
        s_decl = "device float4* const s_out4 = (device float4*)s_out;"
        store_step = ""
        store_end = f"#pragma unroll\n    for (uint r = 0u; r < {_RPER}u; ++r) s_out4[s_base4 + r * 32u] = sc[r];"
    return f"""
    const uint h = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;
    const uint r0 = warp * {_RPER}u;
    const uint kh = h / (VH / KH);
    threadgroup float qs[128];
    threadgroup float ks[128];
    threadgroup float4 vs[32];
    threadgroup float red[8];
    threadgroup float4 part[{_NW}][32];
    {s_decl}
    const device float4* s_in4 = (const device float4*)s_in;

    float4 sc[{_RPER}];
    const uint s_base4 = (h * 128u + r0) * 32u + lane;
    #pragma unroll
    for (uint r = 0u; r < {_RPER}u; ++r) sc[r] = s_in4[s_base4 + r * 32u];

    const float a_log = float(A_log[h]), dtb = float(dt_bias[h]);
    const float EPS = consts[0], QSCALE = consts[1];

    for (uint t = 0u; t < N; ++t) {{
        if (tid < 128u) {{
            const uint cq = kh * 128u + tid;
            const uint ck = KH * 128u + kh * 128u + tid;
            const uint cv = 2u * KH * 128u + h * 128u + tid;
            float rq = 0.0f, rk = 0.0f, rv = 0.0f;
            #pragma unroll
            for (uint tap = 0u; tap < 4u; ++tap) {{
                uint r = t + tap;
                float hq = r < 3u ? float(ctx[cq * 3u + r]) : float(proj[(r - 3u) * CH + cq]);
                float hk = r < 3u ? float(ctx[ck * 3u + r]) : float(proj[(r - 3u) * CH + ck]);
                float hv = r < 3u ? float(ctx[cv * 3u + r]) : float(proj[(r - 3u) * CH + cv]);
                rq = fma(hq, float(conv_w[cq * 4u + tap]), rq);
                rk = fma(hk, float(conv_w[ck * 4u + tap]), rk);
                rv = fma(hv, float(conv_w[cv * 4u + tap]), rv);
            }}
            float q = float(bfloat16_t(rq / (1.0f + metal::exp(-rq))));
            float k = float(bfloat16_t(rk / (1.0f + metal::exp(-rk))));
            float v = float(bfloat16_t(rv / (1.0f + metal::exp(-rv))));
            float sq = simd_sum(q * q), sk = simd_sum(k * k);
            if (lane == 0u) {{ red[warp] = sq; red[4u + warp] = sk; }}
            qs[tid] = q;
            ks[tid] = k;
            ((threadgroup float*)vs)[tid] = v;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128u) {{
            float nq = red[0] + red[1] + red[2] + red[3];
            float nk = red[4] + red[5] + red[6] + red[7];
            qs[tid] = float(bfloat16_t(qs[tid] * metal::rsqrt(nq + EPS))) * QSCALE;
            ks[tid] = float(bfloat16_t(ks[tid] * metal::rsqrt(nk + EPS)));
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float ap_v = float(a_proj[t * VH + h]) + dtb;
        float sp = ap_v > 20.0f ? ap_v : metal::log(1.0f + metal::exp(ap_v));
        float g = -metal::exp(a_log) * sp;
        float beta = 1.0f / (1.0f + metal::exp(-float(b_proj[t * VH + h])));
        float dec = metal::exp(g);

        float4 pred_p = float4(0.0f);
        #pragma unroll
        for (uint r = 0u; r < {_RPER}u; ++r) pred_p = fma(float4(ks[r0 + r] * dec), sc[r], pred_p);
        part[warp][lane] = pred_p;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 pred = float4(0.0f);
        #pragma unroll
        for (uint w = 0u; w < {_NW}u; ++w) pred += part[w][lane];
        float4 delta = beta * (vs[lane] - pred);

        float4 o_p = float4(0.0f);
        #pragma unroll
        for (uint r = 0u; r < {_RPER}u; ++r) {{
            float4 sv = fma(float4(ks[r0 + r]), delta, dec * sc[r]);
            sc[r] = sv;
            {store_step}
            o_p = fma(float4(qs[r0 + r]), sv, o_p);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        part[warp][lane] = o_p;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {{
            float4 o = float4(0.0f);
            #pragma unroll
            for (uint w = 0u; w < {_NW}u; ++w) o += part[w][lane];
            float4 u = float4(float(bfloat16_t(o.x)), float(bfloat16_t(o.y)), float(bfloat16_t(o.z)), float(bfloat16_t(o.w)));
            float ms = simd_sum(dot(u, u)) / 128.0f;
            float inv = metal::rsqrt(ms + EPS);
                uint l4 = lane * 4u;
                uint off = (t * VH + h) * 128u + l4;
                float4 zf = float4(*(const device bfloat4*)(z + off));
                float4 nwf = *(const device float4*)(norm_w + l4);
                float4 sig = 1.0f / (1.0f + metal::exp(-zf));
                *(device bfloat4*)(y + off) = bfloat4(u * inv * nwf * sig);
        }}
    }}
    {store_end}
"""


_SOLVE_TRIL_SIMD_SRC = r"""
    const uint b = threadgroup_position_in_grid.x;
    const uint col = thread_position_in_threadgroup.x;
    const device float* Lb = L + (ulong)b * (C * C);
    device float* Tb = T + (ulong)b * (C * C);
    threadgroup float Ts[C * C];

    if (col < C) {
        Ts[col] = (col == 0u) ? 1.0f : 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 1u; r < C; ++r) {
        if (col < C) {
            float val = 0.0f;
            if (col == r) {
                val = 1.0f;
            } else if (col < r) {
                const device float* Lr = Lb + r * C;
                for (uint j = col; j < r; ++j) {
                    val = fma(-Lr[j], Ts[j * C + col], val);
                }
            }
            Ts[r * C + col] = val;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (col < C) {
        for (uint r = 0u; r < C; ++r) {
            Tb[r * C + col] = Ts[r * C + col];
        }
    }
"""

_SOLVE_TRIL_TG_SRC = r"""
    const uint b = threadgroup_position_in_grid.x;
    const uint col = thread_position_in_threadgroup.x;
    const device float* Lb = L + (ulong)b * (C * C);
    device float* Tb = T + (ulong)b * (C * C);
    threadgroup float Ts[C * C];

    Ts[col] = (col == 0u) ? 1.0f : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 1u; r < C; ++r) {
        float val = 0.0f;
        if (col == r) {
            val = 1.0f;
        } else if (col < r) {
            const device float* Lr = Lb + r * C;
            for (uint j = col; j < r; ++j) {
                val = fma(-Lr[j], Ts[j * C + col], val);
            }
        }
        Ts[r * C + col] = val;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint r = 0u; r < C; ++r) {
        Tb[r * C + col] = Ts[r * C + col];
    }
"""

def _build_state_only_source() -> str:
    """`gdn_advance_state` 用: 出力 `y` を省き、再帰状態 `s_out`（k ステップ後）だけを `gdn_fused` と bit 一致で更新する。"""
    return f"""
    const uint h = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;
    const uint r0 = warp * {_RPER}u;
    const uint kh = h / (VH / KH);
    threadgroup float ks[128];
    threadgroup float4 vs[32];
    threadgroup float red[4];
    threadgroup float4 part[{_NW}][32];
    device float4* const s_out4 = (device float4*)s_out;
    const device float4* s_in4 = (const device float4*)s_in;

    float4 sc[{_RPER}];
    const uint s_base4 = (h * 128u + r0) * 32u + lane;
    #pragma unroll
    for (uint r = 0u; r < {_RPER}u; ++r) sc[r] = s_in4[s_base4 + r * 32u];

    const float a_log = float(A_log[h]), dtb = float(dt_bias[h]);
    const float EPS = consts[0];

    for (uint t = 0u; t < N; ++t) {{
        if (tid < 128u) {{
            const uint ck = KH * 128u + kh * 128u + tid;
            const uint cv = 2u * KH * 128u + h * 128u + tid;
            float rk = 0.0f, rv = 0.0f;
            #pragma unroll
            for (uint tap = 0u; tap < 4u; ++tap) {{
                uint r = t + tap;
                float hk = r < 3u ? float(ctx[ck * 3u + r]) : float(proj[(r - 3u) * CH + ck]);
                float hv = r < 3u ? float(ctx[cv * 3u + r]) : float(proj[(r - 3u) * CH + cv]);
                rk = fma(hk, float(conv_w[ck * 4u + tap]), rk);
                rv = fma(hv, float(conv_w[cv * 4u + tap]), rv);
            }}
            float k = float(bfloat16_t(rk / (1.0f + metal::exp(-rk))));
            float v = float(bfloat16_t(rv / (1.0f + metal::exp(-rv))));
            float sk = simd_sum(k * k);
            if (lane == 0u) red[warp] = sk;
            ks[tid] = k;
            ((threadgroup float*)vs)[tid] = v;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128u) {{
            float nk = red[0] + red[1] + red[2] + red[3];
            ks[tid] = float(bfloat16_t(ks[tid] * metal::rsqrt(nk + EPS)));
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float ap_v = float(a_proj[t * VH + h]) + dtb;
        float sp = ap_v > 20.0f ? ap_v : metal::log(1.0f + metal::exp(ap_v));
        float g = -metal::exp(a_log) * sp;
        float beta = 1.0f / (1.0f + metal::exp(-float(b_proj[t * VH + h])));
        float dec = metal::exp(g);

        float4 pred_p = float4(0.0f);
        #pragma unroll
        for (uint r = 0u; r < {_RPER}u; ++r) pred_p = fma(float4(ks[r0 + r] * dec), sc[r], pred_p);
        part[warp][lane] = pred_p;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 pred = float4(0.0f);
        #pragma unroll
        for (uint w = 0u; w < {_NW}u; ++w) pred += part[w][lane];
        float4 delta = beta * (vs[lane] - pred);

        #pragma unroll
        for (uint r = 0u; r < {_RPER}u; ++r) {{
            sc[r] = fma(float4(ks[r0 + r]), delta, dec * sc[r]);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    #pragma unroll
    for (uint r = 0u; r < {_RPER}u; ++r) s_out4[s_base4 + r * 32u] = sc[r];
"""


_fused_nocap: Any = None
_state_only: Any = None
_fused_capture: dict[int, Any] = {}
_solve_tril_simd: Any = None
_solve_tril_tg: Any = None
_prefill_recur_nw8: Any = None
_prefill_pre: Any = None
_prefill_chunk_prep: Any = None
_prefill_recur_zc_bf16: Any = None
_prefill_post_bf16: Any = None

_PREFILL_PRE_SRC = r"""
    const uint lane = thread_position_in_threadgroup.x;
    const uint h_all = threadgroup_position_in_grid.y;
    const uint t_pad = threadgroup_position_in_grid.z;
    const uint n = uconsts[0];
    const uint c = t_pad >> 5u;
    const uint ct = t_pad & 31u;
    const uint ch_tot = (2u * uint(KH) + uint(VH)) * 128u;
    const float eps = consts[0];
    const float q_scale = consts[1];

    if (h_all < 2u * uint(KH)) {
        const bool is_q = (h_all < uint(KH));
        const uint kh_i = is_q ? h_all : (h_all - uint(KH));
        const ulong out_off = (((ulong)c * uint(KH) + kh_i) * 32u + ct) * 128u + lane * 4u;
        if (t_pad >= n) {
            if (is_q) *(device float4*)(qc_kh + out_off) = float4(0.0f);
            else      *(device float4*)(kc_kh + out_off) = float4(0.0f);
            return;
        }
        const uint c0 = h_all * 128u + lane * 4u;
        float4 raw = float4(0.0f);
        #pragma unroll
        for (uint tap = 0u; tap < 4u; ++tap) {
            const uint r = t_pad + tap;
            const float4 hv = (r < 3u)
                ? float4(
                    float(conv_ctx[(c0 + 0u) * 3u + r]),
                    float(conv_ctx[(c0 + 1u) * 3u + r]),
                    float(conv_ctx[(c0 + 2u) * 3u + r]),
                    float(conv_ctx[(c0 + 3u) * 3u + r])
                  )
                : float4(*(const device bfloat4*)(proj + (ulong)(r - 3u) * ch_tot + c0));
            const float4 cw = float4(
                conv_w[(c0 + 0u) * 4u + tap],
                conv_w[(c0 + 1u) * 4u + tap],
                conv_w[(c0 + 2u) * 4u + tap],
                conv_w[(c0 + 3u) * 4u + tap]
            );
            raw = fma(hv, cw, raw);
        }
        const float4 conv = float4(bfloat4(raw / (1.0f + metal::exp(-raw))));
        const float inv_n = metal::rsqrt(simd_sum(dot(conv, conv)) + eps);
        const float4 normed = float4(bfloat4(conv * inv_n));
        if (is_q) *(device float4*)(qc_kh + out_off) = normed * q_scale;
        else      *(device float4*)(kc_kh + out_off) = normed;
    } else {
        const uint vh_i = h_all - 2u * uint(KH);
        const ulong out_off = (((ulong)c * uint(VH) + vh_i) * 32u + ct) * 128u + lane * 4u;
        const ulong gb_off = ((ulong)c * uint(VH) + vh_i) * 32u + ct;
        if (t_pad >= n) {
            *(device float4*)(vc + out_off) = float4(0.0f);
            if (lane == 0u) { gc[gb_off] = 0.0f; bc[gb_off] = 0.0f; }
            return;
        }
        const uint c0 = h_all * 128u + lane * 4u;
        float4 raw = float4(0.0f);
        #pragma unroll
        for (uint tap = 0u; tap < 4u; ++tap) {
            const uint r = t_pad + tap;
            const float4 hv = (r < 3u)
                ? float4(
                    float(conv_ctx[(c0 + 0u) * 3u + r]),
                    float(conv_ctx[(c0 + 1u) * 3u + r]),
                    float(conv_ctx[(c0 + 2u) * 3u + r]),
                    float(conv_ctx[(c0 + 3u) * 3u + r])
                  )
                : float4(*(const device bfloat4*)(proj + (ulong)(r - 3u) * ch_tot + c0));
            const float4 cw = float4(
                conv_w[(c0 + 0u) * 4u + tap],
                conv_w[(c0 + 1u) * 4u + tap],
                conv_w[(c0 + 2u) * 4u + tap],
                conv_w[(c0 + 3u) * 4u + tap]
            );
            raw = fma(hv, cw, raw);
        }
        *(device float4*)(vc + out_off) = float4(bfloat4(raw / (1.0f + metal::exp(-raw))));
        if (lane == 0u) {
            const float ap = float(a_proj[(ulong)t_pad * uint(VH) + vh_i]) + dt_bias[vh_i];
            const float sp = (ap > 20.0f) ? ap : metal::log(1.0f + metal::exp(ap));
            gc[gb_off] = -metal::exp(a_log[vh_i]) * sp;
            bc[gb_off] = 1.0f / (1.0f + metal::exp(-float(b_proj[(ulong)t_pad * uint(VH) + vh_i])));
        }
    }
"""

_PREFILL_CHUNK_PREP_SRC = r"""
    const uint lane = thread_position_in_threadgroup.x;
    const uint h = threadgroup_position_in_grid.y;
    const uint c = threadgroup_position_in_grid.z;
    const uint kh_i = h / uint(REP);
    const ulong gb_base = ((ulong)c * uint(VH) + h) * 32u;
    const ulong mat_base = ((ulong)c * uint(VH) + h) * 1024u;
    const ulong kh_mat_base = ((ulong)c * uint(KH) + kh_i) * 1024u;

    const float g_v = gc[gb_base + lane];
    const float b_v = bc[gb_base + lane];
    const float cum_v = simd_prefix_inclusive_sum(g_v);
    const float gam_v = metal::exp(cum_v);
    const float cum_last = simd_broadcast(cum_v, 31u);
    gam[gb_base + lane] = gam_v;
    w_out[gb_base + lane] = metal::exp(cum_last - cum_v);
    if (lane == 31u) gam_last[(ulong)c * uint(VH) + h] = gam_v;

    for (uint t = 0u; t < 32u; ++t) {
        const float cum_t = simd_broadcast(cum_v, t);
        const float b_t = simd_broadcast(b_v, t);
        const float dec = (lane <= t) ? metal::exp(cum_t - cum_v) : 0.0f;
        const ulong idx_h = mat_base + t * 32u + lane;
        const ulong idx_k = kh_mat_base + t * 32u + lane;
        lmat[idx_h] = (lane < t) ? (b_t * dec * kk_kh[idx_k]) : 0.0f;
        mmat[idx_h] = (lane <= t) ? (dec * qk_kh[idx_k]) : 0.0f;
    }
"""

_PREFILL_RECUR_ZC_BF16_SRC = r"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const uint j_tile = threadgroup_position_in_grid.y;
    const uint h = threadgroup_position_in_grid.z;
    const uint kh_i = h / uint(REP);
    const uint j_w = j_tile * 64u + warp * 8u;
    const uint nc = uconsts[0];

    threadgroup float tg_buf[32][128];
    threadgroup float tg_mmat[32][32];
    threadgroup float tg_delta[8][32][8];
    threadgroup float tg_diag[8][8];

    if (tid < 64u) tg_diag[tid >> 3u][tid & 7u] = 0.0f;

    const device float* s0_ptr = s0 + (ulong)h * 16384u + j_w;
    simdgroup_float8x8 s_reg[16];
    #pragma unroll
    for (uint r = 0u; r < 16u; ++r) {
        simdgroup_load(s_reg[r], s0_ptr + (ulong)(r * 8u) * 128u, 128u);
    }

    const ulong ch_stride_vh128 = (ulong)VH * 32u * 128u;
    const ulong ch_stride_kh128 = (ulong)KH * 32u * 128u;
    const ulong ch_stride_32    = (ulong)VH * 32u * 32u;
    const ulong ch_stride_g     = (ulong)VH * 32u;

    for (uint c = 0u; c < nc; ++c) {
        const ulong base_vh128 = (ulong)c * ch_stride_vh128 + (ulong)h * 4096u;
        const ulong base_kh128 = (ulong)c * ch_stride_kh128 + (ulong)kh_i * 4096u;
        const ulong base32     = (ulong)c * ch_stride_32    + (ulong)h * 1024u;
        const ulong baseg      = (ulong)c * ch_stride_g     + (ulong)h * 32u;

        {
            const device float4* src = (const device float4*)(b_term + base_vh128);
            threadgroup float4* dst = (threadgroup float4*)(&tg_buf[0][0]);
            for (uint i = tid; i < 1024u; i += 256u) dst[i] = src[i];
        }
        {
            const device float4* src = (const device float4*)(mmat + base32);
            threadgroup float4* dst = (threadgroup float4*)(&tg_mmat[0][0]);
            for (uint i = tid; i < 256u; i += 256u) dst[i] = src[i];
        }
        if (tid < 8u) tg_diag[tid][tid] = gam_last[(ulong)c * VH + h];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint tb = 0u; tb < 4u; ++tb) {
            simdgroup_float8x8 acc = simdgroup_float8x8(0.0f);
            #pragma unroll
            for (uint r = 0u; r < 16u; ++r) {
                simdgroup_float8x8 b_tile;
                simdgroup_load(b_tile, &tg_buf[tb * 8u][r * 8u], 128u);
                simdgroup_multiply_accumulate(acc, b_tile, s_reg[r], acc);
            }
            simdgroup_store(acc, &tg_delta[warp][tb * 8u][0], 8u);
        }
        {
            const device float* ap = a_term + base_vh128 + j_w;
            const uint row = lane;
            #pragma unroll
            for (uint col = 0u; col < 8u; ++col) {
                tg_delta[warp][row][col] = ap[row * 128u + col] - tg_delta[warp][row][col];
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const device float4* src = (const device float4*)(qc_kh + base_kh128);
            threadgroup float4* dst = (threadgroup float4*)(&tg_buf[0][0]);
            for (uint i = tid; i < 1024u; i += 256u) {
                dst[i] = src[i] * gam[baseg + (i >> 5u)];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 d_tiles[4];
        #pragma unroll
        for (uint tb = 0u; tb < 4u; ++tb) {
            simdgroup_load(d_tiles[tb], &tg_delta[warp][tb * 8u][0], 8u);
        }
        #pragma unroll
        for (uint tb = 0u; tb < 4u; ++tb) {
            simdgroup_float8x8 u_acc = simdgroup_float8x8(0.0f);
            #pragma unroll
            for (uint r = 0u; r < 16u; ++r) {
                simdgroup_float8x8 q_tile;
                simdgroup_load(q_tile, &tg_buf[tb * 8u][r * 8u], 128u);
                simdgroup_multiply_accumulate(u_acc, q_tile, s_reg[r], u_acc);
            }
            #pragma unroll
            for (uint kb = 0u; kb < 4u; ++kb) {
                simdgroup_float8x8 m_tile;
                simdgroup_load(m_tile, &tg_mmat[tb * 8u][kb * 8u], 32u);
                simdgroup_multiply_accumulate(u_acc, m_tile, d_tiles[kb], u_acc);
            }
            simdgroup_store(u_acc, &tg_delta[warp][tb * 8u][0], 8u);
        }
        {
            const uint row = lane;
            device bfloat4* op = (device bfloat4*)(out_bf + ((ulong)(c * 32u + row) * VH + h) * 128u + j_w);
            op[0] = bfloat4(*(threadgroup float4*)(&tg_delta[warp][row][0]));
            op[1] = bfloat4(*(threadgroup float4*)(&tg_delta[warp][row][4]));
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const device float4* src = (const device float4*)(kc_kh + base_kh128);
            threadgroup float4* dst = (threadgroup float4*)(&tg_buf[0][0]);
            for (uint i = tid; i < 1024u; i += 256u) {
                dst[i] = src[i] * w_out[baseg + (i >> 5u)];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 diag_gl;
        simdgroup_load(diag_gl, &tg_diag[0][0], 8u);
        #pragma unroll
        for (uint r = 0u; r < 16u; ++r) {
            simdgroup_multiply(s_reg[r], s_reg[r], diag_gl);
            #pragma unroll
            for (uint kb = 0u; kb < 4u; ++kb) {
                simdgroup_float8x8 kt_tile;
                simdgroup_load(kt_tile, &tg_buf[kb * 8u][r * 8u], 128u, ulong2(0u, 0u), true);
                simdgroup_multiply_accumulate(s_reg[r], kt_tile, d_tiles[kb], s_reg[r]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* se_ptr = s_end + (ulong)h * 16384u + j_w;
    #pragma unroll
    for (uint r = 0u; r < 16u; ++r) {
        simdgroup_store(s_reg[r], se_ptr + (ulong)(r * 8u) * 128u, 128u);
    }
"""

_PREFILL_POST_BF16_SRC = r"""
    const uint lane = thread_position_in_threadgroup.x;
    const uint h = threadgroup_position_in_grid.y;
    const uint tok = threadgroup_position_in_grid.z;
    const ulong off = ((ulong)tok * uint(VH) + h) * 128u + lane * 4u;
    const float4 u4 = float4(*(const device bfloat4*)(u_bf + off));
    const float ss = simd_sum(dot(u4, u4));
    const float inv_rms = metal::rsqrt(ss * (1.0f / 128.0f) + consts[0]);
    const float4 nw = *(const device float4*)(norm_w + lane * 4u);
    const float4 z4 = float4(*(const device bfloat4*)(z_raw + off));
    const float4 sg = 1.0f / (1.0f + metal::exp(-z4));
    *(device bfloat4*)(out + off) = bfloat4(u4 * inv_rms * nw * sg);
"""

_PREFILL_RECUR_HEADER = "#include <metal_simdgroup_matrix>\nusing namespace metal;\n"

# prefill 用 1-launch chunk-32 GDN 再帰カーネル（kd=128, vd=128, C=32, nw=8 warp/TG = 64 列/TG × 2 TG/head）。
# 各 warp が S[128, 8] を 16 枚の simdgroup_float8x8 レジスタに常駐させ、全 nc チャンクを DRAM 往復 0 で走破し、
# 出力 out を直接 [nc*32, VH, 128] 配置で書き出す（80 チャンク Python ループ比 4.5× 高速・FP32 rel_l2 ≈ 4.6e-7）。
_PREFILL_RECUR_NW8_SRC = r"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const uint j_tile = threadgroup_position_in_grid.y;
    const uint h = threadgroup_position_in_grid.z;
    const uint j_w = j_tile * 64u + warp * 8u;
    const uint nc = uconsts[0];

    threadgroup float tg_buf[32][128];
    threadgroup float tg_mmat[32][32];
    threadgroup float tg_delta[8][32][8];
    threadgroup float tg_diag[8][8];

    if (tid < 64u) tg_diag[tid >> 3u][tid & 7u] = 0.0f;

    const device float* s0_ptr = s0 + (ulong)h * 16384u + j_w;
    simdgroup_float8x8 s_reg[16];
    #pragma unroll
    for (uint r = 0u; r < 16u; ++r) {
        simdgroup_load(s_reg[r], s0_ptr + (ulong)(r * 8u) * 128u, 128u);
    }

    const ulong ch_stride_128 = (ulong)VH * 32u * 128u;
    const ulong ch_stride_32  = (ulong)VH * 32u * 32u;
    const ulong ch_stride_g   = (ulong)VH * 32u;

    for (uint c = 0u; c < nc; ++c) {
        const ulong base128 = (ulong)c * ch_stride_128 + (ulong)h * 4096u;
        const ulong base32  = (ulong)c * ch_stride_32  + (ulong)h * 1024u;
        const ulong baseg   = (ulong)c * ch_stride_g   + (ulong)h * 32u;

        // 1. Cooperatively load b_term[c, h, 32, 128], mmat[c, h, 32, 32], and gam_last[c, h]
        {
            const device float4* src = (const device float4*)(b_term + base128);
            threadgroup float4* dst = (threadgroup float4*)(&tg_buf[0][0]);
            for (uint i = tid; i < 1024u; i += 256u) dst[i] = src[i];
        }
        {
            const device float4* src = (const device float4*)(mmat + base32);
            threadgroup float4* dst = (threadgroup float4*)(&tg_mmat[0][0]);
            for (uint i = tid; i < 256u; i += 256u) dst[i] = src[i];
        }
        if (tid < 8u) tg_diag[tid][tid] = gam_last[(ulong)c * VH + h];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. delta = a_term[c] - b_term[c] @ S (32x8 per warp)
        #pragma unroll
        for (uint tb = 0u; tb < 4u; ++tb) {
            simdgroup_float8x8 acc = simdgroup_float8x8(0.0f);
            #pragma unroll
            for (uint r = 0u; r < 16u; ++r) {
                simdgroup_float8x8 b_tile;
                simdgroup_load(b_tile, &tg_buf[tb * 8u][r * 8u], 128u);
                simdgroup_multiply_accumulate(acc, b_tile, s_reg[r], acc);
            }
            simdgroup_store(acc, &tg_delta[warp][tb * 8u][0], 8u);
        }
        {
            const device float* ap = a_term + base128 + j_w;
            const uint row = lane;
            #pragma unroll
            for (uint col = 0u; col < 8u; ++col) {
                tg_delta[warp][row][col] = ap[row * 128u + col] - tg_delta[warp][row][col];
            }
        }

        // 3. Cooperatively load qc[c] * gam[c] into tg_buf and write u_c = (qc*gam) @ S + mmat @ delta directly
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const device float4* src = (const device float4*)(qc + base128);
            threadgroup float4* dst = (threadgroup float4*)(&tg_buf[0][0]);
            for (uint i = tid; i < 1024u; i += 256u) {
                dst[i] = src[i] * gam[baseg + (i >> 5u)];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 d_tiles[4];
        #pragma unroll
        for (uint tb = 0u; tb < 4u; ++tb) {
            simdgroup_load(d_tiles[tb], &tg_delta[warp][tb * 8u][0], 8u);
        }
        #pragma unroll
        for (uint tb = 0u; tb < 4u; ++tb) {
            simdgroup_float8x8 u_acc = simdgroup_float8x8(0.0f);
            #pragma unroll
            for (uint r = 0u; r < 16u; ++r) {
                simdgroup_float8x8 q_tile;
                simdgroup_load(q_tile, &tg_buf[tb * 8u][r * 8u], 128u);
                simdgroup_multiply_accumulate(u_acc, q_tile, s_reg[r], u_acc);
            }
            #pragma unroll
            for (uint kb = 0u; kb < 4u; ++kb) {
                simdgroup_float8x8 m_tile;
                simdgroup_load(m_tile, &tg_mmat[tb * 8u][kb * 8u], 32u);
                simdgroup_multiply_accumulate(u_acc, m_tile, d_tiles[kb], u_acc);
            }
            simdgroup_store(u_acc, out + ((ulong)(c * 32u + tb * 8u) * VH + h) * 128u + j_w, ulong(VH) * 128u);
        }

        // 4. Cooperatively load kw[c] into tg_buf and update S = gam_last * S + kw^T @ delta in registers
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const device float4* src = (const device float4*)(kw + base128);
            threadgroup float4* dst = (threadgroup float4*)(&tg_buf[0][0]);
            for (uint i = tid; i < 1024u; i += 256u) dst[i] = src[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 diag_gl;
        simdgroup_load(diag_gl, &tg_diag[0][0], 8u);
        #pragma unroll
        for (uint r = 0u; r < 16u; ++r) {
            simdgroup_multiply(s_reg[r], s_reg[r], diag_gl);
            #pragma unroll
            for (uint kb = 0u; kb < 4u; ++kb) {
                simdgroup_float8x8 kt_tile;
                simdgroup_load(kt_tile, &tg_buf[kb * 8u][r * 8u], 128u, ulong2(0u, 0u), true);
                simdgroup_multiply_accumulate(s_reg[r], kt_tile, d_tiles[kb], s_reg[r]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* se_ptr = s_end + (ulong)h * 16384u + j_w;
    #pragma unroll
    for (uint r = 0u; r < 16u; ++r) {
        simdgroup_store(s_reg[r], se_ptr + (ulong)(r * 8u) * 128u, 128u);
    }
"""
_consts_cache: dict[float, mx.array] = {}


def _get_consts(eps: float) -> mx.array:
    c = _consts_cache.get(eps)
    if c is None:
        c = mx.array([eps, DIM ** -0.5], dtype=mx.float32)
        _consts_cache[eps] = c
    return c


def _get_fused(capture_n: int) -> Any:
    global _fused_nocap
    if capture_n == 0:
        if _fused_nocap is None:
            _fused_nocap = mx.fast.metal_kernel(
                name="vt_gdn_1tg_nw8",
                input_names=["proj", "ctx", "conv_w", "a_proj", "b_proj", "z", "A_log", "dt_bias", "norm_w", "s_in", "consts"],
                output_names=["y", "s_out"],
                source=_build_fused_source(0),
            )
        return _fused_nocap
    k = _fused_capture.get(capture_n)
    if k is None:
        k = mx.fast.metal_kernel(
            name=f"vt_gdn_1tg_nw8_cap{capture_n}",
            input_names=["proj", "ctx", "conv_w", "a_proj", "b_proj", "z", "A_log", "dt_bias", "norm_w", "s_in", "consts"],
            output_names=["y"] + [f"s{t}" for t in range(capture_n)],
            source=_build_fused_source(capture_n),
        )
        _fused_capture[capture_n] = k
    return k


def supported(n: int, key_dim: int, value_dim: int) -> bool:
    """この kernel で計算できる形か（1〜MAX_ROWS 行、key・value の head 次元が 128）。"""
    return 1 <= n <= MAX_ROWS and key_dim == DIM and value_dim == DIM


def gdn_fused(proj: mx.array, ctx: mx.array, conv_w: mx.array, a_proj: mx.array, b_proj: mx.array, z: mx.array,
              a_log: mx.array, dt_bias: mx.array, norm_w: mx.array, s_in: mx.array, *, key_heads: int, eps: float
              ) -> tuple[mx.array, mx.array]:
    """(y BF16[N, VH·128], S FP32[VH,128,128]) を 1 launch で返す。入力の形は `MLXBackend.gdn` の中間値と同じ。"""
    n, channels = proj.shape
    vh = s_in.shape[0]
    if not supported(n, s_in.shape[1], s_in.shape[2]) or channels != 2 * key_heads * DIM + vh * DIM:
        raise ValueError("gdn_fused: unsupported shape")
    consts = _get_consts(eps)
    kern = _get_fused(0)
    y, s_out = kern(
        inputs=[mx.contiguous(proj), mx.contiguous(ctx), mx.contiguous(conv_w), mx.contiguous(a_proj),
                mx.contiguous(b_proj), mx.contiguous(z), a_log, dt_bias, norm_w, mx.contiguous(s_in), consts],
        template=[("N", n), ("CH", channels), ("VH", vh), ("KH", key_heads)],
        grid=(vh * _TG, 1, 1), threadgroup=(_TG, 1, 1),
        output_shapes=[(n, vh * DIM), tuple(s_in.shape)], output_dtypes=[mx.bfloat16, mx.float32],
    )
    return y, s_out


def gdn_advance_state(proj: mx.array, ctx: mx.array, conv_w: mx.array, a_proj: mx.array, b_proj: mx.array,
                      a_log: mx.array, dt_bias: mx.array, s_in: mx.array, *, key_heads: int, eps: float) -> mx.array:
    """部分採用（k < N）時の遅延状態復元: k ステップ後の `S` だけを `gdn_fused_capture` の `s[k-1]` と bit 一致で返す。"""
    global _state_only
    n, channels = proj.shape
    vh = s_in.shape[0]
    if not supported(n, s_in.shape[1], s_in.shape[2]) or channels != 2 * key_heads * DIM + vh * DIM:
        raise ValueError("gdn_advance_state: unsupported shape")
    if _state_only is None:
        _state_only = mx.fast.metal_kernel(
            name="vt_gdn_1tg_nw8_state_only",
            input_names=["proj", "ctx", "conv_w", "a_proj", "b_proj", "A_log", "dt_bias", "s_in", "consts"],
            output_names=["s_out"],
            source=_build_state_only_source(),
        )
    consts = _get_consts(eps)
    s_out: mx.array = _state_only(
        inputs=[mx.contiguous(proj), mx.contiguous(ctx), mx.contiguous(conv_w), mx.contiguous(a_proj),
                mx.contiguous(b_proj), a_log, dt_bias, mx.contiguous(s_in), consts],
        template=[("N", n), ("CH", channels), ("VH", vh), ("KH", key_heads)],
        grid=(vh * _TG, 1, 1), threadgroup=(_TG, 1, 1),
        output_shapes=[tuple(s_in.shape)], output_dtypes=[mx.float32],
    )[0]
    return s_out


def gdn_fused_capture(proj: mx.array, ctx: mx.array, conv_w: mx.array, a_proj: mx.array, b_proj: mx.array,
                      z: mx.array, a_log: mx.array, dt_bias: mx.array, norm_w: mx.array, s_in: mx.array, *,
                      key_heads: int, eps: float) -> tuple[mx.array, list[mx.array]]:
    """spec_state_capture 用: 全 N 行を 1 回の launch で進め、(y BF16[N, VH·128], [s0..s{N-1}]) を返す。

    各 `s_t` は独立した `(VH, 128, 128)` バッファとして出力するため、`commit_block` 後に不採用分のメモリを保持しない。
    """
    n, channels = proj.shape
    vh = s_in.shape[0]
    if not supported(n, s_in.shape[1], s_in.shape[2]) or channels != 2 * key_heads * DIM + vh * DIM:
        raise ValueError("gdn_fused_capture: unsupported shape")
    consts = _get_consts(eps)
    kern = _get_fused(n)
    s_shape = tuple(s_in.shape)
    outs: list[mx.array] = kern(
        inputs=[mx.contiguous(proj), mx.contiguous(ctx), mx.contiguous(conv_w), mx.contiguous(a_proj),
                mx.contiguous(b_proj), mx.contiguous(z), a_log, dt_bias, norm_w, mx.contiguous(s_in), consts],
        template=[("N", n), ("CH", channels), ("VH", vh), ("KH", key_heads)],
        grid=(vh * _TG, 1, 1), threadgroup=(_TG, 1, 1),
        output_shapes=[(n, vh * DIM)] + [s_shape] * n, output_dtypes=[mx.bfloat16] + [mx.float32] * n,
    )
    return outs[0], outs[1:]


def gdn_solve_tril(lmat: mx.array) -> mx.array:
    """厳密下三角行列 `L`（shape `[..., C, C]`, FP32）に対する `(I + L)^{-1}` を前進代入 Metal カーネルで求める。

    Neumann 倍増 `(I-L)(I+L^2)(I+L^4)...` は `C=32` で中間冪 `L^16` が `10^8` 規模に膨らみ FP32 桁落ち・
    `NaN` を起こすため、数値安定な前進代入（`T[r, c] = -sum_{j=c}^{r-1} L[r, j] * T[j, c]`）で 1 launch 計算する。
    M1〜M6 全世代共通（`C <= 32` は 1 SIMD group、`32 < C <= 64` は 1 threadgroup）。
    """
    global _solve_tril_simd, _solve_tril_tg
    orig_shape = tuple(int(d) for d in lmat.shape)
    if len(orig_shape) < 2 or orig_shape[-1] != orig_shape[-2]:
        raise ValueError("gdn_solve_tril: input must have shape [..., C, C]")
    c = orig_shape[-1]
    if c < 1 or c > 64:
        raise ValueError(f"gdn_solve_tril: unsupported chunk size {c} (expected 1..64)")
    if c == 1:
        return mx.ones(orig_shape, dtype=mx.float32)
    b = 1
    for d in orig_shape[:-2]:
        b *= d
    if b == 0:
        return mx.zeros(orig_shape, dtype=mx.float32)
    flat = mx.contiguous(lmat.astype(mx.float32).reshape(b, c, c))
    if c <= 32:
        if _solve_tril_simd is None:
            _solve_tril_simd = mx.fast.metal_kernel(
                name="vt_gdn_solve_tril_simd",
                input_names=["L"],
                output_names=["T"],
                source=_SOLVE_TRIL_SIMD_SRC,
            )
        out: mx.array = _solve_tril_simd(
            inputs=[flat],
            template=[("C", c)],
            grid=(b * 32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(b, c, c)],
            output_dtypes=[mx.float32],
        )[0]
    else:
        if _solve_tril_tg is None:
            _solve_tril_tg = mx.fast.metal_kernel(
                name="vt_gdn_solve_tril_tg",
                input_names=["L"],
                output_names=["T"],
                source=_SOLVE_TRIL_TG_SRC,
            )
        out = _solve_tril_tg(
            inputs=[flat],
            template=[("C", c)],
            grid=(b * c, 1, 1),
            threadgroup=(c, 1, 1),
            output_shapes=[(b, c, c)],
            output_dtypes=[mx.float32],
        )[0]
    return out.reshape(orig_shape)


def supported_prefill_recurrence(chunk: int, kd: int, vd: int, nc: int) -> bool:
    """prefill 用 1-launch chunk-32 GDN 再帰カーネルの対象か（複数 chunk の状態 DRAM 往復を省く nc>=2）。"""
    return chunk == 32 and kd == DIM and vd == DIM and nc >= 2 and mx.default_device().type == mx.DeviceType.gpu


def gdn_prefill_recurrence(
    s0: mx.array,
    a_term: mx.array,
    b_term: mx.array,
    qc: mx.array,
    kw: mx.array,
    mmat: mx.array,
    gam: mx.array,
    gam_last: mx.array,
) -> tuple[mx.array, mx.array]:
    """chunk=32・kd=vd=128 の GDN prefill チャンク再帰を 1 launch で実行し `(out[nc*32, vh, 128], s_end[vh, 128, 128])` を返す。"""
    global _prefill_recur_nw8
    nc, vh, c, kd = (int(d) for d in a_term.shape)
    if not supported_prefill_recurrence(c, kd, int(s0.shape[2]), nc):
        raise ValueError("gdn_prefill_recurrence: unsupported shape")
    if _prefill_recur_nw8 is None:
        _prefill_recur_nw8 = mx.fast.metal_kernel(
            name="vt_gdn_prefill_recur_nw8",
            input_names=["s0", "a_term", "b_term", "qc", "kw", "mmat", "gam", "gam_last", "uconsts"],
            output_names=["out", "s_end"],
            source=_PREFILL_RECUR_NW8_SRC,
            header=_PREFILL_RECUR_HEADER,
        )
    uconsts = mx.array([nc], dtype=mx.uint32)
    outs = _prefill_recur_nw8(
        inputs=[
            mx.contiguous(s0.astype(mx.float32)),
            mx.contiguous(a_term.astype(mx.float32)),
            mx.contiguous(b_term.astype(mx.float32)),
            mx.contiguous(qc.astype(mx.float32)),
            mx.contiguous(kw.astype(mx.float32)),
            mx.contiguous(mmat.astype(mx.float32)),
            mx.contiguous(gam.astype(mx.float32)),
            mx.contiguous(gam_last.astype(mx.float32)),
            uconsts,
        ],
        template=[("VH", vh)],
        grid=(256, 2, vh),
        threadgroup=(256, 1, 1),
        output_shapes=[(nc * 32, vh, DIM), (vh, DIM, DIM)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return outs[0], outs[1]


_PRE_CONSTS_CACHE: dict[float, mx.array] = {}
_EPS_CONSTS_CACHE: dict[float, mx.array] = {}


def supported_prefill_fused(n: int, chunk: int, kh: int, kd: int, vh: int, vd: int) -> bool:
    """prefill 用ゼロコピー融合 GDN パイプラインの対象条件（chunk=32・kd=vd=128・n>=16・vh%kh==0）。"""
    return (
        n >= 16
        and chunk == 32
        and kd == DIM
        and vd == DIM
        and kh >= 1
        and vh >= kh
        and vh % kh == 0
        and mx.default_device().type == mx.DeviceType.gpu
    )


def gdn_prefill_fused(
    proj: mx.array,
    conv_ctx: mx.array,
    conv_w: mx.array,
    a_proj_raw: mx.array,
    b_proj_raw: mx.array,
    z_raw: mx.array,
    a_log: mx.array,
    dt_bias: mx.array,
    norm_w: mx.array,
    s0: mx.array,
    *,
    kh: int,
    vh: int,
    eps: float,
) -> tuple[mx.array, mx.array, mx.array]:
    """chunk=32・kd=vd=128 の GDN prefill 非 GEMM 全段をゼロコピー融合実行し `(y_flat, s_end, new_ctx)` を返す。

    `qc_kh`/`kc_kh` を `KH` 本のまま保持して `kk`/`qk` を 3× 削減し、`b_term` は `KH` 軸ブロードキャスト、
    再帰カーネル内で `qc_kh*gam` と `kc_kh*w` をオンザフライ計算して BF16 出力→1-warp RMSNorm×sigmoid(z) を直結する。
    """
    global _prefill_pre, _prefill_chunk_prep, _prefill_recur_zc_bf16, _prefill_post_bf16
    n = int(proj.shape[0])
    rep = vh // kh
    nc = -(-n // 32)
    if not supported_prefill_fused(n, 32, kh, DIM, vh, DIM):
        raise ValueError("gdn_prefill_fused: unsupported shape")
    if _prefill_pre is None:
        _prefill_pre = mx.fast.metal_kernel(
            name="vt_gdn_pf_pre_zc",
            input_names=["proj", "conv_ctx", "conv_w", "a_proj", "b_proj", "a_log", "dt_bias", "consts", "uconsts"],
            output_names=["qc_kh", "kc_kh", "vc", "gc", "bc"],
            source=_PREFILL_PRE_SRC,
        )
        _prefill_chunk_prep = mx.fast.metal_kernel(
            name="vt_gdn_pf_chunk_prep",
            input_names=["gc", "bc", "kk_kh", "qk_kh"],
            output_names=["lmat", "mmat", "gam", "gam_last", "w_out"],
            source=_PREFILL_CHUNK_PREP_SRC,
        )
        _prefill_recur_zc_bf16 = mx.fast.metal_kernel(
            name="vt_gdn_pf_recur_zc_bf16",
            input_names=["s0", "a_term", "b_term", "qc_kh", "kc_kh", "w_out", "mmat", "gam", "gam_last", "uconsts"],
            output_names=["out_bf", "s_end"],
            source=_PREFILL_RECUR_ZC_BF16_SRC,
            header=_PREFILL_RECUR_HEADER,
        )
        _prefill_post_bf16 = mx.fast.metal_kernel(
            name="vt_gdn_pf_post_bf16",
            input_names=["u_bf", "z_raw", "norm_w", "consts"],
            output_names=["out"],
            source=_PREFILL_POST_BF16_SRC,
        )
    c_pre = _PRE_CONSTS_CACHE.get(eps)
    if c_pre is None:
        c_pre = mx.array([eps, DIM ** -0.5], dtype=mx.float32)
        if len(_PRE_CONSTS_CACHE) < 16:
            _PRE_CONSTS_CACHE[eps] = c_pre
    c_eps = _EPS_CONSTS_CACHE.get(eps)
    if c_eps is None:
        c_eps = mx.array([eps], dtype=mx.float32)
        if len(_EPS_CONSTS_CACHE) < 16:
            _EPS_CONSTS_CACHE[eps] = c_eps
    proj_c = mx.contiguous(proj)
    qc_kh, kc_kh, vc, gc, bc = _prefill_pre(
        inputs=[
            proj_c,
            mx.contiguous(conv_ctx),
            mx.contiguous(conv_w.astype(mx.float32)),
            mx.contiguous(a_proj_raw),
            mx.contiguous(b_proj_raw),
            mx.contiguous(a_log.astype(mx.float32)),
            mx.contiguous(dt_bias.astype(mx.float32)),
            c_pre,
            mx.array([n], dtype=mx.uint32),
        ],
        template=[("KH", kh), ("VH", vh)],
        grid=(32, 2 * kh + vh, nc * 32),
        threadgroup=(32, 1, 1),
        output_shapes=[(nc, kh, 32, DIM), (nc, kh, 32, DIM), (nc, vh, 32, DIM), (nc, vh, 32), (nc, vh, 32)],
        output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32, mx.float32],
    )
    kk_kh = mx.matmul(kc_kh, mx.swapaxes(kc_kh, -1, -2))
    qk_kh = mx.matmul(qc_kh, mx.swapaxes(kc_kh, -1, -2))
    lmat, mmat, gam, gam_last, w_out = _prefill_chunk_prep(
        inputs=[gc, bc, mx.contiguous(kk_kh), mx.contiguous(qk_kh)],
        template=[("KH", kh), ("VH", vh), ("REP", rep)],
        grid=(32, vh, nc),
        threadgroup=(32, 1, 1),
        output_shapes=[(nc, vh, 32, 32), (nc, vh, 32, 32), (nc, vh, 32), (nc, vh), (nc, vh, 32)],
        output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32, mx.float32],
    )
    tinv = gdn_solve_tril(lmat)
    a_term = mx.matmul(tinv * bc[:, :, None, :], vc)
    tinv_bg = (tinv * (bc * gam)[:, :, None, :]).reshape(nc, kh, rep, 32, 32)
    b_term = mx.matmul(tinv_bg, kc_kh[:, :, None, :, :]).reshape(nc, vh, 32, DIM)
    out_bf, s_end = _prefill_recur_zc_bf16(
        inputs=[
            mx.contiguous(s0.astype(mx.float32)),
            mx.contiguous(a_term.astype(mx.float32)),
            mx.contiguous(b_term.astype(mx.float32)),
            qc_kh,
            kc_kh,
            w_out,
            mmat,
            gam,
            gam_last,
            mx.array([nc], dtype=mx.uint32),
        ],
        template=[("KH", kh), ("VH", vh), ("REP", rep)],
        grid=(256, 2, vh),
        threadgroup=(256, 1, 1),
        output_shapes=[(nc * 32, vh, DIM), (vh, DIM, DIM)],
        output_dtypes=[mx.bfloat16, mx.float32],
    )
    y_flat: mx.array = _prefill_post_bf16(
        inputs=[
            mx.contiguous(out_bf[:n]),
            mx.contiguous(z_raw),
            mx.contiguous(norm_w.astype(mx.float32)),
            c_eps,
        ],
        template=[("VH", vh)],
        grid=(32, vh, n),
        threadgroup=(32, 1, 1),
        output_shapes=[(n, vh * DIM)],
        output_dtypes=[mx.bfloat16],
    )[0]
    new_ctx = mx.contiguous(proj_c[n - 3:].T)
    return y_flat, s_end, new_ctx


__all__ = [
    "MAX_ROWS",
    "gdn_advance_state",
    "gdn_fused",
    "gdn_fused_capture",
    "gdn_prefill_fused",
    "gdn_prefill_recurrence",
    "gdn_solve_tril",
    "supported",
    "supported_prefill_fused",
    "supported_prefill_recurrence",
]
