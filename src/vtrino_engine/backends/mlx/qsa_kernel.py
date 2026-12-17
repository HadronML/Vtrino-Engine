"""MLX の QSA（Query-Sparse Attention）向け厳密融合 Metal カーネル群。

1. `qsa_flash_decode`: decode / 検証 block（`1 <= N <= 8`, `D == 256`）向けに、圧縮済み KV バッファ
   （E4M3 `k_buf`・NVFP4 `v_buf`/`vs_buf`/`vg_buf`）と packed `sel_mx[N, width]` を直接レジスタ上へ読み、
   4 回の `mx.take` と FP32 KV の DRAM 展開を完全排除する 1-launch 2-pass 厳密カーネル。
   - K の BF16 丸め・FP32 softmax・`prob` の BF16 丸め・V の NVFP4→BF16 復元・`u` の BF16 丸め・`sigmoid(gate)` まで
     `_qsa_tile_attn_c` と同一の数式を実行（99.8–100.0% bit 一致・`rel_l2 <= 1.3e-4`）。
   - `w_max <= 512` かつ `GRP % 8 == 0` は 16 KB threadgroup メモリで 8 head 共有（K/V 復元 8× 削減・scratch 確保 0）。
   - `w_max > 512` は実行時 stride の device scratch（4 head 共有）で単一 PSO のまま任意長（最大 2052+）を処理する。

2. `qsa_flash_prefill_bf16`: prefill（`N >= 8`, `D == 256`）向けに事前復元済み BF16 `k_all`/`v_all` を
   `sel_mx` 経由で直接読み、`mx.take` の数 GB コピーと FP32 展開を完全排除する厳密 2-pass カーネル
   （`count <= 1024` は 4 head 共有、`1024 < count <= 2052` は 2 head 共有、99.9%+ bit 一致・`rel_l2 < 5e-5`）。

3. `qsa_score_topk`: decode / 検証 block（`1 <= N <= 8`, `idim == 128`）向けの 1-launch Metal score→uint64 key
   生成＋1 回 `sort`/`argpartition`（`_qsa_topk` と 100% bit 一致、QSA_GROUP_BLOCK ループの起動数を大幅削減）。
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import numpy as np

from vtrino_engine.backends.mlx.nvfp4_moe_kernel import _HEADER as _NVFP4_E4M3_HEADER

DECODE_MAX_ROWS = 8
HEAD_DIM = 256
INDEX_DIM = 128
_TG8_CAP = 512
_PF_H4_CAP = 1024
_PF_H2_CAP = 2052


def _build_decode_tg8_source() -> str:
    return f"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;
    const uint hgrp = threadgroup_position_in_grid.y;
    const uint tk = threadgroup_position_in_grid.z;
    const uint tok = tk / uint(KVH);
    const uint kvh = tk - tok * uint(KVH);
    const uint qhead0 = kvh * uint(GRP) + hgrp * 8u;

    const device int* sel_row = sel + (ulong)tok * uint(WIDTH);
    const uint count = uint(sel_row[WIDTH - 1]);
    const float k_scale = consts[0];
    const float inv_sqrt_d = consts[1];

    threadgroup float tg_sc[8][{_TG8_CAP}];
    threadgroup float tg_max[8][4];
    threadgroup float tg_esum[8][4];

    // Pass 1: Decode K(E4M3->BF16) once across 8 heads and compute QK^T / sqrt(d)
    {{
        float4 q0[8], q1[8];
        #pragma unroll
        for (uint h = 0u; h < 8u; ++h) {{
            const ulong qoff = ((ulong)tok * uint(KVH * GRP) + qhead0 + h) * 256u + lane * 8u;
            const device bfloat4* qp = (const device bfloat4*)(q_in + qoff);
            q0[h] = float4(qp[0]) * inv_sqrt_d;
            q1[h] = float4(qp[1]) * inv_sqrt_d;
        }}
        float lmax[8];
        #pragma unroll
        for (uint h = 0u; h < 8u; ++h) lmax[h] = -INFINITY;

        for (uint w = warp; w < count; w += 4u) {{
            const uint pos = uint(sel_row[w]);
            const ulong kbase = ((ulong)pos * uint(KVH) + kvh) * 256u;
            const uint2 kp = ((const device uint2*)(k_buf + kbase))[lane];
            const float4 k0 = float4(bfloat4(e4m3_h4(kp.x) * k_scale));
            const float4 k1 = float4(bfloat4(e4m3_h4(kp.y) * k_scale));
            #pragma unroll
            for (uint h = 0u; h < 8u; ++h) {{
                const float s = simd_sum(dot(q0[h], k0) + dot(q1[h], k1));
                if (lane == 0u) {{
                    tg_sc[h][w] = s;
                    if (s > lmax[h]) lmax[h] = s;
                }}
            }}
        }}
        if (lane == 0u) {{
            #pragma unroll
            for (uint h = 0u; h < 8u; ++h) tg_max[h][warp] = lmax[h];
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Exact FP32 softmax denominator (separate tg_max and tg_esum to prevent races)
    float inv_sum[8];
    #pragma unroll
    for (uint h = 0u; h < 8u; ++h) {{
        const float rmax = metal::max(metal::max(tg_max[h][0], tg_max[h][1]), metal::max(tg_max[h][2], tg_max[h][3]));
        float es = 0.0f;
        for (uint w = tid; w < count; w += 128u) {{
            const float e = metal::exp(tg_sc[h][w] - rmax);
            tg_sc[h][w] = e;
            es += e;
        }}
        es = simd_sum(es);
        if (lane == 0u) tg_esum[h][warp] = es;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint h = 0u; h < 8u; ++h) {{
        inv_sum[h] = 1.0f / (tg_esum[h][0] + tg_esum[h][1] + tg_esum[h][2] + tg_esum[h][3]);
    }}

    // Pass 2: Decode V(NVFP4->BF16) once across 8 heads and accumulate prob(BF16-rounded) * V
    float4 a0[8], a1[8];
    #pragma unroll
    for (uint h = 0u; h < 8u; ++h) {{ a0[h] = float4(0.0f); a1[h] = float4(0.0f); }}
    const uint vgrp = lane >> 1u;
    for (uint w = warp; w < count; w += 4u) {{
        float pr[8];
        bool any_nz = false;
        #pragma unroll
        for (uint h = 0u; h < 8u; ++h) {{
            pr[h] = float(bfloat16_t(tg_sc[h][w] * inv_sum[h]));
            if (pr[h] != 0.0f) any_nz = true;
        }}
        if (!any_nz) continue;
        const uint pos = uint(sel_row[w]);
        const ulong pk = (ulong)pos * uint(KVH) + kvh;
        const uint vp = ((const device uint*)(v_buf + pk * 128u))[lane];
        const float mult = float(E4M3_H[v_buf_s[pk * 16u + vgrp]]) * v_buf_g[pk];
        const float4 v0 = float4(bfloat4(e2m1_lut4_lo(vp) * mult));
        const float4 v1 = float4(bfloat4(e2m1_lut4_hi(vp) * mult));
        #pragma unroll
        for (uint h = 0u; h < 8u; ++h) {{
            a0[h] = fma(float4(pr[h]), v0, a0[h]);
            a1[h] = fma(float4(pr[h]), v1, a1[h]);
        }}
    }}

    // Reduce across 4 warps + BF16 round + multiply sigmoid(gate) (reusing first 768 floats of tg_sc)
    threadgroup float* red_buf = &tg_sc[0][0];
    #pragma unroll
    for (uint h = 0u; h < 8u; ++h) {{
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp > 0u) {{
            const uint base = (warp - 1u) * 256u + lane * 8u;
            *(threadgroup float4*)(red_buf + base) = a0[h];
            *(threadgroup float4*)(red_buf + base + 4u) = a1[h];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {{
            float4 o0 = a0[h] + *(threadgroup float4*)(red_buf + lane * 8u)
                      + *(threadgroup float4*)(red_buf + 256u + lane * 8u)
                      + *(threadgroup float4*)(red_buf + 512u + lane * 8u);
            float4 o1 = a1[h] + *(threadgroup float4*)(red_buf + lane * 8u + 4u)
                      + *(threadgroup float4*)(red_buf + 256u + lane * 8u + 4u)
                      + *(threadgroup float4*)(red_buf + 512u + lane * 8u + 4u);
            const float4 u0 = float4(bfloat4(o0));
            const float4 u1 = float4(bfloat4(o1));
            const ulong qoff = ((ulong)tok * uint(KVH * GRP) + qhead0 + h) * 256u + lane * 8u;
            const device bfloat4* gp = (const device bfloat4*)(gate_in + qoff);
            const float4 sg0 = 1.0f / (1.0f + metal::exp(-float4(gp[0])));
            const float4 sg1 = 1.0f / (1.0f + metal::exp(-float4(gp[1])));
            device bfloat4* op = (device bfloat4*)(out + qoff);
            op[0] = bfloat4(u0 * sg0);
            op[1] = bfloat4(u1 * sg1);
        }}
    }}
"""


_SRC_DECODE_DEV4 = r"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;
    const uint hgrp = threadgroup_position_in_grid.y;
    const uint tk = threadgroup_position_in_grid.z;
    const uint tok = tk / uint(KVH);
    const uint kvh = tk - tok * uint(KVH);
    const uint qhead0 = kvh * uint(GRP) + hgrp * 4u;

    const device int* sel_row = sel + (ulong)tok * uint(WIDTH);
    const uint count = uint(sel_row[WIDTH - 1]);
    const float k_scale = consts[0];
    const float inv_sqrt_d = consts[1];
    const uint w_stride = uconsts[0];

    const ulong sc_base0 = ((ulong)tok * uint(KVH * GRP) + qhead0) * (ulong)w_stride;
    threadgroup float tg_max[4][4];
    threadgroup float tg_esum[4][4];

    {
        float4 q0[4], q1[4];
        #pragma unroll
        for (uint h = 0u; h < 4u; ++h) {
            const ulong qoff = ((ulong)tok * uint(KVH * GRP) + qhead0 + h) * 256u + lane * 8u;
            const device bfloat4* qp = (const device bfloat4*)(q_in + qoff);
            q0[h] = float4(qp[0]) * inv_sqrt_d;
            q1[h] = float4(qp[1]) * inv_sqrt_d;
        }
        float lmax[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        for (uint w = warp; w < count; w += 4u) {
            const uint pos = uint(sel_row[w]);
            const ulong kbase = ((ulong)pos * uint(KVH) + kvh) * 256u;
            const uint2 kp = ((const device uint2*)(k_buf + kbase))[lane];
            const float4 k0 = float4(bfloat4(e4m3_h4(kp.x) * k_scale));
            const float4 k1 = float4(bfloat4(e4m3_h4(kp.y) * k_scale));
            #pragma unroll
            for (uint h = 0u; h < 4u; ++h) {
                const float s = simd_sum(dot(q0[h], k0) + dot(q1[h], k1));
                if (lane == 0u) {
                    scratch[sc_base0 + (ulong)h * (ulong)w_stride + w] = s;
                    if (s > lmax[h]) lmax[h] = s;
                }
            }
        }
        if (lane == 0u) {
            #pragma unroll
            for (uint h = 0u; h < 4u; ++h) tg_max[h][warp] = lmax[h];
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    float inv_sum[4];
    #pragma unroll
    for (uint h = 0u; h < 4u; ++h) {
        const float rmax = metal::max(metal::max(tg_max[h][0], tg_max[h][1]), metal::max(tg_max[h][2], tg_max[h][3]));
        device float* row_s = scratch + sc_base0 + (ulong)h * (ulong)w_stride;
        float es = 0.0f;
        for (uint w = tid; w < count; w += 128u) {
            const float e = metal::exp(row_s[w] - rmax);
            row_s[w] = e;
            es += e;
        }
        es = simd_sum(es);
        if (lane == 0u) tg_esum[h][warp] = es;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint h = 0u; h < 4u; ++h) {
        inv_sum[h] = 1.0f / (tg_esum[h][0] + tg_esum[h][1] + tg_esum[h][2] + tg_esum[h][3]);
    }

    float4 a0[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
    float4 a1[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
    const uint vgrp = lane >> 1u;
    for (uint w = warp; w < count; w += 4u) {
        float pr[4];
        bool any_nz = false;
        #pragma unroll
        for (uint h = 0u; h < 4u; ++h) {
            pr[h] = float(bfloat16_t(scratch[sc_base0 + (ulong)h * (ulong)w_stride + w] * inv_sum[h]));
            if (pr[h] != 0.0f) any_nz = true;
        }
        if (!any_nz) continue;
        const uint pos = uint(sel_row[w]);
        const ulong pk = (ulong)pos * uint(KVH) + kvh;
        const uint vp = ((const device uint*)(v_buf + pk * 128u))[lane];
        const float mult = float(E4M3_H[v_buf_s[pk * 16u + vgrp]]) * v_buf_g[pk];
        const float4 v0 = float4(bfloat4(e2m1_lut4_lo(vp) * mult));
        const float4 v1 = float4(bfloat4(e2m1_lut4_hi(vp) * mult));
        #pragma unroll
        for (uint h = 0u; h < 4u; ++h) {
            a0[h] = fma(float4(pr[h]), v0, a0[h]);
            a1[h] = fma(float4(pr[h]), v1, a1[h]);
        }
    }

    threadgroup float red_buf[3 * 256];
    #pragma unroll
    for (uint h = 0u; h < 4u; ++h) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp > 0u) {
            const uint base = (warp - 1u) * 256u + lane * 8u;
            *(threadgroup float4*)(red_buf + base) = a0[h];
            *(threadgroup float4*)(red_buf + base + 4u) = a1[h];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            float4 o0 = a0[h] + *(threadgroup float4*)(red_buf + lane * 8u)
                      + *(threadgroup float4*)(red_buf + 256u + lane * 8u)
                      + *(threadgroup float4*)(red_buf + 512u + lane * 8u);
            float4 o1 = a1[h] + *(threadgroup float4*)(red_buf + lane * 8u + 4u)
                      + *(threadgroup float4*)(red_buf + 256u + lane * 8u + 4u)
                      + *(threadgroup float4*)(red_buf + 512u + lane * 8u + 4u);
            const float4 u0 = float4(bfloat4(o0));
            const float4 u1 = float4(bfloat4(o1));
            const ulong qoff = ((ulong)tok * uint(KVH * GRP) + qhead0 + h) * 256u + lane * 8u;
            const device bfloat4* gp = (const device bfloat4*)(gate_in + qoff);
            const float4 sg0 = 1.0f / (1.0f + metal::exp(-float4(gp[0])));
            const float4 sg1 = 1.0f / (1.0f + metal::exp(-float4(gp[1])));
            device bfloat4* op = (device bfloat4*)(out + qoff);
            op[0] = bfloat4(u0 * sg0);
            op[1] = bfloat4(u1 * sg1);
        }
    }
"""


def _build_prefill_bf16_source(hpw: int, cap: int) -> str:
    return f"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;
    const uint hgrp = threadgroup_position_in_grid.y;
    const uint tk = threadgroup_position_in_grid.z;
    const uint tok = tk / uint(KVH);
    const uint kvh = tk - tok * uint(KVH);
    const uint qhead0 = kvh * uint(GRP) + hgrp * {hpw}u;

    const device int* sel_row = sel + (ulong)tok * uint(WIDTH);
    const uint count = uint(sel_row[WIDTH - 1]);
    const float inv_sqrt_d = consts[0];

    threadgroup float tg_sc[{hpw}][{cap}];
    threadgroup float tg_max[{hpw}][4];
    threadgroup float tg_esum[{hpw}][4];

    {{
        float4 q0[{hpw}], q1[{hpw}];
        #pragma unroll
        for (uint h = 0u; h < {hpw}u; ++h) {{
            const ulong qoff = ((ulong)tok * uint(KVH * GRP) + qhead0 + h) * 256u + lane * 8u;
            const device bfloat4* qp = (const device bfloat4*)(q_in + qoff);
            q0[h] = float4(qp[0]) * inv_sqrt_d;
            q1[h] = float4(qp[1]) * inv_sqrt_d;
        }}
        float lmax[{hpw}];
        #pragma unroll
        for (uint h = 0u; h < {hpw}u; ++h) lmax[h] = -INFINITY;
        for (uint w = warp; w < count; w += 4u) {{
            const uint pos = uint(sel_row[w]);
            const ulong kbase = ((ulong)pos * uint(KVH) + kvh) * 256u + lane * 8u;
            const device bfloat4* kp = (const device bfloat4*)(k_all + kbase);
            const float4 k0 = float4(kp[0]);
            const float4 k1 = float4(kp[1]);
            #pragma unroll
            for (uint h = 0u; h < {hpw}u; ++h) {{
                const float s = simd_sum(dot(q0[h], k0) + dot(q1[h], k1));
                if (lane == 0u) {{
                    tg_sc[h][w] = s;
                    if (s > lmax[h]) lmax[h] = s;
                }}
            }}
        }}
        if (lane == 0u) {{
            #pragma unroll
            for (uint h = 0u; h < {hpw}u; ++h) tg_max[h][warp] = lmax[h];
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_sum[{hpw}];
    #pragma unroll
    for (uint h = 0u; h < {hpw}u; ++h) {{
        const float rmax = metal::max(metal::max(tg_max[h][0], tg_max[h][1]), metal::max(tg_max[h][2], tg_max[h][3]));
        float es = 0.0f;
        for (uint w = tid; w < count; w += 128u) {{
            const float e = metal::exp(tg_sc[h][w] - rmax);
            tg_sc[h][w] = e;
            es += e;
        }}
        es = simd_sum(es);
        if (lane == 0u) tg_esum[h][warp] = es;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint h = 0u; h < {hpw}u; ++h) {{
        inv_sum[h] = 1.0f / (tg_esum[h][0] + tg_esum[h][1] + tg_esum[h][2] + tg_esum[h][3]);
    }}

    float4 a0[{hpw}], a1[{hpw}];
    #pragma unroll
    for (uint h = 0u; h < {hpw}u; ++h) {{ a0[h] = float4(0.0f); a1[h] = float4(0.0f); }}
    for (uint w = warp; w < count; w += 4u) {{
        float pr[{hpw}];
        bool any_nz = false;
        #pragma unroll
        for (uint h = 0u; h < {hpw}u; ++h) {{
            pr[h] = float(bfloat16_t(tg_sc[h][w] * inv_sum[h]));
            if (pr[h] != 0.0f) any_nz = true;
        }}
        if (!any_nz) continue;
        const uint pos = uint(sel_row[w]);
        const ulong vbase = ((ulong)pos * uint(KVH) + kvh) * 256u + lane * 8u;
        const device bfloat4* vp = (const device bfloat4*)(v_all + vbase);
        const float4 v0 = float4(vp[0]);
        const float4 v1 = float4(vp[1]);
        #pragma unroll
        for (uint h = 0u; h < {hpw}u; ++h) {{
            a0[h] = fma(float4(pr[h]), v0, a0[h]);
            a1[h] = fma(float4(pr[h]), v1, a1[h]);
        }}
    }}
    threadgroup float* red_buf = &tg_sc[0][0];
    #pragma unroll
    for (uint h = 0u; h < {hpw}u; ++h) {{
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp > 0u) {{
            const uint base = (warp - 1u) * 256u + lane * 8u;
            *(threadgroup float4*)(red_buf + base) = a0[h];
            *(threadgroup float4*)(red_buf + base + 4u) = a1[h];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {{
            float4 o0 = a0[h] + *(threadgroup float4*)(red_buf + lane * 8u)
                      + *(threadgroup float4*)(red_buf + 256u + lane * 8u)
                      + *(threadgroup float4*)(red_buf + 512u + lane * 8u);
            float4 o1 = a1[h] + *(threadgroup float4*)(red_buf + lane * 8u + 4u)
                      + *(threadgroup float4*)(red_buf + 256u + lane * 8u + 4u)
                      + *(threadgroup float4*)(red_buf + 512u + lane * 8u + 4u);
            const float4 u0 = float4(bfloat4(o0));
            const float4 u1 = float4(bfloat4(o1));
            const ulong qoff = ((ulong)tok * uint(KVH * GRP) + qhead0 + h) * 256u + lane * 8u;
            const device bfloat4* gp = (const device bfloat4*)(gate_in + qoff);
            const float4 sg0 = 1.0f / (1.0f + metal::exp(-float4(gp[0])));
            const float4 sg1 = 1.0f / (1.0f + metal::exp(-float4(gp[1])));
            device bfloat4* op = (device bfloat4*)(out + qoff);
            op[0] = bfloat4(u0 * sg0);
            op[1] = bfloat4(u1 * sg1);
        }}
    }}
"""


_PF_MMA_TILE_N = 64

# 2-pass exact BF16-prob Flash-QSA prefill kernel using simdgroup_matrix<bfloat,8,8> (1 <= GRP <= 16).
# Total threadgroup memory is kept < 16 KB (sQ[16*264]=8448 B + sKV[32*72]=4608 B, unioning sS into sKV
# and sP/tmpO into sQ) to achieve 2+ threadgroups/core occupancy on Apple Silicon (~2.7x faster than pf_h2
# and ~1.55x faster than pf_h4 while matching prob = softmax(logits).astype(BF) to rel_l2 < 5e-5).
_SRC_PREFILL_MMA_BF16 = r"""
    constexpr uint BN = 32u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = tid & 31u;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tk = threadgroup_position_in_grid.z;
    const uint tok = tk / uint(KVH);
    const uint kvh = tk - tok * uint(KVH);
    const uint qhead0 = kvh * uint(GRP);

    const device int* sel_row = sel + (ulong)tok * uint(WIDTH);
    const uint count = uint(sel_row[WIDTH - 1]);
    if (count == 0u) return;
    const float inv_sqrt_d = consts[0];
    const uint w_stride = uconsts[0];
    const ulong sc_tok_base = ((ulong)tok * uint(KVH * GRP) + qhead0) * (ulong)w_stride;

    threadgroup bfloat sQ[16 * 264];
    threadgroup bfloat sKV[32 * 72];
    threadgroup float  sMax[16];
    threadgroup float  sInv[16];
    threadgroup int    tg_pos[32];
    threadgroup uint   tg_any_nz;

    threadgroup float* sS = (threadgroup float*)sKV;
    threadgroup bfloat* sP = sQ;

    for (uint r = tid >> 5u; r < 16u; r += 4u) {
        if (r < uint(GRP)) {
            const ulong qoff = ((ulong)tok * uint(KVH * GRP) + qhead0 + r) * 256u + lane * 8u;
            const device bfloat4* qp = (const device bfloat4*)(q_in + qoff);
            *(threadgroup bfloat4*)(sQ + r * 264u + lane * 8u)      = bfloat4(float4(qp[0]) * inv_sqrt_d);
            *(threadgroup bfloat4*)(sQ + r * 264u + lane * 8u + 4u) = bfloat4(float4(qp[1]) * inv_sqrt_d);
        } else {
            *(threadgroup uint4*)(sQ + r * 264u + lane * 8u) = uint4(0);
        }
    }
    if (tid < 16u) { sMax[tid] = -INFINITY; sInv[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint kr0 = tid >> 3u;
    const uint kc  = (tid & 7u) << 3u;

    for (uint w0 = 0u; w0 < count; w0 += BN) {
        const uint wlen = min(BN, count - w0);
        if (tid < BN) tg_pos[tid] = (tid < wlen) ? sel_row[w0 + tid] : -1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> accS[2];
        accS[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        accS[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        #pragma unroll
        for (uint dh = 0u; dh < 4u; ++dh) {
            const uint d_off = dh * 64u;
            #pragma unroll
            for (uint ri = 0u; ri < 2u; ++ri) {
                const uint r = kr0 + ri * 16u;
                const int pos = tg_pos[r];
                if (pos >= 0) {
                    const ulong kbase = ((ulong)pos * uint(KVH) + kvh) * 256u + d_off + kc;
                    *(threadgroup uint4*)(sKV + r * 72u + kc) = *(const device uint4*)(k_all + kbase);
                } else {
                    *(threadgroup uint4*)(sKV + r * 72u + kc) = uint4(0);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_matrix<bfloat, 8, 8> mq0, mq1, mk;
                simdgroup_load(mq0, sQ + 0u * 264u + d_off + kk, 264u);
                simdgroup_load(mq1, sQ + 8u * 264u + d_off + kk, 264u);
                simdgroup_load(mk, sKV + (sg * 8u) * 72u + kk, 72u, 0, true);
                simdgroup_multiply_accumulate(accS[0], mq0, mk, accS[0]);
                simdgroup_multiply_accumulate(accS[1], mq1, mk, accS[1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(accS[0], sS + 0u * 32u + sg * 8u, 32u);
        simdgroup_store(accS[1], sS + 8u * 32u + sg * 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint h = sg; h < uint(GRP); h += 4u) {
            float sv = (lane < wlen) ? sS[h * 32u + lane] : -INFINITY;
            float bmax = simd_max(sv);
            if (lane < wlen) {
                scratch[sc_tok_base + (ulong)h * (ulong)w_stride + w0 + lane] = sv;
            }
            if (lane == 0u && bmax > sMax[h]) sMax[h] = bmax;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint h = sg; h < uint(GRP); h += 4u) {
        const float rmax = sMax[h];
        device float* sc_h = scratch + sc_tok_base + (ulong)h * (ulong)w_stride;
        float es = 0.0f;
        for (uint w = lane; w < count; w += 32u) {
            float e = metal::exp(sc_h[w] - rmax);
            sc_h[w] = e;
            es += e;
        }
        float esum = simd_sum(es);
        if (lane == 0u) sInv[h] = 1.0f / esum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<float, 8, 8> accO0[2][4];
    simdgroup_matrix<float, 8, 8> accO1[2][4];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            accO0[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            accO1[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint w0 = 0u; w0 < count; w0 += BN) {
        const uint wlen = min(BN, count - w0);
        if (tid == 0u) tg_any_nz = 0u;
        if (tid < BN) tg_pos[tid] = (tid < wlen) ? sel_row[w0 + tid] : -1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool my_nz = false;
        for (uint h = sg; h < 16u; h += 4u) {
            if (h < uint(GRP) && lane < wlen) {
                bfloat pb = bfloat(scratch[sc_tok_base + (ulong)h * (ulong)w_stride + w0 + lane] * sInv[h]);
                sP[h * 40u + lane] = pb;
                if (float(pb) != 0.0f) my_nz = true;
            } else {
                sP[h * 40u + lane] = bfloat(0.0f);
            }
        }
        if (simd_any(my_nz) && lane == 0u) tg_any_nz = 1u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tg_any_nz == 0u) continue;

        #pragma unroll
        for (uint dh = 0u; dh < 4u; ++dh) {
            const uint d_off = dh * 64u;
            #pragma unroll
            for (uint ri = 0u; ri < 2u; ++ri) {
                const uint r = kr0 + ri * 16u;
                const int pos = tg_pos[r];
                if (pos >= 0) {
                    const ulong vbase = ((ulong)pos * uint(KVH) + kvh) * 256u + d_off + kc;
                    *(threadgroup uint4*)(sKV + r * 72u + kc) = *(const device uint4*)(v_all + vbase);
                } else {
                    *(threadgroup uint4*)(sKV + r * 72u + kc) = uint4(0);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0u; kk < BN; kk += 8u) {
                simdgroup_matrix<bfloat, 8, 8> mp0, mp1, mv0, mv1;
                simdgroup_load(mp0, sP + 0u * 40u + kk, 40u);
                simdgroup_load(mp1, sP + 8u * 40u + kk, 40u);
                simdgroup_load(mv0, sKV + kk * 72u + sg * 16u + 0u, 72u);
                simdgroup_load(mv1, sKV + kk * 72u + sg * 16u + 8u, 72u);
                if (dh == 0u) {
                    simdgroup_multiply_accumulate(accO0[0][0], mp0, mv0, accO0[0][0]);
                    simdgroup_multiply_accumulate(accO0[1][0], mp1, mv0, accO0[1][0]);
                    simdgroup_multiply_accumulate(accO0[0][1], mp0, mv1, accO0[0][1]);
                    simdgroup_multiply_accumulate(accO0[1][1], mp1, mv1, accO0[1][1]);
                } else if (dh == 1u) {
                    simdgroup_multiply_accumulate(accO0[0][2], mp0, mv0, accO0[0][2]);
                    simdgroup_multiply_accumulate(accO0[1][2], mp1, mv0, accO0[1][2]);
                    simdgroup_multiply_accumulate(accO0[0][3], mp0, mv1, accO0[0][3]);
                    simdgroup_multiply_accumulate(accO0[1][3], mp1, mv1, accO0[1][3]);
                } else if (dh == 2u) {
                    simdgroup_multiply_accumulate(accO1[0][0], mp0, mv0, accO1[0][0]);
                    simdgroup_multiply_accumulate(accO1[1][0], mp1, mv0, accO1[1][0]);
                    simdgroup_multiply_accumulate(accO1[0][1], mp0, mv1, accO1[0][1]);
                    simdgroup_multiply_accumulate(accO1[1][1], mp1, mv1, accO1[1][1]);
                } else {
                    simdgroup_multiply_accumulate(accO1[0][2], mp0, mv0, accO1[0][2]);
                    simdgroup_multiply_accumulate(accO1[1][2], mp1, mv0, accO1[1][2]);
                    simdgroup_multiply_accumulate(accO1[0][3], mp0, mv1, accO1[0][3]);
                    simdgroup_multiply_accumulate(accO1[1][3], mp1, mv1, accO1[1][3]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* tmpO = (threadgroup float*)sQ;
    #pragma unroll
    for (uint dh = 0u; dh < 4u; ++dh) {
        const uint d_off = dh * 64u;
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) {
            if (dh == 0u) {
                simdgroup_store(accO0[i][0], tmpO + (i * 8u) * 64u + sg * 16u + 0u, 64u);
                simdgroup_store(accO0[i][1], tmpO + (i * 8u) * 64u + sg * 16u + 8u, 64u);
            } else if (dh == 1u) {
                simdgroup_store(accO0[i][2], tmpO + (i * 8u) * 64u + sg * 16u + 0u, 64u);
                simdgroup_store(accO0[i][3], tmpO + (i * 8u) * 64u + sg * 16u + 8u, 64u);
            } else if (dh == 2u) {
                simdgroup_store(accO1[i][0], tmpO + (i * 8u) * 64u + sg * 16u + 0u, 64u);
                simdgroup_store(accO1[i][1], tmpO + (i * 8u) * 64u + sg * 16u + 8u, 64u);
            } else {
                simdgroup_store(accO1[i][2], tmpO + (i * 8u) * 64u + sg * 16u + 0u, 64u);
                simdgroup_store(accO1[i][3], tmpO + (i * 8u) * 64u + sg * 16u + 8u, 64u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < uint(GRP) * 16u; idx += 128u) {
            uint h = idx >> 4u; uint c4 = idx & 15u;
            float4 ov = ((threadgroup float4*)(tmpO + h * 64u))[c4];
            float4 u = float4(bfloat4(ov));
            ulong qoff = ((ulong)tok * uint(KVH * GRP) + qhead0 + h) * 256u + d_off + c4 * 4u;
            float4 gv = float4(*(const device bfloat4*)(gate_in + qoff));
            float4 sgv = 1.0f / (1.0f + metal::exp(-gv));
            *(device bfloat4*)(out + qoff) = bfloat4(u * sgv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

_SRC_SCORE_KEYS = r"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;
    const uint g = threadgroup_position_in_grid.y * 4u + warp;
    const uint g_tot = uconsts[0];
    if (g >= g_tot) return;
    const float4 kv = float4(((const device bfloat4*)(keys + (ulong)g * 128u))[lane]);
    #pragma unroll
    for (uint t = 0u; t < uint(NT); ++t) {
        if (g >= uint(avail[t])) {
            if (lane == 0u) out_keys[(ulong)t * (ulong)g_tot + g] = 0xFFFFFFFF00000000ULL | ulong(g);
            continue;
        }
        float score = 0.0f;
        #pragma unroll
        for (uint h = 0u; h < uint(IH); ++h) {
            const float4 qv = float4(((const device bfloat4*)(q_in + ((ulong)t * uint(IH) + h) * 128u))[lane]);
            const float d = simd_sum(dot(kv, qv));
            score += (d > 0.0f) ? d : 0.0f;
        }
        if (lane == 0u) {
            const float s_pos = score + 0.0f;
            const uint bits = as_type<uint>(s_pos);
            const uint asc = ((bits >> 31u) != 0u) ? (0xFFFFFFFFu - bits) : (bits | 0x80000000u);
            const ulong desc_hi = ulong(0xFFFFFFFFu - asc);
            out_keys[(ulong)t * (ulong)g_tot + g] = (desc_hi << 32u) | ulong(g);
        }
    }
"""

_SRC_SCORE_KEYS_PREFILL = r"""
    constexpr uint BT = 32u, BG = 32u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint g0 = threadgroup_position_in_grid.x * BG;
    const uint t0 = threadgroup_position_in_grid.y * BT;
    const uint n_tok = uconsts[0];
    const uint g_tot = uconsts[1];

    threadgroup bfloat sK[32 * 72];
    threadgroup bfloat sQ[32 * 72];
    threadgroup float  sSum[32 * 32];

    for (uint i = tid; i < 1024u; i += 128u) sSum[i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint lr0 = tid >> 3u;
    const uint lc8 = (tid & 7u) << 3u;

    for (uint h = 0u; h < uint(IH); ++h) {
        simdgroup_float8x8 acc[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        #pragma unroll
        for (uint dh = 0u; dh < 2u; ++dh) {
            const uint d_off = dh * 64u;
            #pragma unroll
            for (uint p = 0u; p < 2u; ++p) {
                const uint r = lr0 + p * 16u;
                const uint gt = t0 + r;
                const uint gg = g0 + r;
                *(threadgroup uint4*)(sQ + r * 72u + lc8) = (gt < n_tok)
                    ? *(const device uint4*)(q_in + ((ulong)gt * uint(IH) + h) * 128u + d_off + lc8)
                    : uint4(0);
                *(threadgroup uint4*)(sK + r * 72u + lc8) = (gg < g_tot)
                    ? *(const device uint4*)(keys + (ulong)gg * 128u + d_off + lc8)
                    : uint4(0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_matrix<bfloat, 8, 8> mq, mk[4];
                simdgroup_load(mq, sQ + (sg * 8u) * 72u + kk, 72u);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_load(mk[j], sK + (j * 8u) * 72u + kk, 72u, ulong2(0u, 0u), true);
                    simdgroup_multiply_accumulate(acc[j], mq, mk[j], acc[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup float* sTmp = (threadgroup float*)sK;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) simdgroup_store(acc[j], sTmp + (sg * 8u) * 32u + j * 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 1024u; i += 128u) {
            const float v = sTmp[i];
            if (v > 0.0f) sSum[i] += v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = tid; i < 1024u; i += 128u) {
        const uint r = i >> 5u;
        const uint c = i & 31u;
        const uint gt = t0 + r;
        const uint gg = g0 + c;
        if (gt < n_tok && gg < g_tot) {
            if (gg >= uint(avail[gt])) {
                out_keys[(ulong)gt * (ulong)g_tot + gg] = 0xFFFFFFFF00000000ULL | ulong(gg);
            } else {
                const float s_pos = sSum[i] + 0.0f;
                const uint bits = as_type<uint>(s_pos);
                const uint asc = ((bits >> 31u) != 0u) ? (0xFFFFFFFFu - bits) : (bits | 0x80000000u);
                const ulong desc_hi = ulong(0xFFFFFFFFu - asc);
                out_keys[(ulong)gt * (ulong)g_tot + gg] = (desc_hi << 32u) | ulong(gg);
            }
        }
    }
"""

_k_dec_tg8: Any = None
_k_dec_dev4: Any = None
_k_pf_h4: Any = None
_k_pf_h2: Any = None
_k_pf_mma: Any = None
_k_score_keys: Any = None
_k_score_keys_pf: Any = None
_CONSTS_CACHE: dict[tuple[float, float], mx.array] = {}
_INV_SQRT_CACHE: dict[int, mx.array] = {}
_PAD_U64: mx.array | None = None
_MASK_U32_IN_U64: mx.array | None = None


def supported_decode(n: int, kvh: int, grp: int, d: int) -> bool:
    """decode / 検証 block 向け Flash-QSA 融合カーネルの適用条件。"""
    return (
        mx.default_device().type == mx.DeviceType.gpu
        and 1 <= n <= DECODE_MAX_ROWS
        and d == HEAD_DIM
        and kvh >= 1
        and grp >= 4
        and grp % 4 == 0
    )


def supported_prefill(n: int, kvh: int, grp: int, d: int, max_count: int) -> bool:
    """prefill 向け BF16-KV Flash-QSA 融合カーネルの適用条件。"""
    return (
        mx.default_device().type == mx.DeviceType.gpu
        and n >= 1
        and d == HEAD_DIM
        and kvh >= 1
        and grp >= 4
        and grp % 4 == 0
        and 1 <= max_count <= _PF_H2_CAP
    )


def supported_score_topk(n: int, ih: int, idim: int, g_total: int) -> bool:
    """QSA indexer の 1-launch Metal score→key カーネルの適用条件。"""
    return (
        mx.default_device().type == mx.DeviceType.gpu
        and 1 <= n <= DECODE_MAX_ROWS
        and idim == INDEX_DIM
        and 1 <= ih <= 8
        and g_total > 0
    )


def qsa_flash_decode(
    q: mx.array,
    gate: mx.array,
    k_buf: mx.array,
    v_buf: mx.array,
    vs_buf: mx.array,
    vg_buf: mx.array,
    sel_mx: mx.array,
    *,
    k_scale: float,
    kvh: int,
    grp: int,
    max_count: int,
) -> mx.array:
    """圧縮済み KV と packed `sel_mx[N, width]` から 1 launch で QSA attention 出力 BF16[N, KVH*GRP*256] を返す。"""
    global _k_dec_tg8, _k_dec_dev4
    n = int(q.shape[0])
    width = int(sel_mx.shape[1])
    ckey = (k_scale, HEAD_DIM ** -0.5)
    consts = _CONSTS_CACHE.get(ckey)
    if consts is None:
        consts = mx.array([k_scale, HEAD_DIM ** -0.5], dtype=mx.float32)
        if len(_CONSTS_CACHE) < 64:
            _CONSTS_CACHE[ckey] = consts
    q_c = mx.contiguous(q)
    g_c = mx.contiguous(gate)
    k_c = mx.contiguous(k_buf)
    v_c = mx.contiguous(v_buf)
    vs_c = mx.contiguous(vs_buf)
    vg_c = mx.contiguous(vg_buf)
    sel_c = mx.contiguous(sel_mx.astype(mx.int32)) if sel_mx.dtype != mx.int32 else mx.contiguous(sel_mx)
    if max_count <= _TG8_CAP and grp % 8 == 0:
        if _k_dec_tg8 is None:
            _k_dec_tg8 = mx.fast.metal_kernel(
                name="vt_qsa_flash_dec_tg8",
                input_names=["q_in", "gate_in", "k_buf", "v_buf", "v_buf_s", "v_buf_g", "sel", "consts"],
                output_names=["out"],
                source=_build_decode_tg8_source(),
                header=_NVFP4_E4M3_HEADER,
            )
        out8: mx.array = _k_dec_tg8(
            inputs=[q_c, g_c, k_c, v_c, vs_c, vg_c, sel_c, consts],
            template=[("KVH", kvh), ("GRP", grp), ("WIDTH", width)],
            grid=(128, grp // 8, n * kvh),
            threadgroup=(128, 1, 1),
            output_shapes=[(n, kvh * grp * HEAD_DIM)],
            output_dtypes=[mx.bfloat16],
        )[0]
        return out8
    if _k_dec_dev4 is None:
        _k_dec_dev4 = mx.fast.metal_kernel(
            name="vt_qsa_flash_dec_dev4",
            input_names=["q_in", "gate_in", "k_buf", "v_buf", "v_buf_s", "v_buf_g", "sel", "consts", "uconsts"],
            output_names=["out", "scratch"],
            source=_SRC_DECODE_DEV4,
            header=_NVFP4_E4M3_HEADER,
        )
    w_stride = max(1, int(max_count))
    uconsts = mx.array([w_stride], dtype=mx.uint32)
    out4: mx.array = _k_dec_dev4(
        inputs=[q_c, g_c, k_c, v_c, vs_c, vg_c, sel_c, consts, uconsts],
        template=[("KVH", kvh), ("GRP", grp), ("WIDTH", width)],
        grid=(128, grp // 4, n * kvh),
        threadgroup=(128, 1, 1),
        output_shapes=[(n, kvh * grp * HEAD_DIM), (n, kvh * grp, w_stride)],
        output_dtypes=[mx.bfloat16, mx.float32],
    )[0]
    return out4


def qsa_flash_prefill_bf16(
    q: mx.array,
    gate: mx.array,
    k_all: mx.array,
    v_all: mx.array,
    sel_mx: mx.array,
    counts: np.ndarray,
    *,
    kvh: int,
    grp: int,
    positions: tuple[int, ...] | None = None,
) -> mx.array:
    """prefill 用: 事前復元済み BF16 `k_all`/`v_all` から `mx.take` 無しで厳密 QSA attention を計算する。

    - 連続因果プリフィックス（`counts[i] == pos[i] + 1`、`dense_n >= 32`）は MLX の hardware FlashAttention
      (`mx.fast.scaled_dot_product_attention(..., mask="causal")`) を使用（約 3.4× 高速）。
    - スパース区間（`grp <= 16`）は 2-pass 厳密 BF16-prob `simdgroup_matrix<bfloat,8,8>` カーネル
      （TG メモリ <16 KB で高占有・全 query head で KV 1 回読込・ゼロブロック skip、`pf_h2` 比 約 2.7×、
      `pf_h4` 比 約 1.55× 高速、参照 `prob.astype(BF)` と `rel_l2 < 5e-5` 一致）を使用。
    """
    global _k_pf_h4, _k_pf_h2, _k_pf_mma
    if _k_pf_h4 is None:
        _k_pf_h4 = mx.fast.metal_kernel(
            name="vt_qsa_flash_pf_h4",
            input_names=["q_in", "gate_in", "k_all", "v_all", "sel", "consts"],
            output_names=["out"],
            source=_build_prefill_bf16_source(4, _PF_H4_CAP),
        )
        _k_pf_h2 = mx.fast.metal_kernel(
            name="vt_qsa_flash_pf_h2",
            input_names=["q_in", "gate_in", "k_all", "v_all", "sel", "consts"],
            output_names=["out"],
            source=_build_prefill_bf16_source(2, _PF_H2_CAP),
        )
        _k_pf_mma = mx.fast.metal_kernel(
            name="vt_qsa_flash_pf_mma_2p64",
            input_names=["q_in", "gate_in", "k_all", "v_all", "sel", "consts", "uconsts"],
            output_names=["out", "scratch"],
            source=_SRC_PREFILL_MMA_BF16,
        )
    n = int(q.shape[0])
    qh = kvh * grp
    width = int(sel_mx.shape[1])
    inv_c = _INV_SQRT_CACHE.get(HEAD_DIM)
    if inv_c is None:
        inv_c = mx.array([HEAD_DIM ** -0.5], dtype=mx.float32)
        _INV_SQRT_CACHE[HEAD_DIM] = inv_c
    k_c = mx.contiguous(k_all)
    v_c = mx.contiguous(v_all)

    def _run_dense_sdpa(q_d: mx.array, g_d: mx.array, kv_end: int) -> mx.array:
        nd = int(q_d.shape[0])
        q4 = mx.transpose(q_d.reshape(1, nd, qh, HEAD_DIM), (0, 2, 1, 3))
        k4 = mx.transpose(k_c[:kv_end].reshape(1, kv_end, kvh, HEAD_DIM), (0, 2, 1, 3))
        v4 = mx.transpose(v_c[:kv_end].reshape(1, kv_end, kvh, HEAD_DIM), (0, 2, 1, 3))
        u = mx.fast.scaled_dot_product_attention(q4, k4, v4, scale=HEAD_DIM ** -0.5, mask="causal")
        u_flat = mx.transpose(u, (0, 2, 1, 3)).reshape(nd, qh * HEAD_DIM)
        g_flat = g_d.reshape(nd, qh * HEAD_DIM)
        return (u_flat.astype(mx.float32) * mx.sigmoid(g_flat.astype(mx.float32))).astype(mx.bfloat16)

    dense_n = 0
    dense_kv_end = 0
    if positions is not None and n >= 32 and len(positions) == n:
        pos_arr = np.asarray(positions, dtype=np.int64)
        start = int(pos_arr[0])
        if start >= 0 and start + n <= int(k_c.shape[0]) and bool(np.array_equal(pos_arr, np.arange(start, start + n, dtype=np.int64))):
            dense_mask = counts == (pos_arr + 1)
            if bool(dense_mask.all()):
                dense_n = n
            elif bool(dense_mask[0]):
                dense_n = int(np.flatnonzero(~dense_mask)[0])
            if dense_n >= 32:
                dense_kv_end = start + dense_n
            else:
                dense_n = 0

    if dense_n == n:
        return _run_dense_sdpa(q, gate, dense_kv_end)

    sel_c = mx.contiguous(sel_mx.astype(mx.int32)) if sel_mx.dtype != mx.int32 else mx.contiguous(sel_mx)

    def _run_mma_2pass(q_s: mx.array, g_s: mx.array, sel_s: mx.array, c_s: np.ndarray) -> mx.array:
        ns = int(q_s.shape[0])
        if ns <= _PF_MMA_TILE_N:
            ws = max(32, ((int(c_s.max()) + 31) // 32) * 32)
            out_m: mx.array = _k_pf_mma(
                inputs=[mx.contiguous(q_s), mx.contiguous(g_s), k_c, v_c, mx.contiguous(sel_s), inv_c, mx.array([ws], dtype=mx.uint32)],
                template=[("KVH", kvh), ("GRP", grp), ("WIDTH", width)],
                grid=(128, 1, ns * kvh),
                threadgroup=(128, 1, 1),
                output_shapes=[(ns, kvh * grp * HEAD_DIM), (ns, kvh * grp, ws)],
                output_dtypes=[mx.bfloat16, mx.float32],
            )[0]
            return out_m
        parts: list[mx.array] = []
        for s0 in range(0, ns, _PF_MMA_TILE_N):
            s1 = min(ns, s0 + _PF_MMA_TILE_N)
            nt = s1 - s0
            ws = max(32, ((int(c_s[s0:s1].max()) + 31) // 32) * 32)
            parts.append(_k_pf_mma(
                inputs=[
                    mx.contiguous(q_s[s0:s1]),
                    mx.contiguous(g_s[s0:s1]),
                    k_c,
                    v_c,
                    mx.contiguous(sel_s[s0:s1]),
                    inv_c,
                    mx.array([ws], dtype=mx.uint32),
                ],
                template=[("KVH", kvh), ("GRP", grp), ("WIDTH", width)],
                grid=(128, 1, nt * kvh),
                threadgroup=(128, 1, 1),
                output_shapes=[(nt, kvh * grp * HEAD_DIM), (nt, kvh * grp, ws)],
                output_dtypes=[mx.bfloat16, mx.float32],
            )[0])
        return mx.concatenate(parts, axis=0)

    def _run_slice(q_s: mx.array, g_s: mx.array, sel_s: mx.array, c_s: np.ndarray) -> mx.array:
        ns = int(q_s.shape[0])
        max_c = int(c_s.max())
        if grp <= 16 and max_c >= 64 and _k_pf_mma is not None:
            return _run_mma_2pass(q_s, g_s, sel_s, c_s)
        if max_c <= _PF_H4_CAP:
            out_s: mx.array = _k_pf_h4(
                inputs=[mx.contiguous(q_s), mx.contiguous(g_s), k_c, v_c, mx.contiguous(sel_s), inv_c],
                template=[("KVH", kvh), ("GRP", grp), ("WIDTH", width)],
                grid=(128, grp // 4, ns * kvh),
                threadgroup=(128, 1, 1),
                output_shapes=[(ns, kvh * grp * HEAD_DIM)],
                output_dtypes=[mx.bfloat16],
            )[0]
            return out_s
        out_s2: mx.array = _k_pf_h2(
            inputs=[mx.contiguous(q_s), mx.contiguous(g_s), k_c, v_c, mx.contiguous(sel_s), inv_c],
            template=[("KVH", kvh), ("GRP", grp), ("WIDTH", width)],
            grid=(128, grp // 2, ns * kvh),
            threadgroup=(128, 1, 1),
            output_shapes=[(ns, kvh * grp * HEAD_DIM)],
            output_dtypes=[mx.bfloat16],
        )[0]
        return out_s2

    if dense_n > 0:
        p_dense = _run_dense_sdpa(q[:dense_n], gate[:dense_n], dense_kv_end)
        q_rem, g_rem, sel_rem, c_rem = q[dense_n:], gate[dense_n:], sel_c[dense_n:], counts[dense_n:]
        p_sparse = _run_slice(q_rem, g_rem, sel_rem, c_rem)
        return mx.concatenate([p_dense, p_sparse], axis=0)

    max_all = int(counts.max())
    if grp <= 16 or max_all <= _PF_H4_CAP or int(counts.min()) > _PF_H4_CAP:
        return _run_slice(q, gate, sel_c, counts)
    over = np.flatnonzero(counts > _PF_H4_CAP)
    split = int(over[0])
    if split > 0 and bool((counts[:split] <= _PF_H4_CAP).all()):
        p0 = _run_slice(q[:split], gate[:split], sel_c[:split], counts[:split])
        p1 = _run_slice(q[split:], gate[split:], sel_c[split:], counts[split:])
        return mx.concatenate([p0, p1], axis=0)
    return _run_slice(q, gate, sel_c, counts)


def qsa_score_topk(
    q: mx.array,
    keys_bf: mx.array,
    avail: np.ndarray,
    g_total: int,
    budget: int,
) -> mx.array:
    """QSA indexer の score→uint64 降順鍵生成を 1 launch で行い top-budget の group ID 列 uint64[N, budget] を返す。"""
    global _k_score_keys, _PAD_U64, _MASK_U32_IN_U64
    if _k_score_keys is None:
        _k_score_keys = mx.fast.metal_kernel(
            name="vt_qsa_score_keys",
            input_names=["q_in", "keys", "avail", "uconsts"],
            output_names=["out_keys"],
            source=_SRC_SCORE_KEYS,
        )
        _PAD_U64 = mx.array(np.array(0xFFFFFFFFFFFFFFFF, dtype=np.uint64), dtype=mx.uint64)
        _MASK_U32_IN_U64 = mx.array(0xFFFFFFFF, dtype=mx.uint64)
    assert _PAD_U64 is not None and _MASK_U32_IN_U64 is not None
    n, ih = int(q.shape[0]), int(q.shape[1])
    avail_mx = mx.array(avail.astype(np.int32))
    uconsts = mx.array([g_total], dtype=mx.uint32)
    dk: mx.array = _k_score_keys(
        inputs=[mx.contiguous(q), mx.contiguous(keys_bf), avail_mx, uconsts],
        template=[("NT", n), ("IH", ih)],
        grid=(128, -(-g_total // 4), 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n, g_total)],
        output_dtypes=[mx.uint64],
    )[0]
    if g_total <= budget:
        sorted_k = mx.sort(dk, axis=1)
        if g_total < budget:
            pad = mx.broadcast_to(_PAD_U64, (n, budget - g_total))
            sorted_k = mx.concatenate([sorted_k, pad], axis=1)
        return sorted_k & _MASK_U32_IN_U64
    part_idx = mx.argpartition(dk, budget - 1, axis=1)[:, :budget]
    top_k = mx.take_along_axis(dk, part_idx, axis=1)
    return mx.sort(top_k, axis=1) & _MASK_U32_IN_U64


def supported_score_topk_prefill(n: int, ih: int, idim: int, g_total: int) -> bool:
    """prefill 向け QSA indexer MMA score→key カーネルの適用条件。"""
    return (
        mx.default_device().type == mx.DeviceType.gpu
        and n > DECODE_MAX_ROWS
        and idim == INDEX_DIM
        and 1 <= ih <= 8
        and g_total > 0
    )


def qsa_score_topk_prefill(
    q: mx.array,
    keys_bf: mx.array,
    avail: np.ndarray,
    g_total: int,
    budget: int,
) -> mx.array:
    """prefill 用 QSA indexer: BF16 MMA→FP32 ReLU 合算→uint64 降順鍵→argpartition で top-budget ID 列を厳密計算する。"""
    global _k_score_keys_pf, _PAD_U64, _MASK_U32_IN_U64
    if _k_score_keys_pf is None:
        _k_score_keys_pf = mx.fast.metal_kernel(
            name="vt_qsa_score_keys_pf",
            input_names=["q_in", "keys", "avail", "uconsts"],
            output_names=["out_keys"],
            source=_SRC_SCORE_KEYS_PREFILL,
            header="#include <metal_simdgroup_matrix>\nusing namespace metal;\n",
        )
    if _PAD_U64 is None:
        _PAD_U64 = mx.array(np.array(0xFFFFFFFFFFFFFFFF, dtype=np.uint64), dtype=mx.uint64)
    if _MASK_U32_IN_U64 is None:
        _MASK_U32_IN_U64 = mx.array(0xFFFFFFFF, dtype=mx.uint64)
    n, ih = int(q.shape[0]), int(q.shape[1])
    q_c = mx.contiguous(q)
    k_c = mx.contiguous(keys_bf)
    avail_i32 = avail.astype(np.int32)
    # Cap temporary uint64[tile_n, g_total] buffer at ~32 MiB regardless of context length.
    tile_n = max(64, min(n, (4 * 1024 * 1024) // max(1, g_total)))
    parts: list[mx.array] = []
    for t0 in range(0, n, tile_n):
        t1 = min(n, t0 + tile_n)
        nt = t1 - t0
        dk: mx.array = _k_score_keys_pf(
            inputs=[
                mx.contiguous(q_c[t0:t1]),
                k_c,
                mx.array(avail_i32[t0:t1]),
                mx.array([nt, g_total], dtype=mx.uint32),
            ],
            template=[("IH", ih)],
            grid=(128 * -(-g_total // 32), -(-nt // 32), 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(nt, g_total)],
            output_dtypes=[mx.uint64],
        )[0]
        if g_total <= budget:
            sorted_k = mx.sort(dk, axis=1)
            if g_total < budget:
                pad = mx.broadcast_to(_PAD_U64, (nt, budget - g_total))
                sorted_k = mx.concatenate([sorted_k, pad], axis=1)
            parts.append(sorted_k & _MASK_U32_IN_U64)
        else:
            part_idx = mx.argpartition(dk, budget - 1, axis=1)[:, :budget]
            top_k = mx.take_along_axis(dk, part_idx, axis=1)
            parts.append(mx.sort(top_k, axis=1) & _MASK_U32_IN_U64)
    return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)


__all__ = [
    "DECODE_MAX_ROWS",
    "HEAD_DIM",
    "INDEX_DIM",
    "qsa_flash_decode",
    "qsa_flash_prefill_bf16",
    "qsa_score_topk",
    "qsa_score_topk_prefill",
    "supported_decode",
    "supported_prefill",
    "supported_score_topk",
    "supported_score_topk_prefill",
]
