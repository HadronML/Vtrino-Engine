"""MLX の GDN（gated delta rule）の decode・検証 block 用の 1 kernel（E-H18 B 段 4、実験・既定 off）。

`MLXBackend.gdn` の線形（in_proj_qkv・a・b・z・out_proj）の間にある要素ごとの演算と再帰を、1 回の Metal kernel にまとめる:
conv（幅 4、文脈 3 行）→ SiLU → BF16 → q・k の L2 正規化 → head の展開・q の scale → g・β → 再帰（1 token ずつ）→
BF16 → RMSNorm（value 次元）× norm_w × sigmoid(z) → BF16。

式は `MLXBackend.gdn`（と参照の 1 token 再帰）と同じだが、FP32 の加算の順（conv・内積・正規化の和）と再帰の並べ方が
chunk 版と違うので、値は bit 一致しない（FP64 の真値への近さは同程度。`tests/test_mlx_gdn_kernel.py`）。既定 off。

grid: value head ごとに 1 threadgroup（128 thread = value 次元・key 次元の 1 要素ずつ）。S は列（value 次元 j）ごとに thread が持つ。
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx

MAX_ROWS = 15  # decode・検証 block（B ≤ 8）と、その余裕。これより多い行は従来の chunk 版
DIM = 128  # key・value の head 次元（実寸）。kernel は 128 thread 固定

_SOURCE = r"""
    const uint h = threadgroup_position_in_grid.x;   // value head
    const uint tid = thread_position_in_threadgroup.x; // 0..127
    const uint kh = h / (VH / KH);                     // key head (heads expanded)
    const uint lane = tid % 32, warp = tid / 32;
    threadgroup float qs[128];
    threadgroup float ks[128];
    threadgroup float red[8];

    // copy S to the output (column j = tid is touched only by thread tid)
    for (uint i = 0; i < 128; ++i) {
        s_out[(h * 128 + i) * 128 + tid] = s_in[(h * 128 + i) * 128 + tid];
    }
    const uint cq = kh * 128 + tid, ck = KH * 128 + kh * 128 + tid, cv = 2 * KH * 128 + h * 128 + tid;
    const float a_log = float(A_log[h]), dtb = float(dt_bias[h]);
    const float EPS = consts[0], QSCALE = consts[1];
    for (uint t = 0; t < N; ++t) {
        // conv (width 4): hist row r is ctx[c][r] for r < 3, else proj[r-3][c]; raw = sum_tap hist[t+tap][c] * w[c][tap]
        float rq = 0.0f, rk = 0.0f, rv = 0.0f;
        for (uint tap = 0; tap < 4; ++tap) {
            uint r = t + tap;
            float hq = r < 3 ? float(ctx[cq * 3 + r]) : float(proj[(r - 3) * CH + cq]);
            float hk = r < 3 ? float(ctx[ck * 3 + r]) : float(proj[(r - 3) * CH + ck]);
            float hv = r < 3 ? float(ctx[cv * 3 + r]) : float(proj[(r - 3) * CH + cv]);
            rq = rq + hq * float(conv_w[cq * 4 + tap]);
            rk = rk + hk * float(conv_w[ck * 4 + tap]);
            rv = rv + hv * float(conv_w[cv * 4 + tap]);
        }
        float q = float(bfloat16_t(rq * (1.0f / (1.0f + metal::exp(-rq)))));
        float k = float(bfloat16_t(rk * (1.0f / (1.0f + metal::exp(-rk)))));
        float v = float(bfloat16_t(rv * (1.0f / (1.0f + metal::exp(-rv)))));
        // L2 normalisation over the key dimension
        float sq = simd_sum(q * q), sk = simd_sum(k * k);
        if (lane == 0) { red[warp] = sq; red[4 + warp] = sk; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float nq = red[0] + red[1] + red[2] + red[3];
        float nk = red[4] + red[5] + red[6] + red[7];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qs[tid] = float(bfloat16_t(q * metal::rsqrt(nq + EPS))) * QSCALE;
        ks[tid] = float(bfloat16_t(k * metal::rsqrt(nk + EPS)));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ap = float(a_proj[t * VH + h]) + dtb;
        float sp = ap > 20.0f ? ap : metal::log(1.0f + metal::exp(ap));
        float g = -metal::exp(a_log) * sp;
        float beta = 1.0f / (1.0f + metal::exp(-float(b_proj[t * VH + h])));
        float dec = metal::exp(g);
        // recurrence (column j = tid): pred = sum_i k_i*(dec*S_ij), delta = beta*(v - pred), S_ij = dec*S_ij + k_i*delta, out = sum_i q_i*S_ij
        float pred = 0.0f;
        for (uint i = 0; i < 128; ++i) pred += ks[i] * (dec * s_out[(h * 128 + i) * 128 + tid]);
        float delta = beta * (v - pred);
        float o = 0.0f;
        for (uint i = 0; i < 128; ++i) {
            uint idx = (h * 128 + i) * 128 + tid;
            float sv = dec * s_out[idx] + ks[i] * delta;
            s_out[idx] = sv;
            o += qs[i] * sv;
        }
        // BF16 -> RMSNorm over the value dimension * norm_w * sigmoid(z) -> BF16
        float u = float(bfloat16_t(o));
        float su = simd_sum(u * u);
        if (lane == 0) red[warp] = su;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ms = (red[0] + red[1] + red[2] + red[3]) / 128.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float zf = float(z[(t * VH + h) * 128 + tid]);
        float yv = u * metal::rsqrt(ms + EPS) * float(norm_w[tid]) * (1.0f / (1.0f + metal::exp(-zf)));
        y[(t * VH + h) * 128 + tid] = bfloat16_t(yv);
    }
"""

_kernel: Any = None


def supported(n: int, key_dim: int, value_dim: int) -> bool:
    """この kernel で計算できる形か（1〜MAX_ROWS 行、key・value の head 次元が 128）。"""
    return 1 <= n <= MAX_ROWS and key_dim == DIM and value_dim == DIM


def gdn_fused(proj: mx.array, ctx: mx.array, conv_w: mx.array, a_proj: mx.array, b_proj: mx.array, z: mx.array,
              a_log: mx.array, dt_bias: mx.array, norm_w: mx.array, s_in: mx.array, *, key_heads: int, eps: float
              ) -> tuple[mx.array, mx.array]:
    """(y BF16[N, VH·128], S FP32[VH,128,128]) を返す。入力の形は `MLXBackend.gdn` の中間値と同じ。"""
    global _kernel
    if _kernel is None:
        _kernel = mx.fast.metal_kernel(
            name="vt_gdn_fused", input_names=["proj", "ctx", "conv_w", "a_proj", "b_proj", "z", "A_log", "dt_bias", "norm_w", "s_in",
                                                     "consts"],
            output_names=["y", "s_out"], source=_SOURCE)
    n, channels = proj.shape
    vh = s_in.shape[0]
    if not supported(n, s_in.shape[1], s_in.shape[2]) or channels != 2 * key_heads * DIM + vh * DIM:
        raise ValueError("gdn_fused: unsupported shape")
    outs: list[mx.array] = _kernel(
        inputs=[mx.contiguous(proj), mx.contiguous(ctx), mx.contiguous(conv_w), mx.contiguous(a_proj), mx.contiguous(b_proj),
                mx.contiguous(z), a_log, dt_bias, norm_w, mx.contiguous(s_in),
                mx.array([eps, DIM ** -0.5], dtype=mx.float32)],
        template=[("N", n), ("CH", channels), ("VH", vh), ("KH", key_heads)],
        grid=(vh * 128, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(n, vh * DIM), tuple(s_in.shape)], output_dtypes=[mx.bfloat16, mx.float32])
    return outs[0], outs[1]


__all__ = ["MAX_ROWS", "gdn_fused", "supported"]
