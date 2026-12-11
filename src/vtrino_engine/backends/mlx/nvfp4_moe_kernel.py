"""MLX の NVFP4 routed MoE（block=1・1〜8 token）向け融合 Metal カーネル。

1 expert の `gate`＋`up`＋`SiLU` を 1 カーネル（`nvfp4_gate_up_silu`）に融合し、`down`＋route 重み乗算を
1 カーネル（`nvfp4_down_weighted`）で行う。E2M1 の 4bit nibble と E4M3 block16 scale をレジスタ上で直接復元するため、
`gather_qmm` 3 回起動＋中間 `gate`/`up` 書き出し＋`mx.take` のオーバーヘッドを省き、M2 実寸で約 2.1 倍高速化する。

FP32 の加算順が `mx.gather_qmm` と異なるため、出力は BF16 の数 ulp 程度（相対 L2 ≈ 4e-4）変わり得る。
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx

MAX_TOKENS = 8
ROWS_PER_GROUP = 8

_HEADER = r"""
constant float E2M1_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};
inline float dec_e4m3_scale(uint b) {
    uint s = (b & 0x80u) << 24;
    uint e = (b >> 3) & 0xFu;
    uint m = b & 0x7u;
    float norm = as_type<float>(s | ((e + 120u) << 23) | (m << 20));
    float sub = as_type<float>(s | (118u << 23)) * float(m);
    return e == 0u ? sub : norm;
}
"""

_SRC_GATE_UP_SILU = r"""
    uint lane = thread_position_in_threadgroup.x & 31;
    uint sg = thread_position_in_threadgroup.x >> 5;
    uint row = threadgroup_position_in_grid.y * ROWS + sg;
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
    for (uint g = lane; g < ng; g += 32) {
        uint k = g << 4;
        uint2 gp = gw[g];
        float sg_v = dec_e4m3_scale(uint(gs[g]));
        float4 w0(E2M1_LUT[gp.x & 15u], E2M1_LUT[(gp.x >> 4) & 15u], E2M1_LUT[(gp.x >> 8) & 15u], E2M1_LUT[(gp.x >> 12) & 15u]);
        float4 w1(E2M1_LUT[(gp.x >> 16) & 15u], E2M1_LUT[(gp.x >> 20) & 15u], E2M1_LUT[(gp.x >> 24) & 15u], E2M1_LUT[(gp.x >> 28) & 15u]);
        float4 w2(E2M1_LUT[gp.y & 15u], E2M1_LUT[(gp.y >> 4) & 15u], E2M1_LUT[(gp.y >> 8) & 15u], E2M1_LUT[(gp.y >> 12) & 15u]);
        float4 w3(E2M1_LUT[(gp.y >> 16) & 15u], E2M1_LUT[(gp.y >> 20) & 15u], E2M1_LUT[(gp.y >> 24) & 15u], E2M1_LUT[(gp.y >> 28) & 15u]);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            auto xr = (const device bfloat4*)(x + (ulong)tidx[t] * K + k);
            acc_g[t] = fma(sg_v, dot(float4(xr[0]), w0) + dot(float4(xr[1]), w1)
                               + dot(float4(xr[2]), w2) + dot(float4(xr[3]), w3), acc_g[t]);
        }

        uint2 up = uw[g];
        float su_v = dec_e4m3_scale(uint(us[g]));
        w0 = float4(E2M1_LUT[up.x & 15u], E2M1_LUT[(up.x >> 4) & 15u], E2M1_LUT[(up.x >> 8) & 15u], E2M1_LUT[(up.x >> 12) & 15u]);
        w1 = float4(E2M1_LUT[(up.x >> 16) & 15u], E2M1_LUT[(up.x >> 20) & 15u], E2M1_LUT[(up.x >> 24) & 15u], E2M1_LUT[(up.x >> 28) & 15u]);
        w2 = float4(E2M1_LUT[up.y & 15u], E2M1_LUT[(up.y >> 4) & 15u], E2M1_LUT[(up.y >> 8) & 15u], E2M1_LUT[(up.y >> 12) & 15u]);
        w3 = float4(E2M1_LUT[(up.y >> 16) & 15u], E2M1_LUT[(up.y >> 20) & 15u], E2M1_LUT[(up.y >> 24) & 15u], E2M1_LUT[(up.y >> 28) & 15u]);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            auto xr = (const device bfloat4*)(x + (ulong)tidx[t] * K + k);
            acc_u[t] = fma(su_v, dot(float4(xr[0]), w0) + dot(float4(xr[1]), w1)
                               + dot(float4(xr[2]), w2) + dot(float4(xr[3]), w3), acc_u[t]);
        }
    }
    float gg = g_gate[0] * (1.0f / 2688.0f);
    float gu = g_up[0] * (1.0f / 2688.0f);
    for (int t = 0; t < NT; ++t) {
        float gv = float(bfloat16_t(simd_sum(acc_g[t]) * gg));
        float uv = float(bfloat16_t(simd_sum(acc_u[t]) * gu));
        if (lane == 0) {
            float sv = float(bfloat16_t(gv / (1.0f + metal::exp(-gv))));
            out[(ulong)t * OUT_I + row] = bfloat16_t(sv * uv);
        }
    }
"""

_SRC_DOWN_WEIGHTED = r"""
    uint lane = thread_position_in_threadgroup.x & 31;
    uint sg = thread_position_in_threadgroup.x >> 5;
    uint row = threadgroup_position_in_grid.y * ROWS + sg;
    if (row >= OUT_H) return;

    float acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    auto dw = w_down + (ulong)row * (K >> 3);
    auto ds = s_down + (ulong)row * (K >> 4);
    uint n8 = K >> 3;
    for (uint w_i = lane; w_i < n8; w_i += 32) {
        uint k = w_i << 3;
        uint pk = dw[w_i];
        float sd_v = dec_e4m3_scale(uint(ds[w_i >> 1]));
        float4 d0(E2M1_LUT[pk & 15u], E2M1_LUT[(pk >> 4) & 15u], E2M1_LUT[(pk >> 8) & 15u], E2M1_LUT[(pk >> 12) & 15u]);
        float4 d1(E2M1_LUT[(pk >> 16) & 15u], E2M1_LUT[(pk >> 20) & 15u], E2M1_LUT[(pk >> 24) & 15u], E2M1_LUT[(pk >> 28) & 15u]);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            auto xr = (const device bfloat4*)(x + (ulong)t * K + k);
            acc[t] = fma(sd_v, dot(float4(xr[0]), d0) + dot(float4(xr[1]), d1), acc[t]);
        }
    }
    float gd = g_down[0] * (1.0f / 2688.0f);
    for (int t = 0; t < NT; ++t) {
        float v = float(bfloat16_t(simd_sum(acc[t]) * gd)) * rw[t];
        if (lane == 0) out[(ulong)t * OUT_H + row] = v;
    }
"""

_k_gu: Any = None
_k_dn: Any = None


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
            name="vt_nvfp4_gate_up_silu",
            input_names=["x", "tok_idx", "w_gate", "s_gate", "g_gate", "w_up", "s_up", "g_up"],
            output_names=["out"],
            source=_SRC_GATE_UP_SILU,
            header=_HEADER,
        )
        _k_dn = mx.fast.metal_kernel(
            name="vt_nvfp4_down_weighted",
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
        template=[("NT", m), ("OUT_I", inter), ("K", hidden), ("ROWS", ROWS_PER_GROUP)],
        grid=(32 * ROWS_PER_GROUP, -(-inter // ROWS_PER_GROUP), 1),
        threadgroup=(32 * ROWS_PER_GROUP, 1, 1),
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
        template=[("NT", m), ("OUT_H", hidden), ("K", inter), ("ROWS", ROWS_PER_GROUP)],
        grid=(32 * ROWS_PER_GROUP, -(-hidden // ROWS_PER_GROUP), 1),
        threadgroup=(32 * ROWS_PER_GROUP, 1, 1),
        output_shapes=[(m, hidden)],
        output_dtypes=[mx.float32],
    )[0]
    return out


__all__ = ["MAX_TOKENS", "expert_ffn_weighted", "supported"]
