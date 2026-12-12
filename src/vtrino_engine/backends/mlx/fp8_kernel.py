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
_kernel_swiglu: Any = None
_kernel_deq_bf16: Any = None
_kernel_hc_down: Any = None
_kernel_hc_up_mix: Any = None

# HC down_proj 融合: FP8 matmul / STREAMS -> BF16 -> SiLU -> BF16（`_hc_down_silu_c` と bit 完全一致）
_SOURCE_HC_DOWN_SILU = r"""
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
    float inv_c = 1.0f / float(STREAMS);
    for (int t = 0; t < NT; ++t) {
        float v = acc[t];
        v += simd_shuffle_xor(v, 1);
        v += simd_shuffle_xor(v, 2);
        if (sub_lane == 0u) {
            float z = float(bfloat16_t(v * inv_c));
            out[(ulong)t * O + row] = bfloat16_t(z / (1.0f + metal::exp(-z)));
        }
    }
"""

# HC up_proj + sigmoid + stream 平均を 1 カーネル融合（中間 [N, C*H] を書き出さず `_hc_mix_post_c` と bit 完全一致）
_SOURCE_HC_UP_MIX = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & 3u;
    uint h = threadgroup_position_in_grid.y * ROWS + (tid >> 2u);
    if (h >= H) return;
    float sum_h[NT];
    for (int t = 0; t < NT; ++t) sum_h[t] = 0.0f;
    uint n16 = K >> 4;
    for (uint c = 0u; c < STREAMS; ++c) {
        uint row = c * H + h;
        float acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
        auto wr = (const device uint4*)(codes + (ulong)row * (K >> 2));
        auto sr = scale + (ulong)(row >> 7) * KB;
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
        for (int t = 0; t < NT; ++t) {
            out[(ulong)t * H + h] = bfloat16_t(sum_h[t] * inv_c);
        }
    }
"""

# shared_expert 向け: gate + up + SiLU * up を 1 カーネルで融合（x の読込共有＋中間配列・起動数削減）
_SOURCE_SWIGLU_SUB4_V16 = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sub_lane = tid & 3u;
    uint row = threadgroup_position_in_grid.y * ROWS + (tid >> 2u);
    if (row >= O) return;

    float acc_g[NT], acc_u[NT];
    for (int t = 0; t < NT; ++t) { acc_g[t] = 0.0f; acc_u[t] = 0.0f; }

    auto wg = (const device uint4*)(c_gate + (ulong)row * (K >> 2));
    auto wu = (const device uint4*)(c_up   + (ulong)row * (K >> 2));
    auto sg = s_gate + (ulong)(row >> 7) * KB;
    auto su = s_up   + (ulong)(row >> 7) * KB;

    uint n16 = K >> 4;
    for (uint i16 = sub_lane; i16 < n16; i16 += 4u) {
        uint k = i16 << 4;
        float sv_g = float(sg[k >> 7]);
        float sv_u = float(su[k >> 7]);
        uint4 pg = wg[i16];
        uint4 pu = wu[i16];
        float4 g0(E4M3_LUT[pg.x & 0xFFu], E4M3_LUT[(pg.x >> 8) & 0xFFu], E4M3_LUT[(pg.x >> 16) & 0xFFu], E4M3_LUT[pg.x >> 24]);
        float4 g1(E4M3_LUT[pg.y & 0xFFu], E4M3_LUT[(pg.y >> 8) & 0xFFu], E4M3_LUT[(pg.y >> 16) & 0xFFu], E4M3_LUT[pg.y >> 24]);
        float4 g2(E4M3_LUT[pg.z & 0xFFu], E4M3_LUT[(pg.z >> 8) & 0xFFu], E4M3_LUT[(pg.z >> 16) & 0xFFu], E4M3_LUT[pg.z >> 24]);
        float4 g3(E4M3_LUT[pg.w & 0xFFu], E4M3_LUT[(pg.w >> 8) & 0xFFu], E4M3_LUT[(pg.w >> 16) & 0xFFu], E4M3_LUT[pg.w >> 24]);
        float4 u0(E4M3_LUT[pu.x & 0xFFu], E4M3_LUT[(pu.x >> 8) & 0xFFu], E4M3_LUT[(pu.x >> 16) & 0xFFu], E4M3_LUT[pu.x >> 24]);
        float4 u1(E4M3_LUT[pu.y & 0xFFu], E4M3_LUT[(pu.y >> 8) & 0xFFu], E4M3_LUT[(pu.y >> 16) & 0xFFu], E4M3_LUT[pu.y >> 24]);
        float4 u2(E4M3_LUT[pu.z & 0xFFu], E4M3_LUT[(pu.z >> 8) & 0xFFu], E4M3_LUT[(pu.z >> 16) & 0xFFu], E4M3_LUT[pu.z >> 24]);
        float4 u3(E4M3_LUT[pu.w & 0xFFu], E4M3_LUT[(pu.w >> 8) & 0xFFu], E4M3_LUT[(pu.w >> 16) & 0xFFu], E4M3_LUT[pu.w >> 24]);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            auto xr = (const device bfloat4*)(x + (ulong)t * K + k);
            float4 x0 = float4(xr[0]), x1 = float4(xr[1]), x2 = float4(xr[2]), x3 = float4(xr[3]);
            acc_g[t] = fma(sv_g, dot(x0, g0) + dot(x1, g1) + dot(x2, g2) + dot(x3, g3), acc_g[t]);
            acc_u[t] = fma(sv_u, dot(x0, u0) + dot(x1, u1) + dot(x2, u2) + dot(x3, u3), acc_u[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        float gv = acc_g[t], uv = acc_u[t];
        gv += simd_shuffle_xor(gv, 1); gv += simd_shuffle_xor(gv, 2);
        uv += simd_shuffle_xor(uv, 1); uv += simd_shuffle_xor(uv, 2);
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
    dst[0] = bfloat4(float4(E4M3_LUT[p.x & 0xFFu], E4M3_LUT[(p.x >> 8) & 0xFFu], E4M3_LUT[(p.x >> 16) & 0xFFu], E4M3_LUT[p.x >> 24]) * s);
    dst[1] = bfloat4(float4(E4M3_LUT[p.y & 0xFFu], E4M3_LUT[(p.y >> 8) & 0xFFu], E4M3_LUT[(p.y >> 16) & 0xFFu], E4M3_LUT[p.y >> 24]) * s);
    dst[2] = bfloat4(float4(E4M3_LUT[p.z & 0xFFu], E4M3_LUT[(p.z >> 8) & 0xFFu], E4M3_LUT[(p.z >> 16) & 0xFFu], E4M3_LUT[p.z >> 24]) * s);
    dst[3] = bfloat4(float4(E4M3_LUT[p.w & 0xFFu], E4M3_LUT[(p.w >> 8) & 0xFFu], E4M3_LUT[(p.w >> 16) & 0xFFu], E4M3_LUT[p.w >> 24]) * s);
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
    cu32 = codes_u32 if codes_u32 is not None else mx.contiguous(codes).view(mx.uint32)
    if k % 16 == 0:
        rows = SUB4_ROWS_PER_GROUP
        out: mx.array = _kernel_sub4(
            inputs=[mx.contiguous(x), cu32, scale],
            template=[("NT", n), ("O", o), ("K", k), ("KB", scale.shape[1]), ("ROWS", rows), ("OutT", out_dtype)],
            grid=(128, -(-o // rows), 1),
            threadgroup=(128, 1, 1),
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
            name="vt_fp8_swiglu_sub4_v16",
            input_names=["x", "c_gate", "s_gate", "c_up", "s_up"],
            output_names=["out"],
            source=_SOURCE_SWIGLU_SUB4_V16,
            header=_HEADER,
        )
    n = int(x.shape[0])
    if not (1 <= n <= MAX_TOKENS and k % 16 == 0 and k > 0):
        raise ValueError("fp8_swiglu: unsupported shape")
    rows = SUB4_ROWS_PER_GROUP
    out: mx.array = _kernel_swiglu(
        inputs=[mx.contiguous(x), c_gate_u32, s_gate, c_up_u32, s_up],
        template=[("NT", n), ("O", o), ("K", k), ("KB", int(s_gate.shape[1])), ("ROWS", rows)],
        grid=(128, -(-o // rows), 1),
        threadgroup=(128, 1, 1),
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
    """HC down 射影＋`/streams`→BF16→SiLU→BF16 を 1 カーネルで融合（`_hc_down_silu_c` と bit 完全一致）。"""
    global _kernel_hc_down
    if _kernel_hc_down is None:
        _kernel_hc_down = mx.fast.metal_kernel(
            name="vt_fp8_hc_down_silu_v16",
            input_names=["x", "codes", "scale"],
            output_names=["out"],
            source=_SOURCE_HC_DOWN_SILU,
            header=_HEADER,
        )
    n = int(x.shape[0])
    if not (1 <= n <= MAX_TOKENS and k % 16 == 0 and k > 0 and streams > 0):
        raise ValueError("fp8_hc_down_silu: unsupported shape")
    rows = SUB4_ROWS_PER_GROUP
    out: mx.array = _kernel_hc_down(
        inputs=[mx.contiguous(x), codes_u32, scale],
        template=[("NT", n), ("O", o), ("K", k), ("KB", int(scale.shape[1])), ("ROWS", rows), ("STREAMS", streams)],
        grid=(128, -(-o // rows), 1),
        threadgroup=(128, 1, 1),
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
    """HC up 射影＋sigmoid＋stream 平均を 1 カーネルで融合（`_hc_mix_post_c` と bit 完全一致）。"""
    global _kernel_hc_up_mix
    if _kernel_hc_up_mix is None:
        _kernel_hc_up_mix = mx.fast.metal_kernel(
            name="vt_fp8_hc_up_mix_v16",
            input_names=["x", "codes", "scale", "normed"],
            output_names=["out"],
            source=_SOURCE_HC_UP_MIX,
            header=_HEADER,
        )
    n = int(x.shape[0])
    if not (1 <= n <= MAX_TOKENS and k % 16 == 0 and k > 0 and hidden > 0 and streams > 0):
        raise ValueError("fp8_hc_up_mix: unsupported shape")
    rows = SUB4_ROWS_PER_GROUP
    out: mx.array = _kernel_hc_up_mix(
        inputs=[mx.contiguous(x), codes_u32, scale, mx.contiguous(normed)],
        template=[("NT", n), ("H", hidden), ("K", k), ("KB", int(scale.shape[1])), ("ROWS", rows), ("STREAMS", streams)],
        grid=(128, -(-hidden // rows), 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n, hidden)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out


__all__ = ["MAX_TOKENS", "fp8_dequant_bf16", "fp8_hc_down_silu", "fp8_hc_up_mix", "fp8_linear", "fp8_swiglu", "supported"]
