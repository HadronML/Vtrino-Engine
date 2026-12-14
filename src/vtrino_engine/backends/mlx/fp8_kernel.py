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
    if k < 1024 or n16 < 8:
        return 4
    if o <= 1024 and k >= 4096 and n16 >= 16:
        return 16
    return 8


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
    return (
        f"constant float E4M3_LUT[256] = {{\n    {rows}\n}};\n"
        "inline float4 e4m3_lut4(uint p) {\n"
        "    return float4(E4M3_LUT[p & 0xFFu], E4M3_LUT[(p >> 8) & 0xFFu],\n"
        "                  E4M3_LUT[(p >> 16) & 0xFFu], E4M3_LUT[p >> 24]);\n"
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
_kernel_v4: Any = None
_kernel_swiglu: Any = None
_kernel_deq_bf16: Any = None
_kernel_hc_down: Any = None
_kernel_hc_up_mix: Any = None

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
    for (int t = 0; t < NT; ++t) sum_h[t] = 0.0f;
    uint n16 = K >> 4;
    for (uint c = 0u; c < STREAMS; ++c) {
        uint row = c * H + h;
        float acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
        auto wr = (const device uint4*)(codes + (ulong)row * (K >> 2));
        auto sr = scale + (ulong)(row >> 7) * KB;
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
    global _kernel_v16, _kernel_v4
    if _kernel_v16 is None:
        _kernel_v16 = mx.fast.metal_kernel(
            name="vt_fp8_gemv_lr_v16", input_names=["x", "codes", "scale"], output_names=["out"],
            source=_SOURCE_LOWREG_V16, header=_HEADER,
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
    global _kernel_hc_up_mix
    if _kernel_hc_up_mix is None:
        _kernel_hc_up_mix = mx.fast.metal_kernel(
            name="vt_fp8_hc_up_mix_lr_v16",
            input_names=["x", "codes", "scale", "normed"],
            output_names=["out"],
            source=_SOURCE_HC_UP_MIX,
            header=_HEADER,
        )
    n = int(x.shape[0])
    if not (1 <= n <= MAX_TOKENS and k % 16 == 0 and k > 0 and hidden > 0 and streams > 0):
        raise ValueError("fp8_hc_up_mix: unsupported shape")
    lanes = _choose_lanes(streams * hidden, k)
    rows = TG_THREADS // lanes
    out: mx.array = _kernel_hc_up_mix(
        inputs=[mx.contiguous(x), codes_u32, scale, mx.contiguous(normed)],
        template=[("NT", n), ("H", hidden), ("K", k), ("KB", int(scale.shape[1])), ("ROWS", rows), ("LANES", lanes), ("STREAMS", streams)],
        grid=(TG_THREADS, -(-hidden // rows), 1),
        threadgroup=(TG_THREADS, 1, 1),
        output_shapes=[(n, hidden)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out


__all__ = ["MAX_TOKENS", "fp8_dequant_bf16", "fp8_hc_down_silu", "fp8_hc_up_mix", "fp8_linear", "fp8_swiglu", "supported"]
