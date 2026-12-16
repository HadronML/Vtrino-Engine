"""MLX の GDN（gated delta rule）の decode・検証 block 用 Metal kernel（`--mlx-gdn-kernel`）。

`MLXBackend.gdn` / `gdn_rows_capture` の線形（in_proj_qkv・a・b・z・out_proj）の間にある要素ごとの演算と再帰を
2 段の Metal kernel にまとめる:
1. `vt_gdn_f4_t4`（1 head あたり 4 threadgroup × 128 thread = 8 `float4` 列 × 16 行分割、`float4 sc[8]` をレジスタ常駐）:
   conv（幅 4、文脈 3 行）→ SiLU → BF16 → q・k の L2 正規化 → head の展開・q の scale → g・β → 再帰（1 token ずつ）→ BF16。
   `gdn_fused` は最終状態 `s_out` のみ、`gdn_fused_capture` は各位置の独立した状態 `s0..s{N-1}` を 1 回の launch で書き出す。
2. `vt_gdn_norm_gate`（`N × VH` threadgroup × 128 thread）:
   BF16 → RMSNorm（value 次元）× norm_w × sigmoid(z) → BF16。

式は `MLXBackend.gdn`（と参照の 1 token 再帰）と同じだが、FP32 の加算順が chunk 版と違うため値は bit 一致しない
（FP64 の真値への近さは同程度。`tests/test_mlx_gdn_kernel.py`）。
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx

MAX_ROWS = 15  # decode・検証 block（B ≤ 8）と、その余裕。これより多い行は従来の chunk 版
DIM = 128  # key・value の head 次元（実寸）。kernel は 128 固定
_TILES = 4  # 1 head の 32 float4 列を 4 tile（各 8 float4 = 32 列）に分割
_COLS4_PER = (DIM // 4) // _TILES  # 8
_CHUNKS = DIM // _COLS4_PER  # 16
_ROWS_PER = DIM // _CHUNKS  # 8（各 thread が float4 sc[8] = 32 float のみ保持）

_STAGE2_SOURCE = r"""
    const uint idx = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = tid & 31u, warp = tid >> 5u;
    threadgroup float red[4];
    const uint off = idx * 128u + tid;
    float u = float(o_in[off]);
    float su = simd_sum(u * u);
    if (lane == 0u) red[warp] = su;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ms = (red[0] + red[1] + red[2] + red[3]) / 128.0f;
    float zf = float(z[off]);
    float yv = u * metal::rsqrt(ms + consts[0]) * float(norm_w[tid]) * (1.0f / (1.0f + metal::exp(-zf)));
    y[off] = bfloat16_t(yv);
"""


def _build_stage1_source(capture_n: int) -> str:
    if capture_n > 0:
        ptrs = ", ".join(f"(device float4*)s{t}" for t in range(capture_n))
        s_decl = f"device float4* const s_outs[{capture_n}] = {{ {ptrs} }};"
        store_step = "s_outs[t][s_base4 + r * 32u] = sv;"
        store_end = ""
    else:
        s_decl = "device float4* const s_out4 = (device float4*)s_out;"
        store_step = ""
        store_end = f"for (uint r = 0; r < {_ROWS_PER}u; ++r) s_out4[s_base4 + r * 32u] = sc[r];"
    return f"""
    const uint h = threadgroup_position_in_grid.x;
    const uint tile = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint c4_local = tid & {_COLS4_PER - 1}u;
    const uint col4 = tile * {_COLS4_PER}u + c4_local;
    const uint chunk = tid / {_COLS4_PER}u;
    const uint r0 = chunk * {_ROWS_PER}u;
    const uint kh = h / (VH / KH);
    const uint lane = tid & 31u, warp = tid >> 5u;
    threadgroup float qs[128];
    threadgroup float ks[128];
    threadgroup float red[8];
    threadgroup float4 part[128];
    {s_decl}
    const device float4* s_in4 = (const device float4*)s_in;

    float4 sc[{_ROWS_PER}];
    const uint s_base4 = (h * 128u + r0) * 32u + col4;
    for (uint r = 0; r < {_ROWS_PER}u; ++r) sc[r] = s_in4[s_base4 + r * 32u];

    const uint cq = kh * 128u + tid, ck = KH * 128u + kh * 128u + tid;
    const float a_log = float(A_log[h]), dtb = float(dt_bias[h]);
    const float EPS = consts[0], QSCALE = consts[1];

    for (uint t = 0; t < N; ++t) {{
        float rq = 0.0f, rk = 0.0f;
        for (uint tap = 0; tap < 4u; ++tap) {{
            uint r = t + tap;
            float hq = r < 3u ? float(ctx[cq * 3u + r]) : float(proj[(r - 3u) * CH + cq]);
            float hk = r < 3u ? float(ctx[ck * 3u + r]) : float(proj[(r - 3u) * CH + ck]);
            rq = rq + hq * float(conv_w[cq * 4u + tap]);
            rk = rk + hk * float(conv_w[ck * 4u + tap]);
        }}
        float q = float(bfloat16_t(rq * (1.0f / (1.0f + metal::exp(-rq)))));
        float k = float(bfloat16_t(rk * (1.0f / (1.0f + metal::exp(-rk)))));
        float sq = simd_sum(q * q), sk = simd_sum(k * k);
        if (lane == 0u) {{ red[warp] = sq; red[4u + warp] = sk; }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float nq = red[0] + red[1] + red[2] + red[3];
        float nk = red[4] + red[5] + red[6] + red[7];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qs[tid] = float(bfloat16_t(q * metal::rsqrt(nq + EPS))) * QSCALE;
        ks[tid] = float(bfloat16_t(k * metal::rsqrt(nk + EPS)));
        if (chunk == 0u) {{
            float4 v4;
            for (uint j = 0; j < 4u; ++j) {{
                uint cv = 2u * KH * 128u + h * 128u + col4 * 4u + j;
                float rv = 0.0f;
                for (uint tap = 0; tap < 4u; ++tap) {{
                    uint r = t + tap;
                    float hv = r < 3u ? float(ctx[cv * 3u + r]) : float(proj[(r - 3u) * CH + cv]);
                    rv = rv + hv * float(conv_w[cv * 4u + tap]);
                }}
                v4[j] = float(bfloat16_t(rv * (1.0f / (1.0f + metal::exp(-rv)))));
            }}
            part[c4_local] = v4;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 v_col = part[c4_local];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float ap_v = float(a_proj[t * VH + h]) + dtb;
        float sp = ap_v > 20.0f ? ap_v : metal::log(1.0f + metal::exp(ap_v));
        float g = -metal::exp(a_log) * sp;
        float beta = 1.0f / (1.0f + metal::exp(-float(b_proj[t * VH + h])));
        float dec = metal::exp(g);

        float4 pred_p = float4(0.0f);
        for (uint r = 0; r < {_ROWS_PER}u; ++r) pred_p += ks[r0 + r] * (dec * sc[r]);
        part[chunk * {_COLS4_PER}u + c4_local] = pred_p;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 pred = float4(0.0f);
        for (uint c = 0; c < {_CHUNKS}u; ++c) pred += part[c * {_COLS4_PER}u + c4_local];
        float4 delta = beta * (v_col - pred);

        float4 o_p = float4(0.0f);
        for (uint r = 0; r < {_ROWS_PER}u; ++r) {{
            float4 sv = dec * sc[r] + ks[r0 + r] * delta;
            sc[r] = sv;
            {store_step}
            o_p += qs[r0 + r] * sv;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        part[chunk * {_COLS4_PER}u + c4_local] = o_p;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (chunk == 0u) {{
            float4 o = float4(0.0f);
            for (uint c = 0; c < {_CHUNKS}u; ++c) o += part[c * {_COLS4_PER}u + c4_local];
            uint out_off = (t * VH + h) * 128u + col4 * 4u;
            o_out[out_off + 0u] = bfloat16_t(o[0]);
            o_out[out_off + 1u] = bfloat16_t(o[1]);
            o_out[out_off + 2u] = bfloat16_t(o[2]);
            o_out[out_off + 3u] = bfloat16_t(o[3]);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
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

def _build_stage1_state_only_source() -> str:
    """`gdn_advance_state` 用: 出力 `o_out` を省き、再帰状態 `s_out`（k ステップ後）だけを `gdn_fused` と bit 一致で更新する。"""
    return f"""
    const uint h = threadgroup_position_in_grid.x;
    const uint tile = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint c4_local = tid & {_COLS4_PER - 1}u;
    const uint col4 = tile * {_COLS4_PER}u + c4_local;
    const uint chunk = tid / {_COLS4_PER}u;
    const uint r0 = chunk * {_ROWS_PER}u;
    const uint kh = h / (VH / KH);
    const uint lane = tid & 31u, warp = tid >> 5u;
    threadgroup float ks[128];
    threadgroup float red[4];
    threadgroup float4 part[128];
    device float4* const s_out4 = (device float4*)s_out;
    const device float4* s_in4 = (const device float4*)s_in;

    float4 sc[{_ROWS_PER}];
    const uint s_base4 = (h * 128u + r0) * 32u + col4;
    for (uint r = 0; r < {_ROWS_PER}u; ++r) sc[r] = s_in4[s_base4 + r * 32u];

    const uint ck = KH * 128u + kh * 128u + tid;
    const float a_log = float(A_log[h]), dtb = float(dt_bias[h]);
    const float EPS = consts[0];

    for (uint t = 0; t < N; ++t) {{
        float rk = 0.0f;
        for (uint tap = 0; tap < 4u; ++tap) {{
            uint r = t + tap;
            float hk = r < 3u ? float(ctx[ck * 3u + r]) : float(proj[(r - 3u) * CH + ck]);
            rk = rk + hk * float(conv_w[ck * 4u + tap]);
        }}
        float k = float(bfloat16_t(rk * (1.0f / (1.0f + metal::exp(-rk)))));
        float sk = simd_sum(k * k);
        if (lane == 0u) red[warp] = sk;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float nk = red[0] + red[1] + red[2] + red[3];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ks[tid] = float(bfloat16_t(k * metal::rsqrt(nk + EPS)));
        if (chunk == 0u) {{
            float4 v4;
            for (uint j = 0; j < 4u; ++j) {{
                uint cv = 2u * KH * 128u + h * 128u + col4 * 4u + j;
                float rv = 0.0f;
                for (uint tap = 0; tap < 4u; ++tap) {{
                    uint r = t + tap;
                    float hv = r < 3u ? float(ctx[cv * 3u + r]) : float(proj[(r - 3u) * CH + cv]);
                    rv = rv + hv * float(conv_w[cv * 4u + tap]);
                }}
                v4[j] = float(bfloat16_t(rv * (1.0f / (1.0f + metal::exp(-rv)))));
            }}
            part[c4_local] = v4;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 v_col = part[c4_local];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float ap_v = float(a_proj[t * VH + h]) + dtb;
        float sp = ap_v > 20.0f ? ap_v : metal::log(1.0f + metal::exp(ap_v));
        float g = -metal::exp(a_log) * sp;
        float beta = 1.0f / (1.0f + metal::exp(-float(b_proj[t * VH + h])));
        float dec = metal::exp(g);

        float4 pred_p = float4(0.0f);
        for (uint r = 0; r < {_ROWS_PER}u; ++r) pred_p += ks[r0 + r] * (dec * sc[r]);
        part[chunk * {_COLS4_PER}u + c4_local] = pred_p;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 pred = float4(0.0f);
        for (uint c = 0; c < {_CHUNKS}u; ++c) pred += part[c * {_COLS4_PER}u + c4_local];
        float4 delta = beta * (v_col - pred);

        for (uint r = 0; r < {_ROWS_PER}u; ++r) {{
            sc[r] = dec * sc[r] + ks[r0 + r] * delta;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    for (uint r = 0; r < {_ROWS_PER}u; ++r) s_out4[s_base4 + r * 32u] = sc[r];
"""


_stage1_nocap: Any = None
_stage1_state_only: Any = None
_stage1_capture: dict[int, Any] = {}
_stage2: Any = None
_solve_tril_simd: Any = None
_solve_tril_tg: Any = None
_consts_cache: dict[float, mx.array] = {}


def _get_consts(eps: float) -> mx.array:
    c = _consts_cache.get(eps)
    if c is None:
        c = mx.array([eps, DIM ** -0.5], dtype=mx.float32)
        _consts_cache[eps] = c
    return c


def _get_stage2() -> Any:
    global _stage2
    if _stage2 is None:
        _stage2 = mx.fast.metal_kernel(
            name="vt_gdn_norm_gate",
            input_names=["o_in", "z", "norm_w", "consts"],
            output_names=["y"],
            source=_STAGE2_SOURCE,
        )
    return _stage2


def _get_stage1(capture_n: int) -> Any:
    global _stage1_nocap
    if capture_n == 0:
        if _stage1_nocap is None:
            _stage1_nocap = mx.fast.metal_kernel(
                name="vt_gdn_f4_t4",
                input_names=["proj", "ctx", "conv_w", "a_proj", "b_proj", "A_log", "dt_bias", "s_in", "consts"],
                output_names=["o_out", "s_out"],
                source=_build_stage1_source(0),
            )
        return _stage1_nocap
    k = _stage1_capture.get(capture_n)
    if k is None:
        k = mx.fast.metal_kernel(
            name=f"vt_gdn_f4_t4_cap{capture_n}",
            input_names=["proj", "ctx", "conv_w", "a_proj", "b_proj", "A_log", "dt_bias", "s_in", "consts"],
            output_names=["o_out"] + [f"s{t}" for t in range(capture_n)],
            source=_build_stage1_source(capture_n),
        )
        _stage1_capture[capture_n] = k
    return k


def supported(n: int, key_dim: int, value_dim: int) -> bool:
    """この kernel で計算できる形か（1〜MAX_ROWS 行、key・value の head 次元が 128）。"""
    return 1 <= n <= MAX_ROWS and key_dim == DIM and value_dim == DIM


def gdn_fused(proj: mx.array, ctx: mx.array, conv_w: mx.array, a_proj: mx.array, b_proj: mx.array, z: mx.array,
              a_log: mx.array, dt_bias: mx.array, norm_w: mx.array, s_in: mx.array, *, key_heads: int, eps: float
              ) -> tuple[mx.array, mx.array]:
    """(y BF16[N, VH·128], S FP32[VH,128,128]) を返す。入力の形は `MLXBackend.gdn` の中間値と同じ。"""
    n, channels = proj.shape
    vh = s_in.shape[0]
    if not supported(n, s_in.shape[1], s_in.shape[2]) or channels != 2 * key_heads * DIM + vh * DIM:
        raise ValueError("gdn_fused: unsupported shape")
    consts = _get_consts(eps)
    s1 = _get_stage1(0)
    s2 = _get_stage2()
    o_raw, s_out = s1(
        inputs=[mx.contiguous(proj), mx.contiguous(ctx), mx.contiguous(conv_w), mx.contiguous(a_proj),
                mx.contiguous(b_proj), a_log, dt_bias, mx.contiguous(s_in), consts],
        template=[("N", n), ("CH", channels), ("VH", vh), ("KH", key_heads)],
        grid=(vh * DIM, _TILES, 1), threadgroup=(DIM, 1, 1),
        output_shapes=[(n, vh * DIM), tuple(s_in.shape)], output_dtypes=[mx.bfloat16, mx.float32],
    )
    y: mx.array = s2(
        inputs=[o_raw, mx.contiguous(z), norm_w, consts],
        grid=(n * vh * DIM, 1, 1), threadgroup=(DIM, 1, 1),
        output_shapes=[(n, vh * DIM)], output_dtypes=[mx.bfloat16],
    )[0]
    return y, s_out


def gdn_advance_state(proj: mx.array, ctx: mx.array, conv_w: mx.array, a_proj: mx.array, b_proj: mx.array,
                      a_log: mx.array, dt_bias: mx.array, s_in: mx.array, *, key_heads: int, eps: float) -> mx.array:
    """部分採用（k < N）時の遅延状態復元: k ステップ後の `S` だけを `gdn_fused_capture` の `s[k-1]` と bit 一致で返す。"""
    global _stage1_state_only
    n, channels = proj.shape
    vh = s_in.shape[0]
    if not supported(n, s_in.shape[1], s_in.shape[2]) or channels != 2 * key_heads * DIM + vh * DIM:
        raise ValueError("gdn_advance_state: unsupported shape")
    if _stage1_state_only is None:
        _stage1_state_only = mx.fast.metal_kernel(
            name="vt_gdn_f4_t4_state_only",
            input_names=["proj", "ctx", "conv_w", "a_proj", "b_proj", "A_log", "dt_bias", "s_in", "consts"],
            output_names=["s_out"],
            source=_build_stage1_state_only_source(),
        )
    consts = _get_consts(eps)
    s_out: mx.array = _stage1_state_only(
        inputs=[mx.contiguous(proj), mx.contiguous(ctx), mx.contiguous(conv_w), mx.contiguous(a_proj),
                mx.contiguous(b_proj), a_log, dt_bias, mx.contiguous(s_in), consts],
        template=[("N", n), ("CH", channels), ("VH", vh), ("KH", key_heads)],
        grid=(vh * DIM, _TILES, 1), threadgroup=(DIM, 1, 1),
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
    s1 = _get_stage1(n)
    s2 = _get_stage2()
    s_shape = tuple(s_in.shape)
    outs: list[mx.array] = s1(
        inputs=[mx.contiguous(proj), mx.contiguous(ctx), mx.contiguous(conv_w), mx.contiguous(a_proj),
                mx.contiguous(b_proj), a_log, dt_bias, mx.contiguous(s_in), consts],
        template=[("N", n), ("CH", channels), ("VH", vh), ("KH", key_heads)],
        grid=(vh * DIM, _TILES, 1), threadgroup=(DIM, 1, 1),
        output_shapes=[(n, vh * DIM)] + [s_shape] * n, output_dtypes=[mx.bfloat16] + [mx.float32] * n,
    )
    y: mx.array = s2(
        inputs=[outs[0], mx.contiguous(z), norm_w, consts],
        grid=(n * vh * DIM, 1, 1), threadgroup=(DIM, 1, 1),
        output_shapes=[(n, vh * DIM)], output_dtypes=[mx.bfloat16],
    )[0]
    return y, outs[1:]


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


__all__ = ["MAX_ROWS", "gdn_fused", "gdn_fused_capture", "gdn_solve_tril", "supported"]
