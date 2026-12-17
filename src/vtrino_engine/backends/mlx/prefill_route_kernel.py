"""Exact Metal GPU prefill routing kernels for MLX (E=512, TOP_K=10, selection='refill').

Splits prefill routing across two atomic-free SIMD-group kernels so the full
`[N, 512]` router logits stay on GPU instead of copying ~4.7 MB/layer to CPU:

1. `vt_prefill_top10`: One 32-thread SIMD group per token row computes exact
   `(value desc, id asc)` top-10 IDs/values and checks finiteness across all 512
   experts, returning only `[N, 10]` (~184 KB for N=2309).
2. Host computes exact FP64 demand `bincount`, selects up to `prefill_cap` loads
   plus any forced top-1 rescues, and builds the 512-byte `pool_u8` mask.
3. `vt_prefill_refill`: Reuses the GPU-resident `[N, 512]` logits directly with
   `pool_u8` to compute exact refill top-10 IDs, FP32 softmax weights, and per-row
   refilled counts in one launch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import numpy as np

EXPERTS = 512
TOP_K = 10
MIN_GPU_ROWS = 16

_SRC_PREFILL_TOP10 = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint warp = tid >> 5u;
    uint lane = tid & 31u;
    uint n_rows = uint(logits_shape[0]);
    uint row = threadgroup_position_in_grid.y * 4u + warp;
    if (row >= n_rows) return;

    ulong row_off = (ulong)row * 512u;
    float vals[16];
    bool bad = false;
    #pragma unroll
    for (uint r = 0u; r < 16u; ++r) {
        float v = float(logits[row_off + lane + (r << 5u)]);
        if (!metal::isfinite(v)) bad = true;
        vals[r] = v;
    }
    bool row_bad = simd_any(bad);
    if (lane == 0u) bad_rows[row] = row_bad ? 1u : 0u;
    if (row_bad) return;

    uint picked = 0u;
    ulong out_off = (ulong)row * 10u;
    for (uint k = 0u; k < 10u; ++k) {
        float bv = -INFINITY;
        int bi = 1000000;
        #pragma unroll
        for (uint r = 0u; r < 16u; ++r) {
            if ((picked & (1u << r)) == 0u) {
                float v = vals[r];
                int eid = int(lane + (r << 5u));
                if (v > bv || (v == bv && eid < bi)) { bv = v; bi = eid; }
            }
        }
        #pragma unroll
        for (uint off = 16u; off >= 1u; off >>= 1u) {
            float ov = simd_shuffle_xor(bv, off);
            int oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((bi & 31) == int(lane)) {
            picked |= (1u << uint(bi >> 5));
        }
        if (lane == 0u) {
            out_ids[out_off + k] = bi;
            out_vals[out_off + k] = bv;
        }
    }
"""

_SRC_PREFILL_REFILL = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint warp = tid >> 5u;
    uint lane = tid & 31u;
    uint n_rows = uint(logits_shape[0]);
    uint row = threadgroup_position_in_grid.y * 4u + warp;
    if (row >= n_rows) return;

    ulong out_off = (ulong)row * 10u;
    int bef_id = (lane < 10u) ? before_ids[out_off + lane] : 0;
    bool lane_kept = (lane >= 10u) || (pool_u8[bef_id] != 0u);
    if (simd_all(lane_kept)) {
        float bv = (lane < 10u) ? before_vals[out_off + lane] : 0.0f;
        float rmax = simd_broadcast(bv, 0u);
        float ev = (lane < 10u) ? metal::exp(bv - rmax) : 0.0f;
        float esum = simd_sum(ev);
        if (lane < 10u) {
            out_ids[out_off + lane] = bef_id;
            out_weights[out_off + lane] = ev / esum;
        }
        if (lane == 0u) row_refilled[row] = 0u;
        return;
    }

    ulong row_off = (ulong)row * 512u;
    float vals[16];
    #pragma unroll
    for (uint r = 0u; r < 16u; ++r) {
        uint eid = lane + (r << 5u);
        vals[r] = (pool_u8[eid] != 0u) ? float(logits[row_off + eid]) : -INFINITY;
    }

    uint picked = 0u;
    int my_id = 0;
    float my_val = 0.0f;
    for (uint k = 0u; k < 10u; ++k) {
        float bv = -INFINITY;
        int bi = 1000000;
        #pragma unroll
        for (uint r = 0u; r < 16u; ++r) {
            if ((picked & (1u << r)) == 0u) {
                float v = vals[r];
                int eid = int(lane + (r << 5u));
                if (v > bv || (v == bv && eid < bi)) { bv = v; bi = eid; }
            }
        }
        #pragma unroll
        for (uint off = 16u; off >= 1u; off >>= 1u) {
            float ov = simd_shuffle_xor(bv, off);
            int oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((bi & 31) == int(lane)) {
            picked |= (1u << uint(bi >> 5));
        }
        if (lane == k) {
            my_id = bi;
            my_val = bv;
        }
    }

    float rmax = simd_broadcast(my_val, 0u);
    float ev = (lane < 10u) ? metal::exp(my_val - rmax) : 0.0f;
    float esum = simd_sum(ev);

    bool in_top = false;
    #pragma unroll
    for (uint b = 0u; b < 10u; ++b) {
        int b_eid = simd_broadcast(bef_id, b);
        if (lane < 10u && my_id == b_eid) in_top = true;
    }
    uint ref_cnt = simd_sum((lane < 10u && !in_top) ? 1u : 0u);
    if (lane == 0u) row_refilled[row] = ref_cnt;
    if (lane < 10u) {
        out_ids[out_off + lane] = my_id;
        out_weights[out_off + lane] = ev / esum;
    }
"""

_k_top10: Any = None
_k_refill: Any = None


@dataclass(frozen=True)
class PrefillRouteSummary:
    """Compact summary returned by GPU prefill routing (O(1) stats update without per-token Python tuples)."""

    ids: np.ndarray
    weights: np.ndarray
    loads: tuple[int, ...]
    kept: tuple[int, ...]
    n_tokens: int
    forced_sum: int
    hits_sum: int
    misses_sum: int
    dropped_sum: float
    refilled_sum: int
    is_summary: bool = True


def supported(n: int, e: int, dtype: Any, selection: str) -> bool:
    """Return True when Metal GPU prefill routing can handle this shape and policy."""
    return (
        mx.default_device().type == mx.DeviceType.gpu
        and n >= MIN_GPU_ROWS
        and e == EXPERTS
        and dtype in (mx.float32, mx.bfloat16)
        and selection == "refill"
    )


def run_prefill_route_metal(
    logits: mx.array,
    res_mask: np.ndarray,
    *,
    prefill_cap: int,
    extra_eval: tuple[mx.array, ...] = (),
) -> tuple[PrefillRouteSummary, np.ndarray, np.ndarray] | None:
    """Execute exact prefill routing on Metal GPU; returns `(summary, before_i64, top_vals_f32)` or `None` to fallback."""
    global _k_top10, _k_refill
    if _k_top10 is None:
        _k_top10 = mx.fast.metal_kernel(
            name="vt_prefill_top10_v1",
            input_names=["logits"],
            output_names=["out_ids", "out_vals", "bad_rows"],
            source=_SRC_PREFILL_TOP10,
        )
        _k_refill = mx.fast.metal_kernel(
            name="vt_prefill_refill_v1",
            input_names=["logits", "pool_u8", "before_ids", "before_vals"],
            output_names=["out_ids", "out_weights", "row_refilled"],
            source=_SRC_PREFILL_REFILL,
        )

    n = int(logits.shape[0])
    lg_c = mx.contiguous(logits)
    gy = (n + 3) // 4
    bef_mx, topv_mx, bad_rows_mx = _k_top10(
        inputs=[lg_c],
        template=[("InT", lg_c.dtype)],
        grid=(128, gy, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n, TOP_K), (n, TOP_K), (n,)],
        output_dtypes=[mx.int32, mx.float32, mx.uint32],
    )
    has_bad_mx = mx.any(bad_rows_mx != 0)
    if extra_eval:
        mx.eval(bef_mx, topv_mx, has_bad_mx, *extra_eval)
    else:
        mx.eval(bef_mx, topv_mx, has_bad_mx)
    if bool(has_bad_mx.item()):
        return None

    before_i32 = np.array(bef_mx, dtype=np.int32, copy=False)
    before_i64 = before_i32.astype(np.int64)
    top_vals = np.array(topv_mx, dtype=np.float32, copy=False)

    e_top = np.exp(top_vals - top_vals[:, :1])
    original = (e_top / e_top.sum(axis=-1, keepdims=True)).astype(np.float32, copy=False)
    demand = np.bincount(
        before_i32.reshape(-1),
        weights=original.reshape(-1).astype(np.float64),
        minlength=EXPERTS,
    )
    res_b = np.asarray(res_mask, dtype=bool)
    out_ids = np.flatnonzero(~res_b & (demand > 0.0))
    if out_ids.size > prefill_cap:
        ord_out = np.argsort(-demand[out_ids], kind="stable")
        loads_arr = out_ids[ord_out[:prefill_cap]]
    else:
        loads_arr = out_ids
    loads_set = {int(v) for v in loads_arr.tolist()}
    pool = res_b.copy()
    if loads_arr.size:
        pool[loads_arr] = True
    in_pool = pool[before_i32]
    forced = ~in_pool.any(axis=1)
    forced_sum = int(forced.sum())
    if forced_sum > 0:
        in_pool = in_pool.copy()
        for row in np.flatnonzero(forced).tolist():
            top1 = int(before_i32[row, 0])
            loads_set.add(top1)
            pool[top1] = True
            in_pool[row, 0] = True

    if int(pool.sum()) < TOP_K:
        return None

    dropped_sum = float((original * ~in_pool).sum(axis=1, dtype=np.float32).sum(dtype=np.float64))
    res_bef = res_b[before_i32]
    hits_sum = int((res_bef & in_pool).sum())
    misses_sum = int((~res_bef).sum())
    loads_t = tuple(sorted(loads_set))

    if bool(in_pool.all()):
        kept_t = tuple(int(e) for e in np.flatnonzero(np.bincount(before_i32.reshape(-1), minlength=EXPERTS)).tolist())
        return (
            PrefillRouteSummary(
                ids=before_i64,
                weights=original,
                loads=loads_t,
                kept=kept_t,
                n_tokens=n,
                forced_sum=forced_sum,
                hits_sum=hits_sum,
                misses_sum=misses_sum,
                dropped_sum=dropped_sum,
                refilled_sum=0,
            ),
            before_i64,
            top_vals,
        )

    pool_mx = mx.array(pool.astype(np.uint8, copy=False))
    ids_mx, w_mx, row_ref_mx = _k_refill(
        inputs=[lg_c, pool_mx, bef_mx, topv_mx],
        template=[("InT", lg_c.dtype)],
        grid=(128, gy, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n, TOP_K), (n, TOP_K), (n,)],
        output_dtypes=[mx.int32, mx.float32, mx.uint32],
    )
    ref_tot_mx = mx.sum(row_ref_mx)
    mx.eval(ids_mx, w_mx, ref_tot_mx)
    ids_i32 = np.array(ids_mx, dtype=np.int32, copy=False)
    ids_np = ids_i32.astype(np.int64)
    weights_np = np.array(w_mx, dtype=np.float32, copy=False)
    kept_t = tuple(int(e) for e in np.flatnonzero(np.bincount(ids_i32.reshape(-1), minlength=EXPERTS)).tolist())
    refilled_sum = int(np.array(ref_tot_mx, dtype=np.int64).item())

    return (
        PrefillRouteSummary(
            ids=ids_np,
            weights=weights_np,
            loads=loads_t,
            kept=kept_t,
            n_tokens=n,
            forced_sum=forced_sum,
            hits_sum=hits_sum,
            misses_sum=misses_sum,
            dropped_sum=dropped_sum,
            refilled_sum=refilled_sum,
        ),
        before_i64,
        top_vals,
    )


__all__ = ["MIN_GPU_ROWS", "PrefillRouteSummary", "run_prefill_route_metal", "supported"]
