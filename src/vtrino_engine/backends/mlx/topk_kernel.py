"""MLX 用の 2-pass 厳密 top-k Metal カーネル（`V >= 2048`, `K <= 128` 向け）。

`mx.argpartition` は `[N, 248320]` の `uint64` 全域に対して多段の global memory パスを走るため
Apple M4 で 4.0〜4.6 ms/回 を要する。本カーネルは以下の 2 パス（同一 command buffer・中間同期なし）で
`~0.4 ms/回`（約 10 倍高速）かつ `(値降順, ID昇順)` の完全 bit 一致を実現する:

1. `vt_topk_block_max`: 行を `B_BLOCKS = 256` ブロックに分割し、各ブロック最大値 `bmax[N, 256]` と
   NaN 検出フラグ `bnan[N, 256]` を算出する。
2. `thresh = sort(bmax)[:, B_BLOCKS - K]`（少なくとも K 個のブロックが `>= thresh` を含むため、
   真の全体 K 位は数学的に必ず `>= thresh`）。
3. `vt_topk_filter`: `bmax[row, blk] < thresh[row]` のブロックを即座にスキップし、残る少数ブロックから
   `v >= thresh[row]` の要素だけ `(val, idx)` へ収集する（通常 25〜100 件/行）。
4. NaN 検出時や極端な大量同点（`count > CAP`）時は `None` を返し、呼出側が従来の厳密経路へフォールバックする。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import mlx.core as mx
import numpy as np

B_BLOCKS = 256
CAP = 1024
MAX_K = 128
MAX_ROWS = 16
MIN_VOCAB = 2048

_SRC_PASS1 = r"""
    uint blk = threadgroup_position_in_grid.x;
    uint row = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = tid & 31u;
    uint warp = tid >> 5u;
    uint v_len = uint(V);
    uint chunk = (v_len + uint(B_BLOCKS) - 1u) / uint(B_BLOCKS);
    uint lo = blk * chunk;
    uint hi = min(lo + chunk, v_len);
    const device InT* xr = x + (ulong)row * v_len;
    float m = -INFINITY;
    bool nan_seen = false;
    for (uint i = lo + tid; i < hi; i += 128u) {
        float v = float(xr[i]);
        if (metal::isnan(v)) nan_seen = true;
        else if (v > m) m = v;
    }
    m = simd_max(m);
    bool w_nan = simd_any(nan_seen);
    threadgroup float sm[4];
    threadgroup uint sn[4];
    if (lane == 0u) { sm[warp] = m; sn[warp] = w_nan ? 1u : 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        bmax[row * uint(B_BLOCKS) + blk] = max(max(sm[0], sm[1]), max(sm[2], sm[3]));
        bnan[row * uint(B_BLOCKS) + blk] = sn[0] | sn[1] | sn[2] | sn[3];
    }
"""

_SRC_PASS2 = r"""
    uint blk = threadgroup_position_in_grid.x;
    uint row = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    float thr = thresh[row];
    if (bmax[row * uint(B_BLOCKS) + blk] < thr) return;
    uint v_len = uint(V);
    uint chunk = (v_len + uint(B_BLOCKS) - 1u) / uint(B_BLOCKS);
    uint lo = blk * chunk;
    uint hi = min(lo + chunk, v_len);
    const device InT* xr = x + (ulong)row * v_len;
    for (uint i = lo + tid; i < hi; i += 128u) {
        float v = float(xr[i]);
        if (v >= thr) {
            uint pos = atomic_fetch_add_explicit(&counts[row], 1u, memory_order_relaxed);
            if (pos < uint(CAP)) {
                uint off = row * uint(CAP) + pos;
                atomic_store_explicit(&out_val[off], as_type<uint>(v + 0.0f), memory_order_relaxed);
                atomic_store_explicit(&out_idx[off], i, memory_order_relaxed);
            }
        }
    }
"""

_k_p1: Any = None
_k_p2: Any = None


def supported(n: int, vocab: int, k: int, dtype: Any) -> bool:
    """2-pass Metal top-k が使える形状・dtype か判定する。"""
    return (
        mx.default_device().type == mx.DeviceType.gpu
        and 1 <= n <= MAX_ROWS
        and vocab >= MIN_VOCAB
        and 1 <= k <= MAX_K
        and dtype in (mx.bfloat16, mx.float32)
    )


def build_topk_candidates(logits: mx.array, k: int) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """2-pass 厳密 top-k の遅延 MLX グラフ `(out_val_u32, out_idx_u32, counts_u32, has_nan)` を組み立てる。"""
    global _k_p1, _k_p2
    if _k_p1 is None:
        _k_p1 = mx.fast.metal_kernel(
            name="vt_topk_block_max",
            input_names=["x"],
            output_names=["bmax", "bnan"],
            source=_SRC_PASS1,
        )
        _k_p2 = mx.fast.metal_kernel(
            name="vt_topk_filter",
            input_names=["x", "bmax", "thresh"],
            output_names=["out_val", "out_idx", "counts"],
            source=_SRC_PASS2,
            atomic_outputs=True,
        )
    n, v = int(logits.shape[0]), int(logits.shape[1])
    xc = mx.contiguous(logits)
    bmax, bnan = _k_p1(
        inputs=[xc],
        template=[("V", v), ("B_BLOCKS", B_BLOCKS), ("InT", xc.dtype)],
        grid=(128 * B_BLOCKS, n, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n, B_BLOCKS), (n, B_BLOCKS)],
        output_dtypes=[mx.float32, mx.uint32],
    )
    thresh = mx.sort(bmax, axis=-1)[:, B_BLOCKS - k]
    has_nan = mx.any(bnan != 0)
    out_val, out_idx, counts = _k_p2(
        inputs=[xc, bmax, thresh],
        template=[("V", v), ("B_BLOCKS", B_BLOCKS), ("CAP", CAP), ("InT", xc.dtype)],
        grid=(128 * B_BLOCKS, n, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n, CAP), (n, CAP), (n,)],
        output_dtypes=[mx.uint32, mx.uint32, mx.uint32],
        init_value=0,
    )
    return out_val, out_idx, counts, has_nan


def finalize_topk_candidates(
    out_val: mx.array,
    out_idx: mx.array,
    counts: mx.array,
    has_nan: mx.array,
    k: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """評価済み候補から `(cand int64[N, K], vals float32[N, K])`（値降順・同点 ID 昇順）を確定する。

    NaN 検出時や候補数超過（`> CAP`）時は `None` を返し、呼出側がフォールバックする。
    """
    if bool(has_nan.item()):
        return None
    cnt_np = np.array(counts, dtype=np.int64)
    if int(cnt_np.max()) > CAP or int(cnt_np.min()) < k:
        return None
    val_np = np.array(out_val, dtype=np.uint32).view(np.float32)
    idx_np = np.array(out_idx, dtype=np.uint32)
    n = int(cnt_np.shape[0])
    cand = np.empty((n, k), dtype=np.int64)
    vals = np.empty((n, k), dtype=np.float32)
    for r in range(n):
        c = int(cnt_np[r])
        vs = val_np[r, :c]
        ix = idx_np[r, :c].astype(np.int64)
        order = np.lexsort((ix, -vs))[:k]
        cand[r] = ix[order]
        vals[r] = vs[order]
    return cand, vals


def topk_exact_rows(
    logits: mx.array,
    k: int,
    *,
    extra_eval: Sequence[mx.array] = (),
) -> tuple[np.ndarray, np.ndarray] | None:
    """`logits[N, V]` の厳密 top-k `(cand int64[N, K], vals float32[N, K])` を 1 回の GPU 同期で返す。"""
    if logits.ndim != 2:
        return None
    n, v = int(logits.shape[0]), int(logits.shape[1])
    if not supported(n, v, k, logits.dtype):
        return None
    out_val, out_idx, counts, has_nan = build_topk_candidates(logits, k)
    if extra_eval:
        mx.eval(out_val, out_idx, counts, has_nan, *extra_eval)
    else:
        mx.eval(out_val, out_idx, counts, has_nan)
    return finalize_topk_candidates(out_val, out_idx, counts, has_nan, k)


__all__ = [
    "B_BLOCKS",
    "CAP",
    "MAX_K",
    "build_topk_candidates",
    "finalize_topk_candidates",
    "supported",
    "topk_exact_rows",
]
