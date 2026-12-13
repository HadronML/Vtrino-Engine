"""E-H21: host の pinned の KV から、device の ID で行を引いて device へ置く（UVA、host と同期しない）。

KV を RAM に置く構成（`kv_host`）の QSA の gather は、従来は ID を host へ読み（同期）、CPU で行を引いて device へ送っていた。
検証 forward の QSA の 12 層それぞれで GPU の完了を待つことになり、3060 の py-spy で検証 forward の時間の約 45% だった
（kv_append の同期の書出しと合わせて）。ここは GPU の kernel が pinned の host memory を UVA で直接読む。値は bytes の写しなので同じ。

範囲外の ID は読まずに 0 の行にして、印（int32、0 以外が異常）を立てる。呼出し側が FiniteGuard の check_flags で forward 末に BLOCK する。
"""
from __future__ import annotations

try:
    import triton.language as tl  # type: ignore[import-not-found, unused-ignore]
except ImportError:
    tl = None  # type: ignore[assignment, unused-ignore]

from typing import Any

import torch
from torch import Tensor

from vtrino_engine.errors import BlockError

_KERNEL: dict[str, Any] = {}
UVA_MAX_IDS = 1 << 16  # これを超える ID の数（長い prefill）は従来の経路（CPU で引いてまとめて送る）


def _kernel() -> Any:
    got = _KERNEL.get("gather")
    if got is not None:
        return got
    import triton  # type: ignore[import-not-found, unused-ignore]
    import triton.language as tl  # type: ignore[import-not-found, unused-ignore]

    @triton.jit  # type: ignore[untyped-decorator, unused-ignore]
    def gather(src_ptr, ids_ptr, out_ptr, bad_ptr, rows, row_bytes, BLOCK: tl.constexpr):  # type: ignore[no-untyped-def, unused-ignore]
        p = tl.program_id(0).to(tl.int64)
        idx = tl.load(ids_ptr + p)
        ok = (idx >= 0) & (idx < rows)
        safe = tl.where(ok, idx, 0)
        if not ok:
            tl.atomic_or(bad_ptr, 1)
        for b in range(0, row_bytes, BLOCK):
            offs = b + tl.arange(0, BLOCK)
            m = offs < row_bytes
            v = tl.load(src_ptr + safe * row_bytes + offs, mask=m & ok, other=0)
            tl.store(out_ptr + p * row_bytes + offs, v, mask=m)

    _KERNEL["gather"] = gather
    return gather


def _scatter_kernel() -> Any:
    got = _KERNEL.get("scatter")
    if got is not None:
        return got
    import triton  # type: ignore[import-not-found, unused-ignore]
    import triton.language as tl  # type: ignore[import-not-found, unused-ignore]

    @triton.jit  # type: ignore[untyped-decorator, unused-ignore]
    def scatter(dst_ptr, ids_ptr, src_ptr, bad_ptr, rows, row_bytes, BLOCK: tl.constexpr):  # type: ignore[no-untyped-def, unused-ignore]
        p = tl.program_id(0).to(tl.int64)
        idx = tl.load(ids_ptr + p)
        ok = (idx >= 0) & (idx < rows)
        safe = tl.where(ok, idx, 0)
        if not ok:
            tl.atomic_or(bad_ptr, 1)
        for b in range(0, row_bytes, BLOCK):
            offs = b + tl.arange(0, BLOCK)
            m = (offs < row_bytes) & ok
            v = tl.load(src_ptr + p * row_bytes + offs, mask=m, other=0)
            tl.store(dst_ptr + safe * row_bytes + offs, v, mask=m)

    _KERNEL["scatter"] = scatter
    return scatter


def _kv_fp32_kernel() -> Any:
    got = _KERNEL.get("kv_fp32")
    if got is not None:
        return got
    import triton  # type: ignore[import-not-found, unused-ignore]
    import triton.language as tl  # type: ignore[import-not-found, unused-ignore]

    @triton.jit  # type: ignore[untyped-decorator, unused-ignore]
    def kv_fp32(k_ptr, v_ptr, vs_ptr, vg_ptr, ids_ptr, e2m1_ptr, e4m3_ptr, outk_ptr, outv_ptr, bad_ptr, rows, k_scale,  # type: ignore[no-untyped-def, unused-ignore]
                HEADS: tl.constexpr, D: tl.constexpr):
        p = tl.program_id(0).to(tl.int64)
        idx = tl.load(ids_ptr + p)
        if idx == -2:  # post_static の無効 padding 行（logits で -inf mask 済み）: PCIe UVA 読込みと VRAM 書込みをスキップ
            return
        ok = (idx >= 0) & (idx < rows)
        safe = tl.where(ok, idx, 0)
        if not ok:
            tl.atomic_or(bad_ptr, 1)
        offs = tl.arange(0, D)
        for h in tl.static_range(HEADS):
            # K: E4M3FN の code → FP32（厳密な表）× scale（FP32 の積）→ BF16 へ丸め → FP32
            code = tl.load(k_ptr + safe * (HEADS * D) + h * D + offs).to(tl.int32)
            kval = tl.load(e4m3_ptr + code)
            tl.store(outk_ptr + p * (HEADS * D) + h * D + offs, (kval * k_scale).to(tl.bfloat16).to(tl.float32))
            # V: NVFP4（E2M1 × (E4M3 × global)、BF16 へ丸め）→ FP32。`nvfp4_decode_kernel` と同じ式・同じ順
            byte = tl.load(v_ptr + safe * (HEADS * (D // 2)) + h * (D // 2) + offs // 2).to(tl.int32)
            nib = tl.where((offs % 2) == 0, byte & 15, byte >> 4)
            value = tl.load(e2m1_ptr + nib)
            sc = tl.load(vs_ptr + safe * (HEADS * (D // 16)) + h * (D // 16) + offs // 16).to(tl.int32)
            mult = tl.load(e4m3_ptr + sc) * tl.load(vg_ptr + safe * HEADS + h)
            tl.store(outv_ptr + p * (HEADS * D) + h * D + offs, (value * mult).to(tl.bfloat16).to(tl.float32))

    _KERNEL["kv_fp32"] = kv_fp32
    return kv_fp32


def kv_rows_fp32_uva(k: Tensor, v: Tensor, vs: Tensor, vg: Tensor, ids: Tensor, k_scale: float, bad: Tensor, *,
                     out: tuple[Tensor, Tensor] | None = None) -> tuple[Tensor, Tensor]:
    """E-H22: KV の code（pinned の host か同じ device）から、ids（CUDA の int64 [T]）の行の K・V を FP32 [T, kvh, d] で 1 回の kernel で作る。

    値は今の経路（`gather_rows_uva` で 4 つの buffer を引く → `bf(e4m3_decode_unchecked(k) * k_scale).float()`、
    `nvfp4_decode_rows_bf16_cuda(v, vs, vg).float()`）と bit 一致。約 11 個の kernel と、code を int64 にした中間配列をなくす。
    out（FP32 [≥T, kvh, d] の 2 つ）を渡すと、その先頭 T 行へ書いて view を返す（区間の graph が常駐の作業領域を使い回す）。
    範囲外の ID は 0 行目の値にして bad に印（呼出し側が FiniteGuard の check_flags で forward 末に BLOCK する）。
    """
    from vtrino_engine.backends.torch_device.nvfp4_triton import _tables

    for name, t in (("k", k), ("v", v), ("vs", vs), ("vg", vg)):
        # pinned の host（UVA で読む）か、同じ device の buffer（KV を GPU に置く構成）。kernel は pointer を読むだけで同じ
        if not t.is_contiguous() or not ((t.device.type == "cpu" and t.is_pinned()) or t.device == ids.device):
            raise BlockError(f"BLOCK KV decode needs a contiguous pinned-CPU or same-device source ({name})")
    if ids.device.type != "cuda" or ids.dtype != torch.int64 or ids.dim() != 1:
        raise BlockError("BLOCK UVA KV decode needs CUDA int64 ids [T]")
    rows, heads, d = (int(x) for x in k.shape)
    if (k.dtype != torch.uint8 or v.dtype != torch.uint8 or vs.dtype != torch.uint8 or vg.dtype != torch.float32
            or tuple(v.shape) != (rows, heads, d // 2) or tuple(vs.shape) != (rows, heads, d // 16) or tuple(vg.shape) != (rows, heads, 1)
            or d % 16 or d & (d - 1)):
        raise BlockError("BLOCK UVA KV decode: KV buffer layout mismatch")
    t_rows = int(ids.numel())
    if out is None:
        out_k = torch.empty((t_rows, heads, d), dtype=torch.float32, device=ids.device)
        out_v = torch.empty((t_rows, heads, d), dtype=torch.float32, device=ids.device)
    else:
        out_k, out_v = out
        for t in (out_k, out_v):
            if (t.device != ids.device or t.dtype != torch.float32 or t.dim() != 3 or int(t.shape[0]) < t_rows
                    or tuple(t.shape[1:]) != (heads, d) or not t.is_contiguous()):
                raise BlockError("BLOCK UVA KV decode: workspace layout mismatch")
    if t_rows:
        e2m1, e4m3 = _tables(ids.device)
        _kv_fp32_kernel()[(t_rows,)](k, v, vs, vg, ids.contiguous(), e2m1, e4m3, out_k, out_v, bad, rows, float(k_scale),
                                     HEADS=heads, D=d, num_warps=1)
    return out_k[:t_rows], out_v[:t_rows]


def scatter_rows_uva(dst: Tensor, ids: Tensor, src: Tensor, bad: Tensor) -> None:
    """E-H22: src（CUDA、[n, ...]）の行を、dst（pinned の CPU または同じ CUDA device、連続、[C, ...]）の行
    ids（CUDA の int64 [n]、重複なし）へ書く。

    `dst[start:start + n].copy_(src, non_blocking=True)` と同じ bytes を、行の番号を device の値で受けて書く（CUDA graph の中で
    書き先を変えられる）。範囲外の ID は書かずに bad に印（呼出し側が FiniteGuard の check_flags で forward 末に BLOCK する）。
    """
    if ids.device.type != "cuda" or ids.dtype != torch.int64 or ids.dim() != 1:
        raise BlockError("BLOCK UVA scatter needs CUDA int64 ids [n]")
    if not dst.is_contiguous() or not ((dst.device.type == "cpu" and dst.is_pinned()) or dst.device == ids.device):
        raise BlockError("BLOCK UVA scatter needs a contiguous pinned-CPU or same-device destination")
    n = int(ids.numel())
    if src.device.type != "cuda" or src.dtype != dst.dtype or tuple(src.shape) != (n, *dst.shape[1:]):
        raise BlockError("BLOCK UVA scatter needs CUDA rows with the destination row layout")
    rows = int(dst.shape[0])
    row_bytes = int(dst[0].numel()) * dst.element_size()
    if n:
        block = 256 if row_bytes > 64 else 64
        _scatter_kernel()[(n,)](dst.view(torch.uint8), ids.contiguous(), src.contiguous().view(torch.uint8), bad, rows, row_bytes,
                                BLOCK=block, num_warps=1)


def gather_rows_uva(src: Tensor, ids: Tensor, bad: Tensor) -> Tensor:
    """src（pinned の CPU、連続、[C, ...]）の行を ids（CUDA の int64 [n]）で引き、CUDA の [n, ...] を返す。範囲外は bad に印。"""
    if src.device.type != "cpu" or not src.is_pinned() or not src.is_contiguous():
        raise BlockError("BLOCK UVA gather needs a pinned contiguous CPU source")
    if ids.device.type != "cuda" or ids.dtype != torch.int64 or ids.dim() != 1:
        raise BlockError("BLOCK UVA gather needs CUDA int64 ids [n]")
    rows = int(src.shape[0])
    row_bytes = int(src[0].numel()) * src.element_size()
    n = int(ids.numel())
    out = torch.empty((n, row_bytes), dtype=torch.uint8, device=ids.device)
    if n:
        block = 256 if row_bytes > 64 else 64
        _kernel()[(n,)](src.view(torch.uint8), ids.contiguous(), out, bad, rows, row_bytes, BLOCK=block, num_warps=1)
    return out.view(src.dtype).reshape(n, *src.shape[1:])


__all__ = ["UVA_MAX_IDS", "gather_rows_uva", "kv_rows_fp32_uva", "scatter_rows_uva"]
