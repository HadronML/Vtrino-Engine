"""E-H21: host の pinned の KV から、device の ID で行を引いて device へ置く（UVA、host と同期しない）。

KV を RAM に置く構成（`kv_host`）の QSA の gather は、従来は ID を host へ読み（同期）、CPU で行を引いて device へ送っていた。
検証 forward の QSA の 12 層それぞれで GPU の完了を待つことになり、3060 の py-spy で検証 forward の時間の約 45% だった
（kv_append の同期の書出しと合わせて）。ここは GPU の kernel が pinned の host memory を UVA で直接読む。値は bytes の写しなので同じ。

範囲外の ID は読まずに 0 の行にして、印（int32、0 以外が異常）を立てる。呼出し側が FiniteGuard の check_flags で forward 末に BLOCK する。
"""
from __future__ import annotations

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


__all__ = ["UVA_MAX_IDS", "gather_rows_uva"]
