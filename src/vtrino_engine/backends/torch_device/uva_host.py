"""E-H24 C: RAM 段の expert の host の buffer を pinned に登録し、GPU が UVA で直接読めるようにする（PCIe share）。

- 登録は `cudaHostRegister`（mapped・portable）。登録した buffer は、UVA の系では host の address のまま device の kernel から読める
  （起動時の `self_test` で、登録した buffer を kernel で読んで値を確かめる。読めなければ BLOCK）。
- buffer の寿命: 登録は buffer（numpy の ndarray）ごとに 1 回。buffer が解放される時（`weakref.finalize`。ndarray の data の解放より先に
  呼ばれる）に登録を外す。常駐の buffer は使い回し（`SourceDynamicResident._spare`）で循環するので、登録は新しく確保した時だけ。
- 重みの先頭は、基準の pinned tensor（`base`）の先頭からの byte の差で kernel に渡す（`fused_pairs_cuda(addr=...)`）。
"""

from __future__ import annotations

try:
    import triton.language as tl  # type: ignore[import-not-found, unused-ignore]
except ImportError:
    tl = None  # type: ignore[assignment, unused-ignore]

import weakref
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
import torch

from vtrino_engine.errors import BlockError

HOST_REGISTER_PORTABLE = 1
HOST_REGISTER_MAPPED = 2


def _cudart_register() -> tuple[Callable[[int, int, int], Any], Callable[[int], Any]]:
    """`cudaHostRegister`・`cudaHostUnregister`（torch の cudart の口）。無ければ BLOCK。"""
    rt: Any = torch.cuda.cudart()  # type: ignore[no-untyped-call]
    reg = getattr(rt, "cudaHostRegister", None)
    unreg = getattr(rt, "cudaHostUnregister", None)
    if reg is None or unreg is None:
        raise BlockError("BLOCK PCIe share needs cudaHostRegister/cudaHostUnregister from torch.cuda.cudart()")
    return reg, unreg


def _code(result: Any) -> int:
    """cudart の戻り（enum か int か tuple）を整数のエラーコードにする。"""
    if isinstance(result, tuple):
        result = result[0]
    return int(getattr(result, "value", result))


class UvaRegistry:
    """host の ndarray を pinned に登録する帳簿。`ensure` は未登録の buffer だけを登録する。

    register・unregister は差し替えられる（CPU のテストは偽の関数で帳簿だけを検査する）。
    """

    def __init__(self, *, register: Callable[[int, int, int], Any] | None = None,
                 unregister: Callable[[int], Any] | None = None) -> None:
        if register is None or unregister is None:
            register, unregister = _cudart_register()
        self._register = register
        self._unregister = unregister
        self._live: dict[int, int] = {}  # address → bytes
        self.registered = 0
        self.unregistered = 0

    def is_registered(self, arr: np.ndarray) -> bool:
        """buffer の先頭が登録済みか。"""
        return int(arr.ctypes.data) in self._live

    def ensure(self, arrays: Iterable[np.ndarray]) -> int:
        """未登録の buffer を登録する（戻りは新しく登録した数）。uint8 の 1 次元で連続でない buffer は BLOCK。"""
        added = 0
        for arr in arrays:
            if not isinstance(arr, np.ndarray) or arr.dtype != np.uint8 or arr.ndim != 1 or not arr.flags.c_contiguous:
                raise BlockError("BLOCK PCIe share registers contiguous uint8[expert_bytes] host buffers only")
            addr, nbytes = int(arr.ctypes.data), int(arr.nbytes)
            if addr in self._live:
                continue
            code = _code(self._register(addr, nbytes, HOST_REGISTER_PORTABLE | HOST_REGISTER_MAPPED))
            if code != 0:
                raise BlockError(f"BLOCK cudaHostRegister failed (code {code}) for a {nbytes}-byte expert buffer")
            self._live[addr] = nbytes
            self.registered += 1
            added += 1
            owner = arr if arr.base is None else arr.base
            weakref.finalize(owner, self._release, addr)
        return added

    def _release(self, addr: int) -> None:
        """buffer の解放の前に登録を外す（finalize から）。"""
        if self._live.pop(addr, None) is None:
            return
        self._unregister(addr)
        self.unregistered += 1

    def live(self) -> int:
        """今登録している buffer の数。"""
        return len(self._live)


def pcie_select(flat: np.ndarray, share: float) -> np.ndarray:
    """(層×512＋expert) の番号のうち、PCIe share で GPU が読む分の印（決定的な hash の下位 share の割合）。

    番号ごとの印は block・turn に依らず同じ（同じ expert はいつも同じ側）。share は 0 以上 1 以下。
    """
    if not 0.0 <= share <= 1.0:
        raise BlockError(f"BLOCK pcie_share must be within [0, 1] (got {share})")
    h = (flat.astype(np.uint64) * np.uint64(2654435761)) & np.uint64(0xFFFFFFFF)
    return h < np.uint64(int(share * 4294967296.0))


def self_test(device: torch.device, registry: UvaRegistry, base: torch.Tensor) -> None:
    """登録した buffer を、基準の tensor からの byte の差で device の kernel が読めることを確かめる（読めなければ BLOCK）。"""
    import triton  # type: ignore[import-not-found, unused-ignore]
    import triton.language as tl  # type: ignore[import-not-found, unused-ignore]

    @triton.jit  # type: ignore[untyped-decorator, unused-ignore]
    def read(base_ptr, off_ptr, out_ptr, N: tl.constexpr):  # type: ignore[no-untyped-def, unused-ignore]
        o = tl.arange(0, N)
        src = base_ptr + tl.load(off_ptr)
        tl.store(out_ptr + o, tl.load(src + o))

    probe = np.arange(256, dtype=np.uint8)[::-1].copy()
    registry.ensure([probe])
    off = torch.tensor([int(probe.ctypes.data) - int(base.data_ptr())], dtype=torch.int64, device=device)
    out = torch.zeros(256, dtype=torch.uint8, device=device)
    read[(1,)](base, off, out, N=256)
    got = out.cpu().numpy()
    if not np.array_equal(got, probe):
        raise BlockError("BLOCK the GPU cannot read registered host memory at its host address (UVA); PCIe share is unavailable")
    del probe


_COPY: dict[str, Any] = {}


def _copy_kernel() -> Any:
    got = _COPY.get("rows")
    if got is not None:
        return got
    import triton  # type: ignore[import-not-found, unused-ignore]
    import triton.language as tl  # type: ignore[import-not-found, unused-ignore]

    @triton.jit  # type: ignore[untyped-decorator, unused-ignore]
    def copy_rows(dev_ptr, rows_ptr, base_ptr, offs_ptr, ROW_WORDS: tl.constexpr, BLOCK: tl.constexpr,  # type: ignore[no-untyped-def, unused-ignore]
                  TO_HOST: tl.constexpr):
        i = tl.program_id(0)
        c = tl.program_id(1).to(tl.int64)
        row = tl.load(rows_ptr + i)
        off = tl.load(offs_ptr + i)
        o = c * BLOCK + tl.arange(0, BLOCK)
        m = o < ROW_WORDS
        if TO_HOST:
            tl.store(base_ptr + off + o, tl.load(dev_ptr + row * ROW_WORDS + o, mask=m), mask=m)
        else:
            tl.store(dev_ptr + row * ROW_WORDS + o, tl.load(base_ptr + off + o, mask=m), mask=m)

    _COPY["rows"] = copy_rows
    return copy_rows


def copy_rows_uva(buffer: torch.Tensor, rows: list[int], base: torch.Tensor, addresses: list[int], *, to_host: bool) -> None:
    """E-H24 A: device の行（buffer[rows]）と、登録済みの host の buffer（先頭 address）の間を UVA の kernel で写す（今の stream）。

    to_host=True は device → host（GPU 段から外す expert の bytes）、False は host → device（入れる expert）。host は待たない。
    行の bytes は 8 の倍数、host の address は 8 byte 境界（numpy の確保）でなければ BLOCK。
    """
    if not rows:
        return
    row_bytes = int(buffer.shape[1])
    base_addr = int(base.data_ptr())
    if row_bytes % 8 or base_addr % 8 or any(a % 8 for a in addresses) or len(rows) != len(addresses):
        raise BlockError("BLOCK UVA row copy needs 8-byte aligned rows and host buffers")
    dev = buffer.device
    rows_t = torch.tensor(rows, dtype=torch.int64, device=dev)
    offs_t = torch.tensor([(a - base_addr) // 8 for a in addresses], dtype=torch.int64, device=dev)
    words = row_bytes // 8
    block = 4096
    _copy_kernel()[(len(rows), (words + block - 1) // block)](
        buffer.view(torch.int64), rows_t, base.view(-1)[: (base.numel() // 8) * 8].view(torch.int64), offs_t,
        ROW_WORDS=words, BLOCK=block, TO_HOST=to_host, num_warps=4)


__all__ = ["UvaRegistry", "copy_rows_uva", "pcie_select", "self_test"]
