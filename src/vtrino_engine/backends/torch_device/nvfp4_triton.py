"""E-H20: NVFP4（E2M1 × (E4M3 × global)、BF16 へ丸め）の復元を 1 つの Triton kernel で行う（値は `ops.nvfp4_decode` と bit 一致）。

背景（h20 の 3060 実機）: drafter の草案 1 回 121ms のうち約 105ms が線形 36 本の NVFP4 の復元だった。torch の式は unpack・
table 引き・符号・scale・積・丸め・FP32 化で約 20 個の elementwise kernel と大きな中間配列を作る。

式は参照と同じ順:
- E2M1（符号つき 16 通り）と E4M3FN（256 通り、NaN の code は使わない前提）は、torch で作った厳密な FP32 の表から引く
  （exp2 等の近似を使わない）。
- mult = e4m3 × global（FP32 の積）、value = e2m1 × mult（FP32 の積）、BF16 へ round-to-nearest-even、FP32 で書く。
NaN の code の検査はしない（呼出し側が 1 回目に参照の `nvfp4_decode` で検査済みの時だけ使う）。
"""
from __future__ import annotations

try:
    import triton.language as tl  # type: ignore[import-not-found, unused-ignore]
except ImportError:
    tl = None  # type: ignore[assignment, unused-ignore]

from typing import Any

import torch
from torch import Tensor

from vtrino_engine.backends.reference.ops import E2M1_TABLE, GROUP_FP4

_TABLES: dict[torch.device, tuple[Tensor, Tensor]] = {}
_KERNEL: Any = None


def _tables(device: torch.device) -> tuple[Tensor, Tensor]:
    """E2M1 の符号つき 16 通り（code 0〜15、bit3 が符号）と E4M3FN の 256 通りの FP32 の表（device ごとに 1 回）。"""
    got = _TABLES.get(device)
    if got is None:
        mag = torch.tensor(E2M1_TABLE, dtype=torch.float32)
        e2m1 = torch.cat([mag, -mag]).to(device)  # 参照: where(code & 8, -mag, mag)。-0.0 も同じ
        codes = torch.arange(256, dtype=torch.uint8)
        e4m3 = codes.view(torch.float8_e4m3fn).float().to(device)  # NaN の code（127・255）は NaN のまま（使わない前提）
        got = (e2m1, e4m3)
        _TABLES[device] = got
    return got


def _kernel() -> Any:
    global _KERNEL
    if _KERNEL is None:
        import triton  # type: ignore[import-not-found, unused-ignore]  # CUDA extra（Linux の triton）でのみ入る
        import triton.language as tl  # type: ignore[import-not-found, unused-ignore]

        @triton.jit  # type: ignore[untyped-decorator, unused-ignore]
        def nvfp4_decode_kernel(data_ptr, block_ptr, global_ptr, e2m1_ptr, e4m3_ptr, out_ptr,  # type: ignore[no-untyped-def, unused-ignore]
                                total, k, G_ROWS: tl.constexpr, OUT_BF16: tl.constexpr, BLOCK: tl.constexpr):
            pid = tl.program_id(0)
            offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
            mask = offs < total
            row = offs // k
            col = offs - row * k
            byte = tl.load(data_ptr + row * (k // 2) + col // 2, mask=mask, other=0).to(tl.int32)
            nib = tl.where((col % 2) == 0, byte & 15, byte >> 4)
            value = tl.load(e2m1_ptr + nib, mask=mask, other=0.0)
            code = tl.load(block_ptr + row * (k // 16) + col // 16, mask=mask, other=0).to(tl.int32)
            scale = tl.load(e4m3_ptr + code, mask=mask, other=0.0)
            if G_ROWS:
                g = tl.load(global_ptr + row, mask=mask, other=1.0)  # 行ごとの global（KV の V）
            else:
                g = tl.load(global_ptr)
            mult = scale * g
            rounded = (value * mult).to(tl.bfloat16)
            if OUT_BF16:
                tl.store(out_ptr + offs, rounded, mask=mask)
            else:
                tl.store(out_ptr + offs, rounded.to(tl.float32), mask=mask)

        _KERNEL = nvfp4_decode_kernel
    return _KERNEL


def nvfp4_decode_fp32_cuda(data: Tensor, block: Tensor, global_: Tensor) -> Tensor:
    """`ops.nvfp4_decode(data, block, global_).float()` と同じ値の FP32 を 1 回の kernel で作る（CUDA、2 次元の重み）。

    data: uint8 [O, K/2]（低 nibble が偶数要素）、block: uint8 [O, K/16]（E4M3FN の code）、global_: FP32 の 1 要素。
    """
    if data.device.type != "cuda" or data.dtype != torch.uint8 or block.dtype != torch.uint8 or data.dim() != 2 or block.dim() != 2:
        raise ValueError("nvfp4_decode_fp32_cuda needs CUDA uint8 2-D data/block")
    o, half = data.shape
    k = half * 2
    if block.shape != (o, k // GROUP_FP4) or global_.numel() != 1 or global_.dtype != torch.float32:
        raise ValueError("nvfp4_decode_fp32_cuda: block/global shape or dtype mismatch")
    data = data.contiguous()
    block = block.contiguous()
    g = global_.reshape(1).to(data.device)
    e2m1, e4m3 = _tables(data.device)
    out = torch.empty((o, k), dtype=torch.float32, device=data.device)
    total = o * k
    block_elems = 1024
    grid = ((total + block_elems - 1) // block_elems,)
    _kernel()[grid](data, block, g, e2m1, e4m3, out, total, k, G_ROWS=False, OUT_BF16=False, BLOCK=block_elems)
    return out


def nvfp4_decode_rows_bf16_cuda(data: Tensor, block: Tensor, global_: Tensor) -> Tensor:
    """`ops.nvfp4_decode(data, block, global_)`（BF16）と同じ値を 1 回の kernel で（KV の V: 行ごとの global）。

    data: uint8 [..., D/2]、block: uint8 [..., D/16]、global_: FP32 [..., 1]（先頭の軸は data と同じ。行ごとに 1 個）。
    """
    if data.device.type != "cuda" or data.dtype != torch.uint8 or block.dtype != torch.uint8 or global_.dtype != torch.float32:
        raise ValueError("nvfp4_decode_rows_bf16_cuda needs CUDA uint8 data/block and FP32 global")
    lead = tuple(data.shape[:-1])
    k = int(data.shape[-1]) * 2
    if tuple(block.shape) != (*lead, k // GROUP_FP4) or tuple(global_.shape) != (*lead, 1):
        raise ValueError("nvfp4_decode_rows_bf16_cuda: block/global shape mismatch")
    rows = 1
    for d in lead:
        rows *= int(d)
    out = torch.empty((*lead, k), dtype=torch.bfloat16, device=data.device)
    total = rows * k
    if total == 0:
        return out
    e2m1, e4m3 = _tables(data.device)
    block_elems = 1024
    grid = ((total + block_elems - 1) // block_elems,)
    _kernel()[grid](data.contiguous(), block.contiguous(), global_.contiguous(), e2m1, e4m3, out, total, k, G_ROWS=True, OUT_BF16=True,
                    BLOCK=block_elems)
    return out


__all__ = ["nvfp4_decode_fp32_cuda", "nvfp4_decode_rows_bf16_cuda"]
