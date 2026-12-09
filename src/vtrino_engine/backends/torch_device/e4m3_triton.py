"""E4M3FN の byte → FP32 を整数演算だけで行う Triton helper（E-H8）。

背景: sm_86（RTX 3060）の Triton は `tl.float8e4nv` を扱えない（ValueError: type fp8e4nv not supported）。
そのため E4M3 の復元を型変換に頼らず、bit 演算で行う。値は E4M3FN の定義どおり:
- 指数 0 は非正規数: 値 = man × 2^-9（man は 0〜7）。
- それ以外: 値 = (1 + man/8) × 2^(exp-7)（exp は 1〜15）。f32 の bit を直接組み立てる。
- 符号は最後に掛ける（負の 0 は -0.0 になり、参照の float8 復元と bit 一致する）。

NaN code（指数 15・仮数 7）は呼出し側で読込み時に拒否済みの前提（finite code だけを渡す）。
Triton は CPU で動かないため、CPU の検査は同じ式の torch 版（e4m3_bits_to_f32_torch）で行う。
"""

from __future__ import annotations

try:
    import triton.language as tl  # type: ignore[import-not-found, unused-ignore]
except ImportError:
    tl = None  # type: ignore[assignment, unused-ignore]

from typing import Any

import torch
from torch import Tensor

_KERNEL_CACHE: dict[str, Any] = {}
_SUBNORMAL_UNIT = 2.0**-9  # E4M3 の非正規数の最小単位（指数 0 の 1 格子）


def e4m3_bits_to_f32_torch(codes: Tensor) -> Tensor:
    """uint8 の finite E4M3FN code を FP32 へ（Triton helper と同じ整数の式、CPU の検査用）。"""
    if codes.dtype != torch.uint8:
        raise ValueError("E4M3 code must be uint8")
    c = codes.to(torch.int32) & 255
    sign = (c >> 7) & 1
    exp = (c >> 3) & 15
    man = c & 7
    normal = ((exp + 120) << 23 | (man << 20)).to(torch.int32).view(torch.float32)
    sub = man.to(torch.float32) * _SUBNORMAL_UNIT
    mag = torch.where(exp == 0, sub, normal)
    return torch.where(sign == 1, -mag, mag)


def _jit_helper() -> Any:
    """E4M3 → FP32 の jit helper（初回の CUDA 呼出しで 1 回だけ定義してキャッシュする）。"""
    cached = _KERNEL_CACHE.get("e4m3_to_f32")
    if cached is not None:
        return cached
    import triton  # type: ignore[import-not-found, unused-ignore]
    import triton.language as tl  # type: ignore[import-not-found, unused-ignore]

    @triton.jit  # type: ignore[untyped-decorator, unused-ignore]
    def e4m3_to_f32(code):  # type: ignore[no-untyped-def, unused-ignore]
        """int32 の code（0〜255、finite のみ）→ FP32。型変換（float8e4nv）を使わない。符号は bit に直接乗せる（負の 0 を保つ）。"""
        c = code & 255
        sign = (c >> 7) & 1
        exp = (c >> 3) & 15
        man = c & 7
        normal = ((exp + 120) << 23 | (man << 20)).to(tl.float32, bitcast=True)
        sub = man.to(tl.float32) * 0.001953125  # 2^-9
        mag = tl.where(exp == 0, sub, normal).to(tl.int32, bitcast=True)
        return (mag | (sign << 31)).to(tl.float32, bitcast=True)

    _KERNEL_CACHE["e4m3_to_f32"] = e4m3_to_f32
    return e4m3_to_f32


def _probe_kernel() -> Any:
    """全 256 code を helper へ通す検査用 kernel（host の GPU で helper の値を読む）。"""
    cached = _KERNEL_CACHE.get("e4m3_probe")
    if cached is not None:
        return cached
    import triton  # type: ignore[import-not-found, unused-ignore]
    import triton.language as tl  # type: ignore[import-not-found, unused-ignore]

    helper = _jit_helper()
    globals()["helper"] = helper

    @triton.jit  # type: ignore[untyped-decorator, unused-ignore]
    def _probe(code_ptr, out_ptr, N: tl.constexpr):  # type: ignore[no-untyped-def, unused-ignore]
        idx = tl.arange(0, N)
        c = tl.load(code_ptr + idx).to(tl.int32)
        tl.store(out_ptr + idx, helper(c))

    _KERNEL_CACHE["e4m3_probe"] = _probe
    return _probe


def e4m3_triton_probe(device: str) -> Tensor:
    """CUDA の Triton helper で 256 code を復元し、code 順の FP32[256] を返す（検査用）。"""
    codes = torch.arange(256, dtype=torch.uint8, device=device)
    out = torch.empty(256, dtype=torch.float32, device=device)
    _probe_kernel()[(1,)](codes, out, N=256)
    return out


__all__ = ["e4m3_bits_to_f32_torch", "e4m3_triton_probe"]
