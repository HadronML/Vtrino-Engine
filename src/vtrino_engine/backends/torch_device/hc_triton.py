"""E-H9: HC の mix・combine の融合（Triton、CUDA のみ）。式・丸めの位置は参照（backends/reference/ops.py の hc_mix・hc_combine・
group_rms）と同じ。違いは FP32 の加算順（group の二乗和・inject の内積）だけ。

hc_mix（参照は 1 回に約 45 kernel、E-H8c の実測）を 5 回の起動にする:
1. `_norm_inject`（行ごと）: group RMS（group は hidden、FP32 の二乗和 → rsqrt → x·rstd·(1+w) → BF16）と、BF16 の inject 重みとの
   内積（丸めた normed の FP32 の積和 → streams で割る → BF16 → 2·sigmoid → BF16）。入力の非有限の印も書く。
2. down の W8A16（`linear_cuda(out_f32=True)`、E-H8c と同じ）。
3. `_silu_lowrank`: z = BF16(積和 / streams)、s1 = BF16(silu(z))。
4. up の W8A16（同上）。
5. `_mix_out`: mix_pre = BF16(積和)、mix = BF16(sigmoid(mix_pre))、mixed = BF16(Σ_c mix·normed / streams)（c の順に加算）。
hc_combine は 1 回の起動（`_combine`: BF16(stream + sub·coef)、mul と add を別々に丸める）と非有限の印。

数値の取決め:
- 指数・rsqrt は libdevice（CUDA の expf・rsqrtf。torch の CUDA の sigmoid・silu・rsqrt と同じ関数）。
- FP の融合（FMA）は無効（`enable_fp_fusion=False`。torch の別々の mul・add と同じ 2 回の丸め）。
- 非有限の検査は kernel が読んだ入力について行い、`FiniteGuard.check_flags` で forward 末に判定する（同期しない）。
Triton は CUDA の呼出しでだけ遅延 import する。
"""

from __future__ import annotations

try:
    import triton.language as tl  # type: ignore[import-not-found, unused-ignore]
except ImportError:
    tl = None  # type: ignore[assignment, unused-ignore]

from typing import Any

import torch
from torch import Tensor

from vtrino_engine.backends.reference.ops import BF
from vtrino_engine.errors import BlockError

F32 = torch.float32
_KERNELS: dict[str, Any] = {}
BLOCK_ROW = 1024  # 行の kernel の 1 回の読み幅（hidden 2560 を 3 回で読む）
BLOCK_ELEM = 1024  # 要素ごとの kernel の幅
_NO_FMA = {"enable_fp_fusion": False}


def _kernels() -> dict[str, Any]:
    """Triton の kernel を初回の CUDA 呼出しで 1 回だけ定義する（呼出しごとに JIT を通さない。fp8_linear と同じ理由）。"""
    if _KERNELS:
        return _KERNELS
    import triton  # type: ignore[import-not-found, unused-ignore]  # CUDA extra（Linux の triton）でのみ入る
    import triton.language as tl  # type: ignore[import-not-found, unused-ignore]
    from triton.language.extra import libdevice  # type: ignore[import-not-found, unused-ignore]

    @triton.jit  # type: ignore[untyped-decorator, unused-ignore]
    def _nonfinite(x):  # type: ignore[no-untyped-def, unused-ignore]
        return ((x != x) | (tl.abs(x) == float("inf"))).to(tl.int32)  # noqa: PLR0124  # NaN は自分と等しくない

    @triton.jit  # type: ignore[untyped-decorator, unused-ignore]
    def _sigmoid(x):  # type: ignore[no-untyped-def, unused-ignore]
        return 1.0 / (1.0 + libdevice.exp(-x))

    globals()["libdevice"] = libdevice
    globals()["_nonfinite"] = _nonfinite
    globals()["_sigmoid"] = _sigmoid

    @triton.jit  # type: ignore[untyped-decorator, unused-ignore]
    def _norm_inject(s_ptr, w_ptr, inj_ptr, normed_ptr, injection_ptr, flag_ptr, eps, H: tl.constexpr, C: tl.constexpr,  # type: ignore[no-untyped-def, unused-ignore]
                     BLOCK: tl.constexpr, HAS_INJ: tl.constexpr):
        row = tl.program_id(0)
        width = C * H
        base = row * width
        offs0 = tl.arange(0, BLOCK)
        cidx = tl.arange(0, C)
        bad = tl.zeros([BLOCK], dtype=tl.int32)
        inj_acc = tl.zeros([C, BLOCK], dtype=tl.float32)
        for c in tl.static_range(C):
            acc = tl.zeros([BLOCK], dtype=tl.float32)
            for h0 in range(0, H, BLOCK):
                offs = h0 + offs0
                m = offs < H
                x = tl.load(s_ptr + base + c * H + offs, mask=m, other=0.0).to(tl.float32)
                acc += x * x
                bad = tl.maximum(bad, _nonfinite(x))
            rstd = libdevice.rsqrt(tl.sum(acc, axis=0) * (1.0 / H) + eps)  # torch の mean は和 × (1/N)
            for h0 in range(0, H, BLOCK):
                offs = h0 + offs0
                m = offs < H
                x = tl.load(s_ptr + base + c * H + offs, mask=m, other=0.0).to(tl.float32)
                w = tl.load(w_ptr + c * H + offs, mask=m, other=0.0).to(tl.float32)
                normed = ((x * rstd) * (1.0 + w)).to(tl.bfloat16)
                tl.store(normed_ptr + base + c * H + offs, normed, mask=m)
                if HAS_INJ:
                    wi = tl.load(inj_ptr + cidx[:, None] * width + c * H + offs[None, :], mask=m[None, :], other=0.0).to(tl.float32)
                    inj_acc += wi * normed.to(tl.float32)[None, :]
        if HAS_INJ:
            logits = (tl.sum(inj_acc, axis=1) / C).to(tl.bfloat16).to(tl.float32)
            tl.store(injection_ptr + row * C + cidx, (2.0 * _sigmoid(logits)).to(tl.bfloat16))
        tl.store(flag_ptr + row, tl.max(bad, axis=0))

    @triton.jit  # type: ignore[untyped-decorator, unused-ignore]
    def _silu_lowrank(acc_ptr, out_ptr, R, C: tl.constexpr, BLOCK: tl.constexpr):  # type: ignore[no-untyped-def, unused-ignore]
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        m = offs < R
        a = tl.load(acc_ptr + row * R + offs, mask=m, other=0.0)
        z = (a / C).to(tl.bfloat16).to(tl.float32)
        tl.store(out_ptr + row * R + offs, (z / (1.0 + libdevice.exp(-z))).to(tl.bfloat16), mask=m)  # torch の silu と同じ形

    @triton.jit  # type: ignore[untyped-decorator, unused-ignore]
    def _mix_out(up_ptr, normed_ptr, out_ptr, H: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr):  # type: ignore[no-untyped-def, unused-ignore]
        row = tl.program_id(0)
        offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        m = offs < H
        total = tl.zeros([BLOCK], dtype=tl.float32)
        for c in tl.static_range(C):
            pre = tl.load(up_ptr + row * C * H + c * H + offs, mask=m, other=0.0).to(tl.bfloat16).to(tl.float32)
            mix = _sigmoid(pre).to(tl.bfloat16).to(tl.float32)
            nv = tl.load(normed_ptr + row * C * H + c * H + offs, mask=m, other=0.0).to(tl.float32)
            total = total + mix * nv
        tl.store(out_ptr + row * H + offs, (total / C).to(tl.bfloat16), mask=m)

    @triton.jit  # type: ignore[untyped-decorator, unused-ignore]
    def _combine(s_ptr, y_ptr, inj_ptr, out_ptr, flag_ptr, H: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr,  # type: ignore[no-untyped-def, unused-ignore]
                 HAS_INJ: tl.constexpr):
        row = tl.program_id(0)
        pid = tl.program_id(1)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < C * H
        s = tl.load(s_ptr + row * C * H + offs, mask=m, other=0.0).to(tl.float32)
        y = tl.load(y_ptr + row * H + offs % H, mask=m, other=0.0).to(tl.float32)
        bad = tl.maximum(_nonfinite(s), _nonfinite(y))
        if HAS_INJ:
            coef = tl.load(inj_ptr + row * C + offs // H, mask=m, other=0.0).to(tl.float32)
            bad = tl.maximum(bad, _nonfinite(coef))
            out = s + y * coef
        else:
            out = s + y
        tl.store(out_ptr + row * C * H + offs, out.to(tl.bfloat16), mask=m)
        tl.store(flag_ptr + row * tl.num_programs(1) + pid, tl.max(bad, axis=0))

    _KERNELS.update(norm_inject=_norm_inject, silu_lowrank=_silu_lowrank, mix_out=_mix_out, combine=_combine, cdiv=triton.cdiv)
    return _KERNELS


def _contiguous_bf16(x: Tensor, name: str) -> Tensor:
    """BF16 の連続 tensor だけを受ける（kernel は行優先の連続 layout を前提にする）。"""
    if x.dtype != BF:
        raise BlockError(f"BLOCK {name} must be BF16 for the fused HC kernel: {x.dtype}")
    return x.contiguous()


def norm_inject(s: Tensor, norm_w: Tensor, inject: Tensor | None, *, hidden: int, streams: int, eps: float
                ) -> tuple[Tensor, Tensor | None, Tensor]:
    """group RMS（→ normed BF16[N, C·H]）と、BF16 の inject 重みがあれば注入係数（BF16[N, C]）。戻りの 3 つ目は行ごとの非有限の印。"""
    k = _kernels()
    s = _contiguous_bf16(s, "hc_mix input")
    n = int(s.shape[0])
    normed = torch.empty_like(s)
    flags = torch.empty(n, dtype=torch.int32, device=s.device)
    injection = torch.empty((n, streams), dtype=BF, device=s.device) if inject is not None else None
    inj = _contiguous_bf16(inject, "inject weight") if inject is not None else normed
    k["norm_inject"][(n,)](s, _contiguous_bf16(norm_w, "hc norm"), inj, normed, injection if injection is not None else normed, flags,
                           float(eps), H=hidden, C=streams, BLOCK=BLOCK_ROW, HAS_INJ=inject is not None, **_NO_FMA)
    return normed, injection, flags


def silu_lowrank(acc: Tensor, *, streams: int) -> Tensor:
    """down の FP32 積和 [N, R] から s1 = BF16(silu(BF16(acc / streams)))。"""
    k = _kernels()
    if acc.dtype != F32:
        raise BlockError("BLOCK the low-rank accumulator must be FP32")
    acc = acc.contiguous()
    n, r = int(acc.shape[0]), int(acc.shape[1])
    block = 1 << max(0, (r - 1).bit_length())
    out = torch.empty((n, r), dtype=BF, device=acc.device)
    k["silu_lowrank"][(n,)](acc, out, r, C=streams, BLOCK=block, **_NO_FMA)
    return out


def mix_out(up_acc: Tensor, normed: Tensor, *, hidden: int, streams: int) -> Tensor:
    """up の積和 [N, C·H]（FP32 または BF16）と normed から mixed = BF16(Σ_c BF16(sigmoid(BF16(up))) · normed / streams)。"""
    k = _kernels()
    if up_acc.dtype not in (F32, BF):
        raise BlockError("BLOCK the up accumulator must be FP32 or BF16")
    n = int(up_acc.shape[0])
    out = torch.empty((n, hidden), dtype=BF, device=up_acc.device)
    k["mix_out"][(n, k["cdiv"](hidden, BLOCK_ELEM))](up_acc.contiguous(), _contiguous_bf16(normed, "normed"), out, H=hidden, C=streams,
                                                       BLOCK=BLOCK_ELEM, **_NO_FMA)
    return out


def combine(stream: Tensor, sub: Tensor, injection: Tensor | None, *, hidden: int, streams: int) -> tuple[Tensor, Tensor]:
    """BF16(stream + sub ⊗ coef)（coef は注入係数、無ければ 1）。戻りの 2 つ目は非有限の印（stream・sub・injection を読んだもの）。"""
    k = _kernels()
    s = _contiguous_bf16(stream, "stream")
    y = _contiguous_bf16(sub, "sub")
    n = int(s.shape[0])
    if tuple(s.shape) != (n, streams * hidden) or tuple(y.shape) != (n, hidden):
        raise ValueError("invalid hc_combine shape")
    inj = _contiguous_bf16(injection, "injection") if injection is not None else s
    if injection is not None and tuple(injection.shape) != (n, streams):
        raise ValueError("invalid injection shape")
    blocks = k["cdiv"](streams * hidden, BLOCK_ELEM)
    out = torch.empty_like(s)
    flags = torch.empty(n * blocks, dtype=torch.int32, device=s.device)
    k["combine"][(n, blocks)](s, y, inj, out, flags, H=hidden, C=streams, BLOCK=BLOCK_ELEM, HAS_INJ=injection is not None, **_NO_FMA)
    return out, flags


__all__ = ["combine", "mix_out", "norm_inject", "silu_lowrank"]
