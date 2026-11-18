"""routed MoE の融合（E-H4 / E-H4b）: Triton の grouped GEMM。NVFP4 の復元を kernel 内で行い、BF16 の活性と FP32 で積和する。

CUDA の経路（`fused_routed_cuda`）:
- kernel A（`_gate_up_kernel`）: block ごとに、その expert の gate・up を K 方向に復元しながら積和し、SwiGLU の中間（BF16）を書く。
- kernel B（`_down_kernel`）: 同じ block の中間に down を掛けて、pair（token×slot）番号の行へ出力（BF16）を直接書く（gather を作らない）。
- kernel C（`_combine_kernel`）: token ごとに slot の並び（expert ID 昇順）で、route の重み（FP32）を掛けて FP32 で加算し BF16 へ丸める。参照・CPU 模倣と同じ式。
- 計画（`plan_routed`）と layout は CPU 模倣と共有する（routed_fused.py の正本）。

E-H4b の変更:
- 復元は要素ごとの byte 読みと E2M1 の式（符号・大きさの where）で行う（H4 と同じ式・同じ読み）。値の式（E2M1 × (E4M3 × global)、FP32 で掛けて BF16）は不変。
- tl.dot の精度は `Tiling.prec` で選ぶ（ieee・tf32・bf16）。被演算子が BF16 で厳密でも、tensor core の内部加算の丸めで参照と差が出るため、既定は参照と一致する ieee（E-H4b の精度 probe で確認）。
- 分割（BN・BK・warps）は `Tiling` で指定する。

global（F32 の 1 値）は bytes の中の整列しない位置にあるため、kernel へは別の FP32 配列（expert×3: gate・up・down）として渡す。
Triton の import と kernel の定義は CUDA 呼出しでだけ行う（CPU の import を軽く保つ。定義は 1 回だけキャッシュする）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from vtrino_engine.backends.reference.ops import BF, GROUP_FP4
from vtrino_engine.backends.torch_device.routed_fused import BM, TOP_K, Layout, Plan
from vtrino_engine.errors import BlockError

BK = 64  # 既定の K 方向の分割（NVFP4 の block 16 の整数倍。寸法は BK の倍数に限る）
BN = 16  # 既定の N 方向の分割（出力の列）。ieee の sweep（M=1・8）で BN=16・warps=4 が最良
_KERNEL_CACHE: dict[str, Any] = {}
_LUT_CACHE: dict[str, Tensor] = {}
PREC_IEEE = 0
PREC_TF32 = 1
PREC_BF16 = 2
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)  # E2M1 の大きさ（符号は nibble の 8 のビット）


@dataclass(frozen=True)
class Tiling:
    """kernel の分割と精度。寸法の条件（BK の倍数）は共通。"""

    bn: int = BN
    bk: int = BK
    warps: int = 4
    prec: int = PREC_IEEE  # tl.dot の精度: PREC_IEEE（FP32 の ieee、参照と一致）・PREC_TF32・PREC_BF16（比較用）


DEFAULT_TILING = Tiling()


def _kernels() -> tuple[Any, Any, Any]:
    """gate-up・down・combine の Triton kernel（初回の CUDA 呼出しで 1 回だけ定義してキャッシュする）。"""
    cached: tuple[Any, Any, Any] | None = _KERNEL_CACHE.get("fused")
    if cached is not None:
        return cached
    import triton  # type: ignore[import-not-found, unused-ignore]
    import triton.language as tl  # type: ignore[import-not-found, unused-ignore]

    @triton.jit  # type: ignore[untyped-decorator, unused-ignore]
    def _dequant_tile(  # type: ignore[no-untyped-def, unused-ignore]
        data_ptr, scale_ptr, lut_ptr, glob_val, rows, k0, in_dim, BN_: tl.constexpr, BK_: tl.constexpr
    ):
        """射影の復元タイル（[BK, BN]）。rows は出力（BN 個）、k0 から BK 個の K（入力）を読む。

        要素ごとに byte を読む旧形（H4 と同じ式・同じ読み）。値は E2M1 × (E4M3 × global) を FP32 で掛けて BF16 に丸める（参照の nvfp4_decode と同じ式）。
        lut_ptr は引数の形を保つための未使用（E-H4b の比較で、ベクトル読みの版より速かった旧形を採る）。
        """
        ks = k0 + tl.arange(0, BK_)
        cols = rows
        byte = tl.load(data_ptr + cols[None, :] * (in_dim // 2) + ks[:, None] // 2).to(tl.int32)
        nib = tl.where(ks[:, None] % 2 == 0, byte & 15, (byte >> 4) & 15)
        code = nib & 7
        mag = tl.where(
            code == 0,
            0.0,
            tl.where(
                code == 1,
                0.5,
                tl.where(
                    code == 2,
                    1.0,
                    tl.where(code == 3, 1.5, tl.where(code == 4, 2.0, tl.where(code == 5, 3.0, tl.where(code == 6, 4.0, 6.0)))),
                ),
            ),
        )
        val = tl.where((nib & 8) != 0, -mag, mag)
        scale_raw = tl.load(scale_ptr + cols[None, :] * (in_dim // 16) + ks[:, None] // 16)
        scale = scale_raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        return (val * (scale * glob_val)).to(tl.bfloat16).to(tl.float32)

    @triton.jit  # type: ignore[untyped-decorator, unused-ignore]
    def _gate_up_kernel(  # type: ignore[no-untyped-def, unused-ignore]
        x_ptr,
        blk_row_ptr,
        blk_tok_ptr,
        bytes_ptr,
        glob_ptr,
        lut_ptr,
        mid_ptr,
        H: tl.constexpr,
        I: tl.constexpr,
        BM_: tl.constexpr,
        BN_: tl.constexpr,
        BK_: tl.constexpr,
        GATE_D: tl.constexpr,
        GATE_S: tl.constexpr,
        UP_D: tl.constexpr,
        UP_S: tl.constexpr,
        ROW_BYTES: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """block（pid0）× 出力列タイル（pid1）。gate・up を K 方向に積和し、SwiGLU の中間（BF16）を書く。"""
        blk = tl.program_id(0)
        nb = tl.program_id(1)
        row = tl.load(blk_row_ptr + blk).to(tl.int64)
        base = bytes_ptr + row * ROW_BYTES
        pair_rows = tl.arange(0, BM_)
        tok = tl.load(blk_tok_ptr + blk * BM_ + pair_rows)
        valid = tok >= 0
        cols = nb * BN_ + tl.arange(0, BN_)
        g_gate = tl.load(glob_ptr + row * 3)
        g_up = tl.load(glob_ptr + row * 3 + 1)
        acc_g = tl.zeros((BM_, BN_), dtype=tl.float32)
        acc_u = tl.zeros((BM_, BN_), dtype=tl.float32)
        for k0 in range(0, H, BK_):
            ks = k0 + tl.arange(0, BK_)
            xa = tl.load(x_ptr + tok[:, None] * H + ks[None, :], mask=valid[:, None], other=0.0)
            wg = _dequant_tile(base + GATE_D, base + GATE_S, lut_ptr, g_gate, cols, k0, H, BN_, BK_)
            wu = _dequant_tile(base + UP_D, base + UP_S, lut_ptr, g_up, cols, k0, H, BN_, BK_)
            if PREC == 2:
                acc_g += tl.dot(xa, wg.to(tl.bfloat16))
                acc_u += tl.dot(xa, wu.to(tl.bfloat16))
            elif PREC == 1:
                acc_g += tl.dot(xa.to(tl.float32), wg, input_precision="tf32")
                acc_u += tl.dot(xa.to(tl.float32), wu, input_precision="tf32")
            else:
                acc_g += tl.dot(xa.to(tl.float32), wg, input_precision="ieee")
                acc_u += tl.dot(xa.to(tl.float32), wu, input_precision="ieee")
        g_bf = acc_g.to(tl.bfloat16).to(tl.float32)
        silu = (g_bf * tl.sigmoid(g_bf)).to(tl.bfloat16).to(tl.float32)
        u_bf = acc_u.to(tl.bfloat16).to(tl.float32)
        mixed = (silu * u_bf).to(tl.bfloat16)
        tl.store(mid_ptr + (blk * BM_ + pair_rows[:, None]) * I + cols[None, :], mixed, mask=valid[:, None] & (cols[None, :] < I))

    @triton.jit  # type: ignore[untyped-decorator, unused-ignore]
    def _down_kernel(  # type: ignore[no-untyped-def, unused-ignore]
        mid_ptr,
        blk_row_ptr,
        blk_pair_ptr,
        bytes_ptr,
        glob_ptr,
        lut_ptr,
        out_ptr,
        H: tl.constexpr,
        I: tl.constexpr,
        BM_: tl.constexpr,
        BN_: tl.constexpr,
        BK_: tl.constexpr,
        DOWN_D: tl.constexpr,
        DOWN_S: tl.constexpr,
        ROW_BYTES: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """block（pid0）× 出力列タイル（pid1）。中間 × down（復元）を K 方向に積和し、pair 番号の行（out）へ書く。"""
        blk = tl.program_id(0)
        nb = tl.program_id(1)
        row = tl.load(blk_row_ptr + blk).to(tl.int64)
        base = bytes_ptr + row * ROW_BYTES
        pair_rows = tl.arange(0, BM_)
        pair = tl.load(blk_pair_ptr + blk * BM_ + pair_rows)
        valid = pair >= 0
        cols = nb * BN_ + tl.arange(0, BN_)
        g_down = tl.load(glob_ptr + row * 3 + 2)
        acc = tl.zeros((BM_, BN_), dtype=tl.float32)
        for k0 in range(0, I, BK_):
            ks = k0 + tl.arange(0, BK_)
            ma = tl.load(mid_ptr + (blk * BM_ + pair_rows[:, None]) * I + ks[None, :])
            wd = _dequant_tile(base + DOWN_D, base + DOWN_S, lut_ptr, g_down, cols, k0, I, BN_, BK_)
            if PREC == 2:
                acc += tl.dot(ma, wd.to(tl.bfloat16))
            elif PREC == 1:
                acc += tl.dot(ma.to(tl.float32), wd, input_precision="tf32")
            else:
                acc += tl.dot(ma.to(tl.float32), wd, input_precision="ieee")
        tl.store(out_ptr + pair[:, None].to(tl.int64) * H + cols[None, :], acc.to(tl.bfloat16), mask=valid[:, None] & (cols[None, :] < H))

    @triton.jit  # type: ignore[untyped-decorator, unused-ignore]
    def _combine_kernel(  # type: ignore[no-untyped-def, unused-ignore]
        out_ptr, slot_ptr, w_ptr, y_ptr, H: tl.constexpr, BN_: tl.constexpr, TOP_: tl.constexpr
    ):
        """token（pid0）× 列タイル（pid1）。slot の並び（expert ID 昇順）に、重み（FP32）を掛けて FP32 で加算し BF16 へ丸める。"""
        t = tl.program_id(0).to(tl.int64)
        nb = tl.program_id(1)
        cols = nb * BN_ + tl.arange(0, BN_)
        mask = cols < H
        acc = tl.zeros((BN_,), dtype=tl.float32)
        for r in tl.static_range(TOP_):
            s = tl.load(slot_ptr + t * TOP_ + r).to(tl.int64)
            w = tl.load(w_ptr + t * TOP_ + s)
            v = tl.load(out_ptr + (t * TOP_ + s) * H + cols, mask=mask, other=0.0).to(tl.float32)
            acc = acc + v * w
        tl.store(y_ptr + t * H + cols, acc.to(tl.bfloat16), mask=mask)

    kernels: tuple[Any, Any, Any] = (_gate_up_kernel, _down_kernel, _combine_kernel)
    _KERNEL_CACHE["fused"] = kernels
    return kernels


def _lut(device: torch.device) -> Tensor:
    """E2M1 の 16 値（符号つき、FP32）の表。device ごとに 1 回作る。"""
    key = str(device)
    cached = _LUT_CACHE.get(key)
    if cached is not None:
        return cached
    vals = [(-_E2M1[n & 7] if n & 8 else _E2M1[n & 7]) for n in range(16)]
    lut = torch.tensor(vals, dtype=torch.float32, device=device)
    _LUT_CACHE[key] = lut
    return lut


def check_cuda_dims(layout: Layout) -> None:
    """kernel の寸法条件（hidden・inter が BK の倍数、hidden が NVFP4 の block 16 で割り切れる）。満たさなければ BLOCK する。"""
    if layout.hidden % BK != 0 or layout.inter % BK != 0 or layout.hidden % GROUP_FP4 != 0:
        raise BlockError(f"BLOCK fused kernel needs hidden and inter to be multiples of {BK} (got {layout.hidden}, {layout.inter})")


@dataclass(frozen=True)
class DeviceIndex:
    """計画（plan）に紐づく device 上の index 一式。plan ごとに 1 回だけ作り、呼出しごとに作り直さない（毎回の CPU→GPU 転送を避ける）。"""

    blk_row: Tensor  # int64[blocks]: block ごとの rows の行
    blk_tok: Tensor  # int32[blocks, BM]: block の行ごとの token（無効行は -1）
    blk_pair: Tensor  # int64[blocks*BM]: block の行ごとの pair 番号（無効行は -1）
    slot_index: Tensor  # int32[n, 10]: token ごとの slot の並び（expert ID 昇順）


def make_device_index(plan: Plan, device: torch.device) -> DeviceIndex:
    """計画から device の index 一式を作る（plan ごとに 1 回）。"""
    n = len(plan.token_slots)
    pair_grid = torch.tensor(plan.row_pair, dtype=torch.int64, device=device)
    blk_tok = torch.where(pair_grid >= 0, pair_grid // TOP_K, torch.full_like(pair_grid, -1)).to(torch.int32)
    return DeviceIndex(
        blk_row=torch.tensor(plan.row_of_block(), dtype=torch.int64, device=device),
        blk_tok=blk_tok.reshape(plan.blocks, BM).contiguous(),
        blk_pair=pair_grid.contiguous(),
        slot_index=torch.tensor(plan.token_slots, dtype=torch.int32, device=device).reshape(n, TOP_K).contiguous(),
    )


def fused_routed_cuda(
    x: Tensor,
    plan: Plan,
    layout: Layout,
    rows: Tensor,
    globals_: Tensor,
    rw: Tensor,
    index: DeviceIndex | None = None,
    tiling: Tiling = DEFAULT_TILING,
) -> Tensor:
    """CUDA の融合 routed（gate・up・SwiGLU・down の 2 kernel と、token ごとの合算の 1 kernel）。

    x は BF16[N, hidden]。rows は expert の bytes（uint8[experts, nbytes]、行 = plan.experts の位置）。
    globals_ は FP32[experts, 3]（gate・up・down の global。行は rows と同じ）。rw は FP32[N, 10]。
    index は plan ごとの device index（省略時は作る。同じ plan を繰り返す時は呼出し側が make_device_index で作って渡す）。
    戻り値は BF16[N, hidden]。参照と違うのは K 方向の加算順だけ（床は報告で測る）。
    """
    import triton

    if x.dtype != BF or x.device.type != "cuda":
        raise BlockError("BLOCK fused routed needs a CUDA BF16 input")
    check_cuda_dims(layout)
    gate_up, down, combine = _kernels()
    dev = x.device
    idx = make_device_index(plan, dev) if index is None else index
    blocks = plan.blocks
    n = len(plan.token_slots)
    mid = torch.empty((blocks * BM, layout.inter), dtype=BF, device=dev)
    out = torch.zeros((len(plan.pair_row), layout.hidden), dtype=BF, device=dev)  # 畳んだ lane の pair は書かれないため 0
    y = torch.empty((n, layout.hidden), dtype=BF, device=dev)
    w = torch.tensor(plan.folded_weights, dtype=torch.float32, device=dev) if plan.folded_weights else rw.float().contiguous()
    lut = _lut(dev)
    row_bytes = int(rows.shape[1])
    g, u, d = layout.gate, layout.up, layout.down
    bn, bk, warps = tiling.bn, tiling.bk, tiling.warps
    gate_up[(blocks, triton.cdiv(layout.inter, bn))](
        x.contiguous(),
        idx.blk_row,
        idx.blk_tok,
        rows.contiguous(),
        globals_.contiguous(),
        lut,
        mid,
        H=layout.hidden,
        I=layout.inter,
        BM_=BM,
        BN_=bn,
        BK_=bk,
        GATE_D=g.data,
        GATE_S=g.scale,
        UP_D=u.data,
        UP_S=u.scale,
        ROW_BYTES=row_bytes,
        PREC=tiling.prec,
        num_warps=warps,
    )
    down[(blocks, triton.cdiv(layout.hidden, bn))](
        mid,
        idx.blk_row,
        idx.blk_pair,
        rows.contiguous(),
        globals_.contiguous(),
        lut,
        out,
        H=layout.hidden,
        I=layout.inter,
        BM_=BM,
        BN_=bn,
        BK_=bk,
        DOWN_D=d.data,
        DOWN_S=d.scale,
        ROW_BYTES=row_bytes,
        PREC=tiling.prec,
        num_warps=warps,
    )
    combine[(n, triton.cdiv(layout.hidden, 256))](out, idx.slot_index, w, y, H=layout.hidden, BN_=256, TOP_=TOP_K, num_warps=4)
    return y


def global_table(globals_rows: list[tuple[float, float, float]], device: torch.device) -> Tensor:
    """expert ごとの gate・up・down の global（FP32）を [expert, 3] の配列にする（kernel の引数）。"""
    return torch.tensor(globals_rows, dtype=torch.float32, device=device).reshape(-1, 3).contiguous()


__all__ = ["BK", "BN", "DEFAULT_TILING", "DeviceIndex", "Tiling", "check_cuda_dims", "fused_routed_cuda", "global_table", "make_device_index"]
