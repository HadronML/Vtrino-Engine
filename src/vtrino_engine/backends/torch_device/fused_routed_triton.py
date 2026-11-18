"""routed MoE の融合（E-H4）: Triton の grouped GEMM。NVFP4 の復元を kernel 内で行い、BF16 の活性と FP32 で積和する。

CUDA の経路（`fused_routed_cuda`）:
- kernel A（`_gate_up_kernel`）: block ごとに、その expert の gate・up を K 方向に復元しながら積和し、SwiGLU の中間（BF16）を書く。
- kernel B（`_down_kernel`）: 同じ block の中間に down を掛けて、行（pair）ごとの出力（BF16）を書く。
- 合算（`combine`）は CPU 模倣と同じ式（token ごとに expert ID 昇順、FP32 で加算して BF16 へ）を torch で行う。
- 計画（`plan_routed`）と layout は CPU 模倣と共有する（routed_fused.py の正本）。

global（F32 の 1 値）は bytes の中の整列しない位置にあるため、kernel へは別の FP32 配列（expert×3: gate・up・down）として渡す。
数式は参照（ops.py の `packed_linear`・`routed_moe`）と同じ。参照と違うのは K 方向の加算順だけ（tl.dot の BK 単位の部分和）。
Triton の import と kernel の定義は CUDA 呼出しでだけ行う（CPU の import を軽く保つ。定義は 1 回だけキャッシュする）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from vtrino_engine.backends.reference.ops import BF, GROUP_FP4
from vtrino_engine.backends.torch_device.routed_fused import BM, TOP_K, FusedRouted, Layout, Plan
from vtrino_engine.errors import BlockError

BK = 64  # K 方向の分割（NVFP4 の block 16 の整数倍。寸法は BK の倍数に限る）
BN = 64  # N 方向の分割（出力の列）
_KERNEL_CACHE: dict[str, Any] = {}


def _kernels() -> tuple[Any, Any]:
    """gate-up と down の Triton kernel（初回の CUDA 呼出しで 1 回だけ定義してキャッシュする）。"""
    cached: tuple[Any, Any] | None = _KERNEL_CACHE.get("fused")
    if cached is not None:
        return cached
    import triton  # type: ignore[import-not-found, unused-ignore]
    import triton.language as tl  # type: ignore[import-not-found, unused-ignore]

    @triton.jit  # type: ignore[untyped-decorator, unused-ignore]
    def _dequant_tile(data_ptr, scale_ptr, glob_val, rows, cols, row_mask, col_mask, in_dim):  # type: ignore[no-untyped-def, unused-ignore]
        """射影の復元タイル（BK×BN）。rows は出力、cols は入力（K）の添字。E2M1×E4M3×global を FP32 で掛けて BF16 に丸める。

        data_ptr・scale_ptr は uint8 の bytes の基点（行の先頭からの射影の位置）。glob_val は当該射影の global（スカラ FP32）。
        """
        byte = tl.load(
            data_ptr + rows[None, :] * (in_dim // 2) + cols[:, None] // 2, mask=row_mask[None, :] & col_mask[:, None], other=0
        ).to(tl.int32)
        nib = tl.where(cols[:, None] % 2 == 0, byte & 15, (byte >> 4) & 15)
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
        scale_raw = tl.load(
            scale_ptr + rows[None, :] * (in_dim // 16) + cols[:, None] // 16, mask=row_mask[None, :] & col_mask[:, None], other=0
        )
        scale = scale_raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        return (val * (scale * glob_val)).to(tl.bfloat16).to(tl.float32)

    @triton.jit  # type: ignore[untyped-decorator, unused-ignore]
    def _gate_up_kernel(  # type: ignore[no-untyped-def, unused-ignore]
        x_ptr,
        blk_row_ptr,
        blk_tok_ptr,
        bytes_ptr,
        glob_ptr,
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
            xa = tl.load(x_ptr + tok[:, None] * H + ks[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
            wg = _dequant_tile(base + GATE_D, base + GATE_S, g_gate, cols, ks, cols < I, ks < H, H)
            wu = _dequant_tile(base + UP_D, base + UP_S, g_up, cols, ks, cols < I, ks < H, H)
            acc_g += tl.dot(xa, wg, input_precision="ieee")
            acc_u += tl.dot(xa, wu, input_precision="ieee")
        g_bf = acc_g.to(tl.bfloat16).to(tl.float32)
        silu = (g_bf * tl.sigmoid(g_bf)).to(tl.bfloat16).to(tl.float32)
        u_bf = acc_u.to(tl.bfloat16).to(tl.float32)
        mixed = (silu * u_bf).to(tl.bfloat16)
        tl.store(mid_ptr + (blk * BM_ + pair_rows[:, None]) * I + cols[None, :], mixed, mask=valid[:, None] & (cols[None, :] < I))

    @triton.jit  # type: ignore[untyped-decorator, unused-ignore]
    def _down_kernel(  # type: ignore[no-untyped-def, unused-ignore]
        mid_ptr,
        blk_row_ptr,
        bytes_ptr,
        glob_ptr,
        out_ptr,
        H: tl.constexpr,
        I: tl.constexpr,
        BM_: tl.constexpr,
        BN_: tl.constexpr,
        BK_: tl.constexpr,
        DOWN_D: tl.constexpr,
        DOWN_S: tl.constexpr,
        ROW_BYTES: tl.constexpr,
    ):
        """block（pid0）× 出力列タイル（pid1）。中間 × down（復元）を K 方向に積和し、行の出力（BF16）を書く。"""
        blk = tl.program_id(0)
        nb = tl.program_id(1)
        row = tl.load(blk_row_ptr + blk).to(tl.int64)
        base = bytes_ptr + row * ROW_BYTES
        pair_rows = tl.arange(0, BM_)
        cols = nb * BN_ + tl.arange(0, BN_)
        g_down = tl.load(glob_ptr + row * 3 + 2)
        acc = tl.zeros((BM_, BN_), dtype=tl.float32)
        for k0 in range(0, I, BK_):
            ks = k0 + tl.arange(0, BK_)
            ma = tl.load(mid_ptr + (blk * BM_ + pair_rows[:, None]) * I + ks[None, :]).to(tl.float32)
            wd = _dequant_tile(base + DOWN_D, base + DOWN_S, g_down, cols, ks, cols < H, ks < I, I)
            acc += tl.dot(ma, wd, input_precision="ieee")
        tl.store(out_ptr + (blk * BM_ + pair_rows[:, None]) * H + cols[None, :], acc.to(tl.bfloat16), mask=cols[None, :] < H)

    _KERNEL_CACHE["fused"] = (_gate_up_kernel, _down_kernel)
    kernels: tuple[Any, Any] = (_gate_up_kernel, _down_kernel)
    return kernels


def check_cuda_dims(layout: Layout) -> None:
    """kernel の寸法条件（hidden・inter が BK の倍数、hidden が NVFP4 の block 16 で割り切れる）。満たさなければ BLOCK する。"""
    if layout.hidden % BK != 0 or layout.inter % BK != 0 or layout.hidden % GROUP_FP4 != 0:
        raise BlockError(f"BLOCK fused kernel needs hidden and inter to be multiples of {BK} (got {layout.hidden}, {layout.inter})")


@dataclass(frozen=True)
class DeviceIndex:
    """計画（plan）に紐づく device 上の index 一式。plan ごとに 1 回だけ作り、呼出しごとに作り直さない（毎回の CPU→GPU 転送を避ける）。"""

    blk_row: Tensor  # int64[blocks]: block ごとの rows の行
    blk_tok: Tensor  # int32[blocks, BM]: block の行ごとの token（無効行は -1）
    pair_rows: Tensor  # int64[pairs_valid]: 有効な block 行の番号（gather の元）
    pair_dst: Tensor  # int64[pairs_valid]: 有効な行の pair 番号（gather の先）
    slot_index: Tensor  # int64[n, 10]: token ごとの slot の並び（expert ID 昇順）


def make_device_index(plan: Plan, device: torch.device) -> DeviceIndex:
    """計画から device の index 一式を作る（plan ごとに 1 回）。"""
    n = len(plan.token_slots)
    pair_grid = torch.tensor(plan.row_pair, dtype=torch.int64, device=device).reshape(plan.blocks, BM)
    blk_tok = torch.where(pair_grid >= 0, pair_grid // TOP_K, torch.full_like(pair_grid, -1)).to(torch.int32).contiguous()
    valid = torch.nonzero(pair_grid.reshape(-1) >= 0).flatten()
    return DeviceIndex(
        blk_row=torch.tensor(plan.row_of_block(), dtype=torch.int64, device=device),
        blk_tok=blk_tok,
        pair_rows=valid,
        pair_dst=pair_grid.reshape(-1)[valid],
        slot_index=torch.tensor(plan.token_slots, dtype=torch.int64, device=device).reshape(n, TOP_K),
    )


def fused_routed_cuda(
    x: Tensor, plan: Plan, layout: Layout, rows: Tensor, globals_: Tensor, rw: Tensor, index: DeviceIndex | None = None
) -> Tensor:
    """CUDA の融合 routed（gate・up・SwiGLU・down を 2 kernel で計算し、token ごとに expert 昇順で加算）。

    x は BF16[N, hidden]。rows は expert の bytes（uint8[experts, nbytes]、行 = plan.experts の位置）。
    globals_ は FP32[experts, 3]（gate・up・down の global。行は rows と同じ）。rw は FP32[N, 10]。
    index は plan ごとの device index（省略時は作る。同じ plan を繰り返す時は呼出し側が make_device_index で作って渡す）。
    戻り値は BF16[N, hidden]。参照と違うのは K 方向の加算順だけ（床は報告で測る）。
    """
    import triton

    if x.dtype != BF or x.device.type != "cuda":
        raise BlockError("BLOCK fused routed needs a CUDA BF16 input")
    check_cuda_dims(layout)
    gate_up, down = _kernels()
    dev = x.device
    idx = make_device_index(plan, dev) if index is None else index
    blocks = plan.blocks
    mid = torch.empty((blocks * BM, layout.inter), dtype=BF, device=dev)
    out = torch.empty((blocks * BM, layout.hidden), dtype=BF, device=dev)
    row_bytes = int(rows.shape[1])
    g, u, d = layout.gate, layout.up, layout.down
    gate_up[(blocks, triton.cdiv(layout.inter, BN))](
        x.contiguous(),
        idx.blk_row,
        idx.blk_tok,
        rows.contiguous(),
        globals_.contiguous(),
        mid,
        H=layout.hidden,
        I=layout.inter,
        BM_=BM,
        BN_=BN,
        BK_=BK,
        GATE_D=g.data,
        GATE_S=g.scale,
        UP_D=u.data,
        UP_S=u.scale,
        ROW_BYTES=row_bytes,
    )
    down[(blocks, triton.cdiv(layout.hidden, BN))](
        mid,
        idx.blk_row,
        rows.contiguous(),
        globals_.contiguous(),
        out,
        H=layout.hidden,
        I=layout.inter,
        BM_=BM,
        BN_=BN,
        BK_=BK,
        DOWN_D=d.data,
        DOWN_S=d.scale,
        ROW_BYTES=row_bytes,
    )
    gathered = torch.zeros((len(plan.pair_row), layout.hidden), dtype=BF, device=dev)
    gathered[idx.pair_dst] = out[idx.pair_rows]
    work = FusedRouted(plan, layout, dev)
    work._mid = gathered
    return work.combine(rw, slot_index=idx.slot_index)


def global_table(globals_rows: list[tuple[float, float, float]], device: torch.device) -> Tensor:
    """expert ごとの gate・up・down の global（FP32）を [expert, 3] の配列にする（kernel の引数）。"""
    return torch.tensor(globals_rows, dtype=torch.float32, device=device).reshape(-1, 3).contiguous()


__all__ = ["BK", "BN", "check_cuda_dims", "fused_routed_cuda", "global_table"]
