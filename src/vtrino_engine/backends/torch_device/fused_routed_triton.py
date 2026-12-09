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

try:
    import triton.language as tl  # type: ignore[import-not-found, unused-ignore]
except ImportError:
    tl = None  # type: ignore[assignment, unused-ignore]

from dataclasses import dataclass
from typing import Any

import numpy as np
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
FORM_AUTO = -1  # token 数が GEMV_MAX_TOKENS 以下なら GEMV 形、より多ければ tl.dot 形
FORM_DOT = 0  # block（BM 行）の tl.dot 形（M が大きい時）
FORM_GEMV = 1  # pair 単位の GEMV 形（tl.sum・FP32。M が小さい時の 1 launch）
GEMV_MAX_TOKENS = 1  # FORM_AUTO の切替え点（token 数）。E-H4c の sweep（M=1・8）の結果で決める
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)  # E2M1 の大きさ（符号は nibble の 8 のビット）


@dataclass(frozen=True)
class Tiling:
    """kernel の分割と精度。寸法の条件（BK の倍数）は共通。form は FORM_AUTO（既定）・FORM_DOT・FORM_GEMV。

    tl.dot 形（bn・bk・warps）と GEMV 形（gemv_bk・gemv_warps）は別の分割を持つ（E-H4c の sweep で別々に決めた）。
    GEMV 形は FP32 の tl.sum（精度は prec に依らない）。gemv_bk は BK=128 で M=1 の参照と bit 一致（BK=64 は相対 L2 1.3e-4）。
    """

    bn: int = BN
    bk: int = BK
    warps: int = 4
    prec: int = PREC_IEEE  # tl.dot の精度: PREC_IEEE（FP32 の ieee、参照と一致）・PREC_TF32・PREC_BF16（比較用）
    form: int = FORM_AUTO
    gemv_bk: int = 128  # GEMV 形の K 方向の分割（E-H4c の sweep: M=1 で 0.456 ms の最良）
    gemv_warps: int = 1  # GEMV 形の warps（sweep で 1 が最良）


DEFAULT_TILING = Tiling()


def _kernels() -> tuple[Any, ...]:
    """gate-up・down・combine と GEMV 形の gate-up・down の Triton kernel（初回の CUDA 呼出しで 1 回だけ定義してキャッシュする）。"""
    cached: tuple[Any, ...] | None = _KERNEL_CACHE.get("fused")
    if cached is not None:
        return cached
    import triton  # type: ignore[import-not-found, unused-ignore]
    import triton.language as tl  # type: ignore[import-not-found, unused-ignore]

    from vtrino_engine.backends.torch_device.fp8_linear import _jit_e4m3

    _e4m3_to_f32 = _jit_e4m3()

    @triton.jit  # type: ignore[untyped-decorator, unused-ignore]
    def _deq_join(  # type: ignore[no-untyped-def, unused-ignore]
        data_ptr, scale_ptr, lut_ptr, glob_val, cols, k0, in_dim, BN_: tl.constexpr, BK_: tl.constexpr
    ):
        """GEMV 形の復元タイル（[BN, BK] の FP32）。byte をベクトルで読み、LUT で nibble を値へ写す。値は参照と同じ式（BF16 に丸めた後の値）。

        K（入力）が in_dim を超える列は 0（E-H12b: in_dim が BK の倍数でない時、行の外の byte を読んで次の expert・
        未初期化の領域の値を積和へ混ぜていた。in_dim が BK の倍数の寸法（実寸法 2560・640）では mask は全て真で値は不変）。
        """
        half = tl.arange(0, BK_ // 2)
        byte = tl.load(data_ptr + cols[:, None] * (in_dim // 2) + (k0 // 2 + half)[None, :],
                       mask=(k0 + 2 * half < in_dim)[None, :], other=0).to(tl.int32)
        nib = tl.reshape(tl.join(byte & 15, (byte >> 4) & 15), (BN_, BK_))
        val = tl.load(lut_ptr + nib)
        ks = k0 + tl.arange(0, BK_)
        inside = ks < in_dim
        scale_raw = tl.load(scale_ptr + cols[:, None] * (in_dim // 16) + (ks // 16)[None, :], mask=inside[None, :], other=0)
        scale = _e4m3_to_f32(scale_raw.to(tl.int32))
        out = (val * (scale * glob_val)).to(tl.bfloat16).to(tl.float32)
        return tl.where(inside[None, :], out, 0.0)

    @triton.jit  # type: ignore[untyped-decorator, unused-ignore]
    def _gemv_gate_up(  # type: ignore[no-untyped-def, unused-ignore]
        x_ptr, pair_tok_ptr, pair_row_ptr, bytes_ptr, glob_ptr, lut_ptr, mid_ptr, addr_ptr,
        H: tl.constexpr, I: tl.constexpr, BN_: tl.constexpr, BK_: tl.constexpr,
        GATE_D: tl.constexpr, GATE_S: tl.constexpr, UP_D: tl.constexpr, UP_S: tl.constexpr, ROW_BYTES: tl.constexpr,
        ADDR: tl.constexpr = False,
    ):
        """pair（pid0）× 出力列タイル（pid1）。1 launch で全 pair の gate・up を積和し、SwiGLU の中間（BF16）を pair の行へ書く。"""
        p = tl.program_id(0)
        nb = tl.program_id(1)
        tok = tl.load(pair_tok_ptr + p)
        valid = tok >= 0
        tok_s = tl.where(valid, tok, 0)
        row = tl.load(pair_row_ptr + p).to(tl.int64)
        if ADDR:  # E-H24: row は (層, expert) の番号、重みの先頭は bytes_ptr からの byte の差の表（UVA の host の buffer）
            base = bytes_ptr + tl.load(addr_ptr + tl.maximum(row, 0))
        else:
            base = bytes_ptr + row * ROW_BYTES
        cols = nb * BN_ + tl.arange(0, BN_)
        g_gate = tl.load(glob_ptr + row * 3)
        g_up = tl.load(glob_ptr + row * 3 + 1)
        acc_g = tl.zeros((BN_,), dtype=tl.float32)
        acc_u = tl.zeros((BN_,), dtype=tl.float32)
        for k0 in range(0, H, BK_):
            ks = k0 + tl.arange(0, BK_)
            xa = tl.load(x_ptr + tok_s.to(tl.int64) * H + ks, mask=ks < H, other=0.0).to(tl.float32)
            wg = _deq_join(base + GATE_D, base + GATE_S, lut_ptr, g_gate, cols, k0, H, BN_, BK_)
            wu = _deq_join(base + UP_D, base + UP_S, lut_ptr, g_up, cols, k0, H, BN_, BK_)
            acc_g += tl.sum(wg * xa[None, :], axis=1)
            acc_u += tl.sum(wu * xa[None, :], axis=1)
        g_bf = acc_g.to(tl.bfloat16).to(tl.float32)
        silu = (g_bf * tl.sigmoid(g_bf)).to(tl.bfloat16).to(tl.float32)
        u_bf = acc_u.to(tl.bfloat16).to(tl.float32)
        mixed = (silu * u_bf).to(tl.bfloat16)
        tl.store(mid_ptr + p.to(tl.int64) * I + cols, mixed, mask=valid & (cols < I))

    @triton.jit  # type: ignore[untyped-decorator, unused-ignore]
    def _gemv_down(  # type: ignore[no-untyped-def, unused-ignore]
        mid_ptr, pair_tok_ptr, pair_row_ptr, bytes_ptr, glob_ptr, lut_ptr, out_ptr, addr_ptr,
        H: tl.constexpr, I: tl.constexpr, BN_: tl.constexpr, BK_: tl.constexpr,
        DOWN_D: tl.constexpr, DOWN_S: tl.constexpr, ROW_BYTES: tl.constexpr,
        ADDR: tl.constexpr = False,
    ):
        """pair（pid0）× 出力列タイル（pid1）。1 launch で全 pair の down を積和し、pair 番号の行（out）へ書く。"""
        p = tl.program_id(0)
        nb = tl.program_id(1)
        tok = tl.load(pair_tok_ptr + p)
        valid = tok >= 0
        row = tl.load(pair_row_ptr + p).to(tl.int64)
        if ADDR:  # E-H24: row は (層, expert) の番号、重みの先頭は bytes_ptr からの byte の差の表（UVA の host の buffer）
            base = bytes_ptr + tl.load(addr_ptr + tl.maximum(row, 0))
        else:
            base = bytes_ptr + row * ROW_BYTES
        cols = nb * BN_ + tl.arange(0, BN_)
        g_down = tl.load(glob_ptr + row * 3 + 2)
        acc = tl.zeros((BN_,), dtype=tl.float32)
        for k0 in range(0, I, BK_):
            ks = k0 + tl.arange(0, BK_)
            ma = tl.load(mid_ptr + p.to(tl.int64) * I + ks, mask=valid & (ks < I), other=0.0).to(tl.float32)
            wd = _deq_join(base + DOWN_D, base + DOWN_S, lut_ptr, g_down, cols, k0, I, BN_, BK_)
            acc += tl.sum(wd * ma[None, :], axis=1)
        tl.store(out_ptr + p.to(tl.int64) * H + cols, acc.to(tl.bfloat16), mask=valid & (cols < H))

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
        scale = _e4m3_to_f32(scale_raw.to(tl.int32))
        return (val * (scale * glob_val)).to(tl.bfloat16).to(tl.float32)

    globals()["_e4m3_to_f32"] = _e4m3_to_f32
    globals()["_deq_join"] = _deq_join
    globals()["_dequant_tile"] = _dequant_tile

    @triton.jit  # type: ignore[untyped-decorator, unused-ignore]
    def _gate_up_kernel(  # type: ignore[no-untyped-def, unused-ignore]
        x_ptr,
        blk_row_ptr,
        blk_tok_ptr,
        bytes_ptr,
        glob_ptr,
        lut_ptr,
        mid_ptr,
        addr_ptr,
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
        ADDR: tl.constexpr = False,
    ):
        """block（pid0）× 出力列タイル（pid1）。gate・up を K 方向に積和し、SwiGLU の中間（BF16）を書く。

        E-H12c: 全行が無効の block（device の計画の固定 grid の余り。host の計画には無い）は何もしない（重みの復元・積和を
        飛ばす）。有効な行のある block の演算は変えない（値は同じ）。
        """
        blk = tl.program_id(0)
        nb = tl.program_id(1)
        pair_rows = tl.arange(0, BM_)
        tok = tl.load(blk_tok_ptr + blk * BM_ + pair_rows)
        if tl.max(tok, axis=0) >= 0:
            row = tl.load(blk_row_ptr + blk).to(tl.int64)
            if ADDR:  # E-H24: row は (層, expert) の番号、重みの先頭は bytes_ptr からの byte の差の表（UVA の host の buffer）
                base = bytes_ptr + tl.load(addr_ptr + row)
            else:
                base = bytes_ptr + row * ROW_BYTES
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
        addr_ptr,
        H: tl.constexpr,
        I: tl.constexpr,
        BM_: tl.constexpr,
        BN_: tl.constexpr,
        BK_: tl.constexpr,
        DOWN_D: tl.constexpr,
        DOWN_S: tl.constexpr,
        ROW_BYTES: tl.constexpr,
        PREC: tl.constexpr,
        ADDR: tl.constexpr = False,
    ):
        """block（pid0）× 出力列タイル（pid1）。中間 × down（復元）を K 方向に積和し、pair 番号の行（out）へ書く。

        E-H12c: 全行が無効の block は何もしない（gate-up と同じ）。
        """
        blk = tl.program_id(0)
        nb = tl.program_id(1)
        pair_rows = tl.arange(0, BM_)
        pair = tl.load(blk_pair_ptr + blk * BM_ + pair_rows)
        if tl.max(pair, axis=0) >= 0:
            row = tl.load(blk_row_ptr + blk).to(tl.int64)
            if ADDR:  # E-H24: row は (層, expert) の番号、重みの先頭は bytes_ptr からの byte の差の表（UVA の host の buffer）
                base = bytes_ptr + tl.load(addr_ptr + row)
            else:
                base = bytes_ptr + row * ROW_BYTES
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
            tl.store(out_ptr + pair[:, None].to(tl.int64) * H + cols[None, :], acc.to(tl.bfloat16),
                     mask=valid[:, None] & (cols[None, :] < H))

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

    kernels: tuple[Any, ...] = (_gate_up_kernel, _down_kernel, _combine_kernel, _gemv_gate_up, _gemv_down)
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
    pair_tok: Tensor  # int32[n*10]: pair ごとの token（計算に入らない pair は -1。GEMV 形）
    pair_row: Tensor  # int64[n*10]: pair ごとの rows の行（計算に入らない pair は 0。GEMV 形）


def host_lists_to_device(device: torch.device, lists: list[Any]) -> list[Tensor]:
    """整数の list（または配列）を 1 本の int64 の配列に詰め、CUDA は pinned から 1 回の非同期の転送で device へ送り、元の長さで切る。

    E-H20（実機の同期の監査）: list ごとに `torch.tensor(..., device=cuda)` で送ると、1 回ごとに host と同期していた
    （融合 routed の index で層あたり 10 回）。値は同じ（int64 のまま。呼出し側が dtype を変える）。
    """
    parts = [np.asarray(a, dtype=np.int64).reshape(-1) for a in lists]
    flat = np.concatenate(parts) if parts else np.zeros(0, np.int64)
    host = torch.from_numpy(flat)
    if device.type == "cuda":
        dev = host.pin_memory().to(device, non_blocking=True)
    else:
        dev = host.to(device)
    out: list[Tensor] = []
    off = 0
    for part in parts:
        out.append(dev[off:off + part.size])
        off += part.size
    return out


def make_device_index(plan: Plan, device: torch.device) -> DeviceIndex:
    """計画から device の index 一式を作る（plan ごとに 1 回）。計算に入らない pair（畳んだ lane）は pair_tok を -1 にする。"""
    n = len(plan.token_slots)
    pair_tok = [-1] * len(plan.pair_row)
    pair_row = [0] * len(plan.pair_row)
    block_row = plan.row_of_block()
    for r, p in enumerate(plan.row_pair):
        if p >= 0:
            pair_tok[p] = p // TOP_K
            pair_row[p] = block_row[r // BM]
    pair_grid, blk_row, slots, ptok, prow = host_lists_to_device(device, [plan.row_pair, block_row, plan.token_slots,
                                                                          pair_tok, pair_row])
    blk_tok = torch.where(pair_grid >= 0, pair_grid // TOP_K, torch.full_like(pair_grid, -1)).to(torch.int32)
    return DeviceIndex(
        blk_row=blk_row.contiguous(),
        blk_tok=blk_tok.reshape(plan.blocks, BM).contiguous(),
        blk_pair=pair_grid.contiguous(),
        slot_index=slots.to(torch.int32).reshape(n, TOP_K).contiguous(),
        pair_tok=ptok.to(torch.int32).contiguous(),
        pair_row=prow.contiguous(),
    )


def uses_gemv(n_tokens: int, tiling: Tiling) -> bool:
    """形の選択。FORM_AUTO は token 数が GEMV_MAX_TOKENS 以下の時 GEMV 形、それ以外は tl.dot 形。"""
    if tiling.form == FORM_AUTO:
        return n_tokens <= GEMV_MAX_TOKENS
    return tiling.form == FORM_GEMV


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
    E-H10: 本体は `fused_pairs_cuda`（pair の down 出力）と `combine_cuda`（1 つの加算器）の 2 段。値は従来と同じ。
    """
    idx = make_device_index(plan, x.device) if index is None else index
    pairs = fused_pairs_cuda(x, plan, layout, rows, globals_, idx, tiling)
    return combine_cuda(pairs, plan, idx, rw)


def fused_pairs_cuda(
    x: Tensor,
    plan: Plan | None,
    layout: Layout,
    rows: Tensor,
    globals_: Tensor,
    index: DeviceIndex,
    tiling: Tiling = DEFAULT_TILING,
    out: Tensor | None = None,
    *,
    shape: tuple[int, int] | None = None,
    addr: Tensor | None = None,
) -> Tensor:
    """融合 kernel の pair 出力の口（E-H10）: gate・up・SwiGLU・down を計算し、pair（token×10＋slot）の行へ down の出力
    （BF16）を書く。重みは掛けず、加算もしない（combine の前で止める）。

    plan は部分計画（`subset_plan`、2 段 cache の GPU 段）でもよい。計画に無い pair の行は書かない（out の値のまま）。
    out は書き先（BF16[N*10, hidden]）。省略時は 0 で作る。戻りは out。
    E-H12: device の計画（`device_plan`）は plan=None・shape=(固定の block 数, token 数) で渡す（index は device の値、
    空き block は全行 −1 で何も書かない。rows は device slot の buffer 全体）。
    E-H24（addr）: 計画の行は (層, expert) の番号で、重みの先頭は `rows` の先頭からの byte の差 addr[行]（int64、CUDA）。rows は
    pinned の host の基準の tensor（UVA。差は負でもよい）で、globals_ も同じ番号で引く（PCIe share）。
    """
    import triton

    if x.dtype != BF or x.device.type != "cuda":
        raise BlockError("BLOCK fused routed needs a CUDA BF16 input")
    check_cuda_dims(layout)
    gate_up, down, _combine, gemv_gate_kernel, gemv_down_kernel = _kernels()
    dev = x.device
    idx = index
    if plan is not None:
        blocks, n = plan.blocks, len(plan.token_slots)
    elif shape is not None:
        blocks, n = shape
    else:
        raise BlockError("BLOCK fused pairs need a host plan or the device plan shape")
    pairs = n * TOP_K
    if out is None:
        out = torch.zeros((pairs, layout.hidden), dtype=BF, device=dev)
    elif out.dtype != BF or tuple(out.shape) != (pairs, layout.hidden) or out.device != dev or not out.is_contiguous():
        raise BlockError("BLOCK fused pair output must be a contiguous CUDA BF16 [tokens*10, hidden]")
    if blocks == 0:
        return out
    lut = _lut(dev)
    row_bytes = int(rows.shape[1])
    use_addr = addr is not None
    if use_addr:
        assert addr is not None
        if addr.dtype != torch.int64 or addr.device != dev or addr.dim() != 1:
            raise BlockError("BLOCK fused routed addr must be a CUDA int64 table")
    addr_t = addr if addr is not None else globals_
    g, u, d = layout.gate, layout.up, layout.down
    bn, bk, warps = tiling.bn, tiling.bk, tiling.warps
    if uses_gemv(n, tiling):
        # GEMV 形: pair ごとに 1 program。全 expert の gate・up と down を、それぞれ 1 launch で計算する（分割は gemv_*）。
        gbk, gw = tiling.gemv_bk, tiling.gemv_warps
        mid_p = torch.empty((pairs, layout.inter), dtype=BF, device=dev)
        gemv_gate_kernel[(pairs, triton.cdiv(layout.inter, bn))](
            x.contiguous(), idx.pair_tok, idx.pair_row, rows.contiguous(), globals_.contiguous(), lut, mid_p, addr_t,
            H=layout.hidden, I=layout.inter, BN_=bn, BK_=gbk,
            GATE_D=g.data, GATE_S=g.scale, UP_D=u.data, UP_S=u.scale, ROW_BYTES=row_bytes, ADDR=use_addr, num_warps=gw,
        )
        gemv_down_kernel[(pairs, triton.cdiv(layout.hidden, bn))](
            mid_p, idx.pair_tok, idx.pair_row, rows.contiguous(), globals_.contiguous(), lut, out, addr_t,
            H=layout.hidden, I=layout.inter, BN_=bn, BK_=gbk, DOWN_D=d.data, DOWN_S=d.scale, ROW_BYTES=row_bytes,
            ADDR=use_addr, num_warps=gw,
        )
        return out
    mid = torch.empty((blocks * BM, layout.inter), dtype=BF, device=dev)
    gate_up[(blocks, triton.cdiv(layout.inter, bn))](
        x.contiguous(),
        idx.blk_row,
        idx.blk_tok,
        rows.contiguous(),
        globals_.contiguous(),
        lut,
        mid,
        addr_t,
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
        ADDR=use_addr,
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
        addr_t,
        H=layout.hidden,
        I=layout.inter,
        BM_=BM,
        BN_=bn,
        BK_=bk,
        DOWN_D=d.data,
        DOWN_S=d.scale,
        ROW_BYTES=row_bytes,
        PREC=tiling.prec,
        ADDR=use_addr,
        num_warps=warps,
    )
    return out


def combine_cuda(pairs: Tensor, plan: Plan | None, index: DeviceIndex, rw: Tensor) -> Tensor:
    """1 つの加算器（E-H10、CUDA）: pair 表（BF16[N*10, hidden]）を token ごとに expert ID 昇順で acc + v·w（FP32）として
    足し、BF16 へ 1 回だけ丸める（既存の combine kernel）。2 段 cache では GPU 段と RAM 段の pair を同じ表に書いてから呼ぶ。

    index の slot の並びは元の計画（全 pair）のもの。部分計画の index でも slot の並びは同じ（token_slots を共有）。
    E-H12: device の計画は plan=None で、rw に畳んだ重み（`DevicePlan.weights`）を渡す（token 数は index の slot の並びから）。
    """
    import triton

    n = len(plan.token_slots) if plan is not None else int(index.slot_index.shape[0])
    if pairs.dtype != BF or pairs.device.type != "cuda" or pairs.dim() != 2 or pairs.shape[0] != n * TOP_K:
        raise BlockError("BLOCK fused combine needs a CUDA BF16 pair table [tokens*10, hidden]")
    combine = _kernels()[2]
    hidden = int(pairs.shape[1])
    dev = pairs.device
    if plan is not None and plan.folded_weights:
        host_w = torch.tensor(plan.folded_weights, dtype=torch.float32)
        w = host_w.pin_memory().to(dev, non_blocking=True)  # E-H20: 同期しない転送（値は同じ）
    else:
        w = rw.float().contiguous()
    y = torch.empty((n, hidden), dtype=BF, device=dev)
    combine[(n, triton.cdiv(hidden, 256))](pairs.contiguous(), index.slot_index, w, y, H=hidden, BN_=256, TOP_=TOP_K, num_warps=4)
    return y


def global_table(globals_rows: list[tuple[float, float, float]], device: torch.device) -> Tensor:
    """expert ごとの gate・up・down の global（FP32）を [expert, 3] の配列にする（kernel の引数）。"""
    return torch.tensor(globals_rows, dtype=torch.float32, device=device).reshape(-1, 3).contiguous()


__all__ = ["BK", "BN", "DEFAULT_TILING", "DeviceIndex", "Tiling", "check_cuda_dims", "combine_cuda", "fused_pairs_cuda", "fused_routed_cuda",
           "global_table", "make_device_index"]
