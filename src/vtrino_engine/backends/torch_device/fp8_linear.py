"""dense FP8（E4M3 block128）の線形の W8A16 経路（E-H2）。

- 読込み時（`prepare_fp8_weights`）に、FP8×BF16 scale の復元値が BF16 で厳密に表せるかを 1 回だけ検査する。
  破れていれば BLOCK する。検査済みの重みは `FP8Weight` として記録し、以後の呼出しで検査をやり直さない。
- 計算（`fp8_linear`）は CUDA の Triton kernel（`_fp8_w8a16_kernel`）で行う: FP8 の code を kernel 内で
  FP32 に復元し、block scale（BF16）を掛けて BF16 に厳密な値にし、BF16 の活性と FP32 で積和する。
  出力は FP32 の積和を BF16 へ丸める。数式は参照（`ReferenceBackend.linear`）と同じで、加算順だけが違う。
- CPU では kernel を使わず、準備した重みの参照復元（`FP8Weight.dense`）で計算する（CPU の bit 一致を壊さない）。

Triton は CUDA 経路の呼出しでだけ遅延 import する（CPU の import を軽く保つ）。
"""

from __future__ import annotations

try:
    import triton.language as tl  # type: ignore[import-not-found, unused-ignore]
except ImportError:
    tl = None  # type: ignore[assignment, unused-ignore]

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from vtrino_engine.backends.reference.ops import BF, block_dequant, matmul_rows
from vtrino_engine.backends.reference.state import check_tensor
from vtrino_engine.errors import BlockError

BLOCK = 128
DECODE_ROWS = 16  # E-H20: decode・検証 block の tile を使う行数の上限
# host 常駐の FP8 表（backend.HOST_RESIDENT_SUFFIXES と同じ語彙。循環 import を避けて複製し、テストで一致を検査する）。
_HOST_TABLE_SUFFIXES: tuple[str, ...] = ("embed.weight", ".ple.table")


def check_fp8_exact_bf16(codes: Tensor, scale: Tensor, name: str) -> FP8Weight:
    """FP8 code と BF16 scale から重みを作り、復元値が BF16 で厳密に表せるかを 1 回だけ検査する。

    破れていれば BLOCK する（丸めを伴う重みを黙って通さない）。成功したら検査済みの FP8Weight を返す。
    """
    if codes.dtype != torch.uint8 or codes.ndim != 2:
        raise BlockError(f"BLOCK {name}: FP8 code must be uint8[rows, cols]")
    if bool(((codes & 127) == 127).any()):  # NaN code は読込み時に 1 回だけ拒否（計算の呼出しで検査しない）
        raise BlockError(f"BLOCK {name}: E4M3 NaN code rejected (NaN code cannot be restored)")
    if scale.dtype != BF or scale.ndim != 2:
        raise BlockError(f"BLOCK {name}: FP8 block scale must be BF16[rows/128, cols/128]")
    rows, cols = codes.shape
    if scale.shape != (-(-rows // BLOCK), -(-cols // BLOCK)):
        raise BlockError(f"BLOCK {name}: block scale shape {tuple(scale.shape)} does not match {(rows, cols)}")
    wf_ok = _bf16_exact_blockwise(codes, scale)
    if not wf_ok:
        raise BlockError(f"BLOCK {name}: FP8 restored value cannot be represented exactly in BF16 (rounding would be involved)")
    return FP8Weight(codes=codes, scale=scale, name=name)


BLOCKWISE_ROWS = 4096  # 検査の行チャンク（FP32 の展開を全体でなく 1 チャンクに抑える。32 scale 行ぶん）


def _bf16_exact_blockwise(codes: Tensor, scale: Tensor) -> bool:
    """復元値が全て BF16 に厳密かを、行チャンクごとに判定する（全体の FP32 展開を作らない。判定は全体と同じ）。"""
    rows = codes.shape[0]
    for r0 in range(0, rows, BLOCKWISE_ROWS):
        r1 = min(rows, r0 + BLOCKWISE_ROWS)
        sc = scale[r0 // BLOCK : -(-r1 // BLOCK)]
        wf = block_dequant(codes[r0:r1], sc)
        if not torch.equal(wf.to(BF).float(), wf):
            return False
    return True


@dataclass(frozen=True)
class FP8Weight:
    """読込み時に検査済みの FP8 重み（code と BF16 block scale）。"""

    codes: Tensor
    scale: Tensor
    name: str

    def dense(self) -> Tensor:
        """参照の復元（FP32、BF16 に厳密）。CPU の計算と kernel の検査の基準に使う。"""
        return block_dequant(self.codes, self.scale)


def prepare_fp8_weights(weights: Mapping[str, Any], *, device: torch.device) -> dict[str, FP8Weight]:
    """重み辞書から FP8 の線形の重みを探し、読込み時に 1 回だけ検査して準備する。BF16 の重みは対象外。

    scale の無い FP8 は BLOCK する。戻り値の鍵は重みの名前（`.scale` を含まない）。
    """
    out: dict[str, FP8Weight] = {}
    for name, value in weights.items():
        if name.endswith((".scale", ".global")) or not isinstance(value, Tensor) or value.dtype != torch.uint8:
            continue
        if name.endswith(_HOST_TABLE_SUFFIXES):  # host 常駐の表（N-gram 等）は線形ではない。block scale も持たない
            continue
        if name + ".global" in weights:
            continue  # NVFP4 dense overlay weight (not FP8 block128)
        if name + ".scale" not in weights:
            raise BlockError(f"BLOCK {name}: FP8 code has no block scale")
        codes = check_tensor(value, name, device)
        scale = check_tensor(weights[name + ".scale"], name + ".scale", device)
        out[name] = check_fp8_exact_bf16(codes, scale, name)
    return out


def linear_cpu(x: Tensor, weight: FP8Weight) -> Tensor:
    """CPU の参照計算（ReferenceBackend.linear と同じ式・同じ加算順）。BF16[N,I] → BF16[N,O]。"""
    return matmul_rows(x.float(), weight.dense()).to(BF)


_KERNEL_CACHE: dict[str, Any] = {}


def _jit_e4m3() -> Any:
    """E4M3 → FP32 の整数 helper（sm_86 でも動く。型変換の fp8e4nv を使わない。e4m3_triton の正本）。"""
    from vtrino_engine.backends.torch_device.e4m3_triton import _jit_helper

    return _jit_helper()


def _w8a16_kernel() -> Any:
    """W8A16 の Triton kernel（初回の CUDA 呼出しで 1 回だけ定義し、以後は同じ JIT 関数を使う）。

    定義を毎回しないことが要る: 関数内で `@triton.jit` を定義すると、呼出しごとに JIT の経路を通り、
    kernel 本体（0.08 ms 程度）より固定費（約 4 ms）が大きくなる（host の 4060 で実測）。
    """
    kernel = _KERNEL_CACHE.get("w8a16")
    if kernel is not None:
        return kernel
    import triton  # type: ignore[import-not-found, unused-ignore]  # CUDA extra（Linux の triton）でのみ入る（core 依存にしない）
    import triton.language as tl  # type: ignore[import-not-found, unused-ignore]

    _e4m3_to_f32 = _jit_e4m3()
    globals()["_e4m3_to_f32"] = _e4m3_to_f32

    @triton.jit  # type: ignore[untyped-decorator, unused-ignore]
    def _kernel(x_ptr, code_ptr, scale_ptr, out_ptr, M, N, K, scale_stride, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, PREC: tl.constexpr, OUT_F32: tl.constexpr):  # type: ignore[no-untyped-def, unused-ignore]
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            rk = k0 + tl.arange(0, BK)
            xa = tl.load(x_ptr + rm[:, None] * K + rk[None, :], mask=(rm[:, None] < M) & (rk[None, :] < K), other=0.0)
            codes = tl.load(code_ptr + rn[None, :] * K + rk[:, None], mask=(rn[None, :] < N) & (rk[:, None] < K), other=0)
            w = _e4m3_to_f32(codes.to(tl.int32))
            s = tl.load(scale_ptr + (rn[None, :] // 128) * scale_stride + (k0 // 128), mask=rn[None, :] < N, other=1.0).to(tl.float32)
            wb = (w * s).to(tl.bfloat16).to(tl.float32)
            if PREC == 2:
                acc += tl.dot(xa.to(tl.bfloat16), wb.to(tl.bfloat16))  # E-H19: BF16 の tensor core（被演算子は BF16 で厳密）
            elif PREC == 1:
                acc += tl.dot(xa.to(tl.float32), wb, input_precision="tf32")
            else:
                acc += tl.dot(xa.to(tl.float32), wb, input_precision="ieee")
        if OUT_F32:
            tl.store(out_ptr + rm[:, None] * N + rn[None, :], acc, mask=(rm[:, None] < M) & (rn[None, :] < N))
        else:
            tl.store(out_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.bfloat16), mask=(rm[:, None] < M) & (rn[None, :] < N))

    _KERNEL_CACHE["w8a16"] = _kernel
    return _kernel


def linear_cuda(x: Tensor, weight: FP8Weight, prec: int = 1, out_f32: bool = False) -> Tensor:
    """CUDA の W8A16 kernel（Triton）。BF16[M,K] × FP8[N,K]（block128 の BF16 scale）→ BF16[M,N]（out_f32 なら FP32）。

    kernel 内で FP8 を FP32 へ復元し、scale を掛けて BF16 に丸める（復元値は BF16 に厳密。読込み時に検査済み）。
    BF16 の活性と FP32 で積和する。参照と違うのは K 方向の加算順だけ（block 単位の部分和）。
    prec は tl.dot の精度: 0 = ieee（FP32 の積和。参照に近い、比較用）、1 = tf32（既定、E-H8 の親の決定）、
    2 = BF16 の tensor core（E-H19 の prefill 用の実験。M が 64 以上は大きい tile）。
    out_f32 は FP32 の積和を丸めずに返す（E-H8c: HC の mix のように、積和の後で割ってから BF16 へ丸める式に使う）。
    """
    import triton

    if x.dtype != BF:
        raise BlockError("BLOCK W8A16 input must be BF16 (the kernel's products are exact only for BF16 activations)")
    m, k = x.shape
    if 1 <= m <= 8 and k % 4 == 0:
        from vtrino_engine.backends.torch_device.fused_routed_int8 import fp8_linear_dp4a_cuda

        fast = fp8_linear_dp4a_cuda(x, weight.codes, weight.scale, out_f32=bool(out_f32))
        if fast is not None:
            return fast
    if m >= 64 and k % 4 == 0 and int(weight.codes.numel()) <= 64_000_000:
        # P1: prefill の大行列は FP8→BF16 一括復元（厳密 BF16 値）＋ cuBLAS BF16 Tensor Core GEMM（15× 高速）
        from vtrino_engine.backends.torch_device.fused_routed_int8 import fp8_dequant_bf16_cuda

        w_bf16 = fp8_dequant_bf16_cuda(weight.codes, weight.scale)
        if w_bf16 is not None:
            y = torch.nn.functional.linear(x, w_bf16)
            return y.float() if out_f32 else y
    kernel = _w8a16_kernel()
    n = weight.codes.shape[0]
    out = torch.empty((m, n), dtype=torch.float32 if out_f32 else BF, device=x.device)
    bm, bn, warps = (64, 128, 8) if prec == 2 and m >= 64 else (16, 64, 4)
    extra: dict[str, int] = {}  # prefill は従来どおり Triton の既定の段数
    if m <= DECODE_ROWS:
        # E-H20: decode・検証 block（16 行以下）は N の tile を 32 にして program を倍にし、pipeline を 3 段にする（3060 で 1.1〜1.6 倍、
        # 帯域 100 → 140〜160 GB/s）。K 方向の積和の順は tile の N 幅に依らず、2560〜12288 × 2560〜8192 で出力が bit 一致（実機で確認）
        bn = 32
        extra["num_stages"] = 3
    grid = (triton.cdiv(m, bm), triton.cdiv(n, bn))
    kernel[grid](
        x.contiguous(), weight.codes.contiguous(), weight.scale.contiguous(), out, m, n, k, weight.scale.shape[1],
        BM=bm, BN=bn, BK=BLOCK, PREC=prec, OUT_F32=bool(out_f32), num_warps=warps, **extra,
    )
    return out


__all__ = ["BLOCK", "FP8Weight", "check_fp8_exact_bf16", "linear_cpu", "linear_cuda", "prepare_fp8_weights"]
