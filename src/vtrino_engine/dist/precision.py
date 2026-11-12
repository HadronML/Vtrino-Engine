"""GDN in_proj_qkv の FP8 block128 を、学習後評価 engine と同じ厳密 BF16 値へ変換する。

正本（Vtrino-V1-Flash、参照のみ。コードは複製せず式だけを写す）:
- `src/vtrino/train/gb2_recovery_export.py:383-427` `eval_snapshot`: 公開 FP8 byte と scale から
  `precision.exact_bf16` で作った BF16 値を、評価 engine の重みとして使う。
- `src/vtrino/train/gb2_recovery_precision.py:62-68` `exact_bf16`: 値が BF16 に丸め無しで入ることを検査する。
- `src/vtrino/analysis/phase0.py:28-37` `e4m3_decode`、`124-129` `fp8_block_dequant`: E4M3 復号と 128×128 scale の掛け算。

変換は `weight * scale` を FP32 で計算し、全要素が BF16 へ丸め無しで入ることを確かめる。丸めが入る場合は
BLOCK する（黙って精度を変えない）。scale が2冪なら積は常に厳密（E4M3 の4有効bit × 2冪 ⊂ BF16）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from vtrino_engine.dist.contract import TensorSpec
from vtrino_engine.dist.io import Tensor
from vtrino_engine.errors import BlockError

BLOCK = 128
QDQ_RECIPE = "gdn-in-proj-qkv-fp8-block128-to-bf16-exact-qdq-v1"


@dataclass
class QdqSlot:
    """直近1行列のBF16 payloadだけを保持する共有枠（全GDN層を同時保持しない）。"""

    key: str = ""
    raw: bytes = field(default=b"", repr=False)


def decode_e4m3(codes: np.ndarray) -> np.ndarray:
    """E4M3FN の byte を FP32 へ復号する（NaN encoding は BLOCK）。正本 `phase0.e4m3_decode` と同式。"""
    if codes.dtype != np.uint8:
        raise BlockError("E4M3 storage must be uint8")
    mag = codes & np.uint8(127)
    if np.any(mag == 127):
        raise BlockError("E4M3 NaN encoding rejected")
    exp = (mag >> np.uint8(3)).astype(np.int32)
    frac = (mag & np.uint8(7)).astype(np.float32)
    normal = (np.float32(1) + frac / np.float32(8)) * np.exp2(exp - 7).astype(np.float32)
    decoded = np.where(exp == 0, frac * np.float32(2.0**-9), normal)
    return np.where(codes & np.uint8(128), -decoded, decoded).astype(np.float32)


def scale_to_f32(scale_bits: np.ndarray) -> np.ndarray:
    """BF16 bit（uint16）を FP32 へ厳密に拡張し、有限の正数だけを受理する。"""
    value = (scale_bits.astype(np.uint32) << np.uint32(16)).view(np.float32)
    if not np.isfinite(value).all() or np.any(value <= 0):
        raise BlockError("FP8 block scale must be a finite positive number")
    return value


def exact_bf16_bits(value: np.ndarray) -> np.ndarray:
    """FP32 値が BF16 へ丸め無しで入ることを検査し、上位16bit（uint16）を返す。

    正本 `exact_bf16` と同じく、RNE で丸めた値とのビット一致を要求する。丸めが入れば BLOCK。
    """
    if not np.isfinite(value).all():
        raise BlockError("FP8 QDQ value is non-finite")
    bits = np.ascontiguousarray(value, dtype=np.float32).view(np.uint32)
    rounded = (bits + (np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1)))) & np.uint32(0xFFFF0000)
    if not np.array_equal(bits, rounded):
        raise BlockError("FP8 QDQ cannot be represented exactly in BF16 (rounding required)")
    return (bits >> np.uint32(16)).astype(np.uint16)


def scale_bits_exact(scale: Tensor) -> np.ndarray:
    """ModelOpt 形の F32 scale [a,1,b,1] を、BF16 bit [a,b]（上位16bit）へ厳密に戻す。

    低位16bit が1つでも立つ（BF16 で丸めが入る）scale は BLOCK する。配布・照合の両方で同じ検査を使う。
    """
    if scale.spec.dtype != "F32" or len(scale.spec.shape) != 4 or scale.spec.shape[1] != 1 or scale.spec.shape[3] != 1:
        raise BlockError("FP8 scale must be F32 with shape [a,1,b,1]")
    raw = np.frombuffer(scale.read(0, scale.spec.size), "<u4").astype(np.uint32)
    if np.any(raw & np.uint32(0xFFFF)):
        raise BlockError("FP8 scale cannot be represented exactly in BF16 (rounding required)")
    a, _, b, _ = scale.spec.shape
    return (raw >> np.uint32(16)).astype("<u2").reshape(a, b)


def qdq_bf16_bits(codes: np.ndarray, scale_bits: np.ndarray) -> np.ndarray:
    """FP8 code [r,c] と BF16 scale [ceil(r/128),ceil(c/128)] から BF16 bit [r,c] を作る。

    128行の帯ごとに計算し、FP32 の一時配列を帯の大きさに抑える（全行列を FP32 展開しない）。
    """
    if codes.ndim != 2 or codes.dtype != np.uint8 or scale_bits.dtype != np.uint16:
        raise BlockError("invalid shape/dtype for FP8 code/BF16 scale")
    rows, cols = codes.shape
    scales = scale_to_f32(scale_bits)
    if scales.shape != ((rows + BLOCK - 1) // BLOCK, (cols + BLOCK - 1) // BLOCK):
        raise BlockError("FP8 block scale shape does not match the weight")
    out = np.empty((rows, cols), np.uint16)
    for r0 in range(0, rows, BLOCK):
        r1 = min(r0 + BLOCK, rows)
        weight = decode_e4m3(codes[r0:r1])
        column_scale = np.repeat(scales[r0 // BLOCK], BLOCK)[:cols]
        out[r0:r1] = exact_bf16_bits((weight * column_scale[None, :]).astype(np.float32))
    return out


def qdq_bf16_tensor(codes: Tensor, scales: Tensor, *, shape: tuple[int, int], slot: QdqSlot, key: str) -> Tensor:
    """FP8 weight と BF16 scale の reader から、BF16 の評価値を読む Tensor を作る。

    `slot` は全 QDQ tensor で共有する単一枠。直近1行列の BF16 payload だけを保持し、非常駐 GDN の
    全層を同時にメモリへ残さない（1行列 ≈ 2 byte × rows × cols）。
    """
    rows, cols = shape
    if codes.spec != TensorSpec("F8_E4M3", (rows, cols)) or scales.spec.dtype != "BF16":
        raise BlockError("invalid QDQ input dtype/shape")
    if scales.spec.shape != ((rows + BLOCK - 1) // BLOCK, (cols + BLOCK - 1) // BLOCK):
        raise BlockError("QDQ scale shape does not match the weight")
    spec = TensorSpec("BF16", (rows, cols))

    def produce() -> bytes:
        scale_bits = np.frombuffer(scales.read(0, scales.spec.size), dtype="<u2").reshape(scales.spec.shape)
        out = np.empty((rows, cols), np.uint16)
        for r0 in range(0, rows, BLOCK):
            r1 = min(r0 + BLOCK, rows)
            band = np.frombuffer(codes.read(r0 * cols, (r1 - r0) * cols), np.uint8).reshape(r1 - r0, cols)
            out[r0:r1] = qdq_bf16_bits(band, scale_bits[r0 // BLOCK:r0 // BLOCK + 1])
        return out.astype("<u2").tobytes()

    def reader(offset: int, count: int) -> bytes:
        if slot.key != key:
            slot.raw = b""
            slot.raw = produce()
            slot.key = key
        return slot.raw[offset:offset + count]

    return Tensor(spec, reader)
