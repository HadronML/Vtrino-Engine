"""GDN in_proj_qkv の BF16 QDQ 変換が学習後評価の正本とビット一致することを検査する。

正本は Vtrino-V1-Flash `gb2_recovery_precision.exact_bf16` と `phase0.e4m3_decode`。本テストは正本を import せず、
正本で作った決定的入力の期待 SHA を固定値として持つ（正本を依存に入れず、同一の結果だけを照合する）。
期待 SHA は `golden_gdn_qdq.py`（正本 `exact_bf16` で生成）の出力。
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from vtrino_engine.dist.contract import TensorSpec
from vtrino_engine.dist.io import Tensor
from vtrino_engine.dist.precision import BLOCK, QdqSlot, decode_e4m3, exact_bf16_bits, qdq_bf16_bits, qdq_bf16_tensor, scale_to_f32
from vtrino_engine.errors import BlockError

# 正本 exact_bf16 の出力（BF16 上位16bit、<u2）の SHA。入力も決定的な算術式で作る。
GOLDEN_ROWS, GOLDEN_COLS = 300, 260
GOLDEN_BF16_SHA = "16c87964b6485df734ebad612ae82cc0090620e3e60a50cb8c6818001bde4276"
GOLDEN_CODES_SHA = "4a77901cded193a2922890ad7e7d2011ac8446c0029f5c9030af0db7befe66ac"
GOLDEN_SCALE_SHA = "4c28b9d341cddcacb6329234bc1cebabb30892c313603fa4739d521392f38696"


def golden_inputs() -> tuple[np.ndarray, np.ndarray]:
    """正本の基準生成と同じ決定的 FP8 code と BF16 2冪 scale を作る。乱数は使わない。"""
    i = np.arange(GOLDEN_ROWS, dtype=np.int64)[:, None]
    j = np.arange(GOLDEN_COLS, dtype=np.int64)[None, :]
    codes = ((i * 131 + j * 37 + i * j) % 256).astype(np.uint8)
    codes[(codes & 127) == 127] = 0x7E
    bands, blocks = (GOLDEN_ROWS + 127) // 128, (GOLDEN_COLS + 127) // 128
    bb = np.arange(bands)[:, None]
    bc = np.arange(blocks)[None, :]
    exps = (bb * 5 + bc * 3) % 16 - 12
    scale_bits = ((exps + 127) << 7).astype(np.uint16)
    return codes, scale_bits


def test_golden_inputs_match_canonical_source() -> None:
    """入力の生成式が正本と同じ（SHA で固定）。ここが変わると比較が無意味になる。"""
    codes, scale_bits = golden_inputs()
    assert hashlib.sha256(codes.tobytes()).hexdigest() == GOLDEN_CODES_SHA
    assert hashlib.sha256(scale_bits.astype("<u2").tobytes()).hexdigest() == GOLDEN_SCALE_SHA


def test_qdq_matches_canonical_exact_bf16_bits() -> None:
    """変換後の BF16 bit 列が正本 exact_bf16 の出力とビット一致する（全要素の SHA）。"""
    codes, scale_bits = golden_inputs()
    bits = qdq_bf16_bits(codes, scale_bits)
    assert bits.dtype == np.uint16 and bits.shape == (GOLDEN_ROWS, GOLDEN_COLS)
    assert hashlib.sha256(bits.astype("<u2").tobytes()).hexdigest() == GOLDEN_BF16_SHA


def test_qdq_tensor_reader_matches_bits_and_is_bounded() -> None:
    """Tensor の reader が同じ BF16 bytes を返し、共有枠は1行列だけを保持する。"""
    codes, scale_bits = golden_inputs()
    code_raw = codes.tobytes()
    scale_raw = scale_bits.astype("<u2").tobytes()
    code_t = Tensor(TensorSpec("F8_E4M3", codes.shape), lambda o, n: code_raw[o:o + n])
    scale_t = Tensor(TensorSpec("BF16", scale_bits.shape), lambda o, n: scale_raw[o:o + n])
    slot = QdqSlot()
    qdq = qdq_bf16_tensor(code_t, scale_t, shape=codes.shape, slot=slot, key="a")
    assert qdq.spec == TensorSpec("BF16", codes.shape)
    whole = b"".join(qdq.read(o, min(4096, qdq.spec.size - o)) for o in range(0, qdq.spec.size, 4096))
    expected = qdq_bf16_bits(codes, scale_bits).astype("<u2").tobytes()
    assert whole == expected
    assert hashlib.sha256(whole).hexdigest() == GOLDEN_BF16_SHA
    # 別 key へ切り替えると枠が差し替わる（全 tensor を同時保持しない）。
    other = qdq_bf16_tensor(code_t, scale_t, shape=codes.shape, slot=slot, key="b")
    assert other.read(0, 2) == expected[:2]
    assert slot.key == "b"


def test_e4m3_decode_matches_canonical_table() -> None:
    """E4M3FN の復号が既知値（正本 phase0.e4m3_decode と同式）と一致する。"""
    assert decode_e4m3(np.array([0x00, 0x38, 0x40, 0x7E, 0xB8, 0x01], np.uint8)).tolist() == [0.0, 1.0, 2.0, 448.0, -1.0, 2.0**-9]
    with pytest.raises(BlockError, match="NaN"):
        decode_e4m3(np.array([0x7F], np.uint8))


def test_exact_bf16_rejects_rounding() -> None:
    """BF16 で丸めが必要な値は BLOCK（正本 exact_bf16 と同じ fail-closed）。"""
    with pytest.raises(BlockError, match="rounding"):
        exact_bf16_bits(np.array([1.0 + 2.0**-20], np.float32))
    assert exact_bf16_bits(np.array([1.5, -2.0], np.float32)).tolist() == [0x3FC0, 0xC000]


def test_scale_rejects_nonpositive_and_nonfinite() -> None:
    """scale は有限の正数だけを受理する。"""
    assert scale_to_f32(np.array([0x3F80], np.uint16)).tolist() == [1.0]
    for bad in (0x0000, 0x8000, 0x7F80):
        with pytest.raises(BlockError):
            scale_to_f32(np.array([bad], np.uint16))


def test_block_boundary_uses_block_scale() -> None:
    """128境界をまたぐ行・列で、それぞれ自分の block scale を使う。"""
    codes = np.full((BLOCK + 1, BLOCK + 1), 0x38, np.uint8)  # 全て 1.0
    scale_bits = np.array([[0x3F80, 0x4000], [0x4080, 0x3F00]], np.uint16)  # 1, 2, 4, 0.5
    bits = qdq_bf16_bits(codes, scale_bits)
    assert bits[0, 0] == 0x3F80 and bits[0, BLOCK] == 0x4000
    assert bits[BLOCK, 0] == 0x4080 and bits[BLOCK, BLOCK] == 0x3F00


def test_scale_shape_must_match_weight() -> None:
    """block 数が重みと合わない scale は BLOCK。"""
    with pytest.raises(BlockError):
        qdq_bf16_bits(np.zeros((BLOCK, BLOCK), np.uint8), np.zeros((2, 2), np.uint16))
