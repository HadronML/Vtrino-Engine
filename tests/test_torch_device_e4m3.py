"""E-H8: E4M3FN の byte → FP32 を整数演算で行う helper（sm_86 の Triton は fp8e4nv を扱えない）。

- CPU: helper と同じ式の torch 版が、参照の e4m3_decode と全 finite code（254 個）で bit 一致する。
- CUDA（host の GPU で実行。Mac は skip）: Triton の helper 自体が同じ値を出す（sm_86 を含む全 GPU で同じ）。
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from vtrino_engine.backends.reference.ops import e4m3_decode
from vtrino_engine.backends.torch_device.e4m3_triton import e4m3_bits_to_f32_torch, e4m3_triton_probe

cuda = pytest.mark.cuda
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA が無い（Mac は skip。host の GPU で実行）")


def _finite_codes() -> torch.Tensor:
    """NaN（0x7F・0xFF）を除く 256 code の uint8 列（254 個）。"""
    codes = torch.arange(256, dtype=torch.int64)
    return codes[(codes & 127) != 127].to(torch.uint8)


def test_integer_formula_matches_the_reference_decode_for_every_finite_code() -> None:
    """式の検査: 254 個の finite code で、符号つきの 0 を含めて bit 一致。"""
    codes = _finite_codes()
    got = e4m3_bits_to_f32_torch(codes).view(torch.int32)
    ref = e4m3_decode(codes).view(torch.int32)
    assert torch.equal(got, ref)


def test_integer_formula_covers_subnormals_and_the_largest_finite_value() -> None:
    """境界: 非正規数（指数 0）の最小 2^-9、最大の finite 448（0x7E）、負の 0（0x80）。"""
    vals = e4m3_bits_to_f32_torch(torch.tensor([0x01, 0x7E, 0x80, 0xFE], dtype=torch.uint8))
    assert float(vals[0]) == 2.0**-9
    assert float(vals[1]) == 448.0
    assert float(vals[2]) == 0.0 and bool(torch.signbit(vals[2]))
    assert float(vals[3]) == -448.0


@cuda
@needs_cuda
def test_triton_helper_matches_the_reference_on_this_gpu() -> None:
    """Triton の helper（この GPU の実際の kernel）が、参照と finite code の全てで bit 一致する。"""
    got = e4m3_triton_probe("cuda:0").cpu()  # code 順の FP32[256]
    codes = _finite_codes()
    ref = e4m3_decode(codes)
    assert torch.equal(got[codes.long()].view(torch.int32), ref.view(torch.int32))
