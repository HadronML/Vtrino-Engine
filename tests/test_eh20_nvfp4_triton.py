"""E-H20: NVFP4 の復元の Triton kernel（`nvfp4_decode_fp32_cuda`）が参照の `ops.nvfp4_decode(...).float()` と bit 一致する（3060）。

全 nibble・NaN 以外の全 E4M3 の scale code（subnormal・0 を含む）・いろいろな global、と配布の drafter の実寸の形で比べる。
"""

from __future__ import annotations

import pytest
import torch

from vtrino_engine.backends.reference.ops import nvfp4_decode

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA が無い（Mac は skip。host の 3060 で実行）")


@needs_cuda
@pytest.mark.parametrize("shape", [(16, 32), (7, 2560), (2560, 7680), (1024, 2560)])
@pytest.mark.parametrize("global_value", [1.0, 0.0123, 3.7e-4, 517.25])
def test_triton_decode_is_bit_identical_to_the_reference(shape: tuple[int, int], global_value: float) -> None:
    from vtrino_engine.backends.torch_device.nvfp4_triton import nvfp4_decode_fp32_cuda

    o, k = shape
    gen = torch.Generator().manual_seed(o * 31 + k)
    data = torch.randint(0, 256, (o, k // 2), generator=gen, dtype=torch.uint8).cuda()
    codes = torch.tensor([c for c in range(256) if c & 127 != 127], dtype=torch.uint8)
    block = codes[torch.randint(0, len(codes), (o, k // 16), generator=gen)].cuda()
    g = torch.tensor([global_value], dtype=torch.float32).cuda()
    want = nvfp4_decode(data, block, g.reshape(())).float()
    got = nvfp4_decode_fp32_cuda(data, block, g)
    assert got.dtype == torch.float32 and got.shape == want.shape
    assert torch.equal(got.view(torch.int32), want.view(torch.int32))  # -0.0 も含めて bit 一致


@needs_cuda
def test_every_scale_code_and_nibble_is_covered() -> None:
    from vtrino_engine.backends.torch_device.nvfp4_triton import nvfp4_decode_fp32_cuda

    codes = [c for c in range(256) if c & 127 != 127]
    o = len(codes)
    block = torch.tensor(codes, dtype=torch.uint8).reshape(o, 1).cuda()
    lo = torch.arange(8, dtype=torch.uint8)  # 低 nibble 0〜7、高 nibble 8〜15（1 行 16 要素で全 16 通り）
    data = (lo | ((lo + 8) << 4)).reshape(1, 8).repeat(o, 1).cuda()
    g = torch.tensor([0.75], dtype=torch.float32).cuda()
    want = nvfp4_decode(data, block, g.reshape(())).float()
    got = nvfp4_decode_fp32_cuda(data, block, g)
    assert torch.equal(got.view(torch.int32), want.view(torch.int32))


@needs_cuda
@pytest.mark.parametrize("n", [1, 37, 2052])
def test_kv_value_decode_with_per_row_global_is_bit_identical(n: int) -> None:
    """KV の V（[n, kvh, d/2]、行ごとの global [n, kvh, 1]）の復元が参照の BF16 と bit 一致する。"""
    from vtrino_engine.backends.torch_device.nvfp4_triton import nvfp4_decode_rows_bf16_cuda

    kvh, d = 2, 256
    gen = torch.Generator().manual_seed(n)
    data = torch.randint(0, 256, (n, kvh, d // 2), generator=gen, dtype=torch.uint8).cuda()
    codes = torch.tensor([c for c in range(256) if c & 127 != 127], dtype=torch.uint8)
    block = codes[torch.randint(0, len(codes), (n, kvh, d // 16), generator=gen)].cuda()
    g = (torch.rand(n, kvh, 1, generator=gen) * 3 + 1e-3).float().cuda()
    want = nvfp4_decode(data, block, g)
    got = nvfp4_decode_rows_bf16_cuda(data, block, g)
    assert got.dtype == torch.bfloat16 and torch.equal(got.view(torch.int16), want.view(torch.int16))
