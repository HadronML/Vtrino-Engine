"""E-H20: W8A16 の decode・検証 block（16 行以下）の tile（BN=32・3 段）が、従来の tile（BN=64・既定の段数）と bit 一致する（3060）。"""

from __future__ import annotations

import pytest
import torch

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA が無い（Mac は skip。host の 3060 で実行）")


@needs_cuda
@pytest.mark.parametrize("m", [1, 2, 4, 5, 8, 16])
@pytest.mark.parametrize("prec", [0, 1])
@pytest.mark.parametrize("out_f32", [False, True])
@pytest.mark.parametrize("shape", [(2560, 2560), (12288, 2560), (2560, 8192), (520, 2560)])
def test_decode_tile_is_bit_identical_to_the_previous_tile(m: int, prec: int, out_f32: bool, shape: tuple[int, int]) -> None:
    import triton

    from vtrino_engine.backends.torch_device.fp8_linear import BLOCK, FP8Weight, _w8a16_kernel, linear_cuda

    n, k = shape
    gen = torch.Generator(device="cuda").manual_seed(n + k + m)
    codes = torch.randint(0, 255, (n, k), dtype=torch.uint8, device="cuda", generator=gen)
    codes[(codes & 127) == 127] = 0
    scale = (torch.rand((-(-n // BLOCK), -(-k // BLOCK)), device="cuda", generator=gen) * 0.01 + 1e-3).to(torch.bfloat16)
    w = FP8Weight(codes=codes, scale=scale, name="t")
    x = (torch.randn(m, k, device="cuda", generator=gen) * 0.5).to(torch.bfloat16)
    old = torch.empty((m, n), dtype=torch.float32 if out_f32 else torch.bfloat16, device="cuda")
    _w8a16_kernel()[(triton.cdiv(m, 16), triton.cdiv(n, 64))](x, codes, scale, old, m, n, k, scale.shape[1], BM=16, BN=64, BK=BLOCK,
                                                             PREC=prec, OUT_F32=out_f32, num_warps=4)
    new = linear_cuda(x, w, prec=prec, out_f32=out_f32)
    assert torch.equal(new, old)
