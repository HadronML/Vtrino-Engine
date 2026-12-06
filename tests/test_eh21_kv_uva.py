"""E-H21: host の pinned の KV の UVA の gather（`kv_uva.gather_rows_uva`）が CPU の行の引出しと同じ bytes を返す（CUDA）。"""

from __future__ import annotations

import pytest
import torch

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA が無い（host の GPU で実行）")


@needs_cuda
@pytest.mark.parametrize(("shape", "dtype"), [((4096, 2, 256), torch.uint8), ((4096, 2, 128), torch.uint8), ((4096, 2, 16), torch.uint8),
                                              ((4096, 2, 1), torch.float32)])
def test_uva_gather_equals_cpu_indexing(shape: tuple[int, ...], dtype: torch.dtype) -> None:
    from vtrino_engine.backends.torch_device.kv_uva import gather_rows_uva

    gen = torch.Generator().manual_seed(1)
    if dtype == torch.uint8:
        src = torch.randint(0, 256, shape, generator=gen, dtype=torch.uint8).pin_memory()
    else:
        src = torch.randn(shape, generator=gen).to(dtype).pin_memory()
    ids = torch.randint(0, shape[0], (2052,), generator=gen)
    bad = torch.zeros(1, dtype=torch.int32, device="cuda")
    got = gather_rows_uva(src, ids.cuda(), bad)
    torch.cuda.synchronize()
    assert int(bad.item()) == 0
    assert torch.equal(got.cpu().view(torch.uint8), src[ids].view(torch.uint8))


@needs_cuda
def test_uva_gather_marks_out_of_range_ids() -> None:
    from vtrino_engine.backends.torch_device.kv_uva import gather_rows_uva

    src = torch.arange(64 * 8, dtype=torch.uint8).reshape(64, 8).pin_memory()
    bad = torch.zeros(1, dtype=torch.int32, device="cuda")
    got = gather_rows_uva(src, torch.tensor([3, 64, -1, 5], device="cuda"), bad)
    torch.cuda.synchronize()
    assert int(bad.item()) != 0
    assert torch.equal(got[0].cpu(), src[3]) and torch.equal(got[3].cpu(), src[5])
    assert int(got[1].abs().sum()) == 0 and int(got[2].abs().sum()) == 0  # 範囲外は読まずに 0
