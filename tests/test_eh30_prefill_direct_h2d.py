"""E-H30: Prefill 直接 H2D DMA（cudaHostRegister + vt_h2d_copy_async）と prefill_route の一括 D2H 同期削減の検査。"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from vtrino_engine.backends.reference.dynamic_route import DynamicPolicy, prefill_route

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA が無い（GPU host で流す）")


@needs_cuda
@pytest.mark.parametrize("selection", ["drop", "refill"])
def test_prefill_route_cuda_matches_cpu_bit_exact(selection: str) -> None:
    """E-H30: CUDA の prefill_route（一括 D2H）が CPU 参照と全フィールド完全一致する。"""
    g = torch.Generator().manual_seed(301 if selection == "drop" else 302)
    raw_cpu = torch.randn(128, 512, generator=g, dtype=torch.bfloat16)
    resident = tuple(range(0, 512, 5))
    policy = DynamicPolicy(threshold=0.015, token_cap=16, layer_cap=10, prefill_cap=16, selection=selection)
    ref = prefill_route(raw_cpu, resident, policy)
    got = prefill_route(raw_cpu.to("cuda"), resident, policy)
    assert torch.equal(got.ids.cpu(), ref.ids)
    assert torch.allclose(got.weights.cpu(), ref.weights, atol=1e-6)
    assert got.loads == ref.loads
    assert got.kept == ref.kept
    assert got.hits == ref.hits
    assert got.misses == ref.misses
    assert got.forced == ref.forced
    assert got.refilled == ref.refilled
    assert got.dropped == pytest.approx(ref.dropped, abs=1e-6)


@needs_cuda
def test_direct_h2d_copy_from_uva_registered_ndarray_is_bit_exact() -> None:
    """E-H30: cudaHostRegister 済み ndarray からの enqueue_direct_h2d が staging 経由と bit 一致する。"""
    from vtrino_engine.backends.cuda.staging import CudaLane, open_stage
    from vtrino_engine.backends.torch_device.uva_host import UvaRegistry

    nbytes = 1 << 20  # 1 MiB
    stage = open_stage(torch.device("cuda:0"), slots=4, payload_bytes=nbytes, rows=4)
    assert isinstance(stage.lane, CudaLane)
    rng = np.random.default_rng(303)
    src = rng.integers(0, 256, size=nbytes, dtype=np.uint8)
    reg = UvaRegistry()
    reg.ensure((src,))
    ev = stage.lane.enqueue_direct_h2d(src_ptr=int(src.ctypes.data), nbytes=nbytes, dst_slot=2, after=None)
    assert ev is not None
    stage.lane.wait(ev)
    got = stage.buffer[2].cpu().numpy()
    assert np.array_equal(got, src)
