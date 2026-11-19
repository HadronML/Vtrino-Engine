"""E-H10: 2 段 cache の CUDA の検査（host の 3060 で実行。Mac は skip）。

- 融合 kernel の pair 出力の口（`fused_pairs_cuda`）と 1 つの加算器（`combine_cuda`）をつなぐと、従来の `fused_routed_cuda` と bit 一致。
- GPU 段の割合 100% の分割（部分計画＝全 expert）は従来の融合と bit 一致。
- GPU 段（融合）と RAM 段（C kernel の pair）を混ぜた出力と参照の差は、C kernel の既存の許容に収まる（配置で変わるのは
  pair の値を作る kernel の積和順だけ。加算順・丸めの回数は同じ）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tests.test_torch_device_routed_fused import _expert, _route
from vtrino_engine.backends.base import Route
from vtrino_engine.backends.cpu import native
from vtrino_engine.backends.reference.ops import BF, ReferenceBackend
from vtrino_engine.backends.torch_device.routed_fused import (
    TOP_K,
    assignments_of,
    layout_sequential,
    native_layout,
    pack_expert_bytes,
    plan_routed,
    subset_plan,
)

H, I = 256, 128


def _need_cuda() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA が無い（Mac は skip。host で実行）")
    return torch.device("cuda:0")


def _bank(seed: int, pool: int, tokens: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[int, dict[str, torch.Tensor]]]:
    gen = torch.Generator().manual_seed(seed)
    experts = {e: _expert(gen, H, I) for e in range(pool)}
    x = (torch.randn((tokens, H), generator=gen) * 0.3).to(BF)
    ids, rw = _route(gen, tokens, pool)
    return x, ids, rw, experts


def _globals(rows: torch.Tensor) -> torch.Tensor:
    from vtrino_engine.backends.torch_device.backend import _globals_of_rows

    return _globals_of_rows(rows, layout_sequential(hidden=H, inter=I))


@pytest.mark.parametrize("tokens", [1, 4, 8])
def test_pairs_then_combine_equals_the_fused_kernel_and_a_full_gpu_split(tokens: int) -> None:
    """pair 出力＋combine は fused_routed_cuda と bit 一致。全 expert の部分計画（GPU 段 100%）も同じ。"""
    from vtrino_engine.backends.torch_device.fused_routed_triton import combine_cuda, fused_pairs_cuda, fused_routed_cuda, make_device_index

    dev = _need_cuda()
    x, ids, rw, experts = _bank(70 + tokens, 16, tokens)
    layout = layout_sequential(hidden=H, inter=I)
    plan = plan_routed(ids.tolist(), rw.tolist())
    rows = torch.stack([pack_expert_bytes(experts[e], layout) for e in plan.experts]).to(dev)
    xd, rwd = x.to(dev), rw.to(dev)
    idx = make_device_index(plan, dev)
    want = fused_routed_cuda(xd, plan, layout, rows, _globals(rows), rwd, idx)
    pairs = fused_pairs_cuda(xd, plan, layout, rows, _globals(rows), idx)
    got = combine_cuda(pairs, plan, idx, rwd)
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))
    sub = subset_plan(plan, set(plan.experts))
    pairs2 = fused_pairs_cuda(xd, sub, layout, rows, _globals(rows), make_device_index(sub, dev))
    assert torch.equal(combine_cuda(pairs2, plan, idx, rwd).view(torch.int16), want.view(torch.int16))


@pytest.mark.parametrize("tokens", [1, 8])
def test_mixed_fused_and_c_kernel_pairs_stay_within_the_c_kernel_tolerance(tokens: int) -> None:
    """GPU 段（融合）と RAM 段（C kernel）を半分ずつにした 1 つの加算器の出力は、参照と C kernel の許容の中で一致する。"""
    from vtrino_engine.backends.torch_device.fused_routed_triton import combine_cuda, fused_pairs_cuda, make_device_index

    dev = _need_cuda()
    if not Path(native.__file__).with_name(native.LIB_NAME).is_file():
        native.build()
    moe = native.NativeMoE.shared()
    x, ids, rw, experts = _bank(90 + tokens, 16, tokens)
    layout = layout_sequential(hidden=H, inter=I)
    plan = plan_routed(ids.tolist(), rw.tolist())
    gpu = set(plan.experts[::2])
    ram = tuple(e for e in plan.experts if e not in gpu)
    sub = subset_plan(plan, gpu)
    rows = torch.stack([pack_expert_bytes(experts[e], layout) for e in sub.experts]).to(dev)
    pairs = fused_pairs_cuda(x.to(dev), sub, layout, rows, _globals(rows), make_device_index(sub, dev))
    host_rows = torch.stack([pack_expert_bytes(experts[e], layout) for e in range(16)]).numpy()
    bases = np.array([host_rows[e].ctypes.data for e in ram], np.uint64)
    start, tok, pair = assignments_of(plan, ram)
    host = moe.routed_pairs_raw(x, bases, start, tok, pair, native_layout(layout), pairs=tokens * TOP_K)
    pairs.index_copy_(0, torch.from_numpy(pair.astype(np.int64)).to(dev), torch.from_numpy(host[pair]).to(BF).to(dev))
    got = combine_cuda(pairs, plan, make_device_index(plan, dev), rw.to(dev)).float().cpu()
    ref = ReferenceBackend("cpu").routed_moe(x, Route(ids, rw), experts, {e: e for e in experts}).float()
    rel = float(torch.linalg.vector_norm(got - ref) / torch.linalg.vector_norm(ref))
    assert rel <= 1e-2, rel
