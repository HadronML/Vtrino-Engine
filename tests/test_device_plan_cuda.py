"""E-H12 段 2（CUDA、GPU host で実行）: device の計画で slot の buffer 全体を行にした融合 routed が、host の計画（集めた行）の
融合 routed と bit 一致すること（同じ kernel、空き block は全行 −1 で何も書かない）。Mac では skip。
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tests.test_torch_device_routed_fused import H, I, _expert
from vtrino_engine.backends.reference.ops import BF

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


@pytest.mark.parametrize("tokens", [1, 4, 8])
def test_cuda_planned_routed_matches_the_host_planned_fused_kernel(tokens: int) -> None:
    from vtrino_engine.backends.torch_device.device_plan import device_plan, slot_globals
    from vtrino_engine.backends.torch_device.fused_routed_triton import combine_cuda, fused_pairs_cuda, fused_routed_cuda
    from vtrino_engine.backends.torch_device.routed_fused import layout_sequential, pack_expert_bytes, plan_routed

    dev = torch.device("cuda:0")
    gen = torch.Generator().manual_seed(tokens)
    pool = 20
    experts = {e: _expert(gen, H, I) for e in range(pool)}
    layout = layout_sequential(hidden=H, inter=I)
    rng = np.random.default_rng(tokens)
    ids_rows, rw_rows = [], []
    for _t in range(tokens):
        kept = rng.choice(pool, size=7, replace=False).tolist()
        w = rng.random(10).astype(np.float32)
        w[7:] = 0.0
        w[:7] /= w[:7].sum()
        ids_rows.append(kept + [kept[0]] * 3)
        rw_rows.append(w.tolist())
    ids = torch.tensor(ids_rows, dtype=torch.int64)
    rw = torch.tensor(rw_rows, dtype=torch.float32)
    x = (torch.randn((tokens, H), generator=gen) * 0.3).to(BF).to(dev)
    width = int(pack_expert_bytes(experts[0], layout).shape[0])
    buffer = torch.from_numpy(rng.integers(0, 256, size=(64, width), dtype=np.uint8)).to(dev)
    slots = torch.full((512,), -1, dtype=torch.int64)
    for e, s in zip(range(pool), rng.permutation(64)[:pool], strict=False):
        buffer[int(s)] = pack_expert_bytes(experts[e], layout).to(dev)
        slots[e] = int(s)
    plan = plan_routed(ids.tolist(), rw.tolist())
    rows = torch.stack([buffer[int(slots[e])] for e in plan.experts])
    offsets = (layout.gate.glob, layout.up.glob, layout.down.glob)
    expect = fused_routed_cuda(x, plan, layout, rows, slot_globals(rows, offsets), rw.to(dev))
    dplan = device_plan(ids.to(dev), rw.to(dev), slots.to(dev))
    pairs = fused_pairs_cuda(x, None, layout, buffer, slot_globals(buffer, offsets), dplan.index, shape=(dplan.blocks, tokens))
    got = combine_cuda(pairs, None, dplan.index, dplan.weights)
    assert torch.equal(got, expect)
