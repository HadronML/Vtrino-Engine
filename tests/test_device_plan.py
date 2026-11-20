"""E-H12 段 2: device の融合 routed の計画（`device_plan`）が host の計画（`plan_routed`＋`make_device_index`）と同じ意味であること。

block の数は固定（10×N）で、実際の block 数は device の値。行は物理 slot の番号（host は使う expert を集めた配列の行）。
比較は host の行を slot の表で写してから行う。host への読出しが無く、演算の列と形が値に依らないことも見る。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tests.test_device_routing import FORBIDDEN, _ops_of
from vtrino_engine.backends.torch_device.device_plan import device_plan
from vtrino_engine.backends.torch_device.fused_routed_triton import make_device_index
from vtrino_engine.backends.torch_device.routed_fused import BM, plan_routed


def _route(rng: np.random.Generator, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """重複 lane（filler）と重み 0 を含む ids・weights。"""
    ids = np.zeros((n, 10), dtype=np.int64)
    w = rng.random((n, 10)).astype(np.float32)
    pool = rng.choice(512, size=int(rng.integers(10, 40)), replace=False)
    for t in range(n):
        k = int(rng.integers(1, 11))  # 使える lane の数（残りは filler）
        ids[t, :k] = rng.choice(pool, size=k, replace=False)
        ids[t, k:] = ids[t, int(rng.integers(0, k))]
        w[t, k:] = 0.0 if rng.random() < 0.7 else w[t, k:]
        w[t, : k] /= w[t, :k].sum()
    return torch.from_numpy(ids), torch.from_numpy(w)


@pytest.mark.parametrize("n", [1, 2, 4, 8])
def test_device_plan_matches_the_host_plan(n: int) -> None:
    rng = np.random.default_rng(n)
    for _ in range(40):
        ids, w = _route(rng, n)
        slots = torch.full((512,), -1, dtype=torch.int64)
        perm = torch.from_numpy(rng.permutation(5000)[:512].astype(np.int64))
        slots[ids.reshape(-1).unique()] = perm[ids.reshape(-1).unique()]
        plan = plan_routed(ids.tolist(), w.tolist())
        host = make_device_index(plan, torch.device("cpu"))
        dev = device_plan(ids, w, slots)
        d = int(dev.n_blocks)
        assert d == plan.blocks and dev.blocks == 10 * n
        assert dev.experts[:d].tolist() == list(plan.block_expert)
        assert bool((dev.experts[d:] == 512).all())
        to_slot = torch.tensor([int(slots[e]) for e in plan.experts], dtype=torch.int64)
        assert torch.equal(dev.index.blk_row[:d], to_slot[host.blk_row])
        assert torch.equal(dev.index.blk_tok[:d], host.blk_tok)
        assert torch.equal(dev.index.blk_pair[: d * BM], host.blk_pair)
        assert bool((dev.index.blk_tok[d:] == -1).all()) and bool((dev.index.blk_pair[d * BM:] == -1).all())
        assert torch.equal(dev.index.slot_index, host.slot_index)
        assert torch.equal(dev.index.pair_tok, host.pair_tok)
        live = host.pair_tok >= 0
        assert torch.equal(dev.index.pair_row[live], to_slot[host.pair_row[live]])
        assert bool((dev.index.pair_row[~live] == 0).all())
        assert torch.equal(dev.weights, torch.tensor(plan.folded_weights, dtype=torch.float32))


def test_device_plan_has_no_host_read_and_a_fixed_op_trace() -> None:
    rng = np.random.default_rng(0)
    traces = []
    for _ in range(3):
        ids, w = _route(rng, 8)
        slots = torch.arange(512, dtype=torch.int64)
        trace = _ops_of(lambda ids=ids, w=w, slots=slots: device_plan(ids, w, slots))
        assert not [op for op, _ in trace if any(word in op for word in FORBIDDEN)]
        traces.append(trace)
    assert traces[0] == traces[1] == traces[2]
    meta = torch.device("meta")
    out = device_plan(torch.empty(8, 10, dtype=torch.int64, device=meta), torch.empty(8, 10, device=meta),
                      torch.empty(512, dtype=torch.int64, device=meta))
    assert out.index.blk_tok.shape == (80, BM)


@pytest.mark.parametrize("tokens", [1, 4, 8])
def test_planned_routed_on_the_slot_buffer_is_bit_identical_to_the_host_plan(tokens: int) -> None:
    """device の計画で slot の buffer 全体から行を引いた計算（模倣）が、host の計画（集めた行）の模倣と bit 一致する。"""
    from tests.test_torch_device_routed_fused import H, I
    from tests.test_two_tier_pairs import _dynamic_case, _rows
    from vtrino_engine.backends.torch_device.device_plan import emulate_planned
    from vtrino_engine.backends.torch_device.routed_fused import combine_pairs, emulate_pairs, layout_sequential, pack_expert_bytes

    x, ids, rw, experts = _dynamic_case(tokens, tokens, 14)
    layout = layout_sequential(hidden=H, inter=I)
    plan = plan_routed(ids.tolist(), rw.tolist())
    expect = combine_pairs(plan, emulate_pairs(x, plan, layout, _rows(experts, plan.experts), torch.device("cpu")), rw)
    # slot の buffer: expert を散らばった slot に置き、空き slot はゴミで埋める
    rng = np.random.default_rng(tokens)
    width = int(pack_expert_bytes(experts[0], layout).shape[0])
    buffer = torch.from_numpy(rng.integers(0, 256, size=(40, width), dtype=np.uint8))
    slots = torch.full((512,), -1, dtype=torch.int64)
    for e, s in zip(sorted(experts), rng.permutation(40)[: len(experts)], strict=False):
        buffer[int(s)] = pack_expert_bytes(experts[e], layout)
        slots[e] = int(s)
    got = emulate_planned(x, device_plan(ids, rw, slots), layout, buffer)
    assert torch.equal(got, expect)
