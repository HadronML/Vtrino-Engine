"""E-H38: Prefill 高速化（prefill 中の OpGraphs 抑止・C++/cuBLAS タイル実行・融合 dequant・ゼロコピー silu_mul）の検査。"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from vtrino_engine.backends.torch_device.fused_routed_int8 import (
    prefill_routed_cublas_cuda,
    prefill_routed_tile_cuda,
    release_prefill_scratch,
)
from vtrino_engine.backends.torch_device.fused_routed_triton import DEFAULT_TILING, fused_pairs_cuda, make_device_index
from vtrino_engine.backends.torch_device.op_graphs import OpGraphs, ReplayGraph
from vtrino_engine.backends.torch_device.routed_fused import Layout, Proj, plan_routed

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA が無い（GPU host で流す）")


def test_op_graphs_suspended_runs_eager_without_capturing() -> None:
    """E-H38a: suspended=True の間は token 数 ≤ 8 でも graph capture を行わず eager 実行する。"""
    graphs = OpGraphs(torch.device("cpu"), None, factory=ReplayGraph)
    x = torch.ones((2, 4), dtype=torch.float32)
    graphs.suspended = True
    y1 = graphs.run(("k",), lambda a: a + 1.0, (x,))
    y2 = graphs.run(("k",), lambda a: a + 1.0, (x,))
    assert torch.equal(y1, x + 1.0)
    assert torch.equal(y2, x + 1.0)
    assert graphs.stats["captures"] == 0
    assert graphs.stats["replays"] == 0
    graphs.suspended = False
    _ = graphs.run(("k",), lambda a: a + 1.0, (x,))
    _ = graphs.run(("k",), lambda a: a + 1.0, (x,))
    assert graphs.stats["captures"] == 1


@needs_cuda
def test_prefill_routed_tile_cuda_matches_reference_and_supports_row_indices() -> None:
    """E-H38b: C++/cuBLAS タイル実行が参照 Triton kernel と一致し、非連続の row_indices を直接読める。"""
    torch.manual_seed(3801)
    dev = torch.device("cuda:0")
    h, inter, n, n_exp = 256, 128, 32, 6
    g_d = 0
    g_s = inter * (h // 2)
    g_g = g_s + inter * (h // 16)
    u_d = g_g + 4
    u_s = u_d + inter * (h // 2)
    u_g = u_s + inter * (h // 16)
    d_d = u_g + 4
    d_s = d_d + h * (inter // 2)
    d_g = d_s + h * (inter // 16)
    nbytes = d_g + 4
    layout = Layout(
        hidden=h, inter=inter, nbytes=nbytes,
        gate=Proj(g_d, g_s, g_g, inter, h),
        up=Proj(u_d, u_s, u_g, inter, h),
        down=Proj(d_d, d_s, d_g, h, inter),
    )
    rows = torch.randint(0, 256, (n_exp, nbytes), dtype=torch.uint8, device=dev)
    g_bytes = torch.tensor([0.05], dtype=torch.float32, device=dev).view(torch.uint8)
    for proj in (layout.gate, layout.up, layout.down):
        rows[:, proj.scale:proj.glob] &= 0x5F
        rows[:, proj.glob:proj.glob + 4] = g_bytes[None, :]
    x = torch.randn((n, h), dtype=torch.bfloat16, device=dev) * 0.25
    ids = torch.randint(0, n_exp, (n, 10), dtype=torch.int64)
    rw = torch.softmax(torch.randn((n, 10)), dim=-1)
    plan = plan_routed(ids.tolist(), rw.tolist())
    globs = torch.cat([rows[:, p.glob:p.glob + 4].clone().view(torch.float32) for p in (layout.gate, layout.up, layout.down)], dim=1)
    ref = fused_pairs_cuda(x, plan, layout, rows, globs, make_device_index(plan, dev), DEFAULT_TILING)

    got = torch.zeros_like(ref)
    assert prefill_routed_cublas_cuda(x, plan, layout, rows, got)
    rel = (got.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)
    assert rel.item() < 0.01

    # 非連続な物理行（rows_big の偶数行に配置）を row_indices で直接読む検査
    rows_big = torch.zeros((n_exp * 2, nbytes), dtype=torch.uint8, device=dev)
    for i in range(n_exp):
        rows_big[i * 2].copy_(rows[i])
    flat_ids = ids.numpy().reshape(-1)
    eq = ids.numpy()[:, :, None] == ids.numpy()[:, None, :]
    live = ~np.tril(eq, k=-1).any(axis=2)
    live_pairs = np.nonzero(live.reshape(-1))[0]
    live_exp = flat_ids[live_pairs]
    order = np.argsort(live_exp, kind="stable")
    uniq, first, counts = np.unique(live_exp[order], return_index=True, return_counts=True)
    got2 = torch.zeros_like(ref)
    assert prefill_routed_tile_cuda(
        x,
        rows_big,
        (uniq * 2).astype(np.int32),
        live_pairs[order].astype(np.int64),
        first.astype(np.int32),
        counts.astype(np.int32),
        layout,
        got2,
    )
    assert torch.equal(got, got2)
    release_prefill_scratch()


@needs_cuda
def test_qsa_sparse_bf16_attention_matches_reference() -> None:
    """E-H38d: 1-pass BF16 sparse QSA Triton カーネルが 2-pass 復元版と BF16 誤差範囲で一致する。"""
    from vtrino_engine.backends.reference.ops import BF, bf, e4m3_decode_unchecked
    from vtrino_engine.backends.torch_device.nvfp4_triton import nvfp4_decode_rows_bf16_cuda
    from vtrino_engine.backends.torch_device.qsa_sparse_triton import qsa_sparse_attention, qsa_sparse_bf16_attention

    torch.manual_seed(3802)
    dev = torch.device("cuda:0")
    n, kv_len, hq, hk, d = 32, 160, 24, 2, 256
    q = (torch.randn(n, hq, d, device=dev) * 0.3).to(BF)
    kc = torch.randint(0, 0x5F, (kv_len, hk, d), dtype=torch.uint8, device=dev)
    k_scale = 0.05
    vd = torch.randint(0, 256, (kv_len, hk, d // 2), dtype=torch.uint8, device=dev)
    vs = torch.randint(0, 0x5F, (kv_len, hk, d // 16), dtype=torch.uint8, device=dev)
    vg = torch.full((kv_len, hk, 1), 0.02, dtype=torch.float32, device=dev)
    counts = torch.randint(32, 129, (n,), dtype=torch.int64, device=dev)
    ids = torch.cat([torch.randperm(kv_len, device=dev)[:int(c)] for c in counts.tolist()])

    ref = qsa_sparse_attention(q, ids, counts, kc, k_scale, vd, vs, vg, kv_heads=hk)
    k_bf16 = bf(e4m3_decode_unchecked(kc) * k_scale)
    v_bf16 = nvfp4_decode_rows_bf16_cuda(vd, vs, vg)
    got = qsa_sparse_bf16_attention(q, ids, counts, k_bf16, v_bf16, kv_heads=hk)
    rel = (got.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)
    assert rel.item() < 0.01


@needs_cuda
def test_top10_and_refill_select_e512_cuda_exact() -> None:
    """E-H40d: top10_e512_cuda と refill_select_e512_cuda（|pool|<10・0 含む・同点タイブレーク）が PyTorch 参照と完全一致する。"""
    from vtrino_engine.backends.reference.dynamic_route import refill_select_core
    from vtrino_engine.backends.torch_device.fused_routed_int8 import refill_select_e512_cuda, top10_e512_cuda

    torch.manual_seed(4001)
    dev = torch.device("cuda:0")
    x = torch.randn(37, 512, dtype=torch.float32, device=dev)
    # 意図的に同点を作る（最小 index 優先を検証）
    x[0, 5] = x[0, 120] = x[0, 400] = 9.0
    got_top = top10_e512_cuda(x)
    assert got_top is not None
    ref_top = torch.argsort(x, dim=-1, descending=True, stable=True)[:, :10]
    assert torch.equal(got_top, ref_top)

    # 通常 pool (|pool| = 80) と少数 pool (|pool| = 3, 0 を含む) の両方
    for active in (list(range(0, 480, 6)), [0, 17, 500]):
        pool = torch.zeros(512, dtype=torch.bool, device=dev)
        pool[active] = True
        got = refill_select_e512_cuda(x, pool)
        assert got is not None
        g_ids, g_w, g_u = got
        r_ids, r_w, r_u = refill_select_core(x, pool.expand(x.shape[0], 512).clone())
        assert torch.equal(g_ids, r_ids)
        assert torch.equal(g_u, r_u)
        assert (g_w - r_w).abs().max().item() < 1e-6


def test_begin_admit_async_matches_admit_many() -> None:
    """E-H42b: `DynamicResident.begin_admit_async` が `admit_many` と LRU 順・追い出し・スロット配置で完全一致する。"""
    from vtrino_engine.routed.dynamic import DynamicResident

    def loader(layer: int, expert: int) -> bytes:
        return f"L{layer}E{expert}".encode()

    r_sync = DynamicResident(capacity=8, layers=4, experts=16, loader=loader, expert_bytes=16)
    r_async = DynamicResident(capacity=8, layers=4, experts=16, loader=loader, expert_bytes=16)
    r_sync.set_parallel_reads(4)
    r_async.set_parallel_reads(4)
    init = [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1), (3, 0), (3, 1)]
    r_sync.fill(init)
    r_async.fill(init)

    keys = [(0, 5), (0, 2), (0, 9), (0, 3)]
    protect = [(0, 0), (1, 0)]
    ev_sync = r_sync.admit_many(keys, protect=protect)
    finish, _cancel = r_async.begin_admit_async(keys, protect=protect)
    ev_async = finish()
    assert ev_async == ev_sync
    assert r_async.order() == r_sync.order()
    for k in r_sync.order():
        assert r_async.slot_of(k) == r_sync.slot_of(k)
        assert r_async.get(*k) == r_sync.get(*k)
    r_sync.set_parallel_reads(1)
    r_async.set_parallel_reads(1)
