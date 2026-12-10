"""E-H26: Drafter 固定長リングバッファ＋CUDA Graph 化、および verify_whole 用 PCIe-share GPU staging のテスト。"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from vtrino_engine.backends.reference.draft_source import DFlashDraftSource
from vtrino_engine.backends.reference.drafter import (
    DrafterShape,
    DrafterWeights,
    block_input_ids,
    draft_core,
    draft_core_candidates,
    select_draft_path,
)


def _toy_drafter(window: int = 8) -> tuple[DrafterShape, DrafterWeights, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(2026)
    shape = DrafterShape(
        hidden=16, layers=2, heads=4, kv_heads=2, head_dim=4, intermediate=24,
        layer_ids=(0, 1), vocab=32, mask_id=31, rank=8, top_k=4, group=4,
        taps=2, window=window, rope_theta=10_000.0, eps=1e-6,
    )
    tensors = {name: torch.randn(dims, generator=g) * 0.1 for name, dims in shape.tensor_shapes().items()}
    weights = DrafterWeights.from_logical(shape, tensors)
    embed = (torch.randn((shape.vocab, shape.hidden), generator=g) * 0.1).to(torch.bfloat16)
    lm_head = (torch.randn((shape.vocab, shape.hidden), generator=g) * 0.1).to(torch.bfloat16)
    return shape, weights, embed, lm_head


def test_drafter_ring_buffer_ctx_mask_matches_cached_eager_both_linear_and_wrapped() -> None:
    """固定長リングバッファ＋`ctx_mask` の `draft_core` が、`lo == 0` および折り返し（`lo > 0`）で既存の `_draft_cached` と一致する。"""
    shape, weights, embed, lm_head = _toy_drafter(window=8)
    src = DFlashDraftSource(weights=weights, shape=shape, embed=embed, lm_head=lm_head, context_cache=True)
    g = torch.Generator().manual_seed(77)
    # 12 位置観測（window=8 を超えて折り返す）
    taps = [{lid: (torch.randn(shape.hidden, generator=g) * 0.1).to(torch.bfloat16) for lid in shape.layer_ids} for _ in range(12)]
    src.observe_inputs(taps[:4])

    for pos, anchor in ((4, 3), (12, 5)):
        if pos == 12:
            src.observe_inputs(taps[4:])
        eager_tokens = src.draft(anchor=anchor, block=4, position=pos)
        assert src._kv_cache is not None
        keys, values = src._kv_cache
        lo = max(0, pos + 1 - shape.window)
        n_rows = pos - lo
        slot_idx = torch.arange(shape.window, dtype=torch.long)
        ctx_mask = ((slot_idx - lo) % shape.window) < n_rows
        ids = torch.tensor(block_input_ids(anchor, shape.mask_id, 4), dtype=torch.long)
        embeds = embed[ids].float()
        blk_pos = torch.arange(4, dtype=torch.long) + (lo + n_rows)
        ctx_kv = [(keys[:, layer], values[:, layer]) for layer in range(shape.layers)]
        cand, idx, _logits, _hidden = draft_core(
            weights, shape, context=None, block_embeds=embeds, ids=ids,
            positions=blk_pos, lm_head=lm_head, ctx_kv=ctx_kv, ctx_mask=ctx_mask,
        )
        masked_tokens = tuple(int(t) for t in cand.gather(1, idx[:, None])[:, 0].tolist())
        assert masked_tokens == eager_tokens
        # 分割版（draft_core_candidates + select_draft_path）とも完全一致する
        cand2, unary2, rank2, _l2, _h2 = draft_core_candidates(
            weights, shape, context=None, block_embeds=embeds, positions=blk_pos,
            lm_head=lm_head, ctx_kv=ctx_kv, ctx_mask=ctx_mask,
        )
        idx2 = select_draft_path(
            ids[:1], cand2, unary2, rank2,
            weights.raw("candidate_selector.predecessor_codebook"),
            weights.raw("candidate_selector.successor_codebook"),
        )
        assert tuple(int(t) for t in cand2.gather(1, idx2[:, None])[:, 0].tolist()) == eager_tokens


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_uva_stage_copy_matches_host_buffers_and_skips_inactive_blocks() -> None:
    """`uva_stage_copy_cuda` が有効ブロックのみ pinned host UVA → VRAM staging へ厳密コピーし、無効ブロックをスキップする。"""
    from vtrino_engine.backends.torch_device.fused_routed_int8 import uva_stage_copy_cuda
    from vtrino_engine.backends.torch_device.uva_host import UvaRegistry

    dev = torch.device("cuda")
    # 実配布と同じ `% 16 == 12`（`% 4 == 0`）のサイズでアライメント分岐も検証
    expert_bytes = 65548
    reg = UvaRegistry()
    base = torch.zeros((1, expert_bytes), dtype=torch.uint8, pin_memory=True)
    rng = np.random.default_rng(1234)
    arr0 = rng.integers(0, 256, size=expert_bytes, dtype=np.uint8)
    arr1 = rng.integers(0, 256, size=expert_bytes, dtype=np.uint8)
    reg.ensure([arr0, arr1])
    base_addr = int(base.data_ptr())
    off_dev = torch.tensor([int(arr0.ctypes.data) - base_addr, int(arr1.ctypes.data) - base_addr], dtype=torch.int64, device=dev)
    glob_dev = torch.tensor([[1.25, 2.5, 3.75], [4.5, 5.5, 6.5]], dtype=torch.float32, device=dev)
    blk_row = torch.tensor([0, 0, 1], dtype=torch.int64, device=dev)
    blk_tok = torch.full((3, 16), -1, dtype=torch.int32, device=dev)
    blk_tok[0, 0] = 0
    blk_tok[2, 0] = 1
    stage_buf = torch.zeros((3, expert_bytes), dtype=torch.uint8, device=dev)
    stage_glob = torch.zeros((3, 3), dtype=torch.float32, device=dev)
    stage_blk_row = torch.full((3,), -99, dtype=torch.int64, device=dev)

    ok = uva_stage_copy_cuda(base, off_dev, glob_dev, blk_row, blk_tok, stage_buf, stage_glob, stage_blk_row)
    assert ok is True
    torch.cuda.synchronize()
    assert np.array_equal(stage_buf[0].cpu().numpy(), arr0)
    assert np.array_equal(stage_buf[2].cpu().numpy(), arr1)
    assert int(stage_buf[1].sum().item()) == 0
    assert torch.allclose(stage_glob[0].cpu(), torch.tensor([1.25, 2.5, 3.75]))
    assert torch.allclose(stage_glob[2].cpu(), torch.tensor([4.5, 5.5, 6.5]))
    assert stage_blk_row.cpu().tolist() == [0, 0, 2]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_drafter_cached_graph_captures_and_matches_eager() -> None:
    """CUDA 上で `_draft_cached_graph` が capture・replay され、eager `_draft_cached` と一致する。"""
    from vtrino_engine.backends.torch_device.op_graphs import OpGraphs

    dev = torch.device("cuda")
    shape, weights_cpu, embed_cpu, lm_head_cpu = _toy_drafter(window=8)
    weights = DrafterWeights({k: v.to(dev) for k, v in weights_cpu.tensors.items()}, shape, logical=True)
    embed, lm_head = embed_cpu.to(dev), lm_head_cpu.to(dev)
    graphs = OpGraphs(dev, None, max_tokens=8)
    src_eager = DFlashDraftSource(weights=weights, shape=shape, embed=embed, lm_head=lm_head, context_cache=True)
    src_graph = DFlashDraftSource(
        weights=weights, shape=shape, embed=embed, lm_head=lm_head, context_cache=True, graphs_of=lambda: graphs,
    )
    g = torch.Generator().manual_seed(99)
    taps = [{lid: (torch.randn(shape.hidden, generator=g) * 0.1).to(device=dev, dtype=torch.bfloat16) for lid in shape.layer_ids}
            for _ in range(12)]
    src_eager.observe_inputs(taps[:3])
    src_graph.observe_inputs(taps[:3])
    # 1回目 eager、2回目 capture、3回目以降 replay（折り返し含む）
    for step, (end_pos, anchor) in enumerate([(3, 1), (5, 2), (7, 3), (10, 4), (12, 5)]):
        if step > 0:
            prev = [3, 5, 7, 10][step - 1]
            src_eager.observe_inputs(taps[prev:end_pos])
            src_graph.observe_inputs(taps[prev:end_pos])
        t_eager = src_eager.draft(anchor=anchor, block=4, position=end_pos)
        t_graph = src_graph.draft(anchor=anchor, block=4, position=end_pos)
        assert t_graph == t_eager
    assert graphs.stats["captures"] == 1
    assert graphs.stats["replays"] >= 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_eh27b_fused_kernels_match_reference() -> None:
    """E-H27b: `device_plan_cuda`（bit 完全一致）・`silu_mul`・`mul_sigmoid`・`rms_norm_w1` が参照式と一致する。"""
    from vtrino_engine.backends.reference.ops import BF, bf
    from vtrino_engine.backends.torch_device.device_plan import device_plan
    from vtrino_engine.backends.torch_device.fused_routed_int8 import (
        device_plan_cuda,
        mul_sigmoid_bf16_cuda,
        rms_norm_w1_bf16_cuda,
        silu_mul_bf16_cuda,
    )

    dev = torch.device("cuda")
    g = torch.Generator().manual_seed(2027)
    # 1. device_plan_cuda vs CPU reference device_plan (重複 expert 含む)
    ids_cpu = torch.tensor([
        [5, 2, 5, 10, 0, 511, 2, 7, 10, 3],
        [7, 511, 1, 5, 5, 0, 9, 8, 7, 4],
        [3, 3, 3, 2, 1, 0, 511, 510, 509, 508],
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    ], dtype=torch.int64)
    w_cpu = torch.rand((4, 10), generator=g, dtype=torch.float32)
    slots_cpu = torch.randint(-1, 500, (512,), generator=g, dtype=torch.int64)
    ref_plan = device_plan(ids_cpu, w_cpu, slots_cpu)
    got = device_plan_cuda(ids_cpu.to(dev), w_cpu.to(dev), slots_cpu.to(dev))
    assert got is not None
    blk_row, blk_tok, blk_pair, slot_index, pair_tok, pair_row, folded, n_blocks, experts = got
    assert torch.equal(blk_row.cpu(), ref_plan.index.blk_row)
    assert torch.equal(blk_tok.cpu(), ref_plan.index.blk_tok)
    assert torch.equal(blk_pair.cpu(), ref_plan.index.blk_pair)
    assert torch.equal(slot_index.cpu(), ref_plan.index.slot_index)
    assert torch.equal(pair_tok.cpu(), ref_plan.index.pair_tok)
    assert torch.equal(pair_row.cpu(), ref_plan.index.pair_row)
    assert torch.equal(folded.cpu(), ref_plan.weights)
    assert torch.equal(n_blocks.cpu(), ref_plan.n_blocks)
    assert torch.equal(experts.cpu(), ref_plan.experts)

    # 2. silu_mul_bf16_cuda
    gate = torch.randn((4, 2560), generator=g).to(device=dev, dtype=BF)
    up = torch.randn((4, 2560), generator=g).to(device=dev, dtype=BF)
    ref_sm = bf(bf(torch.nn.functional.silu(gate.float())).float() * up.float())
    got_sm = silu_mul_bf16_cuda(gate, up)
    assert got_sm is not None
    assert (got_sm.float() - ref_sm.float()).abs().max().item() <= 1e-2

    # 3. mul_sigmoid_bf16_cuda
    down = torch.randn((4, 2560), generator=g).to(device=dev, dtype=BF)
    sg = torch.randn((4, 1), generator=g).to(device=dev, dtype=torch.float32)
    ref_ms = bf(down.float() * torch.sigmoid(sg))
    got_ms = mul_sigmoid_bf16_cuda(down, sg)
    assert got_ms is not None
    assert (got_ms.float() - ref_ms.float()).abs().max().item() <= 1e-2

    # 4. rms_norm_w1_bf16_cuda
    x = torch.randn((4, 16, 128), generator=g).to(device=dev, dtype=BF)
    w1 = (1.0 + 0.1 * torch.randn((128,), generator=g)).to(device=dev, dtype=torch.float32)
    xf = x.float()
    ref_rn = bf(xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + 1e-6) * w1)
    got_rn = rms_norm_w1_bf16_cuda(x, w1, 1e-6)
    assert got_rn is not None
    assert (got_rn.float() - ref_rn.float()).abs().max().item() <= 2e-2


def test_resolve_speculation_allows_explicit_block8_on_block4_drafter() -> None:
    """E-H28: 配布既定が block=4 の drafter でも明示の `SpeculativeConfig(block=8)` を受理する。"""
    from types import SimpleNamespace

    from vtrino_engine.engine import EngineConfig, _resolve_speculation
    from vtrino_engine.speculative import SpeculativeConfig

    shape, weights, embed, lm_head = _toy_drafter(window=8)
    loaded = SimpleNamespace(drafter=SimpleNamespace(block=4, shape=shape, weights=weights))
    spec, _src = _resolve_speculation(
        EngineConfig(speculative=SpeculativeConfig(block=8)),
        loaded,
        {"embed.weight": embed, "lm_head.weight": lm_head},
    )
    assert spec is not None and spec.block == 8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_prefill_routed_cublas_matches_emulate_pairs() -> None:
    """E-H28: `prefill_routed_cublas_cuda`（NVFP4→BF16 一括展開＋cuBLAS）が参照 `emulate_pairs` と一致する。"""
    from tests.test_torch_device_routed_fused import _expert
    from vtrino_engine.backends.reference.ops import BF
    from vtrino_engine.backends.torch_device.fused_routed_int8 import prefill_routed_cublas_cuda
    from vtrino_engine.backends.torch_device.routed_fused import (
        TOP_K,
        emulate_pairs,
        layout_sequential,
        pack_expert_bytes,
        plan_routed,
    )

    dev = torch.device("cuda")
    h, inter = 64, 32
    layout = layout_sequential(hidden=h, inter=inter)
    g = torch.Generator().manual_seed(2028)
    n = 24
    x_cpu = (torch.randn((n, h), generator=g) * 0.2).to(BF)
    ids = [[(t + s * 3) % 12 for s in range(TOP_K)] for t in range(n)]
    w = [[0.1] * TOP_K for _ in range(n)]
    plan = plan_routed(ids, w)
    rows_cpu = torch.stack([pack_expert_bytes(_expert(g, h, inter), layout) for _ in plan.experts])
    ref = emulate_pairs(x_cpu, plan, layout, rows_cpu, torch.device("cpu"))
    out = torch.zeros((n * TOP_K, h), dtype=BF, device=dev)
    ok = prefill_routed_cublas_cuda(x_cpu.to(dev), plan, layout, rows_cpu.to(dev), out)
    assert ok is True
    torch.cuda.synchronize()
    live = torch.tensor([p for p in plan.row_pair if p >= 0], dtype=torch.int64)
    diff = (out.cpu()[live].float() - ref[live].float()).abs().max().item()
    assert diff <= 2e-2
