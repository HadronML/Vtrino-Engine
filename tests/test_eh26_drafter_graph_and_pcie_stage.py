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
