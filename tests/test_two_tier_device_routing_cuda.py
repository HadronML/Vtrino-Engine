"""E-H13 (2): 2 段 cache の device の計画（row の表で引いた計画）の CUDA の検査（host の 3060 で実行。Mac は skip）。

全て GPU 段の層では、層の routing の graph の中で作る計画（`tier_rows` で slot → row、`device_plan`）で GPU 段の buffer 全体を
読む融合（`fused_pairs_cuda`＋`combine_cuda`、`_device_routed_planned` と同じ呼び方）が、E-H10 の host の計画の経路
（`_two_tier_routed`: 集めた行の部分計画の pair ＋ host の計画の combine）と bit 一致する。段の数（`tier_counts`）は [0, 使う expert 数]。
実モデルの一致（logits・LRU・観測）は gpu_check_ea の tf_parity_real と alt_two_tier の max_logit_diff が見る。
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tests.test_torch_device_h10_two_tier_cuda import H, I, _bank, _globals, _need_cuda
from vtrino_engine.backends.torch_device.routed_fused import layout_sequential, pack_expert_bytes, plan_routed, subset_plan

E = 512


@pytest.mark.parametrize("tokens", [1, 4, 8])
def test_row_table_plan_on_the_gpu_segment_equals_the_host_two_tier_plan(tokens: int) -> None:
    from vtrino_engine.backends.torch_device.device_plan import device_plan, slot_globals, tier_counts, tier_rows
    from vtrino_engine.backends.torch_device.fused_routed_triton import (
        DeviceIndex,
        combine_cuda,
        fused_pairs_cuda,
        make_device_index,
    )

    dev = _need_cuda()
    x, ids, rw, experts = _bank(130 + tokens, 16, tokens)
    layout = layout_sequential(hidden=H, inter=I)
    plan = plan_routed(ids.tolist(), rw.tolist())
    xd, rwd = x.to(dev), rw.to(dev)
    # host の計画の経路（E-H10 `_two_tier_routed` の GPU 段だけの場合）: 集めた行・部分計画の pair・host の計画の combine
    sub = subset_plan(plan, set(plan.experts))
    rows = torch.stack([pack_expert_bytes(experts[e], layout) for e in sub.experts]).to(dev)
    pairs = torch.zeros((tokens * 10, layout.hidden), dtype=torch.bfloat16, device=dev)
    fused_pairs_cuda(xd, sub, layout, rows, _globals(rows), make_device_index(sub, dev), out=pairs)
    want = combine_cuda(pairs, plan, make_device_index(plan, dev), rwd)
    # device の計画の経路: GPU 段の buffer（行は散らばった row、空き行はゴミ）と slot → row の表
    rng = np.random.default_rng(tokens)
    width = int(pack_expert_bytes(experts[0], layout).shape[0])
    n_rows = 40
    buffer = torch.from_numpy(rng.integers(0, 256, size=(n_rows, width), dtype=np.uint8))
    slots = torch.full((E,), -1, dtype=torch.int64)
    table = torch.full((300,), -1, dtype=torch.int64)
    for e, s, row in zip(sorted(experts), rng.permutation(300), rng.permutation(n_rows), strict=False):
        slots[e] = int(s)
        table[int(s)] = int(row)
        buffer[int(row)] = pack_expert_bytes(experts[e], layout)
    buffer, slots, table = buffer.to(dev), slots.to(dev), table.to(dev)
    row_of = tier_rows(slots, table)
    dplan = device_plan(ids.to(dev), rwd.float(), row_of)
    assert tier_counts(dplan.experts, row_of).tolist() == [0, len(plan.experts)]
    g = slot_globals(buffer, (layout.gate.glob, layout.up.glob, layout.down.glob))
    i = dplan.index
    index = DeviceIndex(blk_row=i.blk_row, blk_tok=i.blk_tok, blk_pair=i.blk_pair, slot_index=i.slot_index,
                        pair_tok=i.pair_tok, pair_row=i.pair_row)
    got_pairs = fused_pairs_cuda(xd, None, layout, buffer, g, index, shape=(int(i.blk_row.shape[0]), tokens))
    got = combine_cuda(got_pairs, None, index, dplan.weights)
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))
