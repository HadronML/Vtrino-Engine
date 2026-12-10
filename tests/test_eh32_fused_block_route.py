"""E-H32: 融合 CUDA C カーネル `device_block_route_fused_cuda` の参照一致と Strata GPU stand-in の検査。"""

from __future__ import annotations

import pytest
import torch

from vtrino_engine.backends.torch_device.device_dynamic import ROUTE_FIELDS, _pack_record
from vtrino_engine.backends.torch_device.device_routing import EXPERTS, TOP, device_block_route
from vtrino_engine.routed.dynamic_types import DynamicPolicy

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA が無い（GPU host で流す）")


@needs_cuda
@pytest.mark.parametrize("standin_rank", [0, 2, 4])
@pytest.mark.parametrize("semantics", ["union", "causal"])
def test_fused_device_block_route_matches_reference(standin_rank: int, semantics: str) -> None:
    """E-H32: 融合カーネルの全 17 フィールド・record・used_out が PyTorch 参照と一致する。"""
    from vtrino_engine.backends.torch_device.fused_routed_int8 import device_block_route_fused_cuda

    dev = torch.device("cuda:0")
    g = torch.Generator(device=dev).manual_seed(320 + standin_rank + (10 if semantics == "causal" else 0))
    n, layers, layer = 4, 48, 7
    policy = DynamicPolicy(threshold=0.015, token_cap=96, layer_cap=2, prefill_cap=8, selection="refill")
    lmax = policy.layer_cap + 1
    raw = torch.randn((n, EXPERTS), device=dev, generator=g, dtype=torch.bfloat16)
    resident_all = torch.zeros((layers, EXPERTS), dtype=torch.bool, device=dev)
    res_ids = torch.randperm(EXPERTS, device=dev, generator=g)[:115]
    resident_all[layer, res_ids] = True
    slots_all = torch.full((layers, EXPERTS), -1, dtype=torch.int64, device=dev)
    slots_all[layer, res_ids] = torch.arange(115, dtype=torch.int64, device=dev)
    row_table = torch.full((115,), -1, dtype=torch.int64, device=dev)
    row_table[:35] = torch.arange(35, dtype=torch.int64, device=dev)  # 先頭 35 個が GPU 段
    gpu_row = torch.where(slots_all[layer] >= 0, row_table[slots_all[layer].clamp(min=0)], -1) >= 0

    used_ref = torch.tensor([0, 3, 95, 96], dtype=torch.int64, device=dev)
    err_ref = torch.zeros(1, dtype=torch.int64, device=dev)
    ref = device_block_route(
        raw, resident_row=resident_all[layer], used=used_ref, policy=policy, semantics=semantics,
        count_forced_in_used=True, errors=err_ref,
        gpu_row=gpu_row if standin_rank > 0 else None, gpu_standin_rank=standin_rank,
    )
    ref_rec = _pack_record(ref)

    fields = {
        "ids": torch.zeros((layers, n, TOP), dtype=torch.int64, device=dev),
        "weights": torch.zeros((layers, n, TOP), dtype=torch.float32, device=dev),
        "token_loads": torch.full((layers, n, lmax), -1, dtype=torch.int64, device=dev),
        "used_ids": torch.full((layers, n, TOP), -1, dtype=torch.int64, device=dev),
        "used_out": torch.zeros((layers, n), dtype=torch.int64, device=dev),
        "loads": torch.zeros((layers, EXPERTS), dtype=torch.bool, device=dev),
        "n_loads": torch.zeros((layers,), dtype=torch.int64, device=dev),
        "added": torch.zeros((layers, n), dtype=torch.int64, device=dev),
        "forced": torch.zeros((layers, n), dtype=torch.bool, device=dev),
        "hits": torch.zeros((layers, n), dtype=torch.int64, device=dev),
        "misses": torch.zeros((layers, n), dtype=torch.int64, device=dev),
        "refilled": torch.zeros((layers, n), dtype=torch.int64, device=dev),
        "dropped": torch.zeros((layers, n), dtype=torch.float32, device=dev),
        "retention": torch.zeros((layers, n), dtype=torch.float64, device=dev),
        "lanes": torch.zeros((layers, n, TOP), dtype=torch.int64, device=dev),
        "lane_probs": torch.zeros((layers, n, TOP), dtype=torch.float32, device=dev),
        "keep": torch.zeros((layers, n, TOP), dtype=torch.bool, device=dev),
    }
    record = torch.zeros((layers, EXPERTS + 6 * n), dtype=torch.int64, device=dev)
    used_got = used_ref.clone()
    err_got = torch.zeros(1, dtype=torch.int64, device=dev)
    layer_t = torch.tensor([layer], dtype=torch.int64, device=dev)
    ok = device_block_route_fused_cuda(
        raw, resident_all, used_got, slots_all, row_table if standin_rank > 0 else None,
        layer_t, err_got, fields, record,
        lmax=lmax, thr=float(policy.threshold), token_cap=int(policy.token_cap),
        layer_cap=int(policy.layer_cap), semantics_union=(semantics == "union"),
        count_forced_in_used=True, standin_rank=standin_rank,
    )
    assert ok
    assert torch.equal(err_got, err_ref)
    assert torch.equal(used_got, ref.used_out)
    for name in ROUTE_FIELDS:
        got_v = fields[name][layer]
        ref_v = getattr(ref, name)
        if got_v.is_floating_point():
            assert torch.allclose(got_v, ref_v, atol=1e-5, rtol=1e-5), f"mismatch on {name}"
        else:
            assert torch.equal(got_v, ref_v), f"mismatch on {name}"
    assert torch.equal(record[layer, : EXPERTS + 5 * n], ref_rec[: EXPERTS + 5 * n])
