"""E-H19: prefill の BF16 の tensor core（`--prefill-bf16`）。GPU host で流す（CUDA が無ければ skip）。

- dense の W8A16（prec 2・大きい tile）は tf32（prec 1）と近い（被演算子は BF16 で厳密、加算の順だけ違う）。
- 融合 routed（BF16・BN 64）は参照と近い（既存の ieee の検査と同じ物差し）。
"""
from __future__ import annotations

import pytest
import torch

from tests.test_torch_device_routed_fused import BF, H, I, _expert, _route

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA が無い（GPU host で流す）")


@needs_cuda
def test_dense_w8a16_bf16_is_close_to_tf32_at_prefill_size() -> None:
    from vtrino_engine.backends.reference.ops import e4m3_encode
    from vtrino_engine.backends.torch_device.fp8_linear import check_fp8_exact_bf16, linear_cuda

    dev = torch.device("cuda:0")
    g = torch.Generator(device=dev).manual_seed(3)
    n, k, m = 2560, 2560, 1680
    w = torch.randn(n, k, device=dev, generator=g) * 0.02
    # scale は 2 の冪（E4M3 × scale が BF16 で厳密になる。読込み時の検査と同じ条件）
    amax = w.abs().reshape(n // 128, 128, k // 128, 128).amax(dim=(1, 3))
    scale = torch.exp2(torch.ceil(torch.log2(amax / 448))).to(torch.bfloat16)
    codes = e4m3_encode(w / scale.float().repeat_interleave(128, 0).repeat_interleave(128, 1))
    weight = check_fp8_exact_bf16(codes, scale, "w")
    x = (torch.randn(m, k, device=dev, generator=g) * 0.5).to(torch.bfloat16)
    a = linear_cuda(x, weight, prec=1).float()
    b = linear_cuda(x, weight, prec=2).float()
    rel = float((a - b).norm() / a.norm())
    assert rel <= 1e-3


@needs_cuda
def test_fused_routed_bf16_tiling_matches_the_reference_within_the_tolerance() -> None:
    from vtrino_engine.backends.base import Route
    from vtrino_engine.backends.reference.ops import ReferenceBackend
    from vtrino_engine.backends.torch_device.fused_routed_triton import FORM_DOT, PREC_BF16, Tiling, fused_routed_cuda, global_table
    from vtrino_engine.backends.torch_device.routed_fused import layout_sequential, pack_expert_bytes, plan_routed

    gen = torch.Generator().manual_seed(12)
    dev = torch.device("cuda:0")
    pool, tokens = 24, 96
    experts = {e: _expert(gen, H, I) for e in range(pool)}
    x = (torch.randn((tokens, H), generator=gen) * 0.3).to(BF).to(dev)
    ids, rw = _route(gen, tokens, pool)
    ids, rw = ids.to(dev), rw.to(dev)
    gpu_experts = {e: {k: v.to(dev) for k, v in ex.items()} for e, ex in experts.items()}
    ref = ReferenceBackend(dev).routed_moe(x, Route(ids, rw), gpu_experts, {e: e for e in gpu_experts})
    layout = layout_sequential(hidden=H, inter=I)
    plan = plan_routed(ids.tolist())
    rows = torch.stack([pack_expert_bytes(experts[e], layout) for e in plan.experts]).to(dev)
    globs = global_table([(float(experts[e]["gate.global"]), float(experts[e]["up.global"]), float(experts[e]["down.global"]))
                          for e in plan.experts], dev)
    got = fused_routed_cuda(x, plan, layout, rows, globs, rw,
                            tiling=Tiling(bn=64, bk=64, warps=4, prec=PREC_BF16, form=FORM_DOT))
    rel = float((got.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-30))
    assert rel <= 2e-3
