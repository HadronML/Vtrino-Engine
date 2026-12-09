"""B3: GPU 段の routed MoE の int8 活性化（q8_16）× 2×E2M1 整数積和 kernel の検査。

- CPU: E2M1_INT8 の厳密一致、`quantize_q8_16` のゼロ安全・精度、`fused_pairs_int8_ref` と BF16 参照の相対 L2 誤差・決定性、CLI fail-closed。
- CUDA（GPU host）: `fused_pairs_int8_cuda` が `fused_pairs_int8_ref` と一致すること（通常 rows と E-H24 UVA addr の両方）。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from vtrino_engine.backends.torch_device.fused_routed_int8 import (
    E2M1_INT8,
    fused_pairs_int8_cuda,
    fused_pairs_int8_ref,
    quantize_q8_16,
)
from vtrino_engine.backends.torch_device.fused_routed_triton import _E2M1
from vtrino_engine.backends.torch_device.routed_fused import (
    combine_pairs,
    emulate_pairs,
    layout_sequential,
    pack_expert_bytes,
    plan_routed,
)
from vtrino_engine.errors import BlockError


def test_e2m1_int8_lut_is_exact_twice_e2m1() -> None:
    """E2M1 の全 16 値は 2 倍すると厳密な int8 整数になる（重みの量子化誤差 0）。"""
    for nib in range(16):
        want = -_E2M1[nib & 7] if (nib & 8) else _E2M1[nib & 7]
        assert float(E2M1_INT8[nib]) == 2.0 * want


def test_quantize_q8_16_handles_zeros_and_preserves_signal() -> None:
    """`quantize_q8_16` は全 0 行で NaN を出さず、通常入力を 1% 未満の相対 L2 誤差で復元できる。"""
    g = torch.Generator().manual_seed(11)
    x = torch.randn(4, 64, generator=g).to(torch.bfloat16)
    x[2].zero_()
    q, s = quantize_q8_16(x)
    assert q.dtype == torch.int8 and s.dtype == torch.float32
    assert torch.isfinite(s).all() and (q[2] == 0).all() and (s[2] == 0.0).all()
    rec = (q.float().reshape(4, 4, 16) * s.unsqueeze(-1)).reshape(4, 64)
    rel_l2 = float((rec - x.float()).norm() / x.float().norm())
    assert rel_l2 < 0.01
    with pytest.raises(BlockError, match="quantize_q8_16"):
        quantize_q8_16(torch.zeros(2, 10))


@pytest.mark.parametrize("tokens", [1, 4, 8])
def test_fused_pairs_int8_ref_matches_bf16_ref_within_quantization_tolerance(tokens: int) -> None:
    """q8_16 × 2×E2M1 の整数積和参照が、BF16 復元参照に対して小さい相対 L2 誤差・完全決定的であること。"""
    from tests.test_torch_device_h10_two_tier_cuda import H, I, _bank

    x, ids, rw, experts = _bank(310 + tokens, 16, tokens)
    layout = layout_sequential(hidden=H, inter=I)
    keys = sorted(experts)
    rows = torch.stack([pack_expert_bytes(experts[e], layout) for e in keys])
    row_of = {e: r for r, e in enumerate(keys)}
    ids_remapped = [[row_of[int(e)] for e in row] for row in ids.tolist()]
    plan = plan_routed(ids_remapped)
    globs = torch.tensor(
        [[rows[r, o:o + 4].numpy().view(np.float32)[0] for o in (layout.gate.glob, layout.up.glob, layout.down.glob)]
         for r in range(len(keys))],
        dtype=torch.float32,
    )
    got_a = fused_pairs_int8_ref(x, plan, layout, rows, globs)
    got_b = fused_pairs_int8_ref(x, plan, layout, rows, globs)
    assert torch.equal(got_a, got_b)

    # combine して BF16 参照（emulate_pairs + combine_pairs）と比べる
    want_pairs = emulate_pairs(x, plan, layout, rows, torch.device("cpu"))
    want_y = combine_pairs(plan, want_pairs, rw.float())
    got_y = combine_pairs(plan, got_a, rw.float())
    rel_l2 = float((got_y.float() - want_y.float()).norm() / want_y.float().norm().clamp_min(1e-6))
    assert rel_l2 < 0.025


def test_cli_blocks_invalid_b3_routed_int8_option(capsys: pytest.CaptureFixture[str]) -> None:
    """`--routed-int8` は `--backend torch` 以外で BLOCK（rc=2）する。"""
    from vtrino_engine.cli import main

    assert main(["serve", "--toy", "--backend", "reference", "--routed-int8"]) == 2
    assert "BLOCK --routed-int8" in capsys.readouterr().err


@pytest.mark.parametrize("tokens", [1, 4, 8])
def test_cuda_fused_pairs_int8_matches_ref_and_supports_uva_addr(tokens: int) -> None:
    """CUDA（GPU host）: `fused_pairs_int8_cuda` が CPU 参照と丸めの範囲で一致し、UVA addr でも同じ値を出す。"""
    if not torch.cuda.is_available():
        pytest.skip("CUDA が無い（GPU host で流す）")
    from tests.test_torch_device_h10_two_tier_cuda import H, I, _bank
    from vtrino_engine.backends.torch_device.device_plan import device_plan, gpu_only
    from vtrino_engine.backends.torch_device.fused_routed_triton import DEFAULT_TILING
    from vtrino_engine.backends.torch_device.uva_host import UvaRegistry, self_test

    dev = torch.device("cuda:0")
    x, ids, rw, experts = _bank(340 + tokens, 16, tokens)
    layout = layout_sequential(hidden=H, inter=I)
    keys = sorted(experts)
    rows_cpu = torch.stack([pack_expert_bytes(experts[e], layout) for e in keys])
    row_of = {e: r for r, e in enumerate(keys)}
    ids_remapped = [[row_of[int(e)] for e in row] for row in ids.tolist()]
    plan = plan_routed(ids_remapped)
    globs_cpu = torch.tensor(
        [[rows_cpu[r, o:o + 4].numpy().view(np.float32)[0] for o in (layout.gate.glob, layout.up.glob, layout.down.glob)]
         for r in range(len(keys))],
        dtype=torch.float32,
    )
    want = fused_pairs_int8_ref(x, plan, layout, rows_cpu, globs_cpu)
    got = fused_pairs_int8_cuda(x.to(dev), plan, layout, rows_cpu.to(dev), globs_cpu.to(dev), tiling=DEFAULT_TILING).cpu()
    assert torch.allclose(got.float(), want.float(), rtol=2e-2, atol=2e-2)

    # E-H24 UVA addr 経路とも device_plan 経由で bit 一致する
    width = int(rows_cpu.shape[1])
    slots_d = torch.full((512,), -1, dtype=torch.int64, device=dev)
    for r, e in enumerate(keys):
        slots_d[e] = r
    dplan = device_plan(ids.to(dev), rw.to(dev).float(), slots_d)
    got_dev = torch.zeros_like(want, device=dev)
    fused_pairs_int8_cuda(x.to(dev), None, layout, rows_cpu.to(dev), globs_cpu.to(dev), gpu_only(dplan, slots_d), DEFAULT_TILING,
                          out=got_dev, shape=(dplan.blocks, tokens))

    reg = UvaRegistry()
    base = torch.zeros((1, width), dtype=torch.uint8, pin_memory=True)
    self_test(dev, reg, base)
    hosts = {e: rows_cpu[r].numpy().copy() for r, e in enumerate(keys)}
    reg.ensure(list(hosts.values()))
    key_t = torch.full((512,), -1, dtype=torch.int64)
    off_t = torch.zeros(512, dtype=torch.int64)
    glob_t = torch.zeros((512, 3), dtype=torch.float32)
    for r, e in enumerate(keys):
        key_t[e] = e
        off_t[e] = int(hosts[e].ctypes.data) - int(base.data_ptr())
        glob_t[e] = globs_cpu[r]
    key_d, off_d, glob_d = key_t.to(dev), off_t.to(dev), glob_t.to(dev)
    uplan = device_plan(ids.to(dev), rw.to(dev).float(), key_d)
    got_uva = torch.zeros_like(want, device=dev)
    fused_pairs_int8_cuda(x.to(dev), None, layout, base, glob_d, gpu_only(uplan, key_d), DEFAULT_TILING, out=got_uva,
                          shape=(uplan.blocks, tokens), addr=off_d)
    torch.cuda.synchronize()
    assert torch.equal(got_uva.cpu(), got_dev.cpu())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU が必要")
@pytest.mark.parametrize("m", [1, 4, 8])
def test_nvfp4_linear_dp4a_cuda_matches_ref(m: int) -> None:
    """DFlash2 drafter 用の融合 NVFP4 `__dp4a` 線形が参照デコード＋F.linear と q8_16 誤差範囲で一致すること。"""
    from vtrino_engine.backends.reference.ops import nvfp4_decode, nvfp4_encode
    from vtrino_engine.backends.torch_device.fused_routed_int8 import nvfp4_linear_dp4a_cuda

    dev = torch.device("cuda")
    torch.manual_seed(m + 100)
    o, k = 128, 256
    w = torch.randn(o, k, dtype=torch.float32) * 0.1
    g = (w.abs().amax() / 2688.0).to(torch.float32)
    data, block = nvfp4_encode(w, g)
    x = torch.randn(m, k, dtype=torch.float32)
    want = torch.nn.functional.linear(x, nvfp4_decode(data, block, g).float())
    got = nvfp4_linear_dp4a_cuda(x.to(dev), data.to(dev), block.to(dev), g.reshape(1).to(dev))
    assert got is not None
    cos = float(torch.nn.functional.cosine_similarity(got.cpu().reshape(1, -1), want.reshape(1, -1)).item())
    assert cos > 0.9995, f"m={m} cos={cos}"
