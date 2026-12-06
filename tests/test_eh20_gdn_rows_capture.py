"""E-H20: 状態の切替え（E-H21）の検証 block の GDN を、射影は全行で 1 回・再帰だけ行ごとに計算する経路（gdn_rows_capture）。

- CPU（FLA の口の CPU 代用）: conv context は 1 行ずつの `gdn_core` と bit 一致、出力・再帰状態は近い（CPU の torch の softplus は
  要素数で vector 化の経路が変わり最下位 bit が違い得る。実測 6e-8。この経路は CUDA の FLA だけで使う）。
- CUDA（3060）: backend の `gdn_rows_capture` が、行ごとの `gdn`（graph の経路）と出力・各行の状態・最後の state で bit 一致する。
"""

from __future__ import annotations

import dataclasses
import os

import pytest

torch = pytest.importorskip("torch")

from tests.test_torch_device_h9_gdn_fla import _CpuKernels, _gdn_weights, _geometry, needs_cuda
from vtrino_engine.backends.base import Geometry
from vtrino_engine.backends.reference.ops import BF, F32, ReferenceBackend
from vtrino_engine.backends.torch_device import gdn_fla
from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend


@pytest.mark.parametrize("n", [1, 2, 4, 8])
def test_capture_core_equals_row_by_row_core_on_cpu(n: int) -> None:
    cfg = _geometry()
    w = _gdn_weights(cfg, 0, seed=3)
    b = ReferenceBackend()
    k = _CpuKernels(cfg.eps)
    gen = torch.Generator().manual_seed(4)
    channels = 2 * cfg.key_heads * cfg.key_dim + cfg.value_heads * cfg.value_dim
    ctx = (torch.randn(channels, cfg.conv_width - 1, generator=gen) * 0.5).to(BF)
    s0 = torch.randn(cfg.value_heads, cfg.key_dim, cfg.value_dim, generator=gen).to(F32) * 0.1
    x = (torch.randn(n, cfg.hidden, generator=gen) * 0.8).to(BF)
    got, states = gdn_fla.gdn_core_capture(b, k, x, w, ctx, s0, 0, cfg)
    outs = []
    c, s = ctx, s0
    for j in range(n):
        o, c, s = gdn_fla.gdn_core(b, k, x[j:j + 1], w, c, s, 0, cfg)
        outs.append(o)
        assert torch.equal(states[j][0], c), j
        assert torch.allclose(states[j][1], s, rtol=0, atol=1e-5), j
        s = states[j][1]  # 次の行は同じ状態から（差を積み上げない）
    assert torch.allclose(got.float(), torch.cat(outs).float(), rtol=0, atol=2e-2)


@needs_cuda
@pytest.mark.parametrize("block", [2, 4, 8])
def test_rows_capture_equals_rowwise_gdn_on_cuda(block: int) -> None:
    for name, value in gdn_fla.REQUIRED_ENV.items():
        if os.environ.get(name) != value:
            pytest.skip("REQUIRED_ENV は import 前に固定する")
    cfg: Geometry = dataclasses.replace(Geometry(), hidden=256)
    w = _gdn_weights(cfg, 0, seed=8, device="cuda:0")
    b = TorchDeviceBackend("cuda:0", gdn_kernel="fla")  # graph on（行ごとの経路は本番と同じ graph の再生）
    b.gdn_rows_batched = True
    st_rows, st_cap = b.new_state(cfg, "rows"), b.new_state(cfg, "cap")
    warm = (torch.randn(20, cfg.hidden, generator=torch.Generator().manual_seed(1)) * 0.8).to(BF).cuda()
    b.gdn(warm, w, st_rows, 0, cfg)
    b.gdn(warm, w, st_cap, 0, cfg)
    keys = ("gdn.0.ctx", "gdn.0.S")
    for rnd in range(4):  # 状態を回ごとに進めて、毎回行ごとの経路と比べる
        x = (torch.randn(block, cfg.hidden, generator=torch.Generator().manual_seed(2 + rnd)) * 0.8).to(BF).cuda()
        outs, states = [], []
        for j in range(block):
            outs.append(b.gdn(x[j:j + 1], w, st_rows, 0, cfg).clone())  # graph の出力は次の再生で上書きされるので写す
            states.append(b.capture_state(st_rows, keys))
        got = b.gdn_rows_capture(x, w, st_cap, 0, cfg)
        assert got is not None
        out, cap = got
        b.finite_flush()
        assert torch.equal(out, torch.cat(outs)), rnd
        for j in range(block):
            for key in keys:
                assert torch.equal(cap[j][key], states[j][key]), (rnd, j, key)
        for key in keys:
            assert torch.equal(st_cap.data[key], st_rows.data[key]), (rnd, key)
