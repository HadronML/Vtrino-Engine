"""B8: prefill 高速化（GPU 上での P2T 観測集計 `observe_mass_sum`・ping-pong 2 面 staging `_staged_ram_pairs`・CLI 配線）。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

from vtrino_engine.backends.torch_device.backend import DEVICE_TILE_EXPERTS, TorchDeviceBackend


def test_observe_mass_sum_reduces_to_single_row_and_matches_pool_sum() -> None:
    """`observe_mass_sum` は [1, E] FP64 に縮約し、従来の [N, E] の `observe_mass` と pool の和が FP64 誤差内で一致する。"""
    b = TorchDeviceBackend("cpu", fused_routed=False)
    g = torch.Generator().manual_seed(42)
    logits = torch.randn(32, 64, generator=g).to(torch.bfloat16)

    full = b.observe_mass(logits)
    reduced = b.observe_mass_sum(logits)
    assert full.shape == (32, 64)
    assert reduced.shape == (1, 64)
    assert reduced.dtype == torch.float64
    assert torch.allclose(reduced[0], full.sum(dim=0), rtol=1e-12, atol=1e-12)

    # `observe_stack_host` で 1 行の numpy 配列 [1, E] になり、pool.observe の `arr.sum(axis=0)` と一致する
    host_full = b.observe_stack_host([full])[0]
    host_red = b.observe_stack_host([reduced])[0]
    assert host_red.shape == (1, 64) and host_red.dtype == np.float64
    assert np.allclose(host_red.sum(axis=0), host_full.sum(axis=0), rtol=1e-12, atol=1e-12)


def test_staged_ram_pairs_uses_ping_pong_halves_and_overlaps_next_tile(monkeypatch: pytest.MonkeyPatch) -> None:
    """`_staged_ram_pairs` は 48 slot を 24 slot ずつの 2 面で使い、今の tile 計算前に次の tile の H2D を先行投入する。"""
    from types import SimpleNamespace

    from vtrino_engine.backends.torch_device.routed_fused import layout_sequential, plan_routed

    half = DEVICE_TILE_EXPERTS // 2
    ram = list(range(half + 5))  # 2 tile 分（24 個 + 5 個）
    events: list[tuple[str, Any]] = []

    class _FakeLane:
        def wait_for_copy(self, ev: Any) -> None:
            events.append(("wait_copy", ev))

        def mark_compute(self) -> str:
            events.append(("mark_compute", None))
            return "cmp"

    class _FakeRing:
        def drain(self) -> None:
            events.append(("drain", None))

    stage = SimpleNamespace(
        buffer=torch.zeros((DEVICE_TILE_EXPERTS, 16), dtype=torch.uint8),
        lane=_FakeLane(),
        ring=_FakeRing(),
    )
    b = TorchDeviceBackend("cpu", fused_routed=False)
    b._guards = [None] * DEVICE_TILE_EXPERTS
    monkeypatch.setattr(b, "_device_stage", lambda: stage)
    monkeypatch.setattr(
        b,
        "_submit_expert",
        lambda st, layer, e, *, slot: events.append(("submit", (e, slot))) or f"ev_{e}",
    )
    monkeypatch.setattr(
        b,
        "_pairs_into",
        lambda pairs, x, plan, layout, rows: events.append(("compute", (int(rows.shape[0]), int(rows.data_ptr())))),
    )

    ids = [[e % len(ram) for e in range(10)]]
    plan = plan_routed(ids)
    layout = layout_sequential(hidden=64, inter=32)
    b._staged_ram_pairs(torch.zeros((10, 64), dtype=torch.bfloat16), torch.zeros((1, 64), dtype=torch.bfloat16),
                        plan, layout, ram, layer=0)

    # tile 0 は slot 0..23、tile 1 は slot 24..28 に投入され、tile 1 の submit が tile 0 の compute より前に来る
    submits = [payload for kind, payload in events if kind == "submit"]
    assert [s for _, s in submits[:half]] == list(range(half))
    assert [s for _, s in submits[half:]] == list(range(half, half + 5))
    first_compute_idx = next(i for i, (k, _) in enumerate(events) if k == "compute")
    tile1_first_submit_idx = next(i for i, (k, v) in enumerate(events) if k == "submit" and v[1] == half)
    assert tile1_first_submit_idx < first_compute_idx
    assert events[-1] == ("drain", None)


def test_cli_blocks_invalid_b8_prefill_options(capsys: pytest.CaptureFixture[str]) -> None:
    """`--prefill-observe-gpu`・`--prefill-fast` は `--backend torch` 以外で BLOCK（rc=2）する。"""
    from vtrino_engine.cli import main

    for flag in ("--prefill-observe-gpu", "--prefill-fast"):
        assert main(["serve", "--toy", "--backend", "reference", flag]) == 2
        assert f"BLOCK {flag}" in capsys.readouterr().err
