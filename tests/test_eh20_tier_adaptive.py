"""E-H20: 2 段 cache の GPU 段の適応の入替え（tier_adaptive、実験・既定 off）の検査。

- `GpuSegment.adjust`: turn の中だけ、外す key は段の中・入れる key は段の外・容量以下（違反は BLOCK）。
- Engine（CPU の代用 device、両段とも同じ式の torch の模倣）: 検証 block を閉じるたびに使用回数で入れ替わり（swap が起きる）、
  token 列と routed の出力は reference と bit 一致する（模倣では段で値が変わらない）。
- 設定の検査（window・swaps・decay の範囲、2 段 cache が無い構成）。既定は None（従来の静的な選び方）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tests.test_reference_loader import _write_distribution
from tests.test_torch_device_two_tier_engine import BUDGET, _run
from vtrino_engine.backends.reference.ops import ReferenceBackend
from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
from vtrino_engine.engine import toy_geometry
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.gpu_segment import GpuSegment, TopUtilityPolicy


def _segment() -> GpuSegment:
    seg = GpuSegment(layers=2, experts=4, capacity=3, policy=TopUtilityPolicy())
    util = np.array([[4.0, 3.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0]])
    seg.begin_turn(util)
    return seg


def test_segment_adjust_swaps_keys_inside_a_turn_only() -> None:
    seg = _segment()
    assert seg.gpu_keys == {(0, 0), (0, 1), (1, 0)}
    seg.adjust(frozenset({(1, 3)}), frozenset({(0, 1)}))
    assert seg.gpu_keys == {(0, 0), (1, 0), (1, 3)}
    assert seg.tier_of((1, 3)) == "gpu" and seg.tier_of((0, 1)) == "ram"
    with pytest.raises(BlockError):  # 外す key が段の外
        seg.adjust(frozenset({(1, 2)}), frozenset({(0, 2)}))
    with pytest.raises(BlockError):  # 入れる key が既に段の中
        seg.adjust(frozenset({(0, 0)}), frozenset({(1, 0)}))
    with pytest.raises(BlockError):  # 容量超え
        seg.adjust(frozenset({(0, 2), (0, 3)}), frozenset({(1, 0)}))
    with pytest.raises(BlockError):  # 範囲外
        seg.adjust(frozenset({(2, 0)}), frozenset({(1, 0)}))
    seg.end_turn()
    with pytest.raises(BlockError):  # turn の外
        seg.adjust(frozenset({(0, 1)}), frozenset({(0, 0)}))


def test_adaptive_tier_swaps_during_a_turn_and_keeps_tokens_and_outputs_bit_identical(tmp_path: Path) -> None:
    _, sha = _write_distribution(tmp_path, toy_geometry(), budget=BUDGET)
    ref_tokens, ref_outs, _ = _run(tmp_path, sha, ReferenceBackend())
    backend = TorchDeviceBackend("cpu", device_slots=True, gpu_slots=BUDGET // 5, ram_tier_kernel="torch",
                                 tier_adaptive=(1, 8, 0.9))
    tokens, outs, _eng = _run(tmp_path, sha, backend)
    assert tokens == ref_tokens
    assert len(outs) == len(ref_outs) > 0
    for a, b in zip(outs, ref_outs, strict=True):
        assert torch.equal(a.view(torch.int16), b.view(torch.int16))
    moves = backend.tier_moves
    assert moves["turns"] == 2
    assert moves["adaptive_steps"] > 0 and moves["adaptive_swaps"] > 0
    seg = backend.gpu_segment()
    assert seg is not None and len(seg.gpu_keys) <= seg.capacity


def test_adaptive_tier_options_are_checked_and_default_off() -> None:
    assert TorchDeviceBackend("cpu", device_slots=True, gpu_slots=4).tier_adaptive is None
    for bad in ((0, 4, 0.9), (1, 0, 0.9), (1, 4, 0.0), (1, 4, 1.5)):
        with pytest.raises(BlockError):
            TorchDeviceBackend("cpu", device_slots=True, gpu_slots=4, tier_adaptive=bad)
    with pytest.raises(BlockError):  # 2 段 cache が無い
        TorchDeviceBackend("cpu", device_slots=True, tier_adaptive=(1, 4, 0.9))


@pytest.mark.parametrize("flag", [False, True])
def test_cli_forwards_the_flag_default_off(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, flag: bool) -> None:
    from vtrino_engine import serve
    from vtrino_engine.cli import main

    captured: dict[str, object] = {}

    def run_server(**kwargs: object) -> int:
        captured.update(kwargs)
        return 17

    monkeypatch.setattr(serve, "run_distribution_server", run_server)
    arguments = ["serve", "--root", str(tmp_path), "--manifest-sha256", "0" * 64, "--backend", "torch", "--device", "cpu"]
    if flag:
        arguments.append("--gpu-tier-adaptive")
    assert main(arguments) == 17
    assert captured["gpu_tier_adaptive"] is flag


def test_lru_tier_policy_swaps_and_keeps_tokens_bit_identical(tmp_path: Path) -> None:
    """E-H22c: tier_policy="lru"（直前の block で使った外の key を、最も昔に使った中の key と入れ替える）でも入替えが起き、
    模倣の device では token 列と routed の出力が reference と bit 一致する。不正な方針は BLOCK。"""
    _, sha = _write_distribution(tmp_path, toy_geometry(), budget=BUDGET)
    ref_tokens, ref_outs, _ = _run(tmp_path, sha, ReferenceBackend())
    backend = TorchDeviceBackend("cpu", device_slots=True, gpu_slots=BUDGET // 5, ram_tier_kernel="torch",
                                 tier_adaptive=(1, 8, 0.9))
    backend.tier_policy = "lru"
    tokens, outs, _eng = _run(tmp_path, sha, backend)
    assert tokens == ref_tokens
    for a, b in zip(outs, ref_outs, strict=True):
        assert torch.equal(a.view(torch.int16), b.view(torch.int16))
    assert backend.tier_moves["adaptive_swaps"] > 0
    seg = backend.gpu_segment()
    assert seg is not None and len(seg.gpu_keys) <= seg.capacity
    bad = TorchDeviceBackend("cpu", device_slots=True, gpu_slots=BUDGET // 5, ram_tier_kernel="torch", tier_adaptive=(1, 8, 0.9))
    bad.tier_policy = "fifo"
    with pytest.raises(BlockError, match="tier_policy"):
        _run(tmp_path, sha, bad)
