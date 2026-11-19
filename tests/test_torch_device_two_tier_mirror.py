"""E-H8 段 4（配線）: device slot の鏡は GPU 段の slot だけを発行・待ちの対象にする（RAM 段は発行しない）。

- 段は DynamicResident.tier_of（先頭 gpu_slots 個が GPU 段）。
- RAM 段の slot への place・vacate は、鏡の発行も待ちも行わない（host の bytes を CPU 経路が読む）。
- 確保する device slot の数は gpu_slots（VRAM は GPU 段だけ）。gpu_slots=0 は device slot を確保しない。
"""

from __future__ import annotations

import numpy as np
import pytest

from vtrino_engine.errors import BlockError

torch = pytest.importorskip("torch")

from vtrino_engine.backends.torch_device.device_slots import DeviceSlotMirror
from vtrino_engine.routed.dynamic import DynamicResident


class _Ring:
    """偽の staging（発行を数えるだけ）。"""

    def __init__(self) -> None:
        self.submitted: list[int] = []

    def submit(self, slot: int, payload: bytes, *, after: object) -> object:
        self.submitted.append(slot)
        return object()

    def drain(self) -> None:
        return None


class _Lane:
    """偽の lane（待ちを数えるだけ）。done=False にすると未完了として扱う。"""

    is_async = False
    done = True

    def __init__(self) -> None:
        self.waits = 0

    def is_done(self, event: object) -> bool:  # noqa: ARG002
        return bool(self.done)

    def wait(self, event: object) -> None:  # noqa: ARG002
        self.waits += 1

    def wait_for_copy(self, event: object) -> None:  # noqa: ARG002
        self.waits += 1

    def mark_compute(self) -> object:
        return object()


class _Stage:
    """偽の stage（buffer は物理 slot 数の行を持つ）。"""

    def __init__(self, slots: int, nbytes: int) -> None:
        self.buffer = torch.zeros((slots, nbytes), dtype=torch.uint8)
        self.ring = _Ring()
        self.lane = _Lane()


def _resident(gpu_slots: int) -> DynamicResident:
    """expert bytes 8 の動的 cache。loader は (層, expert) から決まる bytes を返す（鏡の発行に値が要る）。"""
    def loader(layer: int, expert: int) -> np.ndarray:
        return np.full(8, layer * 16 + expert, dtype=np.uint8)

    return DynamicResident(capacity=4, layers=2, experts=8, loader=loader, expert_bytes=8, gpu_slots=gpu_slots)


def test_placement_issues_copies_only_for_gpu_tier_slots() -> None:
    """GPU 段の slot への置きだけ発行する。RAM 段は発行しない（VRAM に載らない・host bytes を CPU が読む）。"""
    r = _resident(gpu_slots=2)
    stage = _Stage(r.physical_slots, r.expert_bytes)
    mirror = DeviceSlotMirror(r, stage)
    for key in [(0, 0), (0, 1), (0, 2), (0, 3)]:
        r.admit(key)
    assert all(r.tier_of(s) == "gpu" for s in stage.ring.submitted) or stage.ring.submitted == []
    assert set(stage.ring.submitted) <= {0, 1}
    assert mirror.issued == len(stage.ring.submitted)


def test_all_ram_resident_issues_no_device_copies() -> None:
    """gpu_slots=0 は全て RAM 段なので、鏡は 1 件も発行しない。"""
    r = _resident(gpu_slots=0)
    stage = _Stage(r.physical_slots, r.expert_bytes)
    DeviceSlotMirror(r, stage)
    for key in [(0, 0), (0, 1)]:
        r.admit(key)
    assert stage.ring.submitted == []


def test_unset_gpu_slots_issues_for_every_slot_as_before() -> None:
    """既定（gpu_slots 未指定）は全 slot が GPU 段。従来の device slot 構成（全 slot へ発行）と同じ。"""
    r = _resident(gpu_slots=None)
    assert r.gpu_slots == r.physical_slots
    stage = _Stage(r.physical_slots, r.expert_bytes)
    DeviceSlotMirror(r, stage)
    for key in [(0, 0), (0, 1), (0, 2)]:
        r.admit(key)
    assert len(stage.ring.submitted) == 3


def test_read_refuses_a_slot_that_was_never_issued() -> None:
    """未発行の slot を読むと BLOCK（黙ってゼロの初期値を計算に渡さない）。E-H8 の不具合の再発防止。"""
    r = _resident(gpu_slots=None)
    stage = _Stage(r.physical_slots, r.expert_bytes)
    mirror = DeviceSlotMirror(r, stage)
    with pytest.raises(BlockError, match="never issued"):
        mirror.read(0)


def test_read_refuses_a_ram_tier_slot() -> None:
    """RAM 段の slot は device に載らないので、device の読みは BLOCK（黙ってゼロを読まない）。"""
    r = _resident(gpu_slots=1)
    stage = _Stage(r.physical_slots, r.expert_bytes)
    mirror = DeviceSlotMirror(r, stage)
    r.admit((0, 0))  # GPU 段（slot 0）に入る
    r.admit((0, 1))  # RAM 段（slot 1 以降）に入る
    ram_slot = r.slot_of((0, 1))
    assert r.tier_of(ram_slot) == "ram"
    with pytest.raises(BlockError, match="RAM tier"):
        mirror.read(ram_slot)


def test_read_refuses_a_slot_whose_copy_is_not_awaited() -> None:
    """発行済みで未完了（待ちの前）の slot は BLOCK。完了の判定が false の時、読まない。"""
    r = _resident(gpu_slots=None)
    stage = _Stage(r.physical_slots, r.expert_bytes)
    mirror = DeviceSlotMirror(r, stage)
    r.admit((0, 0))
    slot = r.slot_of((0, 0))
    stage.lane.done = False  # 偽 lane: 未完了
    with pytest.raises(BlockError, match="not awaited"):
        mirror.read(slot)
