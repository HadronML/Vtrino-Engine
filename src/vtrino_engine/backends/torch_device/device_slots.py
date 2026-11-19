"""動的 cache の device slot（E-A2）。動的 cache の slot ごとに、device 上の expert bytes を持つ。

- 読込みは `DeviceSlotMirror.issue` で発行する。host の bytes は既存の `StagingRing`（常駐 pinned 行）を経由し、
  lane の stream で device の slot へ copy する。発行は `route_layer` の中で、`DynamicResident.admit_many` の直後に行う。
- 完了は `await_all` で待つ。`DynamicRouting` は sync では発行直後に、overlap では routed 計算の直前に待つ。
- 未完了の slot は `read` で読めない（BLOCK）。読めるのは完了を待った後だけ（内容が化ける前の読みを防ぐ）。
- 再利用: slot を追い出して別の expert を入れる時は、その slot を最後に読んだ計算の event（guard）の後に copy する。
  guard は `mark_guard`（計算 stream の現在位置）で記録し、次の発行が `after` として渡す。
- 置き場の hook は `DynamicResident` の `place`・`vacate` を使う（既存の口。値は host の bytes のまま）。

CPU の代用（`CpuLane`）と偽 lane（テスト）は同じ規則で動く。実 CUDA の帯域・重なりは gpu-pending。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from vtrino_engine.backends.cuda.staging import Stage, open_stage
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.dynamic import DynamicResident, Key

# VRAM に載るのは slot（expert bytes × 容量）だけ。staging の行は pinned RAM に載る（別計上）。


def vram_need_bytes(capacity: int, expert_bytes: int) -> int:
    """device slot が VRAM に要る bytes（容量 × 1 expert）。staging の行は pinned RAM で別計上する。"""
    if type(capacity) is not int or capacity <= 0 or type(expert_bytes) is not int or expert_bytes <= 0:
        raise BlockError("BLOCK capacity and expert_bytes must be positive integers")
    return capacity * expert_bytes


def resolve_device_slots(*, cuda: bool, explicit: bool | None) -> bool:
    """device slot を使うか。既定は CUDA の時だけ on（CPU の代用は off）。明示の指定は既定に優先する。

    型が bool でない指定は BLOCK する（黙って既定へ戻さない）。
    """
    if explicit is None:
        return cuda
    if type(explicit) is not bool:
        raise BlockError("BLOCK device_slots must be a bool or None")
    return explicit


def open_device_slots(device: torch.device, resident: DynamicResident) -> Stage:
    """device の slot（容量 × expert bytes）と常駐 staging を確保する。VRAM が足りなければ確保より前に BLOCK する。

    CUDA の空きは `torch.cuda.mem_get_info` で見る（CPU の代用は検査しない）。
    """
    need = vram_need_bytes(resident.physical_slots, resident.expert_bytes)
    if device.type == "cuda" and torch.cuda.is_available():
        free, _total = torch.cuda.mem_get_info(device.index or 0)
        if need > int(free):
            raise BlockError(f"BLOCK VRAM is short for the device slots: need {need} bytes, free {int(free)} bytes")
    return open_stage(device, slots=resident.physical_slots, payload_bytes=resident.expert_bytes)


class DeviceSlotMirror:
    """動的 cache の slot（device）と host の bytes の対応。発行・完了待ち・読み（完了後だけ）を持つ。

    `DynamicResident` の place・vacate の hook に繋ぐ。hook は空の cache に付けた時だけ正しい（読込み後に付けると漏れる）。
    """

    def __init__(self, resident: DynamicResident, stage: Stage) -> None:
        """置き場と staging を受ける。cache に読込みが既にあれば BLOCK（hook は空の cache に付ける）。"""
        if resident.loads != 0 or resident.snapshot():
            raise BlockError("BLOCK device slot mirror must be attached before the first load")
        if stage.buffer.shape[0] != resident.physical_slots:
            raise BlockError("BLOCK staging slot count does not match the physical slots (capacity + reserve)")
        if stage.buffer.shape[1] != resident.expert_bytes:
            raise BlockError("BLOCK staging payload bytes do not match the expert bytes")
        self.resident = resident
        self.stage = stage
        self.buffer: torch.Tensor = stage.buffer
        self._pending: dict[int, Any] = {}  # slot → 完了 event（未完了の発行）
        self._issued: set[int] = set()  # 1 回でも発行された slot（未発行の slot の読みを BLOCK するため）
        self._guards: dict[int, Any] = {}  # slot → 直前の計算の完了 event（次の copy の guard）
        self.issued = 0
        self.issued_async = 0
        resident._place = self._place  # 既存の口（DynamicResident の hook）
        resident._vacate = self._vacate
        resident._settle = self.settle  # 入替えの終わりに、置き場の copy を host で完了させる

    @property
    def has_pending(self) -> bool:
        """未完了の発行があるか。"""
        return bool(self._pending)

    def _payload(self, slot: int) -> bytes:
        """slot へ送る bytes（置き場に入った値＝配布の bytes）。値が無ければ BLOCK（黙って 0 を送らない）。

        `place` の時点では対応表（_lru）に未登録だが、値（_values）は既に書かれている（DynamicResident._load の順序）。
        """
        value = self.resident._values[slot]
        if value is None:
            raise BlockError(f"BLOCK device slot payload missing for slot {slot}")
        return bytes(np.asarray(value, dtype=np.uint8).tobytes())

    def issue(self, key: Key, slot: int) -> None:
        """key の bytes を staging の行へ詰め、lane で slot へ copy を発行する（完了は await_all で待つ）。

        `place` hook から呼ばれる（slot は置き場が決めた番号。対応表への登録はその後）。
        slot の guard（直前の計算の完了）は発行時に渡す。
        """
        del key
        event = self.stage.ring.submit(slot, self._payload(slot), after=self._guards.get(slot))
        self._pending[slot] = event
        self._issued.add(slot)
        self.issued += 1
        if getattr(self.stage.lane, "is_async", False):
            self.issued_async += 1

    def _place(self, slot: int, layer: int, expert: int) -> None:
        """置き場が expert を slot に入れた時の hook（発行のみ。完了は await_all）。RAM 段の slot は発行しない（2 段 cache・E-H8）。"""
        if self.resident.tier_of(slot) != "gpu":
            return
        self.issue((layer, expert), slot)

    def _vacate(self, slot: int, layer: int, expert: int) -> None:
        """追い出しの hook。未完了の copy が残る slot は、先に完了を待つ（内容の入替えの順序を守る）。RAM 段の slot は何もしない。"""
        del layer, expert
        event = self._pending.pop(slot, None)
        if event is not None:
            self.stage.lane.wait(event)

    def mark_guard(self, slot: int) -> None:
        """slot を計算（読む側）の stream で読んだ後の印。次にこの slot を copy する時の guard にする。"""
        self._guards[slot] = self.stage.lane.mark_compute()

    def await_all(self, *, host: bool) -> None:
        """未完了の copy を全て待つ。host=True は host が止まる（sync の経路）、False は計算 stream だけが待つ（overlap）。"""
        for slot, event in list(self._pending.items()):
            if host:
                self.stage.lane.wait(event)
            else:
                self.stage.lane.wait_for_copy(event)
            del self._pending[slot]

    def settle(self) -> None:
        """置き場の入替え（初期配置・pool 切替え・checkpoint 復元）の後に呼ぶ。未完了の copy を host で全て待つ。

        入替えは計算より前に確定させる（入替え途中の slot を計算に使わない）。route 中の読込みは await_loads が待つ。
        """
        for slot, event in list(self._pending.items()):
            self.stage.lane.wait(event)
            del self._pending[slot]

    def read(self, slot: int) -> torch.Tensor:
        """完了した GPU 段の slot の bytes を返す。黙ってゼロを返さない（E-H8 の不具合の再発防止）。

        - RAM 段の slot は device に載らないので BLOCK（host の bytes を CPU 経路が読む）。
        - 発行されていない slot（初期値のゼロ）は BLOCK。
        - 発行済みで未完了（待ちの前）の slot は BLOCK。完了の後だけ、_pending を外して読む。
        """
        if self.resident.tier_of(slot) != "gpu":
            raise BlockError(f"BLOCK slot {slot} is in the RAM tier (not on the device); the device path must not read it")
        if slot not in self._issued:
            raise BlockError(f"BLOCK slot {slot} was never issued (its value would be the uninitialized zero)")
        if slot in self._pending:
            if not self.stage.lane.is_done(self._pending[slot]):
                raise BlockError(f"BLOCK slot {slot} is not awaited (its copy may still be running)")
            del self._pending[slot]
        return self.buffer[slot]


__all__ = ["DeviceSlotMirror", "open_device_slots", "resolve_device_slots", "vram_need_bytes"]
