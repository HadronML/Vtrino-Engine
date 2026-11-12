"""共有置き場への差分転送 runner（部品B2）。CUDA を使わず、呼出し順序と状態の規則だけを持つ。

実 GPU 版では `CopyBackend` を CUDA の pinned→device 転送（別 stream・event）へ差し替える。
ここでの規則（GPU でも同じ順序で守る）:
- 差分（`diff_pool`）の転送だけを行う。同じ (層, expert) は動かさない。
- 転送は全 copy を発行した後に event を1つ記録する。対応表（publish）は event 完了（ensure_ready）の後だけ。
- 転送中（busy）は forward を BLOCK する（旧表が上書き中の slot を指すため）。前の転送が未完了なら次の apply を BLOCK する。
- 置き場の payload のアドレスは backend が固定する（graph の再捕捉なしで済ませるため）。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from vtrino_engine.errors import BlockError
from vtrino_engine.routed.shared_slot import SharedSlotPlan, SharedStore, apply_diff, diff_pool, slot_map


class ExpertBytes(Protocol):
    """(層, expert) の1 expert 分の byte 列を返す読込元（CPU pinned の代用）。"""

    def read(self, layer: int, expert: int) -> bytes:
        """(層, expert) の byte 列を返す。"""
        ...


class CopyBackend(Protocol):
    """置き場への転送の backend。CUDA では pinned→device の非同期コピーと event。"""

    address: int

    def copy(self, slot: int, payload: bytes) -> None:
        """slot へ payload を書く（非同期で発行）。"""
        ...

    def record(self) -> None:
        """ここまでの copy の完了 event を記録する。"""
        ...

    def done(self) -> bool:
        """直近に記録した event が完了したか。"""
        ...


class FakeCopyBackend:
    """CPU の代用 backend。copy は内部配列へ書き、event の完了は complete_all で明示的に進める。

    address は payload 配列の先頭アドレス（更新で変わらないことを検査する）。log は (種別, slot) の列。
    """

    def __init__(self, *, slots: int, payload_bytes: int) -> None:
        """slots 個の slot（各 payload_bytes）を確保する。"""
        self._buffer = np.zeros((slots, payload_bytes), dtype=np.uint8)
        self.address: int = int(self._buffer.ctypes.data)
        self.copies = 0
        self.log: list[tuple[str, int]] = []
        self.last_apply_size = 0
        self._pending_copies = 0
        self._event_open = False
        self._complete = True

    def copy(self, slot: int, payload: bytes) -> None:
        """slot へ payload を書き、copy の記録を積む（event 完了前に読まれてはならない）。"""
        if len(payload) != self._buffer.shape[1]:
            raise BlockError("BLOCK payload byte count does not match the slot")
        self._buffer[slot] = np.frombuffer(payload, dtype=np.uint8)
        self.copies += 1
        self._pending_copies += 1
        self.log.append(("copy", slot))

    def record(self) -> None:
        """copy 群の後に完了 event を記録する（未完了として扱う）。"""
        self.log.append(("record", -1))
        self.last_apply_size = self._pending_copies
        self._pending_copies = 0
        self._event_open = True
        self._complete = False

    def done(self) -> bool:
        """直近の event が完了したか。"""
        return self._complete

    def complete_all(self) -> None:
        """発行済みの event を完了させる（実 GPU では stream の進行に相当）。"""
        self._complete = True
        self._event_open = False

    @property
    def buffer(self) -> np.ndarray:
        """置き場の内容（検査用）。"""
        return self._buffer


@dataclass(frozen=True)
class ApplyResult:
    """1 回の差分転送の結果。count は転送した expert 数。"""

    count: int


class SharedTransferRunner:
    """共有置き場の差分転送と、対応表の publish を、event の完了順に従って行う。"""

    def __init__(self, store: SharedStore, backend: CopyBackend, source: ExpertBytes, publish: Callable[[np.ndarray], None]) -> None:
        """寸法・転送 backend・読込元・対応表の publish 先（graph 外の値更新）を受け取る。"""
        self._store = store
        self._backend = backend
        self._source = source
        self._publish = publish
        self._plan: SharedSlotPlan | None = None
        self._pending: SharedSlotPlan | None = None
        self._busy = False

    @property
    def busy(self) -> bool:
        """転送が発行されて event 完了を待っている状態か。"""
        return self._busy

    def assert_idle(self) -> None:
        """forward の前に呼ぶ。転送中・未配置なら BLOCK する。"""
        if self._busy:
            raise BlockError("BLOCK forward during transfer (do not read with the old mapping before the event completes)")
        if self._plan is None:
            raise BlockError("BLOCK forward before the initial placement")

    def initial_load(self, pool: np.ndarray) -> None:
        """pool を初回配置する（全量転送）。publish は1回。"""
        if self._plan is not None or self._busy:
            raise BlockError("BLOCK initial placement happens only once")
        plan = SharedSlotPlan.initial(pool, self._store)
        for slot, key in enumerate(plan.slot_key):
            if key >= 0:
                layer, expert = divmod(int(key), self._store.experts)
                self._backend.copy(slot, self._source.read(layer, expert))
        self._backend.record()
        self._pending = plan
        self._busy = True

    def apply(self, new_pool: np.ndarray) -> ApplyResult:
        """差分だけを転送して発行する。publish は ensure_ready の後。前の転送が未完了なら BLOCK する。"""
        if self._plan is None:
            raise BlockError("BLOCK delta transfer before the initial placement")
        if self._busy:
            raise BlockError("BLOCK previous transfer not complete (apply order reversed)")
        diff = diff_pool(self._plan, new_pool, self._store)
        for move in diff.moves:
            self._backend.copy(move.slot, self._source.read(move.layer, move.expert))
        self._backend.record()
        self._pending = apply_diff(self._plan, diff)
        self._busy = True
        return ApplyResult(count=diff.count)

    def ensure_ready(self) -> None:
        """記録済み event の完了を確認し、完了していれば対応表を publish する（未完了なら何もしない）。"""
        if not self._busy:
            return
        if not self._backend.done():
            return
        if self._pending is not None:
            self._plan = self._pending
            self._pending = None
        assert self._plan is not None
        self._publish(slot_map(self._plan))
        self._busy = False
