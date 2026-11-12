"""共有置き場への H2D 転送の CUDA 実装（部品B3）。torch の CUDA API のみ、CPU では実行しない。

- payload は常駐の pinned staging（`staging.open_stage`、既定 2 × 48 行）の行へ memcpy し、専用 stream で置き場の slot へ copy する。
  copy ごとの pin_memory は行わない（実測 1.72 GB/s の原因。pinned の確保は起動時の1回だけ）。
- host 行の再利用は、その行の直前の copy の完了後だけ（`StagingRing`）。
- copy 群の後に `record` で event を1つ記録する。専用 stream の順序により、その event は発行済みの全 copy の完了を意味する。
  対応表の publish は `done()` が True の後だけ（transfer_runner の規則）。
- 置き場の payload のアドレスは確保時に固定する（graph の再捕捉なしで値だけ更新するため）。

CPU では torch.cuda を使わない。`CudaCopyBackend` は CUDA が無ければ生成時に BLOCK する。
実 GPU での帯域・順序・graph との両立は GPU 検証（gpu_check.py の h2d 段）で行う。gpu-pending。
"""

from __future__ import annotations

from typing import Any

import torch

from vtrino_engine.backends.cuda.staging import DEFAULT_STAGING_ROWS, CudaLane, open_stage
from vtrino_engine.errors import BlockError


class CudaCopyBackend:
    """CUDA の専用 stream で pinned→device へ非同期 copy し、event で完了を判定する。"""

    def __init__(self, *, slots: int, payload_bytes: int, device: int = 0, staging_rows: int = DEFAULT_STAGING_ROWS) -> None:
        """置き場（slots 個 × payload_bytes）と常駐 pinned staging（staging_rows 行）を確保する。CUDA 必須。"""
        if not torch.cuda.is_available():
            raise BlockError("BLOCK CudaCopyBackend created without CUDA (use FakeCopyBackend on CPU)")
        if slots <= 0 or payload_bytes <= 0 or staging_rows <= 0:
            raise BlockError("BLOCK slots, payload_bytes, and staging_rows must be positive")
        self._device = torch.device("cuda", device)
        self._payload_bytes = payload_bytes
        self._slots = slots
        stage = open_stage(self._device, slots=slots, payload_bytes=payload_bytes, rows=staging_rows)
        if not isinstance(stage.lane, CudaLane) or not stage.pinned:
            raise BlockError("BLOCK CUDA staging did not open a pinned CUDA lane")
        self._stage = stage
        self._lane: CudaLane = stage.lane
        self.buffer: torch.Tensor = stage.buffer
        self.address: int = int(self.buffer.data_ptr())
        self._event: Any = None
        self.copies = 0

    def copy(self, slot: int, payload: bytes) -> None:
        """slot へ payload を専用 stream で非同期に copy する（常駐 staging の行を経由する）。"""
        if not 0 <= slot < self._slots:
            raise BlockError("BLOCK slot number out of range")
        if len(payload) != self._payload_bytes:
            raise BlockError("BLOCK payload byte count does not match the slot")
        self._stage.ring.submit(slot, payload)
        self.copies += 1

    def record(self) -> None:
        """ここまでの copy の完了 event を記録する（専用 stream 上）。"""
        self._event = self._lane.mark()

    def done(self) -> bool:
        """直近の event が完了したか（ブロックしない）。event が無ければ未完了。"""
        if self._event is None:
            return False
        return self._lane.is_done(self._event)

    def synchronize(self) -> None:
        """直近の event の完了を待つ。graph の外・pool 切替えの境界でだけ呼ぶ（forward の途中では呼ばない）。"""
        if self._event is None:
            raise BlockError("BLOCK synchronized without an event (before record)")
        self._lane.wait(self._event)
        self._stage.ring.drain()
