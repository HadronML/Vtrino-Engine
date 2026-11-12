"""共有置き場への H2D 転送の CUDA 実装（部品B3）。torch の CUDA API のみ、CPU では実行しない。

- payload は CPU の pinned バッファ（非同期転送の前提）から、専用 stream で置き場の slot へ copy する。
- copy 群の後に event を1つ記録する（`record`）。対応表の publish は `done()` が True の後だけ（transfer_runner の規則）。
- 置き場の payload のアドレスは確保時に固定する（graph の再捕捉なしで値だけ更新するため）。

CPU では torch.cuda を使わない。`CudaCopyBackend` は CUDA が無ければ生成時に BLOCK する。
実 GPU での帯域・順序・graph との両立は GPU 検証（B2 §7-4・§7-3）で行う。
"""

from __future__ import annotations

import torch

from vtrino_engine.errors import BlockError


class CudaCopyBackend:
    """CUDA の専用 stream で pinned→device へ非同期 copy し、event で完了を判定する。"""

    def __init__(self, *, slots: int, payload_bytes: int, device: int = 0) -> None:
        """置き場（slots 個 × payload_bytes）を device に確保する。CUDA 必須。"""
        if not torch.cuda.is_available():
            raise BlockError("BLOCK CudaCopyBackend created without CUDA (use FakeCopyBackend on CPU)")
        if slots <= 0 or payload_bytes <= 0:
            raise BlockError("BLOCK slots and payload_bytes must be positive")
        self._device = torch.device("cuda", device)
        self._payload_bytes = payload_bytes
        self._slots = slots
        self.buffer = torch.empty((slots, payload_bytes), dtype=torch.uint8, device=self._device)
        self.address: int = int(self.buffer.data_ptr())
        self._stream = torch.cuda.Stream(device=self._device)  # type: ignore[no-untyped-call]  # torch の CUDA API は型が無い（GPU でのみ呼ぶ）
        self._event: torch.cuda.Event | None = None
        # 非同期 copy が読み終えるまで pinned の staging を保持する（解放されると再利用で上書きされる）。
        self._inflight: list[torch.Tensor] = []
        self.copies = 0

    def copy(self, slot: int, payload: bytes) -> None:
        """slot へ payload を専用 stream で非同期に copy する（pinned staging を経由し、完了まで保持）。"""
        if not 0 <= slot < self._slots:
            raise BlockError("BLOCK slot number out of range")
        if len(payload) != self._payload_bytes:
            raise BlockError("BLOCK payload byte count does not match the slot")
        staging = torch.frombuffer(bytearray(payload), dtype=torch.uint8).pin_memory()
        self._inflight.append(staging)
        with torch.cuda.stream(self._stream):
            self.buffer[slot].copy_(staging, non_blocking=True)
        self.copies += 1

    def record(self) -> None:
        """ここまでの copy の完了 event を記録する（専用 stream 上）。"""
        event = torch.cuda.Event()  # type: ignore[no-untyped-call]  # torch の CUDA API は型が無い（GPU でのみ呼ぶ）
        event.record(self._stream)
        self._event = event

    def done(self) -> bool:
        """直近の event が完了したか（ブロックしない）。完了したら staging を解放する。event が無ければ未完了。"""
        if self._event is None:
            return False
        finished = bool(self._event.query())  # type: ignore[no-untyped-call]  # torch の CUDA API は型が無い（GPU でのみ呼ぶ）
        if finished:
            self._inflight = []
        return finished

    def synchronize(self) -> None:
        """直近の event の完了を待つ。graph の外・pool 切替えの境界でだけ呼ぶ（forward の途中では呼ばない）。"""
        if self._event is None:
            raise BlockError("BLOCK synchronized without an event (before record)")
        self._event.synchronize()  # torch の CUDA API は型が無い（GPU でのみ呼ぶ）
        self._inflight = []
