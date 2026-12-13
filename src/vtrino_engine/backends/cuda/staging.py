"""expert 転送用の常駐 staging（部品 B3。copy ごとの pin_memory をやめ、確保済みの行を使い回す）。

- host 側は固定行数（既定 2 × 48 expert 分、設計 §2.2）の行列を起動時に1回だけ確保する。CUDA では pinned、CPU の代用では通常の配列。
- 1 件の転送は「空いている host 行へ memcpy → lane が device の slot へ copy」の順で行う。
- host 行の再利用は、その行の直前の copy の event が完了してからだけ行う（完了前に書けば、非同期 copy が新しい内容を読む）。
- device の slot の再利用は、呼出し側が渡す `after`（その slot を最後に読んだ計算の event）の後に copy を発行して守る。
- 順序の規則（発行してから記録し、完了後だけ公開）は `transfer_runner` と同じ。`StagingRing` は torch に依らず、
  実 device の差は lane だけが持つ。

CPU の代用（`CpuLane`）: copy は同期に行い、event は常に完了している。pinned ではないので帯域の検査にはならない（gpu-pending）。
CUDA（`CudaLane`）: 専用 stream で copy し、event で完了を判定する。CUDA が無ければ `open_stage` は生成時に BLOCK する。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import torch

from vtrino_engine.errors import BlockError

# 常駐 host 行の既定数（2 × 48 expert。design §2.2 の二重 buffer。1 expert 2,764,808 B で約 253 MiB）。
DEFAULT_STAGING_ROWS = 2 * 48

_DONE: Any = object()  # CPU の代用 event（常に完了している）


class CopyLane(Protocol):
    """host 行 → device slot の copy 単位。event は lane 固有の値（CUDA の Event・CPU の代用）。"""

    buffer: torch.Tensor

    def enqueue_copy(self, *, src_row: int, dst_slot: int, after: Any) -> Any:
        """host 行 src_row を device の slot dst_slot へ発行し、完了 event を返す。after が完了してから copy する。"""
        ...

    def is_done(self, event: Any) -> bool:
        """event が完了したか（ブロックしない）。"""
        ...

    def wait(self, event: Any) -> None:
        """event の完了を host で待つ。"""
        ...

    def mark(self) -> Any:
        """ここまでに発行した copy の完了 event を記録する。"""
        ...

    def mark_compute(self) -> Any:
        """計算（slot を読む側）の現在位置の event。その slot を次に copy してよい印（copy の after に渡す）。"""
        ...

    def wait_for_copy(self, event: Any) -> None:
        """計算の stream が copy の完了を待つ（host はブロックしない）。"""
        ...


class StagingRing:
    """固定行数の host 行を回して copy を発行する。行の再利用は直前の copy の完了後だけ。"""

    def __init__(self, *, host: np.ndarray, slots: int, payload_bytes: int, lane: CopyLane) -> None:
        """host（行 × payload_bytes の uint8 配列）と device slot 数・payload 長・lane を受け取り、寸法を検査する。"""
        if slots <= 0 or payload_bytes <= 0:
            raise BlockError("BLOCK slots and payload_bytes must be positive")
        if host.dtype != np.uint8 or host.ndim != 2 or host.shape[1] != payload_bytes or host.shape[0] <= 0:
            raise BlockError("BLOCK host staging must be a uint8 array (rows, payload_bytes)")
        self._host = host
        self.rows = int(host.shape[0])
        self.slots = slots
        self.payload_bytes = payload_bytes
        self._lane = lane
        self._row_event: list[Any] = [None] * self.rows
        self._next = 0
        self.submitted = 0
        self.reuse_waits = 0  # 行の再利用で、直前の copy の完了を待った回数（検査・観測用）
        self._copy_pool: ThreadPoolExecutor | None = None

    def _copy_rows(self, pairs: list[tuple[int, np.ndarray]]) -> None:
        """複数 expert を pinned staging 行へ並列 memcpy する（GIL 解放される numpy.copyto で 40+ GB/s）。"""
        if len(pairs) <= 2:
            for r, src in pairs:
                np.copyto(self._host[r], src)
            return
        pool = self._copy_pool
        if pool is None:
            pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="vtrino-stage")
            self._copy_pool = pool
        host = self._host

        def _one(item: tuple[int, np.ndarray]) -> None:
            np.copyto(host[item[0]], item[1])

        list(pool.map(_one, pairs))

    def submit_bulk(self, items: list[tuple[int, np.ndarray, Any]]) -> list[tuple[int, Any]]:
        """大量転送を半リング（rows//2）単位の二重バッファで並列 memcpy＋非同期 H2D DMA パイプライン実行する。"""
        if not items:
            return []
        half = max(1, self.rows // 2)
        out: list[tuple[int, Any]] = []
        for off in range(0, len(items), half):
            chunk = items[off:off + half]
            ring_rows: list[int] = []
            copy_pairs: list[tuple[int, np.ndarray]] = []
            for dst_slot, src, _after in chunk:
                if not 0 <= dst_slot < self.slots:
                    raise BlockError("BLOCK slot number out of range")
                if not isinstance(src, np.ndarray) or src.dtype != np.uint8 or src.ndim != 1 or src.shape[0] != self.payload_bytes:
                    raise BlockError("BLOCK payload must be a 1-D uint8 buffer matching payload_bytes")
                row = self._next
                self._next = (row + 1) % self.rows
                prev = self._row_event[row]
                if prev is not None and not self._lane.is_done(prev):
                    self._lane.wait(prev)
                    self.reuse_waits += 1
                ring_rows.append(row)
                copy_pairs.append((row, src))
            self._copy_rows(copy_pairs)
            for row, (dst_slot, _src, after) in zip(ring_rows, chunk, strict=True):
                event = self._lane.enqueue_copy(src_row=row, dst_slot=dst_slot, after=after)
                self._row_event[row] = event
                self.submitted += 1
                out.append((dst_slot, event))
        return out

    def submit(self, dst_slot: int, payload: bytes | np.ndarray, *, after: Any = None) -> Any:
        """payload を空いた host 行へ詰め、device の dst_slot へ copy を発行する。完了 event を返す。

        after は dst_slot を最後に読んだ計算の event（None なら待たない）。行の直前の copy が未完了なら完了を待つ。
        """
        if not 0 <= dst_slot < self.slots:
            raise BlockError("BLOCK slot number out of range")
        src = np.frombuffer(payload, dtype=np.uint8) if isinstance(payload, bytes) else payload
        if not isinstance(src, np.ndarray) or src.dtype != np.uint8 or src.ndim != 1:
            raise BlockError("BLOCK payload must be a 1-D uint8 buffer")
        if src.shape[0] != self.payload_bytes:
            raise BlockError("BLOCK payload byte count does not match the slot")
        row = self._next
        self._next = (row + 1) % self.rows
        prev = self._row_event[row]
        if prev is not None and not self._lane.is_done(prev):
            self._lane.wait(prev)
            self.reuse_waits += 1
        self._host[row, :] = src
        event = self._lane.enqueue_copy(src_row=row, dst_slot=dst_slot, after=after)
        self._row_event[row] = event
        self.submitted += 1
        return event

    def drain(self) -> None:
        """未完了の全 copy の完了を待つ。何度呼んでも安全。"""
        for index, event in enumerate(self._row_event):
            if event is not None:
                self._lane.wait(event)
                self._row_event[index] = None


class CpuLane:
    """CPU の代用 lane。copy は同期に行い、event は常に完了している（pinned ではない）。"""

    is_async = False  # 発行と計算は並行しない（重なりの実測にならない）

    def __init__(self, buffer: torch.Tensor, host: np.ndarray) -> None:
        """device の代用 buffer（slots × payload の uint8 tensor）と host 行列を受け取る。"""
        self.buffer = buffer
        self._host = host

    def enqueue_copy(self, *, src_row: int, dst_slot: int, after: Any) -> Any:
        """同期に copy する。guard は CPU では既に完了しているはずなので、未完了なら BLOCK（順序の検査）。"""
        if after is not None and not self.is_done(after):
            raise BlockError("BLOCK CPU stand-in copy before its guard completed")
        self.buffer[dst_slot].copy_(torch.from_numpy(self._host[src_row]))
        return _DONE

    def is_done(self, event: Any) -> bool:
        """CPU では常に完了している。"""
        del event
        return True

    def wait(self, event: Any) -> None:
        """CPU では待つものが無い。"""
        del event

    def mark(self) -> Any:
        """CPU では即時に完了した event。"""
        return _DONE

    def mark_compute(self) -> Any:
        """CPU では計算と copy が同期しているので、即時に完了した event。"""
        return _DONE

    def wait_for_copy(self, event: Any) -> None:
        """CPU では copy が同期して終わっているので待つものが無い。"""
        del event


class CudaLane:
    """CUDA の lane。copy は専用 stream で非同期に行い、event で完了を判定する。GPU でのみ呼ぶ。"""

    is_async = True  # 専用 stream の copy は計算 stream と並行しうる

    def __init__(self, *, buffer: torch.Tensor, host: torch.Tensor, device: torch.device) -> None:
        """device の buffer（uint8）と pinned の host 行列を受け取り、専用 stream を作る。"""
        self.buffer = buffer
        self._host = host
        self._device = device
        self._stream = torch.cuda.Stream(device=device)  # type: ignore[no-untyped-call]

    def enqueue_copy(self, *, src_row: int, dst_slot: int, after: Any) -> Any:
        """after（計算の完了 event）を専用 stream で待ってから、pinned の行を slot へ非同期 copy し、event を記録する。"""
        if after is not None:
            self._stream.wait_event(after)
        with torch.cuda.stream(self._stream):
            self.buffer[dst_slot].copy_(self._host[src_row], non_blocking=True)
        return self.mark()

    def enqueue_direct_h2d(self, *, src_ptr: int, nbytes: int, dst_slot: int, after: Any) -> Any | None:
        """E-H30: cudaHostRegister 済みの host アドレスから device slot へ直接非同期 H2D DMA を発行する（CPU memcpy なし）。"""
        from vtrino_engine.backends.torch_device.fused_routed_int8 import h2d_copy_async_cuda

        if after is not None:
            self._stream.wait_event(after)
        dst_ptr = int(self.buffer[dst_slot].data_ptr())
        if not h2d_copy_async_cuda(dst_ptr, src_ptr, nbytes, int(self._stream.cuda_stream), self._device):
            return None
        return self.mark()

    @property
    def stream(self) -> Any:
        """専用 stream（E-H24: GPU 段の入替えの copy kernel もここに積む）。"""
        return self._stream

    def is_done(self, event: Any) -> bool:
        """event の完了を問い合わせる（ブロックしない）。"""
        return bool(event.query())

    def wait(self, event: Any) -> None:
        """event の完了を host で待つ。"""
        event.synchronize()

    def mark(self) -> Any:
        """専用 stream 上の完了 event（ここまでに発行した copy の完了を意味する）。"""
        event = torch.cuda.Event()  # type: ignore[no-untyped-call]
        event.record(self._stream)
        return event

    def mark_compute(self) -> Any:
        """現在の計算 stream の完了 event（その slot を読み終えた印。copy の after に渡す）。"""
        event = torch.cuda.Event()  # type: ignore[no-untyped-call]
        event.record(torch.cuda.current_stream(self._device))
        return event

    def wait_for_copy(self, event: Any) -> None:
        """計算 stream が copy の完了を待つ（host はブロックしない）。"""
        torch.cuda.current_stream(self._device).wait_event(event)


@dataclass(frozen=True)
class Stage:
    """開いた staging。ring は host 行と copy 発行、lane は device 側の copy 単位（lane.buffer が slot の置き場）。"""

    ring: StagingRing
    lane: CopyLane
    pinned: bool

    @property
    def buffer(self) -> torch.Tensor:
        """device 側の slot（slots × payload の uint8）。"""
        return self.lane.buffer


def open_stage(device: torch.device, *, slots: int, payload_bytes: int, rows: int = DEFAULT_STAGING_ROWS) -> Stage:
    """device 側の slot と、常駐 host 行（CUDA は pinned）を1回だけ確保する。寸法は正でなければ BLOCK。

    CUDA が無い cuda 指定は BLOCK（黙って CPU にしない）。cpu 指定は CPU の代用（通常の配列・同期 copy）。
    """
    if slots <= 0 or payload_bytes <= 0 or rows <= 0:
        raise BlockError("BLOCK staging slots, payload_bytes, and rows must be positive")
    lane: CopyLane
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise BlockError("BLOCK CUDA staging requested without CUDA (no silent fallback to CPU)")
        host_t = torch.empty((rows, payload_bytes), dtype=torch.uint8, pin_memory=True)
        buffer = torch.empty((slots, payload_bytes), dtype=torch.uint8, device=device)
        lane = CudaLane(buffer=buffer, host=host_t, device=device)
        host = host_t.numpy()
        pinned = True
    elif device.type == "cpu":
        host = np.zeros((rows, payload_bytes), dtype=np.uint8)
        lane = CpuLane(torch.zeros((slots, payload_bytes), dtype=torch.uint8), host)
        pinned = False
    else:
        raise BlockError(f"BLOCK staging device must be cpu or cuda: {device}")
    ring = StagingRing(host=host, slots=slots, payload_bytes=payload_bytes, lane=lane)
    return Stage(ring=ring, lane=lane, pinned=pinned)


__all__ = ["DEFAULT_STAGING_ROWS", "CopyLane", "CpuLane", "CudaLane", "Stage", "StagingRing", "open_stage"]
