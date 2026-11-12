"""常駐 pinned staging（部品 B3）の CPU 検査: 寸法・順序・内容・再利用時の完了待ち・計算との guard。

CUDA は実機でしか動かないため、次の代用で検査する（GPU の性能と非同期性は gpu-pending）。
- `RecordingLane`: copy を積み、event 完了を明示的に進める（stream の模型）。copy は実行時に host 行を読む。
  実行前に host 行が上書きされると内容が化けるので、再利用前の完了待ちの欠落を検出できる。
- fake torch.cuda: CudaLane・CudaCopyBackend の呼出し順（stream・wait_event・record・query・synchronize）だけを検査する。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from vtrino_engine.backends.cuda import cuda_copy, staging
from vtrino_engine.backends.cuda.staging import CpuLane, CudaLane, StagingRing, open_stage
from vtrino_engine.errors import BlockError


class RecordingLane:
    """copy を積む lane（GPU stream の模型）。events は積んだ位置の整数で、run_through でそこまで実行する。"""

    def __init__(self, *, slots: int, nbytes: int, host: np.ndarray) -> None:
        """device の代用 buffer（slots × nbytes の uint8）と host 行列を受け取る。"""
        self.buffer = torch.zeros((slots, nbytes), dtype=torch.uint8)
        self._host = host
        self.log: list[str] = []
        self._ops: list[Any] = []
        self._executed = 0

    def _enqueue(self, name: str, fn: Any) -> int:
        self._ops.append((name, fn))
        return len(self._ops) - 1

    def run_through(self, pos: int) -> None:
        """位置 pos までの命令を順に実行する。"""
        while self._executed <= pos:
            name, fn = self._ops[self._executed]
            self._executed += 1
            self.log.append(name)
            fn()

    def enqueue_copy(self, *, src_row: int, dst_slot: int, after: Any) -> int:
        """host 行を slot へ copy する命令を積む。after（事前の event）が完了してから実行する。"""

        def op() -> None:
            if after is not None:
                self.run_through(after)
            self.buffer[dst_slot].copy_(torch.from_numpy(self._host[src_row].copy()))

        return self._enqueue(f"copy row{src_row}->slot{dst_slot}", op)

    def is_done(self, event: Any) -> bool:
        """event までの命令が実行済みか。"""
        return self._executed > int(event)

    def wait(self, event: Any) -> None:
        """event までを実行する。"""
        self.run_through(int(event))

    def mark(self) -> int:
        """ここまでの命令の完了 event。"""
        return self._enqueue("mark", lambda: None)

    def mark_compute(self) -> int:
        """計算（slot を読む側）の位置。"""
        return self._enqueue("compute", lambda: None)

    def wait_for_copy(self, event: Any) -> None:
        """計算が copy を待つ（順序の模型）。"""
        self.run_through(int(event))


def _payload(i: int, nbytes: int) -> np.ndarray:
    return ((np.arange(nbytes, dtype=np.int64) * 3 + 37 * i + 1) % 256).astype(np.uint8)


def _recording_ring(*, rows: int, slots: int, nbytes: int) -> tuple[StagingRing, RecordingLane]:
    host = np.zeros((rows, nbytes), dtype=np.uint8)
    lane = RecordingLane(slots=slots, nbytes=nbytes, host=host)
    return StagingRing(host=host, slots=slots, payload_bytes=nbytes, lane=lane), lane


# --- 寸法・検査 -----------------------------------------------------------------------


def test_ring_rejects_bad_dimensions_and_payloads() -> None:
    """slot 数・byte 数・host の形・payload の型と長さ・slot 番号を、copy を発行する前に BLOCK する。"""
    host = np.zeros((2, 4), dtype=np.uint8)
    lane = RecordingLane(slots=2, nbytes=4, host=host)
    with pytest.raises(BlockError):
        StagingRing(host=host, slots=0, payload_bytes=4, lane=lane)
    with pytest.raises(BlockError):
        StagingRing(host=host.astype(np.int32), slots=2, payload_bytes=4, lane=lane)
    with pytest.raises(BlockError):
        StagingRing(host=host, slots=2, payload_bytes=5, lane=lane)
    ring = StagingRing(host=host, slots=2, payload_bytes=4, lane=lane)
    with pytest.raises(BlockError):
        ring.submit(2, _payload(0, 4))
    with pytest.raises(BlockError):
        ring.submit(0, np.zeros(3, dtype=np.uint8))
    with pytest.raises(BlockError):
        ring.submit(0, np.zeros(4, dtype=np.int32))
    assert lane.log == []  # 検査で止めた場合は何も発行していない


# --- 順序・内容・再利用 -----------------------------------------------------------------


def test_content_is_correct_after_row_reuse() -> None:
    """行を回しても（rows < 件数）、各 slot の内容は payload と一致する。"""
    nbytes = 16
    ring, lane = _recording_ring(rows=2, slots=6, nbytes=nbytes)
    payloads = [_payload(i, nbytes) for i in range(6)]
    for i, p in enumerate(payloads):
        ring.submit(i, p.tobytes())
    ring.drain()
    for i, p in enumerate(payloads):
        assert np.array_equal(lane.buffer[i].numpy(), p)


def test_host_row_is_not_reused_before_its_copy_runs() -> None:
    """同じ host 行を再利用する前に、その行の直前の copy を実行して完了させる（待たないと内容が化ける）。"""
    ring, lane = _recording_ring(rows=2, slots=3, nbytes=8)
    ring.submit(0, _payload(0, 8).tobytes())
    ring.submit(1, _payload(1, 8).tobytes())
    assert lane.log == []  # 積んだだけで、まだ実行していない（非同期）
    ring.submit(2, _payload(2, 8).tobytes())  # 行 0 を再利用 → copy 0 の完了を待つ
    assert ring.reuse_waits == 1
    assert lane.log == ["copy row0->slot0"]
    ring.drain()
    for i in range(3):
        assert np.array_equal(lane.buffer[i].numpy(), _payload(i, 8))


def test_no_wait_while_the_ring_has_free_rows() -> None:
    """空いている行がある間は完了を待たない（非同期性を保つ）。"""
    ring, lane = _recording_ring(rows=3, slots=3, nbytes=4)
    for i in range(3):
        ring.submit(i, _payload(i, 4).tobytes())
    assert ring.reuse_waits == 0
    assert lane.log == []


def test_reuse_waits_once_per_reused_row() -> None:
    """rows=2 で 6 件送ると、3 件目以降の各 submit が1回ずつ完了待ちをする（4 回）。"""
    ring, _ = _recording_ring(rows=2, slots=6, nbytes=4)
    for i in range(6):
        ring.submit(i, _payload(i, 4).tobytes())
    assert ring.reuse_waits == 4


def test_copy_waits_for_the_destination_guard() -> None:
    """after（dst slot を最後に読んだ計算の event）が完了してから copy する（先に上書きしない）。"""
    ring, lane = _recording_ring(rows=2, slots=1, nbytes=4)
    compute = lane.mark_compute()
    ring.submit(0, _payload(5, 4).tobytes(), after=compute)
    assert lane.log == []  # 積んだだけ。計算の完了前には copy も実行されない
    ring.drain()
    assert lane.log == ["compute", "copy row0->slot0"]  # 計算が先、copy が後
    assert np.array_equal(lane.buffer[0].numpy(), _payload(5, 4))


def test_drain_completes_everything_and_is_idempotent() -> None:
    """drain は未完了の全 copy を完了させ、2 回呼んでも安全。"""
    ring, lane = _recording_ring(rows=2, slots=2, nbytes=4)
    ring.submit(0, _payload(0, 4).tobytes())
    ring.submit(1, _payload(1, 4).tobytes())
    ring.drain()
    ring.drain()
    assert np.array_equal(lane.buffer[1].numpy(), _payload(1, 4))
    assert lane.log.count("copy row0->slot0") == 1 and lane.log.count("copy row1->slot1") == 1


# --- open_stage（CPU の代用）-----------------------------------------------------------


def test_open_stage_cpu_stand_in_copies_content_and_is_not_pinned() -> None:
    """cpu の staging は通常の配列で、copy は同期・内容一致。pinned ではない（帯域は gpu-pending）。"""
    stage = open_stage(torch.device("cpu"), slots=4, payload_bytes=12, rows=2)
    assert stage.pinned is False
    assert isinstance(stage.lane, CpuLane)
    payloads = [_payload(i, 12) for i in range(4)]
    for i, p in enumerate(payloads):
        stage.ring.submit(i, p.tobytes())
    stage.ring.drain()
    assert stage.ring.reuse_waits == 0  # CPU の代用は完了済み（待ちは発生しない）
    for i, p in enumerate(payloads):
        assert np.array_equal(stage.buffer[i].numpy(), p)


def test_open_stage_rejects_bad_dimensions_and_unknown_devices() -> None:
    """寸法が正でない・device が cpu/cuda 以外なら BLOCK（黙って別 device にしない）。"""
    with pytest.raises(BlockError):
        open_stage(torch.device("cpu"), slots=0, payload_bytes=4)
    with pytest.raises(BlockError):
        open_stage(torch.device("cpu"), slots=2, payload_bytes=4, rows=0)
    with pytest.raises(BlockError):
        open_stage(torch.device("meta"), slots=2, payload_bytes=4)


def test_open_stage_cuda_blocks_without_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    """CUDA が無いのに cuda を指定したら、確保より前に BLOCK する（silent fallback 禁止）。"""
    monkeypatch.setattr(staging.torch.cuda, "is_available", lambda: False)
    with pytest.raises(BlockError, match="CUDA"):
        open_stage(torch.device("cuda", 0), slots=2, payload_bytes=4)


# --- CUDA lane（fake torch.cuda で呼出し順だけを検査）-----------------------------------


class _FakeEvent:
    def __init__(self, log: list[str]) -> None:
        self.log = log
        self.finished = False

    def record(self, stream: object) -> None:
        self.log.append("record")

    def query(self) -> bool:
        self.log.append("query")
        return self.finished

    def synchronize(self) -> None:
        self.log.append("synchronize")
        self.finished = True


class _FakeStream:
    def __init__(self, log: list[str]) -> None:
        self.log = log

    def wait_event(self, event: object) -> None:
        self.log.append("wait_event")


class _FakeCtx:
    def __init__(self, log: list[str]) -> None:
        self.log = log

    def __enter__(self) -> None:
        self.log.append("stream.enter")

    def __exit__(self, *exc: object) -> None:
        self.log.append("stream.exit")


def _fake_cuda(monkeypatch: pytest.MonkeyPatch, log: list[str]) -> list[_FakeEvent]:
    events: list[_FakeEvent] = []

    def make_event() -> _FakeEvent:
        event = _FakeEvent(log)
        events.append(event)
        return event

    monkeypatch.setattr(staging.torch.cuda, "Stream", lambda device=None: _FakeStream(log), raising=False)
    monkeypatch.setattr(staging.torch.cuda, "Event", make_event, raising=False)
    monkeypatch.setattr(staging.torch.cuda, "stream", lambda s: _FakeCtx(log), raising=False)
    monkeypatch.setattr(staging.torch.cuda, "current_stream", lambda device=None: _FakeStream(log), raising=False)
    monkeypatch.setattr(staging.torch.cuda, "is_available", lambda: True)
    return events


def test_cuda_lane_order_guard_then_copy_then_record(monkeypatch: pytest.MonkeyPatch) -> None:
    """CUDA lane: guard（after）を stream で待ってから copy（non_blocking）し、event を記録する順。"""
    log: list[str] = []
    _fake_cuda(monkeypatch, log)
    host = torch.zeros((2, 4), dtype=torch.uint8)
    buffer = torch.zeros((2, 4), dtype=torch.uint8)
    lane = CudaLane(buffer=buffer, host=host, device=torch.device("cpu"))
    guard = lane.mark_compute()
    log.clear()
    ring = StagingRing(host=host.numpy(), slots=2, payload_bytes=4, lane=lane)
    ring.submit(1, np.array([1, 2, 3, 4], dtype=np.uint8), after=guard)
    assert log == ["wait_event", "stream.enter", "stream.exit", "record"]
    ring.drain()
    assert log[-1] == "synchronize"
    assert torch.equal(buffer[1], torch.tensor([1, 2, 3, 4], dtype=torch.uint8))


def test_cuda_copy_backend_record_done_synchronize(monkeypatch: pytest.MonkeyPatch) -> None:
    """CudaCopyBackend: copy → record → done（query）→ synchronize の順。done は event 完了後だけ True。"""
    log: list[str] = []
    events = _fake_cuda(monkeypatch, log)
    host = torch.zeros((4, 4), dtype=torch.uint8)
    buffer = torch.zeros((2, 4), dtype=torch.uint8)
    lane = CudaLane(buffer=buffer, host=host, device=torch.device("cpu"))
    stage = staging.Stage(ring=StagingRing(host=host.numpy(), slots=2, payload_bytes=4, lane=lane), lane=lane, pinned=True)

    backend = object.__new__(cuda_copy.CudaCopyBackend)
    backend._device = torch.device("cpu")
    backend._payload_bytes = 4
    backend._slots = 2
    backend._stage = stage
    backend._lane = lane
    backend.buffer = buffer
    backend.address = 0
    backend._event = None
    backend.copies = 0

    backend.copy(0, b"abcd")
    backend.copy(1, b"efgh")
    backend.record()
    assert backend.done() is False  # query は False（まだ完了していない）
    events[-1].finished = True
    assert backend.done() is True
    backend.synchronize()
    assert backend.copies == 2
    assert bytes(buffer[0].numpy()) == b"abcd" and bytes(buffer[1].numpy()) == b"efgh"
    assert log.index("record") < log.index("query") < len(log)


def test_cuda_copy_backend_refuses_without_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    """CUDA が無ければ生成時に BLOCK する（CPU では FakeCopyBackend を使う）。"""
    monkeypatch.setattr(cuda_copy.torch.cuda, "is_available", lambda: False)
    with pytest.raises(BlockError, match="CUDA"):
        cuda_copy.CudaCopyBackend(slots=2, payload_bytes=4)


def test_cuda_copy_backend_rejects_bad_dimensions(monkeypatch: pytest.MonkeyPatch) -> None:
    """slots・payload・staging_rows が正でなければ BLOCK（CUDA 確保より前に止める）。"""
    monkeypatch.setattr(cuda_copy.torch.cuda, "is_available", lambda: True)
    with pytest.raises(BlockError):
        cuda_copy.CudaCopyBackend(slots=0, payload_bytes=4)
    with pytest.raises(BlockError):
        cuda_copy.CudaCopyBackend(slots=2, payload_bytes=4, staging_rows=0)


# --- device 経路が常駐 staging を通ること（CPU の代用・参照との一致は test_torch_device_hybrid）-----


def test_device_path_routes_every_expert_through_one_resident_staging(tmp_path: Path) -> None:
    """device 経路の expert は全部 staging の ring を通り、staging は初回に1回だけ確保される（呼出しの間で使い回す）。"""
    from tests.test_reference_loader import _write_distribution
    from tests.test_torch_device_hybrid import _resident
    from vtrino_engine.backends.base import Geometry
    from vtrino_engine.backends.reference.ops import ReferenceBackend
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
    from vtrino_engine.backends.torch_device.hybrid import HybridPolicy

    g = Geometry.toy()
    _write_distribution(tmp_path, g)
    resident = _resident(tmp_path, g)
    resident.switch(np.ones((g.layers, g.experts), dtype=bool))
    dev = TorchDeviceBackend("cpu", policy=HybridPolicy(device_min_tokens=1))
    dev.attach_residency(resident)
    gen = torch.Generator().manual_seed(5)
    x = (torch.randn((4, g.hidden), generator=gen) * 0.5).to(torch.bfloat16)
    logits = torch.randn((4, g.experts), generator=gen).to(torch.bfloat16)
    route = ReferenceBackend().route(logits, tuple(range(g.experts)))
    dev.routed_moe_hybrid(x, route, layer=0)
    stage = dev._stage
    assert stage is not None and stage.pinned is False  # CPU の代用（pinned ではない。帯域は gpu-pending）
    first = stage
    chosen = {int(e) for e in route.ids.reshape(-1).tolist()}
    assert stage.ring.submitted == len(chosen)
    dev.routed_moe_hybrid(x, route, layer=0)
    assert dev._stage is first  # 2 回目も同じ staging（作り直さない）
    assert stage.ring.submitted == 2 * len(chosen)
    assert stage.ring.reuse_waits == 0  # CPU の代用は完了済みなので待ちは起きない
