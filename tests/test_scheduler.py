"""最小 scheduler: FIFO・同時実行 1・cancel・timeout・queue 上限・状態の解放（CPU・スレッドのみ）。"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from typing import Any

import pytest

from vtrino_engine.scheduler import (
    Cancelled,
    GenerationEvent,
    QueueFull,
    Scheduler,
    SchedulerError,
    State,
    Timeout,
)


class FakeEngine:
    """1 request を token 列で生成するだけの偽 engine。各 token の前に cancel 検査点を通る。"""

    def __init__(self, script: dict[str, list[int]], *, delay: float = 0.0) -> None:
        self.script = script
        self.delay = delay
        self.started: list[str] = []
        self.active = 0
        self.max_active = 0
        self.lock = threading.Lock()

    def run(self, request_id: str, prompt: tuple[int, ...], check: Any) -> Iterator[GenerationEvent]:
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.started.append(request_id)
        try:
            for token in self.script.get(request_id, [1, 2, 3]):
                check()  # token 境界で cancel と timeout を確認する
                if self.delay:
                    time.sleep(self.delay)
                yield GenerationEvent(delta=token)
            yield GenerationEvent(finished="stop")
        finally:
            with self.lock:
                self.active -= 1


def _drain(sch: Scheduler, handle: Any) -> list[GenerationEvent]:
    return list(handle.events(timeout=10))


def test_requests_run_fifo_and_one_at_a_time() -> None:
    engine = FakeEngine({"a": [10], "b": [20], "c": [30]}, delay=0.005)
    sch = Scheduler(engine.run, max_queue=4)
    try:
        h = [sch.submit(rid, (1,), timeout=10) for rid in ("a", "b", "c")]
        results = [_drain(sch, x) for x in h]
    finally:
        sch.close()
    assert engine.started == ["a", "b", "c"]
    assert engine.max_active == 1
    assert [e.delta for r in results for e in r if e.delta is not None] == [10, 20, 30]


def test_queue_full_is_rejected_with_429_error() -> None:
    """待ち上限は「待ち中」の件数だけを数える。実行中の request は含めない。"""
    gate = threading.Event()
    running = threading.Event()

    def blocking(request_id: str, prompt: tuple[int, ...], check: Any) -> Iterator[GenerationEvent]:
        running.set()
        gate.wait(5)
        yield GenerationEvent(finished="stop")

    sch = Scheduler(blocking, max_queue=1)
    try:
        sch.submit("run", (1,), timeout=10)
        assert running.wait(5), "先頭 request が開始していない"  # 実行中になってから待ち枠を埋める
        sch.submit("wait", (1,), timeout=10)  # 待ち枠（上限1）を埋める
        with pytest.raises(QueueFull):
            sch.submit("over", (1,), timeout=10)
    finally:
        gate.set()
        sch.close()


def test_cancel_stops_generation_at_next_token_and_releases_slot() -> None:
    engine = FakeEngine({"long": list(range(1000, 1200))}, delay=0.002)
    sch = Scheduler(engine.run, max_queue=2)
    try:
        h = sch.submit("long", (1,), timeout=10)
        first = next(iter(h.events(timeout=10)))
        assert first.delta == 1000
        h.cancel()
        with pytest.raises(Cancelled):
            _drain(sch, h)
        # 解放後に次の request が流れる（同時実行 1 のまま停滞しない）
        h2 = sch.submit("next", (1,), timeout=10)
        assert [e.delta for e in _drain(sch, h2) if e.delta is not None] == [1, 2, 3]
    finally:
        sch.close()
    assert engine.max_active == 1
    assert engine.active == 0


def test_timeout_fails_the_request_and_frees_the_slot() -> None:
    engine = FakeEngine({"slow": list(range(500))}, delay=0.01)
    sch = Scheduler(engine.run, max_queue=2)
    try:
        h = sch.submit("slow", (1,), timeout=0.05)
        with pytest.raises(Timeout):
            _drain(sch, h)
        h2 = sch.submit("after", (1,), timeout=10)
        assert _drain(sch, h2)[-1].finished == "stop"
    finally:
        sch.close()


def test_queued_request_cancelled_before_start_never_runs() -> None:
    gate = threading.Event()
    started: list[str] = []

    def blocking(request_id: str, prompt: tuple[int, ...], check: Any) -> Iterator[GenerationEvent]:
        started.append(request_id)
        gate.wait(5)
        yield GenerationEvent(finished="stop")

    sch = Scheduler(blocking, max_queue=3)
    try:
        sch.submit("first", (1,), timeout=10)
        queued = sch.submit("queued", (1,), timeout=10)
        queued.cancel()
        gate.set()
        with pytest.raises(Cancelled):
            _drain(sch, queued)
    finally:
        gate.set()
        sch.close()
    assert started == ["first"]


def test_engine_exception_is_reported_not_swallowed() -> None:
    def broken(request_id: str, prompt: tuple[int, ...], check: Any) -> Iterator[GenerationEvent]:
        yield GenerationEvent(delta=1)
        raise RuntimeError("engine 障害")

    sch = Scheduler(broken, max_queue=2)
    try:
        h = sch.submit("x", (1,), timeout=10)
        with pytest.raises(SchedulerError, match="engine failure"):
            _drain(sch, h)
        # 障害後は新規 request を受けない（再実行しない・黙って続けない）
        with pytest.raises(SchedulerError):
            sch.submit("y", (1,), timeout=10)
    finally:
        sch.close()


def test_invalid_submit_arguments_are_rejected() -> None:
    engine = FakeEngine({})
    sch = Scheduler(engine.run, max_queue=1)
    try:
        with pytest.raises(ValueError):
            sch.submit("", (1,), timeout=1)
        with pytest.raises(ValueError):
            sch.submit("x", (), timeout=1)
        with pytest.raises(ValueError):
            sch.submit("x", (1,), timeout=0)
    finally:
        sch.close()


def test_unlimited_timeout_none_completes_cleanly() -> None:
    engine = FakeEngine({"u": [1, 2]})
    sch = Scheduler(engine.run, max_queue=1)
    try:
        h = sch.submit("u", (1,), timeout=None)
        assert h.deadline is None
        assert [e.delta for e in h.events(timeout=None) if e.delta is not None] == [1, 2]
        assert h.state == State.DONE
    finally:
        sch.close()
