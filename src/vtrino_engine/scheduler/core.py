"""最小 scheduler: 単一 worker・有界 FIFO・cancel・timeout（CPU・標準ライブラリのみ）。

状態遷移（設計書 §6.1 の最小形）:
  QUEUED → RUNNING → DONE / CANCELLED / TIMEOUT / FAILED
- 同時実行は1件。待ちは FIFO、上限（max_queue）を超えた submit は QueueFull（HTTP 429 相当）。
- cancel と timeout は token 境界（engine が check() を呼んだ時）で検出する。次の request へ進むのは、
  engine の生成が終わって worker が解放された後だけ。
- engine の例外は FAILED として呼び出し側へ伝え、以後の submit は拒否する（再実行も黙った継続もしない）。
"""

from __future__ import annotations

import enum
import queue
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

from vtrino_engine.errors import BlockError, RequestLimitError


class SchedulerError(BlockError):
    """scheduler の失敗（engine 障害・停止後の submit）。"""


class QueueFull(BlockError):
    """待ち行列が上限に達した。HTTP 429 に対応する。"""


class Cancelled(BlockError):
    """cancel された request の終端。"""


class Timeout(BlockError):
    """制限時間を過ぎた request の終端。"""


class State(enum.Enum):
    """request の状態。終端（DONE・CANCELLED・TIMEOUT・FAILED）は戻らない。"""

    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    CANCELLED = "cancelled"
    TIMEOUT = "timeout"
    FAILED = "failed"


@dataclass(frozen=True)
class GenerationEvent:
    """engine が返す 1 単位。確定した差分（delta）か、終了理由（finished）のどちらか。"""

    delta: Any = None
    finished: str | None = None


class _Check:
    """engine が token 境界で呼ぶ検査点。cancel・timeout で例外を投げ、生成を止める。"""

    def __init__(self, handle: RequestHandle) -> None:
        """対象 request の状態と期限を見る。"""
        self._h = handle

    def __call__(self) -> None:
        """cancel 要求・期限切れなら例外を投げる（engine はそこで生成を止める）。"""
        if self._h._cancel.is_set():
            raise Cancelled("request was cancelled")
        if self._h.deadline is not None and time.monotonic() > self._h.deadline:
            raise Timeout("request exceeded its time limit")


EngineRun = Callable[[str, tuple[int, ...], Callable[[], None]], Iterator[GenerationEvent]]


class RequestHandle:
    """submit の戻り値。イベントの取得・cancel・状態の参照だけを持つ。"""

    def __init__(self, request_id: str, deadline: float | None) -> None:
        """QUEUED で作る（deadline=None はタイムアウトなし）。"""
        self.request_id = request_id
        self.deadline = deadline
        self.state = State.QUEUED
        self._cancel = threading.Event()
        self._events: queue.Queue[object] = queue.Queue()
        self._error: BaseException | None = None

    def cancel(self) -> None:
        """cancel を要求する。待ち中なら開始せず、実行中なら次の token 境界で止まる。"""
        self._cancel.set()

    def events(self, timeout: float | None = None) -> Iterator[GenerationEvent]:
        """イベントを順に返す。終端で例外（Cancelled・Timeout・RequestLimitError・SchedulerError）を投げる。"""
        while True:
            try:
                item = self._events.get(timeout=timeout)
            except queue.Empty as exc:
                raise Timeout("waiting for an event exceeded the time limit") from exc
            if item is _END:
                if self._error is not None:
                    raise self._error
                return
            assert isinstance(item, GenerationEvent)
            yield item


_END = object()


class Scheduler:
    """単一 worker の FIFO。engine は `run(request_id, prompt, check)` を満たす関数。"""

    def __init__(self, run: EngineRun, *, max_queue: int) -> None:
        """待ち上限（1 以上）を検査し、worker を起動する。"""
        if type(max_queue) is not int or max_queue < 1:
            raise ValueError("max_queue must be an integer ≥ 1")
        self._run = run
        self._queue: queue.Queue[tuple[RequestHandle, tuple[int, ...]] | None] = queue.Queue(maxsize=max_queue)
        self._broken: str | None = None
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._work, name="vtrino-scheduler", daemon=True)
        self._thread.start()

    def submit(self, request_id: str, prompt: tuple[int, ...], *, timeout: float | None = None) -> RequestHandle:
        """request を待ち行列へ入れる。上限超過は QueueFull、停止後は SchedulerError（timeout=None は無制限）。"""
        if not request_id or not isinstance(request_id, str):
            raise ValueError("request_id must be a non-empty string")
        if not prompt or any(type(t) is not int or t < 0 for t in prompt):
            raise ValueError("prompt must be a non-empty sequence of non-negative integers")
        if timeout is not None and not timeout > 0:
            raise ValueError("timeout must be a positive number")
        with self._lock:
            if self._broken is not None:
                raise SchedulerError(f"BLOCK scheduler is stopped: {self._broken}")
            deadline = None if timeout is None else time.monotonic() + timeout
            handle = RequestHandle(request_id, deadline)
            try:
                self._queue.put_nowait((handle, prompt))
            except queue.Full as exc:
                raise QueueFull(f"BLOCK queue limit {self._queue.maxsize} reached") from exc
        return handle

    @property
    def broken(self) -> str | None:
        """engine 障害で止まっていればその理由（止まっていなければ None）。"""
        with self._lock:
            return self._broken

    def close(self) -> None:
        """worker を止める。実行中の request は cancel 要求を受けて終わる。"""
        self._queue.put(None)
        self._thread.join(timeout=30)

    def _work(self) -> None:
        """待ち行列を FIFO で1件ずつ処理する。"""
        while True:
            item = self._queue.get()
            if item is None:
                return
            handle, prompt = item
            if handle._cancel.is_set():
                handle.state = State.CANCELLED
                handle._error = Cancelled("cancelled while waiting")
                handle._events.put(_END)
                continue
            handle.state = State.RUNNING
            self._execute(handle, prompt)

    def _execute(self, handle: RequestHandle, prompt: tuple[int, ...]) -> None:
        """1 request を実行し、終端状態を確定する。engine 障害は以後の submit を止める。"""
        check = _Check(handle)
        try:
            for event in self._run(handle.request_id, prompt, check):
                handle._events.put(event)
                if event.finished is not None:
                    break
            handle.state = State.DONE
        except Cancelled as exc:
            handle.state, handle._error = State.CANCELLED, exc
        except Timeout as exc:
            handle.state, handle._error = State.TIMEOUT, exc
        except RequestLimitError as exc:
            # その request だけの拒否（文脈の上限）。engine は壊れていないので scheduler は止めない（A30・A31 の教訓）
            handle.state, handle._error = State.FAILED, exc
        except BaseException as exc:  # noqa: BLE001  engine 障害は再実行せず停止として伝える（全例外を捕まえる設計）
            handle.state = State.FAILED
            handle._error = SchedulerError(f"engine failure: {exc}")
            with self._lock:
                self._broken = str(exc)
        finally:
            handle._events.put(_END)

