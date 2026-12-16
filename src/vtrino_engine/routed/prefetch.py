"""expert の先読み（E-H18 D2）。次の層で読みそうな expert の bytes を、計算と並行に file から読んでおく。

規則（値を変えないための約束）:
- 先読みは「読む順番のヒント」だけ。動的 cache の状態（常駐・予備・LRU の並び・統計）は一切変えない。
- 先読みした bytes は、cache が同じ (層, expert) を本当に読む時（loader の呼出し）に、file を読む代わりに渡す。
  中身は同じ関数（`ExpertSource.read_into`）で同じ範囲を読んだ byte 列なので、値は同期で読んだ場合と同じ。
- 使われなかった先読みは捨てる（層が過ぎたら `drop_below`）。先読みの失敗は握りつぶし、本番の読みで改めて読む
  （本番の読みが失敗すれば、従来どおり BLOCK が上がる）。
- 同時に持つ件数は上限（max_inflight）で抑える（RAM の峰を増やしすぎない。NVFP4 の expert 1 個 2.76MB × 64 ≈ 177MB）。
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable, Iterable
from concurrent.futures import Future
from typing import Any, Protocol

from vtrino_engine.errors import BlockError

Key = tuple[int, int]


class _ReadPool(Protocol):
    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Future[Any]: ...


class ExpertPrefetcher:
    """(層, expert) の bytes を thread 群で先に読み、本番の読みの時に渡す。"""

    def __init__(
        self,
        read: Callable[[int, int], Any],
        pool: _ReadPool,
        *,
        max_inflight: int = 64,
        on_discard: Callable[[Any], None] | None = None,
    ) -> None:
        """read は本番と同じ読み関数、pool は読みの thread 群（cache の並列読みと共有してよい）。"""
        if type(max_inflight) is not int or max_inflight < 1:
            raise BlockError("BLOCK prefetch max_inflight must be an integer ≥ 1")
        self._read = read
        self._pool = pool
        self.max_inflight = max_inflight
        self._on_discard = on_discard
        self._inflight: dict[Key, Future[Any]] = {}
        self._lock = threading.Lock()
        self.stats = {"hinted": 0, "issued": 0, "used": 0, "wasted": 0, "failed": 0, "cancelled": 0, "skipped_full": 0}

    def _recycle_done(self, future: Future[Any]) -> None:
        cb = self._on_discard
        if cb is None or future.cancelled():
            return
        with contextlib.suppress(Exception):
            if future.exception() is None:
                cb(future.result())

    def _discard_future(self, future: Future[Any]) -> None:
        if not future.cancel() and self._on_discard is not None:
            future.add_done_callback(self._recycle_done)

    def hint(self, keys: Iterable[Key]) -> int:
        """keys の先読みを発行する（既に発行済みのものは飛ばす）。上限を超える分は発行しない。発行した件数を返す。"""
        issued = 0
        with self._lock:
            for key in keys:
                self.stats["hinted"] += 1
                if key in self._inflight:
                    continue
                if len(self._inflight) >= self.max_inflight:
                    self.stats["skipped_full"] += 1
                    continue
                self._inflight[key] = self._pool.submit(self._read, key[0], key[1])
                issued += 1
        self.stats["issued"] += issued
        return issued

    def take_future(self, layer: int, expert: int) -> Future[Any] | None:
        """先読み中の Future を非ブロッキングに取り出す（未開始ならキャンセルして None、実行中・完了済みなら Future を返す）。"""
        with self._lock:
            future = self._inflight.pop((layer, expert), None)
        if future is None:
            return None
        if future.cancel():
            self.stats["cancelled"] += 1
            return None
        return future

    def take(self, layer: int, expert: int) -> Any | None:
        """先読み済みなら bytes を渡して手放す（読み途中なら終わりを待つ）。無い・失敗した時は None（呼出側が普通に読む）。"""
        with self._lock:
            future = self._inflight.pop((layer, expert), None)
        if future is None:
            return None
        if future.cancel():
            # まだ始まっていない先読みは取り消して、呼出側が自分で読む。待つと、同じ thread 群の中で読みの thread が
            # 列の後ろの先読みを待ち合う（全 thread が待ちで埋まると止まる）ので、始まっていないものは待たない。
            self.stats["cancelled"] += 1
            return None
        try:
            value = future.result()
        except Exception:  # noqa: BLE001  先読みの失敗は本番の読みに任せる（本番が失敗すれば BLOCK が上がる）
            self.stats["failed"] += 1
            return None
        self.stats["used"] += 1
        return value

    def drop_below(self, layer: int) -> None:
        """layer より前の層の先読みを捨てる（使われなかった分。読み途中のものは cancel を試み、走っていれば結果を捨てる）。"""
        with self._lock:
            stale = [self._inflight.pop(key) for key in list(self._inflight) if key[0] < layer]
        for future in stale:
            self._discard_future(future)
        self.stats["wasted"] += len(stale)

    def clear(self) -> None:
        """全部捨てる（forward の終わり・request の切替え）。"""
        with self._lock:
            stale = list(self._inflight.values())
            self._inflight.clear()
        for future in stale:
            self._discard_future(future)
        self.stats["wasted"] += len(stale)

    def pending(self) -> int:
        """持っている先読みの件数。"""
        with self._lock:
            return len(self._inflight)


__all__ = ["ExpertPrefetcher"]
