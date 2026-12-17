"""MLX 上の動的 cache の置き場（全層共有・LRU・slot 単位の書換え）。

- 規則（LRU・追い出し・保護）の正本は `routed.dynamic.DynamicResident`。ここはその hook（loader・place・vacate）で
  MLX の配列を書き換える層だけを持つ。
- 値は `RESIDENT_BLOCK` 個の slot ごとの block（`backends/mlx/resident.py` と同じ nvfp4 の形: W U32・S U8・G FP32）。
  1 slot の書換えは、その slot を含む block 1 個だけを作り直す（block 1 個分の一時複製）。
- 読込み（`get_expert`）は配布の bit のまま並べる（`expert_arrays`）。値の再量子化はしない。
- `_place` は slot の値を `DynamicResident.slot_value` から取る（E-H18 D1 以降、複数件は全件を読んでから順に置くので、
  「直前に読んだ 1 件」を当てにしない。2026-12-02 に side-channel の `_loaded` を使って別の expert を置く不具合を直した）。
  LRU の全件は読み直さない。
- E-H18（2026-12-02）: block の作り直しは計算の直前にまとめる（`_place` は slot を「未反映」に記録するだけ。`blocks` を読む時に
  未反映の block を 1 回ずつ作り直す）。1 回の読込みで同じ block に複数の slot を置いた時、従来は slot ごとに作り直していた
  （block 32 で 1 回約 4ms）。作り直した後の block の中身は slot ごとの作り直しと同じ（各 slot の値は `slot_value`、
  使われていない slot は 0）なので、計算の値は変わらない。slot の割当て（`DynamicResident`）も変えない。
- 固定 pool（`MLXResidentPool`・差分の pool 切替え）は触らない。比較用に残る。
"""

from __future__ import annotations

import collections
import math
import queue
import struct
import threading
import time
import weakref
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import numpy as np

from vtrino_engine.backends.mlx import quant as q
from vtrino_engine.backends.mlx.resident import (
    PROJS,
    RESIDENT_BLOCK,
    ExpertBlobLayout,
    _Block,
    expert_arrays,
    pack_expert_blob,
)
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.dynamic import DynamicResident, Hook, Key, Loader
from vtrino_engine.routed.prefetch import ExpertPrefetcher

ExpertGetter = Callable[[int, int], Mapping[str, Any]]
Arrays = dict[str, tuple[mx.array, mx.array, mx.array]]
RecordKeyFn = Callable[[int, int], tuple[str, int]]
ReadRawIntoFn = Callable[[int, int, np.ndarray], None]


class _PriorityPoolState:
    """ワーカーから参照される共有キュー状態（`_PriorityReadPool` への強参照を持たず GC 回収を妨げない）。"""

    __slots__ = ("active_demand", "active_prefetch", "closed", "cond", "demand_q", "max_prefetch", "prefetch_q")

    def __init__(self, max_prefetch: int) -> None:
        self.cond = threading.Condition()
        self.demand_q: collections.deque[tuple[Future[Any], Callable[..., Any], tuple[Any, ...]]] = collections.deque()
        self.prefetch_q: collections.deque[tuple[Future[Any], Callable[..., Any], tuple[Any, ...]]] = collections.deque()
        self.active_demand = 0
        self.active_prefetch = 0
        self.max_prefetch = max_prefetch
        self.closed = False


def _shutdown_pool_state(state: _PriorityPoolState) -> None:
    with state.cond:
        state.closed = True
        state.cond.notify_all()


def _priority_pool_worker(state: _PriorityPoolState) -> None:
    while True:
        is_pref = False
        fut: Future[Any] | None = None
        fn: Callable[..., Any] | None = None
        args: tuple[Any, ...] = ()
        with state.cond:
            while True:
                if state.demand_q:
                    cand_fut, cand_fn, cand_args = state.demand_q.popleft()
                    if not cand_fut.set_running_or_notify_cancel():
                        cand_fut = cand_fn = cand_args = None  # type: ignore[assignment]
                        continue
                    fut, fn, args = cand_fut, cand_fn, cand_args
                    cand_fut = cand_fn = cand_args = None  # type: ignore[assignment]
                    is_pref = False
                    state.active_demand += 1
                    break
                if (state.prefetch_q
                        and state.active_demand == 0
                        and state.active_prefetch < state.max_prefetch):
                    cand_fut, cand_fn, cand_args = state.prefetch_q.popleft()
                    if not cand_fut.set_running_or_notify_cancel():
                        cand_fut = cand_fn = cand_args = None  # type: ignore[assignment]
                        continue
                    fut, fn, args = cand_fut, cand_fn, cand_args
                    cand_fut = cand_fn = cand_args = None  # type: ignore[assignment]
                    is_pref = True
                    state.active_prefetch += 1
                    break
                if state.closed:
                    return
                state.cond.wait()
        res: Any = None
        try:
            assert fut is not None and fn is not None
            try:
                res = fn(*args)
            except BaseException as exc:  # noqa: BLE001  Future 契約どおり呼出元へ例外を伝搬
                fut.set_exception(exc)
            else:
                fut.set_result(res)
        finally:
            # 待機フレームに bound method / 配列参照を残さず GC・fd 回収を妨げない
            fut = None
            fn = None
            args = ()
            res = None
            with state.cond:
                if is_pref:
                    state.active_prefetch -= 1
                    state.cond.notify()
                else:
                    state.active_demand -= 1
                    if state.active_demand == 0 and state.prefetch_q and state.active_prefetch < state.max_prefetch:
                        state.cond.notify_all()


class _PriorityReadPool:
    """需要欠損（priority=0）を投機先読み（priority=1）より常に優先する NVMe 読込スレッドプール。

    先読みの同時実行数を `max(1, max_workers // 2)` に制限し、需要欠損の実行中は新規先読みを抑止して
    NVMe 帯域競合を防ぐ。ワーカーは遅延起動し `_PriorityPoolState` のみを保持、GC 時に `weakref.finalize` で終了する。
    """

    def __init__(self, max_workers: int, *, max_prefetch: int | None = None,
                 thread_name_prefix: str = "vtrino-mlx-read") -> None:
        self._max_workers = max(1, int(max_workers))
        self._prefix = thread_name_prefix
        default_mp = min(3, max(1, self._max_workers // 2))
        self._state = _PriorityPoolState(default_mp if max_prefetch is None else max(1, int(max_prefetch)))
        self._threads: list[threading.Thread] = []
        self._spawn_lock = threading.Lock()
        self._finalizer = weakref.finalize(self, _shutdown_pool_state, self._state)

    def _maybe_spawn_worker(self) -> None:
        if len(self._threads) >= self._max_workers:
            return
        with self._spawn_lock:
            idx = len(self._threads)
            if idx >= self._max_workers or self._state.closed:
                return
            t = threading.Thread(
                target=_priority_pool_worker,
                args=(self._state,),
                name=f"{self._prefix}-{idx}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)

    @property
    def _max_prefetch(self) -> int:
        return self._state.max_prefetch

    @_max_prefetch.setter
    def _max_prefetch(self, value: int) -> None:
        self._state.max_prefetch = max(1, int(value))

    def submit(self, fn: Callable[..., Any], /, *args: Any) -> Future[Any]:
        """需要欠損（高優先）のタスクを投入する。"""
        fut: Future[Any] = Future()
        st = self._state
        with st.cond:
            if st.closed:
                raise RuntimeError("priority read pool is shut down")
            st.demand_q.append((fut, fn, args))
            st.cond.notify()
        self._maybe_spawn_worker()
        return fut

    def submit_prefetch(self, fn: Callable[..., Any], /, *args: Any) -> Future[Any]:
        """投機先読み（低優先・需要欠損の実行中は抑止して NVMe 帯域競合を防ぐ）を投入する。"""
        fut: Future[Any] = Future()
        st = self._state
        with st.cond:
            if st.closed:
                raise RuntimeError("priority read pool is shut down")
            st.prefetch_q.append((fut, fn, args))
            if st.active_demand + st.active_prefetch < st.max_prefetch:
                st.cond.notify()
        self._maybe_spawn_worker()
        return fut

    def shutdown(self, wait: bool = True) -> None:
        _shutdown_pool_state(self._state)
        if wait:
            for t in self._threads:
                t.join()


class _PrefetchPoolAdapter:
    """`ExpertPrefetcher` へ渡す低優先 submit アダプタ。"""

    def __init__(self, pool: _PriorityReadPool) -> None:
        self._pool = pool

    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Future[Any]:
        if kwargs:
            return self._pool.submit_prefetch(lambda: fn(*args, **kwargs))
        return self._pool.submit_prefetch(fn, *args)


def _validate_raw_globals(buf: np.ndarray, layout: ExpertBlobLayout) -> dict[str, float]:
    """ディスクから直接読み込んだ生 blob の 3 つの FP32 global_scale を検査し `g_f` 辞書を返す。"""
    off_gg, off_gu, off_gd = layout.g_offsets()
    g_f: dict[str, float] = {}
    div = np.float32(q.NVFP4_GLOBAL_DIVISOR)
    for proj, goff in (("gate", off_gg), ("up", off_gu), ("down", off_gd)):
        gl_val = struct.unpack_from("<f", buf, goff)[0]
        if not math.isfinite(gl_val) or gl_val <= 0.0:
            raise BlockError("BLOCK NVFP4 global must be a finite positive FP32 scalar")
        g_f[proj] = float(np.float32(gl_val) * div)
    return g_f


def _layout_from_raw_spec(spec: Mapping[str, Any]) -> ExpertBlobLayout:
    """`loader._detect_raw_blob_spec` が返した配置辞書から `ExpertBlobLayout(g_is_raw=True)` を構築する。"""
    return ExpertBlobLayout(
        w_shapes={k: (int(v[0]), int(v[1])) for k, v in spec["w_shapes"].items()},
        s_shapes={k: (int(v[0]), int(v[1])) for k, v in spec["s_shapes"].items()},
        off_wg=int(spec["off_wg"]),
        off_sg=int(spec["off_sg"]),
        off_wu=int(spec["off_wu"]),
        off_su=int(spec["off_su"]),
        off_wd=int(spec["off_wd"]),
        off_sd=int(spec["off_sd"]),
        off_g=int(spec["off_gg"]),
        total_bytes=int(spec["total_bytes"]),
        off_gg=int(spec["off_gg"]),
        off_gu=int(spec["off_gu"]),
        off_gd=int(spec["off_gd"]),
        g_is_raw=True,
    )


ARENA_MAX_CHUNKS = 16
_ARENA_SHIFTS: tuple[int, ...] = (4, 5, 6, 7, 8, 9, 10, 11, 12)


class _ArenaPool:
    """単一固定サイズチャンク群（最大 16 本の Metal 統一メモリ配列）で全常駐・予備 expert を保持するゼロコピーアリーナ。

    - 各チャンクは `uint8[rows, slot_stride]`（`slot_stride` は 16B 整合）の連続 Metal バッファ。
    - `arena_idx` は `(chunk_id << chunk_shift) | local_row` の 1 整数で一意にアドレス指定できる。
    - チャンク確保 (`ensure_free` / `_grow_one_chunk`) はメインスレッド専用。ワーカースレッドは
      `borrow()` で空き `arena_idx` と書込み可能 `memoryview` を取得し NVMe `pread` を直接書き込む（0 回 memcpy・0 回 Metal 確保）。
    - 解放 (`release`) は GPU 同期完了後（または未使用の先読み破棄・読込エラー時）のみ行うためデータ競合しない。
    """

    def __init__(self, *, total_bytes: int, capacity: int, physical_slots: int) -> None:
        self.total_bytes = int(total_bytes)
        self.slot_stride = (self.total_bytes + 15) & ~15
        self.capacity = int(capacity)
        self.physical_slots = int(physical_slots)
        need_total = self.physical_slots + max(64, min(512, self.physical_slots // 4))
        chosen = -1
        for sh in _ARENA_SHIFTS:
            if (1 << sh) * ARENA_MAX_CHUNKS >= need_total:
                chosen = sh
                break
        if chosen < 0:
            raise ValueError(f"physical_slots={physical_slots} exceeds arena capacity")
        self.chunk_shift = chosen
        self.chunk_slots = 1 << chosen
        self.chunk_mask = self.chunk_slots - 1
        self._chunks_mx: list[mx.array] = []
        self._chunks_np: list[np.ndarray] = []
        self._row_views: list[list[mx.array | None]] = []
        self._padded_cache: list[mx.array] | None = None
        self._lock = threading.Lock()
        self._free_stack: list[int] = []
        self.allocated_slots = 0

    def free_count(self) -> int:
        with self._lock:
            return len(self._free_stack)

    def num_chunks(self) -> int:
        return len(self._chunks_mx)

    def _grow_one_chunk(self) -> bool:
        """メインスレッド専用: 新規 Metal チャンクを 1 本確保し、空き `arena_idx` を LIFO プールへ供給する。"""
        c = len(self._chunks_mx)
        if c >= ARENA_MAX_CHUNKS:
            return False
        rows = self.chunk_slots
        rem_chunks = ARENA_MAX_CHUNKS - c
        if self.allocated_slots >= self.capacity and self.chunk_slots >= 512 and rem_chunks > 2:
            # オーバーフロー枠は最小粒度（64→128→256→512）で段階確保し、32 GB Mac のピーク RAM を抑えつつ予備上限を保証する
            max_tail = (rem_chunks - 1) * self.chunk_slots
            need_cap = self.physical_slots + 256
            for cand in (64, 128, 256):
                if cand < self.chunk_slots and self.allocated_slots + cand + max_tail >= need_cap:
                    rows = cand
                    break
        chunk = mx.empty((rows, self.slot_stride), dtype=mx.uint8)
        mx.eval(chunk)
        mv = memoryview(chunk)
        if mv.readonly:
            raise RuntimeError("MLX arena chunk memoryview is readonly")
        arr_np = np.asarray(mv)
        if (
            arr_np.dtype != np.uint8
            or arr_np.shape != (rows, self.slot_stride)
            or not arr_np.flags.writeable
            or not arr_np.flags.c_contiguous
        ):
            raise RuntimeError("MLX arena chunk view is not writeable contiguous uint8")
        self._chunks_mx.append(chunk)
        self._chunks_np.append(arr_np)
        self._row_views.append([None] * rows)
        self._padded_cache = None
        base = c << self.chunk_shift
        # 逆順に積むことで初回割当は先頭から昇順・再利用は直近解放の TLB/ページ温存スロットを LIFO 優先する
        new_idxs = [base + local for local in range(rows - 1, -1, -1)]
        with self._lock:
            self._free_stack.extend(new_idxs)
        self.allocated_slots += rows
        return True

    def ensure_free(self, needed: int) -> bool:
        """メインスレッド専用: 空き `arena_idx` が最低 `needed` 個以上になるよう必要分だけチャンクを遅延確保する。"""
        while self.free_count() < needed:
            if not self._grow_one_chunk():
                return False
        return True

    def borrow(self, *, reserve_floor: int = 0) -> tuple[int, np.ndarray] | None:
        """スレッド安全: 直近解放されたホット `arena_idx` と 1-D 書込み可能 numpy view (`uint8[total_bytes]`) を LIFO 借用する。"""
        with self._lock:
            n_free = len(self._free_stack)
            if n_free == 0 or (reserve_floor > 0 and n_free <= reserve_floor):
                return None
            idx = self._free_stack.pop()
        c = idx >> self.chunk_shift
        local = idx & self.chunk_mask
        return idx, self._chunks_np[c][local, :self.total_bytes]

    def release(self, arena_idx: int) -> None:
        """スレッド安全: `arena_idx` を LIFO 空きスタックの先頭へ返却する（GPU 完了確認済みまたは未公開バッファのみ）。"""
        if arena_idx >= 0:
            with self._lock:
                self._free_stack.append(arena_idx)

    def release_many(self, arena_idxs: list[int]) -> None:
        """スレッド安全: 複数の `arena_idx` を一括で LIFO 空きスタックへ返却する。"""
        valid = [i for i in arena_idxs if i >= 0]
        if valid:
            with self._lock:
                self._free_stack.extend(valid)

    def row_view(self, arena_idx: int) -> mx.array:
        """メインスレッド専用: `arena_idx` のゼロコピー 1-D `uint8[total_bytes]` スライスを返す。"""
        c = arena_idx >> self.chunk_shift
        local = arena_idx & self.chunk_mask
        views = self._row_views[c]
        v = views[local]
        if v is None:
            v = (
                self._chunks_mx[c][local]
                if self.total_bytes == self.slot_stride
                else self._chunks_mx[c][local, :self.total_bytes]
            )
            views[local] = v
        return v

    def padded_chunks(self) -> list[mx.array]:
        """メインスレッド専用: Metal カーネル入力用に長さ `ARENA_MAX_CHUNKS`（16 本）へパディングしたチャンク配列列を返す。"""
        if not self._chunks_mx:
            raise BlockError("BLOCK arena pool has no allocated chunks")
        if self._padded_cache is None:
            pad = self._chunks_mx[0]
            self._padded_cache = list(self._chunks_mx) + [pad] * (ARENA_MAX_CHUNKS - len(self._chunks_mx))
        return self._padded_cache


@dataclass(slots=True)
class _RawPackedBlob:
    """ワーカースレッドで 1 expert を 1 本の連続 uint8 バッファへ詰めた中間表現（Metal 非接触）。"""

    buf: np.ndarray
    layout: ExpertBlobLayout
    g_f: dict[str, float]
    mx_buf: mx.array | None = None
    arena_idx: int = -1


@dataclass(slots=True)
class _MLXPackedBlob:
    """block=1 用の単一 Metal バッファ（1-blob-per-expert）と配置・global_scale。"""

    blob: mx.array
    layout: ExpertBlobLayout
    g_f: dict[str, float]
    arena_idx: int = -1


class _MLXDynamicResident(DynamicResident):
    """MLX 用の動的常駐管理: POSIX pread（numpy 取得）だけを並列 thread で行い、MLX 配列化はメインスレッドで行う。

    Metal / MLX allocator のスレッド競合を避けつつ、NVMe の並列 pread（`(file, offset)` 昇順ソート）と
    `ExpertPrefetcher` による次層先読みを安全に両立する。slot 割当・LRU 順・数値は 1 本読みと完全一致。
    """

    READ_WORKERS = 12
    _BLOB_POOL_MAX = 48
    _MX_POOL_MAX = 160
    _MX_DEMAND_RESERVE = 32

    def __init__(
        self,
        capacity: int,
        layers: int,
        experts: int,
        *,
        raw_getter: ExpertGetter,
        to_arrays: Callable[[Any], Any],
        loader: Loader,
        place: Hook,
        vacate: Hook,
        reserve_slots: int = 0,
        expert_bytes: int = 0,
        bulk_batch_size: int | None = None,
        on_bulk_batch: Callable[[], None] | None = None,
        read_workers: int = READ_WORKERS,
        record_key: RecordKeyFn | None = None,
        pack_blobs: bool = False,
        raw_layout: ExpertBlobLayout | None = None,
        read_raw_into: ReadRawIntoFn | None = None,
        blob_buf_pool: queue.SimpleQueue[np.ndarray] | None = None,
        mx_buf_pool: queue.SimpleQueue[tuple[mx.array, np.ndarray]] | None = None,
        bulk_mx_pool: queue.SimpleQueue[tuple[mx.array, np.ndarray]] | None = None,
        begin_safe_recycle: Callable[[], None] | None = None,
        finish_safe_recycle: Callable[[], None] | None = None,
        mark_recycle_gpu_synced: Callable[[], None] | None = None,
        finish_bulk_recycle: Callable[[int], int] | None = None,
        end_bulk_recycle: Callable[[], None] | None = None,
        get_arena_pool: Callable[[], _ArenaPool | None] | None = None,
        ensure_arena_free: Callable[[int], bool] | None = None,
    ) -> None:
        super().__init__(
            capacity,
            layers,
            experts,
            loader=loader,
            expert_bytes=expert_bytes,
            place=place,
            vacate=vacate,
            reserve_slots=reserve_slots,
            bulk_batch_size=bulk_batch_size,
            on_bulk_batch=on_bulk_batch,
        )
        self._raw_getter = raw_getter
        self._read_into_dict: Callable[[int, int, np.ndarray], Mapping[str, Any]] | None = getattr(
            raw_getter, "read_into_dict", None
        )
        self._raw_layout = raw_layout
        self._read_raw_into = read_raw_into
        self._tls = threading.local()
        self._pack_blobs = pack_blobs
        self._blob_buf_pool = blob_buf_pool
        self._mx_buf_pool = mx_buf_pool
        self._bulk_mx_pool = bulk_mx_pool
        self.begin_safe_recycle = begin_safe_recycle
        self.finish_safe_recycle = finish_safe_recycle
        self.mark_recycle_gpu_synced = mark_recycle_gpu_synced
        self._finish_bulk_recycle = finish_bulk_recycle
        self._end_bulk_recycle = end_bulk_recycle
        self._get_arena_pool = get_arena_pool
        self._ensure_arena_free = ensure_arena_free
        self._to_arrays = to_arrays
        self._default_loader = loader
        self._record_key = record_key
        self._residency_hb: mx.array | None = None
        self.prefetcher: ExpertPrefetcher | None = None
        if read_workers > 1:
            self.set_parallel_reads(read_workers)

    def set_parallel_reads(self, workers: int) -> None:
        """MLX 用の優先度付き並列読込プールを設定する（需要欠損が先読みを常に優先）。"""
        if type(workers) is not int or workers < 1:
            raise BlockError("BLOCK read workers must be an integer ≥ 1")
        if self._read_pool is not None:
            self._read_pool.shutdown(wait=True)
            self._read_pool = None
        self.read_workers = workers
        if workers > 1:
            self._read_pool = _PriorityReadPool(workers, thread_name_prefix="vtrino-mlx-read")  # type: ignore[assignment]

    def _touch_metal_residency(self) -> None:
        """大量読込（pool_loader 等）の純 CPU I/O 中に 1 要素の極小 Metal 評価を挟み、macOS IOGPU による
        MTLResidencySet 自動 unwire（~2 秒無操作で ~20 GiB が圧縮→次回 GPU で 3〜10 秒停止）を防ぐ。
        """
        if mx.default_device().type != mx.DeviceType.gpu:
            return
        hb = self._residency_hb
        if hb is None:
            hb = mx.zeros((1,), dtype=mx.float32)
            self._residency_hb = hb
        mx.eval(hb + 1.0)

    def _before_bulk_evict(self, load_count: int) -> None:
        if load_count >= 64:
            self._touch_metal_residency()
        if (load_count > 0 and self._pack_blobs and self._loader is self._default_loader
                and self.begin_safe_recycle is not None):
            self.begin_safe_recycle()

    def _after_bulk_evict(self, load_count: int) -> bool:
        if (load_count > 0 and self._pack_blobs and self._loader is self._default_loader
                and self._finish_bulk_recycle is not None):
            recycled = self._finish_bulk_recycle(load_count)
            return recycled >= load_count
        return False

    def _after_bulk_load(self) -> None:
        if self._end_bulk_recycle is not None:
            self._end_bulk_recycle()

    def _borrow_mx_buf(self, *, reserve_floor: int = 0) -> tuple[mx.array, np.ndarray] | None:
        if reserve_floor <= 0:
            bpool = self._bulk_mx_pool
            if bpool is not None:
                try:
                    return bpool.get_nowait()
                except queue.Empty:
                    pass
        pool = self._mx_buf_pool
        if pool is None:
            return None
        if reserve_floor > 0 and pool.qsize() <= reserve_floor:
            return None
        try:
            return pool.get_nowait()
        except queue.Empty:
            return None

    def _borrow_blob_buf(self) -> np.ndarray | None:
        pool = self._blob_buf_pool
        if pool is None:
            return None
        try:
            return pool.get_nowait()
        except queue.Empty:
            return None

    def _on_discard_raw(self, raw: Any) -> None:
        if not isinstance(raw, _RawPackedBlob):
            return
        if raw.arena_idx >= 0:
            ap = self._get_arena_pool() if self._get_arena_pool is not None else None
            if ap is not None:
                ap.release(raw.arena_idx)
            raw.arena_idx = -1
            return
        if raw.mx_buf is not None:
            if (self._mx_buf_pool is not None
                    and raw.buf.flags.writeable
                    and self._mx_buf_pool.qsize() < self._MX_POOL_MAX):
                self._mx_buf_pool.put((raw.mx_buf, raw.buf))
        elif (self._blob_buf_pool is not None
              and raw.buf.flags.writeable
              and self._blob_buf_pool.qsize() < self._BLOB_POOL_MAX):
            self._blob_buf_pool.put(raw.buf)

    def _read_raw(self, layer: int, expert: int, *, is_prefetch: bool = False) -> Any:
        if self._pack_blobs:
            reserve_floor = self._MX_DEMAND_RESERVE if is_prefetch else 0
            ap = self._get_arena_pool() if self._get_arena_pool is not None else None
            raw_layout = self._raw_layout
            read_raw_into = self._read_raw_into
            if raw_layout is not None and read_raw_into is not None:
                # ゼロコピー直接 pread 経路: NVMe から統一 Metal アリーナ（または再利用バッファ）へ 0 回 memcpy で直接読込
                if ap is not None:
                    pair = ap.borrow(reserve_floor=reserve_floor)
                    if pair is not None:
                        arena_idx, np_view = pair
                        try:
                            read_raw_into(layer, expert, np_view)
                            g_f = _validate_raw_globals(np_view, raw_layout)
                        except BaseException:
                            ap.release(arena_idx)
                            raise
                        return _RawPackedBlob(buf=np_view, layout=raw_layout, g_f=g_f, arena_idx=arena_idx)
                else:
                    mx_pair = self._borrow_mx_buf(reserve_floor=reserve_floor)
                    if mx_pair is not None:
                        mx_arr, np_view = mx_pair
                        if np_view.shape == (raw_layout.total_bytes,):
                            read_raw_into(layer, expert, np_view)
                            g_f = _validate_raw_globals(np_view, raw_layout)
                            return _RawPackedBlob(buf=np_view, layout=raw_layout, g_f=g_f, mx_buf=mx_arr)
                out_buf = self._borrow_blob_buf()
                if out_buf is None or out_buf.shape != (raw_layout.total_bytes,):
                    out_buf = np.empty(raw_layout.total_bytes, dtype=np.uint8)
                read_raw_into(layer, expert, out_buf)
                g_f = _validate_raw_globals(out_buf, raw_layout)
                return _RawPackedBlob(buf=out_buf, layout=raw_layout, g_f=g_f)
            read_into = self._read_into_dict
            if read_into is not None and self.expert_bytes > 0:
                read_buf: np.ndarray | None = getattr(self._tls, "read_buf", None)
                if read_buf is None or read_buf.shape != (self.expert_bytes,):
                    read_buf = np.empty(self.expert_bytes, dtype=np.uint8)
                    self._tls.read_buf = read_buf
                raw = read_into(layer, expert, read_buf)
            else:
                raw = self._raw_getter(layer, expert)
            if ap is not None:
                pair = ap.borrow(reserve_floor=reserve_floor)
                if pair is not None:
                    arena_idx, np_view = pair
                    try:
                        buf, layout, g_f = pack_expert_blob(raw, out_buf=np_view)
                    except BaseException:
                        ap.release(arena_idx)
                        raise
                    if buf is np_view:
                        return _RawPackedBlob(buf=buf, layout=layout, g_f=g_f, arena_idx=arena_idx)
                    ap.release(arena_idx)
                    return _RawPackedBlob(buf=buf, layout=layout, g_f=g_f)
            else:
                mx_pair = self._borrow_mx_buf(reserve_floor=reserve_floor)
                if mx_pair is not None:
                    mx_arr, np_view = mx_pair
                    buf, layout, g_f = pack_expert_blob(raw, out_buf=np_view)
                    if buf is np_view:
                        return _RawPackedBlob(buf=buf, layout=layout, g_f=g_f, mx_buf=mx_arr)
                    return _RawPackedBlob(buf=buf, layout=layout, g_f=g_f)
            out_buf = self._borrow_blob_buf()
            buf, layout, g_f = pack_expert_blob(raw, out_buf=out_buf)
            return _RawPackedBlob(buf=buf, layout=layout, g_f=g_f)
        return self._raw_getter(layer, expert)

    def _read_raw_prefetch(self, layer: int, expert: int) -> Any:
        return self._read_raw(layer, expert, is_prefetch=True)

    def enable_prefetch(self, *, max_inflight: int = 32) -> ExpertPrefetcher:
        """先読み（E-H18 D2）を MLX 経路で有効化する。低優先キューと需要予約枠で本番読込を妨げない。"""
        if self._read_pool is None:
            self.set_parallel_reads(self.READ_WORKERS)
        assert self._read_pool is not None
        pool_for_pref: Any = (
            _PrefetchPoolAdapter(self._read_pool)
            if isinstance(self._read_pool, _PriorityReadPool)
            else self._read_pool
        )
        self.prefetcher = ExpertPrefetcher(
            self._read_raw_prefetch,
            pool_for_pref,
            max_inflight=max_inflight,
            on_discard=self._on_discard_raw if self._pack_blobs else None,
        )
        return self.prefetcher

    def _take_or_read_raw(self, layer: int, expert: int) -> Any:
        prefetcher = self.prefetcher
        if prefetcher is not None:
            got = prefetcher.take(layer, expert)
            if got is not None:
                return got
        return self._read_raw(layer, expert)

    def _begin_read_values_async(self, keys: list[Key]) -> tuple[Callable[[], list[Any]], Callable[[], None]]:
        """MLX 用の非同期読込: worker thread は POSIX pread + CPU pack のみ行い、Metal 配列化はメインスレッドの wait 時に行う。

        1 件だけの欠損でも背景スレッドへ投入し、メインスレッドの shared_expert + 常駐 routed_moe の Metal 実行と重ねる。
        """
        if not keys:
            return list, (lambda: None)
        if self._loader is not self._default_loader:
            return super()._begin_read_values_async(keys)
        pool = self._read_pool
        if pool is None:
            def _sync_wait() -> list[Any]:
                if self._ensure_arena_free is not None:
                    self._ensure_arena_free(len(keys))
                return [self._to_arrays(self._take_or_read_raw(layer, expert)) for layer, expert in keys]
            return _sync_wait, (lambda: None)
        raw_out: list[Any] = [None] * len(keys)
        pref_futures: list[tuple[int, Any]] = []
        missing_idx: list[int] = []
        prefetcher = self.prefetcher
        for idx, (layer, expert) in enumerate(keys):
            if prefetcher is not None:
                pf = prefetcher.take_future(layer, expert)
                if pf is not None:
                    # まだ先読みキュー待機中（未着手）ならキャンセルして高優先の需要キューへ昇格する
                    if not pf.done() and pf.cancel():
                        missing_idx.append(idx)
                        continue
                    pref_futures.append((idx, pf))
                    continue
            missing_idx.append(idx)
        # 今層の的中済み先読みを取り出した直後に、未的中（不要）な同層・旧層の先読みを即座に破棄し NVMe 帯域競合を止める
        if prefetcher is not None and keys:
            prefetcher.drop_below(keys[0][0] + 1)
        if missing_idx and self._ensure_arena_free is not None:
            self._ensure_arena_free(len(missing_idx) + 4)
        rk = self._record_key
        order = sorted(missing_idx, key=lambda i: rk(keys[i][0], keys[i][1])) if (rk is not None and len(missing_idx) >= 2) else missing_idx
        futures = [(idx, pool.submit(self._read_raw, keys[idx][0], keys[idx][1])) for idx in order]

        def _cancel() -> None:
            for idx, r in enumerate(raw_out):
                if r is not None:
                    raw_out[idx] = None
                    self._on_discard_raw(r)
            for _, f in futures:
                f.cancel()
            for _, f in futures:
                if not f.cancelled() and f.exception() is None:
                    self._on_discard_raw(f.result())
            for _, pf in pref_futures:
                if not pf.cancel() and not pf.cancelled() and pf.exception() is None:
                    self._on_discard_raw(pf.result())

        def _wait() -> list[Any]:
            try:
                for idx, pf in pref_futures:
                    try:
                        raw_out[idx] = pf.result()
                        if prefetcher is not None:
                            prefetcher.stats["used"] += 1
                    except Exception:  # noqa: BLE001  先読み失敗は本番読みへフォールバック
                        if prefetcher is not None:
                            prefetcher.stats["failed"] += 1
                        if self._ensure_arena_free is not None:
                            self._ensure_arena_free(1)
                        layer, expert = keys[idx]
                        raw_out[idx] = self._read_raw(layer, expert)
                for idx, f in futures:
                    raw_out[idx] = f.result()
            except BaseException:
                _cancel()
                raise
            out: list[Any] = []
            try:
                for idx, raw in enumerate(raw_out):
                    if raw is not None:
                        raw_out[idx] = None
                        out.append(self._to_arrays(raw))
            except BaseException:
                for idx, r in enumerate(raw_out):
                    if r is not None:
                        raw_out[idx] = None
                        self._on_discard_raw(r)
                ap = self._get_arena_pool() if self._get_arena_pool is not None else None
                if ap is not None:
                    for item in out:
                        if isinstance(item, _MLXPackedBlob) and item.arena_idx >= 0:
                            ap.release(item.arena_idx)
                raise
            return out

        return _wait, _cancel

    def _read_values(self, keys: list[Key]) -> list[Any]:
        if not keys:
            return []
        # テスト等で _loader が差し替えられている場合は基底の経路を使う
        if self._loader is not self._default_loader:
            return super()._read_values(keys)
        pool = self._read_pool
        if pool is None or len(keys) < 2:
            if self._ensure_arena_free is not None:
                self._ensure_arena_free(len(keys))
            return [self._to_arrays(self._take_or_read_raw(layer, expert)) for layer, expert in keys]
        # 先読み済みを先に回収し、未取得分だけ (file, offset) 昇順で並列 pread（block=1 は CPU パックも並列実行）
        raw_out: list[Any] = [None] * len(keys)
        missing_idx: list[int] = []
        prefetcher = self.prefetcher
        for idx, (layer, expert) in enumerate(keys):
            got = prefetcher.take(layer, expert) if prefetcher is not None else None
            if got is not None:
                raw_out[idx] = got
            else:
                missing_idx.append(idx)
        if len(missing_idx) == 1:
            if self._ensure_arena_free is not None:
                self._ensure_arena_free(1)
            idx = missing_idx[0]
            layer, expert = keys[idx]
            try:
                raw_out[idx] = self._read_raw(layer, expert)
            except BaseException:
                for i2, r in enumerate(raw_out):
                    if r is not None:
                        raw_out[i2] = None
                        self._on_discard_raw(r)
                raise
        elif len(missing_idx) >= 2:
            ap = self._get_arena_pool() if self._get_arena_pool is not None else None
            if ap is not None and self._ensure_arena_free is not None:
                self._ensure_arena_free(len(missing_idx))
            elif (self._in_bulk_pool and self._pack_blobs and self._raw_layout is not None
                    and self._read_raw_into is not None and self._bulk_mx_pool is not None):
                # 初回 bulk fill（recycled=False）でもメインスレッドで mx.empty 統一メモリを一括確保し、
                # ワーカースレッドが 0 回 memcpy で直接 NVMe pread できるようにする（起動時 15 GiB memcpy 排除）。
                deficit = len(missing_idx) - self._bulk_mx_pool.qsize()
                if deficit > 0:
                    sz = self._raw_layout.total_bytes
                    fresh = [mx.empty((sz,), dtype=mx.uint8) for _ in range(deficit)]
                    mx.eval(*fresh)
                    for arr in fresh:
                        try:
                            mv = memoryview(arr)
                            if not mv.readonly:
                                view = np.asarray(mv)
                                if view.dtype == np.uint8 and view.ndim == 1 and view.flags.writeable and view.flags.c_contiguous:
                                    self._bulk_mx_pool.put((arr, view))
                        except (BufferError, TypeError, ValueError):
                            pass
            rk = self._record_key
            order = sorted(missing_idx, key=lambda i: rk(keys[i][0], keys[i][1])) if rk is not None else missing_idx
            futures = [(idx, pool.submit(self._read_raw, keys[idx][0], keys[idx][1])) for idx in order]
            keepalive = len(missing_idx) >= 64
            last_hb = time.monotonic() if keepalive else 0.0
            try:
                for idx, f in futures:
                    raw_out[idx] = f.result()
                    if keepalive:
                        now = time.monotonic()
                        if now - last_hb >= 0.4:
                            self._touch_metal_residency()
                            last_hb = now
            except BaseException:
                for i2, r in enumerate(raw_out):
                    if r is not None:
                        raw_out[i2] = None
                        self._on_discard_raw(r)
                for _, f in futures:
                    f.cancel()
                for _, f in futures:
                    if not f.cancelled() and f.exception() is None:
                        self._on_discard_raw(f.result())
                raise
            if keepalive:
                self._touch_metal_residency()
        out: list[Any] = []
        try:
            for idx, raw in enumerate(raw_out):
                if raw is not None:
                    raw_out[idx] = None
                    out.append(self._to_arrays(raw))
        except BaseException:
            for i2, r in enumerate(raw_out):
                if r is not None:
                    raw_out[i2] = None
                    self._on_discard_raw(r)
            ap = self._get_arena_pool() if self._get_arena_pool is not None else None
            if ap is not None:
                for item in out:
                    if isinstance(item, _MLXPackedBlob) and item.arena_idx >= 0:
                        ap.release(item.arena_idx)
            raise
        return out


class MLXDynamicLayer(Mapping[int, Any]):
    """動的置き場の1層の view（`ResidentLayer` と同じ口: `pool`・`layer`・`len`）。計算は `routed_moe` が置き場から行う。

    `pool` は `MLXDynamicStore` 自身（`slots_of`・`block`・`blocks` を持つ）。expert の値は持たない（二重持ちを作らない）。
    `__getitem__` は BLOCK（値は MLX の置き場だけにある。元の dict を黙って返さない）。
    """

    def __init__(self, pool: MLXDynamicStore, layer: int) -> None:
        """置き場と層を保持する（値は複製しない）。"""
        self.pool, self._layer = pool, layer

    @property
    def layer(self) -> int:
        """この view の層（0 始まり）。"""
        return self._layer

    def __len__(self) -> int:
        """層の expert 数（配布の寸法）。"""
        return self.pool.experts

    def __iter__(self) -> Iterator[int]:
        """expert ID を昇順に返す。"""
        return iter(range(self.pool.experts))

    def __getitem__(self, expert: int) -> Any:
        """値は MLX の置き場だけにあるので BLOCK する（routed_moe を使う）。"""
        raise BlockError("BLOCK dynamic expert values are held only by the MLX store (use routed_moe)")


class MLXDynamicStore:
    """MLX の動的 cache の置き場。`resident` は LRU（正本は DynamicResident）。値は slot 単位の block。"""

    def __init__(self, *, capacity: int, layers: int, experts: int, get_expert: ExpertGetter,
                 block: int = RESIDENT_BLOCK, reserve_slots: int = 0, expert_bytes: int = 0,
                 read_workers: int = _MLXDynamicResident.READ_WORKERS,
                 use_arena: bool | None = None) -> None:
        """寸法を検査し、LRU の hook を結ぶ。block 配列は最初の書込みで作る（空の置き場は作らない）。

        物理 slot は capacity（常駐）＋ reserve_slots（検証 block の予備）。配列の寸法は物理 slot 数で作る。
        expert_bytes は 1 expert の bytes（読込みの計上。0 は観測を捨てる既定で、loader は実寸を渡す）。
        """
        if type(block) is not int or block < 1:
            raise BlockError("BLOCK dynamic store block size must be a positive int")
        if type(capacity) is not int or capacity < 1:
            raise BlockError("BLOCK dynamic store capacity must be a positive int")
        if type(expert_bytes) is not int or expert_bytes < 0:
            raise BlockError("BLOCK dynamic store expert_bytes must be an integer ≥ 0")
        self.capacity, self.layers, self.experts = capacity, layers, experts
        self.reserve_slots = reserve_slots
        self.physical_slots = capacity + reserve_slots
        self.block = block
        self.get_expert = get_expert
        self.n_blocks = -(-self.physical_slots // block)
        self._blocks: list[_Block | None] = [None] * self.n_blocks
        self._phys_slot: np.ndarray = np.full((layers, experts), -1, dtype=np.int64)
        self._slot_arena: np.ndarray = np.full(self.physical_slots, -1, dtype=np.int32)
        self._key_arena: np.ndarray = np.full((layers, experts), -1, dtype=np.int32)
        self._dirty: dict[int, set[int]] = {}  # block → 未反映の slot（置いたが block をまだ作り直していない）
        self._vacated_blocks: set[int] = set()  # 追い出しがあった block（全 slot が空なら None 化して Metal メモリを解放）
        self.block_rebuilds = 0
        self._shapes: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] | None = None
        self._blob_buf_pool: queue.SimpleQueue[np.ndarray] = queue.SimpleQueue()
        self._mx_buf_pool: queue.SimpleQueue[tuple[mx.array, np.ndarray]] = queue.SimpleQueue()
        self._bulk_mx_pool: queue.SimpleQueue[tuple[mx.array, np.ndarray]] = queue.SimpleQueue()
        self._recycling_safe: bool = False
        self._recycle_gpu_synced: bool = False
        self._pending_recycle: list[mx.array] = []
        self._pending_recycle_arena: list[int] = []
        self._gpu_mask_ver: int = -1
        self._gpu_mask_mx: mx.array | None = None
        self._gpu_slot_ver: int = -1
        self._gpu_slot_mx: mx.array | None = None
        # M6/M4 32GB 統一メモリ対策: pool_loader / fill 時に全件を一括読込せず max(block, 128) 件ごとに block 反映＋clear_cache する
        # （旧 block 15.2 GiB + 未反映スパイクを ~0.35 GiB 以下に抑えつつ clear_cache 回数を 4 倍削減）
        record_key: RecordKeyFn | None = getattr(get_expert, "record_key", None)
        raw_spec: Mapping[str, Any] | None = getattr(get_expert, "raw_blob_spec", None)
        read_raw_into: ReadRawIntoFn | None = getattr(get_expert, "read_raw_into", None)
        self._raw_layout: ExpertBlobLayout | None = (
            _layout_from_raw_spec(raw_spec)
            if (block == 1 and raw_spec is not None and callable(read_raw_into))
            else None
        )
        self._read_raw_into: ReadRawIntoFn | None = read_raw_into if self._raw_layout is not None else None
        is_gpu = mx.default_device().type == mx.DeviceType.gpu
        want_arena = (
            (block == 1 and self._raw_layout is not None and is_gpu)
            if use_arena is None
            else (bool(use_arena) and block == 1 and is_gpu)
        )
        self._arena_enabled: bool = want_arena
        self._arena_pool: _ArenaPool | None = None
        self._arena_layout: ExpertBlobLayout | None = None
        if self._arena_enabled and self._raw_layout is not None:
            try:
                self._arena_pool = _ArenaPool(
                    total_bytes=self._raw_layout.total_bytes,
                    capacity=self.capacity,
                    physical_slots=self.physical_slots,
                )
                self._arena_layout = self._raw_layout
            except ValueError:
                self._arena_enabled = False
                self._arena_pool = None
        self._mlx_resident = _MLXDynamicResident(
            capacity,
            layers,
            experts,
            raw_getter=get_expert,
            to_arrays=self._convert_arrays,
            loader=self._read,
            place=self._place,
            vacate=self._vacate,
            reserve_slots=reserve_slots,
            expert_bytes=expert_bytes,
            bulk_batch_size=max(block, 128),
            on_bulk_batch=self._flush_bulk_batch,
            read_workers=read_workers,
            record_key=record_key,
            pack_blobs=(block == 1),
            raw_layout=self._raw_layout,
            read_raw_into=self._read_raw_into,
            blob_buf_pool=self._blob_buf_pool if block == 1 else None,
            mx_buf_pool=self._mx_buf_pool if block == 1 else None,
            bulk_mx_pool=self._bulk_mx_pool if block == 1 else None,
            begin_safe_recycle=self.begin_safe_recycle if block == 1 else None,
            finish_safe_recycle=self.finish_safe_recycle if block == 1 else None,
            mark_recycle_gpu_synced=self.mark_recycle_gpu_synced if block == 1 else None,
            finish_bulk_recycle=self.finish_bulk_recycle if block == 1 else None,
            end_bulk_recycle=self.end_bulk_recycle if block == 1 else None,
            get_arena_pool=(lambda: self._arena_pool) if self._arena_enabled else None,
            ensure_arena_free=self._ensure_arena_free if self._arena_enabled else None,
        )
        self.resident: DynamicResident = self._mlx_resident

    def layer(self, layer: int) -> MLXDynamicLayer:
        """層の expert の view（Executor の `experts[layer]` に渡す）。計算は `routed_moe` が置き場から行う（ResidentLayer と同じ口）。"""
        if not 0 <= layer < self.layers:
            raise BlockError("BLOCK layer out of range")
        return MLXDynamicLayer(self, layer)

    def _resident_table_version(self) -> int:
        """常駐集合（`_flat_res` / `_key_arena` の常駐分）の単調増加版数（検証 block の予備追加では変化しない）。"""
        return self.resident.mutations - self.resident.reserve_count()

    def resident_mask_gpu(self) -> mx.array:
        """全層常駐マスク `uint8[layers, experts]`（24 KB）を Metal GPU へキャッシュして返す（block 中は不変）。"""
        ver = self._resident_table_version()
        if self._gpu_mask_mx is None or self._gpu_mask_ver != ver:
            flat_res = self.resident._flat_res
            self._gpu_mask_mx = mx.array(flat_res.reshape(self.layers, self.experts).astype(np.uint8, copy=False))
            self._gpu_mask_ver = ver
        return self._gpu_mask_mx

    def slot_table_gpu(self) -> mx.array | None:
        """全層常駐アリーナ索引表 `int32[layers, experts]`（常駐は `arena_idx >= 0`・非常駐は `-1`）を返す（検証 block 中は不変）。"""
        ap = self._arena_pool
        if ap is None or ap.num_chunks() == 0:
            return None
        self._recycle_gpu_synced = False
        ver = self._resident_table_version()
        if self._gpu_slot_mx is None or self._gpu_slot_ver != ver:
            flat_res = self.resident._flat_res.reshape(self.layers, self.experts)
            tbl = np.where(flat_res, self._key_arena, -1).astype(np.int32, copy=False)
            self._gpu_slot_mx = mx.array(tbl)
            self._gpu_slot_ver = ver
        return self._gpu_slot_mx

    def arena_info(self) -> tuple[list[mx.array], int, int, ExpertBlobLayout] | None:
        """統一 Metal アリーナの `(chunks16, chunk_shift, slot_stride, layout)` を返す（未有効時は None）。"""
        ap = self._arena_pool
        lay = self._arena_layout
        if ap is None or lay is None or ap.num_chunks() == 0:
            return None
        self._recycle_gpu_synced = False
        return (ap.padded_chunks(), ap.chunk_shift, ap.slot_stride, lay)

    def arena_slots_of(self, layer: int, experts: np.ndarray, *, trusted: bool = False) -> np.ndarray:
        """(層, expert の配列) の `arena_idx` (`int32`) を返す（常駐・予備の両方を O(1) 参照、未配置は BLOCK）。"""
        self._recycle_gpu_synced = False
        if not 0 <= layer < self.layers:
            raise BlockError("BLOCK layer out of range")
        if experts.size == 0:
            return np.empty(0, dtype=np.int32)
        if not trusted and (int(experts.min()) < 0 or int(experts.max()) >= self.experts):
            raise BlockError(f"BLOCK routed expert out of range: layer={layer}")
        idxs: np.ndarray = self._key_arena[layer, experts]
        if bool((idxs < 0).any()):
            bad = int(experts[idxs < 0][0])
            raise BlockError(f"BLOCK routed expert is not in arena (dynamic cache miss): layer={layer} expert={bad}")
        return idxs if idxs.dtype == np.int32 else np.array(idxs, dtype=np.int32, copy=False)

    def slots_of(self, layer: int, experts: np.ndarray, *, trusted: bool = False) -> np.ndarray:
        """(層, expert の配列) の置き場 slot。常駐でも予備（検証 block 中の読込み）でもない expert が 1 つでもあれば BLOCK（黙って 0 にしない）。

        物理 slot の対応表（`DynamicResident.slot_of` と 1:1 同期する `_phys_slot`）は常駐と予備の両方を O(1) ベクトル引きする。
        """
        self._recycle_gpu_synced = False
        if not 0 <= layer < self.layers:
            raise BlockError("BLOCK layer out of range")
        if experts.size == 0:
            return np.empty(0, dtype=np.int64)
        if not trusted and (int(experts.min()) < 0 or int(experts.max()) >= self.experts):
            raise BlockError(f"BLOCK routed expert out of range: layer={layer}")
        slots: np.ndarray = self._phys_slot[layer, experts]
        if bool((slots < 0).any()):
            bad = int(experts[slots < 0][0])
            raise BlockError(f"BLOCK routed expert is not resident (dynamic cache miss): layer={layer} expert={bad}")
        return slots if slots.dtype == np.int64 else np.array(slots, dtype=np.int64, copy=False)

    @property
    def blocks(self) -> list[_Block | None]:
        """計算に使う block の列。未反映の slot があれば、先にその block を作り直す（読む側は常に最新の中身を見る）。"""
        if self._dirty:
            self.flush()
        return self._blocks

    def _flush_bulk_batch(self) -> None:
        """大量読込（fill / pool_loader）のバッチ境界で未反映 block を反映し、解放済み Metal バッファを OS へ返す。"""
        self.flush()
        mx.clear_cache()

    def flush(self) -> int:
        """未反映の slot を含む block を 1 回ずつ作り直す。全 slot が空になった block は None 化して解放する。作り直した block 数を返す。"""
        dirty, self._dirty = self._dirty, {}
        vacated, self._vacated_blocks = self._vacated_blocks, set()
        for b in vacated:
            if b not in dirty and self._blocks[b] is not None:
                base = b * self.block
                if not any(self.resident.has_value(slot) for slot in range(base, base + self.block_len(b))):
                    self._blocks[b] = None
        if not dirty:
            return 0
        rebuilt = 0
        if self.block == 1:
            # block=1 単一 blob 高速経路: 1 expert = 1 Metal バッファで mx.eval を 1 回だけ行い、GPU→CPU 同期を省く
            if self._shapes is None:
                raise BlockError("BLOCK dynamic store has no expert shape yet")
            to_eval: list[mx.array] = []
            legacy_blks: list[_Block] = []
            for b in sorted(dirty):
                if not self.resident.has_value(b):
                    self._blocks[b] = None
                    continue
                val = self.resident.slot_value(b)
                if isinstance(val, _MLXPackedBlob):
                    # val.blob は mx.array(buf) またはアリーナ view で既に実体化済み（計算グラフ無し）のため mx.eval 同期を省く
                    blk = _Block.from_blob(val.blob, val.layout, val.g_f, arena_idx=val.arena_idx)
                else:
                    w: dict[str, mx.array] = {}
                    s: dict[str, mx.array] = {}
                    g: dict[str, mx.array] = {}
                    for proj in PROJS:
                        wshape, sshape = self._shapes[proj]
                        rw_, rs_, rg_ = val[proj]
                        w[proj] = rw_.reshape((1,) + wshape)
                        s[proj] = rs_.reshape((1,) + sshape)
                        g[proj] = rg_.reshape(1)
                        to_eval.extend((w[proj], s[proj], g[proj]))
                    blk = _Block(w, s, g)
                    legacy_blks.append(blk)
                self._blocks[b] = blk
                self.block_rebuilds += 1
                rebuilt += 1
                self.resident.settle_value(b)
            if to_eval:
                mx.eval(*to_eval)
                for blk in legacy_blks:
                    blk.g_f = {proj: float(np.asarray(blk.g[proj]).reshape(-1)[0]) for proj in PROJS}
            return rebuilt
        for b in sorted(dirty):
            base = b * self.block
            live = {slot for slot in range(base, base + self.block_len(b)) if self.resident.has_value(slot)}
            if not live:
                self._blocks[b] = None
                continue
            fresh = {slot: self.resident.slot_value(slot) for slot in sorted(dirty[b]) if slot in live}
            new_block = self._rebuild(b, self._block_rows(b, fresh, live))
            self._blocks[b] = new_block
            self.block_rebuilds += 1
            rebuilt += 1
            for slot in fresh:
                self.resident.settle_value(slot)  # E-H19: block へ移した値を手放す（unified memory で二重に持たない）
        return rebuilt

    def block_len(self, b: int) -> int:
        """block b の行数（最後の block は capacity までの端数）。"""
        return min(self.block, self.physical_slots - b * self.block)

    def _drain_pending_arena(self, *, already_synced: bool = False) -> int:
        if not self._pending_recycle_arena:
            return 0
        pending, self._pending_recycle_arena = self._pending_recycle_arena, []
        if not already_synced:
            mx.synchronize()
        ap = self._arena_pool
        if ap is not None:
            ap.release_many(pending)
        return len(pending)

    def _ensure_arena_free(self, needed: int) -> bool:
        ap = self._arena_pool
        if ap is None:
            return False
        if (
            self._pending_recycle_arena
            and not self._recycling_safe
            and (ap.free_count() < needed or len(self._pending_recycle_arena) >= 32)
        ):
                synced = self._recycle_gpu_synced
                self._recycle_gpu_synced = False
                self._drain_pending_arena(already_synced=synced)
        return ap.ensure_free(needed)

    def _convert_arrays(self, raw: Any) -> Any:
        """numpy / tensor 辞書（または CPU パック済み blob）を MLX nvfp4 へ変換し、初回寸法との一致を検査する（メインスレッド専用）。"""
        if self.block == 1:
            if isinstance(raw, _RawPackedBlob):
                buf, layout, g_f = raw.buf, raw.layout, raw.g_f
                mx_ready = raw.mx_buf
                arena_idx = raw.arena_idx
                from_pool = mx_ready is None and arena_idx < 0
            else:
                buf, layout, g_f = pack_expert_blob(raw)
                mx_ready = None
                arena_idx = -1
                from_pool = False
            if layout is not self._raw_layout or self._shapes is None:
                shapes: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {
                    proj: (layout.w_shapes[proj], layout.s_shapes[proj]) for proj in PROJS
                }
                if self._shapes is None:
                    self._shapes = shapes
                elif shapes != self._shapes:
                    if arena_idx >= 0 and self._arena_pool is not None:
                        self._arena_pool.release(arena_idx)
                    raise BlockError("BLOCK dynamic expert shape differs from the store")
            if self._arena_enabled:
                ap = self._arena_pool
                if ap is None:
                    try:
                        ap = _ArenaPool(
                            total_bytes=layout.total_bytes,
                            capacity=self.capacity,
                            physical_slots=self.physical_slots,
                        )
                        self._arena_pool = ap
                        self._arena_layout = layout
                    except ValueError:
                        self._arena_enabled = False
                        ap = None
                if ap is not None:
                    if self._arena_layout is None:
                        self._arena_layout = layout
                    if arena_idx < 0:
                        if not self._ensure_arena_free(1):
                            raise BlockError("BLOCK arena pool exhausted")
                        pair = ap.borrow()
                        if pair is None:
                            raise BlockError("BLOCK arena pool exhausted")
                        arena_idx, np_view = pair
                        np_view[:] = buf
                        if from_pool and buf.flags.writeable and self._blob_buf_pool.qsize() < _MLXDynamicResident._BLOB_POOL_MAX:
                            self._blob_buf_pool.put(buf)
                    return _MLXPackedBlob(blob=ap.row_view(arena_idx), layout=layout, g_f=g_f, arena_idx=arena_idx)
            if mx_ready is not None:
                # ワーカースレッドが再利用済み Metal 統一メモリバッファへゼロコピー書込み済み
                return _MLXPackedBlob(blob=mx_ready, layout=layout, g_f=g_f)
            blob_arr = mx.array(buf)
            if from_pool and buf.flags.writeable and self._blob_buf_pool.qsize() < _MLXDynamicResident._BLOB_POOL_MAX:
                self._blob_buf_pool.put(buf)
            return _MLXPackedBlob(blob=blob_arr, layout=layout, g_f=g_f)
        arrays = expert_arrays(raw)
        shapes = {proj: (tuple(w.shape), tuple(s.shape)) for proj, (w, s, _g) in arrays.items()}
        if self._shapes is None:
            self._shapes = shapes
        elif shapes != self._shapes:
            raise BlockError("BLOCK dynamic expert shape differs from the store")
        return arrays

    def mark_recycle_gpu_synced(self) -> None:
        """検証 forward の完了直後（drafter 非同期投入の前）に GPU 完了を確定し、直後の `finish_safe_recycle` が drafter 完了を待つのを防ぐ。

        `slots_of` / `slot_table_gpu` / `arena_info` が呼ばれた瞬間に自動的にクリアされるため、
        target の routed_moe が in-flight な状態で同期が省かれることは構造上あり得ない。
        """
        mx.synchronize()
        self._recycle_gpu_synced = True

    def begin_safe_recycle(self) -> None:
        """commit_block / discard_block / pool_loader / restore 境界で追い出された Metal blob バッファの再利用回収を開始する。"""
        if self._dirty:
            self.flush()
        self._recycling_safe = True

    def finish_safe_recycle(self) -> None:
        """GPU 完了を保証してから、回収済み Metal 統一メモリバッファを worker のゼロコピー再利用プールへ渡す。"""
        self._recycling_safe = False
        already_synced = self._recycle_gpu_synced
        self._recycle_gpu_synced = False
        if self._pending_recycle_arena:
            self._drain_pending_arena(already_synced=already_synced)
            already_synced = True
        if not self._pending_recycle:
            return
        pending, self._pending_recycle = self._pending_recycle, []
        if not already_synced:
            mx.synchronize()
        cap = _MLXDynamicResident._MX_POOL_MAX
        for arr in pending:
            if self._mx_buf_pool.qsize() >= cap:
                break
            try:
                mv = memoryview(arr)
                if not mv.readonly:
                    view = np.asarray(mv)
                    if view.dtype == np.uint8 and view.ndim == 1 and view.flags.writeable and view.flags.c_contiguous:
                        self._mx_buf_pool.put((arr, view))
            except (BufferError, TypeError, ValueError):
                pass

    def finish_bulk_recycle(self, limit: int) -> int:
        """大量入替え（pool_loader / restore）で追い出した既ワイヤ済み Metal バッファを最大 `limit` 本ゼロコピー再利用へ回す。

        既存 MTLBuffer を解放・再割当しないことで macOS Metal の MTLResidencySet 再ワイヤ停止（4〜7 秒）と
        mx.array メモリコピーを丸ごと省く。余剰バッファは即座に解放してメモリ上限を守る。
        """
        self._recycling_safe = False
        if self._arena_pool is not None:
            synced = self._recycle_gpu_synced
            self._recycle_gpu_synced = False
            self._drain_pending_arena(already_synced=synced)
            self._arena_pool.ensure_free(limit)
            return min(limit, self._arena_pool.free_count())
        if not self._pending_recycle:
            return 0
        pending, self._pending_recycle = self._pending_recycle, []
        mx.synchronize()
        count = 0
        dropped = False
        for arr in pending:
            if count >= limit:
                dropped = True
                break
            try:
                mv = memoryview(arr)
                if not mv.readonly:
                    view = np.asarray(mv)
                    if view.dtype == np.uint8 and view.ndim == 1 and view.flags.writeable and view.flags.c_contiguous:
                        self._bulk_mx_pool.put((arr, view))
                        count += 1
                        continue
            except (BufferError, TypeError, ValueError):
                pass
            dropped = True
        del pending
        if dropped or self._vacated_blocks:
            self.flush()
            if dropped:
                mx.clear_cache()
        return count

    def end_bulk_recycle(self) -> None:
        """大量入替えの終了時に未消費の bulk 再利用バッファを上限内に収めて解放し、未反映 block を確定する。"""
        self._recycling_safe = False
        if self._pending_recycle_arena:
            self._drain_pending_arena(already_synced=False)
        self._pending_recycle.clear()
        cap = _MLXDynamicResident._MX_POOL_MAX
        freed = False
        while True:
            try:
                item = self._bulk_mx_pool.get_nowait()
            except queue.Empty:
                break
            if self._mx_buf_pool.qsize() < cap:
                self._mx_buf_pool.put(item)
            else:
                freed = True
        if self._dirty or self._vacated_blocks:
            self.flush()
        if freed:
            mx.clear_cache()

    def _read(self, layer: int, expert: int) -> Any:
        """配布の expert を nvfp4 の形で読む。寸法は最初の expert で決め、以後は一致を検査する。"""
        if self.block == 1 and self._raw_layout is not None and self._read_raw_into is not None:
            if self._arena_pool is not None:
                self._ensure_arena_free(1)
            return self._convert_arrays(self._mlx_resident._read_raw(layer, expert))
        return self._convert_arrays(self.get_expert(layer, expert))

    def _place(self, slot: int, layer: int, expert: int) -> None:
        """slot に expert を置いた印だけを付ける（block の作り直しは `blocks` を読む時にまとめて行う）。"""
        val = self.resident.slot_value(slot)  # 値の無い slot への place は BLOCK（従来どおり即時に検査する）
        self._phys_slot[layer, expert] = slot
        if isinstance(val, _MLXPackedBlob) and val.arena_idx >= 0:
            self._slot_arena[slot] = val.arena_idx
            self._key_arena[layer, expert] = val.arena_idx
        self._dirty.setdefault(slot // self.block, set()).add(slot)

    def _vacate(self, slot: int, layer: int, expert: int) -> None:
        """追い出した slot の所属 block を記録する（全 slot が空になった block は flush 時に None 化して Metal メモリを解放）。"""
        if self._phys_slot[layer, expert] == slot:
            self._phys_slot[layer, expert] = -1
        b = slot // self.block
        if self._arena_pool is not None:
            old_idx = int(self._slot_arena[slot])
            self._slot_arena[slot] = -1
            if old_idx >= 0 and self._key_arena[layer, expert] == old_idx:
                self._key_arena[layer, expert] = -1
            self._dirty.pop(b, None)
            self._blocks[b] = None
            if old_idx >= 0:
                self._pending_recycle_arena.append(old_idx)
            return
        if self._recycling_safe and self.block == 1:
            self._dirty.pop(b, None)
            old = self._blocks[b]
            if old is not None and old.blob is not None and old.blob.dtype == mx.uint8 and old.blob.ndim == 1:
                self._blocks[b] = None
                self._pending_recycle.append(old.blob)
                return
        self._vacated_blocks.add(b)

    def _block_rows(self, b: int, fresh: dict[int, Arrays], live: set[int]) -> dict[int, Arrays]:
        """block b の行。今使われている slot のうち、未反映でないものは旧 block から切り出して引き継ぎ（同じ bit）、
        未反映の slot（fresh）は置いた値。使われていない slot は引き継がない（参照されず、残すと旧い値が増え続けるため）。
        """
        rows: dict[int, Arrays] = {}
        old = self._blocks[b]
        if old is not None:
            for slot in live:
                if slot not in fresh:
                    i = slot % self.block
                    rows[i] = {proj: (old.w[proj][i:i + 1], old.s[proj][i:i + 1], old.g[proj][i:i + 1]) for proj in PROJS}
        for slot, value in fresh.items():
            rows[slot % self.block] = value
        return rows

    def _rebuild(self, b: int, rows: dict[int, Arrays]) -> _Block:
        """block b を作る。書込みの無い行は 0（参照されない）。shape は `_read` で検査済み。"""
        if self._shapes is None:
            raise BlockError("BLOCK dynamic store has no expert shape yet")
        length = self.block_len(b)
        w: dict[str, mx.array] = {}
        s: dict[str, mx.array] = {}
        g: dict[str, mx.array] = {}
        for proj in PROJS:
            wshape, sshape = self._shapes[proj]
            wp, sp, gp = [], [], []
            for i in range(length):
                if i in rows:
                    rw_, rs_, rg_ = rows[i][proj]
                    wp.append(rw_.reshape((1,) + wshape))
                    sp.append(rs_.reshape((1,) + sshape))
                    gp.append(rg_.reshape(1))
                else:
                    wp.append(mx.zeros((1,) + wshape, dtype=mx.uint32))
                    sp.append(mx.zeros((1,) + sshape, dtype=mx.uint8))
                    gp.append(mx.zeros((1,), dtype=mx.float32))
            w[proj] = mx.concatenate(wp, axis=0)
            s[proj] = mx.concatenate(sp, axis=0)
            g[proj] = mx.concatenate(gp, axis=0)
        block = _Block(w, s, g)
        mx.eval(*w.values(), *s.values(), *g.values())
        return block

    def slot_arrays(self, slot: int) -> Arrays:
        """slot の配列（検査用）。書かれていない slot は BLOCK（参照されない値を読まない）。"""
        if not 0 <= slot < self.physical_slots:
            raise BlockError("BLOCK slot out of range")
        blk = self.blocks[slot // self.block]
        if blk is None:
            raise BlockError("BLOCK slot block is empty")
        i = slot % self.block
        return {proj: (blk.w[proj][i], blk.s[proj][i], blk.g[proj][i:i + 1]) for proj in PROJS}


__all__ = ["MLXDynamicStore"]
