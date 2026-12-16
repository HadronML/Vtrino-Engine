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

import queue
import threading
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import numpy as np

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


@dataclass(slots=True)
class _RawPackedBlob:
    """ワーカースレッドで 1 expert を 1 本の連続 uint8 バッファへ詰めた中間表現（Metal 非接触）。"""

    buf: np.ndarray
    layout: ExpertBlobLayout
    g_f: dict[str, float]
    mx_buf: mx.array | None = None


@dataclass(slots=True)
class _MLXPackedBlob:
    """block=1 用の単一 Metal バッファ（1-blob-per-expert）と配置・global_scale。"""

    blob: mx.array
    layout: ExpertBlobLayout
    g_f: dict[str, float]


class _MLXDynamicResident(DynamicResident):
    """MLX 用の動的常駐管理: POSIX pread（numpy 取得）だけを並列 thread で行い、MLX 配列化はメインスレッドで行う。

    Metal / MLX allocator のスレッド競合を避けつつ、NVMe の並列 pread（`(file, offset)` 昇順ソート）と
    `ExpertPrefetcher` による次層先読みを安全に両立する。slot 割当・LRU 順・数値は 1 本読みと完全一致。
    """

    READ_WORKERS = 12
    _BLOB_POOL_MAX = 24
    _MX_POOL_MAX = 64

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
        blob_buf_pool: queue.SimpleQueue[np.ndarray] | None = None,
        mx_buf_pool: queue.SimpleQueue[tuple[mx.array, np.ndarray]] | None = None,
        bulk_mx_pool: queue.SimpleQueue[tuple[mx.array, np.ndarray]] | None = None,
        begin_safe_recycle: Callable[[], None] | None = None,
        finish_safe_recycle: Callable[[], None] | None = None,
        finish_bulk_recycle: Callable[[int], int] | None = None,
        end_bulk_recycle: Callable[[], None] | None = None,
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
        self._tls = threading.local()
        self._pack_blobs = pack_blobs
        self._blob_buf_pool = blob_buf_pool
        self._mx_buf_pool = mx_buf_pool
        self._bulk_mx_pool = bulk_mx_pool
        self.begin_safe_recycle = begin_safe_recycle
        self.finish_safe_recycle = finish_safe_recycle
        self._finish_bulk_recycle = finish_bulk_recycle
        self._end_bulk_recycle = end_bulk_recycle
        self._to_arrays = to_arrays
        self._default_loader = loader
        self._record_key = record_key
        self.prefetcher: ExpertPrefetcher | None = None
        if read_workers > 1:
            self.set_parallel_reads(read_workers)

    def _before_bulk_evict(self, load_count: int) -> None:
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

    def _borrow_mx_buf(self) -> tuple[mx.array, np.ndarray] | None:
        bpool = self._bulk_mx_pool
        if bpool is not None:
            try:
                return bpool.get_nowait()
            except queue.Empty:
                pass
        pool = self._mx_buf_pool
        if pool is None:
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
        if raw.mx_buf is not None:
            if (self._mx_buf_pool is not None
                    and raw.buf.flags.writeable
                    and self._mx_buf_pool.qsize() < self._MX_POOL_MAX):
                self._mx_buf_pool.put((raw.mx_buf, raw.buf))
        elif (self._blob_buf_pool is not None
              and raw.buf.flags.writeable
              and self._blob_buf_pool.qsize() < self._BLOB_POOL_MAX):
            self._blob_buf_pool.put(raw.buf)

    def _read_raw(self, layer: int, expert: int) -> Any:
        if self._pack_blobs:
            read_into = self._read_into_dict
            if read_into is not None and self.expert_bytes > 0:
                read_buf: np.ndarray | None = getattr(self._tls, "read_buf", None)
                if read_buf is None or read_buf.shape != (self.expert_bytes,):
                    read_buf = np.empty(self.expert_bytes, dtype=np.uint8)
                    self._tls.read_buf = read_buf
                raw = read_into(layer, expert, read_buf)
            else:
                raw = self._raw_getter(layer, expert)
            mx_pair = self._borrow_mx_buf()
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

    def enable_prefetch(self, *, max_inflight: int = 32) -> ExpertPrefetcher:
        """先読み（E-H18 D2）を MLX 経路で有効化する。worker は numpy 読込のみ行い、Metal 配列は作らない（32 件 ≈ 88 MB 上限）。"""
        if self._read_pool is None:
            self.set_parallel_reads(self.READ_WORKERS)
        assert self._read_pool is not None
        self.prefetcher = ExpertPrefetcher(
            self._read_raw,
            self._read_pool,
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
            return (lambda: [self._to_arrays(self._take_or_read_raw(layer, expert)) for layer, expert in keys]), (lambda: None)
        raw_out: list[Any] = [None] * len(keys)
        pref_futures: list[tuple[int, Any]] = []
        missing_idx: list[int] = []
        prefetcher = self.prefetcher
        for idx, (layer, expert) in enumerate(keys):
            if prefetcher is not None:
                pf = prefetcher.take_future(layer, expert)
                if pf is not None:
                    pref_futures.append((idx, pf))
                    continue
            missing_idx.append(idx)
        rk = self._record_key
        order = sorted(missing_idx, key=lambda i: rk(keys[i][0], keys[i][1])) if (rk is not None and len(missing_idx) >= 2) else missing_idx
        futures = [(idx, pool.submit(self._read_raw, keys[idx][0], keys[idx][1])) for idx in order]

        def _cancel() -> None:
            for _, f in futures:
                f.cancel()
            for _, f in futures:
                if not f.cancelled():
                    f.exception()
            for _, pf in pref_futures:
                pf.cancel()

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
                        layer, expert = keys[idx]
                        raw_out[idx] = self._read_raw(layer, expert)
                for idx, f in futures:
                    raw_out[idx] = f.result()
            except BaseException:
                _cancel()
                raise
            out: list[Any] = []
            for idx, raw in enumerate(raw_out):
                if raw is not None:
                    raw_out[idx] = None
                    out.append(self._to_arrays(raw))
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
            idx = missing_idx[0]
            layer, expert = keys[idx]
            raw_out[idx] = self._read_raw(layer, expert)
        elif len(missing_idx) >= 2:
            rk = self._record_key
            order = sorted(missing_idx, key=lambda i: rk(keys[i][0], keys[i][1])) if rk is not None else missing_idx
            futures = [(idx, pool.submit(self._read_raw, keys[idx][0], keys[idx][1])) for idx in order]
            try:
                for idx, f in futures:
                    raw_out[idx] = f.result()
            except BaseException:
                for _, f in futures:
                    f.cancel()
                for _, f in futures:
                    if not f.cancelled():
                        f.exception()
                raise
        out: list[Any] = []
        for idx, raw in enumerate(raw_out):
            if raw is not None:
                raw_out[idx] = None
                out.append(self._to_arrays(raw))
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
                 read_workers: int = _MLXDynamicResident.READ_WORKERS) -> None:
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
        self._dirty: dict[int, set[int]] = {}  # block → 未反映の slot（置いたが block をまだ作り直していない）
        self._vacated_blocks: set[int] = set()  # 追い出しがあった block（全 slot が空なら None 化して Metal メモリを解放）
        self.block_rebuilds = 0
        self._shapes: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] | None = None
        self._blob_buf_pool: queue.SimpleQueue[np.ndarray] = queue.SimpleQueue()
        self._mx_buf_pool: queue.SimpleQueue[tuple[mx.array, np.ndarray]] = queue.SimpleQueue()
        self._bulk_mx_pool: queue.SimpleQueue[tuple[mx.array, np.ndarray]] = queue.SimpleQueue()
        self._recycling_safe: bool = False
        self._pending_recycle: list[mx.array] = []
        # M6/M4 32GB 統一メモリ対策: pool_loader / fill 時に全件を一括読込せず max(block, 128) 件ごとに block 反映＋clear_cache する
        # （旧 block 15.2 GiB + 未反映スパイクを ~0.35 GiB 以下に抑えつつ clear_cache 回数を 4 倍削減）
        record_key: RecordKeyFn | None = getattr(get_expert, "record_key", None)
        self.resident: DynamicResident = _MLXDynamicResident(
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
            blob_buf_pool=self._blob_buf_pool if block == 1 else None,
            mx_buf_pool=self._mx_buf_pool if block == 1 else None,
            bulk_mx_pool=self._bulk_mx_pool if block == 1 else None,
            begin_safe_recycle=self.begin_safe_recycle if block == 1 else None,
            finish_safe_recycle=self.finish_safe_recycle if block == 1 else None,
            finish_bulk_recycle=self.finish_bulk_recycle if block == 1 else None,
            end_bulk_recycle=self.end_bulk_recycle if block == 1 else None,
        )

    def layer(self, layer: int) -> MLXDynamicLayer:
        """層の expert の view（Executor の `experts[layer]` に渡す）。計算は `routed_moe` が置き場から行う（ResidentLayer と同じ口）。"""
        if not 0 <= layer < self.layers:
            raise BlockError("BLOCK layer out of range")
        return MLXDynamicLayer(self, layer)

    def slots_of(self, layer: int, experts: np.ndarray) -> np.ndarray:
        """(層, expert の配列) の置き場 slot。常駐でも予備（検証 block 中の読込み）でもない expert が 1 つでもあれば BLOCK（黙って 0 にしない）。

        物理 slot の対応表（`DynamicResident.slot_of` と 1:1 同期する `_phys_slot`）は常駐と予備の両方を O(1) ベクトル引きする。
        """
        if not 0 <= layer < self.layers:
            raise BlockError("BLOCK layer out of range")
        if experts.size == 0:
            return np.empty(0, dtype=np.int64)
        if int(experts.min()) < 0 or int(experts.max()) >= self.experts:
            raise BlockError(f"BLOCK routed expert out of range: layer={layer}")
        slots: np.ndarray = self._phys_slot[layer, experts]
        if bool((slots < 0).any()):
            bad = int(experts[slots < 0][0])
            raise BlockError(f"BLOCK routed expert is not resident (dynamic cache miss): layer={layer} expert={bad}")
        return np.array(slots, dtype=np.int64, copy=False)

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
                    # val.blob は mx.array(buf) で既に実体化済み（計算グラフ無し）のため mx.eval 同期を省く
                    blk = _Block.from_blob(val.blob, val.layout, val.g_f)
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

    def _convert_arrays(self, raw: Any) -> Any:
        """numpy / tensor 辞書（または CPU パック済み blob）を MLX nvfp4 へ変換し、初回寸法との一致を検査する（メインスレッド専用）。"""
        if self.block == 1:
            if isinstance(raw, _RawPackedBlob):
                buf, layout, g_f = raw.buf, raw.layout, raw.g_f
                mx_ready = raw.mx_buf
                from_pool = mx_ready is None
            else:
                buf, layout, g_f = pack_expert_blob(raw)
                mx_ready = None
                from_pool = False
            shapes: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {
                proj: (layout.w_shapes[proj], layout.s_shapes[proj]) for proj in PROJS
            }
            if self._shapes is None:
                self._shapes = shapes
            elif shapes != self._shapes:
                raise BlockError("BLOCK dynamic expert shape differs from the store")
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

    def begin_safe_recycle(self) -> None:
        """commit_block / discard_block / pool_loader / restore 境界で追い出された Metal blob バッファの再利用回収を開始する。"""
        if self._dirty:
            self.flush()
        self._recycling_safe = True

    def finish_safe_recycle(self) -> None:
        """GPU 完了を 1 回同期してから、回収済み Metal 統一メモリバッファを worker のゼロコピー再利用プールへ渡す。"""
        self._recycling_safe = False
        if not self._pending_recycle:
            return
        pending, self._pending_recycle = self._pending_recycle, []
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
        return self._convert_arrays(self.get_expert(layer, expert))

    def _place(self, slot: int, layer: int, expert: int) -> None:
        """slot に expert を置いた印だけを付ける（block の作り直しは `blocks` を読む時にまとめて行う）。"""
        self.resident.slot_value(slot)  # 値の無い slot への place は BLOCK（従来どおり即時に検査する）
        self._phys_slot[layer, expert] = slot
        self._dirty.setdefault(slot // self.block, set()).add(slot)

    def _vacate(self, slot: int, layer: int, expert: int) -> None:
        """追い出した slot の所属 block を記録する（全 slot が空になった block は flush 時に None 化して Metal メモリを解放）。"""
        if self._phys_slot[layer, expert] == slot:
            self._phys_slot[layer, expert] = -1
        b = slot // self.block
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
