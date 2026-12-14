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

    READ_WORKERS = 8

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
        self._pack_blobs = pack_blobs
        self._to_arrays = to_arrays
        self._default_loader = loader
        self._record_key = record_key
        self.prefetcher: ExpertPrefetcher | None = None
        if read_workers > 1:
            self.set_parallel_reads(read_workers)

    def _read_raw(self, layer: int, expert: int) -> Any:
        raw = self._raw_getter(layer, expert)
        if self._pack_blobs:
            buf, layout, g_f = pack_expert_blob(raw)
            return _RawPackedBlob(buf=buf, layout=layout, g_f=g_f)
        return raw

    def enable_prefetch(self, *, max_inflight: int = 32) -> ExpertPrefetcher:
        """先読み（E-H18 D2）を MLX 経路で有効化する。worker は numpy 読込のみ行い、Metal 配列は作らない（32 件 ≈ 88 MB 上限）。"""
        if self._read_pool is None:
            self.set_parallel_reads(self.READ_WORKERS)
        assert self._read_pool is not None
        self.prefetcher = ExpertPrefetcher(self._read_raw, self._read_pool, max_inflight=max_inflight)
        return self.prefetcher

    def _take_or_read_raw(self, layer: int, expert: int) -> Any:
        prefetcher = self.prefetcher
        if prefetcher is not None:
            got = prefetcher.take(layer, expert)
            if got is not None:
                return got
        return self._read_raw(layer, expert)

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
        self._dirty: dict[int, set[int]] = {}  # block → 未反映の slot（置いたが block をまだ作り直していない）
        self._vacated_blocks: set[int] = set()  # 追い出しがあった block（全 slot が空なら None 化して Metal メモリを解放）
        self.block_rebuilds = 0
        self._shapes: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] | None = None
        # M6 32GB 統一メモリ対策: pool_loader / fill 時に全件を一括読込せず max(block, 32) 件ごとに block 反映＋clear_cache する
        # （旧 block 15.2 GiB + 未反映 2,500〜3,000 件 7〜8.5 GiB の二重保持スパイクを +0.1 GiB 程度へ圧縮）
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
            bulk_batch_size=max(block, 32),
            on_bulk_batch=self._flush_bulk_batch,
            read_workers=read_workers,
            record_key=record_key,
            pack_blobs=(block == 1),
        )

    def layer(self, layer: int) -> MLXDynamicLayer:
        """層の expert の view（Executor の `experts[layer]` に渡す）。計算は `routed_moe` が置き場から行う（ResidentLayer と同じ口）。"""
        if not 0 <= layer < self.layers:
            raise BlockError("BLOCK layer out of range")
        return MLXDynamicLayer(self, layer)

    def slots_of(self, layer: int, experts: np.ndarray) -> np.ndarray:
        """(層, expert の配列) の置き場 slot。常駐でも予備（検証 block 中の読込み）でもない expert が 1 つでもあれば BLOCK（黙って 0 にしない）。

        物理 slot の対応表（`DynamicResident.slot_of`）は常駐と予備の両方を引く（E-F2c）。decode も block 規則なので、
        forward 中に読んだ expert は予備にあり、block 末まで常駐にならない。
        """
        slots = []
        for e in experts.tolist():
            try:
                slots.append(self.resident.slot_of((layer, int(e))))
            except BlockError as exc:
                raise BlockError(f"BLOCK routed expert is not resident (dynamic cache miss): layer={layer} expert={e}") from exc
        return np.asarray(slots, dtype=np.int64)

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
                    blk = _Block.from_blob(val.blob, val.layout, val.g_f)
                    to_eval.append(val.blob)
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
            else:
                buf, layout, g_f = pack_expert_blob(raw)
            shapes: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {
                proj: (layout.w_shapes[proj], layout.s_shapes[proj]) for proj in PROJS
            }
            if self._shapes is None:
                self._shapes = shapes
            elif shapes != self._shapes:
                raise BlockError("BLOCK dynamic expert shape differs from the store")
            return _MLXPackedBlob(blob=mx.array(buf), layout=layout, g_f=g_f)
        arrays = expert_arrays(raw)
        shapes = {proj: (tuple(w.shape), tuple(s.shape)) for proj, (w, s, _g) in arrays.items()}
        if self._shapes is None:
            self._shapes = shapes
        elif shapes != self._shapes:
            raise BlockError("BLOCK dynamic expert shape differs from the store")
        return arrays

    def _read(self, layer: int, expert: int) -> Any:
        """配布の expert を nvfp4 の形で読む。寸法は最初の expert で決め、以後は一致を検査する。"""
        return self._convert_arrays(self.get_expert(layer, expert))

    def _place(self, slot: int, layer: int, expert: int) -> None:
        """slot に expert を置いた印だけを付ける（block の作り直しは `blocks` を読む時にまとめて行う）。"""
        del layer, expert
        self.resident.slot_value(slot)  # 値の無い slot への place は BLOCK（従来どおり即時に検査する）
        self._dirty.setdefault(slot // self.block, set()).add(slot)

    def _vacate(self, slot: int, layer: int, expert: int) -> None:
        """追い出した slot の所属 block を記録する（全 slot が空になった block は flush 時に None 化して Metal メモリを解放）。"""
        del layer, expert
        self._vacated_blocks.add(slot // self.block)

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
