"""動的 cache（routed の全部動的 cache、LRU）の状態機械。torch・vLLM 非依存。

規則（決定 2026-11-16）:
- 合計 capacity slot を全部動的 cache にする（層で分けない）。初期化は decode router（D1）の utility の順。
- 追い出しは LRU（最も古く使われたものから）。初期化で utility の低いものを先頭に置くので、効用の低いものから追い出す。
- 使った expert は末尾へ移す（touch）。LFU は採らない（ここには実装しない）。
- 1 呼出しで読む expert は互いに追い出さない。cache に無い expert の使用・二重登録・範囲外は BLOCK する（黙って読み替えない）。

物理 slot（E-F2c の決定。(i) 採用）:
- 物理 slot は capacity（常駐の上限 C）＋ reserve_slots（検証 block の予備の上限 R）個。
- 対応表（key → 物理 slot）が正本。常駐（_lru）も予備（_reserve）も同じ物理 slot の集合から取る。
- 予備の読込み（reserve_keys）は空きの物理 slot へ置き、置き場の hook（place）で発行する。
- block 末の反映（install_reserved）は、予備の物理 slot をそのまま常駐の対応表へ移す（copy も書込みもしない）。
  常駐が満杯なら LRU の先頭を追い出し、その物理 slot は空きに戻す（予備の slot は使わない）。
- 追い出した物理 slot の再利用は、置き場が守る（DeviceSlotMirror の guard。その slot を最後に読んだ計算の後に copy する）。

値（配布の位置の bytes、GPU の slot など）は任意の object。place・vacate で置き場の書込み・解放を通知する。
"""

from __future__ import annotations

import heapq
import sys
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from vtrino_engine.errors import BlockError
from vtrino_engine.routed.prefetch import ExpertPrefetcher
from vtrino_engine.routed.shared_slot import SharedStore
from vtrino_engine.routed.source import ExpertSource

Key = tuple[int, int]
Loader = Callable[[int, int], Any]
Hook = Callable[[int, int, int], None]  # (slot, layer, expert)


class SlotValues(list[Any]):
    """物理 slot の値の列。値を書くたびに、host の ndarray ならその先頭の address を `addr`（uint64）へ控える（それ以外は 0）。

    E-H22: handshake の worker の表（RAM 段の expert の host の先頭）を、常駐の全件を Python で回さずに配列で作るため。
    長さは固定（要素の代入だけを受ける。追加・削除・区間の代入は BLOCK）。
    """

    def __init__(self, n: int) -> None:
        super().__init__([None] * n)
        self.addr = np.zeros(n, dtype=np.uint64)

    def __setitem__(self, slot: Any, value: Any) -> None:
        if type(slot) is not int:
            raise BlockError("BLOCK slot values accept single-slot assignment only")
        super().__setitem__(slot, value)
        self.addr[slot] = value.ctypes.data if isinstance(value, np.ndarray) else 0

    def _fixed(self, *args: Any, **kwargs: Any) -> Any:
        raise BlockError("BLOCK slot values have a fixed length")

    append = extend = insert = pop = remove = clear = sort = reverse = __delitem__ = __iadd__ = __imul__ = _fixed


class DynamicResident:
    """(層, expert) → 物理 slot の LRU cache。常駐の上限（capacity）は全層で共有する。"""

    def __init__(
        self,
        capacity: int,
        layers: int,
        experts: int,
        *,
        loader: Loader | None = None,
        expert_bytes: int = 0,
        place: Hook | None = None,
        vacate: Hook | None = None,
        reserve_slots: int = 0,
        gpu_slots: int | None = None,
        bulk_batch_size: int | None = None,
        on_bulk_batch: Callable[[], None] | None = None,
    ) -> None:
        """寸法と読込みの hook を検査して受ける。容量・層・expert は正の整数（bool 除く）。reserve_slots は予備の物理 slot 数（0 以上）。

        gpu_slots は 2 段 cache（E-H8）の GPU 段の slot 数（物理 slot の先頭 gpu_slots 個）。None は全 slot が GPU 段（従来の device slot 構成）。
        """
        for name, value in (("capacity", capacity), ("layers", layers), ("experts", experts)):
            if type(value) is not int or value <= 0:
                raise BlockError(f"BLOCK {name} must be a positive integer")
        if type(expert_bytes) is not int or expert_bytes < 0:
            raise BlockError("BLOCK expert_bytes must be an integer ≥ 0")
        if type(reserve_slots) is not int or reserve_slots < 0:
            raise BlockError("BLOCK reserve_slots must be an integer ≥ 0")
        physical = capacity + reserve_slots
        if gpu_slots is None:
            gpu_slots = physical
        if type(gpu_slots) is not int or not 0 <= gpu_slots <= physical:
            raise BlockError("BLOCK gpu_slots must be an integer in [0, physical slots]")
        self.capacity, self.layers, self.experts = capacity, layers, experts
        self.reserve_slots = reserve_slots
        self.physical_slots = physical
        self.gpu_slots = gpu_slots
        self.expert_bytes = expert_bytes
        self._loader, self._place, self._vacate = loader, place, vacate
        self._bulk_batch_size = bulk_batch_size
        self._on_bulk_batch = on_bulk_batch
        self._settle: Callable[[], None] | None = None  # 入替えの終わりに呼ぶ（device slot の copy の完了待ち）
        self._batch_table: Callable[[bool], None] | None = None  # 一括入替え中の row_table 単発書込み抑止 hook
        self._in_bulk_pool = False
        self._lru: OrderedDict[Key, int] = OrderedDict()  # 常駐: key → 物理 slot（先頭ほど古い＝追い出し候補）
        # E-H39c: DeviceLRU.push / _handshake_prepare の 22,000 件 Python 走査を廃する O(1) フラット索引
        total_keys = layers * experts
        self._flat_res: np.ndarray = np.zeros(total_keys, dtype=np.bool_)
        self._flat_slot: np.ndarray = np.full(total_keys + 1, -1, dtype=np.int64)
        self._flat_stamp: np.ndarray = np.zeros(total_keys + 1, dtype=np.int64)
        self._flat_stamp_mv: memoryview = memoryview(self._flat_stamp)
        self._key_table: tuple[Key, ...] = tuple((lay, e) for lay in range(layers) for e in range(experts))
        self._stamp_lo: int = 0
        self._stamp_hi: int = 0
        # E-H18 B: 層 → 常駐の expert 番号（resident_ids を全件走査しないための索引。_lru の追加・削除の全箇所で更新する）
        self._by_layer: list[set[int]] = [set() for _ in range(layers)]
        self._values: SlotValues = SlotValues(self.physical_slots)
        self._free: list[int] = list(range(self.physical_slots))
        self._utility: np.ndarray | None = None
        self._reserve: OrderedDict[Key, int] = OrderedDict()  # 検証 block の予備: key → 物理 slot（block の間だけ）
        self._reserve_limit: int | None = None
        self.loads = 0
        self.load_bytes = 0
        self.evictions = 0
        self.hits = 0
        # E-H12: device の写し（DeviceLRU）との同期。mutations は host が並び・常駐・slot を変えた回数（device へ写す要否の判定）。
        # _order_sync は device が並びを先に進めた時（全 hit の block の touch）に設定され、並びに依る host の操作の前に呼ぶ。
        self.mutations = 0
        self._order_sync: Callable[[], None] | None = None
        # E-H18 D1: 1 回の呼出しで複数 expert を読む時、loader を並列に呼ぶ thread 群（None は従来どおり 1 個ずつ）。
        self._read_pool: ThreadPoolExecutor | None = None
        self.read_workers = 1

    def set_parallel_reads(self, workers: int) -> None:
        """読みの並列数を決める（E-H18 D1）。1 は従来どおり（1 個ずつ）。2 以上は loader を thread 群で同時に呼ぶ。

        値は変わらない: 読んだ値を、従来と同じ順で slot に置き、置き場の hook（place）を同じ順で呼ぶ。並列にするのは loader の呼出しだけ
        （file の位置指定読み `ExpertSource.read_into` は thread 間で fd を共有してよい）。loader が thread 安全であることが条件。
        """
        if type(workers) is not int or workers < 1:
            raise BlockError("BLOCK read workers must be an integer ≥ 1")
        if self._read_pool is not None:
            self._read_pool.shutdown(wait=True)
            self._read_pool = None
        self.read_workers = workers
        if workers > 1:
            self._read_pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="vtrino-expert-read")

    def _read_values(self, keys: list[Key]) -> list[Any]:
        """keys の値を読む（loader が無ければ None）。並列が有効で 2 件以上なら同時に読み、keys の順で返す。

        1 件でも読めなければ例外をそのまま上げる（呼出側はまだ状態を変えていないので、何も置かれない）。
        """
        loader = self._loader
        if loader is None:
            return [None] * len(keys)
        pool = self._read_pool
        if pool is None or len(keys) < 2:
            return [loader(layer, expert) for layer, expert in keys]
        futures = [pool.submit(loader, layer, expert) for layer, expert in keys]
        try:
            return [f.result() for f in futures]
        except BaseException:
            for f in futures:
                f.cancel()
            for f in futures:
                if not f.cancelled():
                    f.exception()  # 走っている読みの終わりを待ってから上げる（buffer を読み途中のまま捨てない）
            raise

    # --- 内部 ---------------------------------------------------------------------------------

    def _check_key(self, key: Key) -> None:
        """層・expert の範囲を検査する（外れは BLOCK）。"""
        layer, expert = key
        if type(layer) is not int or type(expert) is not int or not (0 <= layer < self.layers and 0 <= expert < self.experts):
            raise BlockError(f"BLOCK expert key out of range: layer={layer} expert={expert}")

    def _no_block_open(self, op: str) -> None:
        """検証 block の最中は、常駐を変える操作を受けない（block 末の反映だけが常駐を変える）。"""
        if self._reserve_limit is not None:
            raise BlockError(f"BLOCK {op} while a verify block is open (commit or discard it first)")

    def _take_free(self) -> int | None:
        """最も小さい空き物理 slot を取る。無ければ None。"""
        if not self._free:
            return None
        return heapq.heappop(self._free)

    def _take_required(self) -> int:
        """空きの物理 slot を必ず取る。無ければ BLOCK（呼出側が容量を先に確かめている前提の検査）。"""
        slot = self._take_free()
        if slot is None:
            raise BlockError("BLOCK internal: no free slot although the capacity check passed")
        return slot

    def _fresh(self) -> None:
        """device が並びを先に進めていれば、host の並びを device から戻す（E-H12。並びに依る操作の前に呼ぶ）。"""
        sync = self._order_sync
        if sync is not None:
            self._order_sync = None
            sync()

    _UNREAD: Any = object()

    def _write(self, key: Key, slot: int, value: Any = _UNREAD) -> None:
        """読込み（loader、value を渡せば読み済み）→ 物理 slot の値 → 置き場の hook（発行）。対応表と統計は呼出側が更新する。"""
        self.mutations += 1
        if value is DynamicResident._UNREAD:
            value = self._loader(key[0], key[1]) if self._loader is not None else None
        self._values[slot] = value
        if self._place is not None:
            self._place(slot, key[0], key[1])

    def _load(self, key: Key, slot: int, value: Any = _UNREAD) -> None:
        """常駐への読込み（値・置き場の書込み・対応表・統計）。呼出側が物理 slot を確保済みであること。"""
        self._write(key, slot, value)
        self._lru[key] = slot
        self._by_layer[key[0]].add(key[1])
        flat = key[0] * self.experts + key[1]
        self._flat_res[flat] = True
        self._flat_slot[flat] = slot
        self._stamp_hi += 1
        self._flat_stamp[flat] = self._stamp_hi
        self.loads += 1
        self.load_bytes += self.expert_bytes

    def _drop_slot(self, slot: int, key: Key) -> None:
        """物理 slot を空きに戻す（置き場の解放 hook。未完了の copy は置き場が待つ）。統計は呼出側が数える。"""
        self.mutations += 1
        if self._vacate is not None:
            self._vacate(slot, key[0], key[1])
        self._values[slot] = None
        heapq.heappush(self._free, slot)

    def _release(self, key: Key) -> int:
        """常駐から key を外し、物理 slot を空けて返す（追い出しとして統計に数える）。"""
        slot = self._lru.pop(key)
        self._by_layer[key[0]].discard(key[1])
        flat = key[0] * self.experts + key[1]
        self._flat_res[flat] = False
        self._flat_slot[flat] = -1
        self._flat_stamp[flat] = 0
        self._drop_slot(slot, key)
        self.evictions += 1
        return slot

    def _make_room(self, incoming: int, protected: Iterable[Key]) -> list[Key]:
        """常駐 ＋ incoming が capacity を超えないよう、LRU の先頭から protected 以外を追い出す。

        候補が足りなければ BLOCK（何も追い出さない）。追い出した key を LRU の並びの順に返す。
        """
        need = len(self._lru) + incoming - self.capacity
        if need <= 0:
            return []
        guard = set(protected)
        evicted: list[Key] = []
        for k in self._lru:
            if k not in guard:
                evicted.append(k)
                if len(evicted) == need:
                    break
        if len(evicted) < need:
            raise BlockError("BLOCK cannot admit: not enough eviction candidates outside the protected set")
        for key in evicted:
            self._release(key)
        return evicted

    # --- 参照 ---------------------------------------------------------------------------------

    def tier_of(self, slot: int) -> str:
        """物理 slot の段（2 段 cache）。先頭 gpu_slots 個は "gpu"、残りは "ram"。範囲外は BLOCK。"""
        if type(slot) is not int or not 0 <= slot < self.physical_slots:
            raise BlockError(f"BLOCK slot out of range: {slot}")
        return "gpu" if slot < self.gpu_slots else "ram"

    def present(self, key: Key) -> bool:
        """(層, expert) が常駐か予備にあるか（先読みの対象から外す判定。状態は変えない）。"""
        return key in self._lru or key in self._reserve

    def slot_value(self, slot: int) -> Any:
        """物理 slot に置いた値（loader の戻り）。置き場の hook（place）が書込む値を取るための口。空きの slot は BLOCK。

        E-H18 D1 以降、複数件の読込みは「全件を読んでから順に置く」ので、hook は直前に読んだ値を当てにせず、この口で slot の値を取る。
        """
        if type(slot) is not int or not 0 <= slot < self.physical_slots:
            raise BlockError(f"BLOCK slot out of range: {slot}")
        value = self._values[slot]
        if value is None:
            raise BlockError(f"BLOCK slot {slot} holds no value")
        if value is DynamicResident.SETTLED:
            raise BlockError(f"BLOCK slot {slot} value was moved into the store (settled); read it from the store")
        return value

    SETTLED: Any = object()  # 値を置き場（MLX の block 等）へ移し終えた印（E-H19: unified memory で値を二重に持たない）

    def settle_value(self, slot: int) -> None:
        """slot の値を置き場へ移し終えたので手放す（`has_value` は True のまま、`slot_value` は BLOCK になる）。

        E-H19（M6 32GB の実配布）: MLX の置き場は expert を block の配列へ連結するが、slot ごとの値（loader の MLX 配列）も
        残っていて unified memory に 2 倍（約 30GB）持ち、最初の prefill で swap 8GB になった。block を作った後は値を読まない。
        """
        if type(slot) is not int or not 0 <= slot < self.physical_slots or self._values[slot] is None:
            raise BlockError(f"BLOCK cannot settle slot {slot}: it holds no value")
        self._values[slot] = DynamicResident.SETTLED

    def has_value(self, slot: int) -> bool:
        """物理 slot に値が置かれているか（常駐・予備、または置いている最中）。追い出し・予備の破棄で False に戻る。"""
        if type(slot) is not int or not 0 <= slot < self.physical_slots:
            raise BlockError(f"BLOCK slot out of range: {slot}")
        return self._values[slot] is not None

    def contains(self, key: Key) -> bool:
        """(層, expert) が常駐しているか（予備は含まない）。"""
        return key in self._lru

    def resident_mask(self, layer: int) -> np.ndarray:
        """層の常駐 expert の bool 配列 `[experts]`（O(1) 参照。呼出側は書き換えないこと）。"""
        if type(layer) is not int or not 0 <= layer < self.layers:
            raise BlockError(f"BLOCK layer out of range: {layer}")
        self._fresh()
        base = layer * self.experts
        return self._flat_res[base:base + self.experts]

    def resident_count(self) -> int:
        """常駐の件数（予備は含まない）。"""
        return len(self._lru)

    def order(self) -> list[Key]:
        """LRU の並び（先頭が最も古い＝追い出し候補）。"""
        self._fresh()
        return list(self._lru.keys())

    def order_slots(self) -> tuple[np.ndarray, np.ndarray]:
        """LRU の並びの (層×expert の通し番号 int64[n], 物理 slot int64[n])（device の写しを配列でまとめて作るため）。"""
        self._fresh()
        n = len(self._lru)
        experts = self.experts
        flat = np.fromiter((layer * experts + expert for layer, expert in self._lru), dtype=np.int64, count=n)
        slots = np.fromiter(self._lru.values(), dtype=np.int64, count=n)
        return flat, slots

    def reserved_items(self) -> list[tuple[Key, int]]:
        """検証 block の予備の (key, 物理 slot) の列（予備を置いた順）。device の slot 表の写しに使う。"""
        return list(self._reserve.items())

    def resident_ids(self, layer: int) -> tuple[int, ...]:
        """層の常駐 expert ID（昇順。予備は含まない）。"""
        if type(layer) is not int or not 0 <= layer < self.layers:
            raise BlockError("BLOCK layer out of range")
        return tuple(sorted(self._by_layer[layer]))

    def occupied_slots(self) -> set[int]:
        """常駐と予備が使っている物理 slot の集合。"""
        return set(self._lru.values()) | set(self._reserve.values())

    def slot_of(self, key: Key) -> int:
        """key の物理 slot（常駐・予備のどちらも対応表から引く）。どちらでもなければ BLOCK。"""
        slot = self._lru.get(key)
        if slot is None:
            slot = self._reserve.get(key)
        if slot is None:
            raise BlockError(f"BLOCK expert is not resident: {key}")
        return slot

    def raw(self, layer: int, expert: int) -> Any:
        """常駐なら値（loader が返したもの）、無ければ None（予備は見ない）。"""
        slot = self._lru.get((layer, expert))
        return None if slot is None else self._values[slot]

    def get(self, layer: int, expert: int) -> Any:
        """常駐の値、または検証 block 中の予備の値を返す（計算に使う。対応表を経由する）。どちらでもなければ BLOCK（黙って読まない）。"""
        slot = self._lru.get((layer, expert))
        if slot is None:
            slot = self._reserve.get((layer, expert))
        if slot is None:
            raise BlockError(f"BLOCK expert is not resident: layer={layer} expert={expert}")
        return self._values[slot]

    # --- 更新 ---------------------------------------------------------------------------------

    def _before_bulk_evict(self, load_count: int) -> None:
        """大量入替え（pool_loader / restore）の追い出し直前 hook（既定 no-op。MLX で Metal バッファ再利用に使用）。"""

    def _after_bulk_evict(self, load_count: int) -> bool:
        """追い出し完了後 hook。全件ゼロコピー再利用で読み込める場合は True を返す（既定 False）。"""
        return False

    def _after_bulk_load(self) -> None:
        """大量入替え完了後の後片付け hook（既定 no-op）。"""

    def _bulk_load(self, items: list[Key], *, recycled: bool = False) -> None:
        """大量読込（fill / pool_loader / restore）をバッチ単位で読み・配置する。

        `bulk_batch_size` / `on_bulk_batch` 設定時（MLX 統一メモリ）は小バッチごとにブロック反映＋一時配列解放を行い、
        全件同時保持による +7〜8.5 GiB のピークスパイクを防ぐ。`recycled=True`（追い出し済み Metal バッファの
        全件ゼロコピー再利用）時は追加割当・解放が 0 のため全件一括 `(file, offset)` 昇順スキャンで NVMe を飽和させる。
        slot 割当順・LRU 順・数値は完全同一。
        """
        if not items:
            return
        step = self._bulk_batch_size
        on_batch = self._on_bulk_batch
        if not recycled and step is not None and step > 0 and len(items) > step:
            for start in range(0, len(items), step):
                chunk = items[start:start + step]
                values = self._read_values(chunk)
                for key, value in zip(chunk, values, strict=True):
                    self._load(key, self._take_required(), value)
                del values
                if on_batch is not None:
                    on_batch()
            return
        values = self._read_values(items)
        for key, value in zip(items, values, strict=True):
            self._load(key, self._take_required(), value)
        del values
        if not recycled and on_batch is not None:
            on_batch()

    def fill(self, keys: Iterable[Key]) -> None:
        """空の cache に初期内容を入れる（与えた順に読み、先頭ほど追い出されやすい）。"""
        self._no_block_open("fill")
        self._fresh()
        if self._lru:
            raise BlockError("BLOCK fill requires an empty cache")
        items = list(keys)
        if len(items) > self.capacity or len(set(items)) != len(items):
            raise BlockError("BLOCK fill exceeds the capacity or contains duplicates")
        for key in items:
            self._check_key(key)
        self._bulk_load(items)
        self._settled()

    def admit(self, key: Key) -> Key | None:
        """1 expert を読む。常駐が満杯なら LRU の先頭を追い出す。追い出した key を返す（無ければ None）。"""
        self._no_block_open("admit")
        self._fresh()
        self._check_key(key)
        if key in self._lru:
            raise BlockError(f"BLOCK expert is already resident: {key}")
        evicted: Key | None = None
        if len(self._lru) >= self.capacity:
            evicted = next(iter(self._lru))
            self._release(evicted)
        self._load(key, self._take_required())
        return evicted

    def _begin_read_values_async(self, keys: list[Key]) -> tuple[Callable[[], list[Any]], Callable[[], None]]:
        """E-H42b: 複数 expert のファイル読込を背景 thread へ非同期投入し、(完了待ち, キャンセル) を返す。"""
        loader = self._loader
        if loader is None:
            return (lambda: [None] * len(keys)), (lambda: None)
        pool = self._read_pool
        if pool is None or len(keys) < 2:
            return (lambda: [loader(layer, expert) for layer, expert in keys]), (lambda: None)
        futures = [pool.submit(loader, layer, expert) for layer, expert in keys]

        def _cancel() -> None:
            for f in futures:
                f.cancel()
            for f in futures:
                if not f.cancelled():
                    f.exception()

        def _wait() -> list[Any]:
            try:
                return [f.result() for f in futures]
            except BaseException:
                _cancel()
                raise

        return _wait, _cancel

    def begin_admit_async(self, keys: Iterable[Key], *, protect: Iterable[Key] = ()) -> tuple[Callable[[], tuple[Key, ...]], Callable[[], None]]:
        """E-H42b: `admit_many` の検証と背景 NVMe 読込を先行開始し、GPU 計算と重ねる（完了時は `admit_many` と bit 完全一致）。"""
        self._no_block_open("admit")
        self._fresh()
        items = list(keys)
        if len(set(items)) != len(items):
            raise BlockError("BLOCK duplicate keys in one admission")
        for key in items:
            self._check_key(key)
            if key in self._lru:
                raise BlockError(f"BLOCK expert is already resident: {key}")
        if len(items) > self.capacity:
            raise BlockError("BLOCK admission exceeds the cache capacity")
        prot = list(protect)
        wait_vals, cancel_vals = self._begin_read_values_async(items)
        done = False

        def _finish() -> tuple[Key, ...]:
            nonlocal done
            if done:
                return ()
            done = True
            values = wait_vals()
            self._no_block_open("admit")
            self._fresh()
            evicted = tuple(self._make_room(len(items), protected=[*items, *prot]))
            for key, value in zip(items, values, strict=True):
                self._load(key, self._take_required(), value)
            return evicted

        def _cancel() -> None:
            nonlocal done
            if not done:
                done = True
                cancel_vals()

        return _finish, _cancel

    def admit_many(self, keys: Iterable[Key], *, protect: Iterable[Key] = ()) -> tuple[Key, ...]:
        """複数 expert を読む。同じ呼出しで読むものと protect（この層で使う常駐）は追い出さない。

        入りきらなければ BLOCK（容量を超えて黙って捨てない）。追い出した key を LRU 順に返す。
        """
        self._no_block_open("admit")
        self._fresh()
        items = list(keys)
        if len(set(items)) != len(items):
            raise BlockError("BLOCK duplicate keys in one admission")
        for key in items:
            self._check_key(key)
            if key in self._lru:
                raise BlockError(f"BLOCK expert is already resident: {key}")
        if len(items) > self.capacity:
            raise BlockError("BLOCK admission exceeds the cache capacity")
        values = self._read_values(items)  # 追い出しの前に読む（読めなければ何も変えない）
        evicted = tuple(self._make_room(len(items), protected=[*items, *protect]))
        for key, value in zip(items, values, strict=True):
            self._load(key, self._take_required(), value)
        return evicted

    def touch(self, keys: Iterable[Key]) -> None:
        """使った expert を LRU の末尾へ移す。常駐でない key は BLOCK（黙って読み替えない）。"""
        self._no_block_open("touch")
        self._fresh()
        for key in keys:
            if key not in self._lru:
                raise BlockError(f"BLOCK touched expert is not resident: {key}")
            self._lru.move_to_end(key)
            self._stamp_hi += 1
            self._flat_stamp[key[0] * self.experts + key[1]] = self._stamp_hi
            self.hits += 1
            self.mutations += 1

    # --- 検証 block の予備（block 中は常駐の対応表を変えず、block 末に反映する）-----------------

    def begin_reserve(self, limit: int) -> None:
        """検証 block の予備を開く。上限（件数）を与える。上限は予備の物理 slot 数を超えられない（超えれば BLOCK）。"""
        if self._reserve_limit is not None:
            raise BlockError("BLOCK reserve is already open (the previous block was not committed or discarded)")
        if type(limit) is not int or limit <= 0:
            raise BlockError("BLOCK reserve limit must be a positive integer")
        if limit > self.reserve_slots:
            raise BlockError(
                f"BLOCK verify block needs {limit} reserve slots, but the cache has {self.reserve_slots} (raise reserve_slots for this block size)"
            )
        self._reserve_limit = limit
        self._reserve = OrderedDict()

    def reserve_open(self) -> bool:
        """予備が開いているか。"""
        return self._reserve_limit is not None

    def reserve_count(self) -> int:
        """予備の件数（開いていなければ 0）。"""
        return len(self._reserve)

    def reserve_keys(self, keys: Iterable[Key]) -> None:
        """予備の物理 slot へ読む（全件を検査してから読む。上限超えは何も読まずに BLOCK）。読込みは cache の loads に数える。

        常駐に既にある key・予備に既にある key・範囲外・重複は BLOCK。読んだ値は空きの物理 slot に置き、常駐の対応表は変えない。
        """
        if self._reserve_limit is None:
            raise BlockError("BLOCK reserve is not open")
        items = list(keys)
        if len(set(items)) != len(items):
            raise BlockError("BLOCK duplicate keys in one reserve request")
        for key in items:
            self._check_key(key)
            if key in self._lru or key in self._reserve:
                raise BlockError(f"BLOCK expert is already resident or reserved: {key}")
        if len(self._reserve) + len(items) > self._reserve_limit:
            raise BlockError(f"BLOCK reserve exceeds its limit ({self._reserve_limit} experts for this block)")
        if len(self._lru) + len(self._reserve) + len(items) > self.physical_slots:
            raise BlockError(f"BLOCK resident and reserved experts exceed the physical slots ({self.physical_slots})")
        values = self._read_values(items)  # 全件を読んでから置く（読めなければ slot を取らずに上げる）
        for key, value in zip(items, values, strict=True):
            slot = self._take_required()
            try:
                self._write(key, slot, value)
            except BaseException:
                heapq.heappush(self._free, slot)  # 置けなかった slot は空きへ戻す（対応表には入れない）
                raise
            self._reserve[key] = slot
            self.loads += 1
            self.load_bytes += self.expert_bytes

    def begin_reserve_async(self, keys: Iterable[Key]) -> tuple[Callable[[], None], Callable[[], None]]:
        """検証 block の予備読込を背景 thread で先行開始し、常駐 expert の GPU 計算と重ねる（完了時は `reserve_keys` と一致）。"""
        if self._reserve_limit is None:
            raise BlockError("BLOCK reserve is not open")
        items = list(keys)
        if not items:
            return (lambda: None), (lambda: None)
        if len(set(items)) != len(items):
            raise BlockError("BLOCK duplicate keys in one reserve request")
        for key in items:
            self._check_key(key)
            if key in self._lru or key in self._reserve:
                raise BlockError(f"BLOCK expert is already resident or reserved: {key}")
        if len(self._reserve) + len(items) > self._reserve_limit:
            raise BlockError(f"BLOCK reserve exceeds its limit ({self._reserve_limit} experts for this block)")
        if len(self._lru) + len(self._reserve) + len(items) > self.physical_slots:
            raise BlockError(f"BLOCK resident and reserved experts exceed the physical slots ({self.physical_slots})")
        wait_vals, cancel_vals = self._begin_read_values_async(items)
        done = False

        def _finish() -> None:
            nonlocal done
            if done:
                return
            done = True
            values = wait_vals()
            if self._reserve_limit is None:
                raise BlockError("BLOCK reserve is not open")
            if len(self._reserve) + len(items) > self._reserve_limit:
                raise BlockError(f"BLOCK reserve exceeds its limit ({self._reserve_limit} experts for this block)")
            if len(self._lru) + len(self._reserve) + len(items) > self.physical_slots:
                raise BlockError(f"BLOCK resident and reserved experts exceed the physical slots ({self.physical_slots})")
            for key, value in zip(items, values, strict=True):
                slot = self._take_required()
                try:
                    self._write(key, slot, value)
                except BaseException:
                    heapq.heappush(self._free, slot)
                    raise
                self._reserve[key] = slot
                self.loads += 1
                self.load_bytes += self.expert_bytes

        def _cancel() -> None:
            nonlocal done
            if not done:
                done = True
                cancel_vals()

        return _finish, _cancel

    def install_reserved(self, key: Key, *, at_head: bool) -> None:
        """予備の 1 件を常駐へ入れる（対応表の付け替えのみ・copy しない）。常駐が満杯なら LRU の先頭を追い出す。

        at_head なら先頭（最も古い）に置く。予備の物理 slot は、その key の常駐の slot になる。
        """
        if key not in self._reserve:
            raise BlockError(f"BLOCK expert is not reserved: {key}")
        self._fresh()
        self.mutations += 1
        if len(self._lru) >= self.capacity:
            self._release(next(iter(self._lru)))  # 追い出した slot は空きに戻る（予備の slot は使わない）
        slot = self._reserve.pop(key)
        self._lru[key] = slot
        self._by_layer[key[0]].add(key[1])
        flat = key[0] * self.experts + key[1]
        self._flat_res[flat] = True
        self._flat_slot[flat] = slot
        if at_head:
            self._lru.move_to_end(key, last=False)
            self._stamp_lo -= 1
            self._flat_stamp[flat] = self._stamp_lo
        else:
            self._stamp_hi += 1
            self._flat_stamp[flat] = self._stamp_hi

    def end_reserve(self) -> None:
        """予備を閉じる（残りは捨てる。常駐の対応表は変えない）。捨てた物理 slot は空きに戻す。"""
        for key, slot in list(self._reserve.items()):
            self._drop_slot(slot, key)
        self._reserve = OrderedDict()
        self._reserve_limit = None
        self._settled()

    def use_cached(self, key: Key) -> bool:
        """常駐なら LRU の末尾へ移して True、無ければ何もせず False（block 末の使用の反映に使う）。"""
        self._fresh()
        if key not in self._lru:
            return False
        self._lru.move_to_end(key)
        self._stamp_hi += 1
        self._flat_stamp[key[0] * self.experts + key[1]] = self._stamp_hi
        self.hits += 1
        self.mutations += 1
        return True

    def use_cached_many(self, layer: int, experts_iter: Iterable[int]) -> int:
        """E-H41a / E-H41c: 同一層の複数 expert を一括で LRU 末尾へ移す（tuple 確保と NumPy スカラー書込を排除）。"""
        self._fresh()
        lru = self._lru
        move = lru.move_to_end
        stamps_mv = self._flat_stamp_mv
        key_tbl = self._key_table
        hi = self._stamp_hi
        base = layer * self.experts
        experts = self.experts
        hits = 0
        for e in experts_iter:
            ei = int(e)
            if not 0 <= ei < experts:
                continue
            idx = base + ei
            key = key_tbl[idx]
            if key in lru:
                move(key)
                hi += 1
                stamps_mv[idx] = hi
                hits += 1
        if hits:
            self._stamp_hi = hi
            self.hits += hits
            self.mutations += hits
        return hits

    def commit_host_block(
        self,
        used_list: list[list[list[int]]],
        loads_list: list[list[list[int]]],
        has_load: list[list[bool]],
        size: int,
        accepted: int,
    ) -> int:
        """E-H41c: 検証 block 末の LRU 反映（`DynamicRouting.commit_block` と完全同一順序・bit 一致、中間 tuple 生成を排除）。"""
        self._fresh()
        lru = self._lru
        move = lru.move_to_end
        stamps_mv = self._flat_stamp_mv
        key_tbl = self._key_table
        experts = self.experts
        layers = self.layers
        hi = self._stamp_hi
        hits = 0
        installed = 0
        for j in range(size):
            acc = j < accepted
            for layer in range(layers):
                base = layer * experts
                if acc:
                    for e in used_list[layer][j]:
                        if e < 0:
                            continue
                        idx = base + e
                        key = key_tbl[idx]
                        if key in lru:
                            move(key)
                            hi += 1
                            stamps_mv[idx] = hi
                            hits += 1
                if has_load[layer][j]:
                    if hits:
                        self._stamp_hi = hi
                        self.hits += hits
                        self.mutations += hits
                        hits = 0
                    for e in loads_list[layer][j]:
                        if e < 0:
                            continue
                        key = key_tbl[base + e]
                        if key in lru:
                            continue
                        self.install_reserved(key, at_head=not acc)
                        hi = self._stamp_hi
                        installed += 1
        if hits:
            self._stamp_hi = hi
            self.hits += hits
            self.mutations += hits
        return installed

    def commit_host_block_sparse(
        self,
        used_acc: list[list[list[int]]],
        loads_sparse: dict[tuple[int, int], list[int]],
        size: int,
        accepted: int,
    ) -> int:
        """検証 block 末の LRU 反映（`commit_host_block` と完全同一順序・疎 loads 表現で不要リスト生成を排除）。"""
        self._fresh()
        lru = self._lru
        move = lru.move_to_end
        stamps_mv = self._flat_stamp_mv
        key_tbl = self._key_table
        experts = self.experts
        layers = self.layers
        hi = self._stamp_hi
        hits = 0
        installed = 0
        for j in range(accepted):
            for layer in range(layers):
                base = layer * experts
                for e in used_acc[layer][j]:
                    if e < 0:
                        continue
                    idx = base + e
                    key = key_tbl[idx]
                    if key in lru:
                        move(key)
                        hi += 1
                        stamps_mv[idx] = hi
                        hits += 1
                es = loads_sparse.get((j, layer))
                if es is not None:
                    if hits:
                        self._stamp_hi = hi
                        self.hits += hits
                        self.mutations += hits
                        hits = 0
                    for e in es:
                        key = key_tbl[base + e]
                        if key in lru:
                            continue
                        self.install_reserved(key, at_head=False)
                        hi = self._stamp_hi
                        installed += 1
        if hits:
            self._stamp_hi = hi
            self.hits += hits
            self.mutations += hits
            hits = 0
        if loads_sparse and accepted < size:
            for j in range(accepted, size):
                for layer in range(layers):
                    es = loads_sparse.get((j, layer))
                    if es is None:
                        continue
                    base = layer * experts
                    for e in es:
                        key = key_tbl[base + e]
                        if key in lru:
                            continue
                        self.install_reserved(key, at_head=True)
                        installed += 1
        return installed

    def set_order(self, utility: np.ndarray) -> None:
        """初期化の効用（層×expert、有限）を与える。次の pool_loader で常駐の並びを効用の低い順にする。"""
        u = np.asarray(utility, dtype=np.float64)
        if u.shape != (self.layers, self.experts) or not np.isfinite(u).all():
            raise BlockError("BLOCK utility must be a finite (layers, experts) array")
        self._utility = u.copy()

    def pool_loader(self, old: Any, new: tuple[tuple[int, ...], ...]) -> int:
        """pool の切替え（`TwoPhasePool.loader` の口）。new の差分だけ読み、new に無い常駐は LRU 順に追い出す。

        utility を与えていれば、切替え後の並びを効用の低い順（追い出しの先頭）に組み直す。読んだ件数を返す。
        old は使わない（cache が正本）。
        """
        del old
        self._no_block_open("pool switch")
        self._fresh()
        if len(new) != self.layers:
            raise BlockError("BLOCK pool layer count mismatch")
        wanted: set[Key] = set()
        for layer, allowed in enumerate(new):
            for expert in allowed:
                key = (layer, int(expert))
                self._check_key(key)
                wanted.add(key)
        if len(wanted) > self.capacity:
            raise BlockError("BLOCK pool exceeds the cache capacity")
        to_load = [k for k in sorted(wanted) if k not in self._lru]
        utility = self._utility
        if utility is not None:
            to_load.sort(key=lambda k: (utility[k[0], k[1]], k))
        batch_table = self._batch_table
        self._in_bulk_pool = True
        if batch_table is not None:
            batch_table(True)
        self._before_bulk_evict(len(to_load))
        try:
            self._make_room(len(to_load), protected=wanted)  # 先に追い出す（読み終えた値と追い出す値を同時に持たない: RAM の峰を増やさない）
            recycled = self._after_bulk_evict(len(to_load))
            if not recycled and self._on_bulk_batch is not None:
                self._on_bulk_batch()  # 追い出しで空になったブロックを新読込前に解放する（MLX 統一メモリのスパイク防止）
            self._bulk_load(to_load, recycled=recycled)
        finally:
            self._after_bulk_load()
            self._in_bulk_pool = False
            if batch_table is not None:
                batch_table(False)
        if utility is not None:
            ordered = sorted(self._lru.keys(), key=lambda k: (utility[k[0], k[1]], k))
            self._reorder(ordered)
        self._settled()
        return len(to_load)

    def _settled(self) -> None:
        """入替えの終わり（置き場の内容が確定した後）に settle を呼ぶ。device slot が無ければ何もしない。"""
        if self._settle is not None:
            self._settle()

    def _reorder(self, keys: list[Key]) -> None:
        """LRU の並びを keys の順に組み直す（同じ集合であること）。"""
        if set(keys) != set(self._lru):
            raise BlockError("BLOCK reorder requires the same set of keys")
        self.mutations += 1
        self._lru = OrderedDict((k, self._lru[k]) for k in keys)
        self._flat_res.fill(False)
        self._flat_slot.fill(-1)
        self._flat_stamp.fill(0)
        n = len(keys)
        if n:
            experts = self.experts
            flat = np.fromiter((lay * experts + e for lay, e in keys), dtype=np.int64, count=n)
            slots = np.fromiter(self._lru.values(), dtype=np.int64, count=n)
            self._flat_res[flat] = True
            self._flat_slot[flat] = slots
            self._flat_stamp[flat] = np.arange(1, n + 1, dtype=np.int64)
        self._stamp_lo = 1
        self._stamp_hi = n

    def snapshot(self) -> tuple[Key, ...]:
        """checkpoint: 常駐の並び（値は持たない。戻すときに読み直す）。"""
        self._fresh()
        return tuple(self._lru.keys())

    def restore(self, snap: tuple[Key, ...]) -> None:
        """checkpoint の並びへ戻す。足りない expert は読み直す（loader の呼出しとして数える）、余分は追い出す。"""
        self._no_block_open("restore")
        self._fresh()
        target = list(snap)
        if len(set(target)) != len(target) or len(target) > self.capacity:
            raise BlockError("BLOCK snapshot has duplicates or exceeds the capacity")
        for key in target:
            self._check_key(key)
        keep = set(target)
        evict_keys = [k for k in self._lru if k not in keep]
        missing = [key for key in target if key not in self._lru]
        self._before_bulk_evict(len(missing))
        try:
            for key in evict_keys:
                self._release(key)
                self.evictions -= 1  # restore の解放は追い出し統計に数えない
            recycled = self._after_bulk_evict(len(missing))
            if not recycled and self._on_bulk_batch is not None:
                self._on_bulk_batch()
            self._bulk_load(missing, recycled=recycled)
        finally:
            self._after_bulk_load()
        self._reorder(target)
        self._settled()


class DynamicLayer(Mapping[int, Any]):
    """合成重み用の常駐値の view。元の全 expert 表へ黙って読み抜けない。"""

    def __init__(self, resident: DynamicResident, layer: int) -> None:
        """置き場と層だけを保持する（値を複製しない）。"""
        self.resident, self.layer = resident, layer

    def __len__(self) -> int:
        return self.resident.experts

    def __iter__(self) -> Iterator[int]:
        return iter(range(self.resident.experts))

    def __getitem__(self, expert: int) -> Any:
        return self.resident.get(self.layer, expert)


class SourceDynamicResident(DynamicResident):
    """配布の ExpertSource と既存 staging/raw MoE が共有する動的 bytes 置き場。固定 pool は作らない。"""

    READ_WORKERS = 16  # E-H18 D1 / E-H31: 1 呼出しの複数 expert を同時に読む本数（NVMe キュー深度引き上げ。値は変わらない）

    def __init__(self, source: ExpertSource, store: SharedStore, *, read_workers: int = READ_WORKERS) -> None:
        """全 expert の同一 byte 数を検査し、既存の source 読みを loader にする。予備の物理 slot は store.reserve。

        read_workers（E-H18 D1）: 1 回の呼出し（層の読込み・pool の切替え）で複数 expert を読む時の並列数。1 は従来どおり 1 個ずつ。
        """
        sizes = {source.record(layer, expert).size for layer in range(store.layers) for expert in range(store.experts)}
        if len(sizes) != 1:
            raise BlockError("BLOCK routed expert bytes differ per expert (do not fit the dynamic cache)")
        self.source, self.store = source, store
        super().__init__(store.slots, store.layers, store.experts, loader=self._read, expert_bytes=sizes.pop(),
                         reserve_slots=store.reserve)
        self.set_parallel_reads(read_workers)
        self.prefetcher: ExpertPrefetcher | None = None
        # E-H20: 手放した expert の buffer の使い回し（追い出し・読込みのたびの 2.76MB の解放と確保・page fault を避ける。値は同じ）
        self._spare: list[np.ndarray] = []
        self.recycled = 0
        self._injected: dict[Key, np.ndarray] = {}  # E-H21 段 2: worker が読んだ bytes（次の読みで file の代わりに使う）
        self._direct_view_fn: Callable[[int, int], np.ndarray] | None = None  # Direct-UVA 共有 `/dev/shm` 0 コピー view

    SPARE_MAX = 4096  # E-H30 / E-H38c: pool 切替・prefill 間で cudaHostRegister 済み buffer を手放さず使い回す上限

    def _drop_slot(self, slot: int, key: Key) -> None:
        """物理 slot を空きに戻す（基底と同じ）。手放した値が他から参照されていない uint8 の buffer なら使い回しに取っておく。

        参照の数で確かめる（view・tensor・転送中の copy が持っていれば使い回さない。上書きで値を壊さない）。
        """
        value = self._values[slot]
        super()._drop_slot(slot, key)
        if (isinstance(value, np.ndarray) and value.dtype == np.uint8 and value.ndim == 1 and value.shape[0] == self.expert_bytes
                and value.base is None and value.flags.writeable and len(self._spare) < self.SPARE_MAX
                and sys.getrefcount(value) == 2):  # 局所変数と getrefcount の引数だけ
            self._spare.append(value)

    def enable_prefetch(self, *, max_inflight: int = 64) -> ExpertPrefetcher:
        """先読み（E-H18 D2）を有効にする。読みの thread 群（並列読み）と共有する。値は変わらない（`routed/prefetch.py` の規則）。"""
        if self._read_pool is None:
            raise BlockError("BLOCK prefetch needs parallel reads (read_workers ≥ 2)")
        self.prefetcher = ExpertPrefetcher(self._read_file, self._read_pool, max_inflight=max_inflight)
        return self.prefetcher

    def inject_values(self, values: Mapping[Key, np.ndarray]) -> None:
        """E-H21 段 2: worker が file から読んだ bytes を渡す（次の `_read` で file を読む代わりに使う。中身は同じ範囲の bytes）。"""
        for key, data in values.items():
            if not isinstance(data, np.ndarray) or data.dtype != np.uint8 or data.shape != (self.expert_bytes,):
                raise BlockError(f"BLOCK injected expert bytes must be uint8[{self.expert_bytes}]: {key}")
            self._injected[key] = data

    def _begin_read_values_async(self, keys: list[Key]) -> tuple[Callable[[], list[Any]], Callable[[], None]]:
        """E-H42b: `(file, offset)` 昇順に並べて背景 thread へ並列 pread を非同期投入する（戻り値は元の `keys` 順）。"""
        injected = self._injected
        if injected and all(k in injected for k in keys):
            vals = [injected.pop(k) for k in keys]
            return (lambda: vals), (lambda: None)
        direct = self._direct_view_fn
        if direct is not None:
            vals = [direct(lay, exp) for lay, exp in keys]
            return (lambda: vals), (lambda: None)
        pool = self._read_pool
        if pool is None or len(keys) < 2:
            return super()._begin_read_values_async(keys)
        src = self.source
        order = sorted(range(len(keys)), key=lambda i: ((r := src.record(keys[i][0], keys[i][1])).file, r.offset))
        loader = self._loader
        assert loader is not None
        futures = [(idx, pool.submit(loader, keys[idx][0], keys[idx][1])) for idx in order]

        def _cancel() -> None:
            for _, f in futures:
                f.cancel()
            for _, f in futures:
                if not f.cancelled():
                    f.exception()

        def _wait() -> list[Any]:
            out: list[Any] = [None] * len(keys)
            try:
                for idx, f in futures:
                    out[idx] = f.result()
                return out
            except BaseException:
                _cancel()
                raise

        return _wait, _cancel

    def _read_values(self, keys: list[Key]) -> list[Any]:
        """E-H31 / E-H41a: 複数 expert の読込を (file, offset) 昇順に並べて並列 pread し、NVMe ランダムリードをシーケンシャル化する。

        E-H41a: 全件が `_injected`（worker 読込み済み）にある場合はスレッドプール投入・ソートを一切行わず即時返却する。
        戻り値は必ず元の `keys` の順で返すため、スロット配置・数値ともに bit 完全一致。
        """
        injected = self._injected
        if injected and all(k in injected for k in keys):
            return [injected.pop(k) for k in keys]
        direct = self._direct_view_fn
        if direct is not None:
            return [direct(lay, exp) for lay, exp in keys]
        if self._in_bulk_pool and not injected and hasattr(self.source, "mmap_view"):
            views = [self.source.mmap_view(lay, exp) for lay, exp in keys]
            if all(v is not None for v in views):
                return views
        pool = self._read_pool
        if pool is None or len(keys) < 2:
            return super()._read_values(keys)
        src = self.source
        order = sorted(range(len(keys)), key=lambda i: ((r := src.record(keys[i][0], keys[i][1])).file, r.offset))
        loader = self._loader
        assert loader is not None
        futures = [(idx, pool.submit(loader, keys[idx][0], keys[idx][1])) for idx in order]
        out: list[Any] = [None] * len(keys)
        try:
            for idx, f in futures:
                out[idx] = f.result()
            return out
        except BaseException:
            for _, f in futures:
                f.cancel()
            for _, f in futures:
                if not f.cancelled():
                    f.exception()
            raise

    def _read(self, layer: int, expert: int) -> np.ndarray:
        """cache の読み（loader）。先読み済みならその bytes（同じ関数で同じ範囲を読んだもの）を使い、無ければ file を読む。"""
        injected = self._injected.pop((layer, expert), None)
        if injected is not None:
            return injected
        direct = self._direct_view_fn
        if direct is not None:
            return direct(layer, expert)
        prefetcher = self.prefetcher
        if prefetcher is not None:
            got = prefetcher.take(layer, expert)
            if got is not None:
                return got  # type: ignore[no-any-return]
        return self._read_file(layer, expert)

    def _read_file(self, layer: int, expert: int) -> np.ndarray:
        """expert の連続 bytes を1回だけ読み、raw 計算と tensor view の両方に使う。

        E-H17: 確保した uint8 の配列へ直接読む（従来は file の bytes を作ってから bytearray へ写す 2 回の確保と copy）。値は同じ。
        """
        try:
            out = self._spare.pop()  # 使い回し（全 byte を読み直すので前の値は残らない。読めなければ BLOCK で捨てる）
            self.recycled += 1
        except IndexError:
            out = np.empty(self.expert_bytes, dtype=np.uint8)
        self.source.read_into(layer, expert, out)
        return out
