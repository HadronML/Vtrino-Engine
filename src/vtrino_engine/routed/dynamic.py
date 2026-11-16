"""動的 cache（routed の全部動的 cache、LRU）の状態機械。torch・vLLM 非依存。

規則（決定 2026-11-16）:
- 合計 capacity slot を全部動的 cache にする（層で分けない）。初期化は decode router（D1）の utility の順。
- 追い出しは LRU（最も古く使われたものから）。初期化で utility の低いものを先頭に置くので、効用の低いものから追い出す。
- 使った expert は末尾へ移す（touch）。LFU は採らない（ここには実装しない）。
- 1 呼出しで読む expert は互いに追い出さない。cache に無い expert の使用・二重登録・範囲外は BLOCK する（黙って読み替えない）。

値（配布の位置の bytes、GPU の slot など）は任意の object。`place`・`vacate` で置き場の書込み・解放を通知する。
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Any

import numpy as np

from vtrino_engine.errors import BlockError
from vtrino_engine.routed.shared_slot import SharedStore
from vtrino_engine.routed.source import ExpertSource

Key = tuple[int, int]
Loader = Callable[[int, int], Any]
Hook = Callable[[int, int, int], None]  # (slot, layer, expert)


class DynamicResident:
    """(層, expert) → slot の LRU cache。容量は全層で共有する。"""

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
    ) -> None:
        """寸法と読込みの hook を検査して受ける。容量・層・expert は正の整数（bool 除く）。"""
        for name, value in (("capacity", capacity), ("layers", layers), ("experts", experts)):
            if type(value) is not int or value <= 0:
                raise BlockError(f"BLOCK {name} must be a positive integer")
        if type(expert_bytes) is not int or expert_bytes < 0:
            raise BlockError("BLOCK expert_bytes must be an integer ≥ 0")
        self.capacity, self.layers, self.experts = capacity, layers, experts
        self.expert_bytes = expert_bytes
        self._loader, self._place, self._vacate = loader, place, vacate
        self._settle: Callable[[], None] | None = None  # 入替えの終わりに呼ぶ（device slot の copy の完了待ち）
        self._lru: OrderedDict[Key, int] = OrderedDict()  # 先頭ほど古い（追い出し候補）
        self._values: list[Any] = [None] * capacity
        self._free: list[int] = list(range(capacity))
        self._utility: np.ndarray | None = None
        self.loads = 0
        self.load_bytes = 0
        self.evictions = 0
        self.hits = 0

    # --- 内部 ---------------------------------------------------------------------------------

    def _check_key(self, key: Key) -> None:
        """層・expert の範囲を検査する（外れは BLOCK）。"""
        layer, expert = key
        if type(layer) is not int or type(expert) is not int or not (0 <= layer < self.layers and 0 <= expert < self.experts):
            raise BlockError(f"BLOCK expert key out of range: layer={layer} expert={expert}")

    def _take_free(self) -> int | None:
        """最も小さい空き slot を取る。無ければ None。"""
        if not self._free:
            return None
        self._free.sort()
        return self._free.pop(0)

    def _take_required(self) -> int:
        """空き slot を必ず取る。無ければ BLOCK（呼出側が容量を先に確かめている前提の検査）。"""
        slot = self._take_free()
        if slot is None:
            raise BlockError("BLOCK internal: no free slot although the capacity check passed")
        return slot

    def _load(self, key: Key, slot: int) -> None:
        """読込み（値・置き場の書込み・統計）。呼出側が slot を確保済みであること。"""
        value = self._loader(key[0], key[1]) if self._loader is not None else None
        self._values[slot] = value
        if self._place is not None:
            self._place(slot, key[0], key[1])
        self._lru[key] = slot
        self.loads += 1
        self.load_bytes += self.expert_bytes

    def _release(self, key: Key) -> int:
        """key を cache から外し、slot を空けて返す（置き場の解放・統計の追い出し）。"""
        slot = self._lru.pop(key)
        if self._vacate is not None:
            self._vacate(slot, key[0], key[1])
        self._values[slot] = None
        self._free.append(slot)
        self.evictions += 1
        return slot

    # --- 参照 ---------------------------------------------------------------------------------

    def contains(self, key: Key) -> bool:
        """(層, expert) が常駐しているか。"""
        return key in self._lru

    def order(self) -> list[Key]:
        """LRU の並び（先頭が最も古い＝追い出し候補）。"""
        return list(self._lru.keys())

    def resident_ids(self, layer: int) -> tuple[int, ...]:
        """層の常駐 expert ID（昇順）。"""
        if type(layer) is not int or not 0 <= layer < self.layers:
            raise BlockError("BLOCK layer out of range")
        return tuple(sorted(e for (lay, e) in self._lru if lay == layer))

    def slot_of(self, key: Key) -> int:
        """常駐の slot。無ければ BLOCK。"""
        if key not in self._lru:
            raise BlockError(f"BLOCK expert is not resident: {key}")
        return self._lru[key]

    def raw(self, layer: int, expert: int) -> Any:
        """常駐なら値（loader が返したもの）、無ければ None。"""
        slot = self._lru.get((layer, expert))
        return None if slot is None else self._values[slot]

    def get(self, layer: int, expert: int) -> Any:
        """常駐の値を返す。常駐でなければ BLOCK（黙って読まない）。"""
        if (layer, expert) not in self._lru:
            raise BlockError(f"BLOCK expert is not resident: layer={layer} expert={expert}")
        return self._values[self._lru[(layer, expert)]]

    # --- 更新 ---------------------------------------------------------------------------------

    def fill(self, keys: Iterable[Key]) -> None:
        """空の cache に初期内容を入れる（与えた順に読み、先頭ほど追い出されやすい）。"""
        if self._lru:
            raise BlockError("BLOCK fill requires an empty cache")
        items = list(keys)
        if len(items) > self.capacity or len(set(items)) != len(items):
            raise BlockError("BLOCK fill exceeds the capacity or contains duplicates")
        for key in items:
            self._check_key(key)
            self._load(key, self._take_required())
        self._settled()

    def admit(self, key: Key) -> Key | None:
        """1 expert を読む。空きが無ければ LRU の先頭を追い出す。追い出した key を返す（無ければ None）。"""
        self._check_key(key)
        if key in self._lru:
            raise BlockError(f"BLOCK expert is already resident: {key}")
        evicted: Key | None = None
        if not self._free:
            evicted = next(iter(self._lru))
            self._release(evicted)  # 解放された slot は空きに戻る（同じ呼出しで直ちに再利用する）
        self._load(key, self._take_required())
        return evicted

    def admit_many(self, keys: Iterable[Key], *, protect: Iterable[Key] = ()) -> tuple[Key, ...]:
        """複数 expert を読む。同じ呼出しで読むものと protect（この層で使う常駐）は追い出さない。

        入りきらなければ BLOCK（容量を超えて黙って捨てない）。追い出した key を LRU 順に返す。
        """
        items = list(keys)
        if len(set(items)) != len(items):
            raise BlockError("BLOCK duplicate keys in one admission")
        for key in items:
            self._check_key(key)
            if key in self._lru:
                raise BlockError(f"BLOCK expert is already resident: {key}")
        if len(items) > self.capacity:
            raise BlockError("BLOCK admission exceeds the cache capacity")
        need = len(items) - len(self._free)
        if need <= 0:
            for key in items:
                self._load(key, self._take_required())
            return ()
        protected = set(items) | set(protect)
        candidates = [k for k in self._lru if k not in protected]
        if need > len(candidates):
            raise BlockError("BLOCK cannot admit: not enough eviction candidates outside the protected set")
        evicted = tuple(candidates[:need])
        for key in evicted:
            self._release(key)
        for key in items:
            self._load(key, self._take_required())
        return evicted

    def touch(self, keys: Iterable[Key]) -> None:
        """使った expert を LRU の末尾へ移す。常駐でない key は BLOCK（黙って読み替えない）。"""
        for key in keys:
            if key not in self._lru:
                raise BlockError(f"BLOCK touched expert is not resident: {key}")
            self._lru.move_to_end(key)
            self.hits += 1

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
        need = len(to_load) - len(self._free)
        if need > 0:
            candidates = [k for k in self._lru if k not in wanted]
            if need > len(candidates):
                raise BlockError("BLOCK pool switch: not enough eviction candidates")
            for key in candidates[:need]:
                self._release(key)
        utility = self._utility
        if utility is not None:
            to_load.sort(key=lambda k: (utility[k[0], k[1]], k))
        for key in to_load:
            self._load(key, self._take_required())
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
        self._lru = OrderedDict((k, self._lru[k]) for k in keys)

    def snapshot(self) -> tuple[Key, ...]:
        """checkpoint: 常駐の並び（値は持たない。戻すときに読み直す）。"""
        return tuple(self._lru.keys())

    def restore(self, snap: tuple[Key, ...]) -> None:
        """checkpoint の並びへ戻す。足りない expert は読み直す（loader の呼出しとして数える）、余分は追い出す。"""
        target = list(snap)
        if len(set(target)) != len(target) or len(target) > self.capacity:
            raise BlockError("BLOCK snapshot has duplicates or exceeds the capacity")
        for key in target:
            self._check_key(key)
        keep = set(target)
        for key in [k for k in self._lru if k not in keep]:
            self._release(key)
            self.evictions -= 1  # restore の解放は追い出し統計に数えない
        for key in target:
            if key not in self._lru:
                self._load(key, self._take_required())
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

    def __init__(self, source: ExpertSource, store: SharedStore) -> None:
        """全 expert の同一 byte 数を検査し、既存の source 読みを loader にする。"""
        sizes = {source.record(layer, expert).size for layer in range(store.layers) for expert in range(store.experts)}
        if len(sizes) != 1:
            raise BlockError("BLOCK routed expert bytes differ per expert (do not fit the dynamic cache)")
        self.source, self.store = source, store
        super().__init__(store.slots, store.layers, store.experts, loader=self._read, expert_bytes=sizes.pop())

    def _read(self, layer: int, expert: int) -> np.ndarray:
        """expert の連続 bytes を1回だけ読み、raw 計算と tensor view の両方に使う。"""
        return np.frombuffer(bytearray(self.source.read(layer, expert)), dtype=np.uint8)
