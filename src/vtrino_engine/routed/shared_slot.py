"""routed の共有 slot 置き場（部品B2）の純粋ロジック（torch・vLLM 非依存、numpy のみ）。

設計（正本）:
- GPU 上の routed は、全層で共有する1つの置き場（`SharedStore`、budget 個の slot、各 slot は 1 expert 分）を持つ。
  層ごとの容量は持たない。P2T の allocator は各層 K≥10 を確保した後、残りを全層横断で utility の大きい順に
  配るため、層別の本数は pool ごとに大きく変わる（実測: 48 層中 28 層が 132 を超える）。
- 論理 expert → 置き場 index の対応表（`slot_map`、層×512 の int32）。pool 内は 0..budget−1、pool 外は −1。
  この表を Marlin MoE（vLLM 0.31.0 `fused_marlin_moe`）の `expert_map` に渡し、`w1/w2` は共有置き場 `[budget, ...]`
  を渡す。`E = w1.size(0) = budget` になり、`global_num_experts` は論理 512 を明示する（既定 −1 では E が使われる）。
- 差分（`diff_pool`）: 新 pool の (層, expert) のうち現置き場に無いものだけを転送対象にする。空き slot を先に使い、
  空きが無ければ「旧 pool にあり新 pool に無い」expert を持つ slot を追い出す。追い出しは slot 番号の昇順で決定的。
  同じ (層, expert) は動かさない。

本モジュールは GPU・転送を行わない。転送の実行は部品B2 の runner 側。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from vtrino_engine.errors import BlockError

EMPTY = -1


@dataclass(frozen=True)
class SharedStore:
    """全層共有の slot 置き場の寸法。slots は budget（層数×K 以上・層数×expert 以下）。"""

    slots: int
    layers: int
    experts: int
    min_k: int
    reserve: int = 0  # 検証 block の予備の物理 slot 数（動的 cache だけが使う。固定 pool は 0）

    def __post_init__(self) -> None:
        """寸法と範囲を検査する（黙って範囲を変えない）。"""
        for name, value in (("slots", self.slots), ("layers", self.layers), ("experts", self.experts), ("min_k", self.min_k), ("reserve", self.reserve)):
            if type(value) is not int:
                raise BlockError(f"BLOCK {name} must be an int")
        if self.layers <= 0 or self.experts <= 0 or self.min_k <= 0:
            raise BlockError("BLOCK layers, experts, and min_k must be positive")
        if self.reserve < 0:
            raise BlockError("BLOCK reserve must be ≥ 0")
        if not self.layers * self.min_k <= self.slots <= self.layers * self.experts:
            raise BlockError(
                f"BLOCK budget {self.slots} out of range: must be ≥ layers×K ({self.layers * self.min_k}) and ≤ layers×expert ({self.layers * self.experts})"
            )

    def check_pool(self, pool: np.ndarray) -> None:
        """pool（層×expert の bool）を検査する。形・K 下限・総数（≤ slots）を満たさなければ BLOCK する。"""
        p = np.asarray(pool)
        if p.dtype != np.bool_ or p.shape != (self.layers, self.experts):
            raise BlockError(f"BLOCK pool must be a bool of shape ({self.layers}×{self.experts})")
        counts = p.sum(axis=1)
        if bool((counts < self.min_k).any()):
            raise BlockError(f"BLOCK layer K is below minimum {self.min_k} (pool minimum {int(counts.min())})")
        total = int(counts.sum())
        if total > self.slots:
            raise BlockError(f"BLOCK total pool count {total} exceeds the shared store slot count {self.slots}")


@dataclass(frozen=True)
class SharedSlotPlan:
    """共有置き場の内容。slot_key[s] は slot s が持つ `layer * experts + expert`（空きは −1）。"""

    store: SharedStore
    slot_key: np.ndarray = field(repr=False)

    @classmethod
    def initial(cls, pool: np.ndarray, store: SharedStore) -> SharedSlotPlan:
        """pool を配置済みの状態を作る（初回の一括配置）。(層, expert) の昇順で slot 0.. に入る。"""
        store.check_pool(pool)
        keys = np.flatnonzero(np.asarray(pool).reshape(-1)).astype(np.int64)
        slot_key = np.full(store.slots, EMPTY, dtype=np.int64)
        slot_key[: keys.size] = keys
        return cls(store=store, slot_key=slot_key)


def slot_map(plan: SharedSlotPlan) -> np.ndarray:
    """現在の置き場の内容から対応表（層×expert の int32、pool 外 −1）を作る。値は置き場 index。"""
    store = plan.store
    mapping = np.full(store.layers * store.experts, -1, dtype=np.int32)
    occupied = np.flatnonzero(plan.slot_key >= 0)
    mapping[plan.slot_key[occupied]] = occupied.astype(np.int32)
    return mapping.reshape(store.layers, store.experts)


@dataclass(frozen=True)
class Move:
    """1 slot の更新。slot に (layer, expert) を H2D で入れる。evict は同じ slot から追い出す旧 (layer, expert)（空きなら None）。"""

    slot: int
    layer: int
    expert: int
    evict: tuple[int, int] | None


@dataclass(frozen=True)
class SlotDiff:
    """pool 切替えの差分。moves は新 expert の昇順（同じ入力で同じ順序）。"""

    moves: tuple[Move, ...]

    @property
    def count(self) -> int:
        """転送する expert 数（= moves の数）。"""
        return len(self.moves)


def diff_pool(plan: SharedSlotPlan, new_pool: np.ndarray, store: SharedStore) -> SlotDiff:
    """現在の置き場から new_pool へ切り替える差分を求める（同じ (層, expert) は動かさない）。

    新 pool の検査（形・K 下限・総数）は `store.check_pool` が行う。計画の寸法と store が一致しなければ BLOCK する。
    """
    if plan.store != store:
        raise BlockError("BLOCK store dimensions do not match the plan")
    store.check_pool(new_pool)
    new_keys = np.flatnonzero(np.asarray(new_pool).reshape(-1)).astype(np.int64)
    new_set = {int(k) for k in new_keys}
    current = {int(k) for k in plan.slot_key if k >= 0}
    needed = [int(k) for k in new_keys if int(k) not in current]
    free = [int(s) for s in np.flatnonzero(plan.slot_key < 0)]
    evictable = [int(s) for s in np.flatnonzero(plan.slot_key >= 0) if int(plan.slot_key[s]) not in new_set]
    targets = free + evictable
    if len(needed) > len(targets):
        raise BlockError("BLOCK required experts exceed the store's free slots and eviction candidates (capacity check inconsistency)")
    moves: list[Move] = []
    for key, slot in zip(needed, targets, strict=False):
        old = int(plan.slot_key[slot])
        evict = None if old < 0 else (old // store.experts, old % store.experts)
        moves.append(Move(slot=slot, layer=key // store.experts, expert=key % store.experts, evict=evict))
    return SlotDiff(moves=tuple(moves))


def apply_diff(plan: SharedSlotPlan, diff: SlotDiff) -> SharedSlotPlan:
    """差分を置き場の内容へ適用した新しい計画を返す（元の plan は変えない）。"""
    slot_key = plan.slot_key.copy()
    for move in diff.moves:
        slot_key[move.slot] = move.layer * plan.store.experts + move.expert
    return SharedSlotPlan(store=plan.store, slot_key=slot_key)
