"""P2T pool の routed expert を RAM に常駐させる置き場（CPU・numpy のみ、torch 非依存）。

部品 B2 の共有 slot 置き場（`shared_slot`）の差分規則をそのまま使い回し、置き場の実体を CPU の RAM に持つ。
- 置き場は slot 数（P2T budget、既定 6,300）× 1 expert の bytes の連続 buffer を1回だけ確保する（OS が使う時に page を割当てる）。
- pool の切替えでは `diff_pool` の差分だけを `ExpertSource` から読み込み、同じ (層, expert) は動かさない。
- 引く側は (層, expert) → slot の対応表で buffer の1行を見る。pool 外は None（呼出側が miss として明示的に扱う）。
"""

from __future__ import annotations

import numpy as np

from vtrino_engine.errors import BlockError
from vtrino_engine.routed.shared_slot import EMPTY, SharedSlotPlan, SharedStore, apply_diff, diff_pool, slot_map
from vtrino_engine.routed.source import ExpertSource


class ResidentPool:
    """pool の expert を RAM 上の共有 slot に常駐させる。切替えは差分読込。"""

    def __init__(self, source: ExpertSource, store: SharedStore) -> None:
        """置き場を確保する。expert の bytes は全 expert で同じことを要求する（違えば BLOCK）。"""
        sizes = {source.record(layer, expert).size for layer in range(store.layers) for expert in range(store.experts)}
        if len(sizes) != 1:
            raise BlockError("BLOCK routed expert bytes differ per expert (do not fit the shared slot)")
        self.expert_bytes = sizes.pop()
        self.source, self.store = source, store
        self.buffer = np.empty((store.slots, self.expert_bytes), dtype=np.uint8)
        self.plan = SharedSlotPlan(store=store, slot_key=np.full(store.slots, EMPTY, dtype=np.int64))
        self.map = slot_map(self.plan)
        self.loaded = 0
        self.misses = 0

    def switch(self, pool: np.ndarray) -> int:
        """pool（層×expert の bool）へ切り替え、読み込んだ expert 数を返す。容量・K 下限の違反は BLOCK。"""
        diff = diff_pool(self.plan, np.asarray(pool, dtype=bool), self.store)
        for move in diff.moves:
            raw = self.source.read(move.layer, move.expert)
            self.buffer[move.slot] = np.frombuffer(raw, dtype=np.uint8)
        self.plan = apply_diff(self.plan, diff)
        self.map = slot_map(self.plan)
        self.loaded += diff.count
        return diff.count

    def raw(self, layer: int, expert: int) -> np.ndarray | None:
        """常駐していれば buffer の1行（コピーしない view）、pool 外なら None。"""
        slot = int(self.map[layer, expert])
        return None if slot < 0 else self.buffer[slot]

    def pool_loader(self, old: tuple[tuple[int, ...], ...], new: tuple[tuple[int, ...], ...]) -> int:
        """`TwoPhasePool.loader` の口（層ごとの許可 expert ID → bool 行列）。old は使わない（置き場が正本）。"""
        del old
        pool = np.zeros((self.store.layers, self.store.experts), dtype=bool)
        for layer, allowed in enumerate(new):
            pool[layer, list(allowed)] = True
        return self.switch(pool)
