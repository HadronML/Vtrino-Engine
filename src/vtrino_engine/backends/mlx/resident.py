"""MLX 上の routed expert 常駐置き場（第3段・方針 A）。

- 置き場の実体は MLX 配列（unified memory 上）。RAM に別の置き場 buffer を持たない（二重持ちなし）。
  配布 file からの読みは switch の中で expert ごとに行い、MLX へ写した後は numpy 側に残さない。
- 論理 pool の差分規則は `routed.shared_slot`（`diff_pool`・`apply_diff`・`slot_map`）をそのまま使う。
- MLX の配列は要素の書換えに全体の複製（ピーク 2 倍）を要する（実測: `store[i]=v` も `put_along_axis` も
  置き場全体の一時複製を作る）。そこで slot は `RESIDENT_BLOCK` 個ずつの block に分け、slot の書換えは
  その block だけを作り直す（block 1 個分の一時複製）。switch は差分を block ごとにまとめ、1 block を 1 回だけ作り直す。
- 計算は backend が block ごとに `mx.gather_qmm(mode="nvfp4", global_scale=…)` で行う（`backend.py`）。
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import numpy as np

from vtrino_engine.backends.mlx import quant as q
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.shared_slot import EMPTY, SharedSlotPlan, SharedStore, apply_diff, diff_pool, slot_map

RESIDENT_BLOCK = 32
PROJS: tuple[str, ...] = ("gate", "up", "down")
ExpertGetter = Callable[[int, int], Mapping[str, Any]]


def _np_of(value: Any) -> np.ndarray:
    """routed の tensor（numpy・torch）を numpy へ。"""
    if isinstance(value, np.ndarray):
        return value
    if hasattr(value, "detach") and hasattr(value, "numpy"):
        out: np.ndarray = np.asarray(value.detach().cpu().numpy())
        return out
    raise BlockError(f"BLOCK routed tensor type cannot be placed in MLX: {type(value).__name__}")


def expert_arrays(expert: Mapping[str, Any]) -> dict[str, tuple[mx.array, mx.array, mx.array]]:
    """1 expert（gate/up/down の data・scale・global）を nvfp4 の形（W U32・S U8・G FP32）へ並べる。値は配布の bit のまま。"""
    out: dict[str, tuple[mx.array, mx.array, mx.array]] = {}
    for proj in PROJS:
        try:
            data, block, gl = _np_of(expert[proj]), _np_of(expert[proj + ".scale"]), _np_of(expert[proj + ".global"])
        except KeyError as exc:
            raise BlockError(f"BLOCK routed expert is missing {exc.args[0]}") from exc
        gl = gl.reshape(-1)
        if gl.size != 1 or not float(gl[0]) > 0:
            raise BlockError("BLOCK NVFP4 global must be a positive FP32 scalar")
        w, s, g = q.routed_projection(data, block, float(gl[0]))
        out[proj] = (w, s, g)
    return out


@dataclass
class _Block:
    """block 1 個（slot の連続 RESIDENT_BLOCK 個）の MLX 配列。proj ごとに W[rows,O,I/8]・S[rows,O,I/16]・G[rows]。"""

    w: dict[str, mx.array]
    s: dict[str, mx.array]
    g: dict[str, mx.array]
    g_f: dict[str, float] | None = None  # block=1 用の global_scale スカラーキャッシュ（x5 融合カーネル向け）


class MLXResidentPool:
    """MLX に常駐する routed pool。切替えは差分の slot を含む block だけを作り直す。"""

    def __init__(self, store: SharedStore, get_expert: ExpertGetter, *, block: int = RESIDENT_BLOCK) -> None:
        """置き場の寸法を確定する（配列は切替えで作る）。expert の shape は (0,0) の expert から決める。"""
        if type(block) is not int or block < 1:
            raise BlockError("BLOCK resident block size must be a positive int")
        self.store, self.get_expert, self.block = store, get_expert, block
        self.plan = SharedSlotPlan(store=store, slot_key=np.full(store.slots, EMPTY, dtype=np.int64))
        self.map = slot_map(self.plan)
        self.n_blocks = -(-store.slots // block)
        self.blocks: list[_Block | None] = [None] * self.n_blocks
        probe = expert_arrays(get_expert(0, 0))
        self.expert_shapes: dict[str, tuple[int, ...]] = {proj: tuple(w.shape) for proj, (w, _s, _g) in probe.items()}
        self.scale_shapes: dict[str, tuple[int, ...]] = {proj: tuple(s.shape) for proj, (_w, s, _g) in probe.items()}
        self.loaded = 0  # switch で書き換えた slot の総数（差分の件数の合計）
        self.block_rebuilds = 0  # 作り直した block の総数

    def block_len(self, b: int) -> int:
        """block b の行数（最後の block は store.slots までの端数）。"""
        return min(self.block, self.store.slots - b * self.block)

    def switch(self, pool: np.ndarray) -> int:
        """pool（層×expert の bool）へ切り替え、書き換えた slot 数を返す。容量・K 下限の違反は BLOCK。"""
        diff = diff_pool(self.plan, np.asarray(pool, dtype=bool), self.store)
        by_block: dict[int, list[tuple[int, int, int]]] = {}
        for move in diff.moves:
            by_block.setdefault(move.slot // self.block, []).append((move.slot % self.block, move.layer, move.expert))
        for b in sorted(by_block):
            rows: dict[int, dict[str, tuple[mx.array, mx.array, mx.array]]] = {}
            for i, layer, expert in by_block[b]:
                arrays = expert_arrays(self.get_expert(layer, expert))
                for proj, (w, s, _g) in arrays.items():
                    if tuple(w.shape) != self.expert_shapes[proj] or tuple(s.shape) != self.scale_shapes[proj]:
                        raise BlockError("BLOCK routed expert shape differs from the resident store")
                rows[i] = arrays
            self.blocks[b] = self._rebuild(b, self.blocks[b], rows)
            self.block_rebuilds += 1
        self.plan = apply_diff(self.plan, diff)
        self.map = slot_map(self.plan)
        self.loaded += diff.count
        return diff.count

    def _rebuild(self, b: int, old: _Block | None, rows: dict[int, dict[str, tuple[mx.array, mx.array, mx.array]]]) -> _Block:
        """block b を作り直す。新しい行はそのまま、残す行は旧 block から切り出す（同じ bit）。空の行は 0（参照されない）。"""
        length = self.block_len(b)
        w: dict[str, mx.array] = {}
        s: dict[str, mx.array] = {}
        g: dict[str, mx.array] = {}
        for proj in PROJS:
            wp, sp, gp = [], [], []
            for i in range(length):
                if i in rows:
                    rw_, rs_, rg_ = rows[i][proj]
                    wp.append(rw_.reshape((1,) + self.expert_shapes[proj]))
                    sp.append(rs_.reshape((1,) + self.scale_shapes[proj]))
                    gp.append(rg_.reshape(1))
                elif old is not None:
                    wp.append(old.w[proj][i:i + 1])
                    sp.append(old.s[proj][i:i + 1])
                    gp.append(old.g[proj][i:i + 1])
                else:
                    wp.append(mx.zeros((1,) + self.expert_shapes[proj], dtype=mx.uint32))
                    sp.append(mx.zeros((1,) + self.scale_shapes[proj], dtype=mx.uint8))
                    gp.append(mx.zeros((1,), dtype=mx.float32))
            w[proj] = mx.concatenate(wp, axis=0)
            s[proj] = mx.concatenate(sp, axis=0)
            g[proj] = mx.concatenate(gp, axis=0)
        block = _Block(w, s, g)
        mx.eval(*w.values(), *s.values(), *g.values())
        return block

    def pool_loader(self, old: tuple[tuple[int, ...], ...], new: tuple[tuple[int, ...], ...]) -> int:
        """`TwoPhasePool.loader` の口（層ごとの許可 expert ID）。old は使わない（置き場が正本）。"""
        del old
        pool = np.zeros((self.store.layers, self.store.experts), dtype=bool)
        for layer, allowed in enumerate(new):
            pool[layer, list(allowed)] = True
        return self.switch(pool)

    def layer(self, layer: int) -> ResidentLayer:
        """層の expert の view（Executor の `experts[layer]` に渡す）。計算は backend が置き場から行う。"""
        if not 0 <= layer < self.store.layers:
            raise BlockError("BLOCK layer out of range")
        return ResidentLayer(self, layer)

    def slots_of(self, layer: int, experts: np.ndarray) -> np.ndarray:
        """(層, expert の配列) の置き場 index。pool 外が1つでもあれば BLOCK（黙って 0 にしない）。"""
        slots = self.map[layer, experts]
        if bool((slots < 0).any()):
            bad = int(experts[slots < 0][0])
            raise BlockError(f"BLOCK routed expert is not resident (pool miss): layer={layer} expert={bad}")
        return np.asarray(slots.astype(np.int64))


class ResidentLayer(Mapping[int, Mapping[str, Any]]):
    """1 層の常駐 expert の view。backend の `routed_moe` がこの型を見て置き場から計算する。

    expert の値（dict）は持たない。重みは置き場（MLX 配列）だけにある（二重持ちを作らない）。
    """

    def __init__(self, pool: MLXResidentPool, layer: int) -> None:
        self.pool, self._layer = pool, layer

    @property
    def layer(self) -> int:
        """この view の層（0 始まり）。"""
        return self._layer

    def __len__(self) -> int:
        return self.pool.store.experts

    def __iter__(self) -> Iterator[int]:
        return iter(range(self.pool.store.experts))

    def __getitem__(self, expert: int) -> Mapping[str, Any]:
        raise BlockError("BLOCK resident expert values are held only by the MLX store (use routed_moe)")


__all__ = ["RESIDENT_BLOCK", "MLXResidentPool", "ResidentLayer", "expert_arrays"]
