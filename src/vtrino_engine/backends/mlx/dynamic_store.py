"""MLX 上の動的 cache の置き場（全層共有・LRU・slot 単位の書換え）。

- 規則（LRU・追い出し・保護）の正本は `routed.dynamic.DynamicResident`。ここはその hook（loader・place・vacate）で
  MLX の配列を書き換える層だけを持つ。
- 値は `RESIDENT_BLOCK` 個の slot ごとの block（`backends/mlx/resident.py` と同じ nvfp4 の形: W U32・S U8・G FP32）。
  1 slot の書換えは、その slot を含む block 1 個だけを作り直す（block 1 個分の一時複製）。
- 読込み（`get_expert`）は配布の bit のまま並べる（`expert_arrays`）。値の再量子化はしない。
- 読んだ値は `_place` へ渡すまでの 1 件だけ持つ（`DynamicResident._load` は loader → place の順に呼ぶ）。
  LRU の全件は読み直さない。
- 固定 pool（`MLXResidentPool`・差分の pool 切替え）は触らない。比較用に残る。
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from typing import Any

import mlx.core as mx
import numpy as np

from vtrino_engine.backends.mlx.resident import PROJS, RESIDENT_BLOCK, _Block, expert_arrays
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.dynamic import DynamicResident

ExpertGetter = Callable[[int, int], Mapping[str, Any]]
Arrays = dict[str, tuple[mx.array, mx.array, mx.array]]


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
                 block: int = RESIDENT_BLOCK, reserve_slots: int = 0, expert_bytes: int = 0) -> None:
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
        self.blocks: list[_Block | None] = [None] * self.n_blocks
        self.block_rebuilds = 0
        self._shapes: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] | None = None
        self._loaded: Arrays | None = None  # loader が読んだ直後の値（place が slot へ書いたら消す）
        self.resident = DynamicResident(capacity, layers, experts, loader=self._read, place=self._place,
                                        vacate=self._vacate, reserve_slots=reserve_slots, expert_bytes=expert_bytes)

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

    def block_len(self, b: int) -> int:
        """block b の行数（最後の block は capacity までの端数）。"""
        return min(self.block, self.physical_slots - b * self.block)

    def _read(self, layer: int, expert: int) -> Arrays:
        """配布の expert を nvfp4 の形で読む。寸法は最初の expert で決め、以後は一致を検査する。"""
        arrays = expert_arrays(self.get_expert(layer, expert))
        shapes = {proj: (tuple(w.shape), tuple(s.shape)) for proj, (w, s, _g) in arrays.items()}
        if self._shapes is None:
            self._shapes = shapes
        elif shapes != self._shapes:
            raise BlockError("BLOCK dynamic expert shape differs from the store")
        self._loaded = arrays
        return arrays

    def _place(self, slot: int, layer: int, expert: int) -> None:
        """直前に読んだ expert を slot へ書く（slot を含む block だけを作り直す）。"""
        del layer, expert
        if self._loaded is None:
            raise BlockError("BLOCK dynamic store place without a loaded expert")
        b = slot // self.block
        rows = self._block_rows(b, slot)
        self.blocks[b] = self._rebuild(b, rows)
        self.block_rebuilds += 1
        self._loaded = None

    def _vacate(self, slot: int, layer: int, expert: int) -> None:
        """追い出した slot の値は次の書込みで上書きされる（参照されない）。何もしない。"""
        del slot, layer, expert

    def _block_rows(self, b: int, new_slot: int) -> dict[int, Arrays]:
        """block b の行。LRU に今載っている slot だけ旧 block から切り出して引き継ぎ（同じ bit）、新しい slot は読んだ値。

        追い出し済みの slot は引き継がない（参照されず、残すと旧い値が増え続けるため）。
        """
        if self._loaded is None:
            raise BlockError("BLOCK dynamic store has no loaded value for the slot")
        live = {slot for slot in self.resident.occupied_slots() if slot // self.block == b and slot != new_slot}
        rows: dict[int, Arrays] = {}
        old = self.blocks[b]
        if old is not None:
            for slot in live:
                i = slot % self.block
                rows[i] = {proj: (old.w[proj][i:i + 1], old.s[proj][i:i + 1], old.g[proj][i:i + 1]) for proj in PROJS}
        rows[new_slot % self.block] = self._loaded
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
