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


def _align16(n: int) -> int:
    """Metal の uint2/uint4 ロード整合のため 16 byte 境界へ切り上げる。"""
    return (n + 15) & ~15


@dataclass(frozen=True)
class ExpertBlobLayout:
    """block=1 単一 Metal バッファ（1-blob-per-expert）の配置情報。

    `g_is_raw=False`（`pack_expert_blob` 生成）は `off_g` 末尾に `gl * 2688` を 3 連格納する。
    `g_is_raw=True`（配布 safetensors からの直接ゼロコピー pread）はディスク上の生 `weight_scale_2`（`gl`）を
    `off_gg` / `off_gu` / `off_gd` の位置で直接参照し、CPU メモリコピーを 0 にする。
    """

    w_shapes: dict[str, tuple[int, int]]
    s_shapes: dict[str, tuple[int, int]]
    off_wg: int
    off_sg: int
    off_wu: int
    off_su: int
    off_wd: int
    off_sd: int
    off_g: int
    total_bytes: int
    off_gg: int = -1
    off_gu: int = -1
    off_gd: int = -1
    g_is_raw: bool = False

    def proj_offsets(self, proj: str) -> tuple[int, int, int]:
        """proj（gate/up/down）の (w_offset, s_offset, g_index) を返す。"""
        if proj == "gate":
            return self.off_wg, self.off_sg, 0
        if proj == "up":
            return self.off_wu, self.off_su, 1
        if proj == "down":
            return self.off_wd, self.off_sd, 2
        raise KeyError(proj)

    def g_offsets(self) -> tuple[int, int, int]:
        """(gate, up, down) の FP32 global_scale バイトオフセットを返す。"""
        gg = self.off_gg if self.off_gg >= 0 else self.off_g
        gu = self.off_gu if self.off_gu >= 0 else self.off_g + 4
        gd = self.off_gd if self.off_gd >= 0 else self.off_g + 8
        return gg, gu, gd

    def g_offset(self, proj: str) -> int:
        """指定 proj の FP32 global_scale バイトオフセットを返す。"""
        gg, gu, gd = self.g_offsets()
        if proj == "gate":
            return gg
        if proj == "up":
            return gu
        if proj == "down":
            return gd
        raise KeyError(proj)


def pack_expert_blob(
    expert: Mapping[str, Any],
    *,
    out_buf: np.ndarray | None = None,
) -> tuple[np.ndarray, ExpertBlobLayout, dict[str, float]]:
    """1 expert（gate/up/down）を単一連続 `uint8` バッファ（16B 整合）＋ layout ＋ global_scale 辞書へ詰める（CPU 専用）。

    `out_buf` に事前確保済みの `uint8[total_bytes]` を渡すと、macOS 大規模 malloc のページフォールトと
    2.76 MB ゼロ埋めを省いて再利用できる（整合パディングの数 byte だけを明示的に 0 埋めし bit 完全一致を保つ）。
    """
    parts: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    w_shapes: dict[str, tuple[int, int]] = {}
    s_shapes: dict[str, tuple[int, int]] = {}
    for proj in PROJS:
        try:
            data, block, gl = _np_of(expert[proj]), _np_of(expert[proj + ".scale"]), _np_of(expert[proj + ".global"])
        except KeyError as exc:
            raise BlockError(f"BLOCK routed expert is missing {exc.args[0]}") from exc
        gl = gl.reshape(-1)
        if gl.size != 1 or not float(gl[0]) > 0:
            raise BlockError("BLOCK NVFP4 global must be a positive FP32 scalar")
        if data.dtype != np.uint8 or block.dtype != np.uint8 or data.ndim != 2 or block.ndim != 2:
            raise ValueError("routed data/block must be 2-D uint8")
        out, half = int(data.shape[0]), int(data.shape[1])
        if half % 4 != 0 or tuple(block.shape) != (out, half * 2 // q.GROUP_FP4):
            raise ValueError("routed shape does not match U32 packing (I/2 a multiple of 4) and group16")
        scale = float(np.float32(float(gl[0])) * np.float32(q.NVFP4_GLOBAL_DIVISOR))
        parts[proj] = (np.ascontiguousarray(data), np.ascontiguousarray(block), scale)
        w_shapes[proj] = (out, half // 4)
        s_shapes[proj] = (out, int(block.shape[1]))

    off_wg = 0
    off_sg = _align16(off_wg + parts["gate"][0].nbytes)
    off_wu = _align16(off_sg + parts["gate"][1].nbytes)
    off_su = _align16(off_wu + parts["up"][0].nbytes)
    off_wd = _align16(off_su + parts["up"][1].nbytes)
    off_sd = _align16(off_wd + parts["down"][0].nbytes)
    off_g = _align16(off_sd + parts["down"][1].nbytes)
    total_bytes = _align16(off_g + 12)

    if (
        out_buf is not None
        and out_buf.dtype == np.uint8
        and out_buf.shape == (total_bytes,)
        and out_buf.flags.c_contiguous
        and out_buf.flags.writeable
    ):
        buf = out_buf
    else:
        buf = np.empty(total_bytes, dtype=np.uint8)
    g_f: dict[str, float] = {}
    for proj, off_w, off_s, next_off, gi in (
        ("gate", off_wg, off_sg, off_wu, 0),
        ("up", off_wu, off_su, off_wd, 1),
        ("down", off_wd, off_sd, off_g, 2),
    ):
        d_arr, s_arr, sc = parts[proj]
        end_w = off_w + d_arr.nbytes
        buf[off_w:end_w] = d_arr.reshape(-1)
        if end_w < off_s:
            buf[end_w:off_s] = 0
        end_s = off_s + s_arr.nbytes
        buf[off_s:end_s] = s_arr.reshape(-1)
        if end_s < next_off:
            buf[end_s:next_off] = 0
        buf[off_g + gi * 4:off_g + (gi + 1) * 4].view(np.float32)[0] = np.float32(sc)
        g_f[proj] = sc
    if off_g + 12 < total_bytes:
        buf[off_g + 12:total_bytes] = 0

    layout = ExpertBlobLayout(
        w_shapes=w_shapes,
        s_shapes=s_shapes,
        off_wg=off_wg,
        off_sg=off_sg,
        off_wu=off_wu,
        off_su=off_su,
        off_wd=off_wd,
        off_sd=off_sd,
        off_g=off_g,
        total_bytes=total_bytes,
    )
    return buf, layout, g_f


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


class _Block:
    """block 1 個（slot の連続 RESIDENT_BLOCK 個）の MLX 配列。proj ごとに W[rows,O,I/8]・S[rows,O,I/16]・G[rows]。

    block=1 の 1-blob-per-expert 経路では単一の Metal バッファ `blob` のみを確保し、
    `.w`/`.s`/`.g` は参照された時だけゼロコピー view として生成する（余分な Metal 確保なし）。
    """

    __slots__ = ("_g", "_s", "_w", "arena_idx", "blob", "blob_layout", "g_f")

    def __init__(
        self,
        w: dict[str, mx.array] | None = None,
        s: dict[str, mx.array] | None = None,
        g: dict[str, mx.array] | None = None,
        *,
        g_f: dict[str, float] | None = None,
        blob: mx.array | None = None,
        blob_layout: ExpertBlobLayout | None = None,
        arena_idx: int = -1,
    ) -> None:
        self._w = w
        self._s = s
        self._g = g
        self.g_f = g_f
        self.blob = blob
        self.blob_layout = blob_layout
        self.arena_idx = arena_idx

    @classmethod
    def from_blob(
        cls,
        blob: mx.array,
        layout: ExpertBlobLayout,
        g_f: dict[str, float],
        *,
        arena_idx: int = -1,
    ) -> _Block:
        """評価済みの単一 `blob` から 1-expert `_Block` を作る（`.w`/`.s`/`.g` は遅延ゼロコピー view）。"""
        return cls(None, None, None, g_f=g_f, blob=blob, blob_layout=layout, arena_idx=arena_idx)

    def _materialize_views(self) -> None:
        assert self.blob is not None and self.blob_layout is not None
        blob = self.blob
        lay = self.blob_layout
        w: dict[str, mx.array] = {}
        s: dict[str, mx.array] = {}
        g: dict[str, mx.array] = {}
        for proj in PROJS:
            off_w, off_s, _gi = lay.proj_offsets(proj)
            ws = lay.w_shapes[proj]
            ss = lay.s_shapes[proj]
            wn = ws[0] * ws[1] * 4
            sn = ss[0] * ss[1]
            w[proj] = blob[off_w:off_w + wn].view(mx.uint32).reshape((1,) + ws)
            s[proj] = blob[off_s:off_s + sn].reshape((1,) + ss)
            if lay.g_is_raw:
                if self.g_f is not None and proj in self.g_f:
                    g[proj] = mx.array([self.g_f[proj]], dtype=mx.float32)
                else:
                    goff = lay.g_offset(proj)
                    g[proj] = blob[goff:goff + 4].view(mx.float32) * mx.array(q.NVFP4_GLOBAL_DIVISOR, dtype=mx.float32)
            else:
                goff = lay.g_offset(proj)
                g[proj] = blob[goff:goff + 4].view(mx.float32)
        mx.eval(*w.values(), *s.values(), *g.values())
        self._w, self._s, self._g = w, s, g

    @property
    def w(self) -> dict[str, mx.array]:
        if self._w is None:
            self._materialize_views()
        assert self._w is not None
        return self._w

    @property
    def s(self) -> dict[str, mx.array]:
        if self._s is None:
            self._materialize_views()
        assert self._s is not None
        return self._s

    @property
    def g(self) -> dict[str, mx.array]:
        if self._g is None:
            self._materialize_views()
        assert self._g is not None
        return self._g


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


__all__ = ["RESIDENT_BLOCK", "ExpertBlobLayout", "MLXResidentPool", "ResidentLayer", "expert_arrays", "pack_expert_blob"]
