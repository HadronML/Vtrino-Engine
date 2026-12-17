"""E-H8b 段 4: 2 段 cache の GPU 段の選び方（差し替え可能な口）。torch 非依存。

- GPU 段に置く (層, expert) は、turn の始まりに 1 回だけ方針（Policy）で選ぶ。途中の入れ替えは BLOCK する。
- 既定の方針 TopUtilityPolicy は D1 の有用度（層×expert の行列）の上位 capacity 件を選ぶ。同点は (層, expert) の小さい順。
- 方針は choose(utility, capacity) を持つ口。LRU・使用回数・D1 の比較は、同じ口に別の方針を渡して行う。
- 方針の戻りは件数（capacity 以下）と範囲（層・expert の範囲内）を検査し、外れたら BLOCK する（黙って段を広げない）。
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from vtrino_engine.errors import BlockError

Key = tuple[int, int]


class SegmentPolicy(Protocol):
    """GPU 段の選び方の口。utility は層×expert の有用度、戻りは選んだ (層, expert) の集合。"""

    def choose(self, utility: np.ndarray, capacity: int) -> frozenset[Key]:
        """capacity 件以下の (層, expert) を返す。"""
        ...


class TopUtilityPolicy:
    """既定: 有用度（D1）の高い順に capacity 件。同点は (層, expert) の小さい順（決定的）。

    `min_per_layer > 0` かつ `capacity >= layers * min_per_layer` の時は、各層の上位 `min_per_layer` 件を先に
    確保してから残り枠を全層横断の有用度順で配る（`--gpu-standin` 有効時に 8 GB VRAM 等で特定層が 10 枠未満へ
    飢えて stand-in が黙って無効化される現象を防ぐ）。
    """

    def __init__(self, *, min_per_layer: int = 0) -> None:
        if type(min_per_layer) is not int or min_per_layer < 0:
            raise BlockError("BLOCK min_per_layer must be a non-negative integer")
        self.min_per_layer = min_per_layer

    def choose(self, utility: np.ndarray, capacity: int) -> frozenset[Key]:
        """有用度の上位 capacity 件の (層, expert) の集合。capacity が 0 なら空。"""
        if capacity == 0:
            return frozenset()
        layers, experts = utility.shape
        floor_k = min(self.min_per_layer, experts)
        if floor_k > 0 and capacity >= layers * floor_k:
            u = np.asarray(utility, dtype=np.float64)
            per_layer_order = np.argsort(-u, axis=1, kind="stable")[:, :floor_k]
            picked = np.zeros((layers, experts), dtype=bool)
            picked[np.arange(layers)[:, None], per_layer_order] = True
            rem = capacity - layers * floor_k
            if rem > 0:
                rest = np.where(picked, -np.inf, u).reshape(-1)
                extra = np.lexsort((np.arange(rest.size), -rest))[:rem]
                picked.reshape(-1)[extra] = True
            ys, xs = np.nonzero(picked)
            return frozenset((int(y), int(x)) for y, x in zip(ys, xs, strict=True))
        flat = utility.reshape(-1)
        # 有用度の降順、同点は添字（層×expert の行優先）の昇順。lexsort は最後のキーが主。
        order = np.lexsort((np.arange(flat.size), -flat))[:capacity]
        return frozenset((int(i // experts), int(i % experts)) for i in order)


class GpuSegment:
    """2 段 cache の GPU 段の集合。turn の始まりに 1 回だけ選び、途中は固定する。"""

    def __init__(self, *, layers: int, experts: int, capacity: int, policy: SegmentPolicy) -> None:
        """寸法・GPU 段の件数・方針を受け取る。capacity は 0 以上（負は BLOCK）。"""
        if type(capacity) is not int or capacity < 0:
            raise BlockError("BLOCK GPU segment capacity must be a non-negative integer")
        self._layers = layers
        self._experts = experts
        self._capacity = capacity
        self._policy = policy
        self._keys_set: set[Key] = set()
        self._keys_frozen: frozenset[Key] | None = frozenset()
        self._layer_counts: list[int] = [0] * layers
        self._in_turn = False

    @property
    def min_per_layer(self) -> int:
        """Per-layer GPU slot floor enforced by the active segment policy (0 when disabled)."""
        return int(getattr(self._policy, "min_per_layer", 0))

    @property
    def layer_counts(self) -> tuple[int, ...]:
        """Current number of keys assigned to each layer in this segment."""
        return tuple(self._layer_counts)

    @property
    def gpu_keys(self) -> frozenset[Key]:
        """GPU 段の (層, expert) の集合（turn の始まりの選択）。"""
        frozen = self._keys_frozen
        if frozen is None:
            frozen = frozenset(self._keys_set)
            self._keys_frozen = frozen
        return frozen

    @property
    def shape(self) -> tuple[int, int]:
        """(層の数, 層あたりの expert の数)。"""
        return self._layers, self._experts

    @property
    def capacity(self) -> int:
        """GPU 段の件数の上限（device の row の数）。"""
        return self._capacity

    @property
    def in_turn(self) -> bool:
        """turn の中（選択が固定されている）か。"""
        return self._in_turn

    def begin_turn(self, utility: np.ndarray) -> None:
        """turn の始まりに GPU 段を選ぶ。同じ turn の中での再選択は BLOCK する（途中で入れ替えない）。"""
        if self._in_turn:
            raise BlockError("BLOCK GPU segment is fixed for the whole turn (no re-selection inside a turn)")
        if utility.shape != (self._layers, self._experts):
            raise BlockError("BLOCK utility shape must be [layers, experts]")
        chosen = self._policy.choose(utility, self._capacity)
        if len(chosen) > self._capacity:
            raise BlockError("BLOCK policy chose more keys than the GPU segment capacity")
        for layer, expert in chosen:
            if not (0 <= layer < self._layers and 0 <= expert < self._experts):
                raise BlockError("BLOCK policy chose a key outside the layer/expert range")
        self._keys_set = set(chosen)
        self._keys_frozen = frozenset(chosen)
        counts = [0] * self._layers
        for layer, _ in chosen:
            counts[layer] += 1
        self._layer_counts = counts
        self._in_turn = True

    def adjust(self, add: frozenset[Key], remove: frozenset[Key]) -> None:
        """E-H20（実験・既定 off の適応の入替え）: turn の途中で GPU 段の key を入れ替える。

        turn の中だけ許す。remove は今の GPU 段の key、add は GPU 段の外の key で、入替え後も容量以下（範囲外・重複は BLOCK）。
        """
        if not self._in_turn:
            raise BlockError("BLOCK GPU segment adjust is only inside a turn")
        ks = self._keys_set
        if not remove.issubset(ks) or not add.isdisjoint(ks) or not add.isdisjoint(remove):
            raise BlockError("BLOCK GPU segment adjust: remove must be inside and add outside the segment")
        for layer, expert in add:
            if not (0 <= layer < self._layers and 0 <= expert < self._experts):
                raise BlockError("BLOCK GPU segment adjust: key outside the layer/expert range")
        if len(ks) - len(remove) + len(add) > self._capacity:
            raise BlockError("BLOCK GPU segment adjust exceeds the capacity")
        ks.difference_update(remove)
        ks.update(add)
        for layer, _ in remove:
            self._layer_counts[layer] -= 1
        for layer, _ in add:
            self._layer_counts[layer] += 1
        self._keys_frozen = None

    def end_turn(self) -> None:
        """turn の終わり。次の turn の始まりで再選択できるようにする。"""
        self._in_turn = False

    def tier_of(self, key: Key) -> str:
        """(層, expert) の段。GPU 段なら "gpu"、それ以外は "ram"。"""
        return "gpu" if key in self._keys_set else "ram"


__all__ = ["GpuSegment", "SegmentPolicy", "TopUtilityPolicy"]
