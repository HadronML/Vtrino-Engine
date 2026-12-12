"""P2T pool の切替え点と、pool 差分を読む差し替え可能な hook。

- 1 forward ごとに phase（prefill/decode）を pool へ渡す。phase が prefill から decode へ変わる時だけ、
  蓄積した prefill の mask 前観測（層×expert の mass）から decode pool を決め、loader で差分を読む。
- 既定 loader は「切替え時に全差分を読み、完了を待つ」（決定 2026-11-10 の既定）。読込方針は後で差し替える。
- 観測は mask 前の値だけ（request_flow・routing_observe と同じ定義）。許可集合の選択結果を観測に入れない。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import numpy as np

Phase = Literal["prefill", "decode"]
Pool = tuple[tuple[int, ...], ...]
TOP_K = 10
LAYERS_PER_POOL = 48


class PoolLoader(Protocol):
    """pool の切替え差分を読む hook。戻り値は新たに読み込むべき (層, expert) の数。"""

    def load(self, old: Pool, new: Pool) -> int:
        """old から new への差分を読み、完了まで待つ。読込方針の差し替え点。"""
        ...


def full_diff_loader(old: Pool, new: Pool) -> int:
    """既定: 切替え時に全差分を一度に読み、戻る前に完了させる。読込件数だけを返す。"""
    if len(old) != len(new):
        raise ValueError("pool layer count mismatch")
    count = 0
    for before, after in zip(old, new, strict=True):
        count += len(set(after) - set(before))
    return count


def top_k_by_mass(mass: np.ndarray, k: int) -> Pool:
    """層ごとに mass の大きい順 k 個（同値は expert ID 昇順）を選ぶ既定の decode 決定則（検査用）。"""
    if mass.ndim != 2 or mass.shape[1] < k or k < TOP_K or not np.isfinite(mass).all():
        raise ValueError("mass must be a finite [layers, E] with K>=10 and E>=K")
    pools = []
    for row in mass:
        order = np.lexsort((np.arange(len(row)), -row))[:k]
        pools.append(tuple(sorted(int(i) for i in order)))
    return tuple(pools)


@dataclass
class TwoPhasePool:
    """prefill pool と decode pool を切替える pool 方針。層ごとの許可集合を返す。"""

    prefill: Pool
    decide_decode: Callable[[np.ndarray], Pool]
    layers: int
    loader: Callable[[Pool, Pool], int] = full_diff_loader
    experts: int = 512
    phase: Phase = "prefill"
    current: Pool = field(init=False)
    decode: Pool | None = field(default=None, init=False)
    loaded: int = field(default=0, init=False)
    mass: dict[str, np.ndarray] = field(init=False)
    revision: int = field(default=0, init=False)  # live terminalの外部変更検出用。snapshotには保存/復元しない。

    def __post_init__(self) -> None:
        """入力 pool を検査する（層数・K>=10・範囲）。"""
        self._check(self.prefill)
        self.current = self.prefill
        self.mass = {"prefill": np.zeros((self.layers, self.experts), np.float64),
                     "decode": np.zeros((self.layers, self.experts), np.float64)}

    def _check(self, pool: Pool) -> None:
        if len(pool) != self.layers:
            raise ValueError("pool layer count mismatch")
        for allowed in pool:
            if len(set(allowed)) != len(allowed) or len(allowed) < TOP_K or any(not 0 <= e < self.experts for e in allowed):
                raise ValueError("pool allowed set must have no duplicates, K>=10, and be within range")

    def begin(self, phase: Phase) -> None:
        """forward の開始時に呼ぶ。prefill から decode への切替えで decode pool を決めて差分を読む。"""
        self.revision += 1
        if phase == "decode" and self.phase == "prefill" and self.decode is None:
            self.decode = self.decide_decode(self.mass["prefill"])
            self._check(self.decode)
            self.loaded += self.loader(self.current, self.decode)
            self.current = self.decode
        self.phase = phase

    def start_turn(self, prefill: Pool, decide_decode: Callable[[np.ndarray], Pool]) -> int:
        """新しい request（turn）の prefill pool へ切り替え、decode の決定則を差し替える。読込件数を返す。

        KV を再利用する経路でも、新しい区間はこの turn の pool で計算する（決定 2026-11-10 #100）。
        前 turn の phase・decode pool・観測 mass は引き継がない。
        """
        self._check(prefill)
        self.revision += 1
        count = self.loader(self.current, prefill)
        self.loaded += count
        self.prefill, self.current, self.decide_decode = prefill, prefill, decide_decode
        self.decode, self.phase = None, "prefill"
        self.mass = {"prefill": np.zeros((self.layers, self.experts), np.float64),
                     "decode": np.zeros((self.layers, self.experts), np.float64)}
        return count

    def swap_prefill(self, pool: Pool) -> int:
        """prefill の途中で許可集合を差し替える（KV の無い会話の turn ごとの pool、方式 c）。読込件数を返す。"""
        if self.phase != "prefill" or self.decode is not None:
            raise ValueError("can be replaced only during prefill")
        self._check(pool)
        self.revision += 1
        count = self.loader(self.current, pool)
        self.loaded += count
        self.current = pool
        return count

    def allowed(self, layer: int) -> tuple[int, ...]:
        """現在の phase の層の許可集合。"""
        if not 0 <= layer < self.layers:
            raise ValueError("layer number out of range")
        return self.current[layer]

    def observe(self, layer: int, mass_rows: Any) -> None:
        """mask 前の token 行 mass を現在 phase の層へ加算する（行の tuple か numpy の 2 次元配列。どちらも FP64 で行を足す）。"""
        arr = np.asarray(mass_rows, np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.experts or not np.isfinite(arr).all():
            nonfin = int((~np.isfinite(arr)).sum()) if arr.size else 0
            raise ValueError(
                f"invalid observed mass shape or finiteness "
                f"(phase={self.phase} layer={layer} shape={arr.shape} nonfinite={nonfin})"
            )
        self.revision += 1
        self.mass[self.phase][layer] += arr.sum(axis=0)

    def observe_all(self, mass_lne: np.ndarray, *, checked_finite: bool = False) -> None:
        """E-H36b: 全層 `[L, N, E]` (FP64) の mass を 1 回のベクトル加算で現在 phase へ反映する。"""
        arr = np.asarray(mass_lne, np.float64)
        if arr.ndim != 3 or arr.shape[0] != self.layers or arr.shape[2] != self.experts or (not checked_finite and not np.isfinite(arr).all()):
            raise ValueError("invalid observed mass batch shape or finiteness")
        self.revision += self.layers
        self.mass[self.phase] += arr.sum(axis=1)

    def snapshot(self) -> tuple[Phase, Pool, Pool | None, dict[str, np.ndarray], int]:
        """checkpoint 用の不変コピー。"""
        return (self.phase, self.current, self.decode, {k: v.copy() for k, v in self.mass.items()}, self.loaded)

    def restore(self, snap: tuple[Phase, Pool, Pool | None, dict[str, np.ndarray], int]) -> None:
        """checkpoint の pool 状態へ戻す。"""
        phase, current, decode, mass, loaded = snap
        self.revision += 1
        self.phase, self.current, self.decode, self.loaded = phase, current, decode, loaded
        self.mass = {k: v.copy() for k, v in mass.items()}
