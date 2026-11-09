"""routed の slot 方式（部品B）の純粋ロジック（torch・vLLM 非依存、numpy のみ）。

設計（docs と報告の正本）:
- GPU 上の routed は層ごとに固定 slot を持つ。層 l の slot 数 S_l は `plan_slot_capacity` が決める。
  budget（既定 6,300 slot）を層に均等配分し、余りは先頭層から1つずつ足す（決定的）。合計は必ず budget と一致し、
  部品0 のメモリ計算（`prompt_pool` = budget × expert bytes）と同じ slot 数になる。
- 論理 expert → slot の対応表（`expert_slot_map`、層×512 の int32）。pool 内は 0..(pool 本数−1) の slot 番号、
  pool 外は −1。これは vLLM の EP 用 `expert_map`（global→local、非所有は −1）と同じ形で、Marlin の
  `moe_align_block_size` の `expert_map` 引数に渡せる。ただし非所有 −1 を黙って捨てる既存の挙動に頼らないため、
  mask 側で pool 外の選択を BLOCK する検査を別途入れる（vllm_mask 側の責務）。
- pool 切替えの差分（`diff_pool`）: 新 pool の expert のうち現 slot に無いものだけを転送対象にする。
  現 slot の expert は新 pool に残るものを動かさない。空き slot を優先して使い、空きが無ければ
  新 pool に無い expert を持つ slot を追い出す。追い出し候補は層内の expert 番号の昇順で決定的に選ぶ。

本モジュールは GPU・転送を行わない。転送の実行（CPU pinned から H2D、別 stream、event）は部品B の runner 側。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vtrino_vllm.errors import BlockError


@dataclass(frozen=True)
class SlotCapacity:
    """層ごとの slot 数（容量）。per_layer[l] が層 l の slot 数。"""

    per_layer: tuple[int, ...]

    @property
    def total(self) -> int:
        """全層の slot 合計（部品0 の prompt_pool の slot 数と一致させる）。"""
        return sum(self.per_layer)


def plan_slot_capacity(*, budget: int, layers: int, experts: int, min_k: int) -> SlotCapacity:
    """budget を層に均等配分して層ごとの slot 容量を決める。

    各層 min_k 以上・experts 以下を要求する。余りは先頭層から1本ずつ足す（決定的）。
    範囲外の budget は BLOCK する（黙って K を下げない・上限を超えない）。
    """
    if type(budget) is not int or type(layers) is not int or type(experts) is not int or type(min_k) is not int:
        raise BlockError("BLOCK slot 容量の引数は int が必要")
    if not layers * min_k <= budget <= layers * experts:
        raise BlockError(f"BLOCK budget {budget} が層数×K（{layers * min_k}）以上・層数×expert（{layers * experts}）以下の範囲外")
    base, extra = divmod(budget, layers)
    per_layer = tuple(base + (1 if layer < extra else 0) for layer in range(layers))
    if any(c < min_k or c > experts for c in per_layer):
        raise BlockError("BLOCK 均等配分で層の容量が K 下限または expert 数の範囲外")
    return SlotCapacity(per_layer=per_layer)


def expert_slot_map(pool: np.ndarray, capacity: SlotCapacity, min_k: int = 10) -> np.ndarray:
    """pool（層×expert）の bool から論理 expert → slot の対応表（層×expert の int32）を作る。

    pool 内の expert は層内で expert 番号の昇順に slot 0,1,... を割り当てる（決定的）。pool 外は −1。
    層の pool 本数が容量を超える・min_k（既定 10、allocator の下限）未満の場合は BLOCK する。
    """
    p = np.asarray(pool)
    if p.dtype != np.bool_ or p.ndim != 2 or p.shape[0] != len(capacity.per_layer):
        raise BlockError("BLOCK pool は（層数×expert）の bool が必要")
    mapping = np.full(p.shape, -1, dtype=np.int32)
    for layer, cap in enumerate(capacity.per_layer):
        chosen = np.flatnonzero(p[layer])
        if chosen.size < min_k:
            raise BlockError(f"BLOCK 層 {layer} の pool {chosen.size} 本が K 下限 {min_k} 未満")
        if chosen.size > cap:
            raise BlockError(f"BLOCK 層 {layer} の pool {chosen.size} 本が slot 容量 {cap} を超える")
        mapping[layer, chosen] = np.arange(chosen.size, dtype=np.int32)
    return mapping


@dataclass
class SlotPlan:
    """現在の slot の内容（層ごとに slot 番号 → 論理 expert、空きは −1）。

    同じ slot 番号に入る expert は層内で一意。対応表（expert→slot）は `to_map` で得る。
    """

    capacity: SlotCapacity
    slot_expert: list[np.ndarray]

    @classmethod
    def initial(cls, pool: np.ndarray, capacity: SlotCapacity) -> SlotPlan:
        """pool を配置済みの状態を作る（初回の一括配置。転送量は pool 全体）。"""
        mapping = expert_slot_map(pool, capacity)
        slot_expert: list[np.ndarray] = []
        for layer, cap in enumerate(capacity.per_layer):
            row = np.full(cap, -1, dtype=np.int32)
            experts = np.flatnonzero(mapping[layer] >= 0)
            row[mapping[layer, experts]] = experts.astype(np.int32)
            slot_expert.append(row)
        return cls(capacity=capacity, slot_expert=slot_expert)

    def to_map(self) -> np.ndarray:
        """現在の slot 内容から論理 expert → slot の対応表（層×expert、非所有 −1）を作る。"""
        experts = max(int(row.max(initial=-1)) for row in self.slot_expert) + 1
        width = max(experts, 512)
        mapping = np.full((len(self.slot_expert), width), -1, dtype=np.int32)
        for layer, row in enumerate(self.slot_expert):
            for slot, expert in enumerate(row):
                if expert >= 0:
                    mapping[layer, expert] = slot
        return mapping


@dataclass(frozen=True)
class Move:
    """1 slot の更新。layer の slot `slot` に論理 expert `expert` を H2D で入れる。

    evict_expert は、そのとき slot から追い出す現在の expert（空きなら None）。
    """

    layer: int
    slot: int
    expert: int
    evict_expert: int | None


@dataclass(frozen=True)
class SlotDiff:
    """pool 切替えの差分。moves は (layer, slot) の順に並ぶ（決定的）。"""

    moves: tuple[Move, ...]

    @property
    def count(self) -> int:
        """転送する expert 数（= moves の数）。"""
        return len(self.moves)


def diff_pool(plan: SlotPlan, new_pool: np.ndarray, capacity: SlotCapacity) -> SlotDiff:
    """現在の slot から new_pool へ切り替える差分を求める（同じ expert は動かさない）。

    新 pool のうち現 slot に無い expert を転送対象とする。空き slot を先に使い、空きが無い層では
    現 slot のうち新 pool に無い expert を追い出す（追い出しは slot 番号の昇順で決定的）。
    新 pool が容量を超える・K 下限を満たさない場合は BLOCK する。
    """
    if plan.capacity != capacity:
        raise BlockError("BLOCK slot 計画と容量が一致しない")
    # 新 pool の検査（容量・形）は expert_slot_map が行う。
    expert_slot_map(new_pool, capacity)
    p = np.asarray(new_pool)
    moves: list[Move] = []
    for layer, row in enumerate(plan.slot_expert):
        current = {int(e) for e in row if e >= 0}
        needed = [int(e) for e in np.flatnonzero(p[layer]) if int(e) not in current]
        empty = [slot for slot, e in enumerate(row) if e < 0]
        evictable = [slot for slot, e in enumerate(row) if e >= 0 and not p[layer, int(e)]]
        # 空き slot を先に使い、残りは追い出し可能な slot に入れる。必要数は容量の検査で足りる。
        targets = empty + evictable
        if len(needed) > len(targets):
            raise BlockError(f"BLOCK 層 {layer} の必要 expert が slot 数を超える（容量検査の不整合）")
        for expert, slot in zip(needed, targets, strict=False):
            evict = int(row[slot]) if row[slot] >= 0 else None
            moves.append(Move(layer=layer, slot=slot, expert=expert, evict_expert=evict))
    return SlotDiff(moves=tuple(moves))


def apply_diff(plan: SlotPlan, diff: SlotDiff) -> SlotPlan:
    """差分を slot 内容へ適用した新しい計画を返す（元の plan は変えない）。"""
    rows = [row.copy() for row in plan.slot_expert]
    for move in diff.moves:
        rows[move.layer][move.slot] = move.expert
    return SlotPlan(capacity=plan.capacity, slot_expert=rows)
