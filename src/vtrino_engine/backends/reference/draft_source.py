"""DFlash2 drafter の本番アダプタ（E-F3d: 上流の推論と同じ文脈の切り方。E-F4: 会話の tap 状態の保存・復元）。F1 の reference drafter を speculative.DraftSource として包む。

上流（z-lab/dflash `dflash_generate`）と V1-Flash b6983a2 の DraftRecorder.hidden_float と同じ規則:
- 観測（observe_inputs）は prefill の全位置の tap（位置 0..P-1）と、確定した入力（anchor と採用された草案）の tap を、
  位置の順に受ける。anchor 自身の tap は、検証で入力になった後に観測される。
- 草案の position は anchor の絶対位置 t（prompt 長＋生成上の index）。文脈は位置 [lo, t) の tap（lo = max(0, t+1-window)）で、
  anchor 自身の位置 t の tap は文脈に入らない。
- block の RoPE は文脈の先頭 lo から連続し、block は位置 t から始まる（draft_block の context_start = lo）。
- 保持は直近 window 行だけ（文脈に使うのは window-1 行）。長い prompt の tap を全部持たない。

KV 再利用の会話（E-F4）: 境界 checkpoint（prompt 境界・splice の終端）と同じ位置で `snapshot` を取り、復元の時は `restore`
で戻す。復元した状態は「観測の総数」と「直近 window 行」で、再利用した区間の tap は保持分から、新しい区間は prefill の tap から来る。
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import torch
from torch import Tensor

from vtrino_engine.backends.reference.drafter import (
    DrafterShape,
    DrafterWeights,
    draft_block,
    project_context,
)
from vtrino_engine.errors import BlockError


@dataclass(frozen=True)
class DraftTapState:
    """drafter の tap の保持状態（境界 checkpoint 用）。observed は観測の総数、tail は直近の行（位置の順）。

    tail の行数は min(observed, window) でなければならない（窓の外を補わない）。tensor は読むだけで書き換えない。
    """

    observed: int
    tail: tuple[dict[int, Tensor], ...]


@dataclass
class DFlashDraftSource:
    """DraftSource の実装。観測した入力の tap（直近 window 行）を持ち、anchor ごとに drafter で草案を作る。

    observed は観測した入力の総数（＝次に観測する位置）。draft の position はこれ以下でなければならない
    （未観測の位置の tap で草案を作らない）。
    """

    weights: DrafterWeights
    shape: DrafterShape
    embed: Tensor
    lm_head: Tensor
    observed: int = 0
    _tail: deque[dict[int, Tensor]] = field(init=False)

    def __post_init__(self) -> None:
        """直近 window 行だけを保持する（文脈は window-1 行で足りる）。"""
        self._tail = deque(maxlen=self.shape.window)

    def observe_inputs(self, taps: Sequence[Mapping[int, Tensor]]) -> None:
        """入力の tap を位置の順に追加する（prefill の全位置、続いて採用された入力）。各行は層 → [H]（[1, H] も可）。"""
        for row in taps:
            if set(row) != set(self.shape.layer_ids):
                raise BlockError("BLOCK drafter tap set must match the configured tap layers")
            norm: dict[int, Tensor] = {}
            for k in self.shape.layer_ids:
                value = row[k]
                if value.numel() != self.shape.hidden:
                    raise BlockError("BLOCK drafter tap row must hold one hidden vector per layer")
                norm[k] = value.reshape(self.shape.hidden)
            self._tail.append(norm)
            self.observed += 1

    def reset(self) -> None:
        """観測を空にする（新しい会話・KV を再利用しない request の最初）。"""
        self.observed = 0
        self._tail.clear()

    def snapshot(self) -> DraftTapState:
        """今の保持状態を返す（境界 checkpoint に保存する。tensor は共有するが書き換えない）。"""
        return DraftTapState(observed=self.observed, tail=tuple(self._tail))

    def restore(self, state: DraftTapState) -> None:
        """保存した状態へ戻す。窓（min(observed, window) 行）が揃っていなければ BLOCK（古い行を補わない）。"""
        expected = min(state.observed, self.shape.window)
        if state.observed < 0 or len(state.tail) != expected:
            raise BlockError("BLOCK drafter context rows before the window were not retained (cannot restore the tap state)")
        if any(set(row) != set(self.shape.layer_ids) for row in state.tail):
            raise BlockError("BLOCK drafter tap set must match the configured tap layers")
        self.observed = state.observed
        self._tail = deque(state.tail, maxlen=self.shape.window)

    def draft(self, anchor: int, block: int, position: int) -> tuple[int, ...]:
        """anchor（絶対位置 position）の後ろに続く block-1 個の草案。文脈は [lo, position) の tap（上流と同じ窓）。"""
        if not 1 <= position <= self.observed:
            raise BlockError("BLOCK drafter position must be ≥1 and no later than the observed inputs")
        lo = max(0, position + 1 - self.shape.window)
        first = self.observed - len(self._tail)
        if lo < first:
            raise BlockError("BLOCK drafter context rows before the window were not retained")
        rows = list(self._tail)[lo - first: position - first]
        stacked = {k: torch.stack([row[k] for row in rows], dim=0) for k in self.shape.layer_ids}
        context = project_context(self.weights, self.shape, stacked, anchor_pos=len(rows) - 1)
        out = draft_block(self.weights, self.shape, context=context, anchor_id=anchor, embed=self.embed,
                          lm_head=self.lm_head, block=block, context_start=lo)
        return out.draft_tokens


__all__ = ["DFlashDraftSource", "DraftTapState"]
