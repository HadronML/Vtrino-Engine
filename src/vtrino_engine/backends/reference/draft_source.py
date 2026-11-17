"""DFlash2 drafter の本番アダプタ（E-F3c）。F1 の reference drafter（draft_block）を speculative.DraftSource として包む。

- 文脈は、確定済みの入力の tap（層ごとの HC 平均 [N, H]）を、F1 の project_context(anchor_pos=…) で作る。
  anchor 自身の位置までの行だけを使う（後続の行は読まない）。
- 入力（tap）は Engine から observe_inputs で受ける（投機の round が確定した入力ごとの tap）。
- 草案の契約は DraftSource.draft(anchor, block, position)。position は anchor の生成上の位置。
"""

from __future__ import annotations

from collections.abc import Mapping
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


@dataclass
class DFlashDraftSource:
    """DraftSource の実装。確定済みの入力の tap を溜め、anchor ごとに drafter で草案を作る。

    taps_by_input[i] は確定した入力 i（生成列の i 番目の入力）の tap（層 → [H]）。anchor の位置 position は
    その入力の index と一致する（anchor 自身も入力に含まれる）。
    """

    weights: DrafterWeights
    shape: DrafterShape
    embed: Tensor
    lm_head: Tensor
    taps_by_input: list[Mapping[int, Tensor]] = field(default_factory=list)

    def observe_inputs(self, taps: tuple[Mapping[int, Tensor], ...]) -> None:
        """確定した入力の tap を追加する（入力順）。Engine の投機 round の SpecRound.taps を渡す。"""
        for row in taps:
            if set(row) != set(self.shape.layer_ids):
                raise BlockError("BLOCK drafter tap set must match the configured tap layers")
            self.taps_by_input.append(row)

    def draft(self, anchor: int, block: int, position: int) -> tuple[int, ...]:
        """anchor の後ろに続く block-1 個の草案。文脈は anchor 自身（position 番目の入力）までの tap。"""
        if not self.taps_by_input:
            raise BlockError("BLOCK drafter has no observed tap yet (observe the verified inputs first)")
        if not 0 <= position < len(self.taps_by_input):
            raise BlockError("BLOCK drafter position is outside the observed inputs")
        taps = {k: torch.stack([row[k] for row in self.taps_by_input], dim=0) for k in self.shape.layer_ids}
        context = project_context(self.weights, self.shape, taps, anchor_pos=position)
        out = draft_block(self.weights, self.shape, context=context, anchor_id=anchor, embed=self.embed,
                          lm_head=self.lm_head, block=block)
        return out.draft_tokens


__all__ = ["DFlashDraftSource"]
