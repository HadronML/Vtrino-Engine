"""DFlash2 drafter の MLX 版アダプタ（E-G）。reference の `DFlashDraftSource` と同じ規則を MLX で持つ。

torch を読まない。規則（reference と同じ）:
- 観測（observe_inputs）は位置の順。各行は層 → [H]（BF16 の mx 配列、または FP32 の値）。
- 草案の position は anchor の絶対位置 t。文脈は位置 [lo, t) の tap（lo = max(0, t+1-window)）。
- 保持は直近 window 行だけ。snapshot・restore で KV 再利用の境界に戻せる（窓が足りない復元は BLOCK）。
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import mlx.core as mx
import numpy as np

from vtrino_engine.backends.mlx.drafter import MLXDrafterShape, MLXWeights, mlx_draft_block, mlx_project_context, mlx_weights
from vtrino_engine.errors import BlockError


def _to_bf16(value: Any) -> mx.array:
    """mx 配列（または FP32 の numpy）を BF16 の mx 配列にする（値は BF16 へ丸める。numpy の bf16 を経由しない）。"""
    if isinstance(value, mx.array):
        return value.astype(mx.bfloat16)
    return mx.array(np.asarray(value, dtype=np.float32)).astype(mx.bfloat16)


@dataclass(frozen=True)
class MLXDraftTapState:
    """drafter の tap の保持状態（境界 checkpoint 用）。reference の DraftTapState と同じ項目。"""

    observed: int
    tail: tuple[dict[int, mx.array], ...]


@dataclass
class MLXDraftSource:
    """DraftSource の MLX 実装。観測した入力の tap（直近 window 行）を持ち、anchor ごとに草案を作る。"""

    weights: MLXWeights
    shape: MLXDrafterShape
    embed: mx.array
    lm_head: mx.array
    observed: int = 0
    _tail: deque[dict[int, mx.array]] = field(init=False)

    def __post_init__(self) -> None:
        """直近 window 行だけを保持する（文脈は window-1 行で足りる）。"""
        self._tail = deque(maxlen=self.shape.window)

    @classmethod
    def from_tensors(cls, shape: MLXDrafterShape, tensors: Mapping[str, Any], *, embed: Any, lm_head: Any) -> MLXDraftSource:
        """配布の drafter の名前付き重み（FP32）と embed・lm_head（BF16 の mx 配列）から作る。

        embed・lm_head は mx 配列のまま BF16 へ揃える（numpy を経由しない。bf16 は numpy の buffer で読めない）。
        """
        return cls(weights=mlx_weights(shape, tensors), shape=shape,
                   embed=_to_bf16(embed), lm_head=_to_bf16(lm_head))

    def observe_inputs(self, taps: Sequence[Mapping[int, Any]]) -> None:
        """入力の tap を位置の順に追加する。各行は層 → [H]（BF16 へ揃える）。"""
        for row in taps:
            if set(row) != set(self.shape.layer_ids):
                raise BlockError("BLOCK drafter tap set must match the configured tap layers")
            norm: dict[int, mx.array] = {}
            for k in self.shape.layer_ids:
                value = mx.array(row[k]) if not isinstance(row[k], mx.array) else row[k]
                if value.size != self.shape.hidden:
                    raise BlockError("BLOCK drafter tap row must hold one hidden vector per layer")
                norm[k] = value.reshape(self.shape.hidden).astype(mx.bfloat16)
            self._tail.append(norm)
            self.observed += 1

    def reset(self) -> None:
        """観測を空にする（新しい会話・KV を再利用しない request の最初）。"""
        self.observed = 0
        self._tail.clear()

    def snapshot(self) -> MLXDraftTapState:
        """今の保持状態を返す（境界 checkpoint に保存する）。mx 配列は不変なので共有してよい。"""
        return MLXDraftTapState(observed=self.observed, tail=tuple(self._tail))

    def restore(self, state: MLXDraftTapState) -> None:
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
        stacked = {k: mx.stack([row[k] for row in rows], axis=0) for k in self.shape.layer_ids}
        context = mlx_project_context(self.weights, self.shape, stacked, anchor_pos=len(rows) - 1)
        out = mlx_draft_block(self.weights, self.shape, context=context, anchor_id=anchor, embed=self.embed,
                              lm_head=self.lm_head, block=block, context_start=lo)
        return out.draft_tokens


__all__ = ["MLXDraftSource", "MLXDraftTapState"]
