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
from typing import Any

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
    head_fn: Any = None  # E-H21: target の lm_head の線形（与えれば lm_head は device を示すだけ。複製を持たない）
    _tail: deque[dict[int, Tensor]] = field(init=False)
    _conversation_revision: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        """直近 window 行だけを保持する（文脈は window-1 行で足りる）。"""
        self._tail = deque(maxlen=self.shape.window)

    def observe_inputs(self, taps: Sequence[Mapping[int, Tensor]]) -> None:
        """入力の tap を位置の順に追加する（prefill の全位置、続いて採用された入力）。各行は層 → [H]（[1, H] も可）。"""
        self._conversation_revision += 1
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

    def observe_skipped(self, count: int) -> None:
        """窓より前の入力を、行を保持せずに観測数だけ進める（A10: 全 prompt の tap を持たない prefill の窓渡し）。

        草案の位置の検査（position ≤ observed）と、位置から文脈の窓を決める式は観測の総数で決まるため、数は保つ。
        行を持たないので、窓の外の行は草案に使えない（窓内の行は observe_inputs で別に渡すこと）。
        """
        if type(count) is not int or count < 0:
            raise BlockError("BLOCK skipped drafter observations must be a non-negative integer")
        self._conversation_revision += 1
        self.observed += count

    def reset(self) -> None:
        """観測を空にする（新しい会話・KV を再利用しない request の最初）。"""
        self._conversation_revision += 1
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
        self._conversation_revision += 1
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
                          lm_head=self.lm_head, block=block, context_start=lo, head_fn=self.head_fn)
        return out.draft_tokens


@dataclass(frozen=True)
class CompactDraftTapState:
    """boundary用の層ごとの独立した窓。各行viewやprefill全体への参照を持たない。"""

    observed: int
    layers: dict[int, Tensor]
    window: int


def _tap_device(source: object) -> torch.device:
    """tap の行が置かれるべき device（drafter の lm_head と同じ）。

    2026-11-28 実機（RTX 3060）: 以前は CPU に固定して検査していたため、CUDA の torch_device で tap が GPU にあると
    最初の会話の boundary 保存が BLOCK になった。tap は drafter の計算に使うので、lm_head と同じ device を要求する。
    """
    head = getattr(source, "lm_head", None)
    if head is None:
        head = getattr(getattr(source, "inner", None), "lm_head", None)
    if not isinstance(head, Tensor):
        raise BlockError("BLOCK conversation drafter tap device is unknown (no lm_head on the draft source)")
    return head.device


def compact_snapshot(source: object, position: int, layers: tuple[int, ...], hidden: int) -> CompactDraftTapState | None:
    """既存snapshotの観測契約を検査し、窓だけを独立stackへ詰める。"""
    snapshot = getattr(source, "snapshot", None)
    if not callable(snapshot):
        return None
    saved = snapshot()
    shape = getattr(source, "shape", getattr(getattr(source, "inner", None), "shape", None))
    window = getattr(shape, "window", 0)
    if (not isinstance(saved, DraftTapState) or saved.observed != position or type(window) is not int or window < 1
            or len(saved.tail) != min(position, window)):
        raise BlockError("BLOCK conversation drafter tap observed/window schema")
    if any(set(row) != set(layers) for row in saved.tail):
        raise BlockError("BLOCK conversation drafter tap layer set")
    device = _tap_device(source)
    values = [v for row in saved.tail for v in row.values()]
    if any(not isinstance(v, Tensor) or v.dtype != torch.bfloat16 or v.numel() != hidden or v.device != device for v in values):
        raise BlockError("BLOCK conversation drafter tap dtype/shape/device")
    # E-H20: 有限の検査は全部の行をまとめて 1 回（行・層ごとに host と同期していた。判定は同じ）
    if values and not bool(torch.isfinite(torch.stack([v.reshape(hidden) for v in values])).all()):
        raise BlockError("BLOCK conversation drafter tap dtype/shape/device")
    return CompactDraftTapState(position, {layer: torch.stack([row[layer].reshape(hidden) for row in saved.tail])
                                          for layer in layers}, window)


def validate_compact(source: object, saved: object, position: int, layers: tuple[int, ...], hidden: int) -> CompactDraftTapState:
    """復元前に窓・位置・層・dtypeを検査する（sourceをまだ変更しない）。"""
    shape = getattr(source, "shape", getattr(getattr(source, "inner", None), "shape", None))
    if (not isinstance(saved, CompactDraftTapState) or saved.observed != position
            or saved.window != getattr(shape, "window", None) or set(saved.layers) != set(layers)):
        raise BlockError("BLOCK conversation drafter compact tap binding/window")
    device = _tap_device(source)
    for t in saved.layers.values():
        if (not isinstance(t, Tensor) or t.dtype != torch.bfloat16 or t.shape != (min(position, saved.window), hidden)
                or t.device != device or not bool(torch.isfinite(t).all())):
            raise BlockError("BLOCK conversation drafter compact tap shape/dtype")
    if not callable(getattr(source, "restore", None)):
        raise BlockError("BLOCK the draft source cannot restore its tap state")
    return saved


def restore_compact(source: object, saved: CompactDraftTapState) -> None:
    """既存restoreの行形式へadapterで渡す。保存tensorをliveへ貸さず、窓を独立に戻す。"""
    copied = {layer: t.clone() for layer, t in saved.layers.items()}
    rows = tuple({layer: t[i] for layer, t in copied.items()} for i in range(min(saved.observed, saved.window)))
    getattr(source, "restore")(DraftTapState(saved.observed, rows))  # noqa: B009


__all__ = ["CompactDraftTapState", "DFlashDraftSource", "DraftTapState"]
