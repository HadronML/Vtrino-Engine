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

from vtrino_engine.backends.mlx.drafter import (
    MLXDrafterShape,
    MLXWeights,
    _host_copy,
    mlx_begin_draft_step,
    mlx_context_kvs,
    mlx_draft_step_inputs,
    mlx_project_context,
    mlx_weights,
    selector_row_scores,
)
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
    embed: Any  # BF16[V,H] か、ID の列 → BF16 の行の関数（E-H19: target の表を共有）
    lm_head: Any  # BF16[V,H] か、BF16[N,H] → [N,V] の関数（E-H19: target の lm_head を共有）
    codebooks: tuple[np.ndarray, np.ndarray] | None = None  # selector の (predecessor, successor)（host の 1 本だけ）
    observed: int = 0
    _tail: deque[dict[int, mx.array]] = field(init=False)
    _conversation_revision: int = field(default=0, init=False)
    _kv_start: int = field(default=0, init=False)
    _kv_end: int = field(default=0, init=False)
    _kv_layers: list[tuple[mx.array, mx.array]] | None = field(default=None, init=False)
    _pending_draft: tuple[tuple[int, int, int], Any] | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        """直近 window 行だけを保持する（文脈は window-1 行で足りる）。"""
        self._tail = deque(maxlen=self.shape.window)

    def _clear_kv_cache(self) -> None:
        """文脈 K/V の増分キャッシュと未消費の先読みドラフトを破棄する（reset / restore / skip 時）。"""
        self._kv_layers = None
        self._kv_start = 0
        self._kv_end = 0
        self._pending_draft = None

    @classmethod
    def from_tensors(cls, shape: MLXDrafterShape, tensors: Mapping[str, Any], *, embed: Any, lm_head: Any) -> MLXDraftSource:
        """配布の drafter の名前付き重み（FP32）と embed・lm_head（BF16 の mx 配列）から作る。

        embed・lm_head は mx 配列のまま BF16 へ揃える（numpy を経由しない。bf16 は numpy の buffer で読めない）。
        """
        weights = mlx_weights(shape, tensors)
        # E-H28: selector の codebook は BF16 raw `uint16` の numpy 1 本だけを持つ（FP32 全展開を避け 0.474 → 0.237 GiB）
        codebooks = tuple(weights.pop_codebook_numpy(n) for n in ("candidate_selector.predecessor_codebook",
                                                                  "candidate_selector.successor_codebook"))
        return cls(weights=weights, shape=shape, embed=embed if callable(embed) else _to_bf16(embed),
                   lm_head=lm_head if callable(lm_head) else _to_bf16(lm_head),
                   codebooks=(codebooks[0], codebooks[1]))

    def observe_inputs(self, taps: Sequence[Mapping[int, Any]]) -> None:
        """入力の tap を位置の順に追加する。各行は層 → [H]（BF16 へ揃える）。"""
        self._pending_draft = None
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
            self._conversation_revision += 1

    def observe_skipped(self, count: int) -> None:
        """窓より前の入力を、行を保持せずに観測数だけ進める（reference の DFlashDraftSource と同じ規則。A10）。"""
        if type(count) is not int or count < 0:
            raise BlockError("BLOCK skipped drafter observations must be a non-negative integer")
        self.observed += count
        self._conversation_revision += 1
        self._clear_kv_cache()

    def reset(self) -> None:
        """観測を空にする（新しい会話・KV を再利用しない request の最初）。"""
        self.observed = 0
        self._tail.clear()
        self._conversation_revision += 1
        self._clear_kv_cache()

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
        self._conversation_revision += 1
        self._clear_kv_cache()

    def _compute_kvs(self, tail_list: list[dict[int, mx.array]], first: int, start: int, end: int) -> list[tuple[mx.array, mx.array]]:
        """絶対位置 `[start, end)` の tap から全層の文脈 K/V を計算する。"""
        rows = tail_list[start - first: end - first]
        stacked = {k: mx.stack([row[k] for row in rows], axis=0) for k in self.shape.layer_ids}
        context = mlx_project_context(self.weights, self.shape, stacked, anchor_pos=len(rows) - 1)
        positions = np.arange(start, end, dtype=np.int64)
        return mlx_context_kvs(self.shape, self.weights, context, positions)

    def _prepare_ctx_kvs(self, position: int) -> tuple[int, list[tuple[mx.array, mx.array]], list[mx.array]]:
        """増分キャッシュから `[lo, position)` の全層文脈 K/V を準備し `(lo, cur_kvs, extra_eval)` を返す。"""
        if not 1 <= position <= self.observed:
            raise BlockError("BLOCK drafter position must be ≥1 and no later than the observed inputs")
        lo = max(0, position + 1 - self.shape.window)
        first = self.observed - len(self._tail)
        if lo < first:
            raise BlockError("BLOCK drafter context rows before the window were not retained")
        tail_list = list(self._tail)
        extra_eval: list[mx.array] = []
        if self._kv_layers is not None and self._kv_start <= lo <= self._kv_end <= position:
            slice_lo = lo - self._kv_start
            slice_hi = self._kv_end - self._kv_start
            if self._kv_end == position:
                cur_kvs = [(k[slice_lo:slice_hi], v[slice_lo:slice_hi]) for k, v in self._kv_layers]
            elif slice_lo < slice_hi:
                new_kvs = self._compute_kvs(tail_list, first, self._kv_end, position)
                cur_kvs = [
                    (mx.concatenate([ok[slice_lo:slice_hi], nk], axis=0), mx.concatenate([ov[slice_lo:slice_hi], nv], axis=0))
                    for (ok, ov), (nk, nv) in zip(self._kv_layers, new_kvs, strict=True)
                ]
                extra_eval = [t for kv in cur_kvs for t in kv]
            else:
                cur_kvs = self._compute_kvs(tail_list, first, lo, position)
                extra_eval = [t for kv in cur_kvs for t in kv]
        else:
            cur_kvs = self._compute_kvs(tail_list, first, lo, position)
            extra_eval = [t for kv in cur_kvs for t in kv]
        self._kv_start = lo
        self._kv_end = position
        self._kv_layers = cur_kvs
        return lo, cur_kvs, extra_eval

    def begin_draft_async(self, anchor: int, block: int, position: int) -> bool:
        """`commit_verify` の直前に drafter backbone + lm_head + top-k を GPU へ非同期先行投入する（値は完全一致）。"""
        if mx.default_device().type != mx.DeviceType.gpu:
            return False
        lo, cur_kvs, extra_eval = self._prepare_ctx_kvs(position)
        to_eval, finalize = mlx_begin_draft_step(
            self.weights, self.shape, anchor_id=anchor, embed=self.embed,
            lm_head=self.lm_head, block=block, context_start=lo,
            ctx_kvs=cur_kvs, extra_eval=extra_eval,
        )
        mx.async_eval(*to_eval)  # type: ignore[no-untyped-call]
        self._pending_draft = ((anchor, block, position), finalize)
        return True

    def _consume_draft_step_inputs(
        self,
        anchor: int,
        block: int,
        position: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, mx.array, mx.array]:
        pending = self._pending_draft
        self._pending_draft = None
        if pending is not None and pending[0] == (anchor, block, position):
            out_p: tuple[np.ndarray, np.ndarray, np.ndarray, mx.array, mx.array] = pending[1]()
            return out_p
        lo, cur_kvs, extra_eval = self._prepare_ctx_kvs(position)
        return mlx_draft_step_inputs(
            self.weights, self.shape, anchor_id=anchor, embed=self.embed,
            lm_head=self.lm_head, block=block, context_start=lo,
            ctx_kvs=cur_kvs, extra_eval=extra_eval,
        )

    def draft(self, anchor: int, block: int, position: int) -> tuple[int, ...]:
        """anchor（絶対位置 position）の後ろに続く block-1 個の草案。文脈は [lo, position) の tap（上流と同じ窓）。

        各位置の文脈射影（fc + hidden_norm）および全層の K/V（k_proj/v_proj/k_norm/RoPE）は位置ごとに独立・不変なため、
        増分キャッシュで新規採用された 1〜B 行のみを計算し、窓外の古い行を切り落として結合する（値は完全一致）。
        """
        cand, unary, rank_np, _logits, _hidden = self._consume_draft_step_inputs(anchor, block, position)
        pred_tbl, succ_tbl = (
            self.codebooks if self.codebooks is not None else (
                _host_copy(self.weights["candidate_selector.predecessor_codebook"]),
                _host_copy(self.weights["candidate_selector.successor_codebook"]),
            )
        )
        prev_tok = anchor
        tokens_list: list[int] = []
        for slot in range(block - 1):
            row_scores = selector_row_scores(prev_tok, cand[slot], unary[slot], rank_np[slot], pred_tbl, succ_tbl)
            best = int(row_scores.argmax())
            tok = int(cand[slot, best])
            tokens_list.append(tok)
            prev_tok = tok
        return tuple(tokens_list)

    def draft_sample(
        self,
        anchor: int,
        block: int,
        position: int,
        *,
        policy: Any,
        history: tuple[int, ...],
        rng: Any,
    ) -> tuple[tuple[int, ...], list[Any]]:
        """temperature > 0 用のソフト提案分布 q（`SparseDist` 列）と自己回帰サンプリングした草案を返す。

        CUDA / reference の `DFlashDraftSource.draft_sample` と同式。実運用（`temperature=1.0`）の採択率を大幅に引き上げる。
        """
        from vtrino_engine.speculative import SparseDist, _sample_sparse_dist, _topk_row_distribution

        cand, unary, rank_np, _logits, _hidden = self._consume_draft_step_inputs(anchor, block, position)
        pred_tbl, succ_tbl = (
            self.codebooks if self.codebooks is not None else (
                _host_copy(self.weights["candidate_selector.predecessor_codebook"]),
                _host_copy(self.weights["candidate_selector.successor_codebook"]),
            )
        )
        has_penalty = policy.repetition != 1.0 or policy.presence != 0.0 or policy.frequency != 0.0
        hist_counts: dict[int, int] = {}
        if has_penalty:
            for tok in history:
                hist_counts[tok] = hist_counts.get(tok, 0) + 1
        drafts: list[int] = []
        draft_q: list[SparseDist] = []
        prev_tok = anchor
        for slot in range(block - 1):
            row_ids = cand[slot]
            row_scores = selector_row_scores(
                prev_tok, row_ids, unary[slot], rank_np[slot], pred_tbl, succ_tbl,
            ).astype(np.float64)
            if has_penalty:
                for j, tok_id in enumerate(row_ids.tolist()):
                    cnt = hist_counts.get(tok_id, 0)
                    if cnt > 0:
                        if policy.repetition != 1.0:
                            row_scores[j] = row_scores[j] / policy.repetition if row_scores[j] > 0 else row_scores[j] * policy.repetition
                        row_scores[j] = row_scores[j] - policy.presence - policy.frequency * cnt
            q_ids, q_probs = _topk_row_distribution(row_scores, row_ids, policy)
            tok = _sample_sparse_dist(q_ids, q_probs, float(rng.random()))
            drafts.append(tok)
            draft_q.append(SparseDist(ids=q_ids, probs=q_probs))
            prev_tok = tok
            if has_penalty:
                hist_counts[tok] = hist_counts.get(tok, 0) + 1
        return tuple(drafts), draft_q


@dataclass(frozen=True)
class MLXCompactDraftTapState:
    """boundary 用の層ごとの独立した窓（MLX 版）。各行や prefill 全体への参照を持たない（reference の CompactDraftTapState と同じ規則）。"""

    observed: int
    layers: dict[int, mx.array]
    window: int


def _tap_shape(source: object) -> Any:
    """source の drafter 形状（MLXDraftSource または wrapper の inner.shape）。"""
    inner = getattr(source, "inner", source)
    return getattr(inner, "shape", None)


def compact_snapshot_mlx(source: object, position: int, layers: tuple[int, ...], hidden: int) -> MLXCompactDraftTapState | None:
    """既存 snapshot の観測契約を検査し、窓だけを独立配列へ詰める（mx.positive＋eval で親の配列から切り離す）。"""
    target = getattr(source, "inner", source)
    snapshot = getattr(target, "snapshot", None)
    if not callable(snapshot):
        return None
    saved = snapshot()
    window = getattr(_tap_shape(source), "window", 0)
    if (not isinstance(saved, MLXDraftTapState) or saved.observed != position or type(window) is not int or window < 1
            or len(saved.tail) != min(position, window)):
        raise BlockError("BLOCK conversation drafter tap observed/window schema")
    if any(set(row) != set(layers) for row in saved.tail):
        raise BlockError("BLOCK conversation drafter tap layer set")
    for row in saved.tail:
        for v in row.values():
            if v.dtype != mx.bfloat16 or v.size != hidden:
                raise BlockError("BLOCK conversation drafter tap dtype/shape")
    layers_out: dict[int, mx.array] = {}
    for layer in layers:
        if saved.tail:
            stacked = mx.stack([row[layer].reshape(hidden) for row in saved.tail], axis=0)
        else:
            stacked = mx.zeros((0, hidden), dtype=mx.bfloat16)
        copied = mx.positive(stacked)  # 親の配列と独立な材料（boundary が親の storage を抱えない）
        mx.eval(copied)
        layers_out[layer] = copied
    return MLXCompactDraftTapState(position, layers_out, window)


def validate_compact_mlx(source: object, saved: object, position: int, layers: tuple[int, ...], hidden: int) -> MLXCompactDraftTapState:
    """復元前に窓・位置・層・dtype を検査する（source をまだ変更しない）。"""
    window = getattr(_tap_shape(source), "window", None)
    if (not isinstance(saved, MLXCompactDraftTapState) or saved.observed != position
            or saved.window != window or set(saved.layers) != set(layers)):
        raise BlockError("BLOCK conversation drafter compact tap binding/window")
    for t in saved.layers.values():
        if t.dtype != mx.bfloat16 or tuple(t.shape) != (min(position, saved.window), hidden):
            raise BlockError("BLOCK conversation drafter compact tap shape/dtype")
    if not callable(getattr(getattr(source, "inner", source), "restore", None)):
        raise BlockError("BLOCK the draft source cannot restore its tap state")
    return saved


def restore_compact_mlx(source: object, saved: MLXCompactDraftTapState) -> None:
    """既存 restore の行形式へ渡す。保存配列を live へ貸さず、窓を独立に戻す。"""
    target: Any = getattr(source, "inner", source)
    rows = tuple({layer: t[i] for layer, t in saved.layers.items()} for i in range(min(saved.observed, saved.window)))
    target.restore(MLXDraftTapState(saved.observed, rows))


__all__ = ["MLXCompactDraftTapState", "MLXDraftSource", "MLXDraftTapState", "compact_snapshot_mlx",
           "restore_compact_mlx", "validate_compact_mlx"]
