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

import numpy as np
import torch
from torch import Tensor

from vtrino_engine.backends.base import Sampling
from vtrino_engine.backends.reference.drafter import (
    BLOCK_CHOICES,
    DrafterShape,
    DrafterWeights,
    _selector_scores,
    block_input_ids,
    context_kv,
    draft_block,
    draft_core,
    draft_core_candidates,
    project_context,
    select_draft_path,
)
from vtrino_engine.errors import BlockError
from vtrino_engine.speculative import SparseDist, _sample_sparse_dist, _topk_row_distribution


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
    # E-H22c: 草案の device の計算を CUDA graph で再生する口（`OpGraphs` を返す呼出し。None か戻りが None なら eager）。
    # 文脈が窓いっぱい（window-1 行、形が一定）の時だけ使う。同じ kernel を同じ順に再生するので草案は eager と同じ
    graphs_of: Any = None
    # E-H23b（既定 on）: 文脈の K/V を位置ごとに控え、草案ごとには新しい行だけを射影する（長い文脈で窓 2,047 行を毎回 FP32 で
    # 射影し直さない。3060 で文脈 2,962 token の草案 1 回 83 → 28ms）。行の射影の束ね方が変わるので、草案は丸めの範囲で変わり得る
    # （草案は提案だけで、出力は target が決める）。False で従来の毎回全体を射影する経路
    context_cache: bool = True
    _tail: deque[dict[int, Tensor]] = field(init=False)
    _conversation_revision: int = field(default=0, init=False)
    _kv_cache: tuple[Tensor, Tensor] | None = field(default=None, init=False)
    _kv_owner: list[tuple[int, dict[int, Tensor]] | None] = field(default_factory=list, init=False)
    _pin_meta: Tensor | None = field(default=None, init=False)
    _dev_meta: Tensor | None = field(default=None, init=False)
    _pin_pos: Tensor | None = field(default=None, init=False)
    _dev_pos: Tensor | None = field(default=None, init=False)
    _pin_embeds: Tensor | None = field(default=None, init=False)
    _dev_embeds: Tensor | None = field(default=None, init=False)
    _pin_ids: Tensor | None = field(default=None, init=False)
    _dev_ids: Tensor | None = field(default=None, init=False)
    _pin_cb_out: tuple[Tensor, Tensor, Tensor] | None = field(default=None, init=False)
    _async_draft_ev: Any = field(default=None, init=False)
    _pending_draft: tuple[int, int, int, Tensor, Tensor, Tensor] | None = field(default=None, init=False)
    kv_cache_stats: dict[str, int] = field(default_factory=lambda: {"drafts": 0, "rows_projected": 0}, init=False)

    def __post_init__(self) -> None:
        """直近 window 行だけを保持する（文脈は window-1 行で足りる）。"""
        self._tail = deque(maxlen=self.shape.window)

    def observe_inputs(self, taps: Sequence[Mapping[int, Tensor]]) -> None:
        """入力の tap を位置の順に追加する（prefill の全位置、続いて採用された入力）。各行は層 → [H]（[1, H] も可）。"""
        self._pending_draft = None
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
        self._pending_draft = None
        self._conversation_revision += 1
        self.observed += count

    def reset(self) -> None:
        """観測を空にする（新しい会話・KV を再利用しない request の最初）。"""
        self._pending_draft = None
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
        self._pending_draft = None
        self._conversation_revision += 1
        self.observed = state.observed
        self._tail = deque(state.tail, maxlen=self.shape.window)

    def begin_draft_async(self, anchor: int, block: int, position: int) -> bool:
        """次 round の Drafter CUDA Graph＋非同期 D2H を `commit_block` CPU の裏で先行投入する（値・乱数は完全一致）。"""
        self._pending_draft = None
        device = self.lm_head.device
        graphs = self.graphs_of() if callable(self.graphs_of) else None
        if (not self.context_cache or graphs is None or device.type != "cuda"
                or block not in BLOCK_CHOICES or not 0 <= anchor < self.shape.vocab
                or not 1 <= position <= self.observed):
            return False
        pred_table = self.weights.raw("candidate_selector.predecessor_codebook")
        if pred_table.device.type != "cpu":
            return False
        lo = max(0, position + 1 - self.shape.window)
        first = self.observed - len(self._tail)
        if lo < first:
            return False
        rows = list(self._tail)[lo - first: position - first]
        if not rows:
            return False
        self._update_kv_cache(rows, lo, graphs=graphs)
        if self._kv_cache is None or self._kv_cache[0].device != device:
            return False
        cand_dev, unary_dev, rank_dev = self._draft_candidates_graph(graphs, anchor, block, lo, len(rows))
        cb_pin = self._pin_cb_out
        if (cb_pin is None or cb_pin[0].shape != cand_dev.shape or cb_pin[1].shape != unary_dev.shape
                or cb_pin[2].shape != rank_dev.shape):
            cb_pin = (
                torch.empty(cand_dev.shape, dtype=cand_dev.dtype, pin_memory=True),
                torch.empty(unary_dev.shape, dtype=unary_dev.dtype, pin_memory=True),
                torch.empty(rank_dev.shape, dtype=rank_dev.dtype, pin_memory=True),
            )
            self._pin_cb_out = cb_pin
        cand_t, unary_t, rank_t = cb_pin
        cand_t.copy_(cand_dev, non_blocking=True)
        unary_t.copy_(unary_dev, non_blocking=True)
        rank_t.copy_(rank_dev, non_blocking=True)
        ev = self._async_draft_ev
        if ev is None:
            ev = torch.cuda.Event()  # type: ignore[no-untyped-call]
            self._async_draft_ev = ev
        ev.record(torch.cuda.current_stream(device))
        self._pending_draft = (anchor, block, position, cand_t, unary_t, rank_t)
        return True

    def _consume_pending_draft(self, anchor: int, block: int, position: int) -> tuple[Tensor, Tensor, Tensor] | None:
        """`begin_draft_async` が先行投入した結果が一致すれば event 完了だけを待って返す。"""
        pend = self._pending_draft
        self._pending_draft = None
        if pend is None or pend[0] != anchor or pend[1] != block or pend[2] != position:
            return None
        if self._async_draft_ev is not None:
            self._async_draft_ev.synchronize()
        return pend[3], pend[4], pend[5]

    def draft(self, anchor: int, block: int, position: int) -> tuple[int, ...]:
        """anchor（絶対位置 position）の後ろに続く block-1 個の草案。文脈は [lo, position) の tap（上流と同じ窓）。"""
        if not 1 <= position <= self.observed:
            raise BlockError("BLOCK drafter position must be ≥1 and no later than the observed inputs")
        pending = self._consume_pending_draft(anchor, block, position)
        if pending is not None:
            cand_cpu, unary_cpu, rank_cpu = pending
            pred_table = self.weights.raw("candidate_selector.predecessor_codebook")
            succ_table = self.weights.raw("candidate_selector.successor_codebook")
            anchor_cpu = torch.tensor([anchor], dtype=torch.long, device=pred_table.device)
            idx = select_draft_path(anchor_cpu, cand_cpu, unary_cpu, rank_cpu, pred_table, succ_table)
            return tuple(int(t) for t in cand_cpu.gather(1, idx[:, None])[:, 0].tolist())
        lo = max(0, position + 1 - self.shape.window)
        first = self.observed - len(self._tail)
        if lo < first:
            raise BlockError("BLOCK drafter context rows before the window were not retained")
        rows = list(self._tail)[lo - first: position - first]
        if self.context_cache and rows:
            return self._draft_cached(rows, anchor, block, lo)
        stacked = {k: torch.stack([row[k] for row in rows], dim=0) for k in self.shape.layer_ids}
        graphs = self.graphs_of() if callable(self.graphs_of) else None
        if graphs is not None and len(rows) == self.shape.window - 1:  # 定常（文脈は [lo, t) の window-1 行）
            return self._draft_graph(graphs, stacked, anchor, block, lo, len(rows))
        context = project_context(self.weights, self.shape, stacked, anchor_pos=len(rows) - 1)
        out = draft_block(self.weights, self.shape, context=context, anchor_id=anchor, embed=self.embed,
                          lm_head=self.lm_head, block=block, context_start=lo, head_fn=self.head_fn)
        return out.draft_tokens

    def draft_sample(self, anchor: int, block: int, position: int, *, policy: Sampling,
                     history: tuple[int, ...], rng: Any) -> tuple[tuple[int, ...], list[SparseDist]]:
        """temperature>0 用のソフト提案分布 q（SparseDist 列）と、そこから自己回帰サンプリングした草案を返す。

        `_selector_scores`（各スロットの前トークン条件付き候補スコア）に target と同じ温度・top_k・min_p・top_p 変換を掛けて
        提案分布 q_i を作り、`d_i ~ q_i` を引く。標準の speculative sampling（受理確率 min(1, p/q)）により、
        出力分布は target 分布 p と数学的に完全一致しつつ採択率を引き上げる。
        """
        if block not in BLOCK_CHOICES:
            raise ValueError("BLOCK drafter block must be 4 or 8")
        if not 0 <= anchor < self.shape.vocab:
            raise ValueError("BLOCK drafter anchor id outside vocabulary")
        if not 1 <= position <= self.observed:
            raise BlockError("BLOCK drafter position must be ≥1 and no later than the observed inputs")
        lo = max(0, position + 1 - self.shape.window)
        first = self.observed - len(self._tail)
        if lo < first:
            raise BlockError("BLOCK drafter context rows before the window were not retained")
        rows = list(self._tail)[lo - first: position - first]
        device = self.lm_head.device
        pred_table = self.weights.raw("candidate_selector.predecessor_codebook")
        succ_table = self.weights.raw("candidate_selector.successor_codebook")
        pending = self._consume_pending_draft(anchor, block, position)
        if pending is not None:
            cand_t, unary_t, rank_t = pending
        else:
            cand_dev: Tensor
            unary_dev: Tensor
            rank_dev: Tensor
            graphs = self.graphs_of() if callable(self.graphs_of) else None
            if self.context_cache and rows and graphs is not None and device.type == "cuda":
                self._update_kv_cache(rows, lo, graphs=graphs)
                if self._kv_cache is not None and self._kv_cache[0].device == device:
                    cand_dev, unary_dev, rank_dev = self._draft_candidates_graph(graphs, anchor, block, lo, len(rows))
                else:
                    cand_dev, unary_dev, rank_dev = self._draft_candidates_eager(rows, anchor, block, lo)
            else:
                cand_dev, unary_dev, rank_dev = self._draft_candidates_eager(rows, anchor, block, lo)

            if pred_table.device.type == "cpu" and cand_dev.device.type == "cuda":
                cb_pin = self._pin_cb_out
                if (cb_pin is None or cb_pin[0].shape != cand_dev.shape or cb_pin[1].shape != unary_dev.shape
                        or cb_pin[2].shape != rank_dev.shape):
                    cb_pin = (
                        torch.empty(cand_dev.shape, dtype=cand_dev.dtype, pin_memory=True),
                        torch.empty(unary_dev.shape, dtype=unary_dev.dtype, pin_memory=True),
                        torch.empty(rank_dev.shape, dtype=rank_dev.dtype, pin_memory=True),
                    )
                    self._pin_cb_out = cb_pin
                cand_t, unary_t, rank_t = cb_pin
                cand_t.copy_(cand_dev, non_blocking=True)
                unary_t.copy_(unary_dev, non_blocking=True)
                rank_t.copy_(rank_dev, non_blocking=True)
                torch.cuda.current_stream(device).synchronize()
            else:
                cand_t = cand_dev.to(pred_table.device)
                unary_t = unary_dev.to(pred_table.device)
                rank_t = rank_dev.to(pred_table.device)
        anchor_t = torch.tensor([anchor], dtype=torch.long, device=pred_table.device)
        scores = _selector_scores(anchor_t, cand_t[None], unary_t[None], rank_t[None], pred_table, succ_table)[0]
        cand_np = cand_t.detach().cpu().numpy().astype(np.int64)
        scores_np = scores.detach().double().cpu().numpy()

        has_penalty = policy.repetition != 1.0 or policy.presence != 0.0 or policy.frequency != 0.0
        hist_counts: dict[int, int] = {}
        if has_penalty:
            for t in history:
                hist_counts[t] = hist_counts.get(t, 0) + 1

        drafts: list[int] = []
        draft_q: list[SparseDist] = []
        prev_idx = 0
        for slot in range(block - 1):
            row_ids = cand_np[slot]
            row_scores = scores_np[slot, prev_idx].copy()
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
            prev_idx = int(np.flatnonzero(row_ids == tok)[0])
            if has_penalty:
                hist_counts[tok] = hist_counts.get(tok, 0) + 1
        return tuple(drafts), draft_q

    def _draft_candidates_eager(self, rows: Sequence[dict[int, Tensor]], anchor: int, block: int, lo: int) -> tuple[Tensor, Tensor, Tensor]:
        """eager 経路で `(cand, unary, rank_hidden)` を計算する（`draft_sample` 用のフォールバック）。"""
        device = self.lm_head.device
        ids = torch.tensor(block_input_ids(anchor, self.shape.mask_id, block), dtype=torch.long, device=device)
        block_embeds = self.embed[ids.to(self.embed.device)].to(device=device, dtype=torch.float32)
        if self.context_cache and rows:
            ctx_kv = self._context_kv_cached(rows, lo)
            positions = torch.arange(lo, lo + len(rows) + block, dtype=torch.long, device=device)
            cand, unary, rank_hidden, _logits, _hidden = draft_core_candidates(
                self.weights, self.shape, context=None, block_embeds=block_embeds,
                positions=positions, lm_head=self.lm_head, head_fn=self.head_fn, ctx_kv=ctx_kv,
            )
            return cand, unary, rank_hidden
        stacked = {k: torch.stack([row[k] for row in rows], dim=0) for k in self.shape.layer_ids}
        context = project_context(self.weights, self.shape, stacked, anchor_pos=len(rows) - 1)
        positions = torch.arange(lo, lo + len(rows) + block, dtype=torch.long, device=device)
        cand, unary, rank_hidden, _logits, _hidden = draft_core_candidates(
            self.weights, self.shape, context=context, block_embeds=block_embeds,
            positions=positions, lm_head=self.lm_head, head_fn=self.head_fn,
        )
        return cand, unary, rank_hidden

    def _draft_candidates_graph(self, graphs: Any, anchor: int, block: int, lo: int, n_rows: int) -> tuple[Tensor, Tensor, Tensor]:
        """常駐 KV リングバッファを CUDA Graph で再生し、`(cand, unary, rank_hidden)` を返す。"""
        assert self._kv_cache is not None
        keys, values = self._kv_cache
        device = self.lm_head.device
        window = self.shape.window
        ids_tuple = block_input_ids(anchor, self.shape.mask_id, block)
        if self.embed.device.type == "cpu":
            if (self._pin_embeds is None or self._dev_embeds is None
                    or int(self._pin_embeds.shape[0]) != block or self._dev_embeds.device != device):
                self._pin_embeds = torch.empty((block, self.shape.hidden), dtype=torch.float32, pin_memory=True)
                self._dev_embeds = torch.empty((block, self.shape.hidden), dtype=torch.float32, device=device)
                mask_vec = self.embed[self.shape.mask_id].float()
                for row_i in range(1, block):
                    self._pin_embeds[row_i].copy_(mask_vec)
            self._pin_embeds[0].copy_(self.embed[anchor].float())
            self._dev_embeds.copy_(self._pin_embeds, non_blocking=True)
            block_embeds = self._dev_embeds
        else:
            ids_dev_emb = torch.tensor(ids_tuple, dtype=torch.long, device=self.embed.device)
            block_embeds = self.embed[ids_dev_emb].to(device=device, dtype=torch.float32)
        if self._pin_meta is None or self._dev_meta is None or self._dev_meta.device != device:
            self._pin_meta = torch.empty((2,), dtype=torch.long, pin_memory=True)
            self._dev_meta = torch.empty((2,), dtype=torch.long, device=device)
        self._pin_meta[0] = lo
        self._pin_meta[1] = n_rows
        self._dev_meta.copy_(self._pin_meta, non_blocking=True)
        lo_t = self._dev_meta[0:1]
        n_rows_t = self._dev_meta[1:2]
        weights, shape, lm_head, head_fn = self.weights, self.shape, self.lm_head, self.head_fn
        ctx_kv = [(keys[layer], values[layer]) for layer in range(shape.layers)]
        use_ring_fused = False
        if device.type == "cuda" and 32 <= shape.head_dim <= 256 and shape.head_dim % 32 == 0:
            from vtrino_engine.backends.torch_device.fused_routed_int8 import has_drafter_gqa_attn_cuda

            use_ring_fused = has_drafter_gqa_attn_cuda(device)

        def fn_host_cb(embeds: Tensor, lo_in: Tensor, n_in: Tensor) -> tuple[Tensor, Tensor, Tensor]:
            blk_pos = torch.arange(block, dtype=torch.long, device=device) + (lo_in + n_in)
            if use_ring_fused:
                cand, unary, rank_hidden, _logits, _hidden = draft_core_candidates(
                    weights, shape, context=None, block_embeds=embeds, positions=blk_pos,
                    lm_head=lm_head, head_fn=head_fn, ctx_kv=ctx_kv, ring_ctx=(lo_in, n_in),
                )
            else:
                slot_idx = torch.arange(window, dtype=torch.long, device=device)
                ctx_mask = ((slot_idx - lo_in) % window) < n_in
                cand, unary, rank_hidden, _logits, _hidden = draft_core_candidates(
                    weights, shape, context=None, block_embeds=embeds, positions=blk_pos,
                    lm_head=lm_head, head_fn=head_fn, ctx_kv=ctx_kv, ctx_mask=ctx_mask,
                )
            return cand, unary, rank_hidden

        key_h = ("drafter_cached_host_cb", block, keys.data_ptr(), values.data_ptr(), use_ring_fused)
        cand_out, unary_out, rank_out = graphs.run(key_h, fn_host_cb, (block_embeds, lo_t, n_rows_t))
        return cand_out, unary_out, rank_out

    def _update_kv_cache(self, rows: Sequence[dict[int, Tensor]], lo: int, *, graphs: Any = None) -> tuple[Tensor, Tensor]:
        """E-H23b / E-H39e / E-H41b: 文脈の K/V リングバッファ `[layers, window, kv_heads, head_dim]` を更新し `(keys, values)` を返す。

        E-H41b: CUDA ＋ `graphs` 有効かつ新規行 `1 <= m <= 4`（定常 decode の 100%）は `OpGraphs` で 1 回の CUDA Graph 再生に統合し、
        eager の `project_context`＋5 層 `context_kv`（約 2.6 ms/step）を約 0.3 ms/step へ短縮する。
        """
        shape = self.shape
        window = shape.window
        device = rows[0][shape.layer_ids[0]].device
        if self._kv_cache is None or self._kv_cache[0].device != device:
            dims = (shape.layers, window, shape.kv_heads, shape.head_dim)
            self._kv_cache = (torch.zeros(dims, dtype=torch.float32, device=device),
                              torch.zeros(dims, dtype=torch.float32, device=device))
            self._kv_owner = [None] * window
        keys, values = self._kv_cache
        owner = self._kv_owner
        missing = []
        for i, row in enumerate(rows):
            got = owner[(lo + i) % window]
            if got is None or got[0] != lo + i or got[1] is not row:
                missing.append(i)
        if missing:
            m = len(missing)
            layer_ids = tuple(shape.layer_ids)
            taps_list = [torch.stack([rows[i][k] for i in missing], dim=0) for k in layer_ids]
            if graphs is not None and device.type == "cuda" and 1 <= m <= 4:
                if self._pin_pos is None or self._dev_pos is None or self._dev_pos.device != device:
                    self._pin_pos = torch.empty((4,), dtype=torch.long, pin_memory=True)
                    self._dev_pos = torch.empty((4,), dtype=torch.long, device=device)
                for idx_m, i in enumerate(missing):
                    self._pin_pos[idx_m] = lo + i
                pos = self._dev_pos[:m]
                pos.copy_(self._pin_pos[:m], non_blocking=True)
                weights = self.weights

                def fn_upd(pos_in: Tensor, *taps: Tensor) -> Tensor:
                    ctx = project_context(weights, shape, dict(zip(layer_ids, taps, strict=True)), anchor_pos=m - 1)
                    slots = pos_in % window
                    for layer in range(shape.layers):
                        k, v = context_kv(shape, weights, layer, ctx, pos_in)
                        keys[layer].index_copy_(0, slots, k.float())
                        values[layer].index_copy_(0, slots, v.float())
                    return slots

                key_u = ("drafter_kv_update", m, keys.data_ptr(), values.data_ptr())
                graphs.run(key_u, fn_upd, (pos, *taps_list))
            else:
                stacked = dict(zip(layer_ids, taps_list, strict=True))
                ctx = project_context(self.weights, shape, stacked, anchor_pos=m - 1)
                pos = torch.tensor([lo + i for i in missing], dtype=torch.long, device=device)
                slots = pos % window
                for layer in range(shape.layers):
                    k, v = context_kv(shape, self.weights, layer, ctx, pos)
                    keys[layer, slots] = k.float()
                    values[layer, slots] = v.float()
            for i in missing:
                owner[(lo + i) % window] = (lo + i, rows[i])
            self.kv_cache_stats["rows_projected"] += m
        self.kv_cache_stats["drafts"] += 1
        return keys, values

    def _context_kv_cached(self, rows: Sequence[dict[int, Tensor]], lo: int) -> list[tuple[Tensor, Tensor]]:
        """E-H23b: 文脈（位置 lo から rows の行）の層ごとの K/V。控えに無い行（位置と tap の行の組が違う行）だけを射影して書く。

        控えは位置 mod window の slot（[層, window, kv_heads, head_dim] の FP32）。行の同一性は tap の dict の同一性で見る（確定した
        位置の tap は書き換わらない。会話の復元・reset は別の dict になるので射影し直す）。
        """
        shape = self.shape
        window = shape.window
        keys, values = self._update_kv_cache(rows, lo)
        if lo == 0 and len(rows) <= window:
            return [(keys[layer, :len(rows)], values[layer, :len(rows)]) for layer in range(shape.layers)]
        order = torch.arange(lo, lo + len(rows), dtype=torch.long, device=keys.device) % window
        k_all, v_all = keys.index_select(1, order), values.index_select(1, order)
        return [(k_all[layer], v_all[layer]) for layer in range(shape.layers)]

    def _draft_cached(self, rows: Sequence[dict[int, Tensor]], anchor: int, block: int, lo: int) -> tuple[int, ...]:
        """E-H23b: 控えた文脈の K/V で草案を作る（式は `draft_block` と同じ。文脈の射影を新しい行だけにする）。"""
        if block not in BLOCK_CHOICES:
            raise ValueError("BLOCK drafter block must be 4 or 8")
        if not 0 <= anchor < self.shape.vocab:
            raise ValueError("BLOCK drafter anchor id outside vocabulary")
        device = self.lm_head.device
        graphs = self.graphs_of() if callable(self.graphs_of) else None
        if graphs is not None and device.type == "cuda":
            self._update_kv_cache(rows, lo, graphs=graphs)
            if self._kv_cache is not None and self._kv_cache[0].device == device:
                return self._draft_cached_graph(graphs, anchor, block, lo, len(rows))
        ctx_kv = self._context_kv_cached(rows, lo)
        ids = torch.tensor(block_input_ids(anchor, self.shape.mask_id, block), dtype=torch.long, device=device)
        block_embeds = self.embed[ids.to(self.embed.device)].to(device=device, dtype=torch.float32)
        positions = torch.arange(lo, lo + len(rows) + block, dtype=torch.long, device=device)
        cand, idx, _logits, _hidden = draft_core(self.weights, self.shape, context=None, block_embeds=block_embeds, ids=ids,
                                                 positions=positions, lm_head=self.lm_head, head_fn=self.head_fn, ctx_kv=ctx_kv)
        return tuple(int(t) for t in cand.gather(1, idx[:, None])[:, 0].tolist())

    def _draft_cached_graph(self, graphs: Any, anchor: int, block: int, lo: int, n_rows: int) -> tuple[int, ...]:
        """常駐 KV リングバッファ `[layers, window, kv_heads, head_dim]` を固定形状のまま参照して Drafter を CUDA Graph で再生する。"""
        assert self._kv_cache is not None
        keys, values = self._kv_cache
        device = self.lm_head.device
        window = self.shape.window
        ids_tuple = block_input_ids(anchor, self.shape.mask_id, block)
        if self.embed.device.type == "cpu":
            if (self._pin_embeds is None or self._dev_embeds is None
                    or int(self._pin_embeds.shape[0]) != block or self._dev_embeds.device != device):
                self._pin_embeds = torch.empty((block, self.shape.hidden), dtype=torch.float32, pin_memory=True)
                self._dev_embeds = torch.empty((block, self.shape.hidden), dtype=torch.float32, device=device)
                mask_vec = self.embed[self.shape.mask_id].float()
                for row_i in range(1, block):
                    self._pin_embeds[row_i].copy_(mask_vec)
            self._pin_embeds[0].copy_(self.embed[anchor].float())
            self._dev_embeds.copy_(self._pin_embeds, non_blocking=True)
            block_embeds = self._dev_embeds
        else:
            ids_dev_emb = torch.tensor(ids_tuple, dtype=torch.long, device=self.embed.device)
            block_embeds = self.embed[ids_dev_emb].to(device=device, dtype=torch.float32)
        if self._pin_meta is None or self._dev_meta is None or self._dev_meta.device != device:
            self._pin_meta = torch.empty((2,), dtype=torch.long, pin_memory=True)
            self._dev_meta = torch.empty((2,), dtype=torch.long, device=device)
        self._pin_meta[0] = lo
        self._pin_meta[1] = n_rows
        self._dev_meta.copy_(self._pin_meta, non_blocking=True)
        lo_t = self._dev_meta[0:1]
        n_rows_t = self._dev_meta[1:2]
        weights, shape, lm_head, head_fn = self.weights, self.shape, self.lm_head, self.head_fn
        ctx_kv = [(keys[layer], values[layer]) for layer in range(shape.layers)]
        use_ring_fused = False
        if device.type == "cuda" and 32 <= shape.head_dim <= 256 and shape.head_dim % 32 == 0:
            from vtrino_engine.backends.torch_device.fused_routed_int8 import has_drafter_gqa_attn_cuda

            use_ring_fused = has_drafter_gqa_attn_cuda(device)
        pred_table = weights.raw("candidate_selector.predecessor_codebook")
        succ_table = weights.raw("candidate_selector.successor_codebook")
        if pred_table.device != device:
            # codebook が CPU に退避されている場合は、graph で (cand, unary, rank_hidden) 計数 KB だけを出し、
            # greedy_path を CPU で実行する（CUDA Graph の host 同期禁止を守りつつ VRAM 244 MiB を節約）
            def fn_host_cb(embeds: Tensor, lo_in: Tensor, n_in: Tensor) -> tuple[Tensor, Tensor, Tensor]:
                blk_pos = torch.arange(block, dtype=torch.long, device=device) + (lo_in + n_in)
                if use_ring_fused:
                    cand, unary, rank_hidden, _logits, _hidden = draft_core_candidates(
                        weights, shape, context=None, block_embeds=embeds, positions=blk_pos,
                        lm_head=lm_head, head_fn=head_fn, ctx_kv=ctx_kv, ring_ctx=(lo_in, n_in),
                    )
                else:
                    slot_idx = torch.arange(window, dtype=torch.long, device=device)
                    ctx_mask = ((slot_idx - lo_in) % window) < n_in
                    cand, unary, rank_hidden, _logits, _hidden = draft_core_candidates(
                        weights, shape, context=None, block_embeds=embeds, positions=blk_pos,
                        lm_head=lm_head, head_fn=head_fn, ctx_kv=ctx_kv, ctx_mask=ctx_mask,
                    )
                return cand, unary, rank_hidden

            key_h = ("drafter_cached_host_cb", block, keys.data_ptr(), values.data_ptr(), use_ring_fused)
            cand, unary, rank_hidden = graphs.run(key_h, fn_host_cb, (block_embeds, lo_t, n_rows_t))
            # E-H41c: 3 回の個別 `.to(cpu)` 同期を 1 回の pinned 非同期 D2H ＋ 1 回 stream 同期へ統合
            if pred_table.device.type == "cpu":
                cb_pin = self._pin_cb_out
                if (cb_pin is None or cb_pin[0].shape != cand.shape or cb_pin[1].shape != unary.shape
                        or cb_pin[2].shape != rank_hidden.shape):
                    cb_pin = (
                        torch.empty(cand.shape, dtype=cand.dtype, pin_memory=True),
                        torch.empty(unary.shape, dtype=unary.dtype, pin_memory=True),
                        torch.empty(rank_hidden.shape, dtype=rank_hidden.dtype, pin_memory=True),
                    )
                    self._pin_cb_out = cb_pin
                cand_cpu, unary_cpu, rank_cpu = cb_pin
                cand_cpu.copy_(cand, non_blocking=True)
                unary_cpu.copy_(unary, non_blocking=True)
                rank_cpu.copy_(rank_hidden, non_blocking=True)
                torch.cuda.current_stream(device).synchronize()
            else:
                cand_cpu = cand.to(pred_table.device)
                unary_cpu = unary.to(pred_table.device)
                rank_cpu = rank_hidden.to(pred_table.device)
            anchor_cpu = torch.tensor([anchor], dtype=torch.long, device=pred_table.device)
            idx = select_draft_path(anchor_cpu, cand_cpu, unary_cpu, rank_cpu, pred_table, succ_table)
            return tuple(int(t) for t in cand_cpu.gather(1, idx[:, None])[:, 0].tolist())

        if self._pin_ids is None or self._dev_ids is None or int(self._pin_ids.shape[0]) != block or self._dev_ids.device != device:
            self._pin_ids = torch.empty((block,), dtype=torch.long, pin_memory=True)
            self._dev_ids = torch.empty((block,), dtype=torch.long, device=device)
            for row_i in range(1, block):
                self._pin_ids[row_i] = self.shape.mask_id
        self._pin_ids[0] = anchor
        self._dev_ids.copy_(self._pin_ids, non_blocking=True)
        ids = self._dev_ids

        def fn(embeds: Tensor, ids_t: Tensor, lo_in: Tensor, n_in: Tensor) -> Tensor:
            blk_pos = torch.arange(block, dtype=torch.long, device=device) + (lo_in + n_in)
            if use_ring_fused:
                cand, idx, _logits, _hidden = draft_core(
                    weights, shape, context=None, block_embeds=embeds, ids=ids_t,
                    positions=blk_pos, lm_head=lm_head, head_fn=head_fn,
                    ctx_kv=ctx_kv, ring_ctx=(lo_in, n_in),
                )
            else:
                slot_idx = torch.arange(window, dtype=torch.long, device=device)
                ctx_mask = ((slot_idx - lo_in) % window) < n_in
                cand, idx, _logits, _hidden = draft_core(
                    weights, shape, context=None, block_embeds=embeds, ids=ids_t,
                    positions=blk_pos, lm_head=lm_head, head_fn=head_fn,
                    ctx_kv=ctx_kv, ctx_mask=ctx_mask,
                )
            return cand.gather(1, idx[:, None])[:, 0]

        key = ("drafter_cached", block, keys.data_ptr(), values.data_ptr(), use_ring_fused)
        tokens = graphs.run(key, fn, (block_embeds, ids, lo_t, n_rows_t))
        return tuple(int(t) for t in tokens.tolist())

    def _draft_graph(self, graphs: Any, stacked: Mapping[int, Tensor], anchor: int, block: int, lo: int, n_rows: int) -> tuple[int, ...]:
        """E-H22c: `draft` の device の計算（文脈の射影・backbone・head・候補の選択）を 1 つの graph で再生する。

        入力は block の埋込み・入力 ID・文脈の先頭の位置・tap の行（graph の外で作る。埋込みの表は host にあり得る）。検査は
        `draft_block` と同じ。位置は arange(n) + 先頭（整数の加算で eager の arange(先頭, 先頭+n) と同じ値）。
        """
        if block not in BLOCK_CHOICES:
            raise ValueError("BLOCK drafter block must be 4 or 8")
        if not 0 <= anchor < self.shape.vocab:
            raise ValueError("BLOCK drafter anchor id outside vocabulary")
        device = self.lm_head.device
        ids = torch.tensor(block_input_ids(anchor, self.shape.mask_id, block), dtype=torch.long, device=device)
        block_embeds = self.embed[ids.to(self.embed.device)].to(device=device, dtype=torch.float32)
        start = torch.tensor([lo], dtype=torch.long, device=device)
        layer_ids = tuple(self.shape.layer_ids)
        weights, shape, lm_head, head_fn = self.weights, self.shape, self.lm_head, self.head_fn

        pred_table = weights.raw("candidate_selector.predecessor_codebook")
        succ_table = weights.raw("candidate_selector.successor_codebook")
        if pred_table.device != device:
            def fn_host_cb(embeds: Tensor, start_t: Tensor, *taps: Tensor) -> tuple[Tensor, Tensor, Tensor]:
                context = project_context(weights, shape, dict(zip(layer_ids, taps, strict=True)), anchor_pos=n_rows - 1)
                positions = torch.arange(n_rows + block, dtype=torch.long, device=device) + start_t
                cand, unary, rank_hidden, _logits, _hidden = draft_core_candidates(
                    weights, shape, context=context, block_embeds=embeds, positions=positions,
                    lm_head=lm_head, head_fn=head_fn,
                )
                return cand, unary, rank_hidden

            cand, unary, rank_hidden = graphs.run(
                ("drafter_host_cb", n_rows, block), fn_host_cb,
                (block_embeds, start, *(stacked[k] for k in layer_ids)),
            )
            anchor_cpu = torch.tensor([anchor], dtype=torch.long, device=pred_table.device)
            cand_cpu = cand.to(pred_table.device)
            idx = select_draft_path(anchor_cpu, cand_cpu, unary, rank_hidden, pred_table, succ_table)
            return tuple(int(t) for t in cand_cpu.gather(1, idx[:, None])[:, 0].tolist())

        def fn(embeds: Tensor, ids_t: Tensor, start_t: Tensor, *taps: Tensor) -> Tensor:
            context = project_context(weights, shape, dict(zip(layer_ids, taps, strict=True)), anchor_pos=n_rows - 1)
            positions = torch.arange(n_rows + block, dtype=torch.long, device=device) + start_t
            cand, idx, _logits, _hidden = draft_core(weights, shape, context=context, block_embeds=embeds, ids=ids_t,
                                                     positions=positions, lm_head=lm_head, head_fn=head_fn)
            return cand.gather(1, idx[:, None])[:, 0]

        tokens = graphs.run(("drafter", n_rows, block), fn, (block_embeds, ids, start, *(stacked[k] for k in layer_ids)))
        return tuple(int(t) for t in tokens.tolist())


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
