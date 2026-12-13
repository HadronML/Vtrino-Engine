"""投機的デコード（DFlash2）の採否・分布の変換・観測（numpy のみ・torch 非依存）。

採否の式（1 round の草案 d_1..d_{B-1}、検証 block の位置 i の target の分布 p_i、草案の分布 q_i）:

- greedy（temperature 0）: 位置 i の target の argmax が d_{i+1} と一致する限り採用する。最初の不一致の位置では
  target の argmax を 1 つ採用して止める（bonus）。全部一致なら最後の位置の argmax を bonus にする。確定数は 1〜B。
  乱数は使わない。
- sampling（標準の speculative sampling）: 位置 i で u ~ U[0,1) を引き、u < min(1, p_i(d)/q_i(d)) なら d を採用する。
  棄却したら残差 r = max(0, p_i - q_i) / Σ max(0, p_i - q_i) から 1 token を引いて止める。全部採用なら最後の位置の p から
  bonus を引く。この手順で採用 token の分布は p に一致する（証明: 採用 d の確率 q(d)·min(1,p/q) と残差の和が p(x)）。
  草案は greedy walk の決定的な値なので、q_i は草案位置の点質量（δ）を既定にする。一般の q は `draft_q` で与えられる。

分布 p・q の変換は backend の sample と同じ規則を両方に掛ける（順序は backend と同じ）:
  繰返し（repetition: 出現済みの logit を正なら割り、負なら掛ける）→ presence/frequency の減算 → temperature
  （0 なら penalty 後の argmax の one-hot）→ top-k（降順・同点は ID 昇順）→ min-p（最大確率の比）→ top-p → 正規化。
  草案 q も同じ規則（点質量の場合は変換後も点質量のまま）。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from vtrino_engine.backends.base import Sampling
from vtrino_engine.errors import BlockError

SPEC_BLOCKS: tuple[int, ...] = (1, 4, 8)


@dataclass(frozen=True)
class SpeculativeConfig:
    """投機的デコードの設定。block は検証 block の token 数（1 は草案 0 個＝既存の decode と同じ経路）。

    既定は None（投機なし）。F4 で既定化するまで、明示指定の経路だけで使う。
    """

    block: int = 8

    def __post_init__(self) -> None:
        """block は drafter が対応する値だけ受ける（黙って丸めない）。"""
        if type(self.block) is not int or self.block not in SPEC_BLOCKS:
            raise BlockError(f"BLOCK speculative block must be one of {SPEC_BLOCKS}")


class DraftSource(Protocol):
    """草案の出し手（drafter）。core は torch を持たないため、実装は backend 側（reference 等）が与える。

    draft は、確定済みの末尾の tap（`window` 行まで）と anchor を受け、B-1 個の草案 token を返す。
    position は anchor の生成上の位置（生成済みの token 数。anchor 自身を含む直前までの数）。偽 drafter の検査や、
    確定列の位置で正解を引く実装に使う。
    """

    def draft(self, anchor: int, block: int, position: int) -> tuple[int, ...]:
        """anchor の後ろに続く草案 block-1 個。確定済み文脈は実装が保持する（tap の窓）。"""
        ...


@dataclass(frozen=True)
class RoundDecision:
    """1 round の採否。tokens は確定する token 列（草案の採用分 ＋ bonus）、accepted は採用した草案の数。"""

    accepted: int
    tokens: tuple[int, ...]


@dataclass(frozen=True)
class SparseDist:
    """疎な確率分布（token ID の 1-D int64 配列と確率の 1-D float64 配列、重複なし・総和 1）。"""

    ids: np.ndarray
    probs: np.ndarray


def _check_sparse_dist(q: SparseDist, vocab: int) -> None:
    """疎な草案分布の検査（1-D・範囲内・重複なし・有限非負・総和 1）。外れは BLOCK。"""
    ids = np.asarray(q.ids, np.int64)
    probs = np.asarray(q.probs, np.float64)
    if (ids.ndim != 1 or probs.ndim != 1 or ids.shape != probs.shape or ids.size < 1
            or np.any(ids < 0) or np.any(ids >= vocab) or np.unique(ids).size != ids.size
            or not np.all(np.isfinite(probs)) or np.any(probs < 0) or abs(float(probs.sum()) - 1.0) > 1e-9):
        raise BlockError("BLOCK draft distribution must be a finite non-negative vector summing to 1")


def _check_dist(q: np.ndarray, vocab: int) -> None:
    """草案の分布の検査（有限・非負・総和 1・語彙長）。外れは BLOCK。"""
    if q.shape != (vocab,) or not np.all(np.isfinite(q)) or np.any(q < 0) or abs(float(q.sum()) - 1.0) > 1e-9:
        raise BlockError("BLOCK draft distribution must be a finite non-negative vector summing to 1")


def target_distribution(logits: Any, policy: Sampling, history: tuple[int, ...]) -> np.ndarray:
    """1 位置の logits から、backend の sample と同じ変換を掛けた分布（FP64・総和 1）を返す。

    temperature 0 は penalty 後の argmax（同点は ID の小さい方）の one-hot。
    """
    a = np.asarray(logits, np.float64).copy()
    vocab = a.shape[0]
    if a.ndim != 1 or vocab < 1:
        raise BlockError("BLOCK distribution needs a 1-D logits row")
    if policy.temperature < 0 or not 0 < policy.top_p <= 1 or not 0 <= policy.min_p <= 1 or policy.repetition <= 0:
        raise BlockError("BLOCK invalid sampling policy")
    if type(policy.top_k) is not int or policy.top_k < 0:
        raise BlockError("BLOCK top_k must be an integer ≥ 0")
    if any(type(t) is not int or not 0 <= t < vocab for t in history):
        raise BlockError("BLOCK history token ID out of range")
    counts = np.bincount(np.asarray(history, np.int64), minlength=vocab).astype(np.float64) if history else np.zeros(vocab)
    seen = counts > 0
    penal = np.where(a > 0, a / policy.repetition, a * policy.repetition)
    a = np.where(seen, penal, a)
    a = a - policy.presence * seen - policy.frequency * counts
    if policy.temperature == 0:
        dist = np.zeros(vocab)
        dist[int(np.flatnonzero(a == a.max())[0])] = 1.0
        return dist
    a = a / policy.temperature
    order = np.argsort(-a, kind="stable")
    if policy.top_k:
        order = order[: policy.top_k]
    shifted = a[order] - a[order].max()
    probs = np.exp(shifted)
    probs = probs / probs.sum()
    keep = probs >= probs[0] * policy.min_p
    order, probs = order[keep], probs[keep]
    cum = np.cumsum(probs)
    keep_top_p = (cum - probs) < policy.top_p
    order, probs = order[keep_top_p], probs[keep_top_p]
    probs = probs / probs.sum()
    dist = np.zeros(vocab)
    dist[order] = probs
    return dist


def sample_dense(dist: np.ndarray, uniform: float) -> int:
    """分布から、注入された一様乱数 uniform で 1 token を引く（backend の sample と同じ順序・同じ区間の規則）。"""
    if not 0.0 <= uniform < 1.0:
        raise BlockError("BLOCK uniform must be in [0, 1)")
    order = np.argsort(-dist, kind="stable")
    cum = np.cumsum(dist[order])
    positive = int(np.count_nonzero(dist))
    index = int(np.searchsorted(cum, uniform, side="right"))
    return int(order[min(index, positive - 1)])


def decide_round_greedy_ids(top_ids: Sequence[int], vocab: int, drafts: tuple[int, ...], *, policy: Sampling,
                            histories: list[tuple[int, ...]]) -> RoundDecision:
    """E-H33: penalty なし greedy（temperature=0）の採否を、device 上で計算した argmax ID 列だけで決める。

    `decide_round` と同じ入力検査・同点規則（ID 昇順最小）を満たし、[B, V] の FP64 変換と host 転送を省く。
    """
    n = len(top_ids)
    if n != len(drafts) + 1 or len(histories) != n:
        raise BlockError("BLOCK verify rows must be one more than the drafts, with one history per row")
    if any(type(t) is not int for t in drafts):
        raise BlockError("BLOCK draft tokens must be integers")
    if vocab < 1:
        raise BlockError("BLOCK distribution needs a 1-D logits row")
    if policy.temperature != 0 or not 0 < policy.top_p <= 1 or not 0 <= policy.min_p <= 1 or policy.repetition != 1.0:
        raise BlockError("BLOCK invalid sampling policy")
    if policy.presence != 0.0 or policy.frequency != 0.0 or type(policy.top_k) is not int or policy.top_k < 0:
        raise BlockError("BLOCK invalid sampling policy")
    tokens: list[int] = []
    for i, d in enumerate(drafts):
        if any(type(t) is not int or not 0 <= t < vocab for t in histories[i]):
            raise BlockError("BLOCK history token ID out of range")
        top = int(top_ids[i])
        if top != d:
            tokens.append(top)
            return RoundDecision(accepted=i, tokens=tuple(tokens))
        tokens.append(d)
    if any(type(t) is not int or not 0 <= t < vocab for t in histories[n - 1]):
        raise BlockError("BLOCK history token ID out of range")
    tokens.append(int(top_ids[n - 1]))
    return RoundDecision(accepted=len(drafts), tokens=tuple(tokens))


def _topk_row_distribution(row_vals: np.ndarray, row_idxs: np.ndarray, policy: Sampling) -> tuple[np.ndarray, np.ndarray]:
    """top-k 抽出済みの 1 行から、target_distribution と同一規則（FP64・同点は ID 昇順）の疎分布を返す。"""
    scaled = row_vals / policy.temperature
    order = np.lexsort((row_idxs, -scaled))
    if policy.top_k and len(order) > policy.top_k:
        order = order[: policy.top_k]
    ids = row_idxs[order]
    s = scaled[order]
    shifted = s - s[0]
    probs = np.exp(shifted)
    probs = probs / probs.sum()
    keep = probs >= probs[0] * policy.min_p
    ids, probs = ids[keep], probs[keep]
    cum = np.cumsum(probs)
    keep_top_p = (cum - probs) < policy.top_p
    ids, probs = ids[keep_top_p], probs[keep_top_p]
    probs = probs / probs.sum()
    return ids, probs


def _sample_sparse_dist(ids: np.ndarray, probs: np.ndarray, uniform: float) -> int:
    """疎分布 (ids, probs) から sample_dense と同じ順序（確率降順・同点は ID 昇順）で 1 token を引く。"""
    if not 0.0 <= uniform < 1.0:
        raise BlockError("BLOCK uniform must be in [0, 1)")
    order = np.lexsort((ids, -probs))
    ids_s = ids[order]
    probs_s = probs[order]
    pos = probs_s > 0.0
    ids_s = ids_s[pos]
    probs_s = probs_s[pos]
    cum = np.cumsum(probs_s)
    index = int(np.searchsorted(cum, uniform, side="right"))
    return int(ids_s[min(index, len(ids_s) - 1)])


def decide_round_topk_rows(values: Any, indices: Any, vocab: int, drafts: tuple[int, ...], *, policy: Sampling,
                           histories: list[tuple[int, ...]], rng: Any,
                           draft_q: Sequence[SparseDist] | None = None) -> RoundDecision:
    """device 上で抽出した上位 top-k（[B, K]）の (logits, token_id) から FP64 で speculative sampling を行う。

    `temperature > 0` かつ `top_k > 0` の経路で、全語彙 [B, V] の D2H 転送と CPU argsort を省きつつ
    `decide_round` と同値の FP64 分布変換・採否・残差抽選を実行する。`draft_q` は点質量（None）または `SparseDist` の列。
    """
    vals = np.asarray(values, np.float64)
    idxs = np.asarray(indices, np.int64)
    n = len(drafts) + 1
    if vals.ndim != 2 or idxs.shape != vals.shape or vals.shape[0] != n or vals.shape[1] < 1 or len(histories) != n:
        raise BlockError("BLOCK verify rows must be one more than the drafts, with one history per row")
    if any(type(t) is not int for t in drafts):
        raise BlockError("BLOCK draft tokens must be integers")
    if vocab < 1:
        raise BlockError("BLOCK distribution needs a 1-D logits row")
    if policy.temperature <= 0 or not 0 < policy.top_p <= 1 or not 0 <= policy.min_p <= 1 or policy.repetition <= 0:
        raise BlockError("BLOCK invalid sampling policy")
    if type(policy.top_k) is not int or policy.top_k < 1:
        raise BlockError("BLOCK top_k must be a positive integer")
    if draft_q is not None and len(draft_q) != len(drafts):
        raise BlockError("BLOCK draft_q length must match drafts")
    tokens: list[int] = []
    for i, d in enumerate(drafts):
        if any(type(t) is not int or not 0 <= t < vocab for t in histories[i]):
            raise BlockError("BLOCK history token ID out of range")
        if not 0 <= d < vocab:
            raise BlockError("BLOCK draft token ID out of range")
        ids_i, probs_i = _topk_row_distribution(vals[i], idxs[i], policy)
        matches = np.flatnonzero(ids_i == d)
        p_d = float(probs_i[matches[0]]) if len(matches) else 0.0
        if draft_q is None:
            alpha = min(1.0, p_d)
            if float(rng.random()) < alpha:
                tokens.append(d)
                continue
            res = probs_i.copy()
            if len(matches):
                res[matches[0]] = 0.0
        else:
            qi = draft_q[i]
            _check_sparse_dist(qi, vocab)
            q_ids = np.asarray(qi.ids, np.int64)
            q_probs = np.asarray(qi.probs, np.float64)
            q_matches = np.flatnonzero(q_ids == d)
            q_d = float(q_probs[q_matches[0]]) if len(q_matches) else 0.0
            if q_d <= 0.0:
                raise BlockError("BLOCK draft token has zero proposal probability")
            alpha = min(1.0, p_d / q_d)
            if float(rng.random()) < alpha:
                tokens.append(d)
                continue
            q_map = dict(zip(q_ids.tolist(), q_probs.tolist(), strict=True))
            q_on_p = np.array([q_map.get(int(t), 0.0) for t in ids_i.tolist()], dtype=np.float64)
            res = np.maximum(probs_i - q_on_p, 0.0)
        mass = float(res.sum())
        if mass <= 0.0:
            raise BlockError("BLOCK residual distribution is empty (p equals q on a rejected draft)")
        tokens.append(_sample_sparse_dist(ids_i, res / mass, float(rng.random())))
        return RoundDecision(accepted=i, tokens=tuple(tokens))
    if any(type(t) is not int or not 0 <= t < vocab for t in histories[n - 1]):
        raise BlockError("BLOCK history token ID out of range")
    ids_b, probs_b = _topk_row_distribution(vals[n - 1], idxs[n - 1], policy)
    tokens.append(_sample_sparse_dist(ids_b, probs_b, float(rng.random())))
    return RoundDecision(accepted=len(drafts), tokens=tuple(tokens))


def decide_round(rows: Any, drafts: tuple[int, ...], *, policy: Sampling, histories: list[tuple[int, ...]], rng: Any,
                 draft_q: Sequence[np.ndarray | SparseDist] | None = None) -> RoundDecision:
    """1 round の採否（上の式）。rows は検証 block の logits（B 行、行 i は草案 d_{i+1} の予測）、drafts は B-1 個。

    histories[i] は行 i の penalty の履歴（確定済み＋草案の先頭 i 個）。rng は `random()` を持つ（sampling だけが使う）。
    draft_q は草案位置ごとの分布（None なら点質量）。greedy は乱数を引かない。
    """
    n = len(rows)
    if n != len(drafts) + 1 or len(histories) != n:
        raise BlockError("BLOCK verify rows must be one more than the drafts, with one history per row")
    if any(type(t) is not int for t in drafts):
        raise BlockError("BLOCK draft tokens must be integers")
    vocab = len(rows[0])
    if policy.temperature == 0:
        tokens: list[int] = []
        for i, d in enumerate(drafts):
            top = int(np.argmax(target_distribution(rows[i], policy, histories[i])))
            if top != d:
                tokens.append(top)
                return RoundDecision(accepted=i, tokens=tuple(tokens))
            tokens.append(d)
        tokens.append(int(np.argmax(target_distribution(rows[n - 1], policy, histories[n - 1]))))
        return RoundDecision(accepted=len(drafts), tokens=tuple(tokens))
    tokens = []
    for i, d in enumerate(drafts):
        p = target_distribution(rows[i], policy, histories[i])
        if draft_q is None:
            q = np.zeros(vocab)
            q[d] = 1.0
        else:
            qi = draft_q[i]
            if isinstance(qi, SparseDist):
                _check_sparse_dist(qi, vocab)
                q = np.zeros(vocab)
                q[np.asarray(qi.ids, np.int64)] = np.asarray(qi.probs, np.float64)
            else:
                q = np.asarray(qi, np.float64)
                _check_dist(q, vocab)
        if q[d] <= 0.0:
            raise BlockError("BLOCK draft token has zero proposal probability")
        alpha = min(1.0, float(p[d] / q[d]))
        if float(rng.random()) < alpha:
            tokens.append(d)
            continue
        residual = np.maximum(p - q, 0.0)
        mass = float(residual.sum())
        if mass <= 0.0:
            raise BlockError("BLOCK residual distribution is empty (p equals q on a rejected draft)")
        tokens.append(sample_dense(residual / mass, float(rng.random())))
        return RoundDecision(accepted=i, tokens=tuple(tokens))
    bonus = target_distribution(rows[n - 1], policy, histories[n - 1])
    tokens.append(sample_dense(bonus, float(rng.random())))
    return RoundDecision(accepted=len(drafts), tokens=tuple(tokens))


@dataclass
class SpecStats:
    """1 request の投機の観測（x_vtrino に出す材料）。round ごとに積み、document で要約する。"""

    block: int
    emitted: list[int] = field(default_factory=list)
    accepted_drafts: list[int] = field(default_factory=list)
    replayed: list[int] = field(default_factory=list)
    installed: list[int] = field(default_factory=list)
    reserve_peak: list[int] = field(default_factory=list)

    def record_round(self, *, emitted: int, accepted_drafts: int, replayed: int, installed: int, reserve_peak: int) -> None:
        """1 検証 step の結果。emitted は確定 token 数、replayed は再 forward した token 数（0 なら再計算なし）。"""
        self.emitted.append(emitted)
        self.accepted_drafts.append(accepted_drafts)
        self.replayed.append(replayed)
        self.installed.append(installed)
        self.reserve_peak.append(reserve_peak)

    def document(self) -> dict[str, Any]:
        """要約。空の request でも全項目を返す（既定値 0）。"""
        steps = len(self.emitted)
        hist: dict[str, int] = {}
        for e in self.emitted:
            hist[str(e)] = hist.get(str(e), 0) + 1
        loads = self.installed
        return {
            "block": self.block,
            "verify_steps": steps,
            "emitted_histogram": hist,
            "emitted_per_step_mean": (sum(self.emitted) / steps) if steps else 0.0,
            "drafts_total": (self.block - 1) * steps,
            "accepted_drafts_total": sum(self.accepted_drafts),
            "replays": sum(1 for r in self.replayed if r > 0),
            "replayed_tokens": sum(self.replayed),
            "loads_per_block_max": max(loads) if loads else 0,
            "loads_per_block_mean": (sum(loads) / steps) if steps else 0.0,
            "reserve_slots_max": max(self.reserve_peak) if self.reserve_peak else 0,
        }


def stop_index(confirmed: tuple[int, ...], *, base: int, limit: int, eos: frozenset[int], text_of: Any,
               stops: tuple[str, ...]) -> int | None:
    """確定列のうち、逐次 decode と同じ規則で止まる位置（index）を返す。止まらなければ None。

    逐次の規則（engine の decode と同じ順）:
    - EOS は確定させず止まる（その位置の token は generated に入らない）。戻り index は EOS の位置。
    - token を generated に入れた後、stop 文字列が完成したら止まる（その token は generated に残る）。
    - generated の長さが limit に達したら、その token で止まる。

    base は確定列より前の generated の長さ。text_of(tokens) は generated 全体の本文（stop 判定用）を返す。
    判定は副作用なし（parser・decoder を触らない）。
    """
    for i, token in enumerate(confirmed):
        if token in eos:
            return i
        if base + i + 1 >= limit:
            return i
        if stops and stop_text_hits(text_of(confirmed[: i + 1]), stops):
            return i
    return None


def stop_text_hits(text: str, stops: tuple[str, ...]) -> bool:
    """stop 文字列の一致（先頭からの一致の有無）。chat.parse.stop_cut と同じ判定。"""
    return any(s and s in text for s in stops)


__all__ = [
    "SPEC_BLOCKS",
    "DraftSource",
    "RoundDecision",
    "SparseDist",
    "SpecStats",
    "SpeculativeConfig",
    "decide_round",
    "decide_round_greedy_ids",
    "decide_round_topk_rows",
    "sample_dense",
    "stop_index",
    "stop_text_hits",
    "target_distribution",
]
