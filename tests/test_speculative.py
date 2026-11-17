"""投機的デコードの採否（torch 非依存の数式）と sampling の変換の検査。CPU・toy・固定 seed のみ。

- greedy: 位置 i の target の argmax が草案と一致する限り採用、最初の不一致で target の token を 1 つ採用（bonus）。
- sampling（標準の speculative sampling）: 受理確率 min(1, p/q)、棄却時は残差 max(0, p-q) の正規化から引く。
  草案は greedy walk の決定的な値なので q は草案位置の点質量（δ）。一般の q の式も検査する。
- 分布の変換（repetition・presence/frequency・temperature・top-k・min-p・top-p）は backend の sample と同じ規則。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from vtrino_engine.backends.base import Sampling
from vtrino_engine.backends.reference import ReferenceBackend
from vtrino_engine.errors import BlockError
from vtrino_engine.speculative import (
    SPEC_BLOCKS,
    SpecStats,
    SpeculativeConfig,
    decide_round,
    sample_dense,
    target_distribution,
)

# χ² の臨界値（df=4、α=0.001）。固定 seed で決定的に通る前提の許容（事前に宣言）。
CHI2_CRITICAL_DF4_ALPHA001 = 18.467


class _Uniforms:
    """rng の代用。random() が与えた列を順に返す（検査専用）。"""

    def __init__(self, values: list[float]) -> None:
        self._values = list(values)

    def random(self) -> float:
        return self._values.pop(0)


def _onehot_logits(vocab: int, hot: int) -> np.ndarray:
    row = np.full(vocab, -50.0)
    row[hot] = 50.0
    return row


GREEDY = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)
PLAIN = Sampling(temperature=1.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)


def test_config_accepts_only_the_block_sizes_of_the_drafter_and_no_draft() -> None:
    assert SPEC_BLOCKS == (1, 4, 8)
    assert SpeculativeConfig(block=8).block == 8
    for bad in (2, 3, 6, 16, 0):
        with pytest.raises(BlockError):
            SpeculativeConfig(block=bad)
    with pytest.raises(BlockError):
        SpeculativeConfig(block=True)  # type: ignore[arg-type]


# --- greedy --------------------------------------------------------------------------------


def test_greedy_round_accepts_matching_prefix_then_takes_the_target_bonus() -> None:
    """位置 i の argmax が草案 d_{i+1} と一致する限り採用。最初の不一致の位置の argmax を bonus にする。"""
    vocab = 9
    rows = np.stack([_onehot_logits(vocab, 3), _onehot_logits(vocab, 5), _onehot_logits(vocab, 7), _onehot_logits(vocab, 1)])
    # 草案 [5, 7, 2]: row0 の argmax=3 ≠ 5 → 採用 0、bonus=3
    d0 = decide_round(rows, (5, 7, 2), policy=GREEDY, histories=[(), (), (), ()], rng=_Uniforms([]))
    assert d0.accepted == 0 and d0.tokens == (3,)
    # 草案 [3, 5, 2]: row0=3 一致、row1=5 一致、row2=7 ≠ 2 → 採用 2、bonus=7
    d2 = decide_round(rows, (3, 5, 2), policy=GREEDY, histories=[(), (), (), ()], rng=_Uniforms([]))
    assert d2.accepted == 2 and d2.tokens == (3, 5, 7)


def test_greedy_full_acceptance_takes_the_last_row_as_bonus() -> None:
    """全部一致なら B 個（草案 B-1 個＋bonus 1）が確定する。bonus は最後の行の argmax。"""
    vocab = 9
    rows = np.stack([_onehot_logits(vocab, t) for t in (3, 5, 7, 1)])
    d = decide_round(rows, (3, 5, 7), policy=GREEDY, histories=[(), (), (), ()], rng=_Uniforms([]))
    assert d.accepted == 3 and d.tokens == (3, 5, 7, 1)


def test_greedy_ignores_the_random_source() -> None:
    """greedy は乱数を使わない（同じ入力は同じ結果）。"""
    vocab = 6
    rows = np.stack([_onehot_logits(vocab, 2), _onehot_logits(vocab, 4)])
    a = decide_round(rows, (2,), policy=GREEDY, histories=[(), ()], rng=_Uniforms([]))
    b = decide_round(rows, (2,), policy=GREEDY, histories=[(), ()], rng=_Uniforms([0.9]))
    assert a == b and a.tokens == (2, 4)


# --- 分布の変換（backend の sample と同じ規則） ----------------------------------------------


def test_distribution_transform_matches_the_backend_sample_on_a_uniform_grid() -> None:
    """target_distribution の抽選結果は backend の sample と同じ分布（同じ変換）。u の一様格子で数が一致する。"""
    torch.manual_seed(0)
    logits = torch.randn(7, dtype=torch.float32)
    policy = Sampling(temperature=0.8, top_p=0.9, top_k=4, min_p=0.05, presence=0.2, frequency=0.1, repetition=1.1)
    history = (1, 1, 3)
    backend = ReferenceBackend()
    dense = target_distribution(logits.double().numpy(), policy, history)
    assert dense.sum() == pytest.approx(1.0, abs=1e-12)
    grid = (np.arange(20000) + 0.5) / 20000
    ours = np.bincount([sample_dense(dense, float(u)) for u in grid], minlength=7)
    theirs = np.bincount([backend.sample(logits, policy, history, uniform=float(u)) for u in grid], minlength=7)
    assert np.all(np.abs(ours - theirs) <= 2)


def test_greedy_distribution_is_the_penalized_argmax_like_the_backend() -> None:
    """temperature 0 は penalty 後の argmax（backend と同じ）。"""
    logits = torch.tensor([0.1, 2.0, 1.9, -1.0])
    policy = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.5, frequency=0.0, repetition=1.0)
    history = (1,)  # token 1 の値を presence で下げる
    backend_pick = ReferenceBackend().sample(logits, policy, history, uniform=0.3)
    dense = target_distribution(logits.double().numpy(), policy, history)
    assert int(np.argmax(dense)) == backend_pick == 2
    assert dense.sum() == pytest.approx(1.0) and dense.max() == 1.0


# --- sampling（標準の speculative sampling） ----------------------------------------------------


def test_rejection_residual_is_the_normalised_positive_part_of_p_minus_q() -> None:
    """棄却時は残差 max(0, p-q) の正規化から引く。草案 d の mass が残差から消える。u は強制する。"""
    p = np.array([0.5, 0.3, 0.2])
    rows = np.stack([np.log(p), np.log(np.array([0.2, 0.5, 0.3]))])  # row0 が p、row1 は bonus 用（使わない）
    q = np.array([0.2, 0.5, 0.3])  # 草案の分布（d は q から引いた値 1）
    # 草案 d=1: α = min(1, p[1]/q[1]) = 0.6。u=0.9 で棄却 → 残差 max(0, p-q)=[0.3,0,0] → 正規化で token 0
    rng = _Uniforms([0.9, 0.0])
    d = decide_round(rows, (1,), policy=PLAIN, histories=[(), ()], rng=rng, draft_q=(q,))
    assert d.accepted == 0 and d.tokens == (0,)
    # u=0.5 で受理（0.5 < 0.6）→ 草案 1 を採用、bonus は row1 から
    rng2 = _Uniforms([0.5, 0.0])
    d2 = decide_round(rows, (1,), policy=PLAIN, histories=[(), ()], rng=rng2, draft_q=(q,))
    assert d2.accepted == 1 and d2.tokens[0] == 1


def test_a_draft_with_zero_target_probability_is_always_rejected() -> None:
    """p(d)=0 の草案は受理しない（α=0）。残差は p そのもの。"""
    logits = np.array([-np.inf, np.log(0.6), np.log(0.4)])  # p(0)=0 を厳密に作る
    rows = np.stack([logits, logits])
    rng = _Uniforms([0.999, 0.25])  # α=0 なので u に関係なく棄却。残差 = p → sample で 1（u=0.25）
    d = decide_round(rows, (0,), policy=PLAIN, histories=[(), ()], rng=rng, draft_q=(np.array([1.0, 0.0, 0.0]),))
    assert d.accepted == 0 and d.tokens == (1,)


def _chi2(observed: np.ndarray, expected: np.ndarray) -> float:
    return float(np.sum((observed - expected) ** 2 / expected))


def test_sampling_with_a_general_proposal_has_the_target_marginal() -> None:
    """(c) 草案 d ~ q（一般の分布）、受理・棄却の後の最初の出力の分布が target の p に一致する（χ²、固定 seed）。

    V=5、試行 20000。許容は χ² < 18.467（df=4、α=0.001）。
    """
    p = np.array([0.40, 0.25, 0.15, 0.12, 0.08])
    q = np.array([0.10, 0.10, 0.30, 0.30, 0.20])
    logits = np.log(p)
    rng = np.random.default_rng(20261118)
    trials = 20000
    counts = np.zeros(5)
    for _ in range(trials):
        draft = int(rng.choice(5, p=q))
        d = decide_round(np.stack([logits, logits]), (draft,), policy=PLAIN, histories=[(), ()], rng=rng, draft_q=(q,))
        counts[d.tokens[0]] += 1
    assert _chi2(counts, p * trials) < CHI2_CRITICAL_DF4_ALPHA001


def test_sampling_with_a_fixed_draft_point_mass_has_the_target_marginal() -> None:
    """(c) 草案が greedy walk の決定的な値（q は点質量 δ）でも、出力の最初の token の分布は p に一致する。"""
    p = np.array([0.40, 0.25, 0.15, 0.12, 0.08])
    logits = np.log(p)
    rng = np.random.default_rng(7)
    trials = 20000
    counts = np.zeros(5)
    for _ in range(trials):
        d = decide_round(np.stack([logits, logits]), (2,), policy=PLAIN, histories=[(), ()], rng=rng)
        counts[d.tokens[0]] += 1
    assert _chi2(counts, p * trials) < CHI2_CRITICAL_DF4_ALPHA001


def test_stats_document_is_a_plain_record_of_the_rounds() -> None:
    stats = SpecStats(block=4)
    stats.record_round(emitted=3, accepted_drafts=2, replayed=2, installed=5, reserve_peak=7)
    stats.record_round(emitted=1, accepted_drafts=0, replayed=0, installed=0, reserve_peak=3)
    doc = stats.document()
    assert doc["block"] == 4 and doc["verify_steps"] == 2 and doc["replays"] == 1 and doc["replayed_tokens"] == 2
    assert doc["emitted_histogram"] == {"3": 1, "1": 1}
    assert doc["drafts_total"] == 6 and doc["accepted_drafts_total"] == 2
    assert doc["loads_per_block_max"] == 5 and doc["loads_per_block_mean"] == pytest.approx(2.5)
    assert doc["reserve_slots_max"] == 7
    assert doc["emitted_per_step_mean"] == pytest.approx(2.0)
    empty = SpecStats(block=8).document()
    assert empty["verify_steps"] == 0 and empty["loads_per_block_max"] == 0
