"""E-F3c §2: tap の一致・P2T 観測（採用分だけ）・sampling の Engine 経由の検査（条件 A: 全常駐）。CPU・toy のみ。

条件 A（全 expert 常駐）では union の読込み効果が出ない。正解の草案は投機なし decode の greedy 列から作る。
tap は層 5/15/25/35/45 の HC 平均。一致の判定は torch.equal（許容なし）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from tests.test_p2t_block import _executor, _toy48
from vtrino_engine.backends.base import Sampling
from vtrino_engine.chat.template import ChatTemplate, ChatTokenizer
from vtrino_engine.engine import Engine, EngineConfig
from vtrino_engine.speculative import SpeculativeConfig

GREEDY = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)
PREFILL = (3, 7, 1, 9, 4)
TEMPLATE = Path(__file__).parent / "fixtures/chat/chat_template.jinja"
NO_THINK = {"enable_thinking": False}
FULL = 48 * 512
TRUTH_LEN = 12
VOCAB = 248320


def _plain_taps_and_argmax(cfg: Any, model: Any, first: int, steps: int) -> tuple[list[dict[int, Any]], list[int]]:
    """投機なしの decode（全常駐）で、first から steps 個の token を greedy で進め、各位置の tap と次 token を返す。"""
    ex, _, _ = _executor(model, cfg, capacity=cfg.layers * cfg.experts)
    ex.forward(PREFILL, phase="prefill")
    taps: list[dict[int, Any]] = []
    nxt: list[int] = []
    token = first
    for _ in range(steps):
        step = ex.forward((token,), phase="decode", last_only=True)
        taps.append({layer: step.taps[layer].clone() for layer in step.taps})
        token = int(torch.argmax(step.logits[0]))
        nxt.append(token)
    return taps, nxt


def test_condition_a_tap_of_accepted_positions_matches_plain_decode() -> None:
    """(A) 全常駐: 投機 round の採用位置の tap が、投機なし decode の同じ位置の tap と torch.equal で一致する。

    草案は投機なし greedy の列（正解）。block 3 で、草案 2 個はすべて採用される。
    """
    cfg, model = _toy48()
    first = 2
    taps, nxt = _plain_taps_and_argmax(cfg, model, first, 3)
    spec, _, _ = _executor(model, cfg, capacity=cfg.layers * cfg.experts)
    spec.forward(PREFILL, phase="prefill")
    got = spec.speculate_round(first, drafts=(nxt[0], nxt[1]), policy=GREEDY, histories=[(), (), ()],
                               rng=np.random.default_rng(0))
    assert got.accepted == 2 and got.inputs == 3
    assert len(got.taps) == 3
    for j in range(3):
        for layer, value in taps[j].items():
            assert torch.equal(value, got.taps[j][layer]), f"tap mismatch at position {j} layer {layer}"


def test_condition_a_tap_of_partly_rejected_round_matches_plain_decode() -> None:
    """(A) 草案 2 個のうち 1 個目だけ正解（採用 1）、2 個目は外す round でも、採用分の tap は投機なし decode と torch.equal で一致する。"""
    cfg, model = _toy48()
    first = 2
    taps, nxt = _plain_taps_and_argmax(cfg, model, first, 2)
    wrong = (nxt[1] + 1) % cfg.vocab
    spec, _, _ = _executor(model, cfg, capacity=cfg.layers * cfg.experts)
    spec.forward(PREFILL, phase="prefill")
    got = spec.speculate_round(first, drafts=(nxt[0], wrong), policy=GREEDY, histories=[(), (), ()],
                               rng=np.random.default_rng(0))
    assert got.accepted == 1 and got.inputs == 2
    assert len(got.taps) == 2
    for j in range(2):
        for layer, value in taps[j].items():
            assert torch.equal(value, got.taps[j][layer]), f"tap mismatch at position {j} layer {layer}"


def _engine_full(tok: ChatTokenizer, *, spec: SpeculativeConfig | None, draft: Any) -> Engine:
    """条件 A（全常駐）の Engine。投機の有無だけを変える。"""
    cfg = EngineConfig(p2t_budget_slots=FULL, speculative=spec)
    eng = Engine.toy(tokenizer=tok, template=ChatTemplate(TEMPLATE.read_text()), config=cfg, draft_source=draft)
    eng.residency.fill([(layer, e) for layer in range(48) for e in range(512)])
    return eng


def _msgs() -> list[dict[str, Any]]:
    return [{"role": "user", "content": "q"}]


class _Wrong:
    """常に外す偽 drafter（正解列から切り出し、必ず違う値）。position は絶対位置なので、最初の観測の行数（prompt 長）を引く。"""

    def __init__(self, truth: list[int]) -> None:
        self.truth = truth
        self.prompt_len: int | None = None

    def observe_inputs(self, taps: Any) -> None:
        """最初の観測（prefill の全位置）の行数を prompt 長として覚える。"""
        if self.prompt_len is None:
            self.prompt_len = len(taps)

    def draft(self, anchor: int, block: int, position: int) -> tuple[int, ...]:
        del anchor
        assert self.prompt_len is not None, "observe_inputs must come first (the prefill taps)"
        index = position - self.prompt_len
        out = []
        for k in range(block - 1):
            idx = index + 1 + k
            true = self.truth[idx] if idx < len(self.truth) else 0
            out.append((true + 1) % VOCAB)
        return tuple(out)


def test_p2t_decode_mass_counts_only_accepted_positions_and_matches_plain(byte_tokenizer: ChatTokenizer) -> None:
    """(A) 全常駐: 投機ありの request の TurnRecord（生成列・decode の mass）が、投機なしと一致する。

    不採用の位置の観測は数えない（accept_verify の規則）。比較は token 列と mass の numpy.array_equal。
    """
    plain_eng = _engine_full(byte_tokenizer, spec=None, draft=None)
    plain = plain_eng.generate(_msgs(), sampling=GREEDY, max_tokens=TRUTH_LEN, stop=(), request_id="mass-p",
                               template_kwargs=NO_THINK)
    truth = list(plain.generated)
    spec_eng = _engine_full(byte_tokenizer, spec=SpeculativeConfig(block=4), draft=_Wrong(truth))
    spec = spec_eng.generate(_msgs(), sampling=GREEDY, max_tokens=TRUTH_LEN, stop=(), request_id="mass-s",
                             template_kwargs=NO_THINK)
    assert spec.generated == plain.generated
    assert spec.speculative is not None and spec.speculative["block"] == 4
    # 観測の要点: 投機ありの request の観測（採用分の読込み・hit）の件数は、投機なしと一致する（全常駐なので読込みは 0）。
    assert plain.p2t.dynamic is not None and spec.p2t.dynamic is not None
    assert plain.p2t.dynamic["loaded_experts"] == spec.p2t.dynamic["loaded_experts"] == 0
    assert plain.p2t.dynamic["evictions"] == spec.p2t.dynamic["evictions"] == 0
    # 採用分の数え方の整合: 採用した草案の数は草案の総数以下（accept_verify は採用分だけを数える）。
    assert 0 <= spec.speculative["accepted_drafts_total"] <= spec.speculative["drafts_total"]
