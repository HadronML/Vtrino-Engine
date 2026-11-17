"""E-F3d §2: sampling の採否に渡る入力が、投機なし decode と一致することの決定的な検査（CPU・toy のみ）。

E-F3c の Engine 経由の χ² の xfail（240 回の生成・組が一様に散って検定が無効）を置き換える。採否の数式の分布の正しさは
単体の χ²（tests/test_speculative.py の `decide_round` の検査）で示す。Engine 経由で示すのは「採否に渡る分布が正しい」こと:

1. 投機の round の検証行 i（block の位置 i の入力の後の予測）が、同じ入力列を投機なしの decode で 1 token ずつ流したときの
   行 i と np.array_equal（bit 一致）。全常駐の toy で成り立つ（probe: 行 0〜3 すべて maxabs 0.0）。
2. 同じ行の履歴（penalty の入力）と sampling の設定が、投機なしの同じ位置と一致する。
3. よって採否の式（単体 χ²）と合わせ、採用 token の分布は投機なしの sampling と同じ分布になる。

検査の設計: 正解列は投機なしの greedy 生成。right の草案は正解（全採用の round の入力）、wrong の草案は必ず外す（位置 1 で
不採用の round の入力）。注意: sampling の受理は確率 min(1, p/q) で決まるため、正解の草案でも全採用にはならない。乱数の
消費順も投機なしと違うため、同じ seed で token 列が一致することは期待しない。
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import vtrino_engine.model.executor as executor_mod
from vtrino_engine.backends.base import Sampling
from vtrino_engine.chat.template import ChatTemplate, ChatTokenizer
from vtrino_engine.engine import Engine, EngineConfig
from vtrino_engine.speculative import SpeculativeConfig

TEMPLATE = Path(__file__).parent / "fixtures/chat/chat_template.jinja"
FULL = 48 * 512
VOCAB = 248320
NO_THINK = {"enable_thinking": False}
GREEDY = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)
SAMPLE = Sampling(temperature=1.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)
SEED = 20261118


class _Truth:
    """正解列から草案を切り出す偽 drafter。right は正解、wrong は必ず外す。

    position は絶対位置。最初の観測（prefill の全位置）の行数を prompt 長として覚え、生成上の index（position - prompt 長）で引く。
    """

    def __init__(self, truth: list[int], mode: str) -> None:
        self.truth = truth
        self.mode = mode
        self.prompt_len: int | None = None

    def observe_inputs(self, taps: Any) -> None:
        """最初の観測（prefill）の行数を prompt 長として覚える。"""
        if self.prompt_len is None:
            self.prompt_len = len(taps)

    def draft(self, anchor: int, block: int, position: int) -> tuple[int, ...]:
        """anchor の後ろの block-1 個（正解列の続き。wrong は +1 で必ず違う値）。"""
        del anchor
        assert self.prompt_len is not None, "observe_inputs must come first (the prefill taps)"
        index = position - self.prompt_len
        out = []
        for k in range(block - 1):
            idx = index + 1 + k
            true = self.truth[idx] if idx < len(self.truth) else 0
            out.append(true if self.mode == "right" else (true + 1) % VOCAB)
        return tuple(out)


def _engine(tok: ChatTokenizer, *, spec: SpeculativeConfig | None, draft: Any) -> Engine:
    """全常駐の toy Engine（既存の Engine.toy）。spec が None なら投機なし。"""
    eng = Engine.toy(tokenizer=tok, template=ChatTemplate(TEMPLATE.read_text()),
                     config=EngineConfig(p2t_budget_slots=FULL, speculative=spec), draft_source=draft)
    eng.residency.fill([(layer, e) for layer in range(48) for e in range(512)])
    return eng


def _generate(eng: Engine, rid: str, *, sampling: Sampling, seed: int, max_tokens: int) -> Any:
    msgs = [{"role": "user", "content": "q"}]
    return eng.generate(msgs, sampling=sampling, max_tokens=max_tokens, stop=(), request_id=rid,
                        template_kwargs=NO_THINK, seed=seed)


class _CaptureDecide:
    """executor の decide_round を包み、呼出しごとの入力（行・草案・履歴・設定）を記録する。採否の結果は変えない。"""

    def __init__(self, original: Callable[..., Any]) -> None:
        self.original = original
        self.calls: list[dict[str, Any]] = []

    def __call__(self, rows: Any, drafts: Any, *, policy: Any, histories: Any, rng: Any, draft_q: Any = None) -> Any:
        self.calls.append({"rows": np.array(rows, dtype=np.float64, copy=True), "drafts": tuple(drafts),
                           "policy": policy, "histories": [tuple(h) for h in histories]})
        return self.original(rows, drafts, policy=policy, histories=histories, rng=rng, draft_q=draft_q)


def _plain_rows(tok: ChatTokenizer, inputs: list[int]) -> list[np.ndarray]:
    """投機なしの decode（既存の経路）で、prefill の後に inputs を 1 token ずつ流したときの各行（行 i は inputs[i] の後の logits）。"""
    eng = _engine(tok, spec=None, draft=None)
    _generate(eng, "prefill-end", sampling=GREEDY, seed=SEED, max_tokens=1)
    conv = eng._conversation
    assert conv is not None, "the prefill-end executor must be kept by the conversation"
    ex = conv.executor
    ex.observer = None
    rows: list[np.ndarray] = []
    for t in inputs:
        logits: Any = ex.forward((t,), phase="decode", last_only=True).logits
        rows.append(np.asarray(logits.detach().cpu().double().numpy(), dtype=np.float64)[0])
    return rows


def test_decide_rows_are_bit_identical_to_the_plain_decode_at_the_same_inputs(
        byte_tokenizer: ChatTokenizer, monkeypatch: pytest.MonkeyPatch) -> None:
    """投機の round の decide_round に渡る行 i の logits が、投機なしの decode の同じ入力の後の行 i と bit 一致する。

    SAMPLE で投機し、正解の草案を渡す。実測（E-F3d probe10）: sampling の受理は min(1, p/q) で決まり、正解の草案でも
    15 中 0 件しか受理されない（偽の草案と同じ）。よって、この test が覆うのは拒否の round の行の一致であり、全採用の round の
    一致ではない（全採用は GREEDY の test_speculative_engine.py が覆う）。入力は round 自身のもの（anchor は確定列の末尾、
    草案は decide に渡った列）を、投機なしの decode に 1 token ずつ流す。
    """
    truth = list(_generate(_engine(byte_tokenizer, spec=None, draft=None), "plain", sampling=GREEDY, seed=SEED,
                           max_tokens=6).generated)
    capture = _CaptureDecide(executor_mod.decide_round)
    monkeypatch.setattr(executor_mod, "decide_round", capture)
    spec = _generate(_engine(byte_tokenizer, spec=SpeculativeConfig(block=4), draft=_Truth(truth, "right")),
                     "spec", sampling=SAMPLE, seed=SEED, max_tokens=6)
    assert spec.speculative is not None and spec.speculative["verify_steps"] >= 1
    assert capture.calls, "decide_round must be called on the speculative path"
    first = capture.calls[0]
    drafts = first["drafts"]
    anchor = first["histories"][0][-1]
    block_inputs = [anchor, *drafts]
    plain = _plain_rows(byte_tokenizer, block_inputs)
    rows = first["rows"]
    assert rows.shape[0] == len(block_inputs)
    for i in range(rows.shape[0]):
        assert np.array_equal(rows[i], plain[i]), (i, float(np.max(np.abs(rows[i] - plain[i]))))
    # 設定は投機なしと同じ sampling（SAMPLE）。行 i の履歴は草案の先頭 i 個で終わる。
    assert first["policy"] == SAMPLE
    for i, history in enumerate(first["histories"]):
        if i > 0:
            assert history[len(history) - i:] == tuple(drafts[:i]), (i, history, drafts)
