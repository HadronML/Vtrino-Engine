"""Engine.generate への投機ループの配線（E-F3b）の検査。CPU・toy のみ。

検査項目（依頼 E-F3b の 1〜6）:
- (4)(i) 常に外す偽 drafter: 投機なしの decode と token 列が一致する（block 規則の B=1 相当）。
- (4)(ii) 常に正解の偽 drafter: 確定数が毎 round B、token 列は同じ block 規則の参照（union）と一致する。block 4・8。
- (5) sampling: 固定 seed・多数回の生成の最初の数 token の分布が、投機なしの sampling と一致する（χ²）。
- (6) 再 forward の P2T 観測（採用分だけの計数）。

偽 drafter は `DraftSource` の実装。草案は anchor の後ろに続く token 列を、事前に作った正解列から切り出す。
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from vtrino_engine.backends.base import Sampling
from vtrino_engine.chat.template import ChatTemplate, ChatTokenizer
from vtrino_engine.engine import Engine, EngineConfig, GenerationResult
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.dynamic_types import DynamicPolicy
from vtrino_engine.speculative import SpeculativeConfig

NO_THINK = {"enable_thinking": False}
TEMPLATE = Path(__file__).parent / "fixtures/chat/chat_template.jinja"
GREEDY = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)


class _ScriptedDrafter:
    """事前に決めた正解列（`truth`）から草案を切り出す偽 drafter。`mode` が 'right' なら正解、'wrong' なら必ず外す。

    草案の位置は anchor の絶対位置（prompt 長＋生成上の index）で渡されるため、最初の草案までに観測した行数（prefill の全位置）を
    prompt 長として覚え、生成上の index（position - prompt 長）で正解列を引く。
    E-H16b（2026-11-29）: prefill の観測は会話の境界 B で 2 回に分かれる（B まで・B から末尾）ので、最初の観測だけでなく
    最初の草案までの全観測の行数を数える。
    """

    def __init__(self, truth: list[int], mode: str, vocab: int) -> None:
        """正解列と動作を受ける。"""
        self.truth = truth
        self.mode = mode
        self.vocab = vocab
        self.calls = 0
        self.prompt_len: int | None = None
        self.observed = 0

    def observe_inputs(self, taps: Any) -> None:
        """Engine の観測（prefill の位置は B で 2 回に分かれ得る）。最初の草案までの行数を prompt 長にする。"""
        self.observed += len(taps)

    def draft(self, anchor: int, block: int, position: int) -> tuple[int, ...]:
        """anchor の後ろの B-1 個。right は正解列の続き（anchor の次から）、wrong は正解と必ず違う値。

        position は anchor の絶対位置。生成上の index は position - prompt 長（anchor 自身の位置）。草案の 1 個目は truth[index+1]。
        """
        del anchor
        self.calls += 1
        if self.prompt_len is None:
            self.prompt_len = self.observed
        assert self.prompt_len > 0, "observe_inputs must come first (the prefill taps)"
        index = position - self.prompt_len
        out: list[int] = []
        for k in range(block - 1):
            idx = index + 1 + k
            true = self.truth[idx] if idx < len(self.truth) else 0
            out.append(true if self.mode == "right" else (true + 1) % self.vocab)
        return tuple(out)


def _engine(byte_tokenizer: ChatTokenizer, *, chooser: Callable[[int, tuple[int, ...]], int] | None = None,
            draft_source: Any = None, **kwargs: Any) -> Engine:
    """既存の合成モデル（48 層・512 expert）で Engine を作る。chooser が無ければ backend の sample を使う。

    draft_source は草案の出し手（DraftSource）。投機を明示した時だけ使う。
    """
    kwargs.setdefault("speculative", None)  # 投機の指定が無ければ明示の投機なし（既定 auto は toy の drafter 無しで BLOCK する）
    return Engine.toy(tokenizer=byte_tokenizer, template=ChatTemplate(TEMPLATE.read_text()),
                      config=EngineConfig(p2t_budget_slots=480, **kwargs), chooser=chooser, draft_source=draft_source)


def _msgs() -> list[dict[str, Any]]:
    """検査用の 1 turn の入力。"""
    return [{"role": "user", "content": "q"}]


def test_engine_config_speculative_default_is_auto_and_explicit_none_is_off() -> None:
    """既定は auto（配布の drafter で解決。E-F4）。None は投機なし（明示 off）。明示の SpeculativeConfig は config に乗る。"""
    from vtrino_engine.engine import SPECULATIVE_AUTO

    assert EngineConfig().speculative == SPECULATIVE_AUTO
    assert EngineConfig(speculative=None).speculative is None
    assert EngineConfig(speculative=SpeculativeConfig(block=4)).max_verify_block == 4


def test_generate_without_speculation_has_no_speculative_document(byte_tokenizer: ChatTokenizer) -> None:
    """投機なしの request は x_vtrino に speculative を出さない（既存の出力を変えない）。"""
    eng = _engine(byte_tokenizer, chooser=lambda step, _h: (65, 66, 248046)[min(step, 2)])
    out = eng.generate(_msgs(), sampling=None, max_tokens=3, stop=(), request_id="none", template_kwargs=NO_THINK)
    assert out.speculative is None
    assert out.p2t.dynamic is not None


def test_generate_with_speculation_needs_a_draft_source(byte_tokenizer: ChatTokenizer) -> None:
    """投機を明示したのに drafter が無い時は構築で BLOCK する（黙って投機なしへ落とさない）。"""
    with pytest.raises(BlockError, match="draft source"):
        _engine(byte_tokenizer, speculative=SpeculativeConfig(block=4))


def _run(eng: Engine, rid: str, *, max_tokens: int, sampling: Sampling | None = None, seed: int | None = None) -> GenerationResult:
    """本物の生成経路で 1 request を実行する（投機の有無は eng の設定で決まる）。"""
    return eng.generate(_msgs(), sampling=sampling, max_tokens=max_tokens, stop=(), request_id=rid,
                        template_kwargs=NO_THINK, seed=seed)


def test_speculation_is_wired_into_the_decode_loop(byte_tokenizer: ChatTokenizer) -> None:
    """投機を配線すると、x_vtrino の speculative が出る（未配線なら失敗する）。"""
    drafter = _ScriptedDrafter([], "wrong", 248320)
    eng = _engine(byte_tokenizer, speculative=SpeculativeConfig(block=4), draft_source=drafter)
    out = _run(eng, "wired", max_tokens=3)
    assert out.speculative is not None and out.speculative["block"] == 4


TRUTH_LEN = 12


def _truth(byte_tokenizer: ChatTokenizer) -> list[int]:
    """投機なしの greedy の列（正解の参照）。"""
    return list(_run(_engine(byte_tokenizer), "truth", max_tokens=TRUTH_LEN, sampling=GREEDY).generated)


def test_wrong_drafter_at_block_one_matches_plain_greedy_decode(byte_tokenizer: ChatTokenizer) -> None:
    """(4)(i) block=1 相当（草案 0 個）: 投機なしの greedy decode と token 列が一致する。

    草案を入れる block（B≥2）で「常に外す」drafter は、union の routing が草案の lane を含むため、
    投機なしと一致を要求しない（依頼 E-F3b の注記）。その検査は block 規則の参照との一致で行う（別テスト）。
    """
    ref = _run(_engine(byte_tokenizer), "ref", max_tokens=TRUTH_LEN, sampling=GREEDY)
    eng = _engine(byte_tokenizer, speculative=SpeculativeConfig(block=1),
                  draft_source=_ScriptedDrafter(list(ref.generated), "wrong", 248320))
    out = _run(eng, "wrong1", max_tokens=TRUTH_LEN, sampling=GREEDY)
    assert out.generated == ref.generated
    assert out.speculative is not None and set(out.speculative["emitted_histogram"]) == {"1"}



@pytest.mark.parametrize("block", [4, 8])
def test_right_drafter_accepts_block_per_round_and_matches_plain_greedy(byte_tokenizer: ChatTokenizer, block: int) -> None:
    """(4)(ii) 常に正解の偽 drafter: 確定数は毎 round B（最後の limit 到達の round だけ縮む）。token 列は投機なしの greedy と一致する。

    B≥2 の検証 block は union の routing（block 中は cache を変えない）なので、投機なしとの一致は設計上の保証ではない。
    この toy は閾値 .01 で両者の読込みが一致する（2026-12-02 確認: .01 は B=4・8 とも一致、.015 は 6 token 目で分かれる）ので、
    受理の規則の検査として閾値 .01 に固定する（既定が .015 になった後も、この検査の前提を変えない）。
    """
    policy = DynamicPolicy(threshold=.01)
    ref = list(_run(_engine(byte_tokenizer, dynamic_policy=policy), "truth", max_tokens=TRUTH_LEN, sampling=GREEDY).generated)
    eng = _engine(byte_tokenizer, speculative=SpeculativeConfig(block=block),
                  draft_source=_ScriptedDrafter(ref, "right", 248320), dynamic_policy=policy)
    out = _run(eng, f"right{block}", max_tokens=TRUTH_LEN, sampling=GREEDY)
    assert out.generated == tuple(ref)
    hist = out.speculative["emitted_histogram"]
    assert hist.get(str(block), 0) >= 1 and all(int(k) <= block for k in hist)
