"""1 request の生成経路: template→P2T 文脈→prefill（KV 再利用）→decode→停止判定。48層・512 expert の toy 合成重み（CPU）。

toy の出力 token は意味を持たないため、decode は注入した chooser（既定は script）で決める。
chooser が返す token 列を実 executor が forward するので、P2T の観測と KV の寿命は本番と同じ経路を通る。
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from vtrino_engine.chat.template import ChatTemplate, ChatTokenizer
from vtrino_engine.engine import Engine, EngineConfig
from vtrino_engine.errors import BlockError

TEMPLATE = Path(__file__).parent / "fixtures" / "chat" / "chat_template.jinja"
EOS = 248044
IM_END = 248046


def _toy_config(**kw: Any) -> EngineConfig:
    kw.setdefault("speculative", None)  # 投機なし（既定は DFlash2 の明示 off の比較。E-F4）
    return EngineConfig(p2t_budget_slots=48 * 10 + 960, turn_store_max_records=8, max_total_tokens=4096, max_output_tokens=64, **kw)


@pytest.fixture(scope="module")
def tokenizer(byte_tokenizer: ChatTokenizer) -> ChatTokenizer:
    return byte_tokenizer


@pytest.fixture(scope="module")
def template() -> ChatTemplate:
    return ChatTemplate(TEMPLATE.read_text(encoding="utf-8"))


def _engine(tokenizer: ChatTokenizer, template: ChatTemplate, script: Callable[[int, tuple[int, ...]], int] | None = None) -> Engine:
    return Engine.toy(tokenizer=tokenizer, template=template, config=_toy_config(), chooser=script)


def _msgs(*pairs: tuple[str, str]) -> list[dict[str, Any]]:
    return [{"role": r, "content": c} for r, c in pairs]


def test_generate_stops_at_eos_and_reports_usage(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    script = {0: 65, 1: 66, 2: EOS}  # 'A' 'B' EOS
    eng = _engine(tokenizer, template, lambda i, _: script[i])
    out = eng.generate(_msgs(("user", "hi")), sampling=None, max_tokens=None, stop=(), request_id="r1")
    assert out.finish_reason == "stop"
    # 返す生成列は本文の token（EOS は含めない）。EOS は P2T の記録にだけ含める。
    assert out.generated == (65, 66)
    assert out.usage.prompt_tokens == len(out.prompt_ids)
    assert out.usage.completion_tokens == 2
    assert out.prompt_ids == tuple(tokenizer.encode(template.render(_msgs(("user", "hi")), tools=None,
                                                                     kwargs={"enable_thinking": True, "reasoning_effort": "xhigh"})))


def test_length_cap_finish_reason(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    eng = _engine(tokenizer, template, lambda i, _: 70)
    out = eng.generate(_msgs(("user", "x")), sampling=None, max_tokens=3, stop=(), request_id="r2")
    assert out.finish_reason == "length"
    assert len(out.generated) == 3


def test_stop_string_cuts_text_and_finishes(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    text = "ab###cd"
    ids = list(text.encode("utf-8"))
    eng = _engine(tokenizer, template, lambda i, _: ids[i] if i < len(ids) else EOS)
    # 思考なし（enable_thinking=False）では本文が content になる。思考ありだと </think> 前は reasoning になる。
    out = eng.generate(_msgs(("user", "x")), sampling=None, max_tokens=None, stop=("###",), request_id="r3",
                       template_kwargs={"enable_thinking": False})
    assert out.finish_reason == "stop"
    assert out.content == "ab"


def test_length_budget_is_checked_against_context(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    eng = _engine(tokenizer, template, lambda i, _: 70)
    with pytest.raises(BlockError):
        eng.generate(_msgs(("user", "x" * 5000)), sampling=None, max_tokens=None, stop=(), request_id="r4")


def test_second_turn_reuses_kv_prefix_and_forwards_only_the_new_span(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    """2 turn 目は1 turn 目の prompt の KV のうち、生成の見出し（境界 B）までを再利用し、残りを forward する（E-H16b）。

    生成ぶんは次 turn の template 描画と一致しないため再利用しない。再利用は B まで（見出しの直後）。
    検査: 次 turn の prompt は前の prompt の B までで始まり、B は見出しの位置（独立に算出した値）と一致する。
    """
    from vtrino_engine.engine import generation_boundary

    eng = _engine(tokenizer, template, lambda i, _: [65, EOS][min(i, 1)])
    first = eng.generate(_msgs(("user", "一問目")), sampling=None, max_tokens=None, stop=(), request_id="s1")
    assert first.cache.reused_tokens == 0
    turn2 = _msgs(("user", "一問目"), ("assistant", "A"), ("user", "二問目"))
    second = eng.generate(turn2, sampling=None, max_tokens=None, stop=(), request_id="s2")
    boundary = generation_boundary(tokenizer, template, _msgs(("user", "一問目")), None, {"enable_thinking": True, "reasoning_effort": "xhigh"},
                                   first.prompt_ids)
    assert boundary is not None and second.cache.reused_tokens == boundary
    assert second.prompt_ids[:boundary] == first.prompt_ids[:boundary]
    assert second.cache.forwarded_tokens == len(second.prompt_ids) - boundary
    assert second.cache.discarded is False


def test_mismatched_history_discards_kv_cache(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    """過去の会話が一致しなければ KV を捨てて全体を forward する（黙って前の状態を使わない）。"""
    eng = _engine(tokenizer, template, lambda i, _: [65, EOS][min(i, 1)])
    eng.generate(_msgs(("user", "一問目")), sampling=None, max_tokens=None, stop=(), request_id="u1")
    other = eng.generate(_msgs(("user", "別の会話")), sampling=None, max_tokens=None, stop=(), request_id="u2")
    assert other.cache.reused_tokens == 0
    assert other.cache.discarded is True


def test_cache_holds_only_the_last_conversation(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    """同時実行 1 なので KV は直前の会話 1 本分だけ（複数会話の KV を抱えない）。"""
    eng = _engine(tokenizer, template, lambda i, _: [65, EOS][min(i, 1)])
    for rid, text in (("c1", "a"), ("c2", "b"), ("c3", "c")):
        eng.generate(_msgs(("user", text)), sampling=None, max_tokens=None, stop=(), request_id=rid)
    assert eng.cache_conversations() == 1


def test_p2t_prefill_observes_only_the_forwarded_span(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    """P2T の prefill 観測は forward した区間だけを数える（再利用した prefix を二重に数えない）。

    cross-turn の routing 記録の照合は未実装（決定待ち: 記録 prefix を prompt にするか、TurnStore 契約の変更）。
    その場合の観測は has=False（履歴なし）として数えられ、件数だけを報告する。
    """
    eng = _engine(tokenizer, template, lambda i, _: [65, EOS][min(i, 1)])
    eng.generate(_msgs(("user", "一問目")), sampling=None, max_tokens=None, stop=(), request_id="q1")
    second = eng.generate(_msgs(("user", "一問目"), ("assistant", "A"), ("user", "二問目")), sampling=None, max_tokens=None, stop=(), request_id="q2")
    # 再利用は境界 B まで。P2T の観測は B までの保存値（境界）から始め、残りを forward した分だけ数え足す（E-H16b）。
    assert second.p2t.prefill_forward_tokens == len(second.prompt_ids) - second.cache.reused_tokens
    assert second.p2t.observation_source == "boundary"
    assert second.p2t.prefill_observed_tokens == len(second.prompt_ids)
    assert second.p2t.has is False
    assert second.p2t.matched_turn_id is None


def test_real_sampler_path_generates_and_is_seed_deterministic(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    """注入 chooser を使わず実 backend.sample で生成する（本番経路）。同じ seed なら同じ出力になる。

    以前は logits の [1,V] を sample へ直接渡して本番経路だけ失敗していた（chooser では検出できなかった）。
    """
    cfg = _toy_config()

    def make() -> Engine:
        return Engine.toy(tokenizer=tokenizer, template=template, config=cfg, chooser=None)

    first = make().generate(_msgs(("user", "hi")), sampling=None, max_tokens=4, stop=(), request_id="s1", seed=7,
                            template_kwargs={"enable_thinking": False})
    again = make().generate(_msgs(("user", "hi")), sampling=None, max_tokens=4, stop=(), request_id="s2", seed=7,
                            template_kwargs={"enable_thinking": False})
    assert len(first.generated) >= 1
    assert all(0 <= t < 248320 for t in first.generated)  # 語彙（配布と同じ 248,320）の範囲内
    assert first.generated == again.generated
