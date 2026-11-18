"""複数 turn: 直前の発話が engine の生成と完全一致する時だけ、生成 token 列をそのまま次 turn の prompt に使う（決定 2026-11-11「C」）。

一致時は KV を生成の終わりまで再利用し、P2T の記録 prefix（prompt＋生成）とも一致して前 turn を引く。
不一致（本文・reasoning・tool 引数の変更、preserve_thinking=false、template 設定の違い）は template の再描画を使う。
toy 合成重み（48 層・512 expert）と byte tokenizer。decode は注入 chooser で決める。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from vtrino_engine.chat.template import ChatTemplate, ChatTokenizer
from vtrino_engine.engine import Engine, EngineConfig

TEMPLATE = Path(__file__).parent / "fixtures" / "chat" / "chat_template.jinja"
IM_END = 248046
THINK_END = 248069
TOOL_CALL = 248058
TOOL_CALL_END = 248059
NO_THINK = {"enable_thinking": False}


@pytest.fixture(scope="module")
def tokenizer(byte_tokenizer: ChatTokenizer) -> ChatTokenizer:
    return byte_tokenizer


@pytest.fixture(scope="module")
def template() -> ChatTemplate:
    return ChatTemplate(TEMPLATE.read_text(encoding="utf-8"))


def _engine(tokenizer: ChatTokenizer, template: ChatTemplate, turns: list[list[int]]) -> Engine:
    """turn ごとの token 列を順に返す chooser。各 turn の step 0 で次の列へ進む。"""
    state = {"turn": -1}

    def choose(step: int, _history: tuple[int, ...]) -> int:
        if step == 0:
            state["turn"] += 1
        seq = turns[state["turn"]]
        return seq[min(step, len(seq) - 1)]

    cfg = EngineConfig(p2t_budget_slots=48 * 10 + 960, turn_store_max_records=8, max_total_tokens=8192, max_output_tokens=64, speculative=None)
    return Engine.toy(tokenizer=tokenizer, template=template, config=cfg, chooser=choose)


def _ids(text: str) -> list[int]:
    return list(text.encode("utf-8"))


def _turn2(first: list[dict[str, Any]], assistant: dict[str, Any], user: str = "二問目") -> list[dict[str, Any]]:
    return [*first, assistant, {"role": "user", "content": user}]


def test_exact_echo_splices_generated_tokens_and_reuses_kv_to_the_end(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    eng = _engine(tokenizer, template, [[*_ids("AB"), IM_END], [*_ids("C"), IM_END]])
    msgs = [{"role": "user", "content": "一問目"}]
    first = eng.generate(msgs, sampling=None, max_tokens=None, stop=(), request_id="t1", template_kwargs=NO_THINK)
    assert first.content == "AB" and first.finish_reason == "stop"
    second = eng.generate(_turn2(msgs, {"role": "assistant", "content": "AB"}), sampling=None, max_tokens=None, stop=(),
                          request_id="t2", template_kwargs=NO_THINK)
    head = first.prompt_ids + first.generated
    assert second.cache.path == "splice"
    assert second.prompt_ids[: len(head) + 1] == (*head, IM_END)
    assert second.cache.reused_tokens == len(head)
    assert second.cache.forwarded_tokens == len(second.prompt_ids) - len(head)
    # template で描画した全体の末尾（新しい user turn 以降）と、つないだ prompt の末尾が一致する。
    rendered = tokenizer.encode(template.render(_turn2(msgs, {"role": "assistant", "content": "AB"}), None, NO_THINK))
    tail = second.prompt_ids[len(head) + 1 :]
    assert rendered[len(rendered) - len(tail) :] == tail
    # P2T は前 turn の記録（prefix = prompt＋生成）を引く。
    assert second.p2t.has is True and second.p2t.matched_turn_id == "t1"


def test_reasoning_may_be_omitted_but_not_changed(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    """直前の turn に限り、client が reasoning_content を返さなくても splice する（決定 2026-11-11「後者」）。

    本文・tool_calls・template 設定が一致すれば、生成時の token 列（思考込み）を使う。別の reasoning を返せば不一致。
    """
    turn1 = [*_ids("xy"), THINK_END, *_ids("\n\nZ"), IM_END]
    msgs = [{"role": "user", "content": "考えて"}]
    for echo_reasoning, expect_splice in ((None, True), ("", True), ("same", True), ("別の思考", False)):
        eng = _engine(tokenizer, template, [turn1, [*_ids("ok"), IM_END]])
        first = eng.generate(msgs, sampling=None, max_tokens=None, stop=(), request_id="r1")
        assert first.reasoning and first.content
        echo: dict[str, Any] = {"role": "assistant", "content": first.content}
        if echo_reasoning == "same":
            echo["reasoning_content"] = first.reasoning
        elif echo_reasoning is not None:
            echo["reasoning_content"] = echo_reasoning
        second = eng.generate(_turn2(msgs, echo), sampling=None, max_tokens=None, stop=(), request_id="r2")
        assert (second.cache.path == "splice") is expect_splice, echo_reasoning
        assert (second.p2t.matched_turn_id == "r1") is expect_splice


@pytest.mark.parametrize("change", ["content", "kwargs", "preserve_false"])
def test_mismatch_uses_rendered_prompt(tokenizer: ChatTokenizer, template: ChatTemplate, change: str) -> None:
    eng = _engine(tokenizer, template, [[*_ids("AB"), IM_END], [*_ids("C"), IM_END]])
    msgs = [{"role": "user", "content": "一問目"}]
    eng.generate(msgs, sampling=None, max_tokens=None, stop=(), request_id="m1", template_kwargs=NO_THINK)
    # 先頭から違う本文（"AB" で始まる本文なら、描画した prompt も記録 prefix で始まり P2T が引けるのは正しい）
    assistant = {"role": "assistant", "content": "XY" if change == "content" else "AB"}
    kwargs: dict[str, Any] = dict(NO_THINK)
    if change == "kwargs":
        kwargs = {"enable_thinking": True, "reasoning_effort": "low"}
    if change == "preserve_false":
        kwargs["preserve_thinking"] = False
    second = eng.generate(_turn2(msgs, assistant), sampling=None, max_tokens=None, stop=(), request_id="m2", template_kwargs=kwargs)
    assert second.cache.path != "splice"
    assert second.prompt_ids == tokenizer.encode(template.render(_turn2(msgs, assistant), None, kwargs))
    assert second.p2t.has is False


def test_tool_call_echo_splices(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    tools = [{"type": "function", "function": {"name": "get", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}}]
    call = [TOOL_CALL, *_ids("\n<function=get>\n<parameter=q>\nabc\n</parameter>\n</function>\n"), TOOL_CALL_END]
    eng = _engine(tokenizer, template, [[*call, IM_END], [*_ids("done"), IM_END]])
    msgs = [{"role": "user", "content": "調べて"}]
    first = eng.generate(msgs, sampling=None, max_tokens=None, stop=(), request_id="k1", tools=tools, template_kwargs=NO_THINK)
    assert first.finish_reason == "tool_calls" and first.calls[0].name == "get"
    args = json.loads(first.calls[0].arguments)
    assistant = {"role": "assistant", "content": first.content,
                 "tool_calls": [{"type": "function", "function": {"name": "get", "arguments": args}}]}
    turn2 = [*msgs, assistant, {"role": "tool", "content": "結果", "tool_call_id": "call_0"}]
    second = eng.generate(turn2, sampling=None, max_tokens=None, stop=(), request_id="k2", tools=tools, template_kwargs=NO_THINK)
    assert second.cache.path == "splice" and second.p2t.matched_turn_id == "k1"
    changed = [*msgs, {**assistant, "tool_calls": [{"type": "function", "function": {"name": "get", "arguments": {"q": "x"}}}]},
               turn2[-1]]
    eng = _engine(tokenizer, template, [[*call, IM_END], [*_ids("done"), IM_END]])
    eng.generate(msgs, sampling=None, max_tokens=None, stop=(), request_id="k3", tools=tools, template_kwargs=NO_THINK)
    third = eng.generate(changed, sampling=None, max_tokens=None, stop=(), request_id="k4", tools=tools, template_kwargs=NO_THINK)
    assert third.cache.path != "splice"


def test_three_turns_chain_splices_each_time(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    eng = _engine(tokenizer, template, [[*_ids("A"), IM_END], [*_ids("B"), IM_END], [*_ids("C"), IM_END]])
    msgs: list[dict[str, Any]] = [{"role": "user", "content": "1"}]
    out = eng.generate(msgs, sampling=None, max_tokens=None, stop=(), request_id="c1", template_kwargs=NO_THINK)
    for i, rid in ((2, "c2"), (3, "c3")):
        msgs = [*msgs, {"role": "assistant", "content": out.content}, {"role": "user", "content": str(i)}]
        prev = out
        out = eng.generate(msgs, sampling=None, max_tokens=None, stop=(), request_id=rid, template_kwargs=NO_THINK)
        assert out.cache.path == "splice"
        assert out.cache.reused_tokens == len(prev.prompt_ids) + len(prev.generated)
        assert out.p2t.matched_turn_id == prev.request_id


def _pool_of(rows: Any) -> tuple[tuple[int, ...], ...]:
    import numpy as np

    return tuple(tuple(int(e) for e in np.flatnonzero(row)) for row in rows)


@pytest.mark.parametrize("path", ["splice", "prompt-prefix", "new"])
def test_each_turn_uses_its_own_p2t_pools(tokenizer: ChatTokenizer, template: ChatTemplate, path: str) -> None:
    """どの経路でも、新しい区間はこの turn の P1s pool、decode は RequestFlow の D1 pool で計算する（決定 #100）。

    以前は KV 再利用の経路で前 turn の decode pool のまま prefill し、decode pool も1回目のまま固定だった。
    実行器の pool も RequestFlow の pool（履歴・effort を使う）ではなく別に作った pool だった。
    """
    from vtrino_engine.p2t import prefill_pool, toy_params

    eng = _engine(tokenizer, template, [[*_ids("AB"), IM_END], [*_ids("C"), IM_END]])
    msgs = [{"role": "user", "content": "一問目"}]
    eng.generate(msgs, sampling=None, max_tokens=None, stop=(), request_id="p1", template_kwargs=NO_THINK)
    content = {"splice": "AB", "prompt-prefix": "XY", "new": "AB"}[path]
    turn2 = _turn2(msgs, {"role": "assistant", "content": content})
    if path == "new":
        turn2 = [{"role": "user", "content": "別の会話"}]
    second = eng.generate(turn2, sampling=None, max_tokens=None, stop=(), request_id="p2", template_kwargs=NO_THINK)
    assert second.cache.path == path
    # P1s の入力: 一致した前 turn の記録があれば新しい区間の token だけ、無ければ prompt 全体（決定 2026-11-16）。
    if second.p2t.p1s_source == "segment":
        assert second.p2t.p1s_input_tokens < len(second.prompt_ids)
        p1s_input = second.prompt_ids[len(second.prompt_ids) - second.p2t.p1s_input_tokens :]
    else:
        p1s_input = second.prompt_ids
    expected = _pool_of(prefill_pool(p1s_input, "non-thinking", toy_params(), budget=eng.config.p2t_budget_slots))
    assert second.p2t.prefill_pool == expected
    assert second.p2t.decode_pool is not None and second.p2t.decode_pool == second.p2t.flow_decode_pool


def test_effort_from_request_reaches_p2t(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    """P2T の effort は request の reasoning_effort（思考なしは non-thinking）。以前は常に xhigh だった。"""
    from vtrino_engine.p2t import prefill_pool, toy_params

    eng = _engine(tokenizer, template, [[*_ids("A"), IM_END]])
    kwargs = {"enable_thinking": True, "reasoning_effort": "low"}
    out = eng.generate([{"role": "user", "content": "q"}], sampling=None, max_tokens=None, stop=(), request_id="e1", template_kwargs=kwargs)
    assert out.p2t.prefill_pool == _pool_of(prefill_pool(out.prompt_ids, "low", toy_params(), budget=eng.config.p2t_budget_slots))


def _segments_expected(tokenizer: ChatTokenizer, template: ChatTemplate, messages: list[dict[str, Any]],
                       kwargs: dict[str, Any]) -> list[int]:
    """turn の境界: 各過去 assistant の直前までを生成プロンプト付きで描画した prompt（自前会話の prompt）の長さ。"""
    return [len(tokenizer.encode(template.render(messages[:i], None, kwargs))) for i, m in enumerate(messages) if m["role"] == "assistant"]


@pytest.mark.parametrize("method", ["b", "c"])
def test_history_without_cache_uses_the_chosen_pool_method(tokenizer: ChatTokenizer, template: ChatTemplate, method: str) -> None:
    """KV が無い会話（別モデルからの引継ぎ）の prefill の pool（決定 2026-11-11、既定 c）。

    b: 会話全体を P1s（prompt 全体）の1 pool。c: turn の境界で区切り、区間 i はそこまでの prompt の P1s pool。
    """
    from vtrino_engine.p2t import prefill_pool, toy_params

    eng = _engine(tokenizer, template, [[*_ids("Z"), IM_END]])
    history = [{"role": "user", "content": "一"}, {"role": "assistant", "content": "甲"},
               {"role": "user", "content": "二"}, {"role": "assistant", "content": "乙"}, {"role": "user", "content": "三"}]
    out = eng.generate(history, sampling=None, max_tokens=None, stop=(), request_id="h1", template_kwargs=NO_THINK,
                       history_pool=method)
    assert out.cache.path == "new"
    budget = eng.config.p2t_budget_slots
    ends = _segments_expected(tokenizer, template, history, NO_THINK)
    assert len(ends) == 2 and out.prompt_ids[: ends[1]] == tuple(tokenizer.encode(template.render(history[:3], None, NO_THINK)))
    if method == "b":
        bounds = [(0, len(out.prompt_ids))]
    else:
        bounds = [(0, ends[0]), (ends[0], ends[1]), (ends[1], len(out.prompt_ids))]
    assert [(s.start, s.end) for s in out.p2t.segments] == bounds
    for seg in out.p2t.segments:
        assert seg.pool == _pool_of(prefill_pool(out.prompt_ids[: seg.end], "non-thinking", toy_params(), budget=budget))
    # 最後の区間の pool は RequestFlow の prefill pool（prompt 全体の P1s）と同じ。
    assert out.p2t.segments[-1].pool == out.p2t.prefill_pool


def test_default_history_pool_is_c_and_unknown_is_rejected(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    from vtrino_engine.engine import EngineConfig
    from vtrino_engine.errors import BlockError

    assert EngineConfig().history_pool == "c"
    with pytest.raises(BlockError):
        EngineConfig(history_pool="z")
    eng = _engine(tokenizer, template, [[*_ids("Z"), IM_END]])
    with pytest.raises(BlockError):
        eng.generate([{"role": "user", "content": "x"}], sampling=None, max_tokens=None, stop=(), request_id="h9", history_pool="z")


def test_history_pool_a_reproduces_the_native_conversation(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    """方式 a: KV の無い会話でも、過去 turn を自前会話と同じ手順でたどり、最後の turn の KV・P2T・pool を自前会話と一致させる。"""
    native = _engine(tokenizer, template, [[*_ids("A"), IM_END], [*_ids("B"), IM_END], [*_ids("C"), IM_END]])
    msgs: list[dict[str, Any]] = [{"role": "user", "content": "1"}]
    out = native.generate(msgs, sampling=None, max_tokens=None, stop=(), request_id="n1", template_kwargs=NO_THINK)
    for i in (2, 3):
        msgs = [*msgs, {"role": "assistant", "content": out.content}, {"role": "user", "content": str(i)}]
        out = native.generate(msgs, sampling=None, max_tokens=None, stop=(), request_id=f"n{i}", template_kwargs=NO_THINK)
    assert out.cache.path == "splice"

    replay = _engine(tokenizer, template, [[*_ids("C"), IM_END]])
    got = replay.generate(msgs, sampling=None, max_tokens=None, stop=(), request_id="r3", template_kwargs=NO_THINK, history_pool="a")
    assert got.prompt_ids == out.prompt_ids
    assert got.p2t.has is True and got.p2t.matched_turn_id is not None
    assert got.p2t.prefill_pool == out.p2t.prefill_pool
    assert got.p2t.decode_pool == out.p2t.decode_pool
    assert got.generated == out.generated
    # 新しい区間は最後の過去応答の後から（自前会話の splice と同じ位置）。
    assert got.p2t.segments[-1].start == out.cache.reused_tokens


def test_history_pool_a_blocks_when_history_cannot_match_the_native_prompt(tokenizer: ChatTokenizer, template: ChatTemplate) -> None:
    """自前会話の prompt を再現できない履歴（preserve_thinking=false で過去の思考を描かない等）は、黙って b/c に代えず BLOCK。"""
    from vtrino_engine.errors import BlockError

    eng = _engine(tokenizer, template, [[*_ids("Z"), IM_END]])
    msgs = [{"role": "user", "content": "1"}, {"role": "assistant", "content": "A", "reasoning_content": "r"},
            {"role": "user", "content": "2"}]
    with pytest.raises(BlockError, match="history_pool a"):
        eng.generate(msgs, sampling=None, max_tokens=None, stop=(), request_id="x1", history_pool="a",
                     template_kwargs={"enable_thinking": True, "reasoning_effort": "xhigh", "preserve_thinking": False})
