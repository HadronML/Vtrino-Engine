"""E-H16b: 会話の boundary を「生成の見出し `<|im_start|>assistant\\n` の直後」で取る（CPU・toy と実 tokenizer）。

07 型の会話（前 turn の prompt＋assistant の本文（思考なし）＋新しい user）は、前 turn の prompt 末尾 `<think>\\n` と
次の prompt の `<think>\\n\\n</think>\\n\\n` が 1 token 違うため、prompt 全体の一致を要る旧い照合では再利用できなかった。
boundary を見出しの直後に取れば、その位置までの token 列は一致し、prompt-prefix の KV 再利用が使える。

検査の対象:
- 境界の位置 B（実 tokenizer と同梱 template・思考あり/なし/tool 呼出し）。
- 07 型の再利用（kv_path・kv_reused_tokens = B）と receipt（boundary の種類）。
- 再利用時の P2T の観測が B までの保存値から始まり、不完全扱い（missing）にならない。
- 判定案 1（boundary へ戻した直後の状態が、取った時点と bit 一致。投機あり・なし）。
- 判定案 2（分岐の一致: 戻して続ける と 戻さず続ける の greedy が一致）。
- prefill の区切り（B で 2 つに分ける）と、drafter の観測を 2 回に分けても窓の中身が変わらないこと。
- B が見つからない時は prompt-end と receipt に出す（黙って変えない）。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from tests.test_dflash2_default import ALL_KEYS, FULL, GREEDY, _adapter, _drafter_parts, _toy_engine
from tests.test_h15_3b_conversation import LONG, _ex, _same, _step
from vtrino_engine.backends.base import Geometry
from vtrino_engine.backends.reference.synthetic import synthetic_model
from vtrino_engine.chat.template import ChatTemplate, ChatTokenizer
from vtrino_engine.engine import Engine, EngineConfig, _observe_prefill, _tap_window, generation_boundary, prefill_chunks_of
from vtrino_engine.model import Executor

REPO_TEMPLATE = Path(__file__).parents[1] / "src" / "vtrino_engine" / "chat" / "assets" / "chat_template.jinja"
FIXTURE_TEMPLATE = Path(__file__).parent / "fixtures" / "chat" / "chat_template.jinja"
_REAL_TOKENIZER_ENV = os.environ.get("VTRINO_REAL_TOKENIZER")
REAL_TOKENIZER = Path(_REAL_TOKENIZER_ENV) if _REAL_TOKENIZER_ENV else None
IM_END = 248046
THINK_END = 248069
THINK_KW = {"enable_thinking": True, "reasoning_effort": "xhigh"}
NO_THINK = {"enable_thinking": False}
HEADING = "<|im_start|>assistant\n"


def _ids(text: str) -> list[int]:
    return list(text.encode("utf-8"))


def _scripted(tokenizer: ChatTokenizer, template: ChatTemplate, turns: list[list[int]]) -> Engine:
    """turn ごとの token 列を順に返す chooser の toy Engine（P2T 全常駐・投機なし）。"""
    state = {"turn": -1}

    def choose(step: int, _history: tuple[int, ...]) -> int:
        if step == 0:
            state["turn"] += 1
        seq = turns[state["turn"]]
        return seq[min(step, len(seq) - 1)]

    cfg = EngineConfig(p2t_budget_slots=48 * 10 + 960, turn_store_max_records=8, max_total_tokens=8192,
                       max_output_tokens=64, speculative=None)
    return Engine.toy(tokenizer=tokenizer, template=template, config=cfg, chooser=choose)


def _thinking_first_turn(tokenizer: ChatTokenizer, template: ChatTemplate, msgs: list[dict[str, Any]]) -> tuple[Engine, Any]:
    """思考して本文「Zq」を出し、max_tokens=7 で止まる（EOS を生成しない＝ splice しない）1 turn 目。2 turn 目は「ok」。"""
    eng = _scripted(tokenizer, template, [[*_ids("xy"), THINK_END, *_ids("\n\nZq"), IM_END], [*_ids("ok"), IM_END]])
    first = eng.generate(msgs, sampling=None, max_tokens=7, stop=(), request_id="b1", template_kwargs=THINK_KW)
    assert first.finish_reason == "length" and first.content.strip() == "Zq"
    return eng, first


def _turn2(first_content: str, user: str = "二問目") -> list[dict[str, Any]]:
    return [{"role": "user", "content": "一問目"}, {"role": "assistant", "content": first_content},
            {"role": "user", "content": user}]


# ---- 1. 境界の位置（実 tokenizer と同梱 template） -----------------------------------------------


@pytest.mark.skipif(REAL_TOKENIZER is None or not REAL_TOKENIZER.is_file(),
                    reason="実 tokenizer（VTRINO_REAL_TOKENIZER）が未指定または無い環境では skip")
@pytest.mark.parametrize("case", ["thinking", "no-thinking", "tool-call"])
def test_real_tokenizer_boundary_is_after_the_generation_heading(case: str) -> None:
    """実 tokenizer と同梱 template で、B = render(gen=False)＋見出し 3 token（思考あり・なし・tool 呼出し）。次の prompt の先頭と一致する。"""
    assert REAL_TOKENIZER is not None
    tok = ChatTokenizer(REAL_TOKENIZER)
    tpl = ChatTemplate(REPO_TEMPLATE.read_text(encoding="utf-8"))
    kwargs = NO_THINK if case == "no-thinking" else THINK_KW
    tools = None
    msgs1: list[dict[str, Any]] = [{"role": "user", "content": "一問目"}]
    if case == "tool-call":
        tools = [{"type": "function", "function": {"name": "get", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}}]
        msgs2: list[dict[str, Any]] = [*msgs1, {"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": "get", "arguments": {"q": "abc"}}}]},
            {"role": "tool", "content": "結果", "tool_call_id": "call_0"}, {"role": "user", "content": "二問目"}]
    else:
        msgs2 = [*msgs1, {"role": "assistant", "content": "本文"}, {"role": "user", "content": "二問目"}]
    prompt1 = list(tok.encode(tpl.render(msgs1, tools, kwargs)))
    b1 = generation_boundary(tok, tpl, msgs1, tools, kwargs, tuple(prompt1))
    assert b1 == len(tok.encode(tpl.render(msgs1, tools, kwargs, add_generation_prompt=False))) + 3
    prompt2 = list(tok.encode(tpl.render(msgs2, tools, kwargs)))
    assert prompt2[:b1] == prompt1[:b1], "07 型の次の prompt は境界までの token 列が一致する"
    heading_rest = len(tok.encode("<think>\n" if kwargs.get("enable_thinking", True) else "<think>\n\n</think>\n\n"))
    assert generation_boundary(tok, tpl, msgs2, tools, kwargs, tuple(prompt2)) == len(prompt2) - heading_rest


def test_boundary_is_none_when_the_prompt_does_not_end_with_the_heading(byte_tokenizer: ChatTokenizer) -> None:
    """template の描画と token 列がずれる（見出しで終わらない）時は None。呼出し側は prompt-end と receipt に出す。"""
    tpl = ChatTemplate(FIXTURE_TEMPLATE.read_text(encoding="utf-8"))
    msgs: list[dict[str, Any]] = [{"role": "user", "content": "q"}]
    assert generation_boundary(byte_tokenizer, tpl, msgs, None, THINK_KW, tuple(_ids("abc"))) is None


# ---- 2. 07 型の再利用と receipt、P2T の保存値 ---------------------------------------------------


def test_07_type_turn_reuses_the_kv_up_to_the_generation_heading(byte_tokenizer: ChatTokenizer) -> None:
    """07 型（前 turn＋assistant 本文（思考なし）＋新しい user）: prompt-prefix・再利用は B（見出しの直後）。"""
    tpl = ChatTemplate(FIXTURE_TEMPLATE.read_text(encoding="utf-8"))
    msgs: list[dict[str, Any]] = [{"role": "user", "content": "一問目"}]
    eng, first = _thinking_first_turn(byte_tokenizer, tpl, msgs)
    b1 = len(byte_tokenizer.encode(tpl.render(msgs, None, THINK_KW, add_generation_prompt=False))) + len(byte_tokenizer.encode(HEADING))
    assert first.cache.boundary == "generation-heading" and first.cache.boundary_position == b1
    assert len(first.prompt_ids) - b1 == 2  # 見出しの後は `<think>\n` の 2 token

    second = eng.generate(_turn2(first.content), sampling=None, max_tokens=None, stop=(), request_id="b2", template_kwargs=THINK_KW)
    assert second.cache.path == "prompt-prefix"
    assert second.cache.reused_tokens == b1
    assert second.prompt_ids[:b1] == first.prompt_ids[:b1]


def test_reused_turn_p2t_observation_starts_from_the_saved_boundary(byte_tokenizer: ChatTokenizer,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    """再利用時の P2T の観測は B までの保存値から始まり、不完全扱い（missing）にならない。"""
    tpl = ChatTemplate(FIXTURE_TEMPLATE.read_text(encoding="utf-8"))
    msgs: list[dict[str, Any]] = [{"role": "user", "content": "一問目"}]
    eng, first = _thinking_first_turn(byte_tokenizer, tpl, msgs)
    saved = eng._conversation.boundary_p2t  # type: ignore[union-attr]
    assert saved is not None and saved.position == first.cache.boundary_position
    seen: list[np.ndarray] = []
    orig = Engine._begin_p2t

    def spy(self: Engine, *args: Any, **kwargs: Any) -> Any:
        p = orig(self, *args, **kwargs)
        seen.append(p.flow.prefill_mass.copy())  # 新しい forward の前の累積
        return p

    monkeypatch.setattr(Engine, "_begin_p2t", spy)
    second = eng.generate(_turn2(first.content), sampling=None, max_tokens=2, stop=(), request_id="b3", template_kwargs=THINK_KW)
    assert second.cache.path == "prompt-prefix"
    assert np.array_equal(seen[-1], saved.mass), "最初の観測は boundary の保存値から始まる"
    assert second.p2t.observation_source == "boundary"
    assert second.p2t.prefill_observed_tokens == len(second.prompt_ids), "保存値＋新しい区間で prompt 全体を観測済み"
    assert eng.store.missing_lookups == 0 and eng.store.incomplete_prefill_lookups == 0


def test_prefill_is_split_at_the_generation_heading(byte_tokenizer: ChatTokenizer) -> None:
    """prefill の forward は B で 2 つに分かれる（receipt の prefill_chunks に B の区切りが出る）。"""
    tpl = ChatTemplate(FIXTURE_TEMPLATE.read_text(encoding="utf-8"))
    msgs: list[dict[str, Any]] = [{"role": "user", "content": "一問目"}]
    _, first = _thinking_first_turn(byte_tokenizer, tpl, msgs)
    b1 = first.cache.boundary_position
    assert first.p2t.prefill_chunks == ((0, b1), (b1, len(first.prompt_ids)))


def test_splitting_the_prefill_grid_at_the_cut() -> None:
    """区切り cut は区間の内側でだけ格子に足す。区間の外・端と一致する cut は変えない。"""
    assert prefill_chunks_of(0, 0, 10, 4, cut=6) == [(0, 4), (4, 6), (6, 8), (8, 10)]
    assert prefill_chunks_of(0, 0, 10, 4, cut=12) == [(0, 4), (4, 8), (8, 10)]
    assert prefill_chunks_of(0, 0, 10, 4, cut=0) == [(0, 4), (4, 8), (8, 10)]


# ---- 3. 判定案 1: 復元の厳密さ（取った時点と bit 一致） -----------------------------------------


def test_restore_at_the_boundary_is_bit_identical_to_the_moment_it_was_taken(byte_tokenizer: ChatTokenizer,
                                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    """判定案 1（投機なし）: boundary へ戻した直後の KV・GDN・PLE・indexer・pool・位置・観測数が、取った時点の完全 snapshot と bit 一致。"""
    tpl = ChatTemplate(FIXTURE_TEMPLATE.read_text(encoding="utf-8"))
    taken: list[tuple[object, Any]] = []
    restored: list[tuple[object, Any]] = []
    orig_snap = Executor.snapshot_conversation
    orig_restore = Executor.restore_conversation

    def snap(self: Executor, *, terminal: bool = False) -> Any:
        mark = orig_snap(self, terminal=terminal)
        if not terminal:
            taken.append((mark, self.snapshot()))
        return mark

    def restore(self: Executor, mark: object) -> None:
        orig_restore(self, mark)
        restored.append((mark, self.snapshot()))

    monkeypatch.setattr(Executor, "snapshot_conversation", snap)
    monkeypatch.setattr(Executor, "restore_conversation", restore)
    msgs: list[dict[str, Any]] = [{"role": "user", "content": "一問目"}]
    eng, first = _thinking_first_turn(byte_tokenizer, tpl, msgs)
    eng.generate(_turn2(first.content), sampling=None, max_tokens=2, stop=(), request_id="b4", template_kwargs=THINK_KW)
    b1 = first.cache.boundary_position
    mark, want = next((m, s) for m, s in taken if s.position == b1)
    got = next(s for m, s in restored if m is mark)
    assert got.position == want.position == b1
    assert got.observed == want.observed
    assert _same(got.state.data, want.state.data)
    assert _same(got.pool, want.pool)
    assert _same(got.dynamic, want.dynamic)


def test_drafter_taps_restore_bit_identical_at_the_boundary(byte_tokenizer: ChatTokenizer, monkeypatch: pytest.MonkeyPatch) -> None:
    """判定案 1（投機あり）: drafter の tap 窓（observed・行）が、取った時点と bit 一致して戻る。"""
    eng = _toy_engine(byte_tokenizer, _adapter(), block=4)
    saved: list[tuple[int, Any]] = []
    orig_draft = Engine._draft_snapshot

    def draft_snap(self: Engine, boundary: Any) -> Any:
        out = orig_draft(self, boundary)
        saved.append((boundary.position, self.draft_source.snapshot()))
        return out

    monkeypatch.setattr(Engine, "_draft_snapshot", draft_snap)
    msgs: list[dict[str, Any]] = [{"role": "user", "content": "一問目"}]
    first = eng.generate(msgs, sampling=GREEDY, max_tokens=3, stop=(), request_id="d1", template_kwargs=NO_THINK)
    assert first.cache.boundary == "generation-heading"
    pos, want = saved[-1]
    assert pos == first.cache.boundary_position
    prepared: list[Any] = []
    orig_prepare = Engine._prepare

    def prepare(self: Engine, prompt: Any, **kwargs: Any) -> Any:
        out = orig_prepare(self, prompt, **kwargs)
        prepared.append(self.draft_source.snapshot())
        return out

    monkeypatch.setattr(Engine, "_prepare", prepare)
    eng.generate(_turn2(first.content), sampling=GREEDY, max_tokens=2, stop=(), request_id="d2", template_kwargs=NO_THINK)
    got = prepared[-1]
    assert got.observed == want.observed == pos
    assert _same(list(got.tail), list(want.tail))


# ---- 4. 判定案 2: 分岐の一致（戻して続ける＝戻さず続ける） -----------------------------------------


def test_branch_restored_at_the_boundary_matches_continuing_without_restore() -> None:
    """判定案 2（executor）: 同じ pool・同じ区切りで、boundary へ戻して turn 2 の残りを prefill した greedy と、戻さず続けた greedy が一致する。"""
    cfg = Geometry.toy()
    model = synthetic_model(cfg)
    p1 = (3, 7, 1, 9, 4, 2, 5, 8)
    b1 = 5
    p2 = (*p1[:b1], 6, 1, 2, 9, 11, 3, 4)
    b2 = len(p2) - 2
    steps = 12

    def greedy(ex: Executor, logits: Any) -> list[int]:
        out = []
        for _ in range(steps):
            t = int(torch.argmax(logits[0]))
            out.append(t)
            logits = _step(ex, (t,))
        return out

    # 戻す branch: turn 1 を B まで → 印 → turn 1 の残りと dirty な decode → 戻す → turn 2 の残り。
    ex = _ex(model, cfg)
    ex.forward(p1[:b1], phase="prefill")
    mark = ex.snapshot_conversation()
    ex.forward(p1[b1:], phase="prefill", last_only=True)
    for t in LONG:
        _step(ex, (t,))
    ex.restore_conversation(mark)
    ex.forward(p2[b1:b2], phase="prefill")
    logits = ex.forward(p2[b2:], phase="prefill", last_only=True).logits
    restored = greedy(ex, logits)

    # 戻さない branch: 同じ区切りで turn 2 の残りを続けて prefill。
    ex2 = _ex(model, cfg)
    ex2.forward(p1[:b1], phase="prefill")
    ex2.forward(p2[b1:b2], phase="prefill")
    logits2 = ex2.forward(p2[b2:], phase="prefill", last_only=True).logits
    continued = greedy(ex2, logits2)
    assert restored == continued


# ---- 5. drafter の観測を区切っても窓の中身は変わらない -----------------------------------------


def test_split_drafter_observation_equals_one_observation() -> None:
    """prefill の tap を B で 2 回に分けて観測しても、1 回で観測した時と drafter の観測数・窓の行が bit 一致する。"""
    shape, _weights, _embed, _lm = _drafter_parts()
    window = shape.window
    rows = [{layer: torch.full((shape.hidden,), float(i * 100 + layer), dtype=torch.float32) for layer in shape.layer_ids}
            for i in range(window + 5)]
    total = len(rows)
    cut = window // 2 + 1
    whole = _adapter()
    _observe_prefill(whole, _tap_window(rows, window=window), total)
    split = _adapter()
    _observe_prefill(split, _tap_window(rows[:cut], window=window), cut)
    _observe_prefill(split, _tap_window(rows[cut:], window=window), total - cut)
    a, b = whole.snapshot(), split.snapshot()
    assert a.observed == b.observed == total
    assert _same(list(a.tail), list(b.tail))


# ---- 6. engine 全体の分岐の一致と prompt-end の fallback ------------------------------------------


@pytest.mark.parametrize("spec", [False, True])
def test_reused_turn_tokens_match_a_turn_with_no_reuse(byte_tokenizer: ChatTokenizer, spec: bool) -> None:
    """engine 全体（全常駐）: 07 型の再利用 turn の生成列が、同じ prompt を再利用なしで流した turn と一致する（投機あり・なし）。"""
    if spec:
        reuse = _toy_engine(byte_tokenizer, _adapter(), block=4)
        fresh = _toy_engine(byte_tokenizer, _adapter(), block=4)
    else:
        cfg = EngineConfig(p2t_budget_slots=FULL, speculative=None, turn_store_max_records=8, max_total_tokens=8192,
                           max_output_tokens=64)
        tpl = ChatTemplate(FIXTURE_TEMPLATE.read_text(encoding="utf-8"))
        reuse = Engine.toy(tokenizer=byte_tokenizer, template=tpl, config=cfg)
        fresh = Engine.toy(tokenizer=byte_tokenizer, template=tpl, config=cfg)
        reuse.residency.fill(ALL_KEYS)
        fresh.residency.fill(ALL_KEYS)
    first = reuse.generate([{"role": "user", "content": "一問目"}], sampling=GREEDY, max_tokens=3, stop=(), request_id="t1",
                           template_kwargs=NO_THINK)
    second = reuse.generate(_turn2(first.content), sampling=GREEDY, max_tokens=6, stop=(), request_id="t2",
                            template_kwargs=NO_THINK)
    assert second.cache.path == "prompt-prefix" and second.cache.reused_tokens > 0
    no_reuse = fresh.generate(_turn2(first.content), sampling=GREEDY, max_tokens=6, stop=(), request_id="t2",
                              template_kwargs=NO_THINK)
    assert no_reuse.cache.path == "new"
    assert second.generated == no_reuse.generated


def test_when_the_boundary_is_not_found_the_receipt_says_prompt_end(byte_tokenizer: ChatTokenizer,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    """B が見つからない時は prompt-end と receipt に出す（黙って別の位置にしない）。従来の全体一致の照合になる。"""
    import vtrino_engine.engine as engine_mod

    monkeypatch.setattr(engine_mod, "generation_boundary", lambda *args, **kwargs: None)
    tpl = ChatTemplate(FIXTURE_TEMPLATE.read_text(encoding="utf-8"))
    msgs: list[dict[str, Any]] = [{"role": "user", "content": "一問目"}]
    _eng, first = _thinking_first_turn(byte_tokenizer, tpl, msgs)
    assert first.cache.boundary == "prompt-end" and first.cache.boundary_position == len(first.prompt_ids)


# ---- 親の追加（H16b レビュー）: 思考ありの splice の turn でも境界を取る ---------------------------


def test_thinking_splice_turn_also_takes_the_generation_heading_boundary(byte_tokenizer: ChatTokenizer) -> None:
    """思考ありの splice（生成の token 列＝思考込みで続く）の turn でも、B を prompt の末尾の見出しから決めて区切る。

    splice の prompt は描画（思考を消した過去 turn）と token 列が違うので、描画の長さから B を出すと見つからない。
    B は prompt の末尾（見出し＋生成の見出しの残り）から決める（実 prompt の token 列だけで決まる）。
    """
    tpl = ChatTemplate(FIXTURE_TEMPLATE.read_text(encoding="utf-8"))
    eng = _scripted(byte_tokenizer, tpl, [[*_ids("xy"), THINK_END, *_ids("\n\nZq"), IM_END], [*_ids("ok"), IM_END]])
    msgs: list[dict[str, Any]] = [{"role": "user", "content": "一問目"}]
    first = eng.generate(msgs, sampling=None, max_tokens=32, stop=(), request_id="s1", template_kwargs=THINK_KW)
    assert first.finish_reason == "stop"
    second = eng.generate(_turn2(first.content), sampling=None, max_tokens=8, stop=(), request_id="s2", template_kwargs=THINK_KW)
    assert second.cache.path == "splice"
    assert second.cache.boundary == "generation-heading"
    rest = len(byte_tokenizer.encode("<think>\n"))
    assert second.cache.boundary_position == len(second.prompt_ids) - rest
    heading = byte_tokenizer.encode(HEADING)
    pos = second.cache.boundary_position
    assert tuple(second.prompt_ids[pos - len(heading):pos]) == tuple(heading)
