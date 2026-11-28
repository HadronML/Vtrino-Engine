"""段aのEngine経路。terminalはliveでありfull checkpointを一度も捕捉しない。"""

from __future__ import annotations

import weakref
from typing import Any

import pytest

from tests.test_engine_multiturn import IM_END, NO_THINK, _engine
from vtrino_engine.backends.reference import ReferenceBackend
from vtrino_engine.chat.template import ChatTemplate, ChatTokenizer
from vtrino_engine.errors import BlockError


def _run(eng: Any, messages: list[dict[str, Any]], rid: str, *, limit: int = 5, stop: tuple[str, ...] = ()) -> Any:
    return eng.generate(messages, sampling=None, max_tokens=limit, stop=stop, request_id=rid, template_kwargs=NO_THINK)


def test_three_turn_live_splice_without_full_snapshots(byte_tokenizer: ChatTokenizer, monkeypatch: pytest.MonkeyPatch) -> None:
    """3turnのspliceでterminalの位置はforward済み入力だけ。旧境界は消費し、小状態を積まない。"""
    from tests.test_engine_multiturn import TEMPLATE

    eng = _engine(byte_tokenizer, ChatTemplate(TEMPLATE.read_text()), [[65, IM_END], [66, IM_END], [67, IM_END]])
    monkeypatch.setattr(ReferenceBackend, "snapshot", lambda *_: pytest.fail("conversation full snapshot"))
    messages: list[dict[str, Any]] = [{"role": "user", "content": "q"}]
    old_marks = []
    for i in range(3):
        result = _run(eng, messages, f"turn{i}")
        conv = eng._conversation
        assert conv is not None and conv.terminal.state is None and conv.draft_terminal is None
        assert conv.terminal.position == len(result.prompt_ids) + 1  # EOSは未forward
        assert len(conv.executor._conv_marks) == 2
        if i:
            assert result.cache.path == "splice"
            for mark in old_marks:
                with pytest.raises(BlockError):
                    conv.executor.restore_conversation(mark)
        old_marks = [conv.boundary, conv.terminal]
        messages += [{"role": "assistant", "content": result.content}, {"role": "user", "content": "r"}]


@pytest.mark.parametrize(("tokens", "limit", "stop"), [([IM_END], 5, ()), ([65, 66], 1, ()), ([65, 66], 5, ("A",))])
def test_terminal_position_uses_live_not_generated_length(byte_tokenizer: ChatTokenizer, tokens: list[int],
                                                        limit: int, stop: tuple[str, ...]) -> None:
    """即EOS・length・stop文字列では出力末尾が未forward。terminalは位置を捏造せずliveと照合。"""
    from tests.test_engine_multiturn import TEMPLATE

    eng = _engine(byte_tokenizer, ChatTemplate(TEMPLATE.read_text()), [tokens])
    result = _run(eng, [{"role": "user", "content": "q"}], "stop", limit=limit, stop=stop)
    conv = eng._conversation
    assert conv.terminal.position == conv.executor.position == len(result.prompt_ids)
    conv.executor.restore_conversation(conv.terminal)
    assert conv.terminal.state is None


def test_live_mutation_before_splice_blocks_and_discards(byte_tokenizer: ChatTokenizer) -> None:
    """会話外でliveを書き換えた後のspliceはコピーへ戻さずBLOCKし、会話を失効する。"""
    from tests.test_engine_multiturn import TEMPLATE

    eng = _engine(byte_tokenizer, ChatTemplate(TEMPLATE.read_text()), [[65, IM_END], [66, IM_END]])
    messages: list[dict[str, Any]] = [{"role": "user", "content": "q"}]
    result = _run(eng, messages, "first")
    conv = eng._conversation
    light = eng.backend.snapshot_light(conv.executor.state)
    eng.backend.restore_light(conv.executor.state, light)
    with pytest.raises(BlockError, match="terminal"):
        _run(eng, messages + [{"role": "assistant", "content": result.content}, {"role": "user", "content": "r"}], "next")
    assert eng._conversation is None and not conv.executor._conv_marks


def test_compact_tap_window_is_independent_and_bit_exact() -> None:
    """巨大prefill親storageを窓から切り離し、既存restore形式へbit一致で戻す。"""
    import torch

    from tests.test_dflash2_default import _adapter
    from vtrino_engine.backends.reference.draft_source import compact_snapshot, restore_compact, validate_compact

    source = _adapter()
    shape = source.shape
    large = {layer: torch.arange(4096 * shape.hidden).reshape(4096, shape.hidden).to(torch.bfloat16)
             for layer in shape.layer_ids}
    source.observe_skipped(7)
    source.observe_inputs(tuple({layer: value[i] for layer, value in large.items()} for i in range(3)))
    saved = compact_snapshot(source, 10, shape.layer_ids, shape.hidden)
    assert saved is not None
    for layer, compact in saved.layers.items():
        assert torch.equal(compact, large[layer][:3])
        assert compact.untyped_storage().data_ptr() != large[layer].untyped_storage().data_ptr()
        assert compact.untyped_storage().nbytes() == 3 * shape.hidden * 2
    validate_compact(source, saved, 10, shape.layer_ids, shape.hidden)
    source.reset()
    restore_compact(source, saved)
    assert source.observed == 10
    for i, row in enumerate(source.snapshot().tail):
        for layer in shape.layer_ids:
            assert torch.equal(row[layer], saved.layers[layer][i])
            assert row[layer].untyped_storage().data_ptr() != saved.layers[layer].untyped_storage().data_ptr()
    saved.layers.pop(shape.layer_ids[0])
    with pytest.raises(BlockError):
        validate_compact(source, saved, 10, shape.layer_ids, shape.hidden)


def test_terminal_tap_revision_detects_same_position_restore() -> None:
    """tapのobservedが同じでも外部restoreはterminal revisionが変わる。"""
    import torch

    from tests.test_dflash2_default import _adapter

    source, backend = _adapter(), ReferenceBackend()
    source.observe_inputs(({layer: torch.zeros(source.shape.hidden, dtype=torch.bfloat16) for layer in source.shape.layer_ids},))
    before = backend.draft_conversation_position(source)
    source.restore(source.snapshot())
    after = backend.draft_conversation_position(source)
    assert before[0] == after[0] == 1 and before != after


def test_cancel_discards_old_marks_and_small_storage(byte_tokenizer: ChatTokenizer) -> None:
    """前会話の境界復元後にcancelしても古い印を残さず、次requestはnew。"""
    from tests.test_engine_multiturn import TEMPLATE

    eng = _engine(byte_tokenizer, ChatTemplate(TEMPLATE.read_text()), [[65, IM_END], [66, IM_END]])
    first = [{"role": "user", "content": "q"}]
    _run(eng, first, "first")
    conv = eng._conversation
    mark = conv.boundary
    saved = weakref.ref(mark.state.small["gdn.0.S"])

    def cancel() -> None:
        raise RuntimeError("cancel injected")

    with pytest.raises(RuntimeError, match="cancel"):
        eng.generate(first + [{"role": "assistant", "content": "edited"}, {"role": "user", "content": "r"}],
                     sampling=None, max_tokens=3, stop=(), request_id="cancel", template_kwargs=NO_THINK, check=cancel)
    assert eng._conversation is None and not conv.executor._conv_marks
    del mark, conv
    assert saved() is None
