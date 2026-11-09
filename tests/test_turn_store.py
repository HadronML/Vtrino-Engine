"""会話の過去 turn の記録ストア（LRU・欠落 BLOCK・因果の検査）。CPU のみ。"""
from __future__ import annotations

import numpy as np
import pytest

from vtrino_vllm.errors import BlockError
from vtrino_vllm.p2t import EXPERTS, LAYERS, HistoryTurn
from vtrino_vllm.turn_store import TurnRecord, TurnStore, conversation_key


def _turn(index: int) -> HistoryTurn:
    """decode 9 token・層和9の完了 turn（index は会話内の時刻）。"""
    mass = np.full((LAYERS, EXPERTS), 9.0 / EXPERTS)
    return HistoryTurn(invocation_index=index, decode_tokens=9, token_ids=tuple(range(9)), mass=mass)


def test_conversation_key_is_stable_and_prefix_sensitive() -> None:
    """同じ prefix は同じ key、prefix が違えば別 key。空・負の token は拒否する。"""
    assert conversation_key((1, 2, 3)) == conversation_key((1, 2, 3))
    assert conversation_key((1, 2, 3)) != conversation_key((1, 2, 4))
    with pytest.raises(BlockError):
        conversation_key(())
    with pytest.raises(BlockError):
        conversation_key((1, -1))


def test_history_for_returns_only_recorded_past_turns_in_order() -> None:
    """必要な過去 turn が全て揃えば、その turn だけを返す。"""
    store = TurnStore(max_conversations=4)
    key = conversation_key((1, 2, 3))
    store.commit(key, TurnRecord("t0", _turn(0)))
    store.commit(key, TurnRecord("t1", _turn(1)))
    turns = store.history_for(key, current_invocation_index=2, required_ids=("t0", "t1"))
    assert [t.invocation_index for t in turns] == [0, 1]


def test_history_for_blocks_when_a_past_turn_is_missing() -> None:
    """過去 turn が1件でも欠ければ BLOCK（黙って first turn 扱いにしない）。"""
    store = TurnStore(max_conversations=4)
    key = conversation_key((1, 2, 3))
    store.commit(key, TurnRecord("t0", _turn(0)))
    with pytest.raises(BlockError, match="欠落"):
        store.history_for(key, current_invocation_index=2, required_ids=("t0", "t1"))


def test_history_for_blocks_unknown_conversation() -> None:
    """記録の無い会話の過去 turn を要求したら BLOCK する。"""
    store = TurnStore(max_conversations=4)
    with pytest.raises(BlockError):
        store.history_for(conversation_key((9,)), current_invocation_index=1, required_ids=("t0",))


def test_lru_evicts_least_recently_used_conversation_and_blocks_after() -> None:
    """上限を超えたら最も古い会話を退避し、退避後の参照は BLOCK になる（黙って消さない）。"""
    store = TurnStore(max_conversations=2)
    a, b, c = (conversation_key((i,)) for i in (1, 2, 3))
    store.commit(a, TurnRecord("a0", _turn(0)))
    store.commit(b, TurnRecord("b0", _turn(0)))
    store.history_for(a, current_invocation_index=1, required_ids=("a0",))  # a を最近使った扱いにする
    store.commit(c, TurnRecord("c0", _turn(0)))  # b が退避される
    assert len(store) == 2
    with pytest.raises(BlockError):
        store.history_for(b, current_invocation_index=1, required_ids=("b0",))
    store.history_for(a, current_invocation_index=1, required_ids=("a0",))


def test_commit_rejects_duplicate_turn_id() -> None:
    """同じ turn の二重登録は拒否する（COMPLETE の二重出版を防ぐ）。"""
    store = TurnStore(max_conversations=4)
    key = conversation_key((1,))
    store.commit(key, TurnRecord("t0", _turn(0)))
    with pytest.raises(BlockError, match="二重"):
        store.commit(key, TurnRecord("t0", _turn(0)))


def test_history_for_rejects_future_turn() -> None:
    """当該 turn 以後の記録を過去として使おうとすると BLOCK（未来情報の遮断）。"""
    store = TurnStore(max_conversations=4)
    key = conversation_key((1,))
    store.commit(key, TurnRecord("t5", _turn(5)))
    with pytest.raises(BlockError, match="因果"):
        store.history_for(key, current_invocation_index=3, required_ids=("t5",))


def test_max_conversations_must_be_positive() -> None:
    """LRU の上限は正の整数のみ。"""
    with pytest.raises(BlockError):
        TurnStore(max_conversations=0)
