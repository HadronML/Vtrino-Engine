"""会話の過去 turn の記録ストア（prefix 照合・LRU・欠落時の has=False と件数化）。CPU のみ。"""

from __future__ import annotations

import logging

import numpy as np
import pytest

from vtrino_engine.errors import BlockError
from vtrino_engine.p2t import EXPERTS, LAYERS, HistoryTurn
from vtrino_engine.p2t.turn_store import TurnRecord, TurnStore, prefix_key, token_array


def _turn(index: int) -> HistoryTurn:
    """decode 9 token・層和9の完了 turn（index は会話内の時刻）。"""
    mass = np.full((LAYERS, EXPERTS), 9.0 / EXPERTS)
    return HistoryTurn(invocation_index=index, decode_tokens=9, token_ids=tuple(range(9)), mass=mass)


def _record(turn_id: str, index: int, prefix: tuple[int, ...], past_ids: tuple[str, ...] = ()) -> TurnRecord:
    """テスト用の完了記録。"""
    return TurnRecord(
        turn_id=turn_id,
        prefix=np.asarray(prefix, dtype=np.int64),
        past_ids=past_ids,
        turn=_turn(index),
        cumulative_mass=np.full((LAYERS, EXPERTS), len(prefix) / EXPERTS),
        cumulative_tokens=len(prefix),
        cumulative_observed_tokens=len(prefix),
    )


def test_prefix_key_is_stable_and_prefix_sensitive() -> None:
    """同じ token 列は同じ key、1 token でも違えば別 key。"""
    assert prefix_key(token_array([1, 2, 3])) == prefix_key(token_array([1, 2, 3]))
    assert prefix_key(token_array([1, 2, 3])) != prefix_key(token_array([1, 2, 4]))


@pytest.mark.parametrize("bad", [[], [1, -1], [1.5], [True], np.array([[1]])])
def test_token_array_rejects_bad_input(bad: object) -> None:
    """空・負・非 int・非1次元は BLOCK する。"""
    with pytest.raises(BlockError):
        token_array(bad)  # type: ignore[arg-type]


def test_lookup_returns_chain_of_matched_turns_in_order() -> None:
    """最長一致の記録から、その鎖（過去 turn 全部＋一致した turn）を時刻順に返す。"""
    store = TurnStore(max_records=8)
    store.commit(_record("t0", 0, (1, 2, 3)))
    store.commit(_record("t1", 1, (1, 2, 3, 4, 5), past_ids=("t0",)))
    result = store.lookup((1, 2, 3, 4, 5, 6), expects_past=True)
    assert result.found
    assert result.matched_turn_id == "t1"
    assert result.chain_ids == ("t0", "t1")
    assert [t.invocation_index for t in result.turns] == [0, 1]
    assert result.invocation_index == 2
    assert store.missing_lookups == 0


def test_lookup_requires_a_true_prefix() -> None:
    """先頭が違う prompt（chat template の差など）は一致しない。expects_past なら欠落として数える。"""
    store = TurnStore(max_records=8)
    store.commit(_record("t0", 0, (1, 2, 3)))
    result = store.lookup((9, 2, 3, 4), expects_past=True)
    assert not result.found
    assert result.turns == ()
    assert store.missing_lookups == 1


def test_lookup_without_any_record_counts_only_when_past_is_expected(caplog: pytest.LogCaptureFixture) -> None:
    """過去 turn が無い初回は欠落ではない。過去があるはずの request で記録が無ければ欠落として数えログに出す。"""
    store = TurnStore(max_records=4)
    first = store.lookup((1, 2), expects_past=False)
    assert not first.found and store.missing_lookups == 0
    with caplog.at_level(logging.WARNING, logger="vtrino_engine.p2t.turn_store"):
        second = store.lookup((1, 2), expects_past=True)
    assert not second.found
    assert store.missing_lookups == 1
    assert "missing" in caplog.text


def test_evicted_middle_turn_gives_has_false_and_is_counted(caplog: pytest.LogCaptureFixture) -> None:
    """鎖の一部が LRU で退避されたら BLOCK せず has=False（履歴なし）、件数化してログに出す。"""
    store = TurnStore(max_records=2)
    store.commit(_record("t0", 0, (1, 2, 3)))
    store.commit(_record("t1", 1, (1, 2, 3, 4), past_ids=("t0",)))
    store.commit(_record("x", 0, (7, 7)))  # 最も古い t0 が退避される
    assert store.evicted == 1
    with caplog.at_level(logging.WARNING, logger="vtrino_engine.p2t.turn_store"):
        result = store.lookup((1, 2, 3, 4, 5), expects_past=True)
    assert not result.found
    assert result.turns == ()
    assert result.chain_ids == ()
    assert result.matched_turn_id == "t1"
    assert store.missing_lookups == 1
    assert "t0" in caplog.text


def test_commit_rejects_duplicate_turn_id() -> None:
    """同じ turn の二重登録は拒否する（COMPLETE の二重出版を防ぐ）。"""
    store = TurnStore(max_records=4)
    store.commit(_record("t0", 0, (1,)))
    with pytest.raises(BlockError, match="duplicate registration"):
        store.commit(_record("t0", 0, (1,)))


def test_lookup_blocks_future_turn_in_chain() -> None:
    """当該 turn より後の時刻の turn を鎖に含むと BLOCK（未来情報の遮断）。"""
    store = TurnStore(max_records=8)
    store.commit(_record("t5", 5, (1, 2)))
    store.commit(_record("t6", 3, (1, 2, 3, 4), past_ids=("t5",)))
    with pytest.raises(BlockError, match="causal check"):
        store.lookup((1, 2, 3, 4, 7), expects_past=True)


def test_record_rejects_self_or_duplicate_past_ids() -> None:
    """過去 turn の ID に自身や重複を含む記録は作れない。"""
    with pytest.raises(BlockError):
        _record("t1", 1, (1,), past_ids=("t1",))
    with pytest.raises(BlockError):
        _record("t2", 2, (1,), past_ids=("t0", "t0"))


def test_max_records_must_be_positive() -> None:
    """LRU の上限件数は正の整数のみ。"""
    with pytest.raises(BlockError):
        TurnStore(max_records=0)
