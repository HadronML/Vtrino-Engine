"""1 request の routing 観測の流れ（lookup→P1s prefill→観測→D1H decode→完了時の記録）。CPU・toy 重み。"""

from __future__ import annotations

import numpy as np
import pytest

from vtrino_engine.errors import BlockError
from vtrino_engine.p2t import EXPERTS, LAYERS, causal_history, decode_pool, prefill_pool, toy_params
from vtrino_engine.p2t.request_flow import RequestFlow
from vtrino_engine.p2t.turn_store import TurnStore

BUDGET = LAYERS * 10 + 1200  # toy の予算（fixture と同じ）
PROMPT1 = (1, 2, 3, 4, 5, 6, 7, 8)
GEN1 = (50, 51, 99)  # 最後の 99 は EOS 相当（forward されない）


@pytest.fixture(scope="module")
def params():  # type: ignore[no-untyped-def]
    """toy の P1s・D1H 重み（式で生成）。"""
    return toy_params()


def _forward(flow: RequestFlow, n: int, rng: np.random.Generator, token_ids: tuple[int, ...] | None = None) -> None:
    """1 forward（全 48 層の logits を観測）。"""
    start = flow._cached_tokens + flow._prefill_seen
    positions = None if flow.prefill_done else tuple(range(start, start + n))
    flow.begin_forward(n, token_ids, token_positions=positions)
    for layer in range(LAYERS):
        flow.observe_layer(layer, rng.normal(size=(n, EXPERTS)))
    flow.end_forward()


def _first_turn(
    store: TurnStore,
    params,
    rng: np.random.Generator,
    prompt: tuple[int, ...] = PROMPT1,  # type: ignore[no-untyped-def]
    turn_id: str = "t0",
    cached: int = 0,
):
    """初回 turn を最後まで流して記録を登録する。"""
    flow = RequestFlow(turn_id, store, params, prompt=prompt, effort="xhigh", cached_tokens=cached, expects_past=False, budget=BUDGET)
    _forward(flow, len(prompt) - cached, rng)
    _forward(flow, 1, rng, (GEN1[0],))
    _forward(flow, 1, rng, (GEN1[1],))
    return flow, flow.complete(generated=GEN1)


def test_first_turn_commits_only_on_complete(params) -> None:  # type: ignore[no-untyped-def]
    """完了まで記録は登録されない。観測済み prefix・累積 mass と独立した decode 集約を登録する。"""
    store = TurnStore(max_records=4)
    rng = np.random.default_rng(1)
    flow = RequestFlow("t0", store, params, prompt=PROMPT1, effort="xhigh", cached_tokens=0, expects_past=False, budget=BUDGET)
    _forward(flow, len(PROMPT1), rng)
    assert len(store) == 0
    assert flow.has is False
    _forward(flow, 1, rng, (GEN1[0],))
    _forward(flow, 1, rng, (GEN1[1],))
    assert len(store) == 0
    record = flow.complete(generated=GEN1)
    assert len(store) == 1
    assert record.past_ids == ()
    assert record.turn.decode_tokens == 2  # decode の forward 数（生成数 − 1）
    assert record.turn.token_ids == GEN1  # EOS 付きの生成列（decode_tokens ≤ 長さ ≤ decode_tokens+1）
    np.testing.assert_array_equal(record.prefix, np.array(PROMPT1 + GEN1[:-1]))


def test_prefill_mass_sums_to_forwarded_tokens_and_pool_is_p1s_of_whole_prompt(params) -> None:  # type: ignore[no-untyped-def]
    """prefill の pool は prompt 全体の P1s。観測 mass は forward した token だけの和になる。"""
    store = TurnStore(max_records=4)
    rng = np.random.default_rng(2)
    flow = RequestFlow("t0", store, params, prompt=PROMPT1, effort="medium", cached_tokens=3, expects_past=False, budget=BUDGET)
    np.testing.assert_array_equal(flow.prefill_pool, prefill_pool(PROMPT1, "medium", params, budget=BUDGET))
    _forward(flow, len(PROMPT1) - 3, rng)
    np.testing.assert_allclose(flow.prefill_mass.sum(axis=1), len(PROMPT1) - 3, rtol=1e-9)
    assert flow.decode_pool is not None


def test_next_turn_matches_prefix_and_feeds_history_to_d1h(params) -> None:  # type: ignore[no-untyped-def]
    """次 turn の prompt が前の prefix で始まれば過去 turn を使い、D1H に history と has=True を渡す。"""
    store = TurnStore(max_records=4)
    rng = np.random.default_rng(4)
    _, record0 = _first_turn(store, params, rng)
    prompt2 = tuple(np.concatenate([record0.prefix, np.array([60, 61, 62])]).tolist())
    flow = RequestFlow(
        "t1", store, params, prompt=prompt2, effort="xhigh", cached_tokens=len(record0.prefix), expects_past=True, budget=BUDGET
    )
    assert flow.has is True
    assert flow.lookup.matched_turn_id == "t0"
    expected_history, expected_has = causal_history(1, (record0.turn,))
    assert expected_has
    _forward(flow, 3, rng)
    np.testing.assert_array_equal(
        flow.decode_pool,
        decode_pool(flow.prefill_mass, "xhigh", expected_history, True, params, budget=BUDGET),
    )
    assert store.missing_lookups == 0


def test_changed_prefix_is_a_missing_record_not_a_crash(params) -> None:  # type: ignore[no-untyped-def]
    """chat template の差などで先頭が一致しない prompt は has=False（履歴なし）として数える。"""
    store = TurnStore(max_records=4)
    rng = np.random.default_rng(5)
    _first_turn(store, params, rng)
    changed = (99,) + PROMPT1[1:] + GEN1
    flow = RequestFlow("t1", store, params, prompt=changed, effort="xhigh", cached_tokens=0, expects_past=True, budget=BUDGET)
    assert flow.has is False
    assert store.missing_lookups == 1


def test_broken_chain_propagates_to_later_turns_and_is_counted(params) -> None:  # type: ignore[no-untyped-def]
    """履歴が欠けた会話は、その後の turn も鎖が不完全のまま（部分的な履歴を作らない）。毎回欠落として数える。"""
    store = TurnStore(max_records=4)
    rng = np.random.default_rng(13)
    _, record0 = _first_turn(store, params, rng)
    store._records.pop(record0.turn_id)  # 退避の模擬（LRU から消えた）
    prompt2 = tuple(np.concatenate([record0.prefix, np.array([60, 61])]).tolist())
    flow2 = RequestFlow("t1", store, params, prompt=prompt2, effort="xhigh", cached_tokens=0, expects_past=True, budget=BUDGET)
    assert flow2.has is False
    _forward(flow2, len(prompt2), rng)
    _forward(flow2, 1, rng, (70,))
    _forward(flow2, 1, rng, (71,))
    flow2.complete(generated=(70, 71, 99))
    prompt3 = prompt2 + (70, 71, 99, 80)
    flow3 = RequestFlow("t2", store, params, prompt=prompt3, effort="xhigh", cached_tokens=0, expects_past=True, budget=BUDGET)
    assert flow3.has is False
    assert store.missing_lookups == 2


def test_expects_past_is_only_counted_when_expected(params) -> None:  # type: ignore[no-untyped-def]
    """過去 turn が無い初回（expects_past=False）は欠落ではない。"""
    store = TurnStore(max_records=4)
    RequestFlow("t0", store, params, prompt=PROMPT1, effort="low", cached_tokens=0, expects_past=False, budget=BUDGET)
    assert store.missing_lookups == 0


def test_cached_prefix_observes_only_forwarded_tokens(params) -> None:  # type: ignore[no-untyped-def]
    """cache があって記録が無い場合は、取得できた新 token だけの部分観測で続行する。"""
    store = TurnStore(max_records=4)
    rng = np.random.default_rng(6)
    flow = RequestFlow("t0", store, params, prompt=PROMPT1, effort="low", cached_tokens=5, expects_past=False, budget=BUDGET)
    with pytest.raises(BlockError):
        flow.begin_forward(4)  # 残りは 3 token なので超過は BLOCK
    _forward(flow, 3, rng)
    np.testing.assert_allclose(flow.prefill_mass.sum(axis=1), 3.0, rtol=1e-9)
    assert flow.decode_pool is not None


def test_prefill_chunks_accumulate_until_all_new_tokens_are_seen(params) -> None:  # type: ignore[no-untyped-def]
    """chunk 分割の prefill は、新しい token の合計が揃うまで prefill のまま。"""
    store = TurnStore(max_records=4)
    rng = np.random.default_rng(8)
    flow = RequestFlow("t0", store, params, prompt=PROMPT1, effort="low", cached_tokens=0, expects_past=False, budget=BUDGET)
    _forward(flow, 5, rng)
    assert flow.decode_pool is None
    _forward(flow, 3, rng)
    assert flow.decode_pool is not None
    np.testing.assert_allclose(flow.prefill_mass.sum(axis=1), len(PROMPT1), rtol=1e-9)


def test_bad_observation_blocks(params) -> None:  # type: ignore[no-untyped-def]
    """shape 違い・層の重複・層の欠落・非有限は BLOCK する。"""
    store = TurnStore(max_records=4)
    rng = np.random.default_rng(9)

    flow = RequestFlow("a", store, params, prompt=PROMPT1, effort="low", cached_tokens=0, expects_past=False, budget=BUDGET)
    flow.begin_forward(len(PROMPT1), token_positions=tuple(range(len(PROMPT1))))
    with pytest.raises(BlockError):
        flow.observe_layer(0, rng.normal(size=(len(PROMPT1), EXPERTS - 1)))

    flow.observe_layer(0, rng.normal(size=(len(PROMPT1), EXPERTS)))
    with pytest.raises(BlockError):
        flow.observe_layer(0, rng.normal(size=(len(PROMPT1), EXPERTS)))
    with pytest.raises(BlockError):
        flow.end_forward()  # 層が揃っていない

    flow2 = RequestFlow("b", store, params, prompt=PROMPT1, effort="low", cached_tokens=0, expects_past=False, budget=BUDGET)
    flow2.begin_forward(len(PROMPT1), token_positions=tuple(range(len(PROMPT1))))
    bad = rng.normal(size=(len(PROMPT1), EXPERTS))
    bad[0, 0] = np.inf
    with pytest.raises(BlockError):
        flow2.observe_layer(0, bad)


def test_decode_before_prefill_and_bad_decode_forward_block(params) -> None:  # type: ignore[no-untyped-def]
    """prefill が終わる前の decode、decode の token 指定漏れは BLOCK する。"""
    store = TurnStore(max_records=4)
    rng = np.random.default_rng(10)
    flow = RequestFlow("t0", store, params, prompt=PROMPT1, effort="low", cached_tokens=0, expects_past=False, budget=BUDGET)
    with pytest.raises(BlockError):
        flow.begin_forward(1, (5,))  # prefill 中に token 指定は不可
    _forward(flow, len(PROMPT1), rng)
    with pytest.raises(BlockError):
        flow.begin_forward(1)  # decode は token 指定必須
    with pytest.raises(BlockError):
        flow.begin_forward(2, (5, 6))  # decode は 1 token ずつ


def test_complete_blocks_when_forward_count_does_not_match_generated(params) -> None:  # type: ignore[no-untyped-def]
    """生成 token 数と decode の forward 数（生成数 − 1）が合わなければ BLOCK し、記録は登録しない。"""
    store = TurnStore(max_records=4)
    rng = np.random.default_rng(11)
    flow = RequestFlow("t0", store, params, prompt=PROMPT1, effort="low", cached_tokens=0, expects_past=False, budget=BUDGET)
    _forward(flow, len(PROMPT1), rng)
    _forward(flow, 1, rng, (GEN1[0],))
    with pytest.raises(BlockError):
        flow.complete(generated=GEN1)  # 本来は forward 2 回が必要
    assert len(store) == 0


def test_fail_never_commits(params) -> None:  # type: ignore[no-untyped-def]
    """失敗した request は記録を登録しない（COMPLETE の後だけ登録）。"""
    store = TurnStore(max_records=4)
    rng = np.random.default_rng(12)
    flow = RequestFlow("t0", store, params, prompt=PROMPT1, effort="low", cached_tokens=0, expects_past=False, budget=BUDGET)
    _forward(flow, len(PROMPT1), rng)
    flow.fail("テスト用の失敗")
    assert len(store) == 0


@pytest.mark.parametrize(
    ("kwargs"),
    [
        {"effort": "high"},
        {"cached_tokens": 8},  # 全 token cache は不可（少なくとも 1 token は forward）
        {"cached_tokens": -1},
        {"budget": 10},  # 層×K 未満の予算
    ],
)
def test_invalid_request_inputs_block(params, kwargs: dict[str, object]) -> None:  # type: ignore[no-untyped-def]
    """語彙外の effort・cache 範囲外・予算外は BLOCK する。"""
    args: dict[str, object] = {"effort": "low", "cached_tokens": 0, "budget": BUDGET}
    args.update(kwargs)
    with pytest.raises(BlockError):
        RequestFlow("t0", TurnStore(max_records=2), params, prompt=PROMPT1, expects_past=False, **args)  # type: ignore[arg-type]
