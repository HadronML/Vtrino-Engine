"""E-H11: P2T v2 の expert 選択「メモリにある中から top-10」（refill、既定）の検査。CPU・toy・fixture のみ。

規則（1 層・1 token）:
- 読込みの決定（閾値・16/2 の上限・救済）は従来どおり。
- 使える集合 A = cache ∪ 読込み（検証 block は union / causal の見え方のまま）。A の中から router の logit 上位 10 個を
  選び直し（同点は ID 昇順）、その 10 個の logit の softmax を重みにする（legacy と同じ式）。|A| < 10 は残りの lane を
  重み 0・ID は A の最小 ID で埋める。
- `drop`（元の top-10 の使えない lane を捨てて再正規化）は明示指定でだけ選べる（比較用）。drop の出力は変更前（HEAD
  e62d86c）と bit 一致する（`fixtures/p2t/drop_regression_h11.json`、変更前の src で生成）。

一致の基準:
- 学習側 V1-Flash の `route_threshold`（refill）の fixture（`fixtures/p2t/threshold_route_refill_v1.json`）と、torch の参照は
  ids・weights・加算数・used が bit 一致、捨てた mass は FP32 の同じ演算で bit 一致。numpy（MLX 経路）は ids と判定が完全一致、
  重みは numpy と torch の exp の差（FP32 の 1 ulp 級）を許して rtol 1e-6・atol 1e-7。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from vtrino_engine.backends.mlx import dynamic_route as np_route
from vtrino_engine.backends.reference.dynamic_block_route import block_route as t_block
from vtrino_engine.backends.reference.dynamic_route import dynamic_route as t_route
from vtrino_engine.backends.reference.dynamic_route import refill_select
from vtrino_engine.backends.reference.dynamic_runtime import DynamicRouting as TorchRouting
from vtrino_engine.errors import BlockError
from vtrino_engine.p2t import LAYERS
from vtrino_engine.routed.dynamic import DynamicResident
from vtrino_engine.routed.dynamic_types import DynamicPolicy

EXPERTS = 512
TOP = 10
FIXTURES = Path(__file__).parent / "fixtures" / "p2t"
REFILL = json.loads((FIXTURES / "threshold_route_refill_v1.json").read_text(encoding="utf-8"))
DROP = json.loads((FIXTURES / "drop_regression_h11.json").read_text(encoding="utf-8"))
RESERVE = (16 + LAYERS) * 8


def _legacy(raw: np.ndarray, available: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """legacy の式（常駐外の logit を −∞ にしてから top-10 の softmax）の独立な実装（float64、検査用）。

    戻りは token ごとの (ID 昇順に並べた使う expert, その重み)。|A| < 10 は使える分だけ。
    """
    ids_out: list[np.ndarray] = []
    w_out: list[np.ndarray] = []
    for j in range(raw.shape[0]):
        cand = [e for e in range(EXPERTS) if available[j, e]]
        cand.sort(key=lambda e: (-float(raw[j, e]), e))
        top = cand[:TOP]
        logits = np.asarray([float(raw[j, e]) for e in top], dtype=np.float64)
        w = np.exp(logits - logits.max())
        w /= w.sum()
        order = np.argsort(top)
        ids_out.append(np.asarray(top, dtype=np.int64)[order])
        w_out.append(w[order])
    return ids_out, w_out


def _used(ids: np.ndarray, weights: np.ndarray) -> list[dict[int, float]]:
    """token ごとの {expert: 重み}（重み > 0 の lane だけ。filler は除く）。"""
    out = []
    for j in range(ids.shape[0]):
        out.append({int(e): float(w) for e, w in zip(ids[j], weights[j], strict=True) if w > 0})
    return out


def _check_legacy(ids: Any, weights: Any, raw: np.ndarray, available: np.ndarray) -> None:
    """refill の出力が legacy の式と同じ（使う集合が完全一致、重みは FP32 の誤差内）で、filler は A の最小 ID・重み 0。"""
    ids_a = np.asarray(ids.cpu().numpy() if hasattr(ids, "cpu") else ids)
    w_a = np.asarray(weights.cpu().numpy() if hasattr(weights, "cpu") else weights, dtype=np.float64)
    want_ids, want_w = _legacy(raw, available)
    got = _used(ids_a, w_a)
    for j in range(raw.shape[0]):
        assert sorted(got[j]) == [int(e) for e in want_ids[j]], f"token {j}"
        np.testing.assert_allclose([got[j][int(e)] for e in want_ids[j]], want_w[j], rtol=2e-6, atol=1e-7)
        lo = int(np.flatnonzero(available[j])[0])
        for e, w in zip(ids_a[j], w_a[j], strict=True):
            assert available[j, int(e)], f"token {j} uses expert {e} outside the available set"
            if w == 0:
                assert int(e) == lo
        assert len(got[j]) == min(TOP, int(available[j].sum()))


# --- 方針（policy）-----------------------------------------------------------------------------


def test_policy_default_is_refill_and_drop_is_explicit_and_unknown_blocks() -> None:
    assert DynamicPolicy().selection == "refill"
    assert DynamicPolicy(selection="drop").selection == "drop"
    for bad in ("other", "", "REFILL", None, 1):
        with pytest.raises(BlockError, match="selection"):
            DynamicPolicy(selection=bad)  # type: ignore[arg-type]


def test_engine_config_default_policy_is_refill() -> None:
    from vtrino_engine.engine import EngineConfig

    assert EngineConfig().dynamic_policy.selection == "refill"


# --- 学習側 V1-Flash route_threshold（refill）との一致 --------------------------------------------


def _fixture_inputs(case: dict[str, Any]) -> tuple[np.ndarray, tuple[int, ...], tuple[int, ...], DynamicPolicy]:
    raw = np.asarray(case["raw"], dtype=np.float32)
    resident = tuple(i for i, v in enumerate(case["allowed"][0]) if v)
    assert all(row == case["allowed"][0] for row in case["allowed"])
    policy = DynamicPolicy(threshold=case["threshold"], token_cap=case["token_cap"], layer_cap=case["layer_cap"])
    return raw, resident, tuple(case["used_in"]), policy


@pytest.mark.parametrize("case", REFILL["cases"], ids=lambda c: f"seed{c['seed']}-t{c['tokens']}")
def test_reference_decode_matches_learning_refill_bitwise(case: dict[str, Any]) -> None:
    """torch の参照の decode（既定 refill）は V1-Flash の route_threshold（refill）と ids・重み・加算・used が bit 一致する。"""
    raw, resident, used, policy = _fixture_inputs(case)
    assert policy.selection == "refill"
    out = t_route(torch.from_numpy(raw), resident, used, policy, phase="decode")
    assert torch.equal(out.ids, torch.tensor(case["ids"], dtype=torch.int64))
    assert torch.equal(out.weights, torch.tensor(case["weights"], dtype=torch.float32))
    assert list(out.added) == case["added"] and list(out.used_out) == case["used_out"]
    assert list(out.dropped) == [float(np.float32(v)) for v in case["dropped"]]
    assert not any(case["empty"])


@pytest.mark.parametrize("case", REFILL["cases"], ids=lambda c: f"seed{c['seed']}-t{c['tokens']}")
def test_numpy_decode_matches_learning_refill(case: dict[str, Any]) -> None:
    """MLX 経路（numpy）の decode は ids・判定が完全一致、重みと捨てた mass は FP32 の exp の差の許容内で一致する。"""
    raw, resident, used, policy = _fixture_inputs(case)
    out = np_route.dynamic_route(raw, resident, used, policy, phase="decode")
    assert out.ids.dtype == np.int64 and out.weights.dtype == np.float32
    assert np.array_equal(out.ids, np.asarray(case["ids"], dtype=np.int64))
    np.testing.assert_allclose(out.weights, np.asarray(case["weights"], dtype=np.float32), rtol=1e-6, atol=1e-7)
    assert list(out.added) == case["added"] and list(out.used_out) == case["used_out"]
    np.testing.assert_allclose(np.asarray(out.dropped), np.asarray(case["dropped"]), rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("case", REFILL["cases"], ids=lambda c: f"seed{c['seed']}-t{c['tokens']}")
def test_block_of_one_token_matches_learning_refill(case: dict[str, Any]) -> None:
    """検証 block（B=1）の routing も、学習側 refill と同じ ids・重みになる（torch は bit、numpy は許容内）。"""
    raw, resident, used, policy = _fixture_inputs(case)
    for j in range(raw.shape[0]):
        row = raw[j:j + 1]
        tb = t_block(torch.from_numpy(row), resident, (used[j],), policy, semantics="union", count_forced_in_used=True)
        assert torch.equal(tb.ids, torch.tensor(case["ids"][j:j + 1], dtype=torch.int64))
        assert torch.equal(tb.weights, torch.tensor(case["weights"][j:j + 1], dtype=torch.float32))
        nb = np_route.block_route(row, resident, (used[j],), policy, semantics="causal", count_forced_in_used=True)
        assert np.array_equal(nb.ids, np.asarray(case["ids"][j:j + 1], dtype=np.int64))
        np.testing.assert_allclose(nb.weights, np.asarray(case["weights"][j:j + 1], dtype=np.float32), rtol=1e-6, atol=1e-7)


# --- drop（明示）は変更前と bit 一致 ------------------------------------------------------------


def _drop_policy(case: dict[str, Any]) -> DynamicPolicy:
    return DynamicPolicy(threshold=case["threshold"], token_cap=case["token_cap"], layer_cap=case["layer_cap"],
                         prefill_cap=case["prefill_cap"], selection="drop")


def _assert_same(out: Any, want: dict[str, Any]) -> None:
    """変更前の出力と全項目が bit 一致する（重みは FP32 の値で比べる）。"""
    ids = np.asarray(out.ids.cpu().numpy() if hasattr(out.ids, "cpu") else out.ids)
    weights = np.asarray(out.weights.cpu().numpy() if hasattr(out.weights, "cpu") else out.weights)
    assert ids.tolist() == want["ids"]
    assert np.array_equal(weights, np.asarray(want["weights"], dtype=np.float32))
    for key in ("added", "dropped", "forced", "hits", "misses", "loads", "kept", "used_out"):
        assert list(getattr(out, key)) == want[key], key
    if "token_loads" in want:
        assert [list(t) for t in out.token_loads] == want["token_loads"]
        assert [list(k) for k in out.keep] == want["keep"]
        assert list(out.retention) == want["retention"]
        assert [list(t) for t in out.lanes] == want["lanes"]


@pytest.mark.parametrize("case", DROP["cases"], ids=lambda c: f"seed{c['seed']}")
def test_drop_is_bit_identical_to_the_previous_routing(case: dict[str, Any]) -> None:
    """drop を明示すると、torch・numpy の decode・prefill・検証 block（union/causal・救済の数え方 2 通り）が変更前と bit 一致する。"""
    policy = _drop_policy(case)
    raw = np.asarray(case["raw"], dtype=np.float32)
    resident, used = tuple(case["resident"]), tuple(case["used"])
    n = raw.shape[0]
    t = torch.from_numpy(raw)
    _assert_same(t_route(t, resident, used, policy, phase="decode"), case["torch_decode"])
    _assert_same(t_route(t, resident, (0,) * n, policy, phase="prefill"), case["torch_prefill"])
    _assert_same(np_route.dynamic_route(raw, resident, used, policy, phase="decode"), case["numpy_decode"])
    _assert_same(np_route.dynamic_route(raw, resident, (0,) * n, policy, phase="prefill"), case["numpy_prefill"])
    for sem in ("union", "causal"):
        for counted in (True, False):
            key = f"{sem}-{'counted' if counted else 'free'}"
            _assert_same(t_block(t, resident, used, policy, semantics=sem, count_forced_in_used=counted),
                         case["torch_block_" + key])
            _assert_same(np_route.block_route(raw, resident, used, policy, semantics=sem, count_forced_in_used=counted),
                         case["numpy_block_" + key])


@pytest.mark.parametrize("case", DROP["cases"], ids=lambda c: f"seed{c['seed']}")
def test_refill_keeps_the_load_decisions_and_dropped_mass_of_drop(case: dict[str, Any]) -> None:
    """refill は計算する expert の選択だけを変える。読込み・救済・used・hit/miss・捨てた mass・保持率は drop と同じ。"""
    drop = _drop_policy(case)
    refill = DynamicPolicy(threshold=drop.threshold, token_cap=drop.token_cap, layer_cap=drop.layer_cap,
                           prefill_cap=drop.prefill_cap)
    raw = np.asarray(case["raw"], dtype=np.float32)
    resident, used = tuple(case["resident"]), tuple(case["used"])
    n = raw.shape[0]
    t = torch.from_numpy(raw)
    pairs = [
        (t_route(t, resident, used, drop, phase="decode"), t_route(t, resident, used, refill, phase="decode")),
        (t_route(t, resident, (0,) * n, drop, phase="prefill"), t_route(t, resident, (0,) * n, refill, phase="prefill")),
        (np_route.dynamic_route(raw, resident, used, drop, phase="decode"),
         np_route.dynamic_route(raw, resident, used, refill, phase="decode")),
    ]
    for sem in ("union", "causal"):
        pairs.append((t_block(t, resident, used, drop, semantics=sem, count_forced_in_used=True),
                      t_block(t, resident, used, refill, semantics=sem, count_forced_in_used=True)))
    for a, b in pairs:
        for key in ("added", "dropped", "forced", "hits", "misses", "loads", "used_out"):
            assert getattr(a, key) == getattr(b, key), key
        if hasattr(a, "retention"):
            assert a.retention == b.retention and a.token_loads == b.token_loads and a.keep == b.keep
        assert all(r == 0 for r in a.refilled)


# --- refill の性質（legacy の式・|A| < 10・経路の一致）-----------------------------------------


def _random_case(seed: int, n: int, resident_size: int) -> tuple[np.ndarray, tuple[int, ...], tuple[int, ...]]:
    rng = np.random.default_rng(seed)
    raw = (rng.standard_normal((n, EXPERTS)) * 2.0).astype(np.float32)
    resident = tuple(sorted(int(e) for e in rng.choice(EXPERTS, size=resident_size, replace=False)))
    used = tuple(int(u) for u in rng.integers(0, 17, size=n))
    return raw, resident, used


def _decode_available(raw: np.ndarray, resident: tuple[int, ...], loads_per_token: list[set[int]]) -> np.ndarray:
    avail = np.zeros((raw.shape[0], EXPERTS), dtype=bool)
    avail[:, list(resident)] = True
    for j, loads in enumerate(loads_per_token):
        avail[j, list(loads)] = True
    return avail


@pytest.mark.parametrize("seed,resident_size", [(1, 0), (2, 3), (3, 40), (4, 300)])
def test_refill_decode_is_the_legacy_formula_over_cache_and_loads(seed: int, resident_size: int) -> None:
    """decode: 使う 10 個は A = 常駐 ∪ その token の読込み の logit 上位、重みはその 10 個の softmax（legacy と同じ式）。"""
    raw, resident, used = _random_case(seed, 4, resident_size)
    policy = DynamicPolicy(threshold=0.004, token_cap=16, layer_cap=2)
    out = t_route(torch.from_numpy(raw), resident, used, policy, phase="decode")
    top = np.argsort(-raw, axis=1, kind="stable")[:, :TOP]
    # decode の A は token ごと（常駐 ∪ その token の読込み）。token の読込みは 1 行ずつ routing して取る。
    loads = []
    for j in range(raw.shape[0]):
        one = t_route(torch.from_numpy(raw[j:j + 1]), resident, (used[j],), policy, phase="decode")
        assert torch.equal(one.ids[0], out.ids[j]) and torch.equal(one.weights[0], out.weights[j])
        assert len(one.loads) == one.added[0] == out.added[j]
        loads.append(set(one.loads))
    avail = _decode_available(raw, resident, loads)
    _check_legacy(out.ids, out.weights, raw, avail)
    mine = np_route.dynamic_route(raw, resident, used, policy, phase="decode")
    assert np.array_equal(mine.ids, out.ids.numpy()) and mine.kept == out.kept and mine.refilled == out.refilled
    np.testing.assert_allclose(mine.weights, out.weights.numpy(), rtol=1e-6, atol=1e-7)
    # kept は計算に使う expert（重み > 0）。refilled は元の top-10 の外から選び直した lane の数。
    w = out.weights.numpy()
    ids = out.ids.numpy()
    assert out.kept == tuple(sorted({int(e) for e, x in zip(ids.reshape(-1), w.reshape(-1), strict=True) if x > 0}))
    for j in range(raw.shape[0]):
        outside = {int(e) for e, x in zip(ids[j], w[j], strict=True) if x > 0} - {int(e) for e in top[j]}
        assert out.refilled[j] == len(outside)


def test_refill_with_fewer_than_ten_available_pads_with_the_smallest_available_id() -> None:
    """|A| < 10: 使える分だけに重みを置き、残りは A の最小 ID・重み 0。"""
    raw = np.full((1, EXPERTS), -5.0, dtype=np.float32)
    raw[0, :10] = np.arange(10.0, 0.0, -1.0)
    raw[0, 300] = -1.0
    raw[0, 301] = -2.0
    policy = DynamicPolicy(threshold=0.3, token_cap=16, layer_cap=2)
    out = t_route(torch.from_numpy(raw), (300, 301), (0,), policy, phase="decode")
    # 読込みは確率 ≥ 0.3 の lane（expert 0 だけ、確率 約 0.63。expert 1 は 約 0.23）。A = {0, 300, 301}。
    assert out.loads == (0,) and out.added == (1,)
    ids, w = out.ids.numpy()[0], out.weights.numpy()[0]
    assert ids[:3].tolist() == [0, 300, 301] and ids[3:].tolist() == [0] * 7
    assert (w[3:] == 0).all() and (w[:3] > 0).all()
    np.testing.assert_allclose(w[:3], torch.softmax(torch.tensor(raw[0, [0, 300, 301]]), -1).numpy(), rtol=1e-6, atol=0)
    assert out.refilled == (2,) and out.kept == (0, 300, 301)
    np_out = np_route.dynamic_route(raw, (300, 301), (0,), policy, phase="decode")
    assert np_out.ids.tolist() == out.ids.tolist()


def test_refill_select_blocks_an_empty_available_set() -> None:
    """|A| = 0 は BLOCK（救済があるので routing の中では起きない。選択の部品の検査）。"""
    with pytest.raises(BlockError, match="available"):
        refill_select(torch.zeros(1, EXPERTS), torch.zeros(1, EXPERTS, dtype=torch.bool))
    with pytest.raises(BlockError, match="available"):
        np_route.refill_select(np.zeros((1, EXPERTS), np.float32), np.zeros((1, EXPERTS), dtype=bool))


@pytest.mark.parametrize("seed", [5, 6, 7])
def test_refill_prefill_uses_the_cache_and_the_chunk_loads(seed: int) -> None:
    """prefill: A = 常駐 ∪ chunk の読込み（救済の top-1 を含む）。全 token が同じ A から logit 上位 10 個を選ぶ。"""
    raw, resident, _ = _random_case(seed, 5, 20)
    policy = DynamicPolicy(threshold=0.005, token_cap=16, layer_cap=2, prefill_cap=4)
    out = t_route(torch.from_numpy(raw), resident, (0,) * 5, policy, phase="prefill")
    avail = _decode_available(raw, resident, [set(out.loads)] * 5)
    _check_legacy(out.ids, out.weights, raw, avail)
    mine = np_route.dynamic_route(raw, resident, (0,) * 5, policy, phase="prefill")
    assert np.array_equal(mine.ids, out.ids.numpy()) and mine.loads == out.loads and mine.kept == out.kept
    np.testing.assert_allclose(mine.weights, out.weights.numpy(), rtol=1e-6, atol=1e-7)


def _block_available(raw: np.ndarray, resident: tuple[int, ...], token_loads: tuple[tuple[int, ...], ...],
                     semantics: str) -> np.ndarray:
    """検証 block の A_j（union は block 中で token j までに決まった読込みの全体＝その時点の loaded、causal は token 0..j）。

    union の見え方は既存の規則（token 順の決定で、token j の時点の読込み集合。後の token の救済は含まない）。
    救済の無い入力では、union は block 全体の読込みと同じ。
    """
    n = raw.shape[0]
    avail = np.zeros((n, EXPERTS), dtype=bool)
    avail[:, list(resident)] = True
    if semantics == "causal":
        for j in range(n):
            for m in token_loads[: j + 1]:
                avail[j, list(m)] = True
    else:
        every = {e for m in token_loads for e in m}
        avail[:, list(every)] = True
    return avail


@pytest.mark.parametrize("semantics", ["union", "causal"])
@pytest.mark.parametrize("seed", [11, 12, 13])
def test_refill_block_uses_the_visible_loads_of_its_semantics(semantics: str, seed: int) -> None:
    """検証 block: A_j = cache ∪（union: block の読込み／causal: token 0..j の読込み）。torch と numpy は一致する。"""
    raw, resident, _ = _random_case(seed, 6, 60)
    used = (0,) * 6  # 上限に余裕を持たせ、救済が起きない入力にする（union の A を block 全体の読込みと比べるため）
    policy = DynamicPolicy(threshold=0.003, token_cap=16, layer_cap=2)
    out = t_block(torch.from_numpy(raw), resident, used, policy, semantics=semantics, count_forced_in_used=True)
    assert not any(out.forced)  # 常駐 60 個・閾値 0.3% の入力では救済は起きない（union の A が block 全体になる前提）
    avail = _block_available(raw, resident, out.token_loads, semantics)
    _check_legacy(out.ids, out.weights, raw, avail)
    mine = np_route.block_route(raw, resident, used, policy, semantics=semantics, count_forced_in_used=True)
    assert np.array_equal(mine.ids, out.ids.numpy()) and mine.used == out.used and mine.refilled == out.refilled
    np.testing.assert_allclose(mine.weights, out.weights.numpy(), rtol=1e-6, atol=1e-7)
    # used（block 末の touch の正本）は token ごとの計算に使う expert（重み > 0）を重みの降順（＝logit の降順）で並べたもの。
    for j in range(raw.shape[0]):
        w = out.weights.numpy()[j]
        ids = out.ids.numpy()[j]
        assert out.used[j] == tuple(int(e) for e, x in zip(ids, w, strict=True) if x > 0)


def test_union_lets_a_token_compute_with_another_tokens_load_outside_its_top10() -> None:
    """union: token 0 は token 1 の読込み（token 0 の top-10 の外）を A に含め、logit 上位なら計算に使う。causal は使わない。"""
    raw = np.full((2, EXPERTS), -8.0, dtype=np.float32)
    raw[0, 0:10] = np.linspace(6.0, 5.0, 10)  # token 0 の top-10 は 0..9（常駐は 0 だけ）
    raw[0, 50] = 4.5  # token 0 の 11 位（top-10 の外）
    raw[1, 50] = 9.0  # token 1 の top-1（読む）
    raw[1, 60:69] = np.linspace(1.0, 0.5, 9)
    policy = DynamicPolicy(threshold=0.5, token_cap=16, layer_cap=2)
    resident = (0,) + tuple(range(100, 120))
    union = t_block(torch.from_numpy(raw), resident, (0, 0), policy, semantics="union", count_forced_in_used=True)
    causal = t_block(torch.from_numpy(raw), resident, (0, 0), policy, semantics="causal", count_forced_in_used=True)
    assert union.token_loads == ((), (50,)) and causal.token_loads == ((), (50,))
    assert 50 in union.used[0] and 50 not in causal.used[0]
    assert union.used[0][:2] == (0, 50)


# --- block 末の touch（計算に使った expert）と、読込みで使う常駐を追い出さないこと -------------------


def _routing(policy: DynamicPolicy, keys: list[tuple[int, int]], capacity: int) -> tuple[TorchRouting, DynamicResident]:
    res = DynamicResident(capacity, LAYERS, EXPERTS, loader=lambda layer, expert: (layer, expert), expert_bytes=1,
                          reserve_slots=RESERVE)
    res.fill(keys)
    return TorchRouting(res, policy, expert_bytes=1), res


@pytest.mark.parametrize("selection", ["refill", "drop"])
def test_commit_touches_the_experts_used_for_compute(selection: str) -> None:
    """refill: block 末の使用（LRU の末尾へ）は計算に使った expert（top-10 の外から選び直した常駐を含む）。

    drop: 従来どおり残した lane だけ（top-10 の外の常駐は使わないので touch しない）。
    層 0 の常駐は 0〜4（top-10 の内）と 100〜104（top-10 の外・logit は下位）。閾値 1.0 で読込みは無い。
    """
    keys = [(0, e) for e in (100, 101, 102, 103, 104, 0, 1, 2, 3, 4)]
    for layer in range(1, LAYERS):
        keys += [(layer, e) for e in range(10)]
    routing, res = _routing(
        DynamicPolicy(threshold=1.0, token_cap=16, layer_cap=2, selection=selection, layer_thresholds=None), keys, len(keys),
    )
    raw0 = np.full((1, EXPERTS), -9.0, dtype=np.float32)
    raw0[0, :10] = np.linspace(5.0, 4.0, 10)
    raw0[0, 100:105] = np.linspace(1.0, 0.5, 5)
    other = np.full((1, EXPERTS), -9.0, dtype=np.float32)
    other[0, :10] = np.linspace(5.0, 4.0, 10)
    routing.begin_block(1, semantics="union")
    for layer in range(LAYERS):
        out = routing.route_block_layer(layer, torch.from_numpy(raw0 if layer == 0 else other))
        if layer == 0:
            assert out.loads == ()
            expected = (0, 1, 2, 3, 4, 100, 101, 102, 103, 104) if selection == "refill" else (0, 1, 2, 3, 4)
            assert out.used[0] == expected
    routing.commit_block(1)
    layer0 = [e for (layer, e) in res.order() if layer == 0]
    if selection == "refill":
        assert layer0 == [0, 1, 2, 3, 4, 100, 101, 102, 103, 104]  # 使った順（logit の降順）に末尾へ
    else:
        assert layer0 == [100, 101, 102, 103, 104, 0, 1, 2, 3, 4]  # top-10 の外の常駐は使わない（並びは不変）


def test_route_layer_keeps_the_refill_residents_it_computes_with() -> None:
    """即時反映の口（prefill）: 読込みで追い出すのは使わない常駐だけ。refill で選び直した常駐は touch され、追い出されない。"""
    keys = [(0, e) for e in (100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 200, 201, 202)]
    routing, res = _routing(DynamicPolicy(threshold=0.005, token_cap=16, layer_cap=2, prefill_cap=3), keys, len(keys))
    raw = np.full((2, EXPERTS), -9.0, dtype=np.float32)
    raw[:, 0:10] = np.linspace(8.0, 7.0, 10)  # top-10 は 0..9（常駐に無い）。prefill は 3 個（0,1,2）を読む
    raw[:, 100:110] = np.linspace(3.0, 2.0, 10)  # 常駐（top-10 の外）。refill は 0,1,2 と 100..106 を使う
    raw[:, 200:203] = -5.0  # 使わない常駐
    routing.begin_token(2)
    route = routing.route_layer(0, torch.from_numpy(raw), "prefill")
    used = sorted({int(e) for e, w in zip(route.ids.reshape(-1).tolist(), route.weights.reshape(-1).tolist(), strict=True) if w > 0})
    assert used == [0, 1, 2] + list(range(100, 107))
    assert all(res.contains((0, e)) for e in used)
    gone = [e for e in (107, 108, 109, 200, 201, 202) if not res.contains((0, e))]
    assert len(gone) == 3  # 3 件の読込みで、使わない常駐だけが追い出された


def test_stats_document_records_selection_and_refilled_lanes() -> None:
    """request の観測（x_vtrino.dynamic_cache）に選択の方式と、選び直した lane の数を出す。drop は 0。"""
    for selection, positive in (("refill", True), ("drop", False)):
        keys = [(0, e) for e in range(100, 120)]
        routing, _ = _routing(DynamicPolicy(threshold=1.0, token_cap=16, layer_cap=2, selection=selection), keys, len(keys))
        routing.start_request()
        routing.begin_token(1)
        raw = np.zeros((1, EXPERTS), dtype=np.float32)
        raw[0, 0:10] = np.linspace(5.0, 4.0, 10)
        routing.route_layer(0, torch.from_numpy(raw), "decode")
        doc = routing.document()
        assert doc["selection"] == selection
        assert (doc["refilled_lanes"] > 0) is positive
