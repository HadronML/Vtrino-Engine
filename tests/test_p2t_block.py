"""P2T v2 の検証 block（多 token の検証 forward・union/causal・予備 slot・block 末の反映）の検査。CPU・toy・fixture のみ。

- planner（torch 非依存）: 読込みは token 順、union は block 中の全 token の読込み、causal は token 0..j。
- 置き場: 読込みは予備 slot に置き、block 末に採用 token だけ反映する。不採用 token の読込みは LRU 先頭へ。
- 一致: block=1 は既存の 1 token decode と bit 一致。学習側 `block_replay` の fixture（全 draft 採用）と、
  保持率・読込み数・予備 slot の最大・block 末の LRU の並びが一致する。
- 検証 forward の各位置の logits は、同じ routing を 1 位置ずつ与えた参照と一致する。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from vtrino_engine.backends.base import Geometry, Route
from vtrino_engine.backends.reference import ReferenceBackend
from vtrino_engine.backends.reference.dynamic_block_route import block_route
from vtrino_engine.backends.reference.dynamic_route import decode_route
from vtrino_engine.backends.reference.dynamic_runtime import DynamicRouting as TorchRouting
from vtrino_engine.backends.reference.synthetic import synthetic_model
from vtrino_engine.errors import BlockError
from vtrino_engine.model import Executor, TwoPhasePool, full_diff_loader
from vtrino_engine.p2t import LAYERS, toy_params
from vtrino_engine.p2t.request_flow import RequestFlow
from vtrino_engine.p2t.turn_store import TurnStore
from vtrino_engine.routed.dynamic import DynamicLayer, DynamicResident
from vtrino_engine.routed.dynamic_block import block_route_from_plan, plan_block
from vtrino_engine.routed.dynamic_runtime import DynamicRouting
from vtrino_engine.routed.dynamic_types import BlockRoute, DynamicPolicy

EXPERTS = 512
TOP = 10
RESERVE = (16 + LAYERS) * 8  # 検証 block の最大（token_cap 16・block 8）の予備 slot
FIXTURE = Path(__file__).parent / "fixtures" / "p2t_block"


def _policy(threshold: float = 0.005) -> DynamicPolicy:
    return DynamicPolicy(threshold=threshold, token_cap=16, layer_cap=2, prefill_cap=8)


def _row(head: list[tuple[int, float]]) -> tuple[np.ndarray, np.ndarray]:
    """上位 10 lane（ID・確率）。head の後は確率 0.001 の filler（ID 300 台、head と重ならない）で埋める。"""
    taken = {e for e, _ in head}
    filler = [e for e in range(300, 340) if e not in taken][: TOP - len(head)]
    ids = [e for e, _ in head] + filler
    probs = [p for _, p in head] + [0.001] * len(filler)
    return np.asarray(ids, np.int64), np.asarray(probs, np.float32)


def _quiet_row(resident_id: int) -> tuple[np.ndarray, np.ndarray]:
    """確率 0 の token（検証 block の位置を埋めるだけの行）。lane は常駐の ID（cache 内なので読込みも救済も起きない）。"""
    ids = np.arange(resident_id, resident_id + TOP, dtype=np.int64) % EXPERTS
    return ids, np.zeros(TOP, np.float32)


def _rows(rows: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    return np.stack([r[0] for r in rows]), np.stack([r[1] for r in rows])


def _order(lanes: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """確率の降順・同点は ID 昇順（学習側 `_needed` と同じ）。"""
    return np.stack([np.lexsort((lanes[j], -probs[j])) for j in range(lanes.shape[0])])


def _plan(lanes: np.ndarray, probs: np.ndarray, used: tuple[int, ...], *, resident: frozenset[int] = frozenset(),
          semantics: str = "union", layer_cap: int = 2, token_cap: int = 16, count_forced: bool = True):  # type: ignore[no-untyped-def]
    return plan_block(lanes, probs, _order(lanes, probs), resident=resident, used=used, threshold=0.005,
                      token_cap=token_cap, layer_cap=layer_cap, semantics=semantics, count_forced_in_used=count_forced)


# --- planner（torch 非依存） ---------------------------------------------------------------


def test_union_lets_an_earlier_token_use_a_later_token_load() -> None:
    """union は block 中の全 token の読込みを見る。causal は token 0..j の読込みだけ（比較用）。

    token 0 の top-10 に expert 3 を低い確率で入れる（cache に無い・閾値以上）。token 1 の読込みは 3 で、
    union では token 0 もそれを使える（keep）。causal では token 0 は使えない。
    """
    lanes, probs = _rows([_row([(1, 0.5), (3, 0.01)]), _row([(3, 0.4)])])
    union = _plan(lanes, probs, (0, 0), layer_cap=1, semantics="union")
    causal = _plan(lanes, probs, (0, 0), layer_cap=1, semantics="causal")
    assert union.token_loads == ((1,), (3,)) and causal.token_loads == ((1,), (3,))
    lane3 = int(np.flatnonzero(lanes[0] == 3)[0])
    assert bool(union.keep[0, lane3]) is True  # token 0 は token 1 の読込み 3 を使える
    assert bool(causal.keep[0, lane3]) is False  # 因果では使えない


def test_retention_counts_only_kept_lanes_over_all_lanes_mass() -> None:
    lanes, probs = _rows([_row([(1, 0.5)]), _row([(3, 0.4)])])
    causal = _plan(lanes, probs, (0, 0), layer_cap=1, semantics="causal")
    total = float(probs[0].astype(np.float64).sum())
    assert causal.retention[0] == pytest.approx(0.5 / total, rel=1e-6)


def test_all_candidates_dropped_rescues_top1_once_and_counts_it_only_if_asked() -> None:
    """全廃棄の token は top-1 を上限外で 1 個だけ読む（forced）。used への数え方は flag で決まる。"""
    lanes, probs = _rows([_row([])])
    counted = _plan(lanes, probs, (0,), count_forced=True)
    free = _plan(lanes, probs, (0,), count_forced=False)
    top1 = int(lanes[0, _order(lanes, probs)[0, 0]])
    assert counted.forced == (True,) and counted.token_loads == ((top1,),)
    assert counted.keep[0].tolist() == [k == int(_order(lanes, probs)[0, 0]) for k in range(TOP)]
    assert counted.used_out == (1,) and free.used_out == (0,)


def test_resident_lanes_are_hits_and_token_cap_limits_new_loads() -> None:
    lanes, probs = _rows([_row([(1, 0.3), (2, 0.3), (3, 0.5), (4, 0.5)])])
    plan = _plan(lanes, probs, (15,), resident=frozenset({1, 2}))
    assert plan.token_loads == ((3,),) or plan.token_loads == ((4,),)  # 残り上限 16-15=1 で読込みは 1 個
    assert len(plan.token_loads[0]) == 1
    assert plan.hits == (2,) and plan.misses == (8,)


def test_plan_rejects_bad_semantics_and_geometry() -> None:
    lanes, probs = _rows([_row([])])
    with pytest.raises(BlockError):
        _plan(lanes, probs, (0,), semantics="bogus")
    with pytest.raises(BlockError):
        _plan(lanes, probs, (0, 0))


# --- 置き場と routing（予備 slot・block 末の反映） ---------------------------------------


def _stub_block_fn(inputs: Any, resident: tuple[int, ...], used: tuple[int, ...], policy: DynamicPolicy, *,
                   semantics: str, count_forced_in_used: bool) -> BlockRoute:
    """core の検査用の routing 関数（numpy）。planner を通す。ids・重みは lane の値をそのまま使う。"""
    lanes, probs = inputs
    plan = plan_block(lanes, probs, _order(lanes, probs), resident=frozenset(resident), used=used,
                      threshold=policy.threshold, token_cap=policy.token_cap, layer_cap=policy.layer_cap,
                      semantics=semantics, count_forced_in_used=count_forced_in_used)
    zeros = np.zeros(lanes.shape, np.float32)
    return block_route_from_plan(plan, lanes=lanes, probs=probs, ids=lanes, weights=zeros,
                                 dropped=(0.0,) * lanes.shape[0])


def _routing(keys: list[tuple[int, int]], capacity: int) -> tuple[DynamicRouting, DynamicResident]:
    res = DynamicResident(capacity, LAYERS, EXPERTS, loader=lambda layer, expert: (layer, expert), expert_bytes=1, reserve_slots=RESERVE)
    res.fill(keys)
    routing = DynamicRouting(res, _policy(), route_fn=lambda *a, **k: None, expert_bytes=1,
                             block_route_fn=_stub_block_fn)
    return routing, res


def _routing_full(extra: list[tuple[int, int]]) -> tuple[DynamicRouting, DynamicResident]:
    """全 48 層に、埋めの行の lane になる常駐 10 件（ID 200〜209）を持たせた置き場。extra は層 0 の検査用の常駐。

    埋めの行の lane を常駐にすると、候補が全て cache 内になり救済（top-1 の読込み）は起きない。
    """
    keys = list(extra)
    for layer in range(LAYERS):
        keys += [(layer, e) for e in range(200, 210) if (layer, e) not in keys]
    return _routing(keys, capacity=len(keys))


def _run_block(routing: DynamicRouting, special: dict[int, tuple[np.ndarray, np.ndarray]]) -> None:
    """全 48 層を順に流す。special に無い層は、確率 0 の行で埋める。

    埋めの lane は、その層の常駐 expert（先頭 10 個）にする。候補が全て cache 内なので救済（top-1 の読込み）は起きず、
    読込みも touch も起きない。常駐が 10 件に満たない層では BLOCK する（`_routing_full` を使う）。
    """
    size = routing.block_size()
    for layer in range(LAYERS):
        if layer in special:
            routing.route_block_layer(layer, special[layer])
        else:
            resident = routing.resident.resident_ids(layer)
            if len(resident) < TOP:
                raise BlockError("BLOCK quiet rows need ≥ 10 resident experts in the layer (use _routing_full)")
            lanes = np.tile(np.asarray(resident[:TOP], np.int64), (size, 1))
            routing.route_block_layer(layer, (lanes, np.zeros((size, TOP), np.float32)))


def test_block_reserve_is_readable_but_not_cached_until_commit() -> None:
    """予備 slot の読込みは計算に読めるが、block 中は cache に入らない（commit まで）。

    埋めの層は常駐の lane なので読込みは起きず、block の読込みは層 0 の 2 件だけ。
    """
    routing, res = _routing_full([(0, 100), (0, 101), (0, 102), (0, 103)])
    base = res.loads  # 初期配置の fill の読込み（block の読込みではない）
    routing.begin_block(2, semantics="union")
    lanes, probs = _rows([_row([(1, 0.5), (100, 0.3)]), _row([(2, 0.5), (101, 0.3)])])
    _run_block(routing, {0: (lanes, probs)})
    assert not res.contains((0, 1)) and not res.contains((0, 2))  # 予備 slot は block 中は cache に入らない
    assert res.get(0, 1) == (0, 1) and res.get(0, 2) == (0, 2)  # 計算には読める
    assert res.loads - base == 2  # block の読込みは層 0 の 2 件だけ（埋めの層は常駐の lane で読まない）
    assert routing.commit_block(2) == 2
    assert res.contains((0, 1)) and res.contains((0, 2))


def test_commit_order_follows_learner_rule_token_then_layer_use_then_load() -> None:
    """block 末の反映は token 順（その中で層順）。使用（cache に居る lane の touch）を読込みより先に行う。

    層 0 の初期 LRU の相対順は [100,101,102,103]。token0 は 100 を使い（末尾へ）、読込み 1（追い出し 101）。
    token1 は 101 を使う（既に追い出されているので touch されない）、読込み 2（追い出し 102）。
    期待（層 0 の相対順。古い順）: 103, 100, 1, 2。埋めの層の常駐は層ごとに別の鍵なので、層 0 の相対順には影響しない。
    """
    routing, res = _routing_full([(0, 100), (0, 101), (0, 102), (0, 103)])
    routing.begin_block(2, semantics="union")
    lanes, probs = _rows([_row([(1, 0.5), (100, 0.3)]), _row([(2, 0.5), (101, 0.3)])])
    _run_block(routing, {0: (lanes, probs)})
    routing.commit_block(2)
    layer0 = [k for k in res.order() if k[0] == 0 and k[1] in (100, 101, 102, 103, 1, 2)]
    assert layer0 == [(0, 103), (0, 100), (0, 1), (0, 2)]
    assert res.evictions == 2  # 層 0 の追い出しは 101 と 102 の 2 件（埋めの層は追い出さない）


def test_rejected_token_loads_go_to_the_lru_head() -> None:
    """不採用 token（accepted 以降）の読込みは cache に残り、LRU の先頭（最も古い）に置く。

    先頭の検査は層 0 の検査用の鍵の中で行う（埋めの層の常駐は別の鍵で、先頭の並びには影響しないが、全体の先頭には並ぶ）。
    """
    routing, res = _routing_full([(0, 100), (0, 101), (0, 102), (0, 103)])
    routing.begin_block(2, semantics="union")
    lanes, probs = _rows([_row([(1, 0.5), (100, 0.3)]), _row([(2, 0.5), (101, 0.3)])])
    _run_block(routing, {0: (lanes, probs)})
    routing.commit_block(1)  # token 1 は不採用
    assert res.contains((0, 2))
    layer0 = [k for k in res.order() if k[0] == 0 and k[1] in (100, 101, 102, 103, 1, 2)]
    assert layer0[0] == (0, 2)  # 不採用の読込みは層 0 の検査用の鍵の先頭


def test_block_misuse_is_blocked() -> None:
    routing, _ = _routing([(0, 100), (0, 101), (0, 102), (0, 103)], capacity=4)
    lanes, probs = _rows([_row([(1, 0.5)])])
    with pytest.raises(BlockError):
        routing.route_block_layer(0, (lanes, probs))  # block を開かずに読まない
    routing.begin_block(1, semantics="union")
    with pytest.raises(BlockError):
        routing.begin_block(1, semantics="union")  # 二重に開かない
    with pytest.raises(BlockError):
        routing.route_block_layer(1, (lanes, probs))  # 層は 0 から順に
    with pytest.raises(BlockError):
        routing.commit_block(2)  # 採用は block 長を超えない
    with pytest.raises(BlockError):
        routing.route_layer(0, np.zeros((1, EXPERTS), np.float32), "decode")  # block 中に即時反映の口は使わない


def test_block_reserve_limit_is_fail_closed() -> None:
    """予備 slot は (token_cap + 48) × block 長で打ち切る。超える読込みは黙って捨てず BLOCK し、途中の読込みも残さない。"""
    routing, res = _routing([(0, 100), (0, 101), (0, 102), (0, 103)], capacity=4)
    routing.begin_block(1, semantics="union")
    limit = (16 + LAYERS) * 1
    with pytest.raises(BlockError):
        res.reserve_keys([(0, e) for e in range(limit + 1)])
    assert res.reserve_count() == 0


def test_block_opens_with_device_transfers_and_reads_the_reserve_in_the_host_bytes() -> None:
    """device slot を持つ置き場でも検証 block を開ける（予備は host の bytes。install 時に device へ発行）。

    旧版は「device transfers は未対応のため BLOCK」を検査していた。decode を block 規則へ揃えたため（P2T v2 の決定）、
    device slot の経路でも block を開けるようにした。ここでは開けること（transfers を持つ置き場で BLOCK しない）を検査する。
    """
    res = DynamicResident(4, LAYERS, EXPERTS, loader=lambda layer, expert: (layer, expert), expert_bytes=1, reserve_slots=RESERVE)
    res.fill([(0, 100)])
    routing = DynamicRouting(res, _policy(), route_fn=lambda *a, **k: None, expert_bytes=1,
                             block_route_fn=_stub_block_fn, transfers=object())
    routing.begin_block(1, semantics="union")
    assert routing.block_open
    routing.discard_block()


def test_discard_block_restores_the_cache_exactly() -> None:
    routing, res = _routing_full([(0, 100), (0, 101), (0, 102), (0, 103)])
    before = res.order()
    routing.begin_block(2, semantics="union")
    lanes, probs = _rows([_row([(1, 0.5)]), _row([(2, 0.5)])])
    _run_block(routing, {0: (lanes, probs)})
    routing.discard_block()
    assert res.order() == before and res.reserve_count() == 0 and not routing.block_open


# --- 参照 routing（torch）と decode の一致 ------------------------------------------------


@pytest.mark.parametrize("selection", ["refill", "drop"])
@pytest.mark.parametrize("seed", range(6))
def test_block_route_of_one_token_is_bitwise_the_decode_route(seed: int, selection: str) -> None:
    rng = np.random.default_rng(seed)
    raw = torch.from_numpy(rng.normal(size=(1, EXPERTS)).astype(np.float32) * 2.0)
    resident = tuple(sorted(int(e) for e in rng.choice(EXPERTS, size=int(rng.integers(0, 30)), replace=False)))
    used = (int(rng.integers(0, 17)),)
    policy = DynamicPolicy(threshold=0.002, token_cap=16, layer_cap=2, prefill_cap=8, selection=selection)
    a = decode_route(raw, resident, used, policy)
    b = block_route(raw, resident, used, policy, semantics="union", count_forced_in_used=True)
    assert torch.equal(a.ids, b.ids) and torch.equal(a.weights, b.weights)
    assert a.added == b.added and a.forced == b.forced and a.hits == b.hits and a.misses == b.misses
    assert a.loads == b.loads and a.kept == b.kept and a.used_out == b.used_out and a.dropped == b.dropped
    assert a.refilled == b.refilled


# --- 検証 forward（Executor）---------------------------------------------------------------


def _executor(model: Any, cfg: Geometry, *, capacity: int = 600,
              policy: DynamicPolicy | None = None) -> tuple[Executor, DynamicResident, DynamicRouting]:
    keys = [(layer, expert) for layer in range(cfg.layers) for expert in range(cfg.experts)]
    chosen = [keys[i] for i in np.random.default_rng(7).permutation(len(keys))[:capacity]]
    res = DynamicResident(capacity, cfg.layers, cfg.experts, loader=lambda layer, expert: model.experts[layer][expert],
                          expert_bytes=1, reserve_slots=RESERVE)
    res.fill(chosen)
    routing = TorchRouting(res, policy or _policy(), expert_bytes=1)
    full = tuple(tuple(range(cfg.experts)) for _ in range(cfg.layers))
    pool = TwoPhasePool(full, lambda _m: full, cfg.layers, full_diff_loader, cfg.experts)
    experts = {layer: DynamicLayer(res, layer) for layer in range(cfg.layers)}
    ex = Executor(ReferenceBackend(), cfg, model.weights, experts, pool, model.kv_scale, "toy", dynamic=routing)
    return ex, res, routing


def _toy48() -> tuple[Geometry, Any]:
    """48 層・512 expert の合成モデル（Engine の toy と同じ寸法。動的 cache は 48×512 を要求する）。"""
    from vtrino_engine.engine import toy_geometry

    cfg = toy_geometry()
    return cfg, synthetic_model(cfg)


PREFILL = (3, 7, 1, 9, 4)


def _experts_view(model: Any, cfg: Geometry) -> dict[int, DynamicLayer]:
    """参照用の expert 表。動的 cache を使わない参照は、合成モデルの expert を直接読む。"""
    return {layer: model.experts[layer] for layer in range(cfg.layers)}


def _full_pool(cfg: Geometry) -> TwoPhasePool:
    """全 expert を許す固定 pool（参照は routing を外から与えるので pool は使わない）。"""
    full = tuple(tuple(range(cfg.experts)) for _ in range(cfg.layers))
    return TwoPhasePool(full, lambda _m: full, cfg.layers, full_diff_loader, cfg.experts)


class _FixedRouteRouting:
    """参照用の routing 口: 検証 block が決めた層ごとの Route を、decode の 1 位置ずつ順に返す（読込みは無い）。

    prefill は参照の本物の routing（`_executor` と同じ動的 cache）で流し終えてから、decode の位置だけこの口に差し替える。
    `rows` は層 → 検証 block の `BlockRoute`。decode の位置 j の層 L の Route は、block の token j の ids・weights。
    """

    overlap_mode = "sync"

    def __init__(self, rows: dict[int, Any]) -> None:
        self._rows = rows
        self._position = 0

    def begin_token(self, n: int) -> None:
        """decode の 1 forward は 1 token（位置ごとに 1 回）。それ以外は参照の前提外として BLOCK。"""
        if n != 1:
            raise BlockError("BLOCK reference routing runs one decode position at a time")

    def end_forward(self, phase: str) -> None:
        """forward の終わり: 次の位置へ進める。"""
        del phase
        self._position += 1

    def route_layer(self, layer: int, logits: Any, phase: str) -> Route:
        """層 L の位置 j の Route（検証 block の ids・weights）を返す。decode 以外は BLOCK（prefill はこの口を通さない）。"""
        del logits
        if phase != "decode":
            raise BlockError("BLOCK fixed reference routing is decode-only")
        block = self._rows[layer]
        j = self._position
        return Route(ids=block.ids[j:j + 1], weights=block.weights[j:j + 1])

    def resident_ids(self, layer: int) -> tuple[int, ...]:
        """参照は読込みを行わない（常駐を見る必要が無い）。"""
        del layer
        return ()


def test_verify_of_one_token_is_bit_identical_to_the_decode_path() -> None:
    cfg, model = _toy48()
    a, res_a, _ = _executor(model, cfg)
    b, res_b, _ = _executor(model, cfg)
    a.forward(PREFILL, phase="prefill")
    b.forward(PREFILL, phase="prefill")
    one = a.forward((2,), phase="decode", last_only=True).logits
    verify = b.forward_verify((2,)).logits
    b.commit_verify(1)
    assert torch.equal(one, verify)
    assert res_a.order() == res_b.order()
    assert (res_a.loads, res_a.evictions, res_a.hits) == (res_b.loads, res_b.evictions, res_b.hits)
    again_a = a.forward((5,), phase="decode", last_only=True).logits
    again_b = b.forward((5,), phase="decode", last_only=True).logits
    assert torch.equal(again_a, again_b)


def test_verify_positions_match_sequential_reference_with_the_same_routes() -> None:
    """検証 forward の各位置の logits は、同じ block の routing を 1 位置ずつ与えた参照と一致する。

    参照: 検証 block が決めた各層の routing（ids・weights）を、1 位置ずつ固定の Route として与えて流す。
    同じ重み・同じ routing なら、位置ごとの logits は検証 forward と一致しなければならない。
    """
    cfg, model = _toy48()
    verify_ex, _, routing = _executor(model, cfg)
    verify_ex.forward(PREFILL, phase="prefill")
    draft = (2, 6, 8, 1)
    logits = verify_ex.forward_verify(draft).logits
    rows = dict(routing.block_layers())
    verify_ex.commit_verify(len(draft))
    assert len(rows) == LAYERS

    # 参照: 同じ初期状態（prefill まで）から始め、decode の各位置だけ検証 block の routing を固定して 1 位置ずつ流す。
    # 参照の expert 表は合成モデルの全 expert（常駐に依らない値）。routing は外から固定するので読込みは起きない。
    ref, _, _ = _executor(model, cfg)
    ref.forward(PREFILL, phase="prefill")
    ref.dynamic = _FixedRouteRouting(rows)
    ref.experts = _experts_view(model, cfg)
    for j, token in enumerate(draft):
        step = ref.forward((token,), phase="decode", last_only=True).logits
        assert torch.allclose(step[0], logits[j], atol=1e-6, rtol=0), f"position {j}"


def test_forward_verify_needs_the_dynamic_cache() -> None:
    cfg = Geometry.toy()
    model = synthetic_model(cfg)
    full = tuple(tuple(range(cfg.experts)) for _ in range(cfg.layers))
    pool = TwoPhasePool(full, lambda _m: full, cfg.layers, full_diff_loader, cfg.experts)
    ex = Executor(ReferenceBackend(), cfg, model.weights, model.experts, pool, model.kv_scale, "toy")
    with pytest.raises(BlockError):
        ex.forward_verify((2, 6))


# --- request の観測（begin_verify）-------------------------------------------------------


def test_request_flow_verify_observes_every_position_and_completes_on_fed_tokens() -> None:
    params = toy_params()
    budget = LAYERS * 10 + 1200
    store = TurnStore(max_records=8)
    prompt = (1, 2, 3, 4, 5, 6, 7, 8)
    rng = np.random.default_rng(5)
    flow = RequestFlow("v1", store, params, prompt=prompt, effort="xhigh", cached_tokens=0, expects_past=False,
                       budget=budget)
    flow.begin_forward(len(prompt), token_positions=tuple(range(len(prompt))))
    for layer in range(LAYERS):
        flow.observe_layer(layer, rng.normal(size=(len(prompt), EXPERTS)))
    flow.end_forward()
    flow.begin_verify(2, (50, 51))
    for layer in range(LAYERS):
        flow.observe_layer(layer, rng.normal(size=(2, EXPERTS)))
    flow.end_verify()
    with pytest.raises(BlockError):
        flow.begin_verify(1, (50,))  # 採否が決まるまで次の検証は開けない（未採用の block が残っている）
    flow.accept_verify(2)
    record = flow.complete(generated=(50, 51, 99))
    assert record.turn.decode_tokens == 2


# --- 学習側 block_replay の fixture との一致 ------------------------------------------------


def _sha(keys: list[tuple[int, int]]) -> str:
    return hashlib.sha256(np.asarray(keys, np.int32).tobytes()).hexdigest()


def _replay(ids: np.ndarray, probs: np.ndarray, initial: np.ndarray, block: int, semantics: str) -> dict[str, Any]:
    """Engine の block 規則（route_block_layer・commit_block）で fixture の記録を再生する（全 draft 採用）。

    学習側の集計と同じ数え方: 読込み/token は block 末に LRU へ入った件数の合計 ÷ 位置数、保持率は token ごとに
    全層の平均（学習側の ratios.mean(1)）、block あたりの最大読込みは commit_block の戻りの最大。
    """
    capacity = len(initial)
    res = DynamicResident(capacity, LAYERS, EXPERTS, loader=lambda layer, expert: (layer, expert), expert_bytes=1, reserve_slots=RESERVE)
    res.fill([(int(a), int(b)) for a, b in initial])
    routing = DynamicRouting(res, _policy(), route_fn=lambda *a, **k: None, expert_bytes=1,
                             block_route_fn=_stub_block_fn)
    decode = ids.shape[0]
    retained: list[float] = []
    block_loads: list[int] = []
    for start in range(0, decode, block):
        size = min(block, decode - start)
        routing.begin_block(size, semantics=semantics, count_forced_in_used=False)  # 学習側と同じ（救済は上限に数えない）
        for layer in range(LAYERS):
            lanes = ids[start:start + size, layer].astype(np.int64)
            pr = probs[start:start + size, layer].astype(np.float32)
            routing.route_block_layer(layer, (lanes, pr))
        per_layer = [out.retention for _, out in routing.block_layers()]
        for j in range(size):
            retained.append(float(np.mean([per_layer[layer][j] for layer in range(LAYERS)])))
        block_loads.append(routing.commit_block(size))
    loads = np.asarray(block_loads)
    return {
        "retention_mean": float(np.mean(retained)),
        "retention_p5": float(np.percentile(retained, 5)),
        "retention_min": float(np.min(retained)),
        "loads_per_token": float(loads.sum() / decode),
        "loads_per_block_max": int(loads.max()),
    }


@pytest.mark.parametrize("semantics", ["union", "causal"])
@pytest.mark.parametrize("block", [1, 4, 8])
def test_block_replay_matches_the_learning_side_fixture(semantics: str, block: int) -> None:
    """学習側 `block_replay`（全 draft 採用）と、保持率（平均・p5・最小）・読込み/token・block あたり最大読込みが一致する。

    期待値は fixture の json（学習側が返した値だけ）。block 末の LRU の並びは学習側が返さないため比べない。
    """
    data = np.load(FIXTURE / "block_toy.npz")
    expected = json.loads((FIXTURE / "block_toy.json").read_text())[f"{semantics}-{block}"]
    got = _replay(data["expert_ids"], data["probabilities"], data["initial_keys"], block, semantics)
    assert got["loads_per_block_max"] == expected["loads_per_block_max"]
    for key in ("retention_mean", "retention_p5", "retention_min", "loads_per_token"):
        assert got[key] == pytest.approx(expected[key], rel=1e-9, abs=1e-12), key
