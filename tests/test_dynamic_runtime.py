"""動的 cache の実行時の口（DynamicRouting）の検査。CPU・toy・loader は数える fake。

- 1 層の routing: 使う常駐は LRU の末尾へ（touch）、不足分は読む（使う常駐は追い出さない）。
- decode は token 上限を層を跨いで累積する（既使用数）。prefill は token 上限を使わない。
- 観測（読込み数・byte・救済・hit・miss・捨てた mass）が request の集計に入る。
- Route（ids・weights）は既存の routed_moe の形（int64 [N,10]・FP32 [N,10]、和 1）になる。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from vtrino_engine.backends.reference.dynamic_runtime import DynamicRouting
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.dynamic import DynamicResident
from vtrino_engine.routed.dynamic_types import DynamicPolicy

LAYERS, EXPERTS = 48, 512


class _Loader:
    """(層, expert) を読んだ回数を数える。値は (層, expert) の tuple。"""

    def __init__(self) -> None:
        self.reads: list[tuple[int, int]] = []

    def __call__(self, layer: int, expert: int) -> object:
        self.reads.append((layer, expert))
        return ("value", layer, expert)


def _routing(capacity: int, *, policy: DynamicPolicy | None = None) -> tuple[DynamicRouting, _Loader]:
    loader = _Loader()
    dyn = DynamicResident(capacity=capacity, layers=LAYERS, experts=EXPERTS, loader=loader, expert_bytes=16)
    return DynamicRouting(dyn, policy or DynamicPolicy(threshold=0.005, token_cap=16, layer_cap=2), expert_bytes=16), loader


def _logits_with_top(layer_top: list[int], value: float = 5.0) -> torch.Tensor:
    x = torch.zeros(1, EXPERTS)
    x[0, layer_top] = value
    return x


def test_route_layer_returns_routed_moe_shaped_route_and_reads_only_outside_experts() -> None:
    """常駐の lane はそのまま使い、cache 外の lane だけを読む。Route の形は routed_moe の期待（int64 [N,10]、FP32 和 1）。"""
    routing, loader = _routing(capacity=40)
    routing.resident.fill([(0, e) for e in range(10)])  # 層 0 の上位 10 を常駐
    fill_reads = len(loader.reads)
    logits = torch.zeros(1, EXPERTS)
    logits[0, 100:110] = torch.linspace(5.0, 4.0, 10)  # top-10 は常駐外
    routing.begin_token(1)
    route = routing.route_layer(0, logits, "decode")
    assert route.ids.dtype == torch.int64 and tuple(route.ids.shape) == (1, 10)
    assert route.weights.dtype == torch.float32 and tuple(route.weights.shape) == (1, 10)
    assert float(route.weights.sum()) == pytest.approx(1.0, abs=1e-6)
    new_reads = loader.reads[fill_reads:]
    assert all(layer == 0 for layer, _ in new_reads)  # 読んだのは層 0 だけ
    assert len(new_reads) == 2  # layer_cap = 2
    assert routing.stats.loads == 2


def test_used_experts_are_protected_from_eviction_during_their_own_layer() -> None:
    """同じ層で使う常駐は、その層の読込みのために追い出さない（計算中に消すと token の計算が壊れる）。

    枠が不足するなら、使わない常駐を先に追い出すのではなく BLOCK する（黙って捨てない）。
    """
    routing, _ = _routing(capacity=4)
    routing.resident.fill([(0, 1), (0, 2), (0, 3), (0, 4)])
    logits = torch.zeros(1, EXPERTS)
    logits[0, 1] = 9.0
    logits[0, 2] = 8.5
    logits[0, 3] = 8.0
    logits[0, 4] = 7.5
    logits[0, 200] = 8.2  # 常駐外・読込みの候補（使う常駐は 4 個で枠は全部保護される）
    routing.begin_token(1)
    with pytest.raises(BlockError):
        routing.route_layer(0, logits, "decode")
    assert all(routing.resident.contains((0, e)) for e in (1, 2, 3, 4))  # 途中で何も追い出さない


def test_a_free_slot_admits_the_load_without_evicting_used_experts() -> None:
    """空きがあれば、使う常駐を一切動かさずに読み込む。"""
    routing, _ = _routing(capacity=5)
    routing.resident.fill([(0, 1), (0, 2)])
    logits = torch.zeros(1, EXPERTS)
    logits[0, 1] = 9.0
    logits[0, 200] = 8.0
    routing.begin_token(1)
    routing.route_layer(0, logits, "decode")
    assert routing.resident.contains((0, 1)) and routing.resident.contains((0, 2))
    assert routing.resident.contains((0, 200))


def test_decode_token_cap_accumulates_across_layers() -> None:
    """decode の token 上限は層を跨いで累積する。救済（top-1 強制）を除き、1 token の読込みは token_cap を超えない。"""
    routing, _ = _routing(capacity=200, policy=DynamicPolicy(threshold=0.0001, token_cap=3, layer_cap=2))
    routing.begin_token(1)
    for layer in range(3):
        logits = torch.zeros(1, EXPERTS)
        logits[0, 300:310] = torch.linspace(5.0, 4.0, 10)
        routing.route_layer(layer, logits, "decode")
    forced = routing.stats.forced
    assert routing.stats.loads <= 3 + forced  # 上限 3 に、救済の top-1 だけが上乗せされうる
    assert routing._used[0] == routing.stats.loads


def test_prefill_has_no_token_cap_and_loads_per_chunk() -> None:
    """prefill は chunk 単位で、token 上限を使わず、需要の高い cache 外 expert を prefill_cap 個だけ読む。"""
    routing, _ = _routing(capacity=300, policy=DynamicPolicy(threshold=0.005, token_cap=16, layer_cap=2, prefill_cap=3))
    routing.begin_token(4)
    logits = torch.zeros(4, EXPERTS)
    logits[:, 400:404] = torch.tensor([4.0, 3.9, 3.8, 3.7])
    routing.route_layer(0, logits, "prefill")
    assert routing.stats.loads <= 3


def test_capacity_too_small_for_a_layer_pool_blocks_instead_of_silent_drop() -> None:
    """読込みに必要な枠が足りない（候補が無い）時は BLOCK する。黙って捨てない。"""
    routing, _ = _routing(capacity=1)
    routing.resident.fill([(0, 5)])
    logits = torch.zeros(1, EXPERTS)
    logits[0, 100:110] = torch.linspace(5.0, 4.0, 10)
    routing.begin_token(1)
    with pytest.raises(BlockError):
        routing.route_layer(0, logits, "decode")


def test_stats_document_counts_loads_bytes_forced_hit_and_dropped_mass() -> None:
    """観測の集計: 読込み数・byte（expert_bytes × 読込み数）・救済・hit・捨てた mass。"""
    routing, _ = _routing(capacity=40)
    routing.resident.fill([(0, 1)])
    logits = torch.zeros(1, EXPERTS)
    logits[0, 1] = 9.0
    logits[0, 200] = 8.0
    routing.begin_token(1)
    routing.route_layer(0, logits, "decode")
    doc = routing.stats.document()
    assert doc["loaded_experts"] == routing.stats.loads
    assert doc["loaded_bytes"] == routing.stats.loads * 16
    assert doc["hit_rate"] is None or 0.0 <= doc["hit_rate"] <= 1.0
    assert doc["dropped_mass"] >= 0.0
    assert doc["tokens"] == 1


def test_layer_and_expert_range_are_checked_by_the_resident() -> None:
    """層数が 48 でない置き場は BLOCK する（P2T の固定寸法）。"""
    dyn = DynamicResident(capacity=4, layers=2, experts=EXPERTS)
    with pytest.raises(BlockError):
        DynamicRouting(dyn, DynamicPolicy(), expert_bytes=0)


def test_route_is_numpy_compatible_and_deterministic_for_the_same_input() -> None:
    """同じ入力・同じ状態では同じ routing（決定的）。"""
    a, _ = _routing(capacity=60)
    b, _ = _routing(capacity=60)
    for r in (a, b):
        r.resident.fill([(0, e) for e in range(10)])
    logits = torch.from_numpy(np.random.default_rng(3).standard_normal((1, EXPERTS)).astype(np.float32))
    a.begin_token(1)
    b.begin_token(1)
    ra = a.route_layer(0, logits, "decode")
    rb = b.route_layer(0, logits, "decode")
    assert torch.equal(ra.ids, rb.ids) and torch.equal(ra.weights, rb.weights)


def test_document_splits_loads_by_phase_and_sums_to_the_total() -> None:
    """A29 後の速さの測定: 読込みを prefill と decode に分けて出す。各 phase の合計は全体と一致し、forward の行には入れない。"""
    routing, _ = _routing(capacity=300, policy=DynamicPolicy(threshold=0.005, token_cap=16, layer_cap=2, prefill_cap=3))
    routing.start_request()
    routing.begin_token(4)
    logits = torch.zeros(4, EXPERTS)
    logits[:, 400:404] = torch.tensor([4.0, 3.9, 3.8, 3.7])
    for layer in range(LAYERS):
        routing.route_layer(layer, logits, "prefill")
    routing.end_forward("prefill")
    for step in range(2):
        routing.begin_token(1)
        one = torch.zeros(1, EXPERTS)
        one[0, 200 + 10 * step:210 + 10 * step] = torch.linspace(5.0, 4.0, 10)
        for layer in range(LAYERS):
            routing.route_layer(layer, one, "decode")
        routing.end_forward("decode")
    doc = routing.document()
    phases = doc["by_phase"]
    assert set(phases) == {"prefill", "decode"}
    assert phases["prefill"]["forwards"] == 1 and phases["prefill"]["tokens"] == 4
    assert phases["decode"]["forwards"] == 2 and phases["decode"]["tokens"] == 2
    assert phases["prefill"]["loaded_experts"] > 0 and phases["decode"]["loaded_experts"] > 0
    assert phases["prefill"]["loaded_experts"] + phases["decode"]["loaded_experts"] == doc["routing_loaded_experts"]
    assert all("by_phase" not in f for f in doc["forwards"])
