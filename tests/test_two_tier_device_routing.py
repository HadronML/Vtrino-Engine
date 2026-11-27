"""E-H13 (2): 2 段 cache（gpu_slots）と device routing（check）の組合せの CPU 検査（設計 design-H13.md §2）。

- `DeviceSlotMirror.row_table`（device の slot → row の表、GPU 段の外は −1）は、place・vacate・予備・retier の後で host の
  対応（`_row_of`）と一致し、アドレスは変わらない（graph が読む）。
- 層の routing の graph の中の計画（2 段 cache 版）は slot の表を row の表で引き直し、使う expert のうち RAM 段・GPU 段の数を
  数える（`tier_rows`・`tier_counts`）。全て GPU 段の層の計画は、row の buffer で host の計画と bit 一致する（模倣）。
- check の読出し（層ごとに 1 回）に段の数を載せる。RAM 段のある層は計画を返さない（backend は E-H10 の host の計画へ）。
- optimistic と 2 段 cache は BLOCK のまま。2 段 cache で graph の計画が無い時の device の計画（slot を row として読む）は BLOCK。
- Engine（CPU の代用 device、融合なし＝全層が E-H10 の経路）: check の 2 段 cache は host routing の 2 段 cache と token・観測・
  LRU・段の計上が一致する。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tests.test_device_dynamic import L, _logits, _resident
from tests.test_device_route_graphs import INDEX, _graphs
from tests.test_reference_loader import _write_distribution
from tests.test_torch_device_gpu_segment_mirror import _bytes, _setup, _utility
from vtrino_engine.backends.torch_device.device_dynamic import DeviceDynamicRouting
from vtrino_engine.backends.torch_device.device_plan import device_plan, tier_counts, tier_rows
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.dynamic_types import DynamicPolicy

E = 512


def _same_table(mirror: Any) -> None:
    want = torch.full((mirror.resident.physical_slots,), -1, dtype=torch.int64)
    for slot, row in mirror._row_of.items():
        want[slot] = row
    assert torch.equal(mirror.row_table.cpu(), want)


def test_row_table_follows_the_mirror() -> None:
    """place・追い出し・予備の読込みと常駐への install・block 末の破棄・retier の各操作の後で、row の表が host の対応と一致する。"""
    r, mirror, seg, _stage = _setup(2, _utility([(0, 1), (1, 3)]), cache=4, reserve=4)
    ptr = mirror.row_table.data_ptr()
    _same_table(mirror)
    for key in [(0, 0), (0, 1), (1, 3), (1, 2)]:
        r.admit(key)
        _same_table(mirror)
    r.admit((0, 5))  # (0, 0) を追い出す（RAM 段）
    r.admit((0, 6))  # (0, 1) を追い出す（GPU 段の row が空く）
    _same_table(mirror)
    r.begin_reserve(2)
    r.reserve_keys([(0, 1), (1, 4)])
    _same_table(mirror)
    r.install_reserved((0, 1), at_head=False)
    r.end_reserve()
    _same_table(mirror)
    seg.end_turn()
    seg.begin_turn(_utility([(1, 2), (0, 6)]))
    mirror.retier()
    _same_table(mirror)
    assert mirror.row_table.data_ptr() == ptr
    assert mirror.promoted + mirror.demoted > 0  # retier が実際に段を入れ替えた（表の一括書込みを通った）


def test_one_tier_mirror_has_no_row_table() -> None:
    """2 段 cache でない鏡（row = slot）は row の表を持たない（graph の計画は slot をそのまま使う）。"""
    from tests.test_torch_device_two_tier_mirror import _Stage as _FakeStage
    from vtrino_engine.backends.torch_device.device_slots import DeviceSlotMirror
    from vtrino_engine.routed.dynamic import DynamicResident

    r = DynamicResident(capacity=4, layers=2, experts=8, loader=_bytes, expert_bytes=8)
    mirror = DeviceSlotMirror(r, _FakeStage(4, 8))  # type: ignore[arg-type]
    assert mirror.row_table is None


def _route(rng: np.random.Generator, n: int) -> tuple[Any, Any]:
    from tests.test_device_plan import _route as plan_route

    return plan_route(rng, n)


@pytest.mark.parametrize("n", [1, 4, 8])
def test_tier_rows_and_counts(n: int) -> None:
    """row の表で引き直した計画の行は GPU 段の row、RAM 段・非常駐は −1。段の数は使う expert（相異なる ids）の分け方。"""
    rng = np.random.default_rng(n)
    for _ in range(20):
        ids, w = _route(rng, n)
        used = sorted({int(e) for e in ids.reshape(-1).tolist()})
        slots = torch.full((E,), -1, dtype=torch.int64)
        slots[torch.tensor(used)] = torch.from_numpy(rng.permutation(300)[: len(used)].astype(np.int64))
        table = torch.full((320,), -1, dtype=torch.int64)
        gpu = [e for e in used if rng.random() < 0.5]
        for i, e in enumerate(gpu):
            table[int(slots[e])] = 7 + i
        rows = tier_rows(slots, table)
        assert [int(rows[e]) for e in range(E)] == [7 + gpu.index(e) if e in gpu else -1 for e in range(E)]
        plan = device_plan(ids, w, rows)
        assert tier_counts(plan.experts, rows).tolist() == [len(used) - len(gpu), len(gpu)]


@pytest.mark.parametrize("tokens", [1, 4, 8])
def test_all_gpu_tier_plan_on_the_row_buffer_is_bit_identical_to_the_host_two_tier_plan(tokens: int) -> None:
    """全て GPU 段の層: row の表で作った device の計画で row の buffer を読む計算（模倣）が、host の計画（集めた行）と bit 一致する。"""
    from tests.test_torch_device_routed_fused import H, I
    from tests.test_two_tier_pairs import _dynamic_case, _rows
    from vtrino_engine.backends.torch_device.device_plan import emulate_planned
    from vtrino_engine.backends.torch_device.routed_fused import (
        combine_pairs,
        emulate_pairs,
        layout_sequential,
        pack_expert_bytes,
        plan_routed,
    )

    x, ids, rw, experts = _dynamic_case(tokens, tokens, 14)
    layout = layout_sequential(hidden=H, inter=I)
    plan = plan_routed(ids.tolist(), rw.tolist())
    expect = combine_pairs(plan, emulate_pairs(x, plan, layout, _rows(experts, plan.experts), torch.device("cpu")), rw)
    rng = np.random.default_rng(tokens)
    width = int(pack_expert_bytes(experts[0], layout).shape[0])
    rows_n = 24
    buffer = torch.from_numpy(rng.integers(0, 256, size=(rows_n, width), dtype=np.uint8))
    slots = torch.full((E,), -1, dtype=torch.int64)
    table = torch.full((200,), -1, dtype=torch.int64)
    for e, s, row in zip(sorted(experts), rng.permutation(200), rng.permutation(rows_n), strict=False):
        slots[e] = int(s)
        table[int(s)] = int(row)
        buffer[int(row)] = pack_expert_bytes(experts[e], layout)
    rows = tier_rows(slots, table)
    dplan = device_plan(ids, rw, rows)
    assert tier_counts(dplan.experts, rows).tolist() == [0, len(plan.experts)]
    assert torch.equal(emulate_planned(x, dplan, layout, buffer), expect)


def _tiered_plan_fn(table: Any) -> Any:
    def plan_fn(ids: Any, weights: Any, slots: Any) -> tuple[Any, ...]:
        rows = tier_rows(slots, table)
        p = device_plan(ids, weights.float(), rows)
        return (*(getattr(p.index, name) for name in INDEX), p.weights, tier_counts(p.experts, rows))

    return plan_fn


def test_check_read_carries_the_tiers_in_one_read() -> None:
    """tiers を結んだ check: 層ごとの読出しは 1 回のまま（layer_checks == 層数×block）。RAM 段のある層は計画を返さず、
    全て GPU 段で読込みの無い層は計画を返す。段の数は直前の層の値として読める。"""
    policy = DynamicPolicy()
    reserve = (policy.token_cap + L) * 8
    resident = _resident(1200, reserve, 3)
    dev = DeviceDynamicRouting(resident, policy, device="cpu", miss_mode="check")
    table = torch.full((resident.physical_slots,), -1, dtype=torch.int64)
    rng = np.random.default_rng(5)
    gpu_layers = set(range(0, L, 2))  # 偶数の層の常駐は全て GPU 段、奇数の層は全て RAM 段
    for layer in gpu_layers:
        for e in resident.resident_ids(layer):
            table[resident.slot_of((layer, e))] = int(rng.integers(0, 1000))
    dev.attach(graphs=_graphs(), plan_fn=_tiered_plan_fn(table), tiers=True)
    dev.start_request()
    blocks = planned = ram_layers = 0
    for _ in range(3):
        size = int(rng.choice([1, 4]))
        dev.begin_block(size, semantics="union")
        blocks += 1
        for layer in range(L):
            route = dev.route_block_layer(layer, _logits(rng, size, np.array(resident.resident_ids(layer)), all_hit=True))
            dev.await_block_loads()
            got = dev.planned_for(layer, route.ids)
            loads = int(dev._stacks[size].fields["n_loads"][layer])
            got_layer, n_ram, n_gpu = dev.layer_tiers
            assert got_layer == layer and n_ram + n_gpu > 0
            if layer in gpu_layers and not loads:
                assert n_ram == 0 and got is not None
                assert len(got) == len(INDEX) + 1  # 段の数は計画から外す
                planned += 1
            elif layer not in gpu_layers:
                assert n_ram > 0 and n_gpu == 0 and got is None
                ram_layers += 1
        if dev.resolve_forward(None):
            dev.abort_block()
            continue
        dev.commit_block(size)
        dev.end_forward("decode")
    assert planned > 0 and ram_layers > 0
    assert dev.host_reads["layer_checks"] == L * blocks


def test_optimistic_cannot_take_the_tiers() -> None:
    policy = DynamicPolicy()
    dev = DeviceDynamicRouting(_resident(1200, (policy.token_cap + L) * 8, 3), policy, device="cpu", miss_mode="optimistic")
    with pytest.raises(BlockError, match="two-tier"):
        dev.attach(graphs=None, plan_fn=_tiered_plan_fn(torch.zeros(1, dtype=torch.int64)), tiers=True)


def test_planned_without_a_graph_plan_blocks_in_the_two_tier_cache() -> None:
    """2 段 cache の backend は、graph の計画が無い層で device の計画（slot を row として読む）へ進まない（BLOCK）。"""
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend

    backend = TorchDeviceBackend("cpu", device_slots=True, gpu_slots=4, device_routing="check")

    class _Routing:
        block_open = True

        def planned_for(self, layer: int, ids: Any) -> None:
            return None

    backend._dev_routing = _Routing()
    backend._segment = object()  # type: ignore[assignment]
    backend._transfers = object()  # type: ignore[assignment]
    with pytest.raises(BlockError, match="two-tier"):
        backend._device_routed_planned(torch.zeros(1, 8), torch.zeros(1, 10, dtype=torch.int64), torch.zeros(1, 10), layer=0)


# ---- Engine（CPU の代用 device）---------------------------------------------------------------

TURN_CONFIG: dict[str, Any] = {"turn_store_max_records": 8, "max_total_tokens": 8192, "max_output_tokens": 6}
BUDGET = 480


def _engine(root: Path, sha: str, gpu_slots: int, routing: str) -> Any:
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
    from vtrino_engine.engine import Engine, EngineConfig

    backend = TorchDeviceBackend("cpu", device_slots=True, gpu_slots=gpu_slots, ram_tier_kernel="torch", device_routing=routing)
    return Engine.from_distribution(root, manifest_sha256=sha, config=EngineConfig(
        p2t_budget_slots=BUDGET, speculative=None, **TURN_CONFIG), backend=backend)


@pytest.mark.parametrize("gpu_slots", [0, BUDGET // 2, BUDGET])
def test_engine_two_tier_check_matches_host_routing(tmp_path: Path, gpu_slots: int) -> None:
    """2 段 cache の Engine を check の device routing で回しても、host routing の 2 段 cache と token・観測（dynamic）・LRU・
    段の計上（tier_counts）・段の入替えが一致する（2 turn、2 turn 目は前の turn の LRU から始まり、段を選び直す）。"""
    from tests.test_device_dynamic_engine import GREEDY
    from vtrino_engine.engine import toy_geometry

    _, sha = _write_distribution(tmp_path, toy_geometry(), budget=BUDGET)
    host = _engine(tmp_path, sha, gpu_slots, "host")
    dev = _engine(tmp_path, sha, gpu_slots, "check")
    assert dev.routing_receipt["routing"] == "device_check"
    msgs = [{"role": "user", "content": "hi"}]
    for turn in range(2):
        a = host.generate(msgs, sampling=GREEDY, max_tokens=6, stop=(), request_id=f"tt-host-{turn}")
        b = dev.generate(msgs, sampling=GREEDY, max_tokens=6, stop=(), request_id=f"tt-dev-{turn}")
        assert a.generated == b.generated
        assert a.p2t.dynamic == b.p2t.dynamic and a.p2t.dynamic
        assert host.residency.snapshot() == dev.residency.snapshot()
        assert host.backend.tier_counts == dev.backend.tier_counts
        assert host.backend.tier_moves == dev.backend.tier_moves
    assert dev.dynamic.host_commits + dev.dynamic.device_commits > 0
