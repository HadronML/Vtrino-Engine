"""E-H10: 2 段 cache の 1 つの加算器（pair 表に両段の down 出力を集め、ID 昇順の combine で BF16 へ 1 回だけ丸める）。

- `subset_plan`: 計画を expert の部分集合（GPU 段）に絞る。pair 番号・token の加算順・畳んだ重みは元の計画のまま。
- `assignments_of`: RAM 段の expert の割当て（expert ID 昇順、計算に入る lane だけ）を C kernel の形で作る。
- 段の割当を変えても、pair 表を combine した出力は融合の模倣（全段 1 回）・参照と bit 一致する（CPU の模倣）。
- RAM 段を C kernel の pair 出力で埋めた場合も、全 RAM なら C kernel の FP32 加算（routed_moe_raw）と bit 一致し、
  参照との差は C kernel の既存の許容（test_cpu_native と同じ式）に収まる。
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tests.test_torch_device_routed_fused import H, I, _expert, _route
from vtrino_engine.backends.base import Route
from vtrino_engine.backends.cpu import native
from vtrino_engine.backends.reference.ops import BF, ReferenceBackend
from vtrino_engine.backends.torch_device.routed_fused import (
    TOP_K,
    FusedRouted,
    assignments_of,
    combine_pairs,
    emulate_pairs,
    layout_sequential,
    native_layout,
    pack_expert_bytes,
    plan_routed,
    subset_plan,
)

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def moe() -> Iterator[native.NativeMoE]:
    """共有の NativeMoE（lib が無ければ作る）。"""
    if not Path(native.__file__).with_name(native.LIB_NAME).is_file():
        native.build()
    shared = native.NativeMoE.shared()
    yield shared
    shared.set_path(shared.auto_path)


def _dynamic_case(seed: int, tokens: int, pool: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[int, dict[str, torch.Tensor]]]:
    """動的 cache の route（重み 0 の filler の重複 lane を含む）と expert。"""
    gen = torch.Generator().manual_seed(seed)
    experts = {e: _expert(gen, H, I) for e in range(pool)}
    x = (torch.randn((tokens, H), generator=gen) * 0.3).to(BF)
    ids_rows, rw_rows = [], []
    for _t in range(tokens):
        kept = torch.randperm(pool, generator=gen)[:7].tolist()
        raw = torch.softmax(torch.randn(10, generator=gen), dim=-1)
        row_w = raw.clone()
        row_w[7:] = 0.0
        row_w[:7] = row_w[:7] / row_w[:7].sum()
        ids_rows.append(kept + [kept[0]] * 3)
        rw_rows.append(row_w.tolist())
    return x, torch.tensor(ids_rows, dtype=torch.int64), torch.tensor(rw_rows, dtype=torch.float32), experts


def _rows(experts: dict[int, dict[str, torch.Tensor]], order: tuple[int, ...]) -> torch.Tensor:
    """expert の bytes 行（行 = order の位置）。"""
    layout = layout_sequential(hidden=H, inter=I)
    return torch.stack([pack_expert_bytes(experts[e], layout) for e in order])


def _two_tier(x: torch.Tensor, ids: torch.Tensor, rw: torch.Tensor, experts: dict[int, dict[str, torch.Tensor]],
              gpu: set[int]) -> torch.Tensor:
    """GPU 段（gpu の expert）と RAM 段（残り）を別々に pair 表へ書き、1 回の combine で丸める（両段とも模倣の式）。"""
    layout = layout_sequential(hidden=H, inter=I)
    plan = plan_routed(ids.tolist(), rw.tolist())
    pairs = torch.zeros((len(ids) * TOP_K, H), dtype=BF)
    for part in (gpu, set(plan.experts) - gpu):
        sub = subset_plan(plan, part)
        if sub.experts:
            got = emulate_pairs(x, sub, layout, _rows(experts, sub.experts), CPU)
            live = [p for p in sub.row_pair if p >= 0]
            pairs[live] = got[live]
    return combine_pairs(plan, pairs, rw)


def test_subset_plan_keeps_pair_numbers_order_and_folded_weights() -> None:
    """部分計画は、残した expert の block だけを持ち、pair 番号・token の slot の並び・畳んだ重みは元のまま。"""
    _x, ids, rw, _e = _dynamic_case(3, 5, 14)
    plan = plan_routed(ids.tolist(), rw.tolist())
    keep = set(plan.experts[::2])
    sub = subset_plan(plan, keep)
    assert sub.experts == tuple(sorted(keep))
    assert set(sub.block_expert) == keep
    assert sub.token_slots == plan.token_slots and sub.folded_weights == plan.folded_weights
    kept_pairs = sorted(p for b, e in enumerate(plan.block_expert) if e in keep for p in plan.row_pair[b * 16:(b + 1) * 16] if p >= 0)
    assert sorted(p for p in sub.row_pair if p >= 0) == kept_pairs
    for p in kept_pairs:
        assert sub.row_pair[sub.pair_row[p]] == p
    empty = subset_plan(plan, set())
    assert empty.blocks == 0 and empty.experts == ()


def test_assignments_cover_the_live_lanes_of_the_chosen_experts_in_id_order() -> None:
    """割当ては expert ID 昇順で、計算に入る lane（畳んだ重複を除く）だけ。tok は pair // 10。"""
    _x, ids, rw, _e = _dynamic_case(4, 4, 12)
    plan = plan_routed(ids.tolist(), rw.tolist())
    ram = tuple(plan.experts[1::2])
    start, tok, pair = assignments_of(plan, ram)
    assert start.dtype == tok.dtype == pair.dtype == np.int32
    assert len(start) == len(ram) + 1 and start[0] == 0
    for k, e in enumerate(ram):
        lanes = pair[start[k]:start[k + 1]].tolist()
        assert lanes == sorted(lanes)
        for p in lanes:
            assert int(ids.reshape(-1)[p]) == e
        live = [p for b, be in enumerate(plan.block_expert) if be == e for p in plan.row_pair[b * 16:(b + 1) * 16] if p >= 0]
        assert lanes == sorted(live)
    assert (tok == pair // TOP_K).all()


@pytest.mark.parametrize("tokens", [1, 4, 8])
def test_any_split_into_tiers_is_bit_exact_to_the_fused_emulation_and_reference(tokens: int) -> None:
    """GPU 段の割合（0・一部・全部・ランダム）を変えても、1 つの加算器の出力は融合の模倣・参照と bit 一致（配置に依らない）。"""
    x, ids, rw, experts = _dynamic_case(20 + tokens, tokens, 16)
    ref = ReferenceBackend("cpu").routed_moe(x, Route(ids, rw), experts, {e: e for e in experts})
    plan = plan_routed(ids.tolist(), rw.tolist())
    whole = FusedRouted(plan, layout_sequential(hidden=H, inter=I), CPU)
    whole.run_blocks(x, _rows(experts, plan.experts), plan.row_of_block())
    fused = whole.combine(rw)
    assert torch.equal(fused, ref)
    rng = np.random.default_rng(tokens)
    splits = [set(), set(plan.experts), set(plan.experts[: len(plan.experts) // 5]), set(plan.experts[::2])]
    splits += [{e for e in plan.experts if rng.random() < 0.5} for _ in range(3)]
    for gpu in splits:
        got = _two_tier(x, ids, rw, experts, gpu)
        assert torch.equal(got.view(torch.int16), ref.view(torch.int16)), sorted(gpu)


def test_ram_pairs_from_the_c_kernel_combine_to_its_own_fp32_sum(moe: native.NativeMoE) -> None:
    """全 RAM（C kernel の pair）を combine すると、C kernel の FP32 加算（routed_moe_raw）と bit 一致する。"""
    gen = torch.Generator().manual_seed(8)
    pool, tokens = 12, 3
    experts = {e: _expert(gen, H, I) for e in range(pool)}
    x = (torch.randn((tokens, H), generator=gen) * 0.3).to(BF)
    ids, rw = _route(gen, tokens, pool)
    layout = layout_sequential(hidden=H, inter=I)
    plan = plan_routed(ids.tolist(), rw.tolist())
    buf = _rows(experts, tuple(range(pool))).numpy()
    bases = np.array([buf[e].ctypes.data for e in range(pool)], np.uint64)
    start, tok, pair = assignments_of(plan, plan.experts)
    host = moe.routed_pairs_raw(x, bases[list(plan.experts)], start, tok, pair, native_layout(layout), pairs=tokens * TOP_K)
    got = combine_pairs(plan, torch.from_numpy(host).to(BF), rw)
    want = moe.routed_moe_raw(x, ids.numpy(), rw.numpy(), bases, native_layout(layout))
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))


def test_mixed_c_kernel_and_emulated_pairs_stay_within_the_c_kernel_tolerance(moe: native.NativeMoE) -> None:
    """GPU 段（模倣）と RAM 段（C kernel）を混ぜた出力と参照の差は、C kernel の既存の許容（BF16 の 2 ulp 相当）に収まる。"""
    x, ids, rw, experts = _dynamic_case(41, 4, 16)
    layout = layout_sequential(hidden=H, inter=I)
    plan = plan_routed(ids.tolist(), rw.tolist())
    ref = ReferenceBackend("cpu").routed_moe(x, Route(ids, rw), experts, {e: e for e in experts}).float()
    gpu = set(plan.experts[::2])
    pairs = torch.zeros((len(ids) * TOP_K, H), dtype=BF)
    sub = subset_plan(plan, gpu)
    got_gpu = emulate_pairs(x, sub, layout, _rows(experts, sub.experts), CPU)
    live = [p for p in sub.row_pair if p >= 0]
    pairs[live] = got_gpu[live]
    ram = tuple(e for e in plan.experts if e not in gpu)
    buf = _rows(experts, tuple(range(16))).numpy()
    bases = np.array([buf[e].ctypes.data for e in range(16)], np.uint64)
    start, tok, pair = assignments_of(plan, ram)
    host = moe.routed_pairs_raw(x, bases[list(ram)], start, tok, pair, native_layout(layout), pairs=len(ids) * TOP_K)
    pairs[pair.tolist()] = torch.from_numpy(host[pair]).to(BF)
    got = combine_pairs(plan, pairs, rw).float()
    scale = torch.zeros_like(ref)
    full = emulate_pairs(x, plan, layout, _rows(experts, plan.experts), CPU).float()
    w = torch.tensor(plan.folded_weights, dtype=torch.float32)
    for t in range(len(ids)):
        for s in range(TOP_K):
            scale[t] += full[t * TOP_K + s].abs() * w[t, s]
    tol = 1e-2 + 1e-2 * ref.abs() + 2.0**-6 * scale
    assert float(((got - ref).abs() / tol).max()) <= 1.0
