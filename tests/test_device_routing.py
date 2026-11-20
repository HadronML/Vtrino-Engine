"""E-H12 段 1: device の検証 block の routing（固定 shape・host への読出しなし）が reference と bit 一致すること。

reference は `backends/reference/dynamic_block_route.block_route`（numpy の `plan_block` と torch の `refill_select`）。
入力は乱数の logits に、同点（量子化した logits）・尖った行（閾値以上の候補）・常駐も候補も無い行（救済）を混ぜる。
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pytest
import torch

from vtrino_engine.backends.reference.dynamic_block_route import block_route
from vtrino_engine.backends.torch_device.device_routing import DeviceBlockRoute, device_block_route
from vtrino_engine.routed.dynamic_types import BlockRoute, DynamicPolicy

E = 512


def _logits(rng: np.random.Generator, n: int, kind: str) -> torch.Tensor:
    """token×512 の mask 前 logits。kind で同点・尖り・平坦を作る。"""
    x = rng.normal(size=(n, E)).astype(np.float32)
    if kind == "ties":
        x = np.round(x * 2.0) / 2.0  # 多くの同点
    elif kind == "peaky":
        for j in range(n):
            hot = rng.choice(E, size=int(rng.integers(1, 6)), replace=False)
            x[j, hot] += rng.uniform(4.0, 9.0, size=len(hot)).astype(np.float32)
    elif kind == "flat":
        x *= 0.01  # 全 lane が閾値未満（常駐が無ければ救済）
    return torch.from_numpy(x)


def _resident(rng: np.random.Generator, count: int) -> tuple[int, ...]:
    return tuple(sorted(int(e) for e in rng.choice(E, size=count, replace=False))) if count else ()


def _check_equal(dev: DeviceBlockRoute, ref: BlockRoute) -> None:
    """device の結果を reference の BlockRoute と項目ごとに比べる（ids・weights は bit、整数は完全一致）。"""
    assert torch.equal(dev.ids, ref.ids)
    assert torch.equal(dev.weights, ref.weights)
    n = dev.ids.shape[0]
    token_loads = tuple(tuple(int(e) for e in row if e >= 0) for row in dev.token_loads.tolist())
    assert token_loads == ref.token_loads
    used = tuple(tuple(int(e) for e in row if e >= 0) for row in dev.used_ids.tolist())
    assert used == ref.used
    assert tuple(dev.used_out.tolist()) == ref.used_out
    assert tuple(bool(v) for v in dev.forced.tolist()) == ref.forced
    assert tuple(dev.added.tolist()) == ref.added
    assert tuple(dev.hits.tolist()) == ref.hits
    assert tuple(dev.misses.tolist()) == ref.misses
    assert tuple(dev.refilled.tolist()) == ref.refilled
    assert tuple(float(v) for v in dev.dropped.tolist()) == ref.dropped
    assert tuple(int(e) for e in torch.nonzero(dev.loads).flatten().tolist()) == ref.loads
    assert int(dev.n_loads) == len(ref.loads)
    assert tuple(tuple(bool(v) for v in row) for row in dev.keep.tolist()) == ref.keep
    assert tuple(tuple(int(e) for e in row) for row in dev.lanes.tolist()) == ref.lanes
    assert tuple(tuple(float(p) for p in row) for row in dev.lane_probs.double().tolist()) == ref.lane_probs
    np.testing.assert_allclose(dev.retention.tolist(), ref.retention, rtol=1e-12, atol=0)
    assert n == len(ref.used_out)


_POLICIES = [
    DynamicPolicy(),
    DynamicPolicy(selection="drop"),
    DynamicPolicy(threshold=0.02, token_cap=3, layer_cap=1),
    DynamicPolicy(threshold=0.0005, token_cap=5, layer_cap=3, selection="drop"),
    DynamicPolicy(threshold=0.0, token_cap=0, layer_cap=0),
]


@pytest.mark.parametrize(("semantics", "count_forced"), list(itertools.product(("union", "causal"), (True, False))))
@pytest.mark.parametrize("policy_index", range(len(_POLICIES)))
def test_device_block_route_is_bit_identical_to_the_reference(semantics: str, count_forced: bool, policy_index: int) -> None:
    """乱数の入力（B=1・2・4・8、常駐 0〜300、既使用 0〜token_cap+2）で reference と全項目一致。"""
    policy = _POLICIES[policy_index]
    rng = np.random.default_rng(1000 + policy_index * 10 + int(count_forced) + (5 if semantics == "causal" else 0))
    for case in range(24):
        n = (1, 2, 4, 8)[case % 4]
        kind = ("normal", "ties", "peaky", "flat")[(case // 4) % 4]
        resident = _resident(rng, int(rng.choice([0, 3, 40, 300])))
        used = tuple(int(u) for u in rng.integers(0, policy.token_cap + 3, size=n))
        raw = _logits(rng, n, kind)
        ref = block_route(raw, resident, used, policy, semantics=semantics, count_forced_in_used=count_forced)
        row = torch.zeros(E, dtype=torch.bool)
        if resident:
            row[list(resident)] = True
        errors = torch.zeros((), dtype=torch.int64)
        dev = device_block_route(raw, resident_row=row, used=torch.tensor(used, dtype=torch.int64), policy=policy,
                                 semantics=semantics, count_forced_in_used=count_forced, errors=errors)
        _check_equal(dev, ref)
        assert int(errors) == 0


def test_device_block_route_marks_non_finite_logits_instead_of_reading_them() -> None:
    """非有限の logits は host で即時に読まず、error 印に立てる（forward 末に BLOCK）。"""
    raw = torch.zeros((2, E))
    raw[1, 7] = float("nan")
    errors = torch.zeros((), dtype=torch.int64)
    device_block_route(raw, resident_row=torch.ones(E, dtype=torch.bool), used=torch.zeros(2, dtype=torch.int64),
                       policy=DynamicPolicy(), semantics="union", count_forced_in_used=True, errors=errors)
    assert int(errors) & 1


def _ops_of(fn: Any) -> list[tuple[str, tuple[tuple[int, ...], ...]]]:
    """fn の中で実行した aten 演算と出力の形の列（TorchDispatchMode で記録）。device を跨ぐ copy は名前に印を付ける。"""
    from torch.utils._python_dispatch import TorchDispatchMode

    trace: list[tuple[str, tuple[tuple[int, ...], ...]]] = []

    class _Rec(TorchDispatchMode):
        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            out = func(*args, **(kwargs or {}))
            name = str(func)
            target = (kwargs or {}).get("device")
            if name.startswith("aten._to_copy") and target is not None and args and torch.device(target) != args[0].device:
                name += "@cross_device"
            if name.startswith("aten.copy_") and len(args) > 1 and args[0].device != args[1].device:
                name += "@cross_device"
            shapes = tuple(tuple(t.shape) for t in (out if isinstance(out, (tuple, list)) else (out,)) if isinstance(t, torch.Tensor))
            trace.append((name, shapes))
            return out

    with _Rec():
        fn()
    return trace


# host への読出し・可変長の出力・device を跨ぐ copy（CUDA graph に入らない演算）
FORBIDDEN = ("_local_scalar_dense", "nonzero", "masked_select", "unique", "is_nonzero", "aten.equal", "@cross_device")


@pytest.mark.parametrize("semantics", ["union", "causal"])
@pytest.mark.parametrize("selection", ["refill", "drop"])
@pytest.mark.parametrize("n", [1, 4, 8])
def test_device_block_route_has_no_host_read_and_a_fixed_op_trace(semantics: str, selection: str, n: int) -> None:
    """host への読出し（item・nonzero・cpu 等）が 1 回も無く、入力の値（全 hit・読込み・救済）で演算の列と形が変わらない。

    演算の列と形が値に依らないことは、CUDA graph に入れられる（1 回 capture して再生できる）ことの CPU での代用の検査。
    """
    policy = DynamicPolicy(selection=selection)
    rng = np.random.default_rng(7)
    traces = []
    for kind, resident in (("normal", tuple(range(512))), ("peaky", _resident(rng, 30)), ("flat", ())):
        raw = _logits(rng, n, kind)
        row = torch.zeros(E, dtype=torch.bool)
        if resident:
            row[list(resident)] = True
        used = torch.zeros(n, dtype=torch.int64)
        errors = torch.zeros((), dtype=torch.int64)

        def run(raw: torch.Tensor = raw, row: torch.Tensor = row, used: torch.Tensor = used, errors: torch.Tensor = errors) -> None:
            device_block_route(raw, resident_row=row, used=used, policy=policy, semantics=semantics,
                               count_forced_in_used=True, errors=errors)

        trace = _ops_of(run)
        bad = [op for op, _ in trace if any(word in op for word in FORBIDDEN)]
        assert not bad, bad
        traces.append(trace)
    assert traces[0] == traces[1] == traces[2]


@pytest.mark.parametrize("selection", ["refill", "drop"])
def test_device_routing_and_touch_commit_run_on_the_meta_device(selection: str) -> None:
    """meta device（値を持たない）で routing と block 末の touch が最後まで走る＝値に依る host の読出し・可変長の形が無い。"""
    from vtrino_engine.backends.torch_device.device_routing import DeviceLRU

    meta = torch.device("meta")
    for semantics in ("union", "causal"):
        for n in (1, 8):
            out = device_block_route(torch.empty(n, E, device=meta), resident_row=torch.empty(E, dtype=torch.bool, device=meta),
                                     used=torch.empty(n, dtype=torch.int64, device=meta), policy=DynamicPolicy(selection=selection),
                                     semantics=semantics, count_forced_in_used=True,
                                     errors=torch.zeros((), dtype=torch.int64, device=meta))
            assert out.ids.shape == (n, 10) and out.token_loads.shape == (n, 3) and out.loads.shape == (E,)
    lru = DeviceLRU(meta)
    lru.touch_commit(torch.empty(8, 48, 10, dtype=torch.int64, device=meta), 5)


def test_touch_commit_equals_the_ordered_dict_move_to_end_sequence() -> None:
    """読込みの無い block の device の touch は、OrderedDict の move_to_end を事象の順に行った並びと同じ（採用 2/3、空き lane あり）。"""
    from collections import OrderedDict

    from vtrino_engine.backends.torch_device.device_routing import DeviceLRU
    from vtrino_engine.routed.dynamic import DynamicResident

    rng = np.random.default_rng(3)
    res = DynamicResident(900, 48, E)
    keys = [(layer, int(e)) for layer in range(48) for e in rng.choice(E, size=18, replace=False)]
    res.fill([keys[i] for i in rng.permutation(len(keys))])
    lru = DeviceLRU(torch.device("cpu"))
    lru.push(res)
    expect: OrderedDict[tuple[int, int], None] = OrderedDict((k, None) for k in res.order())
    used = torch.full((3, 48, 10), -1, dtype=torch.int64)
    for j in range(3):
        for layer in range(48):
            mine = [e for (lay, e) in keys if lay == layer]
            pick = rng.choice(mine, size=int(rng.integers(1, 11)), replace=False)
            used[j, layer, : len(pick)] = torch.from_numpy(pick.astype(np.int64))
            if j < 2:
                for e in pick:
                    expect.move_to_end((layer, int(e)))
    lru.touch_commit(used, 2)
    order, touches = lru.order()
    assert order == list(expect)
    assert touches == int((used[:2] >= 0).sum())
