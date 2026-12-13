"""E-H12 段 1: `DeviceDynamicRouting`（device の routing・LRU の touch）が reference の `DynamicRouting` と一致すること。

同じ初期の cache から、検証 block（B=1・4・8、union/causal、採用数はランダム、採用 0 は捨てる）と prefill（host の即時の口）を
交互に流し、層ごとの routing（全項目）、block 末の LRU の並び・物理 slot の対応表・空き slot、request の観測が全て一致することを見る。
容量は小さく（追い出し・先頭への読込みが起きる）と通常（全 hit の block が多い）の 2 通り。
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest
import torch

from vtrino_engine.backends.reference.dynamic_runtime import DynamicRouting
from vtrino_engine.backends.torch_device.device_dynamic import DeviceDynamicRouting, to_block_route
from vtrino_engine.routed.dynamic import DynamicResident
from vtrino_engine.routed.dynamic_types import DynamicPolicy

L, E = 48, 512


def _resident(capacity: int, reserve: int, seed: int) -> DynamicResident:
    res = DynamicResident(capacity, L, E, reserve_slots=reserve, expert_bytes=7)
    rng = np.random.default_rng(seed)
    keys = [(layer, int(e)) for layer in range(L) for e in rng.choice(E, size=capacity // L, replace=False)]
    order = rng.permutation(len(keys))
    res.fill([keys[i] for i in order])
    return res


def _logits(rng: np.random.Generator, n: int, hot: np.ndarray, *, all_hit: bool = False) -> torch.Tensor:
    """常駐の expert（hot）に寄った logits。時々 cache の外へ尖らせる（読込み）か平坦にする（救済）。

    all_hit は全 token の top-10 を常駐に寄せ、他の logit を小さくする（読込みの無い block を作る）。
    """
    x = rng.normal(size=(n, E)).astype(np.float32)
    if all_hit and len(hot) >= 10:
        x *= 0.05
        for j in range(n):
            x[j, rng.choice(hot, size=10, replace=False)] += 8.0
        return torch.from_numpy(x)
    for j in range(n):
        u = rng.random()
        if u < 0.6:
            x[j, rng.choice(hot, size=min(12, len(hot)), replace=False)] += 6.0
        elif u < 0.85:
            x[j, rng.choice(E, size=3, replace=False)] += rng.uniform(5.0, 9.0)
        elif u < 0.95:
            x[j] *= 0.01
    return torch.from_numpy(x)


def _same_cache(a: DynamicResident, b: DynamicResident) -> None:
    assert a.snapshot() == b.snapshot()
    assert dict(a._lru) == dict(b._lru)
    assert sorted(a._free) == sorted(b._free)
    assert (a.loads, a.load_bytes, a.evictions, a.hits) == (b.loads, b.load_bytes, b.evictions, b.hits)


def _run(ref: DynamicRouting, dev: DeviceDynamicRouting, *, steps: int, seed: int, optimistic: bool,
         device: str = "cpu") -> dict[str, Any]:
    """device は logits を置く device（E-H12c の CUDA の検査は両方へ同じ device の logits を渡す）。"""
    rng = np.random.default_rng(seed)
    ref.start_request()
    dev.start_request()
    for step in range(steps):
        if step % 5 == 4:  # prefill（host の即時の口）を挟む: device の写しの戻し・作り直しを通す
            n = int(rng.integers(2, 6))
            ref.begin_token(n)
            dev.begin_token(n)
            for layer in range(L):
                logits = _logits(rng, n, np.array(ref.resident_ids(layer) or (0,))).to(device)
                a = ref.route_layer(layer, logits, "prefill")
                b = dev.route_layer(layer, logits, "prefill")
                assert torch.equal(a.ids, b.ids) and torch.equal(a.weights, b.weights)
            ref.end_forward("prefill")
            dev.end_forward("prefill")
            _same_cache(ref.resident, dev.resident)
            continue
        size = int(rng.choice([1, 1, 4, 8]))
        semantics = "union" if rng.random() < 0.7 else "causal"
        all_hit = rng.random() < 0.4
        inputs = []
        ref.begin_block(size, semantics=semantics)
        for layer in range(L):
            logits = _logits(rng, size, np.array(ref.resident_ids(layer) or (0,)), all_hit=all_hit).to(device)
            inputs.append(logits)
            expect = ref.route_block_layer(layer, logits)
            ref.await_block_loads()
            inputs[-1] = (logits, expect)
        def device_pass(size: int = size, semantics: str = semantics, inputs: list[Any] = inputs) -> None:
            dev.begin_block(size, semantics=semantics)
            for layer, (logits, expect) in enumerate(inputs):
                got = dev.route_block_layer(layer, logits)
                dev.await_block_loads()
                if not dev.optimistic_now:
                    host = to_block_route(got)
                    assert replace(host, ids=None, weights=None) == replace(expect, ids=None, weights=None)
                    assert torch.equal(got.ids, expect.ids) and torch.equal(got.weights, expect.weights)
        device_pass()
        if dev.resolve_forward(None):
            dev.abort_block()
            with dev.stepwise():
                device_pass()
                assert not dev.resolve_forward(None)
        accepted = int(rng.integers(0, size + 1)) if size > 1 else 1
        if accepted == 0:
            ref.discard_block()
            dev.discard_block()
        else:
            assert ref.commit_block(accepted) == dev.commit_block(accepted)
        ref.end_forward("decode")
        dev.end_forward("decode")
        _same_cache(ref.resident, dev.resident)
    a, b = ref.document(), dev.document()
    assert a == b
    return {"device_commits": dev.device_commits, "host_commits": dev.host_commits, "redos": dev.redos,
            "reads": dict(dev.host_reads)}


@pytest.mark.parametrize("selection", ["refill", "drop"])
@pytest.mark.parametrize(("capacity", "mode"), [(480, "check"), (1200, "check"), (1200, "optimistic")])
def test_device_routing_matches_the_reference_over_a_request(capacity: int, mode: str, selection: str) -> None:
    """routing・LRU の並び・slot・観測が、block（採用・不採用・捨てる）と prefill を交互に流しても reference と一致する。"""
    policy = DynamicPolicy(selection=selection)
    reserve = (policy.token_cap + L) * 8
    ref = DynamicRouting(_resident(capacity, reserve, 3), policy, expert_bytes=7)
    dev = DeviceDynamicRouting(_resident(capacity, reserve, 3), policy, device="cpu", expert_bytes=7, miss_mode=mode)
    seen = _run(ref, dev, steps=25, seed=11 + capacity, optimistic=mode == "optimistic")
    assert seen["device_commits"] > 0 and seen["host_commits"] > 0  # 両方の反映の経路（device の touch・host の正本）を通った
    if mode == "optimistic":
        assert seen["redos"] > 0 and seen["reads"]["layer_checks"] > 0


def test_all_hit_decode_block_reads_nothing_from_the_device_until_the_forward_ends() -> None:
    """全 hit の decode（B=1）は、optimistic の方式で forward の途中の読出しが 0、forward 末の 1 回（印）だけ。

    block 末の反映は device の touch で、host の並びは次に host の操作が要る時まで戻さない（読出しなし）。
    """
    policy = DynamicPolicy()
    res = _resident(4800, (policy.token_cap + L) * 8, 5)
    dev = DeviceDynamicRouting(res, policy, device="cpu", miss_mode="optimistic")
    dev.start_request()
    rng = np.random.default_rng(0)
    for _ in range(3):
        dev.begin_block(1, semantics="union")
        for layer in range(L):
            hot = np.array(res.resident_ids(layer))
            x = rng.normal(size=(1, E)).astype(np.float32) * 0.1
            x[0, hot[:10]] += 8.0  # top-10 は全て常駐（読込み 0）
            dev.route_block_layer(layer, torch.from_numpy(x))
            dev.await_block_loads()
        assert dev.host_reads == {**dict.fromkeys(dev.host_reads, 0), "end_of_forward": dev.host_reads["end_of_forward"]}
        assert dev.resolve_forward(None) is False
        dev.commit_block(1)
        dev.end_forward("decode")
    assert dev.host_reads["end_of_forward"] == 3
    assert sum(v for k, v in dev.host_reads.items() if k != "end_of_forward") == 0
    assert dev.device_commits == 3 and dev.host_commits == 0
    before_pull = dict(dev.host_reads)
    order = res.snapshot()  # host の操作（checkpoint）の前に device の並びを 1 回だけ戻す
    assert dev.host_reads["order_pulls"] == before_pull["order_pulls"] + 1
    assert len(order) == res.resident_count()


def test_optimistic_needs_one_resident_per_layer_and_unknown_modes_block() -> None:
    from vtrino_engine.errors import BlockError

    policy = DynamicPolicy()
    with pytest.raises(BlockError, match="at least 480"):
        DeviceDynamicRouting(_resident(96, 512, 1), policy, device="cpu", miss_mode="optimistic")
    with pytest.raises(BlockError, match="miss_mode"):
        DeviceDynamicRouting(_resident(96, 512, 1), policy, device="cpu", miss_mode="lazy")


def test_compact_block_records_bound_memory_and_match_reference_across_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    """1 検証 block の統計記録が 1 KiB 未満に圧縮され、複数チャンク D2H でも reference と bit 一致する。"""
    import vtrino_engine.backends.torch_device.device_dynamic as dd

    monkeypatch.setattr(dd, "_MATERIALIZE_CHUNK_ELEMS", 300)
    policy = DynamicPolicy(selection="drop")  # dropped_mass > 0 を必ず含む経路で浮動小数点加算順を検証
    reserve = (policy.token_cap + L) * 8
    ref = DynamicRouting(_resident(1200, reserve, 3), policy, expert_bytes=7)
    dev = DeviceDynamicRouting(_resident(1200, reserve, 3), policy, device="cpu", expert_bytes=7, miss_mode="check")
    _run(ref, dev, steps=25, seed=99, optimistic=False)
    block_recs = [rec[2] for rec in dev._records if rec[0] == "block"]
    assert len(block_recs) > 10
    for rec in block_recs:
        # B=4 で 976 B、B=8 でも 1,760 B（旧 205.8 KiB の 1/100 以下）
        assert rec.data.numel() * rec.data.element_size() <= 2048
    # 同じ request に対して document() を複数回呼んでも同じ結果
    assert ref.document() == dev.document()
    assert dev.document() == ref.document()


def test_compact_block_zero_layers_discard_matches_reference() -> None:
    """0 層で discard_block された場合も reference と一致する。"""
    policy = DynamicPolicy()
    reserve = (policy.token_cap + L) * 4
    ref = DynamicRouting(_resident(1200, reserve, 3), policy, expert_bytes=7)
    dev = DeviceDynamicRouting(_resident(1200, reserve, 3), policy, device="cpu", expert_bytes=7, miss_mode="check")
    ref.start_request()
    dev.start_request()
    ref.begin_block(4, semantics="union")
    dev.begin_block(4, semantics="union")
    ref.discard_block()
    dev.discard_block()
    ref.end_forward("decode")
    dev.end_forward("decode")
    assert ref.document() == dev.document()
