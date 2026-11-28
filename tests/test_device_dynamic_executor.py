"""E-H12 段 1: Executor の decode・投機の round を device routing で回しても、reference の routing と bit 一致する。

合成の 48 層×512 expert モデル（ReferenceBackend）。片方は reference の `DynamicRouting`、もう片方は `DeviceDynamicRouting`
（CPU の代用 device）。同じ token を流し（teacher forcing）、logits（bit）・LRU の並び・読込み数・追い出し数・位置が一致することを見る。
- 全常駐（cache が全 expert を持つ）: 読込みが無いので、全 token が device の touch で反映され、forward の途中の読出しが 0。
- 一部常駐: 読込みのある token は optimistic がやり直す（check で再実行）。投機の round（不採用・巻戻し）も通す。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

from tests.test_p2t_block import PREFILL, _toy48
from vtrino_engine.backends.base import Sampling
from vtrino_engine.backends.reference import ReferenceBackend
from vtrino_engine.backends.reference.dynamic_runtime import DynamicRouting as TorchRouting
from vtrino_engine.backends.torch_device.device_dynamic import DeviceDynamicRouting
from vtrino_engine.backends.torch_device.op_graphs import OpGraphs, ReplayGraph
from vtrino_engine.model import Executor, TwoPhasePool, full_diff_loader
from vtrino_engine.routed.dynamic import DynamicLayer, DynamicResident
from vtrino_engine.routed.dynamic_types import DynamicPolicy

GREEDY = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)


def _pair(capacity: int, mode: str, selection: str = "refill", *, graphs: bool = False) -> tuple[Executor, Executor]:
    """graphs（E-H12c）は device routing の層の routing を graph の口（CPU は ReplayGraph）で走らせる。"""
    cfg, model = _toy48()
    keys = [(layer, expert) for layer in range(cfg.layers) for expert in range(cfg.experts)]
    chosen = [keys[i] for i in np.random.default_rng(7).permutation(len(keys))[:capacity]]
    policy = DynamicPolicy(selection=selection)
    # B4 の round を検証する。旧token_cap=16のB8用512 slotは新cap=96のB4に足りない。
    reserve = (policy.token_cap + cfg.layers) * 4
    out = []
    for device in (False, True):
        res = DynamicResident(capacity, cfg.layers, cfg.experts, loader=lambda layer, expert: model.experts[layer][expert],
                              expert_bytes=1, reserve_slots=reserve)
        res.fill(chosen)
        routing: Any = (DeviceDynamicRouting(res, policy, device="cpu", expert_bytes=1, miss_mode=mode) if device
                        else TorchRouting(res, policy, expert_bytes=1))
        if device and graphs:
            routing.attach(graphs=OpGraphs(torch.device("cpu"), None, factory=ReplayGraph))
        full = tuple(tuple(range(cfg.experts)) for _ in range(cfg.layers))
        pool = TwoPhasePool(full, lambda _m, full=full: full, cfg.layers, full_diff_loader, cfg.experts)
        experts = {layer: DynamicLayer(res, layer) for layer in range(cfg.layers)}
        out.append(Executor(ReferenceBackend(), cfg, model.weights, experts, pool, model.kv_scale, "toy", dynamic=routing))
    return out[0], out[1]


def _same(a: Executor, b: Executor) -> None:
    ra, rb = a.dynamic.resident, b.dynamic.resident
    assert ra.snapshot() == rb.snapshot()
    assert (ra.loads, ra.evictions, ra.hits) == (rb.loads, rb.evictions, rb.hits)
    assert a.position == b.position and a.observed_tokens == b.observed_tokens


@pytest.mark.parametrize("graphs", [False, True])
@pytest.mark.parametrize("mode", ["optimistic", "check"])
def test_all_resident_decode_is_bit_identical_and_reads_nothing_mid_forward(mode: str, graphs: bool) -> None:
    ref, dev = _pair(48 * 512, mode, graphs=graphs)
    for ex in (ref, dev):
        ex.dynamic.start_request()
        ex.forward(PREFILL, phase="prefill")
    token = 2
    for _ in range(4):
        a = ref.forward((token,), phase="decode", last_only=True)
        b = dev.forward((token,), phase="decode", last_only=True)
        assert torch.equal(a.logits, b.logits)
        token = int(torch.argmax(a.logits[-1]))
    _same(ref, dev)
    routing = dev.dynamic
    assert routing.device_commits == 4 and routing.host_commits == 0 and routing.redos == 0
    assert routing.route_steps == ({"graph": 4 * 48, "eager": 0} if graphs else {"graph": 0, "eager": 4 * 48})
    if mode == "optimistic":
        assert routing.host_reads["layer_checks"] == 0 and routing.host_reads["load_keys"] == 0
        assert routing.host_reads["end_of_forward"] == 4
    else:
        assert routing.host_reads["layer_checks"] == 4 * 48


@pytest.mark.parametrize("graphs", [False, True])
@pytest.mark.parametrize("selection", ["refill", "drop"])
@pytest.mark.parametrize("mode", ["optimistic", "check"])
def test_partial_cache_decode_and_speculative_rounds_match_the_reference(mode: str, selection: str, graphs: bool) -> None:
    ref, dev = _pair(2400, mode, selection, graphs=graphs)
    for ex in (ref, dev):
        ex.dynamic.start_request()
        ex.forward(PREFILL, phase="prefill")
    token = 2
    for step in range(6):
        if step % 2 == 0:
            a = ref.forward((token,), phase="decode", last_only=True)
            b = dev.forward((token,), phase="decode", last_only=True)
            assert torch.equal(a.logits, b.logits)
            token = int(torch.argmax(a.logits[-1]))
        else:
            drafts = (token, (token * 7 + 3) % 512, 11)
            sa = ref.speculate_round(token, drafts=drafts, policy=GREEDY, histories=[()] * 4, rng=np.random.default_rng(step))
            sb = dev.speculate_round(token, drafts=drafts, policy=GREEDY, histories=[()] * 4, rng=np.random.default_rng(step))
            assert sa.tokens == sb.tokens and sa.accepted == sb.accepted and sa.replayed == sb.replayed
            assert sa.installed == sb.installed and sa.rejected_loads == sb.rejected_loads
            assert torch.equal(sa.logits, sb.logits)
            token = sa.tokens[-1]
        _same(ref, dev)
    assert ref.dynamic.document() == dev.dynamic.document()
    if mode == "optimistic":
        assert dev.dynamic.redos > 0


def test_explicit_verify_block_capacity_rejects_a_larger_round_without_mutation() -> None:
    """最終policyのB4予備576でB4を保証し、B5はforward前にBLOCK（LRU・位置・観測不変）。"""
    from vtrino_engine.errors import BlockError

    for ex in _pair(2400, "check"):
        assert ex.max_verify_block() == 4
        before = ex.dynamic.resident.snapshot(), ex.position, ex.observed_tokens
        with pytest.raises(BlockError, match="larger than the verify block"):
            ex.speculate_round(2, drafts=(3, 4, 5, 6), policy=GREEDY, histories=[()] * 5, rng=np.random.default_rng(0))
        assert (ex.dynamic.resident.snapshot(), ex.position, ex.observed_tokens) == before
