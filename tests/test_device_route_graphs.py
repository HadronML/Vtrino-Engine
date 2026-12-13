"""E-H12c: device routing の層ごとの graph（`DeviceDynamicRouting.attach`）と、optimistic の checkpoint の状態の二重化。

CPU: 実 graph の代わりに `ReplayGraph`（capture で fn と static を覚え、再生で static に対して fn を実行して出力 buffer へ写す）。
- graph の口を通しても reference と全項目一致（層ごとの routing・block 末の LRU・request の観測）。
- graph が読む・書く外の tensor（積み場・既使用数・印・error・常駐の印・slot の表）のアドレスが block をまたいで変わらない
  （実 graph は capture の時のアドレスを読み書きする）。記録は block ごとに 1 回だけ複製される。
- 融合 routed の計画（plan_fn）を同じ graph の中で作ると、eager の `device_plan` と一致し、check の読込みのある層では使わせない。
- 状態の二重化: 軽い checkpoint（snapshot_light）は値を複製せず、1 forward の後の restore_light で同じ値に戻り（再 forward の後
  でももう 1 回戻せる）、読む面が書かれた後は BLOCK。full の restore と取り違えると BLOCK。
CUDA（host の 3060）: 実 graph で同じ request の検査（reference と bit 一致）と、FLA の GDN の軽い checkpoint。
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tests.test_device_dynamic import L, _logits, _resident, _run, _same_cache
from tests.test_torch_device_h9_gdn_fla import _gdn_weights, _geometry
from tests.test_torch_device_h9_graphs import _cpu_graph_backend, _x
from vtrino_engine.backends.reference.dynamic_runtime import DynamicRouting
from vtrino_engine.backends.reference.ops import ReferenceBackend
from vtrino_engine.backends.torch_device.device_dynamic import DeviceDynamicRouting
from vtrino_engine.backends.torch_device.device_plan import device_plan
from vtrino_engine.backends.torch_device.op_graphs import OpGraphs, ReplayGraph
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.dynamic_types import DynamicPolicy

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA が無い（Mac は skip。host の 3060 で実行）")
E = 512
INDEX = ("blk_row", "blk_tok", "blk_pair", "slot_index", "pair_tok", "pair_row")


def _graphs(device: str = "cpu") -> OpGraphs:
    if device == "cpu":
        return OpGraphs(torch.device("cpu"), None, factory=ReplayGraph)
    return OpGraphs(torch.device(device), None)


def _pair(capacity: int, mode: str, selection: str, device: str) -> tuple[DynamicRouting, DeviceDynamicRouting, OpGraphs]:
    policy = DynamicPolicy(selection=selection)
    reserve = (policy.token_cap + L) * 8
    ref = DynamicRouting(_resident(capacity, reserve, 3), policy, expert_bytes=7)
    dev = DeviceDynamicRouting(_resident(capacity, reserve, 3), policy, device=device, expert_bytes=7, miss_mode=mode)
    graphs = _graphs(device)
    dev.attach(graphs=graphs)
    return ref, dev, graphs


@pytest.mark.parametrize("selection", ["refill", "drop"])
@pytest.mark.parametrize(("capacity", "mode"), [(480, "check"), (1200, "check"), (1200, "optimistic")])
def test_graphed_device_routing_matches_the_reference_over_a_request(capacity: int, mode: str, selection: str) -> None:
    """graph の口（ReplayGraph）で、routing・LRU・観測が reference と一致する（eager の口と同じ検査）。全層が graph の口を通る。"""
    ref, dev, graphs = _pair(capacity, mode, selection, "cpu")
    seen = _run(ref, dev, steps=25, seed=11 + capacity, optimistic=mode == "optimistic")
    assert seen["device_commits"] > 0 and seen["host_commits"] > 0
    assert dev.route_steps["eager"] == 0 and dev.route_steps["graph"] > 0
    assert graphs.stats["captures"] > 0 and graphs.stats["replays"] > graphs.stats["captures"]


def _all_hit_block(dev: DeviceDynamicRouting, rng: np.random.Generator, size: int) -> None:
    for layer in range(L):
        hot = np.array(dev.resident.resident_ids(layer))
        x = rng.normal(size=(size, E)).astype(np.float32) * 0.1
        for j in range(size):
            x[j, hot[:10]] += 8.0  # top-10 は全て常駐（読込み 0）
        dev.route_block_layer(layer, torch.from_numpy(x))
        dev.await_block_loads()


def _addresses(dev: DeviceDynamicRouting, size: int) -> tuple[int, ...]:
    st = dev._stacks[size]
    return (st.used.data_ptr(), st.poison.data_ptr(), st.record.data_ptr(), dev.errors.data_ptr(), dev.lru.resident.data_ptr(),
            dev.lru.slot.data_ptr(), dev._layer_ids.data_ptr(), *(t.data_ptr() for t in st.fields.values()))


def test_graph_buffers_keep_their_addresses_and_records_are_copied_once_per_block() -> None:
    """graph が読む・書く外の tensor は block をまたいで同じアドレス。記録は block ごとに 1 回だけ複製（次の block で壊れない）。

    同じ入力の eager の device routing と、request の観測・LRU の並びが一致する。
    """
    policy = DynamicPolicy()
    reserve = (policy.token_cap + L) * 8
    devs = []
    for graphed in (False, True):
        dev = DeviceDynamicRouting(_resident(4800, reserve, 5), policy, device="cpu", miss_mode="optimistic")
        if graphed:
            dev.attach(graphs=_graphs())
        dev.start_request()
        devs.append(dev)
    seen: dict[int, tuple[int, ...]] = {}
    for step in range(6):
        size = (1, 4, 1, 8, 4, 1)[step]
        for i, dev in enumerate(devs):
            dev.begin_block(size, semantics="union")
            _all_hit_block(dev, np.random.default_rng(100 + step), size)
            assert dev.resolve_forward(None) is False
            if i == 1:
                now = _addresses(dev, size)
                assert seen.setdefault(size, now) == now
            dev.commit_block(size)
            dev.end_forward("decode")
    eager, graphed = devs
    assert graphed.route_steps == {"graph": 6 * L, "eager": 0}
    packed = {id(rec[2].data) for rec in graphed._records if rec[0] == "block"}
    assert len(packed) == 6
    assert eager.document() == graphed.document()
    _same_cache(eager.resident, graphed.resident)


@pytest.mark.parametrize("mode", ["optimistic", "check"])
def test_plan_made_in_the_routing_graph_matches_the_eager_plan(mode: str) -> None:
    """plan_fn を結ぶと、graph の中で作った計画が eager の device_plan（routing の後の slot の表）と一致する。check の読込みのある
    層は計画を返さない（backend が予備の slot の後で作り直す）。別の ids の tensor には返さない。"""
    policy = DynamicPolicy()
    reserve = (policy.token_cap + L) * 8
    dev = DeviceDynamicRouting(_resident(1200, reserve, 3), policy, device="cpu", miss_mode=mode)

    def plan_fn(ids: Any, weights: Any, slots: Any) -> tuple[Any, ...]:
        p = device_plan(ids, weights.float(), slots)
        return (*(getattr(p.index, name) for name in INDEX), p.weights)

    dev.attach(graphs=_graphs(), plan_fn=plan_fn)
    dev.start_request()
    rng = np.random.default_rng(9)
    used_plan = skipped = 0
    for _ in range(4):
        size = int(rng.choice([1, 4, 8]))
        dev.begin_block(size, semantics="union")
        for layer in range(L):
            route = dev.route_block_layer(layer, _logits(rng, size, np.array(dev.resident.resident_ids(layer))))
            dev.await_block_loads()
            got = dev.planned_for(layer, route.ids)
            assert dev.planned_for(layer, route.ids.clone()) is None
            loads = int(dev._stacks[size].fields["n_loads"][layer])
            if mode == "check" and loads:
                assert got is None
                skipped += 1
                continue
            assert got is not None
            want = device_plan(route.ids, route.weights.float(), dev.lru.slot[layer * E:(layer + 1) * E])
            for name, value in zip((*INDEX, "weights"), got, strict=True):
                expect = getattr(want.index, name) if name in INDEX else want.weights
                assert torch.equal(value, expect), name
            used_plan += 1
        if dev.resolve_forward(None):
            dev.abort_block()
            continue
        dev.commit_block(size)
        dev.end_forward("decode")
    assert used_plan > 0
    if mode == "check":
        assert skipped > 0


def test_attach_while_a_block_is_open_blocks() -> None:
    policy = DynamicPolicy()
    dev = DeviceDynamicRouting(_resident(1200, (policy.token_cap + L) * 8, 3), policy, device="cpu", miss_mode="check")
    dev.begin_block(1, semantics="union")
    with pytest.raises(BlockError, match="attached while a verify block is open"):
        dev.attach(graphs=_graphs())


def test_light_checkpoint_does_not_copy_and_restores_one_forward_back() -> None:
    """軽い checkpoint（状態の二重化）: 値を複製しない。1 forward の後の restore_light で同じ値に戻り、再 forward の後でももう 1 回
    戻せる。読む面が書かれた（2 forward 進んだ）後は BLOCK。full と軽いものの取り違えも BLOCK。eager（参照）と bit 一致。"""
    cfg = _geometry()
    w = _gdn_weights(cfg, 0, seed=7)
    b = _cpu_graph_backend(cfg)
    st = b.new_state(cfg, "d")
    ref = ReferenceBackend("cpu")
    st_ref = ref.new_state(cfg, "r")
    for i in range(3):
        x = _x(1, cfg, 700 + i)
        assert torch.equal(b.gdn(x, w, st, 0, cfg), ref.gdn(x, w, st_ref, 0, cfg))
    ck = b.snapshot_light(st)
    ck_ref = ref.snapshot(st_ref)
    assert ck.light and all(ck.data[k] is st.data[k] for k in st.data)  # 値を複製しない（面を指すだけ）
    x = _x(4, cfg, 800)
    first = b.gdn(x, w, st, 0, cfg).clone()
    b.restore_light(st, ck)
    again = b.gdn(x, w, st, 0, cfg).clone()
    assert torch.equal(first, again)
    b.restore_light(st, ck)  # 再 forward の後でも戻せる（読む面は書かれていない）
    want = ref.gdn(x, w, st_ref, 0, cfg)
    assert torch.equal(b.gdn(x, w, st, 0, cfg), want)
    ref.restore(st_ref, ck_ref)
    b.restore_light(st, ck)
    for i in range(2):  # 2 forward で読む面が書かれる
        x2 = _x(1, cfg, 900 + i)
        assert torch.equal(b.gdn(x2, w, st, 0, cfg), ref.gdn(x2, w, st_ref, 0, cfg))
    with pytest.raises(BlockError, match="stale"):
        b.restore_light(st, ck)
    with pytest.raises(BlockError, match="restore_light"):
        b.restore(st, ck)
    with pytest.raises(BlockError, match="light checkpoint"):
        b.restore_light(st, b.snapshot(st))


def test_reference_light_checkpoint_round_trips_kv_and_states() -> None:
    """CPU 参照: 軽い checkpoint は dict の浅い写し（KV・GDN の値は新しい tensor に置き換わるので壊れない）。"""
    cfg = _geometry()
    w = _gdn_weights(cfg, 0, seed=8)
    ref = ReferenceBackend("cpu")
    st = ref.new_state(cfg, "r")
    ref.gdn(_x(2, cfg, 1), w, st, 0, cfg)
    ck = ref.snapshot_light(st)
    saved = {k: v.clone() for k, v in st.data.items() if isinstance(v, torch.Tensor)}
    first = ref.gdn(_x(1, cfg, 2), w, st, 0, cfg)
    for k, v in saved.items():
        assert torch.equal(ck.data[k], v)  # forward は値を置き換える（その場で書き換えない）
    ref.restore_light(st, ck)
    assert torch.equal(ref.gdn(_x(1, cfg, 2), w, st, 0, cfg), first)


def test_routed_finite_check_is_deferred_only_on_the_device_route_with_a_guard() -> None:
    """E-H12c: 有限検査の遅延（FiniteGuard）を持つ backend の device 経路は、routed の入力・重みの非有限を呼出しで同期せず
    forward 末の flush で BLOCK する。CPU 経路（token 数が device_min_tokens 未満）と guard の無い backend（CPU）は即時。"""
    from vtrino_engine.backends.base import Route
    from vtrino_engine.backends.reference.state import FiniteGuard
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
    from vtrino_engine.backends.torch_device.hybrid import HybridPolicy

    def backend(min_tokens: int, guard: bool) -> Any:
        b = TorchDeviceBackend("cpu", policy=HybridPolicy(device_min_tokens=min_tokens))
        b._resident = object()  # routed_moe_hybrid の前提の検査だけを通す（計算は下の差替え）
        b._guard = FiniteGuard() if guard else None
        b._device_routed = lambda x, ids, rw, *, layer: x  # type: ignore[method-assign]
        return b

    x = torch.zeros(2, 8, dtype=torch.bfloat16)
    x[1, 3] = float("nan")
    route = Route(ids=torch.zeros(2, 10, dtype=torch.int64), weights=torch.full((2, 10), 0.1))
    b = backend(1, True)
    b.routed_moe_hybrid(x, route, layer=0)  # 呼出しでは BLOCK しない（同期しない）
    with pytest.raises(BlockError, match="routed input"):
        b.finite_flush()
    bad_w = Route(ids=route.ids, weights=torch.full((2, 10), float("inf")))
    b.routed_moe_hybrid(torch.zeros(2, 8, dtype=torch.bfloat16), bad_w, layer=0)
    with pytest.raises(BlockError, match="route weights"):
        b.finite_flush()
    with pytest.raises(ValueError, match="non-finite"):
        backend(1, False).routed_moe_hybrid(x, route, layer=0)  # guard の無い backend（CPU）は即時
    cpu_route = backend(100, True)
    cpu_route._cpu_moe = None
    with pytest.raises(ValueError, match="non-finite"):
        cpu_route.routed_moe_hybrid(x, route, layer=0)  # CPU 経路（x を host へ読む）は即時


@needs_cuda
@pytest.mark.parametrize("selection", ["refill", "drop"])
@pytest.mark.parametrize(("capacity", "mode"), [(480, "check"), (1200, "optimistic")])
def test_cuda_graphed_device_routing_matches_the_reference_over_a_request(capacity: int, mode: str, selection: str) -> None:
    """実 graph（3060）: 層の routing を token 数ごとの CUDA graph で再生しても、同じ device の reference と全項目一致。"""
    ref, dev, graphs = _pair(capacity, mode, selection, "cuda:0")
    seen = _run(ref, dev, steps=25, seed=11 + capacity, optimistic=mode == "optimistic", device="cuda:0")
    assert seen["device_commits"] > 0
    assert dev.route_steps["eager"] == 0
    assert graphs.stats["captures"] > 0 and graphs.stats["replays"] > graphs.stats["captures"]


def _env_ok() -> bool:
    from vtrino_engine.backends.torch_device import gdn_fla

    return all(os.environ.get(k) == v for k, v in gdn_fla.REQUIRED_ENV.items())


@needs_cuda
def test_cuda_light_checkpoint_of_the_fla_gdn_graph() -> None:
    """実 graph（3060、FLA の GDN）: 軽い checkpoint の restore_light の後の再生が 1 回目と bit 一致し、eager と一致する。"""
    import dataclasses

    from vtrino_engine.backends.base import Geometry
    from vtrino_engine.backends.reference.ops import BF
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend

    if not _env_ok():
        pytest.skip("REQUIRED_ENV は import 前に固定する")
    cfg = dataclasses.replace(Geometry(), hidden=256)
    w = _gdn_weights(cfg, 0, seed=5, device="cuda:0")
    eager = TorchDeviceBackend("cuda:0", gdn_kernel="fla")
    graph = TorchDeviceBackend("cuda:0", gdn_kernel="fla", cuda_graphs=True)
    st_e, st_g = eager.new_state(cfg, "e"), graph.new_state(cfg, "g")

    def x_of(i: int, n: int) -> Any:
        return (torch.randn(n, cfg.hidden, generator=torch.Generator().manual_seed(i)) * 0.8).to(BF).cuda()

    for i in range(4):
        x = x_of(i, 1)
        assert torch.equal(graph.gdn(x, w, st_g, 0, cfg), eager.gdn(x, w, st_e, 0, cfg))
    ck = graph.snapshot_light(st_g)
    for n in (1, 4):
        x = x_of(50 + n, n)
        first = graph.gdn(x, w, st_g, 0, cfg).clone()
        graph.restore_light(st_g, ck)
        again = graph.gdn(x, w, st_g, 0, cfg).clone()
        graph.restore_light(st_g, ck)
        assert torch.equal(first, again), n
    x = x_of(60, 4)
    assert torch.equal(graph.gdn(x, w, st_g, 0, cfg), eager.gdn(x, w, st_e, 0, cfg))
    assert torch.equal(st_g.data["gdn.0.S"], st_e.data["gdn.0.S"])
    graph.gdn(x_of(61, 1), w, st_g, 0, cfg)
    with pytest.raises(BlockError, match="stale"):
        graph.restore_light(st_g, ck)
    graph.finite_flush()
