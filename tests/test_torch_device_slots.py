"""E-A2: 動的 cache の device slot（読込みの非同期発行・待ち・CUDA 配線）の CPU 検査。

CUDA の stream・event・pinned copy は偽 lane（`RecordingLane`）で代用する。偽 lane は copy を発行しただけでは実行せず、
host の待ち（sync）または計算 stream の待ち（overlap）で、積んだ順に実行する。実行順は trace に残し、順序を検査する。
実転送の帯域・重なりの実測は GPU でだけ確かめる（gpu-pending）。CPU の PASS を GPU の PASS とはしない。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from torch import Tensor

from tests.test_reference_loader import _write_distribution
from vtrino_engine.backends.base import Sampling
from vtrino_engine.backends.cuda.staging import DEFAULT_STAGING_ROWS, Stage, StagingRing
from vtrino_engine.backends.reference.dynamic_route import dynamic_route
from vtrino_engine.backends.reference.dynamic_runtime import DynamicRouting
from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
from vtrino_engine.backends.torch_device.device_slots import (
    DeviceSlotMirror,
    open_device_slots,
    resolve_device_slots,
    vram_need_bytes,
)
from vtrino_engine.backends.torch_device.hybrid import HybridPolicy
from vtrino_engine.engine import Engine, EngineConfig, toy_geometry
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.dynamic import DynamicResident
from vtrino_engine.routed.dynamic_types import DynamicPolicy

GREEDY = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)
NBYTES = 16
RESERVE = (16 + 48) * 8  # 検証 block の最大（token_cap 16・block 8）の予備 slot
POLICY = DynamicPolicy(threshold=0.5, token_cap=16, layer_cap=2)  # 閾値が高く、1 token は top-1 の救済で読む


class Trace:
    """偽 lane と engine の呼出しの実行順を積む（検査専用）。"""

    def __init__(self) -> None:
        self.events: list[str] = []


class RecordingLane:
    """CUDA の stream の模型（偽 lane）。is_async=True（発行と計算が並行しうる）。

    enqueue_copy は命令を積むだけで実行しない。命令は host の待ち（wait）か、計算 stream の待ち（wait_for_copy）で
    位置まで in-order に実行する。実行時に trace へ `run slotN` を積むので、発行・実行・計算の前後関係が分かる。
    """

    is_async = True

    def __init__(self, trace: Trace, *, slots: int, nbytes: int, host: np.ndarray) -> None:
        """device の代用 buffer（slots × nbytes の uint8）と host 行列（ring の行）を受け取る。"""
        self.trace = trace
        self.buffer = torch.zeros((slots, nbytes), dtype=torch.uint8)
        self._host = host
        self._ops: list[Any] = []
        self._executed = 0

    def _enqueue(self, fn: Any) -> int:
        self._ops.append(fn)
        return len(self._ops) - 1

    def run_through(self, pos: int) -> None:
        """位置 pos までの命令を順に実行する（stream の in-order 実行）。"""
        while self._executed <= pos:
            fn = self._ops[self._executed]
            self._executed += 1
            fn()

    def enqueue_copy(self, *, src_row: int, dst_slot: int, after: Any) -> int:
        """host 行を slot へ copy する命令を積む。after（guard の計算 event）を先に実行してから copy する。"""
        self.trace.events.append(f"issue slot{dst_slot}")

        def op() -> None:
            if after is not None:
                self.run_through(int(after))
            self.trace.events.append(f"run slot{dst_slot}")
            self.buffer[dst_slot].copy_(torch.from_numpy(self._host[src_row].copy()))

        return self._enqueue(op)

    def is_done(self, event: Any) -> bool:
        """event までの命令が実行済みか（ブロックしない）。"""
        return self._executed > int(event)

    def wait(self, event: Any) -> None:
        """host が event を待つ（sync の経路）。"""
        self.trace.events.append("host-wait")
        self.run_through(int(event))

    def mark(self) -> int:
        """ここまでの copy の完了 event。"""
        return self._enqueue(lambda: None)

    def mark_compute(self) -> int:
        """計算 stream の現在位置の event（slot を読み終えた印）。"""
        return self._enqueue(lambda: None)

    def wait_for_copy(self, event: Any) -> None:
        """計算 stream が copy の完了を待つ（host は止まらない。overlap の経路）。"""
        self.trace.events.append("compute-wait")
        self.run_through(int(event))


def recording_stage(trace: Trace, resident: DynamicResident) -> Stage:
    """偽 lane の Stage（pinned の代用として pinned=True を名乗る。実 pinned の帯域は gpu-pending）。"""
    host = np.zeros((DEFAULT_STAGING_ROWS, resident.expert_bytes), dtype=np.uint8)
    lane = RecordingLane(trace, slots=resident.physical_slots, nbytes=resident.expert_bytes, host=host)
    ring = StagingRing(host=host, slots=resident.physical_slots, payload_bytes=resident.expert_bytes, lane=lane)
    return Stage(ring=ring, lane=lane, pinned=True)


def stage_factory(trace: Trace) -> Any:
    """Backend に渡す stage 工場（偽 lane）。"""

    def make(resident: DynamicResident) -> Stage:
        return recording_stage(trace, resident)

    return make


def payload(layer: int, expert: int, nbytes: int = NBYTES) -> np.ndarray:
    """expert ごとに決まる bytes（host 側の正本の代用）。"""
    return ((np.arange(nbytes, dtype=np.int64) + 5 * layer + 11 * expert) % 256).astype(np.uint8)


def toy_resident(trace: Trace, *, capacity: int = 8) -> tuple[DynamicResident, DeviceSlotMirror]:
    """偽 lane の device slot を付けた動的 cache（48 層×512 expert、bytes は小さい）。"""
    resident = DynamicResident(capacity, 48, 512, reserve_slots=RESERVE, loader=lambda layer, expert: payload(layer, expert),
                               expert_bytes=NBYTES)
    mirror = DeviceSlotMirror(resident, recording_stage(trace, resident))
    return resident, mirror


def hot_logits(expert: int = 3) -> Tensor:
    """1 token で expert を top-1 にする logits（閾値未満なので、救済で top-1 を読む）。"""
    logits: Tensor = torch.zeros(1, 512)
    logits[0, expert] = 4.0
    return logits


# --- 1. device 混入の検査（生成関数の device 引数の欠落を捕まえる） ---------------------------

FACTORIES = ("zeros", "ones", "tensor", "arange", "full", "empty", "linspace")
ROUTING_FILES = ("reference/dynamic_route.py", "reference/dynamic_runtime.py")


def test_dynamic_routing_factories_always_pass_an_explicit_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """dynamic_route・DynamicRouting の中で作る tensor は device を明示する（省略すると CUDA の入力と CPU の補助が混ざる）。

    CPU では自明に通るため、torch の生成関数を patch し、routing の本体の呼出しで device 引数が無いものを記録する。
    """
    missing: list[str] = []
    for name in FACTORIES:
        original = getattr(torch, name)

        def wrapped(*args: Any, _orig: Any = original, _name: str = name, **kwargs: Any) -> Any:
            caller = sys._getframe(1).f_code.co_filename.replace("\\", "/")
            if caller.endswith(ROUTING_FILES) and kwargs.get("device") is None:
                missing.append(f"{_name}@{caller.rsplit('/', 1)[-1]}")
            return _orig(*args, **kwargs)

        monkeypatch.setattr(torch, name, wrapped)
    raw = torch.zeros(3, 512)
    raw[:, 100:110] = torch.linspace(5.0, 4.0, 10)
    dynamic_route(raw, (0, 100), (0, 0, 0), POLICY, phase="decode")
    dynamic_route(raw, (0, 100), (0,) * 3, POLICY, phase="prefill")
    resident = DynamicResident(8, 48, 512, reserve_slots=RESERVE, loader=lambda layer, expert: payload(layer, expert), expert_bytes=NBYTES)
    routing = DynamicRouting(resident, POLICY, expert_bytes=NBYTES)
    routing.begin_token(3)
    routing.route_layer(0, raw, "decode")
    assert missing == []


# --- 2. 発行・待ちの順序（偽 lane の event 記録） -----------------------------------------------


def test_sync_waits_on_the_host_right_after_issuing() -> None:
    """sync は発行の直後に host が待つ（従来の順序）。計算 stream の待ちは使わない。"""
    trace = Trace()
    resident, mirror = toy_resident(trace)
    routing = DynamicRouting(resident, POLICY, expert_bytes=NBYTES, overlap="sync", transfers=mirror)
    routing.begin_token(1)
    routing.route_layer(0, hot_logits(), "decode")
    assert trace.events == ["issue slot0", "host-wait", "run slot0"]
    routing.await_loads()
    assert "compute-wait" not in trace.events and not mirror.has_pending
    assert routing.async_copies == 0  # sync は重なりではない


def test_overlap_issues_then_defers_the_wait_to_the_compute_stream() -> None:
    """overlap は発行だけ。copy は計算 stream の待ち（await）まで実行されず、host は止まらない。"""
    trace = Trace()
    resident, mirror = toy_resident(trace)
    routing = DynamicRouting(resident, POLICY, expert_bytes=NBYTES, overlap="overlap", transfers=mirror)
    routing.begin_token(1)
    routing.route_layer(0, hot_logits(), "decode")
    assert trace.events == ["issue slot0"]  # 発行のみ。copy はまだ走っていない（計算と重なれる）
    routing.await_loads()
    assert trace.events == ["issue slot0", "compute-wait", "run slot0"]
    assert routing.async_copies == 1 and routing.overlap_window_layers == 1


def test_unawaited_slot_is_never_read() -> None:
    """(b) 完了を待っていない slot は読めない（内容が化けるため黙って読まない）。"""
    trace = Trace()
    resident, mirror = toy_resident(trace)
    routing = DynamicRouting(resident, POLICY, expert_bytes=NBYTES, overlap="overlap", transfers=mirror)
    routing.begin_token(1)
    routing.route_layer(0, hot_logits(3), "decode")
    slot = resident.slot_of((0, 3))
    with pytest.raises(BlockError, match="not awaited"):
        mirror.read(slot)
    routing.await_loads()
    assert torch.equal(mirror.read(slot).cpu(), torch.from_numpy(payload(0, 3)))


def test_next_layer_cannot_start_before_the_pending_loads_are_awaited() -> None:
    """(c) 未完了の読込みを残したまま次の層へ進ませない（await の前の route_layer は BLOCK）。"""
    trace = Trace()
    resident, mirror = toy_resident(trace)
    routing = DynamicRouting(resident, POLICY, expert_bytes=NBYTES, overlap="overlap", transfers=mirror)
    routing.begin_token(1)
    routing.route_layer(0, hot_logits(3), "decode")
    with pytest.raises(BlockError, match="not awaited"):
        routing.route_layer(1, hot_logits(5), "decode")
    routing.await_loads()
    routing.route_layer(1, hot_logits(5), "decode")  # 待った後は進める


@pytest.mark.parametrize(("policy", "forced_expected"), [
    (DynamicPolicy(threshold=0.9, token_cap=16, layer_cap=2), True),   # 候補が無く、救済だけが読む
    (DynamicPolicy(threshold=0.02, token_cap=16, layer_cap=2), False),  # 閾値の候補を読む
])
def test_overlap_and_sync_pick_the_same_routes_caps_and_rescues(policy: DynamicPolicy, forced_expected: bool) -> None:
    """(e) 1 token 16・1 層 2 の上限と救済は overlap でも sync と同じ結果（ids・重み・救済・読込み数）。"""
    gen = torch.Generator().manual_seed(7)
    seq = [torch.randn(1, 512, generator=gen) * (0.02 if forced_expected else 2.0) for _ in range(6)]

    def run(mode: str) -> tuple[list[Any], Any]:
        trace = Trace()
        resident, mirror = toy_resident(trace, capacity=64)
        routing = DynamicRouting(resident, policy, expert_bytes=NBYTES, overlap=mode, transfers=mirror)
        routing.begin_token(1)
        routes = []
        for i, logits in enumerate(seq):
            routes.append(routing.route_layer(i % 4, logits, "decode"))
            routing.await_loads()
        return routes, routing.stats

    sync_routes, sync_stats = run("sync")
    over_routes, over_stats = run("overlap")
    for a, b in zip(sync_routes, over_routes, strict=True):
        assert torch.equal(a.ids, b.ids) and torch.equal(a.weights, b.weights)
    assert sync_stats.loads == over_stats.loads and sync_stats.forced == over_stats.forced
    assert sync_stats.per_token_loads == over_stats.per_token_loads
    assert (over_stats.forced >= 1) is forced_expected
    assert sum(over_stats.per_token_loads) <= policy.token_cap + over_stats.forced


# --- 3. Engine 経路（偽 lane で配線を通す。CUDA 配線の代用） ------------------------------------


def _device_engine(root: Path, trace: Trace, *, mode: str, sha: str | None = None) -> tuple[Engine, TorchDeviceBackend, str]:
    """偽 lane の device slot 付き engine（toy 配布）。sha が無ければ配布を書く。"""
    if sha is None:
        _, sha = _write_distribution(root, toy_geometry(), budget=960)
    backend = TorchDeviceBackend("cpu", policy=HybridPolicy(device_min_tokens=1), device_slots=True,
                                 stage_factory=stage_factory(trace))
    eng = Engine.from_distribution(root, manifest_sha256=sha, config=EngineConfig(dynamic_overlap=mode, speculative=None,
                                   p2t_budget_slots=960), backend=backend)
    return eng, backend, sha


def _trace_engine(eng: Engine, backend: TorchDeviceBackend, trace: Trace) -> None:
    """route・shared・routed の呼出し順を trace へ積む（インスタンス属性を差し替える検査用の口）。"""
    traced_route = eng.dynamic.route_layer
    traced_shared = backend.shared_expert
    traced_routed = backend.routed_moe_hybrid

    def route_layer(layer: int, logits: Any, phase: str) -> Any:
        trace.events.append(f"route {layer}")
        return traced_route(layer, logits, phase)

    def shared_expert(x: Any, w: Any, prefix: str) -> Any:
        trace.events.append(f"shared {prefix}")
        return traced_shared(x, w, prefix)

    def routed_moe_hybrid(x: Any, route: Any, *, layer: int) -> Any:
        trace.events.append(f"routed {layer}")
        return traced_routed(x, route, layer=layer)

    dyn: Any = eng.dynamic
    dyn.route_layer = route_layer  # 検査用の差し替え（呼出し順の記録のみ）
    bk: Any = backend
    bk.shared_expert = shared_expert
    bk.routed_moe_hybrid = routed_moe_hybrid


def _check_overlap_blocks(events: list[str]) -> int:
    """route L から routed L までの各ブロックで、発行・shared・待ちの順序を検査する。ブロック数を返す。"""
    blocks = 0
    for i, event in enumerate(events):
        if not event.startswith("route "):
            continue
        layer = event.split()[1]
        end = events.index(f"routed {layer}", i)
        block = events[i:end]
        shared = [j for j, e in enumerate(block) if e.startswith("shared ")]
        assert shared, f"layer {layer}: no shared expert between route and routed"
        assert "host-wait" not in block, f"layer {layer}: overlap must not block the host: {block}"
        assert all(j < shared[0] for j, e in enumerate(block) if e.startswith("issue")), f"layer {layer}: copy issued after shared: {block}"
        assert not any(e.startswith("run") for e in block[: shared[0]]), f"layer {layer}: copy ran before shared: {block}"
        waits = [j for j, e in enumerate(block) if e == "compute-wait"]
        assert waits and all(w > shared[0] for w in waits), f"layer {layer}: compute wait before shared: {block}"
        blocks += 1
    return blocks


def test_engine_overlap_issues_before_shared_and_waits_before_routed(tmp_path: Path) -> None:
    """(a) 読込みは shared expert の計算より前に発行され、routed 計算の前に計算 stream が待つ（engine の実経路）。"""
    trace = Trace()
    eng, backend, _ = _device_engine(tmp_path, trace, mode="overlap")
    _trace_engine(eng, backend, trace)
    eng.generate([{"role": "user", "content": "hi"}], sampling=GREEDY, max_tokens=1, stop=(), request_id="ord-o")
    assert _check_overlap_blocks(trace.events) > 0


def test_engine_sync_waits_on_the_host_and_never_on_the_compute_stream(tmp_path: Path) -> None:
    """sync の engine 経路は発行直後に host が待つ（計算 stream の待ちは無い）。"""
    trace = Trace()
    eng, backend, _ = _device_engine(tmp_path, trace, mode="sync")
    _trace_engine(eng, backend, trace)
    eng.generate([{"role": "user", "content": "hi"}], sampling=GREEDY, max_tokens=1, stop=(), request_id="ord-s")
    assert "compute-wait" not in trace.events
    assert "host-wait" in trace.events


def test_overlap_and_sync_give_bit_identical_outputs_and_record_the_overlap(tmp_path: Path) -> None:
    """(d) sync と overlap の routed 出力は bit 一致（偽 lane・engine の全 token）。重なりの観測は overlap だけに出る。"""
    _, sha = _write_distribution(tmp_path, toy_geometry(), budget=960)
    runs: dict[str, tuple[Any, list[Tensor]]] = {}
    for mode in ("sync", "overlap"):
        trace = Trace()
        eng, backend, _ = _device_engine(tmp_path, trace, mode=mode, sha=sha)
        outs: list[Tensor] = []
        original = backend.routed_moe_hybrid

        def capture(x: Any, route: Any, *, layer: int, _orig: Any = original, _outs: list[Tensor] = outs) -> Any:
            result = _orig(x, route, layer=layer)
            _outs.append(result.output.clone())
            return result

        bk: Any = backend
        bk.routed_moe_hybrid = capture  # 検査用の差し替え（出力の記録のみ）
        result = eng.generate([{"role": "user", "content": "hi"}], sampling=GREEDY, max_tokens=3, stop=(),
                              request_id=f"bit-{mode}")
        runs[mode] = (result, outs)
    (s, s_outs), (o, o_outs) = runs["sync"], runs["overlap"]
    assert s.generated == o.generated
    assert len(s_outs) == len(o_outs) > 0
    for a, b in zip(s_outs, o_outs, strict=True):
        assert torch.equal(a.view(torch.int16), b.view(torch.int16))
    assert s.p2t.dynamic is not None and o.p2t.dynamic is not None
    assert s.p2t.dynamic["overlap_window_layers"] == 0 and s.p2t.dynamic["async_copies"] == 0
    assert o.p2t.dynamic["overlap_window_layers"] > 0 and o.p2t.dynamic["async_copies"] > 0


def test_device_slots_stay_consistent_with_host_bytes_across_turns(tmp_path: Path) -> None:
    """(e2e) 複数 turn（cache 外の読込み・splice の checkpoint 復元）の後も、常駐の各 slot は host の bytes と一致する。"""
    trace = Trace()
    _, sha = _write_distribution(tmp_path, toy_geometry(), budget=48 * 10 + 960)
    backend = TorchDeviceBackend("cpu", policy=HybridPolicy(device_min_tokens=1), device_slots=True,
                                 stage_factory=stage_factory(trace))
    eng = Engine.from_distribution(tmp_path, manifest_sha256=sha, config=EngineConfig(
        p2t_budget_slots=48 * 10 + 960, dynamic_overlap="overlap", turn_store_max_records=8,
        max_total_tokens=8192, max_output_tokens=4, speculative=None), backend=backend)
    eng.chooser = lambda step, _history: (65, 66, 248046)[min(step, 2)]  # 通常の turn は <|im_end|> で終わる
    msgs: list[dict[str, Any]] = [{"role": "user", "content": "q"}]
    first = eng.generate(msgs, sampling=None, max_tokens=3, stop=(), request_id="dev1", seed=1,
                         template_kwargs={"enable_thinking": False})
    msgs = [*msgs, {"role": "assistant", "content": first.content}, {"role": "user", "content": "二"}]
    second = eng.generate(msgs, sampling=None, max_tokens=3, stop=(), request_id="dev2", seed=1,
                          template_kwargs={"enable_thinking": False})
    assert second.cache.path == "splice" and second.p2t.matched_turn_id == "dev1"
    mirror = backend.dynamic_transfers()
    assert mirror is not None and not mirror.has_pending
    keys = eng.residency.order()
    assert keys
    for key in keys:
        slot = eng.residency.slot_of(key)
        assert torch.equal(mirror.buffer[slot].cpu(), torch.from_numpy(np.asarray(eng.residency.raw(*key)))), key


# --- 4. 配線の条件（CUDA の既定・VRAM の事前計上・固定 pool への拒否） ------------------------


def test_device_slots_default_follows_cuda_and_explicit_override() -> None:
    """既定は CUDA だけ on（CPU の代用は off）。明示の指定は既定に優先する。型の違う指定は BLOCK する。"""
    assert resolve_device_slots(cuda=True, explicit=None) is True
    assert resolve_device_slots(cuda=False, explicit=None) is False
    assert resolve_device_slots(cuda=True, explicit=False) is False
    assert resolve_device_slots(cuda=False, explicit=True) is True
    with pytest.raises(BlockError):
        resolve_device_slots(cuda=True, explicit=1)  # type: ignore[arg-type]


def test_device_slots_block_before_allocating_when_vram_is_short(monkeypatch: pytest.MonkeyPatch) -> None:
    """VRAM が足りなければ確保より前に BLOCK する（黙って縮めない）。VRAM に載るのは slot だけ（staging の行は pinned RAM）。"""
    resident = DynamicResident(5500, 48, 512, loader=None, expert_bytes=2_764_812)
    need = vram_need_bytes(5500, 2_764_812)
    assert need == 5500 * 2_764_812
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda index=0: (need - 1, 80 * 2**30))

    def no_open(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("open_stage must not run when VRAM is short")

    monkeypatch.setattr("vtrino_engine.backends.torch_device.device_slots.open_stage", no_open)
    with pytest.raises(BlockError, match="VRAM"):
        open_device_slots(torch.device("cuda", 0), resident)


def test_device_slots_on_a_fixed_pool_block() -> None:
    """device slot は動的 cache にだけ付く。固定 pool（比較用）へ付けると BLOCK する。"""
    backend = TorchDeviceBackend("cpu", device_slots=True, stage_factory=stage_factory(Trace()))
    with pytest.raises(BlockError, match="dynamic cache"):
        backend.attach_residency(object())  # type: ignore[arg-type]


def test_device_slot_mirror_refuses_to_attach_after_loads() -> None:
    """hook は空の cache に付ける。読込み後に付けると、既に載った slot の copy が漏れるため BLOCK する。"""
    trace = Trace()
    resident = DynamicResident(8, 48, 512, reserve_slots=RESERVE, loader=lambda layer, expert: payload(layer, expert), expert_bytes=NBYTES)
    resident.admit((0, 1))
    with pytest.raises(BlockError, match="before the first load"):
        DeviceSlotMirror(resident, recording_stage(trace, resident))
