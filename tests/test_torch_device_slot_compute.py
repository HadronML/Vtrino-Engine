"""E-A3: device slot を読む routed 計算の CPU 検査（偽 lane・CPU の代用 lane。GPU の PASS とはしない）。

- device slot を使う設定では、device 経路の routed 計算が `DeviceSlotMirror` の slot（完了を待った後）を直接読む。
  host の bytes を staging へ詰め直す経路は、device slot を使わない設定（比較用）に残し、黙って混ぜない。
- 観測: `dynamic_cache` に device slot から読んだ件数（device_slot_reads）と host から staging した件数（host_staged_reads）を分けて出す。
- 偽 lane の trace で、読む slot は全て完了済み、追い出し後の copy はその slot を読んだ計算の guard の後、を検査する。
- 実 CUDA の帯域・重なりの効果は gpu-pending。ここで検査するのは順序・数値（bit 一致）・観測。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from torch import Tensor

from tests.conftest import ensure_native_moe_lib
from tests.test_reference_loader import _write_distribution
from tests.test_torch_device_slots import RecordingLane, Trace
from vtrino_engine.backends.base import Route, Sampling
from vtrino_engine.backends.cuda.staging import DEFAULT_STAGING_ROWS, Stage, StagingRing
from vtrino_engine.backends.reference.loader import _split_expert
from vtrino_engine.backends.reference.ops import ReferenceBackend
from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
from vtrino_engine.backends.torch_device.device_slots import DeviceSlotMirror
from vtrino_engine.backends.torch_device.hybrid import HybridPolicy
from vtrino_engine.engine import Engine, EngineConfig, toy_geometry
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.dynamic import DynamicLayer, DynamicResident

GREEDY = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)
TURN_CONFIG: dict[str, Any] = {"turn_store_max_records": 8, "max_total_tokens": 8192, "max_output_tokens": 4}


class OrderedLane(RecordingLane):
    """偽 lane（guard の実行順を trace に残す版）。mark_compute の位置は、実行された時に `guard-done` を積む。"""

    def __init__(self, trace: Trace, *, slots: int, nbytes: int, host: Any) -> None:
        """RecordingLane と同じ寸法で作る。次の mark_compute が対応する slot 番号を持つ。"""
        super().__init__(trace, slots=slots, nbytes=nbytes, host=host)
        self.slot_of_mark = -1

    def mark_compute(self) -> int:
        """計算の位置の印。stream で実行された時点で `guard-done slotN` を trace に積む（copy の guard の実行順を見るため）。"""
        slot = self.slot_of_mark
        return self._enqueue(lambda: self.trace.events.append(f"guard-done slot{slot}"))


def ordered_stage_factory(trace: Trace) -> Any:
    """偽 lane の Stage 工場（OrderedLane 版）。"""

    def make(resident: DynamicResident) -> Stage:
        host = np.zeros((DEFAULT_STAGING_ROWS, resident.expert_bytes), dtype=np.uint8)
        lane = OrderedLane(trace, slots=resident.physical_slots, nbytes=resident.expert_bytes, host=host)
        ring = StagingRing(host=host, slots=resident.physical_slots, payload_bytes=resident.expert_bytes, lane=lane)
        return Stage(ring=ring, lane=lane, pinned=True)

    return make


def backend_for(*, device_slots: bool, lane: str, trace: Trace | None = None) -> TorchDeviceBackend:
    """検査用の backend。lane は recording（偽 lane）か cpu（CPU の代用 lane）。device_slots=False は host staging の比較用。"""
    factory = ordered_stage_factory(trace) if (lane == "recording" and trace is not None) else None
    return TorchDeviceBackend("cpu", policy=HybridPolicy(device_min_tokens=1), device_slots=device_slots, stage_factory=factory)


def engine_for(root: Path, sha: str, backend: TorchDeviceBackend, *, mode: str = "sync", budget: int = 960) -> Engine:
    """配布物の engine（動的 cache）。turn の検査に必要な上限は既存の検査と同じ値にする。"""
    config = EngineConfig(dynamic_overlap=mode, p2t_budget_slots=budget, speculative=None, **TURN_CONFIG)
    return Engine.from_distribution(root, manifest_sha256=sha, config=config, backend=backend)


def instrument(mirror: DeviceSlotMirror, trace: Trace, lane: OrderedLane) -> None:
    """slot の読みと guard の印を trace に積む（検査専用。計算は変えない）。"""
    orig_read = mirror.read
    orig_guard = mirror.mark_guard

    def read(slot: int) -> Tensor:
        trace.events.append(f"read slot{slot}")
        out: Tensor = orig_read(slot)
        return out

    def guard(slot: int) -> None:
        lane.slot_of_mark = slot
        trace.events.append(f"guard slot{slot}")
        orig_guard(slot)

    mirror.read = read  # type: ignore[method-assign]
    mirror.mark_guard = guard  # type: ignore[method-assign]


def check_slot_order(events: list[str]) -> tuple[int, int]:
    """trace の順序を検査する。読んだ slot は、その時点の最新の copy が完了済み（run が issue の後）。

    追い出し後の copy（run）は、その slot を最後に読んだ後の guard-done の後でなければならない。
    戻りは (読みの数, guard の後に copy した数)。
    """
    reads = 0
    reuse = 0
    for i, event in enumerate(events):
        if event.startswith("read slot"):
            n = int(event.removeprefix("read slot"))
            issues = [j for j in range(i) if events[j] == f"issue slot{n}"]
            assert issues, f"read slot{n} without any copy issued: {events[:i + 1]}"
            j = issues[-1]
            assert any(events[k] == f"run slot{n}" for k in range(j + 1, i)), f"read slot{n} before its copy ran: {events[j:i + 1]}"
            reads += 1
        if event.startswith("run slot"):
            n = int(event.removeprefix("run slot"))
            earlier = [r for r in range(i) if events[r] == f"read slot{n}"]
            if not earlier:
                continue  # 初回の充填（直前の読みが無い）
            last = earlier[-1]
            assert any(events[g] == f"guard-done slot{n}" for g in range(last + 1, i)), (
                f"copy into slot{n} ran before the last read of slot{n} was guarded: {events[last:i + 1]}")
            reuse += 1
    return reads, reuse


def routed_direct(backend: TorchDeviceBackend, eng: Engine, x: Tensor, logits: Tensor, layer: int) -> tuple[Tensor, Tensor]:
    """1 層の routing → 待ち → routed を実行し、(出力, 参照の出力) を返す。参照は同じ bytes を loader の split で切る。"""
    routing = eng.dynamic
    route = routing.route_layer(layer, logits, "prefill")
    routing.await_loads()
    got = backend.routed_moe(x, Route(route.ids, route.weights), DynamicLayer(eng.residency, layer), {e: e for e in range(512)})
    chosen = sorted({int(v) for v in route.ids.reshape(-1).tolist()})
    bank = {e: _split_expert(layer, e, eng.residency.source.record(layer, e), eng.residency.raw(layer, e)) for e in chosen}
    want = ReferenceBackend().routed_moe(x, Route(route.ids, route.weights), bank, {e: e for e in bank})
    return got, want


# --- 1. 数値（bit 一致）と観測の分離 ----------------------------------------------------------


@pytest.mark.parametrize("lane", ["recording", "cpu"])
def test_slot_routed_is_bit_identical_to_reference_and_host_staged(tmp_path: Path, lane: str) -> None:
    """device slot 版の routed 出力は、reference・host staging 版と bit 一致する（複数層・複数 token・追い出しあり）。"""
    _, sha = _write_distribution(tmp_path, toy_geometry(), budget=480)
    trace = Trace()
    slot_be = backend_for(device_slots=True, lane=lane, trace=trace)
    host_be = backend_for(device_slots=False, lane="cpu")
    slot_eng = engine_for(tmp_path, sha, slot_be, budget=480)
    host_eng = engine_for(tmp_path, sha, host_be, budget=480)
    slot_eng.dynamic.begin_token(3)
    host_eng.dynamic.begin_token(3)
    gen = torch.Generator().manual_seed(5)
    for step in range(3):
        x = (torch.randn((3, toy_geometry().hidden), generator=gen) * 0.5).to(torch.bfloat16)
        logits = torch.randn((3, 512), generator=gen)
        for layer in (step, step + 1):
            got, want = routed_direct(slot_be, slot_eng, x, logits, layer)
            host_route = host_eng.dynamic.route_layer(layer, logits, "prefill")
            host_eng.dynamic.await_loads()
            host_out = host_be.routed_moe(x, Route(host_route.ids, host_route.weights), DynamicLayer(host_eng.residency, layer),
                                          {e: e for e in range(512)})
            assert torch.equal(got.view(torch.int16), want.view(torch.int16)), f"slot vs reference layer {layer}"
            assert torch.equal(got.view(torch.int16), host_out.view(torch.int16)), f"slot vs host staged layer {layer}"
    assert slot_be.read_counts["device_slot_reads"] > 0
    assert slot_be.read_counts["host_staged_reads"] == 0  # device slot 使用時は host から staging し直さない
    assert host_be.read_counts["host_staged_reads"] > 0 and host_be.read_counts["device_slot_reads"] == 0


def test_routed_refuses_to_read_a_slot_whose_copy_is_not_awaited(tmp_path: Path) -> None:
    """待ち（await）の前に routed を呼ぶと BLOCK する（未完了の slot を計算に使わない）。

    非同期の偽 lane（命令を実行せず積むだけ）で検査する。CPU の代用 lane は copy を発行時に同期で行うため、未完了が起きない。
    """
    _, sha = _write_distribution(tmp_path, toy_geometry(), budget=480)
    backend = backend_for(device_slots=True, lane="recording", trace=Trace())
    eng = engine_for(tmp_path, sha, backend, mode="overlap", budget=480)
    eng.dynamic.begin_token(1)
    logits = torch.zeros(1, 512)
    logits[0, 3] = 4.0
    route = eng.dynamic.route_layer(0, logits, "decode")
    x = torch.zeros(1, toy_geometry().hidden, dtype=torch.bfloat16)
    with pytest.raises(BlockError, match="not awaited"):
        backend.routed_moe(x, Route(route.ids, route.weights), DynamicLayer(eng.residency, 0), {e: e for e in range(512)})
    eng.dynamic.await_loads()
    backend.routed_moe(x, Route(route.ids, route.weights), DynamicLayer(eng.residency, 0), {e: e for e in range(512)})


@pytest.mark.parametrize("mode", ["sync", "overlap"])
def test_engine_turns_match_reference_tokens_and_host_staged_outputs(tmp_path: Path, mode: str) -> None:
    """複数 turn（splice の checkpoint 復元を含む）の token 列は reference と一致し、routed 出力は host staging と bit 一致する。"""
    _, sha = _write_distribution(tmp_path, toy_geometry(), budget=480)
    msgs: list[dict[str, Any]] = [{"role": "user", "content": "q"}]
    think = {"enable_thinking": False}

    def run(backend: Any, rid: str) -> tuple[list[tuple[int, ...]], list[Tensor], Engine]:
        eng = Engine.from_distribution(tmp_path, manifest_sha256=sha, config=EngineConfig(
            dynamic_overlap=mode, p2t_budget_slots=480, speculative=None, **TURN_CONFIG), backend=backend)
        eng.chooser = lambda step, _history: (65, 66, 248046)[min(step, 2)]
        outs: list[Tensor] = []
        if isinstance(backend, TorchDeviceBackend):
            original = backend.routed_moe_hybrid

            def capture(x: Any, route: Any, *, layer: int) -> Any:
                result = original(x, route, layer=layer)
                outs.append(result.output.clone())
                return result

            backend.routed_moe_hybrid = capture  # type: ignore[method-assign]
        first = eng.generate(msgs, sampling=None, max_tokens=3, stop=(), request_id=f"{rid}-1", seed=1, template_kwargs=think)
        turn2 = [*msgs, {"role": "assistant", "content": first.content}, {"role": "user", "content": "二"}]
        second = eng.generate(turn2, sampling=None, max_tokens=3, stop=(), request_id=f"{rid}-2", seed=1, template_kwargs=think)
        assert second.cache.path == "splice"
        return [first.generated, second.generated], outs, eng

    ref_tokens, _, _ = run(None, "ref")
    slot_tokens, slot_outs, slot_eng = run(backend_for(device_slots=True, lane="cpu"), "slot")
    host_tokens, host_outs, _ = run(backend_for(device_slots=False, lane="cpu"), "host")
    assert slot_tokens == ref_tokens == host_tokens
    assert len(slot_outs) == len(host_outs) > 0
    for a, b in zip(slot_outs, host_outs, strict=True):
        assert torch.equal(a.view(torch.int16), b.view(torch.int16))
    slot_backend = slot_eng.backend
    assert isinstance(slot_backend, TorchDeviceBackend)
    mirror = slot_backend.dynamic_transfers()
    assert mirror is not None and not mirror.has_pending
    for key in slot_eng.residency.order():
        slot = slot_eng.residency.slot_of(key)
        assert torch.equal(mirror.buffer[slot].cpu(), torch.from_numpy(np.asarray(slot_eng.residency.raw(*key)))), key


# --- 2. 順序（偽 lane の trace） ---------------------------------------------------------------


@pytest.mark.parametrize("mode", ["sync", "overlap"])
def test_slot_reads_are_awaited_and_evicted_slots_are_copied_after_their_last_read(tmp_path: Path, mode: str) -> None:
    """偽 lane の trace: 読む slot は全て完了済み、追い出し後の copy は直前の読みの guard の後（再利用の順序）。"""
    _, sha = _write_distribution(tmp_path, toy_geometry(), budget=480)
    trace = Trace()
    backend = backend_for(device_slots=True, lane="recording", trace=trace)
    eng = engine_for(tmp_path, sha, backend, mode=mode, budget=480)
    mirror = backend.dynamic_transfers()
    assert mirror is not None
    instrument(mirror, trace, mirror.stage.lane)  # type: ignore[arg-type]  # 偽 lane（OrderedLane）を注入しているため狭めは検査で保証する
    result = eng.generate([{"role": "user", "content": "hi"}], sampling=GREEDY, max_tokens=3, stop=(), request_id=f"ord-{mode}")
    doc = result.p2t.dynamic
    assert doc is not None and doc["evictions"] > 0, "the check needs slot reuse (eviction)"
    reads, reuse = check_slot_order(trace.events)
    assert reads > 0 and reuse > 0
    assert doc["device_slot_reads"] == reads  # 観測の件数と trace の読みの件数が一致する
    assert doc["host_staged_reads"] == 0


# --- 3. 観測（request ごとに分けて出す） -------------------------------------------------------


def test_dynamic_cache_doc_separates_device_slot_reads_from_host_staging(tmp_path: Path) -> None:
    """request の dynamic_cache に、device slot の読み・host staging・CPU の host 読みを分けて出し、request ごとに数える。"""
    _, sha = _write_distribution(tmp_path, toy_geometry(), budget=480)
    backend = backend_for(device_slots=True, lane="cpu")
    eng = engine_for(tmp_path, sha, backend, budget=480)
    msgs = [{"role": "user", "content": "hi"}]
    first = eng.generate(msgs, sampling=GREEDY, max_tokens=2, stop=(), request_id="obs-1")
    second = eng.generate(msgs, sampling=GREEDY, max_tokens=2, stop=(), request_id="obs-2")
    a, b = first.p2t.dynamic, second.p2t.dynamic
    assert a is not None and b is not None
    for doc in (a, b):
        assert doc["device_slot_reads"] > 0 and doc["host_staged_reads"] == 0
        assert doc["cpu_host_reads"] == 0  # device 経路だけ（既定の CPU 経路は使わない）
    assert a["device_slot_reads"] + b["device_slot_reads"] == backend.read_counts["device_slot_reads"]


def test_default_policy_reports_cpu_host_reads_and_no_slot_reads(tmp_path: Path) -> None:
    """既定の経路（device を使わない）は routed を CPU の host bytes から読み、slot 読みは 0（観測で分かる）。"""
    ensure_native_moe_lib()
    _, sha = _write_distribution(tmp_path, toy_geometry(), budget=480)
    backend = TorchDeviceBackend("cpu", device_slots=True, stage_factory=ordered_stage_factory(Trace()))
    eng = Engine.from_distribution(tmp_path, manifest_sha256=sha, config=EngineConfig(p2t_budget_slots=480, speculative=None), backend=backend)
    result = eng.generate([{"role": "user", "content": "hi"}], sampling=GREEDY, max_tokens=2, stop=(), request_id="obs-cpu")
    doc = result.p2t.dynamic
    assert doc is not None
    assert doc["cpu_host_reads"] > 0 and doc["device_slot_reads"] == 0 and doc["host_staged_reads"] == 0


def test_reference_backend_documents_no_read_counts(tmp_path: Path) -> None:
    """参照 backend は観測の口を持たない（黙って 0 を出さない。キーは出ない）。"""
    _, sha = _write_distribution(tmp_path, toy_geometry(), budget=480)
    eng = Engine.from_distribution(tmp_path, manifest_sha256=sha, config=EngineConfig(p2t_budget_slots=480, speculative=None))
    result = eng.generate([{"role": "user", "content": "hi"}], sampling=GREEDY, max_tokens=1, stop=(), request_id="obs-ref")
    assert result.p2t.dynamic is not None and "device_slot_reads" not in result.p2t.dynamic
