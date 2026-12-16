"""E-H10: 2 段 cache の実配線（Engine → TorchDeviceBackend → DeviceSlotMirror の GPU 段）の CPU 検査（代用 device）。

- GPU 段は turn の始まり（D1 で decode pool を決めた時）に `GpuSegment`（D1 上位）で選び、turn の途中は入れ替えない。
- routed は両段の pair の down 出力を 1 つの pair 表に集め、expert ID 昇順の combine で BF16 へ 1 回だけ丸める。
- CPU の模倣（両段とも同じ式の torch、ram_tier_kernel="torch"）では、GPU 段の割合（0・20%・50%・100%）を変えても
  token 列と routed の出力が bit 一致し、reference（CPU 参照）とも token 列が一致する（配置で出力が変わらない）。
- device の row は GPU 段の容量だけ。GPU 段の expert の host の bytes は手放す（OnDevice）。
- C kernel（ram_tier_kernel="native"）でも end-to-end が通り、decode は two_tier、prefill は two_tier_staged を通る。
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
from vtrino_engine.backends.reference.ops import ReferenceBackend
from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
from vtrino_engine.backends.torch_device.device_slots import OnDevice
from vtrino_engine.engine import Engine, EngineConfig, toy_geometry
from vtrino_engine.errors import BlockError

TURN_CONFIG: dict[str, Any] = {"turn_store_max_records": 8, "max_total_tokens": 8192, "max_output_tokens": 4}
BUDGET = 480


def _run(root: Path, sha: str, backend: Any) -> tuple[list[tuple[int, ...]], list[Tensor], Engine]:
    """2 turn（2 turn 目は splice の checkpoint 復元）を流し、token 列と routed の出力（層順）を返す。"""
    eng = Engine.from_distribution(root, manifest_sha256=sha, config=EngineConfig(
        p2t_budget_slots=BUDGET, speculative=None, **TURN_CONFIG), backend=backend)
    eng.chooser = lambda step, _history: (65, 66, 248046)[min(step, 2)]  # 1 turn 目の応答を固定（2 turn 目を splice にする）
    outs: list[Tensor] = []
    if backend is not None:
        original = backend.routed_moe

        def capture(x: Any, route: Any, experts: Any, expert_map: Any) -> Any:
            result = original(x, route, experts, expert_map)
            outs.append(result.clone())
            return result

        backend.routed_moe = capture
    msgs: list[dict[str, Any]] = [{"role": "user", "content": "q"}]
    think = {"enable_thinking": False}
    first = eng.generate(msgs, sampling=None, max_tokens=3, stop=(), request_id="t1", seed=1, template_kwargs=think)
    turn2 = [*msgs, {"role": "assistant", "content": first.content}, {"role": "user", "content": "二"}]
    second = eng.generate(turn2, sampling=None, max_tokens=3, stop=(), request_id="t2", seed=1, template_kwargs=think)
    assert second.cache.path == "splice"
    return [first.generated, second.generated], outs, eng


def _two_tier(gpu_slots: int, kernel: str = "torch") -> TorchDeviceBackend:
    return TorchDeviceBackend("cpu", device_slots=True, gpu_slots=gpu_slots, ram_tier_kernel=kernel)


def test_any_gpu_segment_size_gives_the_same_tokens_and_bit_identical_routed_outputs(tmp_path: Path) -> None:
    """GPU 段の割合 0・20%・50%・100% の全てで、routed の出力（全層・全 forward）が reference（CPU 参照）と bit 一致する。"""
    _, sha = _write_distribution(tmp_path, toy_geometry(), budget=BUDGET)
    ref_tokens, ref_outs, _ = _run(tmp_path, sha, ReferenceBackend())
    runs = {k: _run(tmp_path, sha, _two_tier(k)) for k in (0, BUDGET // 5, BUDGET // 2, BUDGET)}
    for k, (tokens, outs, eng) in runs.items():
        assert tokens == ref_tokens, k
        assert len(outs) == len(ref_outs) > 0
        for a, b in zip(outs, ref_outs, strict=True):
            assert torch.equal(a.view(torch.int16), b.view(torch.int16)), k
        backend = eng.backend
        assert isinstance(backend, TorchDeviceBackend)
        assert backend.route_counts["two_tier"] > 0 and backend.route_counts["two_tier_staged"] > 0
        assert backend.route_counts["cpu"] == backend.route_counts["device"] == 0
        assert backend.tier_moves["turns"] == 2  # turn ごとに 1 回だけ選ぶ
        if k == 0:
            assert backend.tier_counts["gpu"] == 0 and backend.tier_counts["ram"] > 0
        elif k == BUDGET:
            assert backend.tier_counts["gpu"] > 0
        else:
            assert backend.tier_counts["gpu"] > 0 and backend.tier_counts["ram"] > 0
        # E-H18 M2・M3: 行数別の counter の合計は従来の段の counter と一致し、位置は呼出しの行数の合計
        rows = backend.tier_by_rows
        assert sum(b["gpu"] for b in rows.values()) == backend.tier_counts["gpu"]
        assert sum(b["ram"] for b in rows.values()) == backend.tier_counts["ram"]
        assert rows["1"]["calls"] > 0 and rows["1"]["positions"] == rows["1"]["calls"]
        assert sum(b["calls"] for b in rows.values()) == backend.route_counts["two_tier"] + backend.route_counts["two_tier_staged"]
        k_stats = backend.ram_tier_kernel_stats
        if backend.ram_tier_kernel == "native" and backend.tier_counts["ram"] > 0:
            assert k_stats["calls"] > 0 and k_stats["bytes"] > 0 and k_stats["seconds"] > 0


def test_device_rows_are_only_the_segment_and_gpu_tier_bytes_leave_the_host(tmp_path: Path) -> None:
    """device の row は GPU 段の容量だけ。GPU 段の常駐 expert は host に bytes を持たず（OnDevice）、row の bytes は配布の bytes。"""
    _, sha = _write_distribution(tmp_path, toy_geometry(), budget=BUDGET)
    k = BUDGET // 5
    _tokens, _outs, eng = _run(tmp_path, sha, _two_tier(k))
    backend = eng.backend
    assert isinstance(backend, TorchDeviceBackend)
    mirror = backend.dynamic_transfers()
    segment = backend.gpu_segment()
    assert mirror is not None and segment is not None
    assert mirror.rows == k and tuple(mirror.buffer.shape) == (k, eng.residency.expert_bytes)
    assert 0 < mirror.rows_in_use() <= k and segment.in_turn
    on_gpu = 0
    for key in eng.residency.order():
        slot = eng.residency.slot_of(key)
        value = eng.residency.get(*key)
        want = np.frombuffer(bytearray(eng.residency.source.read(*key)), dtype=np.uint8)
        if mirror.is_gpu(slot):
            on_gpu += 1
            assert key in segment.gpu_keys and isinstance(value, OnDevice)
            assert torch.equal(mirror.read(slot).cpu(), torch.from_numpy(want)), key
        else:
            assert key not in segment.gpu_keys and np.array_equal(value, want), key
    assert on_gpu == mirror.rows_in_use()


def test_the_c_kernel_ram_tier_runs_end_to_end_and_stays_close_to_the_emulation(tmp_path: Path) -> None:
    """RAM 段を C kernel（native）にした end-to-end。decode は two_tier、prefill は two_tier_staged。出力は模倣と近い（C の積和順の差）。"""
    ensure_native_moe_lib()
    _, sha = _write_distribution(tmp_path, toy_geometry(), budget=BUDGET)
    _, emu_outs, _ = _run(tmp_path, sha, _two_tier(BUDGET // 2, "torch"))
    _, nat_outs, eng = _run(tmp_path, sha, _two_tier(BUDGET // 2, "native"))
    backend = eng.backend
    assert isinstance(backend, TorchDeviceBackend)
    assert backend.read_counts["cpu_host_reads"] > 0 and backend.read_counts["device_slot_reads"] > 0
    first = nat_outs[0].float()  # 1 回目の routed（同じ入力）だけを比べる（後の層は入力が分かれうる）
    assert torch.isfinite(first).all()
    rel = float(torch.linalg.vector_norm(first - emu_outs[0].float()) / torch.linalg.vector_norm(emu_outs[0].float()).clamp_min(1e-30))
    assert rel <= 2e-2


def test_two_tier_options_are_checked() -> None:
    """gpu_slots は非負の整数、device slot が要る、RAM 段の kernel と token 上限は既知の値だけ（黙って既定へ戻さない）。"""
    with pytest.raises(BlockError, match="gpu_slots"):
        TorchDeviceBackend("cpu", device_slots=True, gpu_slots=-1)
    with pytest.raises(BlockError, match="device slots"):
        TorchDeviceBackend("cpu", gpu_slots=4)
    with pytest.raises(BlockError, match="ram_tier_kernel"):
        TorchDeviceBackend("cpu", device_slots=True, gpu_slots=4, ram_tier_kernel="numba")
    with pytest.raises(BlockError, match="ram_tier_cpu_max_tokens"):
        TorchDeviceBackend("cpu", device_slots=True, gpu_slots=4, ram_tier_cpu_max_tokens=0)
