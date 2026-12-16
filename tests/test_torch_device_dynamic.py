"""E-A: 動的 cache（P2T v2）の device 経路の検査（CPU の PASS。GPU の PASS とはしない）。

- `dynamic_route` は logits と同じ device の tensor だけで計算する（CPU 固定の既定 device を混ぜない）。
  CUDA の logits に CPU の補助 tensor が混ざると、CUDA 実機でだけ落ちる。CPU では meta の代用で同じ規則を検査する。
- `DynamicRouting.route_layer` は logits の device を保ったまま `Route` を返す。
- 重なり（読込みと計算）の口は、同期経路と結果が bit 一致し、重なりの有無を観測に出す。
"""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from tests.conftest import ensure_native_moe_lib
from tests.test_reference_loader import _write_distribution
from vtrino_engine.backends.base import Sampling
from vtrino_engine.backends.reference.dynamic_route import dynamic_route
from vtrino_engine.backends.reference.dynamic_runtime import DynamicRouting
from vtrino_engine.engine import Engine, EngineConfig, toy_geometry
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.dynamic import DynamicResident
from vtrino_engine.routed.dynamic_types import DynamicPolicy

GREEDY = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)


def test_dynamic_route_keeps_the_logits_device_for_every_output() -> None:
    """decode の routing の全出力は入力 logits と同じ device にある（CPU 固定の補助 tensor を混ぜない）。

    CPU では meta device の logits で「どの補助 tensor も CPU に作られていない」ことを確かめるのは難しいため、
    device の一致を検査する口（logits.device を Route・DynamicRoute の全 tensor へ渡す規則）を、
    `dynamic_route` の出力 tensor の device で検査する。CUDA の実 device の検査は GPU の項目（gpu-pending）。
    """
    raw = torch.zeros(2, 512)
    raw[:, 100:110] = torch.linspace(5.0, 4.0, 10)
    out = dynamic_route(raw, (0,), (0, 0), DynamicPolicy(threshold=0.0001, token_cap=16, layer_cap=2), phase="decode")
    assert out.ids.device == raw.device and out.weights.device == raw.device


def test_dynamic_route_rejects_a_mixed_device_resident_input() -> None:
    """resident の入力は tuple（Python 値）だけを受ける。tensor を渡されたら BLOCK（黙って GPU↔CPU を混ぜない）。"""
    raw = torch.zeros(1, 512)
    with pytest.raises((BlockError, ValueError, TypeError)):
        dynamic_route(raw, torch.tensor([0]), (0,), DynamicPolicy(threshold=0.5, token_cap=16, layer_cap=2), phase="decode")


def test_route_layer_returns_the_routing_on_the_logits_device() -> None:
    """DynamicRouting.route_layer の Route は logits と同じ device（置き場の値は CPU の numpy/bytes のまま）。"""
    from vtrino_engine.backends.reference.dynamic_runtime import LAYERS

    resident = DynamicResident(480, LAYERS, 512, loader=lambda layer, expert: (layer, expert), expert_bytes=8)
    routing = DynamicRouting(resident, DynamicPolicy(threshold=0.5, token_cap=16, layer_cap=2), expert_bytes=8)
    routing.begin_token(1)
    logits = torch.zeros(1, 512)
    logits[0, 3] = 4.0
    route = routing.route_layer(0, logits, "decode")
    assert route.ids.device == logits.device and route.weights.device == logits.device


def test_engine_toy_dynamic_matches_reference_greedy_and_records_overlap_mode(tmp_path: Path) -> None:
    """toy 配布で、動的 cache の engine（torch cpu）が reference と同じ greedy token 列を出す。

    重なりの口（overlap）は既定で同期。同期の結果と、重なり口の観測（overlap の有無）が記録されることを確かめる。
    """
    from vtrino_engine.backends.reference.ops import ReferenceBackend
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
    from vtrino_engine.backends.torch_device.hybrid import HybridPolicy

    ensure_native_moe_lib()
    _, sha = _write_distribution(tmp_path, toy_geometry())
    ref = Engine.from_distribution(tmp_path, manifest_sha256=sha, config=EngineConfig(speculative=None))
    dev = Engine.from_distribution(tmp_path, manifest_sha256=sha, config=EngineConfig(speculative=None),
                                   backend=TorchDeviceBackend("cpu", policy=HybridPolicy(device_min_tokens=16)))
    assert type(ref.backend) is ReferenceBackend
    msgs = [{"role": "user", "content": "hi"}]
    a = ref.generate(msgs, sampling=GREEDY, max_tokens=3, stop=(), request_id="ea-ref")
    b = dev.generate(msgs, sampling=GREEDY, max_tokens=3, stop=(), request_id="ea-dev")
    assert a.generated == b.generated
    doc = b.p2t.dynamic
    assert doc is not None and doc["loaded_experts"] > 0
    assert doc["overlap"] == "sync"


@pytest.mark.parametrize("selection", ["refill", "drop"])
def test_dynamic_cache_device_path_matches_reference_on_every_token(tmp_path: Path, selection: str) -> None:
    """動的 cache の値を device 経路（prefill 相当の tile 計算）で計算しても、reference と同じ token 列になる。

    device_min_tokens=1 で全呼出しを device 経路にする（decode も device を通す）。CPU の代用 lane の検査であり、
    CUDA の転送・帯域・stream の検査ではない（gpu-pending）。選択は refill（既定）と drop（明示）の両方（E-H11）。
    """
    from vtrino_engine.backends.reference.ops import ReferenceBackend
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
    from vtrino_engine.backends.torch_device.hybrid import HybridPolicy

    config = EngineConfig(speculative=None, dynamic_policy=DynamicPolicy(selection=selection), allow_legacy_policy=selection == "drop")
    _, sha = _write_distribution(tmp_path, toy_geometry(), policy=config.dynamic_policy)
    if selection == "drop":
        with pytest.raises(BlockError, match="policy/budget"):
            Engine.from_distribution(tmp_path, manifest_sha256=sha, config=EngineConfig(speculative=None, allow_legacy_policy=True))
    ref = Engine.from_distribution(tmp_path, manifest_sha256=sha, config=config)
    dev_backend = TorchDeviceBackend("cpu", policy=HybridPolicy(device_min_tokens=1))
    dev = Engine.from_distribution(tmp_path, manifest_sha256=sha, config=config, backend=dev_backend)
    assert type(ref.backend) is ReferenceBackend
    msgs = [{"role": "user", "content": "hi"}]
    a = ref.generate(msgs, sampling=GREEDY, max_tokens=3, stop=(), request_id="ea-ref-all")
    b = dev.generate(msgs, sampling=GREEDY, max_tokens=3, stop=(), request_id="ea-dev-all")
    assert a.generated == b.generated
    assert dev_backend.route_counts["device"] > 0 and dev_backend.route_counts["cpu"] == 0
    assert b.p2t.dynamic is not None and b.p2t.dynamic["loaded_experts"] > 0
    assert a.p2t.dynamic is not None and a.p2t.dynamic["selection"] == b.p2t.dynamic["selection"] == selection
    assert a.p2t.dynamic["refilled_lanes"] == b.p2t.dynamic["refilled_lanes"]
    assert (b.p2t.dynamic["refilled_lanes"] > 0) is (selection == "refill")


def test_device_routed_output_is_bit_identical_to_reference_for_a_dynamic_route(tmp_path: Path) -> None:
    """動的 cache の値で、device 経路の routed MoE 出力が reference と bit 一致する（token 列より強い検査）。"""
    from vtrino_engine.backends.base import Route
    from vtrino_engine.backends.reference.dynamic_runtime import DynamicRouting
    from vtrino_engine.backends.reference.ops import ReferenceBackend
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
    from vtrino_engine.backends.torch_device.hybrid import HybridPolicy
    from vtrino_engine.routed.dynamic import DynamicLayer
    from vtrino_engine.routed.dynamic_types import DynamicPolicy

    _, sha = _write_distribution(tmp_path, toy_geometry())
    ref = Engine.from_distribution(tmp_path, manifest_sha256=sha, config=EngineConfig(speculative=None))
    dev_backend = TorchDeviceBackend("cpu", policy=HybridPolicy(device_min_tokens=1))
    dev = Engine.from_distribution(tmp_path, manifest_sha256=sha, config=EngineConfig(speculative=None), backend=dev_backend)
    assert ref.residency is None or ref.dynamic is not None
    resident = dev.residency
    assert resident is not None
    routing = DynamicRouting(resident, DynamicPolicy(threshold=0.005, token_cap=16, layer_cap=2), expert_bytes=resident.expert_bytes)
    routing.begin_token(2)
    torch.manual_seed(0)
    x = torch.randn(2, toy_geometry().hidden).to(torch.bfloat16)
    logits = torch.randn(2, 512)
    route = routing.route_layer(0, logits, "prefill")
    experts_dev = DynamicLayer(resident, 0)
    # 参照の入力は、同じ bytes を loader の _split_expert で切った 9 tensor（参照の正本の形）。
    from vtrino_engine.backends.reference.loader import _split_expert

    chosen = sorted({int(v) for v in route.ids.reshape(-1).tolist()})
    experts_ref = {e: _split_expert(0, e, resident.source.record(0, e), resident.raw(0, e)) for e in chosen}
    out_dev = dev_backend.routed_moe(x, Route(route.ids, route.weights), experts_dev, {e: e for e in experts_dev})
    # 本当に device 経路を通ったことを確かめる（E-H10 で 2 段 cache の経路の計数が増えた。それらは 0 のまま）
    assert dev_backend.route_counts == {"cpu": 0, "device": 1, "two_tier": 0, "two_tier_staged": 0}
    out_ref = ReferenceBackend().routed_moe(x, Route(route.ids, route.weights), experts_ref, {e: e for e in experts_ref})
    assert torch.equal(out_dev.view(torch.int16).cpu(), out_ref.view(torch.int16).cpu())
