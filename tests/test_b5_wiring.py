"""B5 の結線（plugin.register → install_routed → 実体の組立て）の CPU 検査。実 vLLM・CUDA は使わず、偽の module と偽の実体を注入する。

確かめること:
- 仮の BLOCK 関数（_routed_stage_factory・_routed_apply_factory）は無くなっている。
- register が install_routed に渡す make_stage は、model runner の device から作った実体（mask・観測・違反 counter・
  hook・copy backend・repack・bridge・寸法）を routed_assemble.build_stage_factory へ渡す。
- make_apply は load 後段の違反 counter を共有し、vLLM の fused_marlin_moe と quant 型 id を渡す。
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch

from vtrino_vllm import plugin, routed_assemble
from vtrino_vllm.errors import BlockError
from vtrino_vllm.hardware import GiB, HardwareInfo
from vtrino_vllm.moe_hook import MoeRunnerHook
from vtrino_vllm.routed_runtime import RoutedStage, RoutedStageConfig
from vtrino_vllm.server_bridge import WorkerBridge
from vtrino_vllm.vllm_mask import PoolMask
from vtrino_vllm.vllm_observe import StaticObserver


class _FakeCopy:
    """CudaCopyBackend の偽物（CPU。引数だけを記録する）。"""

    def __init__(self, *, slots: int, payload_bytes: int, device: int = 0) -> None:
        """置き場の寸法と device 番号を記録する。"""
        self.slots = slots
        self.payload_bytes = payload_bytes
        self.device = device
        self.address = 0


class _FakeRunner:
    """GPUModelRunner の偽物（device・最大 token 数・モデルを持つ）。"""

    def __init__(self, text_config: dict[str, Any]) -> None:
        """CPU device の偽 runner を作る。"""
        self.device = torch.device("cpu")
        self.max_num_tokens = 8
        self.model = types.SimpleNamespace(layers=[])
        self.text_config = text_config


def _fake_vllm_modules(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """vllm の import 先（_custom_ops・fused_moe の marlin・scalar_type）を偽で置く。戻り値は検査用の記録。"""
    calls: dict[str, Any] = {"repack": [], "marlin": []}

    def gptq_marlin_repack(**kwargs: Any) -> torch.Tensor:
        """偽の repack（入力をそのまま返す。引数を記録する）。"""
        calls["repack"].append(kwargs)
        return kwargs["b_q_weight"]

    def fused_marlin_moe(**kwargs: Any) -> torch.Tensor:
        """偽の Marlin（出力は hidden と同じ形）。"""
        calls["marlin"].append(kwargs)
        return torch.zeros_like(kwargs["hidden_states"])

    ops = types.ModuleType("vllm._custom_ops")
    ops.gptq_marlin_repack = gptq_marlin_repack  # type: ignore[attr-defined]
    marlin = types.ModuleType("vllm.model_executor.layers.fused_moe.experts.marlin_moe")
    marlin.fused_marlin_moe = fused_marlin_moe  # type: ignore[attr-defined]
    scalar = types.ModuleType("vllm.scalar_type")
    float4 = types.SimpleNamespace(id=7)
    scalar.scalar_types = types.SimpleNamespace(float4_e2m1f=float4)  # type: ignore[attr-defined]
    for name, module in {
        "vllm": types.ModuleType("vllm"),
        "vllm._custom_ops": ops,
        "vllm.model_executor.layers.fused_moe.experts.marlin_moe": marlin,
        "vllm.scalar_type": scalar,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    return calls


def _register_with_fakes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, text_config: dict[str, Any]) -> dict[str, Any]:
    """register を偽の vLLM・偽の install_routed で走らせ、install_routed に渡された引数を返す。"""
    fake = types.ModuleType("vllm")
    fake.__version__ = "0.31.0"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", fake)
    model = tmp_path / "config.json"
    model.write_text(__import__("json").dumps(text_config), encoding="utf-8")
    dist = tmp_path / "dist"
    dist.mkdir()
    monkeypatch.setenv(plugin.ENV_MODEL_CONFIG, str(model))
    monkeypatch.setenv(plugin.ENV_DIST_ROOT, str(dist))
    cfg = tmp_path / "vtrino-bf16.json"
    cfg.write_text(__import__("json").dumps({"kv_mode": "bf16"}), encoding="utf-8")
    monkeypatch.setenv(plugin.ENV_CONFIG, str(cfg))
    monkeypatch.delenv(plugin.ENV_VLLM_ROOT, raising=False)
    monkeypatch.setattr(
        plugin,
        "detect_hardware",
        lambda **_: HardwareInfo(
            gpu_total_bytes=512 * GiB,
            gpu_free_bytes=500 * GiB,
            host_ram_bytes=512 * GiB,
            nvme_free_bytes=2000 * GiB,
            unified=True,
            device_name="synthetic",
        ),
    )
    monkeypatch.setattr(plugin, "install_ngram", lambda settings, root: None)
    monkeypatch.setattr(plugin, "install_server", lambda settings, root: None)
    captured: dict[str, Any] = {}
    monkeypatch.setattr(plugin, "install_routed", lambda **kwargs: captured.update(kwargs))
    plugin.register()
    return captured


def test_placeholder_blocking_factories_are_gone() -> None:
    """仮の BLOCK 関数は plugin に残っていない（register から本物の実体が渡る）。"""
    assert not hasattr(plugin, "_routed_stage_factory")
    assert not hasattr(plugin, "_routed_apply_factory")


def test_register_blocks_without_dist_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, text_config: dict[str, Any]) -> None:
    """VTRINO_VLLM_DIST_ROOT が無ければ、vLLM がある環境の register は BLOCK する（黙って routed を止めない）。

    vLLM の root 指定（SHA 検査）は無効にしておき、dist 検査の理由を見る。
    """
    fake = types.ModuleType("vllm")
    fake.__version__ = "0.31.0"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", fake)
    model = tmp_path / "config.json"
    model.write_text(__import__("json").dumps(text_config), encoding="utf-8")
    monkeypatch.setenv(plugin.ENV_MODEL_CONFIG, str(model))
    cfg = tmp_path / "vtrino-bf16.json"
    cfg.write_text(__import__("json").dumps({"kv_mode": "bf16"}), encoding="utf-8")
    monkeypatch.setenv(plugin.ENV_CONFIG, str(cfg))
    monkeypatch.delenv(plugin.ENV_VLLM_ROOT, raising=False)
    monkeypatch.delenv(plugin.ENV_DIST_ROOT, raising=False)
    monkeypatch.setattr(
        plugin,
        "detect_hardware",
        lambda **_: HardwareInfo(
            gpu_total_bytes=512 * GiB,
            gpu_free_bytes=500 * GiB,
            host_ram_bytes=512 * GiB,
            nvme_free_bytes=2000 * GiB,
            unified=True,
            device_name="synthetic",
        ),
    )
    monkeypatch.setattr(plugin, "install_ngram", lambda settings, root: None)
    monkeypatch.setattr(plugin, "install_server", lambda settings, root: None)
    with pytest.raises(BlockError, match=plugin.ENV_DIST_ROOT):
        plugin.register()


def test_make_stage_builds_real_objects_and_calls_build_stage_factory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, text_config: dict[str, Any]
) -> None:
    """make_stage は model runner の device から mask・観測・違反 counter・hook・copy backend・repack・bridge・寸法を作って渡す。"""
    from vtrino_vllm import cuda_copy

    monkeypatch.setattr(cuda_copy, "CudaCopyBackend", _FakeCopy)
    _fake_vllm_modules(monkeypatch)
    recorded: dict[str, Any] = {}

    def fake_build(**kwargs: Any) -> Any:
        """build_stage_factory の引数を記録し、偽の load 後段（結果を返す）を返す。"""
        recorded.update(kwargs)
        return lambda runner: RoutedStage(steps=["fake"])

    monkeypatch.setattr(routed_assemble, "build_stage_factory", fake_build)
    captured = _register_with_fakes(monkeypatch, tmp_path, text_config)
    runner = _FakeRunner(text_config)
    stage = captured["make_stage"](runner)
    assert stage.steps == ["fake"]
    assert isinstance(recorded["mask"], PoolMask)
    assert isinstance(recorded["observer"], StaticObserver)
    assert isinstance(recorded["hook"], MoeRunnerHook)
    assert recorded["violations"].dtype == torch.int64 and recorded["violations"].dim() == 0
    assert recorded["violations"].device == torch.device("cpu")
    child = recorded["make_child"](6, 1024)
    assert isinstance(child, _FakeCopy) and child.slots == 6 and child.payload_bytes == 1024
    assert callable(recorded["repack"])
    bridge = recorded["make_bridge"](object())
    assert isinstance(bridge, WorkerBridge)
    config = recorded["config"]
    assert isinstance(config, RoutedStageConfig)
    assert (config.layers, config.experts, config.hidden, config.mid) == (48, 512, 2560, 640)
    assert config.budget == 6300 and config.routed_all == "cpu"
    assert recorded["dist_root"].name == "dist"


def test_make_apply_shares_violation_counter_and_uses_real_marlin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, text_config: dict[str, Any]
) -> None:
    """build_apply_factory は counter・quant 型 id・fused_marlin_moe・is_capturing を偽の vLLM と実体から受け取る。"""
    from vtrino_vllm import cuda_copy

    monkeypatch.setattr(cuda_copy, "CudaCopyBackend", _FakeCopy)
    _fake_vllm_modules(monkeypatch)
    recorded: dict[str, Any] = {}

    def fake_build_apply(**kwargs: Any) -> Any:
        """build_apply_factory の引数を記録し、偽の make_apply を返す。"""
        recorded.update(kwargs)
        return lambda index, stage: lambda x, w, i: index

    monkeypatch.setattr(routed_assemble, "build_apply_factory", fake_build_apply)
    monkeypatch.setattr(routed_assemble, "build_stage_factory", lambda **kwargs: lambda runner: RoutedStage())
    captured = _register_with_fakes(monkeypatch, tmp_path, text_config)
    with pytest.raises(BlockError, match="違反 counter"):
        captured["make_apply"](0, RoutedStage())
    captured["make_stage"](_FakeRunner(text_config))
    assert callable(captured["make_apply"](0, RoutedStage()))
    assert recorded["quant_type_id"] == 7
    assert callable(recorded["fused_marlin"]) and recorded["fused_marlin"].__name__ == "fused_marlin_moe"
    assert recorded["counter"].dtype == torch.int64 and recorded["counter"].dim() == 0
    assert recorded["is_capturing"] is torch.cuda.is_current_stream_capturing


def test_build_stage_is_wired_into_register_not_placeholder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, text_config: dict[str, Any]
) -> None:
    """install_routed に渡る make_stage・make_apply は、仮の BLOCK 関数ではなく routed_assemble の実体である。"""
    from vtrino_vllm import cuda_copy

    monkeypatch.setattr(cuda_copy, "CudaCopyBackend", _FakeCopy)
    _fake_vllm_modules(monkeypatch)
    captured = _register_with_fakes(monkeypatch, tmp_path, text_config)
    assert captured["make_stage"].__name__ == "make_stage"
    assert captured["make_apply"].__name__ == "make_apply"
    assert "placeholder" not in str(captured["make_stage"].__qualname__)
    assert Path(sys.modules["vtrino_vllm.plugin"].__file__ or "").name == "plugin.py"
