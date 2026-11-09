"""routed の差し替え（vllm_routed）と組立て（routed_assemble）の規則の検査（CPU・偽の vLLM モジュール）。

偽の `vllm.v1.worker.gpu.model_runner` と `vllm.model_executor.layers.quantization.modelopt` を sys.modules に入れて、
差し替えの規則（SHA 検査が先・二重 install・load 後段の二重実行・apply の順序）を確かめる。
実 vLLM の挙動（dtype・shape・bit 一致）は GPU で確かめる。
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import pytest

from vtrino_vllm import vllm_routed
from vtrino_vllm.errors import BlockError


def _fake_vllm(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[type, type]:
    """偽の GPUModelRunner（load_model）と ModelOptNvFp4FusedMoE（apply）を import できる形で登録する。"""

    class GPUModelRunner:
        """load_model を持つ偽の runner。"""

        def load_model(self, *args: Any, **kwargs: Any) -> None:
            """元の load（何もしない）。"""
            self.model = types.SimpleNamespace(layers=[])

    class ModelOptNvFp4FusedMoE:
        """apply を持つ偽の quant method。"""

        def apply(self, layer: Any, x: Any, topk_weights: Any, topk_ids: Any, shared_experts: Any, shared_experts_input: Any) -> Any:
            """元の apply（識別用の値を返す）。"""
            return ("original", x)

    root = types.ModuleType("vllm")
    v1 = types.ModuleType("vllm.v1")
    worker = types.ModuleType("vllm.v1.worker")
    gpu = types.ModuleType("vllm.v1.worker.gpu")
    runner_mod = types.ModuleType("vllm.v1.worker.gpu.model_runner")
    runner_mod.GPUModelRunner = GPUModelRunner  # type: ignore[attr-defined]
    model_executor = types.ModuleType("vllm.model_executor")
    layers = types.ModuleType("vllm.model_executor.layers")
    quant = types.ModuleType("vllm.model_executor.layers.quantization")
    modelopt = types.ModuleType("vllm.model_executor.layers.quantization.modelopt")
    modelopt.ModelOptNvFp4FusedMoE = ModelOptNvFp4FusedMoE  # type: ignore[attr-defined]
    models = types.ModuleType("vllm.model_executor.models")
    utils = types.ModuleType("vllm.model_executor.models.utils")
    utils.extract_layer_index = lambda name, num_attn_module=1: int(name.split(".")[2])  # type: ignore[attr-defined]
    modules = {
        "vllm": root,
        "vllm.v1": v1,
        "vllm.v1.worker": worker,
        "vllm.v1.worker.gpu": gpu,
        "vllm.v1.worker.gpu.model_runner": runner_mod,
        "vllm.model_executor": model_executor,
        "vllm.model_executor.layers": layers,
        "vllm.model_executor.layers.quantization": quant,
        "vllm.model_executor.layers.quantization.modelopt": modelopt,
        "vllm.model_executor.models": models,
        "vllm.model_executor.models.utils": utils,
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return GPUModelRunner, ModelOptNvFp4FusedMoE


def _no_apply(index: int, stage: Any) -> Any:
    """make_apply の未使用の既定（呼ばれない前提の呼出し可能を返す）。"""
    return lambda x, w, i: None


@pytest.fixture(autouse=True)
def _reset_install(monkeypatch: pytest.MonkeyPatch) -> None:
    """各テストの前に install の状態を空にする（同 process の状態を持ち越さない）。"""
    monkeypatch.setattr(vllm_routed, "_INSTALLED", {})


def _patch_targets_ok(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """SHA と接続点の検査は偽の vLLM では通らないので、この検査を通す（規則の検査は別テストで行う）。

    vLLM の場所の特定（find_spec）も偽の root へ差し替える。
    """
    monkeypatch.setattr(vllm_routed, "verify_patch_targets", lambda root, targets: None)
    monkeypatch.setattr(vllm_routed, "check_sites", lambda root: None)
    monkeypatch.setattr(vllm_routed, "_resolve_vllm_root", lambda root: tmp_path)


def test_install_blocks_before_import_when_sha_mismatch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """SHA が一致しなければ、vLLM を import する前に BLOCK する（何も差し替えない）。"""
    _fake_vllm(monkeypatch, tmp_path)

    def bad(root: Path, targets: Any) -> None:
        """SHA 不一致を模す。"""
        raise BlockError("差し込み対象の SHA 不一致")

    monkeypatch.setattr(vllm_routed, "verify_patch_targets", bad)
    monkeypatch.setattr(vllm_routed, "_resolve_vllm_root", lambda root: tmp_path)
    with pytest.raises(BlockError, match="SHA"):
        vllm_routed.install_routed(settings_key="k", root=None, make_stage=lambda r: None, make_apply=_no_apply)
    runner_cls = sys.modules["vllm.v1.worker.gpu.model_runner"].GPUModelRunner  # type: ignore[attr-defined]
    assert runner_cls.load_model.__name__ == "load_model" and not hasattr(runner_cls, "_vtrino_routed")


def test_install_wraps_load_model_and_apply_once(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """install は load_model と apply を包む。同じ設定の二重 install は no-op、違う設定は BLOCK。"""
    runner_cls, _nvfp4_cls = _fake_vllm(monkeypatch, tmp_path)
    _patch_targets_ok(monkeypatch, tmp_path)
    original_load = runner_cls.load_model
    vllm_routed.install_routed(settings_key="k", root=None, make_stage=lambda r: "stage", make_apply=_no_apply)
    assert runner_cls.load_model is not original_load
    vllm_routed.install_routed(settings_key="k", root=None, make_stage=lambda r: "stage", make_apply=_no_apply)
    with pytest.raises(BlockError, match="変更できない"):
        vllm_routed.install_routed(settings_key="other", root=None, make_stage=lambda r: None, make_apply=_no_apply)


def test_load_model_runs_stage_once_after_original(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """load_model は元の load の後に load 後段を1回だけ実行し、二重の実行は BLOCK する。"""
    runner_cls, _ = _fake_vllm(monkeypatch, tmp_path)
    _patch_targets_ok(monkeypatch, tmp_path)
    order: list[str] = []
    original = runner_cls.load_model

    def recording_load(self: Any, *args: Any, **kwargs: Any) -> None:
        """元の load の呼出しを記録する。"""
        order.append("original")
        original(self, *args, **kwargs)

    runner_cls.load_model = recording_load
    vllm_routed.install_routed(
        settings_key="k", root=None, make_stage=lambda r: order.append("stage") or "stage-result", make_apply=_no_apply
    )
    runner = runner_cls()
    runner.load_model()
    assert order == ["original", "stage"]
    assert runner._vtrino_routed_stage == "stage-result"  # type: ignore[attr-defined]
    with pytest.raises(BlockError):
        runner.load_model()


def test_apply_blocks_before_stage_and_uses_layer_name_index(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """load 後段の前の apply は BLOCK。後段の後は layer_name から層番号を得て make_apply に渡す。"""
    _runner_cls, nvfp4_cls = _fake_vllm(monkeypatch, tmp_path)
    _patch_targets_ok(monkeypatch, tmp_path)
    seen: list[int] = []

    def make_apply(index: int, stage: Any) -> Any:
        """層番号を記録し、呼出しを返す。"""
        seen.append(index)
        return lambda x, w, i: ("routed", index)

    vllm_routed.install_routed(settings_key="k", root=None, make_stage=lambda r: "stage", make_apply=make_apply)
    method = nvfp4_cls()
    layer = types.SimpleNamespace(layer_name="model.layers.7.mlp.experts")
    with pytest.raises(BlockError):
        method.apply(layer, 1, 2, 3, None, None)
    method._vtrino_routed_stage = "stage"  # type: ignore[attr-defined]
    assert method.apply(layer, 1, 2, 3, None, None) == ("routed", 7)
    assert seen == [7]
