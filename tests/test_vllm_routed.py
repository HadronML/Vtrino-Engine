"""routed の差し替え（vllm_routed）の規則の検査（CPU・偽の vLLM モジュール）。

偽の `vllm.v1.worker.gpu.model_runner` と `vllm.model_executor.layers.quantization.modelopt` を sys.modules に入れて、
差し替えの規則を確かめる。
- SHA 検査が先、二重 install は設定が同じなら no-op、load 後段は元の load の後に1回だけ。
- load 後段の結果から、全層の呼出しを load の時点で1回ずつ作る。apply は表から引くだけ（forward ごとに作らない）。
- routed の parameter は meta device に作り、checkpoint の読込は読み捨てる。routed の変換は起動段が行うため元の変換を呼ばない。
実 vLLM の挙動（dtype・shape・bit 一致）は GPU で確かめる。
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any, ClassVar

import pytest
import torch

from vtrino_vllm import vllm_routed
from vtrino_vllm.errors import BlockError

LAYERS = 48


class _FakeRoutedExperts(torch.nn.Module):
    """RoutedExperts の偽物（nn.Module。create_weights が parameter を登録する先）。"""

    def __init__(self, layer_name: str) -> None:
        """層名だけを持つ。"""
        super().__init__()
        self.layer_name = layer_name


def _fake_vllm(monkeypatch: pytest.MonkeyPatch) -> tuple[type, type]:
    """偽の GPUModelRunner（load_model）と ModelOptNvFp4FusedMoE（create_weights・process・apply）を登録する。"""

    class GPUModelRunner:
        """load_model を持つ偽の runner。"""

        def load_model(self, *args: Any, **kwargs: Any) -> None:
            """元の load（モデルを作るだけ）。"""
            self.model = types.SimpleNamespace(layers=[])

    class ModelOptNvFp4FusedMoE:
        """create_weights・process_weights_after_loading・apply を持つ偽の quant method。"""

        processed_layers: ClassVar[list[Any]] = []

        def create_weights(
            self,
            layer: Any,
            num_experts: int,
            hidden_size: int,
            intermediate_size_per_partition: int,
            params_dtype: torch.dtype,
            **extra_weight_attrs: Any,
        ) -> None:
            """元の create（現在の既定 device に routed の parameter を作り、weight_loader を付ける）。"""
            loader = extra_weight_attrs.get("weight_loader")
            specs = (
                ("w13_weight", (num_experts, 2 * intermediate_size_per_partition, hidden_size // 2)),
                ("w2_weight", (num_experts, hidden_size, intermediate_size_per_partition // 2)),
            )
            for name, shape in specs:
                param = torch.nn.Parameter(torch.empty(shape, dtype=torch.uint8), requires_grad=False)
                param.weight_loader = loader  # type: ignore[attr-defined]
                layer.register_parameter(name, param)

        def process_weights_after_loading(self, layer: Any) -> None:
            """元の変換（呼ばれた layer を記録する）。"""
            self.processed_layers.append(layer)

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


@pytest.fixture(autouse=True)
def _reset_install(monkeypatch: pytest.MonkeyPatch) -> None:
    """各テストの前に install の状態を空にする（同 process の状態を持ち越さない）。"""
    monkeypatch.setattr(vllm_routed, "_INSTALLED", {})


def _patch_targets_ok(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """SHA と接続点の検査は偽の vLLM では通らないので、この検査を通す（規則の検査は別テストで行う）。"""
    monkeypatch.setattr(vllm_routed, "verify_patch_targets", lambda root, targets: None)
    monkeypatch.setattr(vllm_routed, "check_sites", lambda root: None)
    monkeypatch.setattr(vllm_routed, "_resolve_vllm_root", lambda root: tmp_path)


def _install(make_stage: Any, make_apply: Any = None, layers: int = LAYERS) -> None:
    """既定の偽の設定で install する。make_apply の既定は、呼ばれたら値を返す呼出し可能を作る。"""
    if make_apply is None:
        make_apply = _echo_apply
    vllm_routed.install_routed(settings_key="k", root=None, layers=layers, make_stage=make_stage, make_apply=make_apply)


def _echo_apply(index: int, stage: Any) -> Any:
    """層番号を識別子にして返す呼出し（テスト用）。"""
    return lambda x, w, i: ("routed", index)


def test_install_blocks_before_import_when_sha_mismatch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """SHA が一致しなければ、vLLM を import する前に BLOCK する（何も差し替えない）。"""
    runner_cls, _ = _fake_vllm(monkeypatch)

    def bad(root: Path, targets: Any) -> None:
        """SHA 不一致を模す。"""
        raise BlockError("差し込み対象の SHA 不一致")

    monkeypatch.setattr(vllm_routed, "verify_patch_targets", bad)
    monkeypatch.setattr(vllm_routed, "_resolve_vllm_root", lambda root: tmp_path)
    original = runner_cls.load_model
    with pytest.raises(BlockError, match="SHA"):
        _install(lambda r: None)
    assert runner_cls.load_model is original


def test_install_wraps_once_and_rejects_other_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """install は load_model・apply・create_weights・process を包む。同じ設定の二重 install は no-op、違う設定は BLOCK。"""
    runner_cls, nvfp4_cls = _fake_vllm(monkeypatch)
    _patch_targets_ok(monkeypatch, tmp_path)
    original_load = runner_cls.load_model
    original_create = nvfp4_cls.create_weights
    _install(lambda r: "stage")
    assert runner_cls.load_model is not original_load
    assert nvfp4_cls.create_weights is not original_create
    _install(lambda r: "stage")
    with pytest.raises(BlockError, match="変更できない"):
        vllm_routed.install_routed(settings_key="other", root=None, layers=LAYERS, make_stage=lambda r: None, make_apply=_echo_apply)


def test_load_model_runs_stage_once_after_original(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """load_model は元の load の後に load 後段を1回だけ実行し、二重の実行は BLOCK する。"""
    runner_cls, _ = _fake_vllm(monkeypatch)
    _patch_targets_ok(monkeypatch, tmp_path)
    order: list[str] = []
    original = runner_cls.load_model

    def recording_load(self: Any, *args: Any, **kwargs: Any) -> None:
        """元の load の呼出しを記録する。"""
        order.append("original")
        original(self, *args, **kwargs)

    runner_cls.load_model = recording_load
    _install(lambda r: order.append("stage") or "stage-result")
    runner = runner_cls()
    runner.load_model()
    assert order == ["original", "stage"]
    with pytest.raises(BlockError):
        runner.load_model()


def test_make_apply_builds_every_layer_once_at_load(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """全48層の呼出しは load の後段で1回ずつ作られる。forward（apply）ごとには作らない（CUDA graph と毎 step の生成を避ける）。"""
    runner_cls, nvfp4_cls = _fake_vllm(monkeypatch)
    _patch_targets_ok(monkeypatch, tmp_path)
    built: list[int] = []

    def make_apply(index: int, stage: Any) -> Any:
        """層番号を記録し、呼出しを返す。"""
        built.append(index)
        return lambda x, w, i: ("routed", index)

    _install(lambda r: "stage", make_apply)
    runner_cls().load_model()
    assert built == list(range(LAYERS))
    method = nvfp4_cls()
    layer = _FakeRoutedExperts("model.layers.7.mlp.experts")
    for _ in range(2):
        assert method.apply(layer, 1, 2, 3, None, None) == ("routed", 7)
    assert built == list(range(LAYERS))


def test_load_then_apply_uses_table_not_method_attribute(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """実際の呼出し経路（load_model → apply）で BLOCK しない。stage は runner に保存され、apply は層の表から引く。"""
    runner_cls, nvfp4_cls = _fake_vllm(monkeypatch)
    _patch_targets_ok(monkeypatch, tmp_path)
    _install(lambda r: "stage")
    runner_cls().load_model()
    method = nvfp4_cls()
    assert method.apply(_FakeRoutedExperts("model.layers.3.mlp.experts"), 1, 2, 3, None, None) == ("routed", 3)


def test_apply_blocks_before_load_and_for_missing_layer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """load 前の apply、表に無い層（48 以上）の apply は BLOCK する（黙って別の層を使わない）。"""
    runner_cls, nvfp4_cls = _fake_vllm(monkeypatch)
    _patch_targets_ok(monkeypatch, tmp_path)
    _install(lambda r: "stage")
    method = nvfp4_cls()
    with pytest.raises(BlockError):
        method.apply(_FakeRoutedExperts("model.layers.3.mlp.experts"), 1, 2, 3, None, None)
    runner_cls().load_model()
    with pytest.raises(BlockError, match="層"):
        method.apply(_FakeRoutedExperts("model.layers.60.mlp.experts"), 1, 2, 3, None, None)


def test_create_weights_keeps_routed_on_meta_and_discards_checkpoint(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """routed の parameter は meta に作られ、checkpoint の読込は読み捨てられる（元の weight_loader を呼ばない）。"""
    _runner_cls, nvfp4_cls = _fake_vllm(monkeypatch)
    _patch_targets_ok(monkeypatch, tmp_path)
    _install(lambda r: None)
    method = nvfp4_cls()
    layer = _FakeRoutedExperts("model.layers.0.mlp.experts")
    seen_loader: list[Any] = []

    def checkpoint_loader(param: Any, weight: Any) -> None:
        """元の weight_loader（呼ばれたら記録する。読み捨てなら呼ばれない）。"""
        seen_loader.append(param)

    method.create_weights(layer, 4, 8, 16, torch.float32, weight_loader=checkpoint_loader)
    names = {name for name, _ in layer.named_parameters()}
    assert names == {"w13_weight", "w2_weight"}
    for _name, param in layer.named_parameters():
        assert param.device.type == "meta"
        param.weight_loader(param, torch.ones(param.shape, dtype=param.dtype))
        assert param.device.type == "meta"
    assert seen_loader == []
    assert torch.nn.Linear(8, 8).weight.device.type == "cpu"


def test_process_weights_after_loading_skips_routed_conversion(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """routed の層では vLLM の変換（kernel 形式への変換）を呼ばない（起動段が CPU 表を作る）。他の層は従来どおり。"""
    _runner_cls, nvfp4_cls = _fake_vllm(monkeypatch)
    _patch_targets_ok(monkeypatch, tmp_path)
    _install(lambda r: None)
    method = nvfp4_cls()
    routed = _FakeRoutedExperts("model.layers.1.mlp.experts")
    method.create_weights(routed, 4, 8, 16, torch.float32, weight_loader=None)
    nvfp4_cls.processed_layers.clear()
    method.process_weights_after_loading(routed)
    assert nvfp4_cls.processed_layers == []
    other = _FakeRoutedExperts("model.layers.2.mlp.experts")
    method.process_weights_after_loading(other)
    assert nvfp4_cls.processed_layers == [other]
