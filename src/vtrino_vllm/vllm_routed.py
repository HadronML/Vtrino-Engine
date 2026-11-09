"""routed の差し替え（部品B4、item 1・2・3。vLLM 0.31.0 の実 object に接続する）。

- `install_routed(...)` は `install_server` と同じ流儀で、SHA 検査 → vLLM の import → 属性の包み込み、の順に行う。
  同一 process の二重 install は、設定が同じなら no-op、違えば BLOCK。
- 差し替えるもの（vLLM 0.31.0 の file:line は `vllm_contract.SITES` が根拠）:
  (a) `GPUModelRunner.load_model`（v1/worker/gpu/model_runner.py:367）を包み、元の load の後に load 後段を1回実行する。
      後段の結果から、全層の呼出し（層番号 → 呼出し）を1回だけ作り、process 内の表 `_INSTALLED[CALLS_KEY]` に置く。
  (b) `ModelOptNvFp4FusedMoE.create_weights`（modelopt.py:857）を包み、routed の parameter を meta device に作る。
      checkpoint の読込は読み捨てる（`_discard_loader`）。routed の GPU 確保を止める。
  (c) `ModelOptNvFp4FusedMoE.process_weights_after_loading`（modelopt.py:973）は routed の層では呼ばない
      （kernel 形式は起動段が CPU 表に作る）。
  (d) `ModelOptNvFp4FusedMoE.apply`（modelopt.py:1097）は層番号（`extract_layer_index(layer.layer_name)`）で表から引くだけ。
      forward ごとに呼出しを作らない。表が無い・層が無いなら BLOCK。
- 戻り値・副作用は持たない（登録のみ）。vLLM の import は install の中でだけ行う（CPU のテストは偽モジュールで検査する）。
"""

from __future__ import annotations

import importlib
import importlib.util
from collections.abc import Callable
from pathlib import Path
from typing import Any

from vtrino_vllm.errors import BlockError
from vtrino_vllm.p2t import LAYERS
from vtrino_vllm.patches import PatchTarget, verify_patch_targets
from vtrino_vllm.vllm_contract import FILE_SHA256, check_sites

ROUTED_INSTALL_ATTR = "_vtrino_routed_loaded"
ROUTED_META_ATTR = "_vtrino_routed_meta"
CALLS_KEY = "calls"
_INSTALLED: dict[str, Any] = {}


def _targets() -> tuple[PatchTarget, ...]:
    """routed 差し替えが触る全ファイルの SHA 固定。"""
    return tuple(PatchTarget(relpath, sha) for relpath, sha in sorted(FILE_SHA256.items()))


def _resolve_vllm_root(root: Path | None) -> Path:
    """import される vLLM の root を特定し、指定された root と一致するか確かめる。"""
    spec = importlib.util.find_spec("vllm")
    if spec is None or spec.submodule_search_locations is None:
        raise BlockError("vLLM root を特定できない")
    actual = Path(next(iter(spec.submodule_search_locations)))
    if root is not None and root.resolve() != actual.resolve():
        raise BlockError("SHA 検査 root と import する vLLM root が不一致")
    return actual


def _discard_loader(param: Any, *args: Any, **kwargs: Any) -> bool:
    """routed の checkpoint 読込を読み捨てる。配布の routed/ は起動段が CPU 表へ読むため、ここでは GPU にも CPU にも溜めない。

    読込成功として True を返す（loader の検査は、process_weights_after_loading を持つ quant method の parameter を読込済みとみなす。
    default_loader.py:509-515）。
    """
    return True


def install_routed(
    *,
    settings_key: str,
    root: Path | None,
    make_stage: Callable[[Any], Any],
    make_apply: Callable[[int, Any], Callable[..., Any]],
    layers: int = LAYERS,
) -> None:
    """全対象の SHA と接続点を検査してから、load_model・create_weights・process・apply を包む。二重 install は同じ設定なら no-op。

    make_stage(model_runner) は load 後段（run_load_model_stage 相当）を実行して結果を返す（1回だけ）。
    make_apply(layer_index, stage) は、層 layer_index の MoE 呼出し（x・topk_weights・topk_ids を受ける関数）を返す。
    load 後段の直後に全 `layers` 層ぶん1回ずつ呼ばれ、表に置かれる。forward ごとには呼ばない。
    """
    if _INSTALLED:
        if _INSTALLED.get("key") != settings_key:
            raise BlockError("同 process の routed 差し替え設定を変更できない")
        return
    actual = _resolve_vllm_root(root)
    verify_patch_targets(actual, _targets())
    check_sites(actual)
    model_runner_mod: Any = importlib.import_module("vllm.v1.worker.gpu.model_runner")
    modelopt_mod: Any = importlib.import_module("vllm.model_executor.layers.quantization.modelopt")
    utils_mod: Any = importlib.import_module("vllm.model_executor.models.utils")
    extract_layer_index = utils_mod.extract_layer_index
    runner_cls = model_runner_mod.GPUModelRunner
    nvfp4_cls = modelopt_mod.ModelOptNvFp4FusedMoE
    original_load = runner_cls.load_model
    original_create = nvfp4_cls.create_weights
    original_process = nvfp4_cls.process_weights_after_loading
    original_apply = nvfp4_cls.apply

    def load_model(self: Any, *args: Any, **kwargs: Any) -> None:
        """元の load の後に、routed の load 後段を1回だけ実行し、全層の呼出しを表に置く。"""
        original_load(self, *args, **kwargs)
        if getattr(self, ROUTED_INSTALL_ATTR, False) or CALLS_KEY in _INSTALLED:
            raise BlockError("BLOCK 同じ runner で load 後段が二重に走った")
        setattr(self, ROUTED_INSTALL_ATTR, True)
        stage = make_stage(self)
        _INSTALLED[CALLS_KEY] = {index: make_apply(index, stage) for index in range(layers)}

    def create_weights(
        self: Any,
        layer: Any,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: Any,
        **extra_weight_attrs: Any,
    ) -> None:
        """routed の parameter を meta device に作り、checkpoint の読込を読み捨てる（GPU の確保を止める）。"""
        import torch

        attrs = dict(extra_weight_attrs)
        attrs["weight_loader"] = _discard_loader
        with torch.device("meta"):
            original_create(self, layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype, **attrs)
        setattr(layer, ROUTED_META_ATTR, True)

    def process_weights_after_loading(self: Any, layer: Any) -> None:
        """routed の層では kernel 形式への変換を呼ばない（起動段が CPU 表を作る）。他の層は元の処理のまま。"""
        if getattr(layer, ROUTED_META_ATTR, False):
            return
        original_process(self, layer)

    def apply(self: Any, layer: Any, x: Any, topk_weights: Any, topk_ids: Any, shared_experts: Any, shared_experts_input: Any) -> Any:
        """routed の MoE 呼出しを、load 後段で作った層の表から引く（forward ごとに作らない）。shared expert は runner 側で実行済み。

        層番号は layer_name から extract_layer_index で得る（routed_experts.py:108）。
        """
        calls: dict[int, Callable[..., Any]] | None = _INSTALLED.get(CALLS_KEY)
        if calls is None:
            raise BlockError("BLOCK load 後段の前に routed の apply が呼ばれた")
        layer_index = int(extract_layer_index(layer.layer_name))
        call = calls.get(layer_index)
        if call is None:
            raise BlockError(f"BLOCK 層 {layer_index} の routed 呼出しが表に無い")
        return call(x, topk_weights, topk_ids)

    runner_cls.load_model = load_model
    nvfp4_cls.create_weights = create_weights
    nvfp4_cls.process_weights_after_loading = process_weights_after_loading
    nvfp4_cls.apply = apply
    _INSTALLED["key"] = settings_key
    _INSTALLED["original_load"] = original_load
    _INSTALLED["original_create"] = original_create
    _INSTALLED["original_process"] = original_process
    _INSTALLED["original_apply"] = original_apply
