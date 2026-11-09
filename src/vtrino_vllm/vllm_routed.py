"""routed の差し替えと load_model 後段の本体（部品B4、item 1・2・3。vLLM 0.31.0 の実 object に接続する）。

- `install_routed(settings, root, ...)` は `install_server` と同じ流儀で、SHA 検査 → vLLM の import → 属性の包み込み、の順に行う。
  同一 process の二重 install は、設定が同じなら no-op、違えば BLOCK。
- 差し替えるもの（vLLM 0.31.0 の file:line は `vllm_contract.SITES` が根拠）:
  (a) `GPUModelRunner.load_model`（v1/worker/gpu/model_runner.py:367）を包み、元の load の後に `run_load_model_stage` を呼ぶ。
  (b) `ModelOptNvFp4FusedMoE.apply`（modelopt.py:1097）を包み、routed の Marlin 呼出しを `SharedMarlinApply` に切り替える。
      層番号は `runner.layer_id`（moe_runner.py:945）から得る。
  (c) `ModelOptNvFp4FusedMoE.process_weights_after_loading`（modelopt.py:973）は routed の全 expert 変換を行わない
      （kernel 形式は起動段が CPU 表に作る。報告 §2-2）。
- 戻り値・副作用は持たない（登録のみ）。実 vLLM の import は install の中でだけ行う（CPU のテストは偽モジュールで検査する）。
"""

from __future__ import annotations

import importlib
import importlib.util
from collections.abc import Callable
from pathlib import Path
from typing import Any

from vtrino_vllm.errors import BlockError
from vtrino_vllm.patches import PatchTarget, verify_patch_targets
from vtrino_vllm.vllm_contract import FILE_SHA256, check_sites

ROUTED_INSTALL_ATTR = "_vtrino_routed_installed"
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


def install_routed(
    *,
    settings_key: str,
    root: Path | None,
    make_stage: Callable[[Any], Any],
    make_apply: Callable[[Any, Any], Callable[..., Any]],
) -> None:
    """全対象の SHA と接続点を検査してから、load_model と apply を包む。二重 install は同じ設定なら no-op。

    make_stage(model_runner) は、load 後段（run_load_model_stage 相当）を実行して結果を返す。
    make_apply(layer, stage) は、層 layer の MoE 呼出し（SharedMarlinApply 相当）を返す。
    いずれも呼出し側（GPU の起動経路）が、共有置き場・CUDA copy・repack を組み立てて渡す。
    """
    if _INSTALLED:
        if _INSTALLED.get("key") != settings_key:
            raise BlockError("同 process の routed 差し替え設定を変更できない")
        return
    actual = _resolve_vllm_root(root)
    verify_patch_targets(actual, _targets())
    check_sites(actual)
    model_runner_mod: Any = importlib.import_module("vllm.v1.worker.gpu.model_runner")
    marlin_mod: Any = importlib.import_module("vllm.model_executor.layers.quantization.modelopt")
    utils_mod: Any = importlib.import_module("vllm.model_executor.models.utils")
    extract_layer_index = utils_mod.extract_layer_index
    runner_cls = model_runner_mod.GPUModelRunner
    nvfp4_cls = marlin_mod.ModelOptNvFp4FusedMoE
    original_load = runner_cls.load_model
    original_apply = nvfp4_cls.apply

    def load_model(self: Any, *args: Any, **kwargs: Any) -> None:
        """元の load の後に、routed の load 後段を1回だけ実行する。"""
        original_load(self, *args, **kwargs)
        if getattr(self, ROUTED_INSTALL_ATTR, False):
            raise BlockError("BLOCK 同じ runner で load 後段が二重に走った")
        setattr(self, ROUTED_INSTALL_ATTR, True)
        self._vtrino_routed_stage = make_stage(self)

    def apply(self: Any, layer: Any, x: Any, topk_weights: Any, topk_ids: Any, shared_experts: Any, shared_experts_input: Any) -> Any:
        """routed の Marlin 呼出しを共有置き場の経路へ切り替える。shared expert は runner 側で既に実行済み。

        layer は RoutedExperts（moe_runner と別物）。層番号は layer_name から extract_layer_index で得る（routed_experts.py:108）。
        """
        stage = getattr(self, "_vtrino_routed_stage", None)
        if stage is None:
            raise BlockError("BLOCK load 後段の前に routed の apply が呼ばれた")
        layer_index = int(extract_layer_index(layer.layer_name))
        call = make_apply(layer_index, stage)
        return call(x, topk_weights, topk_ids)

    runner_cls.load_model = load_model
    nvfp4_cls.apply = apply
    _INSTALLED["key"] = settings_key
    _INSTALLED["original_load"] = original_load
    _INSTALLED["original_apply"] = original_apply
