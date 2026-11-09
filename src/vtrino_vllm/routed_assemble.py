"""routed の組立て（部品B4）: `install_routed` に渡す `make_stage` と `make_apply` を、注入された実体から作る。

- 実体（CUDA の copy backend・gptq_marlin_repack・fused_marlin_moe）は GPU の起動経路が作って渡す。CPU では偽物を渡す。
- `build_stage_factory(...)` は、`GPUModelRunner` の load 後に1回だけ `run_load_model_stage` を呼ぶ関数を返す。
  moe runner は `model_runner.model` から `layer.mlp.experts`（Qwen4ExpSparseMoeBlock の属性。nvidia/model.py:177）の
  `routed_experts` を集める（moe_runner.py:272 の `routed_experts` 属性）。
- `build_apply_factory(...)` は、層番号ごとに `SharedMarlinApply` を返す。stage が揃う前に呼ばれたら BLOCK する。
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from vtrino_vllm.errors import BlockError
from vtrino_vllm.moe_hook import MoeRunnerHook
from vtrino_vllm.routed_convert import RepackFn
from vtrino_vllm.routed_runtime import RoutedStage, RoutedStageConfig, run_load_model_stage
from vtrino_vllm.routed_store import CopyChild
from vtrino_vllm.server_bridge import WorkerBridge
from vtrino_vllm.vllm_marlin import FusedMarlinFn, SharedMarlinApply
from vtrino_vllm.vllm_mask import PoolMask
from vtrino_vllm.vllm_observe import StaticObserver

QUANT_TYPE_NAME = "float4_e2m1f"


def moe_runners_of(model: Any) -> list[Any]:
    """モデルの各 MoE 層の runner（`routed_experts` を持つ MoERunner）を層順に集める。

    Qwen4Exp の MoE 層は `layer.mlp.experts` に runner を持つ（nvidia/model.py の set_moe_parameters が
    `self.moe_layers.append(layer.mlp.experts)` で同じ対象を集めている）。層番号の順は `layers` の並び順。
    """
    runners: list[Any] = []
    for layer in model.language_model.model.layers if hasattr(model, "language_model") else model.model.layers:
        mlp = getattr(layer, "mlp", None)
        experts = getattr(mlp, "experts", None)
        if experts is not None and hasattr(experts, "routed_experts"):
            runners.append(experts)
    return runners


def build_stage_factory(
    *,
    config: RoutedStageConfig,
    dist_root: Path,
    mask: PoolMask,
    observer: StaticObserver,
    violations: torch.Tensor,
    hook: MoeRunnerHook,
    make_child: Callable[[int, int], CopyChild],
    repack: RepackFn,
    make_bridge: Callable[[Any], WorkerBridge],
    stages: list[RoutedStage],
) -> Callable[[Any], RoutedStage]:
    """model_runner を受けて load 後段を1回だけ実行する関数を返す。結果は stages に積む（二重実行は BLOCK）。"""

    def make_stage(model_runner: Any) -> RoutedStage:
        """MoE runner を集め、load 後段（run_load_model_stage）を実行する。"""
        if stages:
            raise BlockError("BLOCK load 後段が二重に実行された")
        runners = moe_runners_of(model_runner.model)
        stage = run_load_model_stage(
            model_runner=model_runner,
            moe_runners=runners,
            mask=mask,
            observer=observer,
            violations=violations,
            hook=hook,
            dist_root=dist_root,
            config=config,
            make_child=make_child,
            repack=repack,
            make_bridge=make_bridge,
        )
        stages.append(stage)
        return stage

    return make_stage


def build_apply_factory(
    *,
    fused_marlin: FusedMarlinFn,
    quant_type_id: int,
    counter: torch.Tensor,
    is_capturing: Callable[[], bool],
) -> Callable[[int, RoutedStage], Callable[..., torch.Tensor]]:
    """層番号と load 後段の結果から、その層の MoE 呼出し（x・topk_weights・topk_ids を受ける関数）を返す。"""

    def make_apply(layer_index: int, stage: RoutedStage) -> Callable[..., torch.Tensor]:
        """stage の共有置き場の view と対応表から、層 layer_index の呼出しを作る。"""
        if stage.store is None or stage.dispatch is None:
            raise BlockError("BLOCK load 後段の結果が揃っていない（置き場・対応表）")
        views = _views_from(stage)
        core = SharedMarlinApply(
            dispatch=stage.dispatch,
            views=views,
            fused_marlin=fused_marlin,
            quant_type_id=quant_type_id,
            counter=counter,
            is_capturing=is_capturing,
        )

        def call(x: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor) -> torch.Tensor:
            """層 layer_index の routed 出力を返す。"""
            return core(
                layer=layer_index,
                hidden_states=x,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                activation=None,
                apply_router_weight_on_input=False,
            )

        return call

    return make_apply


def _views_from(stage: RoutedStage) -> dict[str, torch.Tensor]:
    """置き場の領域 view を、SharedMarlinApply が要る名前で返す。領域の名前は kernel_regions の並びと一致が必要。"""
    store = stage.store
    if store is None:
        raise BlockError("BLOCK 置き場が無い")
    names = [region.name for region in store.regions]
    if names != ["w13_weight", "w13_scale", "w13_scale_2", "w2_weight", "w2_scale", "w2_scale_2"]:
        raise BlockError(f"BLOCK 領域の並びが期待と不一致: {names}")
    return {name: store.torch_view(name) for name in names}
