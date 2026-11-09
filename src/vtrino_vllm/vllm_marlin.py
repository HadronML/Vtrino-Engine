"""routed の MoE 呼出しの差し替え（部品B4、item 3）: 共有置き場を `fused_marlin_moe` へ渡す（CPU で検査できる本体）。

- 重みは `RegionStore` の領域 view（`[slots, ...]`）を渡す。層ごとの `expert_map`（512 幅・int32）と
  `global_num_experts=512` を `SharedRoutedDispatch.prepare_call` から得る（vllm_shared の規則）。
- pool 外の選択は、eager では `check_topk_inside_pool` で BLOCK する。graph（decode）の中では同期を起こせないため、
  `count_outside_pool` で device の counter に積み、graph の外で `read_violations` が読んで BLOCK する。
- `fused_marlin_moe` は vLLM の実関数を注入する（CPU テストでは偽の関数）。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from vtrino_vllm.errors import BlockError
from vtrino_vllm.vllm_shared import SharedRoutedDispatch, check_topk_inside_pool

FusedMarlinFn = Callable[..., torch.Tensor]


def count_outside_pool(topk_ids: torch.Tensor, expert_map: torch.Tensor, counter: torch.Tensor) -> None:
    """topk の pool 外の数を counter（int64 の 0 次元 device tensor）へ加える。同期を起こさない（graph 内で使える）。"""
    if counter.dtype != torch.int64 or counter.dim() != 0:
        raise BlockError("BLOCK counter は int64 の 0 次元 tensor が必要")
    if topk_ids.dim() != 2:
        raise BlockError("BLOCK topk_ids は（token×top-k）が必要")
    outside = expert_map[topk_ids.long()] < 0
    counter.add_(outside.sum().to(torch.int64))


def read_violations(counter: torch.Tensor) -> int:
    """counter を graph の外で読む（ここで同期する）。0 でなければ BLOCK する。"""
    value = int(counter.item())
    if value != 0:
        raise BlockError(f"BLOCK mask 違反: pool 外の expert が topk に {value} 件入った（Marlin は黙って捨てるため止める）")
    return value


class SharedMarlinApply:
    """routed の MoE 本体（Marlin）を共有置き場で呼ぶ。層番号ごとに対応表を引く。"""

    def __init__(
        self,
        *,
        dispatch: SharedRoutedDispatch,
        views: dict[str, torch.Tensor],
        fused_marlin: FusedMarlinFn,
        quant_type_id: int,
        counter: torch.Tensor,
        is_capturing: Callable[[], bool],
    ) -> None:
        """対応表・領域 view（w13_weight・w2_weight・各 scale・global）・vLLM の fused_marlin_moe・quant 型を受け取る。

        is_capturing が True（CUDA graph の capture 中）のときは topk の検査を device counter に積む（同期を避ける）。
        False（eager・テスト）では各 forward で即座に検査する。
        """
        required = {"w13_weight", "w2_weight", "w13_scale", "w2_scale", "w13_scale_2", "w2_scale_2"}
        if set(views) != required:
            raise BlockError(f"BLOCK 領域 view の集合が期待と不一致: {sorted(set(views) ^ required)}")
        self._dispatch = dispatch
        self._views = views
        self._fused = fused_marlin
        self._quant_type_id = quant_type_id
        self._counter = counter
        self._is_capturing = is_capturing

    def __call__(
        self,
        *,
        layer: int,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: Any,
        apply_router_weight_on_input: bool,
    ) -> torch.Tensor:
        """層 layer の routed 出力（hidden と同じ形）を返す。pool 外の選択は検査で止める。"""
        views = self._views
        kwargs = self._dispatch.prepare_call(layer=layer, w1=views["w13_weight"])
        expert_map: torch.Tensor = kwargs["expert_map"]
        if self._is_capturing():
            count_outside_pool(topk_ids, expert_map, self._counter)
        else:
            check_topk_inside_pool(topk_ids, expert_map)
        return self._fused(
            hidden_states=hidden_states,
            w1=views["w13_weight"],
            w2=views["w2_weight"],
            bias1=None,
            bias2=None,
            w1_scale=views["w13_scale"],
            w2_scale=views["w2_scale"],
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            quant_type_id=self._quant_type_id,
            apply_router_weight_on_input=apply_router_weight_on_input,
            global_num_experts=kwargs["global_num_experts"],
            activation=activation,
            global_scale1=views["w13_scale_2"],
            global_scale2=views["w2_scale_2"],
            expert_map=expert_map,
        )
