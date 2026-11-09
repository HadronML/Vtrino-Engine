"""routed の load 後段（部品B4、item 1）: 順序を守る起動段の本体（vLLM 非依存、注入で検査できる）。

呼出し順（`startup_wiring.bind_order_check` が検査する）:
  attach_moe（全 MoE runner へ MoeRunnerHook.attach）→ store_alloc（共有置き場の確保）→ routed_convert（F を読む
  → 変換 → kernel 形式の CPU 表）→ load_prouter（P1s/D1H）→ bind_runner（ObserverFeed を model runner に接続）
  → initial_pool_load（初期 pool の転送と publish）。
各段は steps に記録する。段の失敗は例外のまま上げ、途中の状態を成功扱いしない。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from vtrino_vllm.errors import BlockError
from vtrino_vllm.moe_hook import MoeRunnerHook
from vtrino_vllm.p2t import EXPERTS, LAYERS, allocate_pool
from vtrino_vllm.routed_convert import KERNEL_EXPERT_BYTES, RepackFn
from vtrino_vllm.routed_layout import RoutedKernelTable, convert_layer_to_bytes, kernel_regions, load_offset_document, parse_expert_tensors
from vtrino_vllm.routed_pinned import check_routed_all, load_all_to_pinned
from vtrino_vllm.routed_source import ExpertSource, parse_offsets
from vtrino_vllm.routed_store import CopyChild, RegionStore
from vtrino_vllm.routed_switch import PoolSwitcher
from vtrino_vllm.routing_backend import P2TRoutingBackend, load_prouter_params
from vtrino_vllm.server_bridge import WorkerBridge
from vtrino_vllm.shared_slot import SharedStore
from vtrino_vllm.startup_wiring import attach_moe_runners, bind_order_check
from vtrino_vllm.transfer_runner import SharedTransferRunner
from vtrino_vllm.vllm_mask import PoolMask
from vtrino_vllm.vllm_observe import ObserverFeed, StaticObserver
from vtrino_vllm.vllm_server import bind_runner
from vtrino_vllm.vllm_shared import SharedRoutedDispatch

MIN_K = 10
TENSORS_PER_EXPERT = 9


@dataclass(frozen=True)
class RoutedStageConfig:
    """起動段の寸法と経路。budget は共有置き場の slot 数（既定 6,300・config の p2t_budget_slots）。"""

    layers: int
    experts: int
    hidden: int
    mid: int
    budget: int
    routed_all: str = "cpu"

    def __post_init__(self) -> None:
        """寸法を検査する（黙って既定値に寄せない）。"""
        if (self.layers, self.experts) != (LAYERS, EXPERTS):
            raise BlockError("BLOCK 起動段は 48 層 × 512 expert の寸法のみ対応（P2T と一致）")
        if self.budget < self.layers * MIN_K or self.budget > self.layers * self.experts:
            raise BlockError("BLOCK budget が層数×K 以上・全 expert 以下の範囲外")
        check_routed_all(self.routed_all)


@dataclass
class RoutedStage:
    """起動段の結果。steps は実行した段の名前の列（順序検査に使う）。"""

    steps: list[str] = field(default_factory=list)
    store: RegionStore | None = None
    dispatch: SharedRoutedDispatch | None = None
    transfer: SharedTransferRunner | None = None
    switcher: PoolSwitcher | None = None
    backend: P2TRoutingBackend | None = None
    observer: StaticObserver | None = None


def initial_pool(config: RoutedStageConfig) -> np.ndarray:
    """起動時の仮 pool（全 0 の utility から決定的に配る）。実 pool は request の prefill で決まり、切替えで差し替える。"""
    return allocate_pool(np.zeros((config.layers, config.experts)), config.budget, minimum_k=MIN_K)


def _publish_adapter(dispatch: SharedRoutedDispatch) -> Callable[[np.ndarray], None]:
    """numpy の対応表（層×512、int32）を torch の tensor にして dispatch へ publish する（値の copy_ で更新される）。"""

    def publish(mapping: np.ndarray) -> None:
        """対応表を publish する。形と dtype は dispatch が検査する。"""
        dispatch.publish(torch.from_numpy(np.ascontiguousarray(mapping)))

    return publish


def _collect_layer(source: ExpertSource, layer: int, experts: int) -> dict[int, dict[str, torch.Tensor]]:
    """1層の全 expert を CPU pinned の代用（routed_pinned の読込）で読み、配布形式の tensor 辞書にする。"""
    collected: dict[int, dict[str, torch.Tensor]] = {}

    def sink(lay: int, expert: int, payload: bytes) -> None:
        """読んだ1 expert を tensor 辞書にして溜める（範囲は offset 表が決める）。"""
        collected[expert] = parse_expert_tensors(payload, source.record(lay, expert))

    load_all_to_pinned(source, [(layer, expert) for expert in range(experts)], sink=sink)
    return collected


def run_load_model_stage(
    *,
    model_runner: Any,
    moe_runners: Sequence[Any],
    mask: PoolMask,
    observer: StaticObserver,
    violations: torch.Tensor,
    hook: MoeRunnerHook,
    dist_root: Path,
    config: RoutedStageConfig,
    make_child: Callable[[int, int], CopyChild],
    repack: RepackFn,
    make_bridge: Callable[[Any], WorkerBridge],
) -> RoutedStage:
    """load_model の後の段を順に行う（attach → 置き場 → 変換 → P1s/D1H → bind → 初期 pool）。

    make_child は CUDA の copy backend（GPU）または CPU の代用を返す。repack は gptq_marlin_repack の adapter。
    make_bridge は P2TParams から WorkerBridge を作る（TurnStore の上限は呼出し側が決める）。
    """
    stage = RoutedStage(observer=observer)

    attach_moe_runners(moe_runners, hook.attach)
    stage.steps.append("attach_moe")
    if len(moe_runners) != config.layers:
        raise BlockError(f"BLOCK MoE runner の数が層数と不一致: {len(moe_runners)} != {config.layers}")

    regions = kernel_regions(config.hidden, config.mid)
    if sum(r.nbytes for r in regions) != KERNEL_EXPERT_BYTES:
        raise BlockError("BLOCK kernel 形式 1 expert の領域合計が B3 の定数と不一致")
    store = RegionStore(regions, slots=config.budget, make_child=make_child)
    stage.store = store
    stage.steps.append("store_alloc")

    offsets = parse_offsets(
        load_offset_document(dist_root), layers=config.layers, experts=config.experts, tensors_per_expert=TENSORS_PER_EXPERT
    )
    source = ExpertSource(dist_root, offsets)
    table = RoutedKernelTable()
    for layer in range(config.layers):
        converted = convert_layer_to_bytes(
            _collect_layer(source, layer, config.experts), hidden=config.hidden, mid=config.mid, repack=repack
        )
        for expert, payload in converted.items():
            table.put(layer, expert, payload)
    stage.steps.append("routed_convert")

    params = load_prouter_params(dist_root / "prouter")
    stage.steps.append("load_prouter")

    dispatch = SharedRoutedDispatch(None, logical_experts=config.experts, slots=config.budget)
    stage.dispatch = dispatch
    transfer = SharedTransferRunner(
        SharedStore(slots=config.budget, layers=config.layers, experts=config.experts, min_k=MIN_K),
        store,
        table,
        _publish_adapter(dispatch),
    )
    stage.transfer = transfer
    stage.switcher = PoolSwitcher(transfer, store, mask)

    backend = P2TRoutingBackend()
    bridge = make_bridge(params)
    bind_runner(model_runner, bridge, ObserverFeed(backend, observer, stage.switcher, violations))
    stage.backend = backend
    stage.steps.append("bind_runner")

    stage.switcher.load_initial(initial_pool(config))
    stage.steps.append("initial_pool_load")

    bind_order_check(stage.steps)
    return stage
