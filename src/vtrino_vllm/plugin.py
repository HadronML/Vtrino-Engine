"""vLLM の general plugin の入口。

vLLM が全 process で `register()` を呼ぶ。vLLM が import できない環境（CPU テスト等）では何もしない。
vLLM がある場合: 版を検査し（0.31.0 以外は BLOCK）、設定（環境変数で指す設定ファイル）を読み、
ハードウェア判定とメモリ計算を走らせて、収まらなければ BLOCK する。部品C/Eの hook は SHA 検査後に登録する。

設定の指定は環境変数で行う（vLLM の general plugin は引数を受けないため）。CLI の --vtrino-* は
check コマンド専用。serve の標準引数と設定の長さ・同時実行数は部品Eで一致検査する。
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from vtrino_vllm.config import VtrinoSettings, load_settings, require_supported, settings_warnings
from vtrino_vllm.errors import BlockError
from vtrino_vllm.hardware import HardwareInfo, detect_hardware
from vtrino_vllm.memory import Geometry, compute_plan, geometry_from_config, require_fits
from vtrino_vllm.moe_hook import install_moe_hook
from vtrino_vllm.patches import PATCH_TARGETS, verify_patch_targets
from vtrino_vllm.vllm_contract import check_sites as check_contract_sites
from vtrino_vllm.vllm_ngram import install_ngram
from vtrino_vllm.vllm_routed import install_routed
from vtrino_vllm.vllm_server import install_server

logger = logging.getLogger(__name__)
MOE_TARGETS = tuple(t for t in PATCH_TARGETS if t.relpath == "model_executor/layers/fused_moe/runner/moe_runner.py")

REQUIRED_VLLM_VERSION = "0.31.0"
ENV_CONFIG = "VTRINO_VLLM_CONFIG"  # 設定ファイル（JSON/YAML）の path（任意）
ENV_MODEL_CONFIG = "VTRINO_VLLM_MODEL_CONFIG"  # モデルの config.json の path（必須）
ENV_NVME_DIR = "VTRINO_VLLM_NVME_DIR"  # NVMe 配置時の作業 dir
ENV_VLLM_ROOT = "VTRINO_VLLM_VLLM_ROOT"  # 差し込み SHA 検査に使う vLLM の root（任意）
ENV_DIST_ROOT = "VTRINO_VLLM_DIST_ROOT"  # 配布 repo のローカル path（routed/・prouter/ を含む dir。必須）


def _vllm_version() -> str | None:
    """vLLM が import できれば版を返す。import できなければ None（CPU 環境）。"""
    try:
        import vllm  # type: ignore[import-not-found]
    except ImportError:
        return None
    return str(getattr(vllm, "__version__", ""))


def check_startup(settings: VtrinoSettings, model_config: dict[str, Any], hw: HardwareInfo) -> None:
    """設定の対応表・メモリ計算を走らせる。BLOCK は例外で返す。長さ・配置は変えない。"""
    for message in settings_warnings(settings):
        logger.warning(message)
    require_supported(settings)
    geometry = geometry_from_config(model_config)
    require_fits(compute_plan(settings, geometry, hw))


def register() -> None:
    """vLLM が全 process で呼ぶ登録関数。vLLM が無ければ何もしない（CPU 環境で import/呼出しが落ちない）。"""
    version = _vllm_version()
    if version is None:
        return
    if version != REQUIRED_VLLM_VERSION:
        raise BlockError(f"vLLM {REQUIRED_VLLM_VERSION} 以外では動かない（検出: {version}）")
    vllm_root = os.environ.get(ENV_VLLM_ROOT)
    if vllm_root:
        verify_patch_targets(Path(vllm_root), PATCH_TARGETS)
        check_contract_sites(Path(vllm_root))
    model_path = os.environ.get(ENV_MODEL_CONFIG)
    if not model_path:
        raise BlockError(f"{ENV_MODEL_CONFIG} が未設定（モデルの config.json の path が必要）")
    model_config = _read_json_object(Path(model_path))
    config_path = os.environ.get(ENV_CONFIG)
    settings = load_settings(Path(config_path) if config_path else None, {"nvme_dir": os.environ.get(ENV_NVME_DIR)})
    hw = detect_hardware(nvme_dir=settings.nvme_dir)
    check_startup(settings, model_config, hw)
    dist_path = os.environ.get(ENV_DIST_ROOT)
    if not dist_path:
        raise BlockError(f"{ENV_DIST_ROOT} が未設定（配布 repo のローカル path が必要。routed/・prouter/ を含む dir）")
    install_ngram(settings, Path(vllm_root) if vllm_root else None)
    install_server(settings, Path(vllm_root) if vllm_root else None)
    if vllm_root:
        install_moe_hook(Path(vllm_root), MOE_TARGETS)
    make_stage, make_apply = _routed_factories(settings, geometry_from_config(model_config), Path(dist_path))
    install_routed(
        settings_key=settings.model_dump_json(),
        root=Path(vllm_root) if vllm_root else None,
        make_stage=make_stage,
        make_apply=make_apply,
    )
    logger.info("vtrino-vllm の起動時検査・N-gram・標準サーバ接続登録・MoE 差し込み・routed 差し替え PASS")


def _vllm_source_root() -> Path:
    """import される vLLM のソース root（SHA 検査用）。vLLM が無ければ BLOCK（ここへは vLLM がある時だけ来る）。"""
    spec = importlib.util.find_spec("vllm")
    if spec is None or spec.submodule_search_locations is None:
        raise BlockError("vLLM root を特定できない")
    return Path(next(iter(spec.submodule_search_locations)))


def _import_attr(module_name: str, attr: str) -> Any:
    """vLLM の実 object を遅延 import する（CPU・vLLM なしの環境では呼ばれない）。"""
    return getattr(importlib.import_module(module_name), attr)


def _routed_factories(
    settings: VtrinoSettings, geometry: Geometry, dist_root: Path
) -> tuple[Callable[[Any], Any], Callable[[int, Any], Any]]:
    """routed の load 後段（make_stage）と層ごとの呼出し（make_apply）の実体を作る。device に依存する実体は load 時に作る。

    register の時点では model runner（device）が無いため、mask・観測・違反 counter・copy backend は make_stage の中で作る。
    違反 counter は make_stage と make_apply で同じ tensor を使う（ObserverFeed と SharedMarlinApply の検査を一致させる）。
    torch・vLLM・CUDA は関数の中で遅延 import する（vLLM が無い環境で plugin を import しても落ちないため）。
    """
    from vtrino_vllm import cuda_copy, routed_assemble
    from vtrino_vllm.routed_runtime import RoutedStage, RoutedStageConfig

    config = RoutedStageConfig(
        layers=geometry.num_layers,
        experts=geometry.routed_experts,
        hidden=geometry.hidden,
        mid=geometry.moe_intermediate,
        budget=settings.p2t_budget_slots,
        routed_all=settings.routed_all,
    )
    stages: list[RoutedStage] = []
    resources: dict[str, Any] = {}
    apply_cache: dict[str, Any] = {}

    def make_stage(model_runner: Any) -> Any:
        """model runner の device に実体を作り、load 後段を1回実行する。"""
        import torch

        from vtrino_vllm.moe_hook import MoeRunnerHook
        from vtrino_vllm.routed_layout import marlin_repack_adapter
        from vtrino_vllm.server_bridge import WorkerBridge
        from vtrino_vllm.turn_store import TurnStore
        from vtrino_vllm.vllm_mask import PoolMask
        from vtrino_vllm.vllm_observe import StaticObserver

        device = torch.device(model_runner.device)
        device_index = device.index if device.index is not None else 0
        mask = PoolMask(device, layers=config.layers, experts=config.experts)
        observer = StaticObserver(max_tokens=int(model_runner.max_num_tokens), device=device, layers=config.layers, experts=config.experts)
        violations = torch.zeros((), dtype=torch.int64, device=device)
        resources["violations"] = violations
        hook = MoeRunnerHook(mask, observer, check_finite=False)

        def make_child(slots: int, payload_bytes: int) -> Any:
            """領域ごとの CUDA copy backend（専用 stream・pinned staging）を作る。"""
            return cuda_copy.CudaCopyBackend(slots=slots, payload_bytes=payload_bytes, device=device_index)

        def make_bridge(params: Any) -> Any:
            """P2TParams から WorkerBridge を作る。揮発 LRU の件数は設定で明示する。"""
            return WorkerBridge(TurnStore(max_records=settings.turn_store_max_records), params, settings)

        factory = routed_assemble.build_stage_factory(
            config=config,
            dist_root=dist_root,
            mask=mask,
            observer=observer,
            violations=violations,
            hook=hook,
            make_child=make_child,
            repack=marlin_repack_adapter(_import_attr("vllm._custom_ops", "gptq_marlin_repack"), device=device),
            make_bridge=make_bridge,
            stages=stages,
        )
        return factory(model_runner)

    def make_apply(layer_index: int, stage: Any) -> Any:
        """層 layer_index の MoE 呼出しを返す。Marlin・quant 型・違反 counter は load 後段の後に1回だけ組み立てる。"""
        import torch

        if "factory" not in apply_cache:
            counter = resources.get("violations")
            if counter is None:
                raise BlockError("BLOCK 違反 counter が無い（load 後段の前に層の呼出しを組み立てた）")
            float4 = _import_attr("vllm.scalar_type", "scalar_types").float4_e2m1f
            apply_cache["factory"] = routed_assemble.build_apply_factory(
                fused_marlin=_import_attr("vllm.model_executor.layers.fused_moe.experts.marlin_moe", "fused_marlin_moe"),
                quant_type_id=int(float4.id),
                counter=counter,
                is_capturing=torch.cuda.is_current_stream_capturing,
            )
        return apply_cache["factory"](layer_index, stage)

    return make_stage, make_apply


def _read_json_object(path: Path) -> dict[str, Any]:
    """JSON の object を読む。失敗は BLOCK。"""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BlockError(f"model config を読めない: {path.name}: {exc}") from exc
    if not isinstance(data, dict):
        raise BlockError("model config は object が必要")
    return data
