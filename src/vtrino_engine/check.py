"""設定・設計対象および実機ハードウェアの互換性・理論容量を検査する CLI。

- 引数なし（`vtrino check`）: 現在の PC/Mac の GPU・RAM・Metal・ディスク空き容量を自動検出し、
  Vtrino-V1-Flash が動作可能か・推奨設定・起動コマンドを表示する。
- `--target <preset>`: 設計ターゲットの理論容量のみを検査する（実機照会・モデル不要）。
- `--model-config <config.json>`: 実モデル設定と実機（または `--hardware-json`）で起動可否を検査する。
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from vtrino_engine.config import VtrinoSettings, load_settings, require_supported, settings_warnings
from vtrino_engine.config.hardware import (
    GB,
    GiB,
    HardwareInfo,
    cuda_device_index,
    detect_hardware,
    load_hardware_json,
    target_hardware,
)
from vtrino_engine.config.memory import (
    GeometryError,
    MemoryPlan,
    adjust_plan_for_gpu_slots,
    compute_plan,
    geometry_from_config,
    hardware_warnings,
    require_fits,
    required_download_bytes,
    target_geometry,
)
from vtrino_engine.errors import BlockError

APPLE_TARGETS = frozenset({"apple-32gb", "apple-36gb"})
APPLE_METAL_WORKING_SET: dict[str, int] = {"apple-32gb": 26_800_603_136, "apple-36gb": 27_000_000_000}

def _cli_option_name(field_name: str) -> str:
    """公開 CLI フラグ名（内部の `p2t_*` 項目は公開名 `--vtrino-p2pr-*` に揃える）。"""
    public = ("p2pr_" + field_name.removeprefix("p2t_")) if field_name.startswith("p2t_") else field_name
    return "--vtrino-" + public.replace("_", "-")


# 全schema項目へ同じ命名でCLIを提供する。型・値域の正本はPydantic schema。
_CLI_OPTIONS: dict[str, str] = {name: _cli_option_name(name) for name in VtrinoSettings.model_fields}
_STRING_OPTIONS = frozenset({"backend", "routed_all", "prompt_pool", "token_active", "ngram", "nvme_dir", "kv_mode",
                             "kv_placement", "decode_miss_compute", "prefill_compute", "p2t_selection", "device"})
_FLOAT_OPTIONS = frozenset({"gpu_memory_utilization", "workspace_reserve_gib", "host_reserve_gib", "p2t_threshold"})
_BOOL_OPTIONS = frozenset({"pool_resident_all", "allow_legacy_policy"})


def _parser() -> argparse.ArgumentParser:
    """未指定CLI値はNoneとし、ファイルの明示値を保持する。"""
    p = argparse.ArgumentParser(
        prog="vtrino check",
        description=(
            "Check whether this machine can run Vtrino-V1-Flash and show optimal settings. "
            "Pass --target or --model-config for design-target / explicit-config checks."
        ),
    )
    p.add_argument("--target", choices=["nvidia-32gb-12gb", "nvidia-24gb-12gb", "nvidia-12gb-5070", "nvidia-32gb-8gb", "apple-32gb", "apple-36gb"],
                   help="Design target (nvidia-32gb-8gb requires --non-routed-nvfp4). No model config or hardware detection. Exit code is the theoretical capacity verdict")
    p.add_argument("--non-routed-nvfp4", action="store_true",
                   help="account for 4-bit NVFP4 non-routed layer weights (-1.45 GiB VRAM/unified; required for 8 GB VRAM GPUs)")
    p.add_argument("--config", type=Path, default=None, help="config file (JSON/YAML)")
    p.add_argument("--model-config", type=Path, default=None, help="existing model config path")
    p.add_argument("--root", type=Path, default=None,
                   help="local model directory to check for presence and disk space (default: $VTRINO_MODEL_DIR or ~/.cache/vtrino/Vtrino-V1-Flash)")
    p.add_argument("--hardware-json", type=Path, default=None, help="inject capacity; no hardware detection")
    p.add_argument("--backend", choices=["cuda", "mlx", "torch"], default=None)
    p.add_argument("--device", default=None, help="CUDA device to inspect (e.g. cuda:0; default: GPU with the most free VRAM)")
    p.add_argument("--nvme-dir", default=None)
    for key, option in _CLI_OPTIONS.items():
        dest = option.removeprefix("--").replace("-", "_")
        legacy = ("--vtrino-" + key.replace("_", "-")) if key.startswith("p2t_") else None
        if key in _STRING_OPTIONS:
            p.add_argument(option, dest=dest, default=None)
            if legacy:
                p.add_argument(legacy, dest=dest, default=argparse.SUPPRESS, help=argparse.SUPPRESS)
        elif key in _BOOL_OPTIONS:
            p.add_argument(option, dest=dest, choices=["true", "false"], default=None)
            if legacy:
                p.add_argument(legacy, dest=dest, choices=["true", "false"], default=argparse.SUPPRESS, help=argparse.SUPPRESS)
        elif key in _FLOAT_OPTIONS:
            p.add_argument(option, dest=dest, type=float, default=None)
            if legacy:
                p.add_argument(legacy, dest=dest, type=float, default=argparse.SUPPRESS, help=argparse.SUPPRESS)
        else:
            p.add_argument(option, dest=dest, type=int, default=None)
            if legacy:
                p.add_argument(legacy, dest=dest, type=int, default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    p.add_argument("--capacity-only", action="store_true", help="exit code is decided by capacity only; execution/disk BLOCK is shown in a separate field")
    p.add_argument("--verbose", action="store_true", help="show full per-component memory breakdown and theoretical notes in local check mode")
    p.add_argument("--json", action="store_true", help="output JSON")
    return p


def _plan_dict(plan: MemoryPlan) -> dict[str, Any]:
    """丸めは表示GiBだけに適用し、bytes・判定は整数のまま返す。"""
    g = plan.geometry
    return {
        "items": [{"name": i.name, "declared": i.declared, "location": i.location, "bytes": i.bytes, "alias_of": i.alias_of,
                   "gib": round(i.bytes / GiB, 6)} for i in plan.items],
        "constraints": [{"name": c.name, "used_bytes": c.used, "capacity_bytes": c.capacity, "ok": c.ok}
                        for c in plan.constraints],
        "totals_bytes": {location: sum(i.bytes for i in plan.items if i.location == location)
                         for location in ("cpu", "gpu", "unified", "nvme")},
        "logical_pool_bytes": plan.logical_pool_bytes,
        "resident_pool_slots": plan.resident_pool_slots,
        "logical_pool_slots": plan.settings.p2t_budget_slots,
        "nvme_required_bytes": plan.nvme_required_bytes,
        "nvme_capacity_checked": plan.hardware.nvme_capacity_known,
        "selected_kv_transfer_bytes_per_token": (2048 + g.indexer_compress_ratio - 1)
        * g.kv_bytes_per_token(kv_mode=plan.settings.kv_mode),
        "evidence": "theoretical calculation from metadata dimensions. Hardware, backend, and performance not verified",
    }


def _check_local_disk(model_root: Path, required_bytes: int) -> dict[str, Any]:
    """Check whether the model is already present at `model_root` or whether the target drive has enough free space."""
    from vtrino_engine.launch import _existing_dir_bytes, _nearest_existing_dir

    has_manifest = (model_root / "vtrino-manifest.json").is_file()
    parent = _nearest_existing_dir(model_root)
    free_bytes = int(shutil.disk_usage(parent).free)
    existing_bytes = _existing_dir_bytes(model_root) if not has_manifest else 0
    ok = has_manifest or (free_bytes + existing_bytes >= required_bytes)
    block_reason: str | None = None
    if not ok:
        extra_note = f" ({(free_bytes + existing_bytes) / GB:.1f} GB incl. partial files)" if existing_bytes > 0 else ""
        block_reason = (
            f"BLOCK insufficient disk space at {model_root}: "
            f"{free_bytes / GB:.1f} GB free{extra_note}, ~{required_bytes / GB:.1f} GB required to download Vtrino-V1-Flash. "
            "Free up space or pass --root PATH / set VTRINO_MODEL_DIR to check another drive."
        )
    return {
        "model_dir": str(model_root),
        "model_ready": has_manifest,
        "required_bytes": required_bytes,
        "free_bytes": free_bytes,
        "existing_bytes": existing_bytes,
        "ok": ok,
        "block_reason": block_reason,
    }


def _build_local_recommended(
    *,
    settings: VtrinoSettings,
    plan: MemoryPlan,
    hw: HardwareInfo,
    hw_label: str,
    model_root: Path | None,
    default_root: Path | None,
    explicit_device: str | None,
    gpu_slots: int | None,
    gpu_slots_source: str | None,
    gpus: list[dict[str, Any]],
    non_routed_nvfp4: bool = False,
    non_routed_nvfp4_auto: bool = False,
) -> dict[str, Any]:
    """Build actionable recommended settings and next-step commands for local machine checks."""
    cmd_suffix_parts: list[str] = []
    if explicit_device:
        cmd_suffix_parts.append(f"--device {explicit_device}")
    if model_root is not None and default_root is not None and model_root != default_root:
        cmd_suffix_parts.append(f"--root {model_root}")
    suffix = (" " + " ".join(cmd_suffix_parts)) if cmd_suffix_parts else ""
    rec: dict[str, Any] = {
        "backend": settings.backend,
        "device": settings.device,
        "hardware_label": hw_label,
        "kv_placement": settings.kv_placement,
        "speculative_block": settings.speculative_block,
        "logical_pool_slots": settings.p2t_budget_slots,
        "resident_pool_slots": plan.resident_pool_slots,
        "commands": {
            "chat": f"vtrino chat{suffix}",
            "run": f"vtrino run{suffix}",
        },
    }
    if settings.backend == "mlx":
        rec["pool_resident_all"] = settings.pool_resident_all
        rec["mlx_dynamic_block"] = 1
        rec["mlx_kernels"] = ["fp8", "gdn", "routed"]
        rec["expert_prefetch"] = True
    else:
        from vtrino_engine.config.placement import default_gpu_standin

        eff_slots = gpu_slots if gpu_slots is not None else 0
        rec["gpu_slots"] = eff_slots
        rec["gpu_slots_source"] = gpu_slots_source or "formula"
        rec["gpu_standin"] = default_gpu_standin(eff_slots)
        rec["verify_graph"] = settings.kv_placement == "ram_pinned"
        rec["drafter_shared_head"] = True
        rec["routed_int8"] = True
        rec["expert_prefetch"] = True
        rec["non_routed_nvfp4"] = non_routed_nvfp4
        rec["non_routed_nvfp4_auto"] = non_routed_nvfp4_auto
        # Check if a second GPU + spare host RAM can run an additional instance simultaneously.
        selected_idx = cuda_device_index(settings.device)
        other_eligible = [g for g in gpus if g["index"] != selected_idx and g["free_bytes"] >= 11 * GiB]
        cpu_used = next((c.used for c in plan.constraints if c.name == "cpu RAM (total)"), 0)
        ram_needed_second = max(cpu_used + 2 * GiB, 10 * GiB)
        ram_after = (hw.host_available_bytes - cpu_used) if hw.host_available_bytes is not None else (hw.host_ram_bytes - cpu_used)
        if other_eligible and ram_after >= ram_needed_second:
            best_other = max(other_eligible, key=lambda g: (g["free_bytes"], g["total_bytes"], -g["index"]))
            rec["second_gpu_hint"] = {
                "device": f"cuda:{best_other['index']}",
                "name": best_other["name"],
                "free_bytes": best_other["free_bytes"],
                "command": f"vtrino run --device cuda:{best_other['index']} --port 18086",
            }
    return rec


def _run_local(
    args: argparse.Namespace,
    overrides: dict[str, object],
    result: dict[str, Any],
    *,
    capacity_only: bool,
) -> dict[str, Any]:
    """Auto-detect local hardware, evaluate capacity + disk headroom, and compute optimal settings."""
    from vtrino_engine.config.placement import auto_kv_placement, resolve_placement
    from vtrino_engine.config.resolved import ResolvedExecutionPlan
    from vtrino_engine.launch import default_model_dir, detect_default_backend, list_cuda_gpus, select_best_cuda_device

    default_root = default_model_dir().expanduser().resolve()
    model_root = (args.root or (Path(str(overrides["nvme_dir"])) if overrides["nvme_dir"] else default_root)).expanduser().resolve()

    geometry = target_geometry()
    if (model_root / "config.json").is_file():
        try:
            raw_cfg = json.loads((model_root / "config.json").read_text(encoding="utf-8"))
            if isinstance(raw_cfg, dict):
                geometry = geometry_from_config(raw_cfg)
        except (BlockError, GeometryError, OSError, ValueError, json.JSONDecodeError):
            geometry = target_geometry()

    base = load_settings(args.config, {})
    explicit_fields = set(base.model_fields_set)
    explicit_backend = overrides["backend"] if overrides["backend"] is not None else (base.backend if "backend" in explicit_fields else None)
    explicit_device = (
        str(overrides["device"])
        if overrides["device"] is not None
        else (args.device if args.device is not None else (base.device if "device" in explicit_fields else None))
    )

    gpu_list: list[dict[str, Any]] = []
    hw: HardwareInfo
    hw_label: str
    selected_backend: str
    selected_device: str | None = None

    if args.hardware_json is not None:
        hw = load_hardware_json(args.hardware_json)
        hw_label = hw.device_name
        if explicit_backend is None:
            selected_backend = "mlx" if hw.unified else "torch"
        elif explicit_backend == "cuda":
            selected_backend = "torch"
        else:
            selected_backend = str(explicit_backend)
        if selected_backend == "torch":
            selected_device = explicit_device or "cuda:0"
        elif explicit_device is not None:
            raise BlockError("BLOCK --device can only be specified with CUDA / torch backend.")
    else:
        if explicit_backend is None:
            detected_backend, detected_device, hw_label = detect_default_backend()
            selected_backend = detected_backend
            if selected_backend == "torch":
                all_gpus = list_cuda_gpus()
                selected_device = explicit_device or detected_device or "cuda:0"
                dev_idx = cuda_device_index(selected_device)
                gpu_list = [
                    {
                        "index": g.index,
                        "name": g.name,
                        "free_bytes": g.free_bytes,
                        "total_bytes": g.total_bytes,
                        "selected": g.index == dev_idx,
                    }
                    for g in all_gpus
                ]
                if explicit_device is not None:
                    matched = next((g for g in all_gpus if g.index == dev_idx), None)
                    if matched is not None:
                        hw_label = f"CUDA {matched.name} ({selected_device})"
                hw = detect_hardware(nvme_dir=str(overrides["nvme_dir"]) if overrides["nvme_dir"] else None, backend="cuda", device_index=dev_idx)
            else:
                if explicit_device is not None:
                    raise BlockError("BLOCK --device can only be specified with CUDA / torch backend.")
                hw = detect_hardware(nvme_dir=str(overrides["nvme_dir"]) if overrides["nvme_dir"] else None, backend="mlx")
        else:
            selected_backend = "torch" if explicit_backend == "cuda" else str(explicit_backend)
            if selected_backend == "mlx":
                if explicit_device is not None:
                    raise BlockError("BLOCK --device can only be specified with CUDA / torch backend.")
                hw = detect_hardware(nvme_dir=str(overrides["nvme_dir"]) if overrides["nvme_dir"] else None, backend="mlx")
                hw_label = f"MLX / Metal ({hw.device_name.split(' (', 1)[0]})"
            else:
                all_gpus = list_cuda_gpus()
                if explicit_device is not None:
                    selected_device = explicit_device
                elif all_gpus:
                    best = select_best_cuda_device(all_gpus)
                    selected_device = f"cuda:{best.index}"
                else:
                    selected_device = "cuda:0"
                dev_idx = cuda_device_index(selected_device)
                gpu_list = [
                    {
                        "index": g.index,
                        "name": g.name,
                        "free_bytes": g.free_bytes,
                        "total_bytes": g.total_bytes,
                        "selected": g.index == dev_idx,
                    }
                    for g in all_gpus
                ]
                hw = detect_hardware(nvme_dir=str(overrides["nvme_dir"]) if overrides["nvme_dir"] else None, backend="cuda", device_index=dev_idx)
                hw_label = f"CUDA ({hw.device_name})"

    local_overrides = dict(overrides)
    local_overrides["backend"] = selected_backend
    local_overrides["device"] = selected_device if selected_backend == "torch" else None
    if (
        selected_backend == "mlx"
        and local_overrides["pool_resident_bytes"] is None
        and local_overrides["pool_resident_all"] is None
        and not ({"pool_resident_bytes", "pool_resident_all"} & explicit_fields)
    ):
        local_overrides["pool_resident_all"] = True

    settings = load_settings(args.config, local_overrides)
    result["settings"] = settings.model_dump()
    result["hardware"] = asdict(hw)
    if gpu_list:
        result["gpus"] = gpu_list
    actionable_warnings = list(settings_warnings(settings))
    result["warnings"] = list(actionable_warnings)

    runtime_settings = settings if settings.nvme_dir else settings.model_copy(update={"nvme_dir": str(model_root)})
    result["runtime_path"] = (
        f"serve backend=torch device={selected_device}" if selected_backend == "torch" else f"serve backend={selected_backend}"
    )
    try:
        require_supported(runtime_settings)
    except BlockError as exc:
        result["runtime_block_reason"] = str(exc)
    else:
        result["runtime_status"] = "PASS"

    execution = ResolvedExecutionPlan.from_settings(settings)
    result["execution"] = execution.document()

    is_cuda = selected_backend == "torch" and isinstance(selected_device, str) and selected_device.startswith("cuda")
    gpu_slots: int | None = None
    gpu_slots_source: str | None = None
    from dataclasses import replace as dc_replace

    from vtrino_engine.config.placement import auto_8gb_prefill_chunk, should_auto_enable_non_routed_nvfp4

    effective_nvfp4 = bool(args.non_routed_nvfp4)
    auto_nvfp4 = False
    if is_cuda and not effective_nvfp4 and should_auto_enable_non_routed_nvfp4(hw):
        effective_nvfp4 = True
        auto_nvfp4 = True
        msg_nv4 = (
            f"WARNING: 8 GB GPU VRAM detected ({hw.device_name}, {hw.gpu_total_bytes / GiB:.1f} GiB) -- "
            "automatically enabling --non-routed-nvfp4 (-1.45 GiB VRAM; may reduce output quality vs FP8; "
            "benchmark quality is unverified)."
        )
        actionable_warnings.append(msg_nv4)
        result["warnings"].append(msg_nv4)
    if is_cuda:
        settings, chunk_auto = auto_8gb_prefill_chunk(settings, hw)
        if chunk_auto is not None:
            execution = dc_replace(execution, prefill_chunk_tokens=settings.prefill_chunk_tokens)
            result["settings"] = settings.model_dump()
            result["warnings"].append(chunk_auto)
        settings, auto = auto_kv_placement(
            settings, geometry, hw, execution=execution,
            drafter_shared_head=True, qsa_triton_attention=True,
            non_routed_nvfp4=effective_nvfp4,
        )
        if auto is not None:
            result["settings"] = settings.model_dump()
            result["warnings"].append(auto)
        placement = resolve_placement(
            settings, geometry, hw, execution=execution, backend="cuda",
            drafter_shared_head=True, qsa_triton_attention=True,
            non_routed_nvfp4=effective_nvfp4,
        )
        gpu_slots = placement.gpu_slots
        gpu_slots_source = placement.gpu_slots_source
        plan = adjust_plan_for_gpu_slots(
            compute_plan(settings, geometry, hw, execution=execution, non_routed_nvfp4=effective_nvfp4),
            placement.gpu_slots,
        )
    else:
        plan = compute_plan(settings, geometry, hw, execution=execution, non_routed_nvfp4=effective_nvfp4)

    result["plan"] = _plan_dict(plan)
    result["warnings"] += list(plan.warnings)
    if plan.fits:
        hw_warns = list(hardware_warnings(plan))
        actionable_warnings.extend(hw_warns)
        result["warnings"].extend(hw_warns)
    result["actionable_warnings"] = actionable_warnings

    if args.hardware_json is None:
        disk_info = _check_local_disk(model_root, required_download_bytes(geometry))
        result["disk"] = disk_info
        if disk_info["block_reason"]:
            result["disk_block_reason"] = disk_info["block_reason"]

    result["recommended"] = _build_local_recommended(
        settings=settings,
        plan=plan,
        hw=hw,
        hw_label=hw_label,
        model_root=model_root if args.hardware_json is None else None,
        default_root=default_root if args.hardware_json is None else None,
        explicit_device=args.device,
        gpu_slots=gpu_slots,
        gpu_slots_source=gpu_slots_source,
        gpus=gpu_list,
        non_routed_nvfp4=effective_nvfp4,
        non_routed_nvfp4_auto=auto_nvfp4,
    )

    require_fits(plan)
    result["capacity_status"] = "PASS"
    return result


def run(argv: list[str] | None = None) -> int:
    """設計検査のPASSと実行のBLOCKを独立表示し、対象に応じた終了コードを返す。"""
    args = _parser().parse_args(argv)
    overrides: dict[str, object] = {
        key: getattr(args, option.removeprefix("--").replace("-", "_")) for key, option in _CLI_OPTIONS.items()
    }
    for key in _BOOL_OPTIONS:
        if overrides[key] is not None:
            overrides[key] = overrides[key] == "true"
    overrides["nvme_dir"] = args.vtrino_nvme_dir if args.vtrino_nvme_dir is not None else args.nvme_dir
    overrides["backend"] = args.vtrino_backend if args.vtrino_backend is not None else args.backend
    if overrides["device"] is None and args.device is not None:
        overrides["device"] = args.device
    is_local = not args.target and not args.model_config
    capacity_only = bool(args.target or args.capacity_only)
    scope = "theoretical_capacity" if capacity_only else ("local_hardware" if is_local else "runtime_admission")
    result: dict[str, Any] = {
        "status": "BLOCK", "capacity_status": "BLOCK", "runtime_status": "BLOCK",
        "block_reason": None, "capacity_block_reason": None, "runtime_block_reason": None,
        "warnings": [], "settings": None, "plan": None, "target": args.target,
        "scope": scope,
    }
    try:
        if args.target and args.model_config:
            raise BlockError("--target and --model-config cannot be used together. Do not mix design dimensions with a real config")
        if args.target and args.device:
            raise BlockError("--device cannot be used with --target (design targets do not inspect local devices)")
        if args.target and args.root:
            raise BlockError("--root cannot be used with --target (design targets do not inspect local disk)")
        if is_local:
            _run_local(args, overrides, result, capacity_only=capacity_only)
        else:
            # targetはprofileの基底値。ファイルやCLIの明示backendを黙って変更しない。
            if args.target in APPLE_TARGETS and overrides["backend"] is None:
                base = load_settings(args.config, {})
                if "backend" not in base.model_fields_set:
                    overrides["backend"] = "mlx"
            if args.target in APPLE_TARGETS and overrides["pool_resident_bytes"] is None and overrides["pool_resident_all"] is None:
                # Apple の既定は方針 A（pool を全部常駐、Metal の上限が足りなければ sysctl の値を示す。2026-11-12・11-13 ユーザー決定）。
                # 設定ファイルの明示値は変えない。
                explicit = load_settings(args.config, {}).model_fields_set
                if not {"pool_resident_bytes", "pool_resident_all"} & explicit:
                    overrides["pool_resident_all"] = True
            explicit_dev_arg = args.device
            if explicit_dev_arg is not None and overrides["backend"] in (None, "cuda") and args.vtrino_device is None:
                overrides["device"] = None
            settings = load_settings(args.config, overrides)
            result["settings"] = settings.model_dump()
            result["warnings"] = list(settings_warnings(settings))
            # runtime 判定は serve の実経路で行う（E-H15-4 段 3）。serve は --backend に cuda を持たず（cli.py:48）、
            # NVIDIA の実行は backend=torch・device=cuda:N（serve.py:_torch_placement）。cuda は専用 executor の名前で、
            # 実行に使わない。よって cuda の既定は torch・cuda:0 として判定し、その経路を結果に明記する。
            runtime_settings = settings
            if settings.backend == "cuda":
                target_dev = explicit_dev_arg or "cuda:0"
                runtime_settings = settings.model_copy(update={"backend": "torch", "device": target_dev})
                result["runtime_path"] = (
                    f"serve backend=torch device={target_dev} "
                    "(the NVIDIA serve path; the dedicated backend=cuda executor is not used)"
                )
            else:
                result["runtime_path"] = f"serve backend={settings.backend}"
            try:
                require_supported(runtime_settings)
            except BlockError as exc:
                result["runtime_block_reason"] = str(exc)
            else:
                result["runtime_status"] = "PASS"
            if args.target:
                geometry = target_geometry()
                hw = load_hardware_json(args.hardware_json) if args.hardware_json else target_hardware(args.target)
                expected_backend = "mlx" if args.target in APPLE_TARGETS else "cuda"
                if settings.backend != expected_backend:
                    raise BlockError(f"target={args.target} is backend={expected_backend} . Design target; the explicit backend is not changed: BLOCK")
                if args.target in APPLE_TARGETS and not args.hardware_json:
                    origin = "measured on M6 32GiB" if args.target == "apple-32gb" else "assumed, not measured"
                    result["warnings"].append(f"Design-target Metal working set is {APPLE_METAL_WORKING_SET[args.target]:,} bytes "
                                              f"({origin}). The actual value is read with mx.device_info at serve time")
            else:
                model = json.loads(args.model_config.read_text(encoding="utf-8"))
                if not isinstance(model, dict):
                    raise BlockError("model config must be an object")
                geometry = geometry_from_config(model)
                detect_backend = "cuda" if settings.backend == "torch" else settings.backend
                dev_idx = cuda_device_index(explicit_dev_arg or settings.device)
                hw = load_hardware_json(args.hardware_json) if args.hardware_json else detect_hardware(
                    nvme_dir=settings.nvme_dir, backend=detect_backend, device_index=dev_idx)
            result["hardware"] = asdict(hw)
            from vtrino_engine.config.resolved import ResolvedExecutionPlan

            execution = ResolvedExecutionPlan.from_settings(settings)
            result["execution"] = execution.document()
            from vtrino_engine.config.placement import auto_kv_placement

            # E-H19: 構成から KV の置き場を選ぶ（serve と同じ規則。明示の値は変えない）
            nv4_flag = bool(args.non_routed_nvfp4)
            settings, auto = auto_kv_placement(settings, geometry, hw, execution=execution, non_routed_nvfp4=nv4_flag)
            if auto is not None:
                result["settings"] = settings.model_dump()
                result["warnings"].append(auto)
            plan = compute_plan(settings, geometry, hw, execution=execution, non_routed_nvfp4=nv4_flag)
            result["plan"] = _plan_dict(plan)
            result["warnings"] += list(plan.warnings)
            require_fits(plan)
            result["capacity_status"] = "PASS"
    except (BlockError, ValueError, OSError) as exc:
        result["capacity_block_reason"] = str(exc)
    disk_ok = capacity_only or not result.get("disk_block_reason")
    if result["capacity_status"] == "PASS" and disk_ok and (capacity_only or result["runtime_status"] == "PASS"):
        result["status"] = "PASS"
    result["block_reason"] = (
        result["capacity_block_reason"]
        or (result.get("disk_block_reason") if not capacity_only else None)
        or (result["runtime_block_reason"] if not capacity_only else None)
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif is_local:
        _print_local_text(result, verbose=bool(args.verbose))
    else:
        _print_text(result)
    return 0 if result["status"] == "PASS" else 1


def _print_local_text(result: dict[str, Any], *, verbose: bool = False) -> None:
    """ローカル自動診断の人間向けサマリ（ハードウェア・ストレージ・推奨設定・制約・次コマンド）を表示する。"""
    print(f"status: {result['status']} (scope={result['scope']})")
    print(f"capacity: {result['capacity_status']}; runtime: {result['runtime_status']}")

    hw = result.get("hardware")
    rec = result.get("recommended")
    if isinstance(hw, dict) and isinstance(rec, dict):
        hw_label = rec.get("hardware_label") or hw.get("device_name") or "unknown"
        if hw.get("unified"):
            ram_total = hw["host_ram_bytes"] / GiB
            ram_avail = hw.get("host_available_bytes")
            avail_str = f"{ram_avail / GiB:.1f} / {ram_total:.1f} GiB available" if ram_avail is not None else f"{ram_total:.1f} GiB total"
            metal_ws = hw.get("metal_working_set_bytes")
            metal_str = f"; Metal limit {metal_ws / GiB:.2f} GiB" if metal_ws is not None else ""
            print(f"hardware: {hw_label} — Unified RAM {avail_str}{metal_str}")
        else:
            vram_free = hw["gpu_free_bytes"] / GiB
            vram_total = hw["gpu_total_bytes"] / GiB
            ram_total = hw["host_ram_bytes"] / GiB
            ram_avail = hw.get("host_available_bytes")
            ram_str = f"{ram_avail / GiB:.1f} / {ram_total:.1f} GiB available" if ram_avail is not None else f"{ram_total:.1f} GiB total"
            print(f"hardware: {hw_label} — VRAM {vram_free:.1f} / {vram_total:.1f} GiB free; RAM {ram_str}")
            gpus = result.get("gpus") or []
            if len(gpus) > 1:
                for g in gpus:
                    mark = "*" if g.get("selected") else " "
                    print(f"  {mark} cuda:{g['index']}: {g['name']} ({g['free_bytes'] / GiB:.1f} / {g['total_bytes'] / GiB:.1f} GiB free)")

    disk = result.get("disk")
    if isinstance(disk, dict):
        if disk["model_ready"]:
            print(f"storage: {disk['model_dir']} (model ready; {disk['free_bytes'] / GB:.1f} GB free)")
        else:
            state = "OK" if disk["ok"] else "INSUFFICIENT"
            print(
                f"storage: {disk['model_dir']} (not downloaded; "
                f"{disk['free_bytes'] / GB:.1f} GB free / ~{disk['required_bytes'] / GB:.1f} GB required [{state}])"
            )

    if isinstance(rec, dict):
        dev_part = f" ({rec['device']})" if rec.get("device") else " (Metal)"
        spec = f"block={rec['speculative_block']} (DFlash2)" if rec["speculative_block"] else "off"
        print("recommended settings (auto-applied by `vtrino run` / `vtrino chat`):")
        print(f"  backend: {rec['backend']}{dev_part} | kv_placement: {rec['kv_placement']} | speculative: {spec}")
        if rec["backend"] == "mlx":
            res_mode = "pool_resident_all=true" if rec.get("pool_resident_all") else "partial residency"
            print(f"  expert pool: {rec['resident_pool_slots']} / {rec['logical_pool_slots']} resident ({res_mode}, dynamic_block=1)")
            print("  Metal kernels: fp8=on, gdn=on, routed=on, expert_prefetch=on")
        else:
            slots = int(rec.get("gpu_slots", 0))
            logical = int(rec["logical_pool_slots"])
            tier_desc = "all logical pool in VRAM" if slots >= logical else "two-tier VRAM + pinned RAM (Direct UVA / C worker)"
            vg = "on" if rec.get("verify_graph") else "off"
            standin_val = rec.get("gpu_standin", "0")
            standin_desc = "0 (exact routing)" if standin_val == "0" else f"{standin_val} (--gpu-standin 0 for exact)"
            print(f"  expert cache: {slots} / {logical} GPU slots ({tier_desc})")
            nv4_part = (
                ", non_routed_nvfp4=on (auto: required for 8 GB VRAM)"
                if rec.get("non_routed_nvfp4_auto")
                else (", non_routed_nvfp4=on" if rec.get("non_routed_nvfp4") else "")
            )
            print(f"  CUDA optimizations: verify_graph={vg}, drafter_shared_head=on, routed_int8=on, gpu_standin={standin_desc}{nv4_part}")

    warnings_to_show = result["warnings"] if verbose else result.get("actionable_warnings", [])
    for warning in warnings_to_show:
        print(warning if str(warning).startswith("WARNING:") else f"WARNING: {warning}")

    if result["capacity_block_reason"]:
        reason_text = str(result["capacity_block_reason"])
        if not verbose:
            lines = [ln for ln in reason_text.splitlines() if not ln.startswith("    - ")]
            reason_text = "\n".join(lines)
        print(reason_text)
    if result.get("disk_block_reason"):
        print(result["disk_block_reason"])
    if result["runtime_block_reason"]:
        print(result["runtime_block_reason"])

    if result["plan"] and not result["capacity_block_reason"]:
        print("constraints:")
        for c in result["plan"]["constraints"]:
            print(f"  [{'OK' if c['ok'] else 'exceeds'}] {c['name']}: {c['used_bytes'] / GiB:.3f} / {c['capacity_bytes'] / GiB:.3f} GiB")
        if verbose:
            for item in result["plan"]["items"]:
                print(f"    - {item['name']} ({item['location']}): {item['gib']:.3f} GiB")
            print(f"logical pool: {result['plan']['logical_pool_slots']}; resident slots: {result['plan']['resident_pool_slots']}")
            print(f"NVMe minimum payload: {result['plan']['nvme_required_bytes']} bytes")

    if result["status"] == "PASS" and isinstance(rec, dict):
        cmds = rec["commands"]
        print("next steps:")
        print(f"  {cmds['chat']:<28} # interactive terminal chat")
        print(f"  {cmds['run']:<28} # local OpenAI + Anthropic API server (http://127.0.0.1:18085)")
        second = rec.get("second_gpu_hint")
        if isinstance(second, dict):
            print(f"  {second['command']}   # optional 2nd instance on {second['name']} ({second['free_bytes'] / GiB:.1f} GiB free)")
    elif result["status"] == "BLOCK":
        print("tip: to smoke-test the CLI/API without full model hardware requirements, run `vtrino chat --toy` or `vtrino run --toy`.")


def _print_text(result: dict[str, Any]) -> None:
    """容量と実行の判定・理由・内訳を重複なく表示する。"""
    print(f"status: {result['status']} (scope={result['scope']})")
    print(f"capacity: {result['capacity_status']}; runtime: {result['runtime_status']}")
    for warning in result["warnings"]:
        print(f"WARNING: {warning}")
    if result["capacity_block_reason"]:
        print(result["capacity_block_reason"])
    if result["runtime_block_reason"]:
        print(result["runtime_block_reason"])
    if result["plan"] and not result["capacity_block_reason"]:
        for c in result["plan"]["constraints"]:
            print(f"  [{'OK' if c['ok'] else 'exceeds'}] {c['name']}: {c['used_bytes'] / GiB:.3f} / {c['capacity_bytes'] / GiB:.3f} GiB")
        for item in result["plan"]["items"]:
            print(f"    - {item['name']} ({item['location']}): {item['gib']:.3f} GiB")
        print(f"logical pool: {result['plan']['logical_pool_slots']}; resident slots: {result['plan']['resident_pool_slots']}")
        print(f"NVMe minimum payload: {result['plan']['nvme_required_bytes']} bytes")


def main(argv: list[str] | None = None) -> int:
    """親のvtrino check entryから呼ぶエントリーポイント。"""
    return run(argv)


if __name__ == "__main__":
    sys.exit(main())
