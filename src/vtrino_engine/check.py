"""設定・設計対象の理論容量を検査するCLI。実行能力の判定は容量と分離する。"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from vtrino_engine.config import VtrinoSettings, load_settings, require_supported, settings_warnings
from vtrino_engine.config.hardware import GiB, detect_hardware, load_hardware_json, target_hardware
from vtrino_engine.config.memory import MemoryPlan, compute_plan, geometry_from_config, require_fits, target_geometry
from vtrino_engine.errors import BlockError

APPLE_TARGETS = frozenset({"apple-32gb", "apple-36gb"})
APPLE_METAL_WORKING_SET: dict[str, int] = {"apple-32gb": 26_800_603_136, "apple-36gb": 27_000_000_000}

# 全schema項目へ同じ命名でCLIを提供する。型・値域の正本はPydantic schema。
_CLI_OPTIONS: dict[str, str] = {name: "--vtrino-" + name.replace("_", "-") for name in VtrinoSettings.model_fields}
_STRING_OPTIONS = frozenset({"backend", "routed_all", "prompt_pool", "token_active", "ngram", "nvme_dir", "kv_mode",
                             "kv_placement", "decode_miss_compute", "prefill_compute", "p2t_selection", "device"})
_FLOAT_OPTIONS = frozenset({"gpu_memory_utilization", "workspace_reserve_gib", "host_reserve_gib", "p2t_threshold"})
_BOOL_OPTIONS = frozenset({"pool_resident_all", "allow_legacy_policy"})


def _parser() -> argparse.ArgumentParser:
    """未指定CLI値はNoneとし、ファイルの明示値を保持する。"""
    p = argparse.ArgumentParser(prog="vtrino check", description="Vtrino-only engine config and theoretical capacity check (CPU-only)")
    p.add_argument("--target", choices=["nvidia-32gb-12gb", "nvidia-24gb-12gb", "nvidia-12gb-5070", "nvidia-32gb-8gb", "apple-32gb", "apple-36gb"],
                   help="Design target (nvidia-32gb-8gb is retired and reports BLOCK with guidance). No model config or hardware detection. Exit code is the theoretical capacity verdict")
    p.add_argument("--config", type=Path, default=None, help="config file (JSON/YAML)")
    p.add_argument("--model-config", type=Path, default=None, help="existing model config path")
    p.add_argument("--hardware-json", type=Path, default=None, help="inject capacity; no hardware detection")
    p.add_argument("--backend", choices=["cuda", "mlx"], default=None)
    p.add_argument("--nvme-dir", default=None)
    for key, option in _CLI_OPTIONS.items():
        if key in _STRING_OPTIONS:
            p.add_argument(option, default=None)
        elif key in _BOOL_OPTIONS:
            p.add_argument(option, choices=["true", "false"], default=None)
        elif key in _FLOAT_OPTIONS:
            p.add_argument(option, type=float, default=None)
        else:
            p.add_argument(option, type=int, default=None)
    p.add_argument("--capacity-only", action="store_true", help="exit code is decided by capacity only; execution BLOCK is shown in a separate field")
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
    capacity_only = bool(args.target or args.capacity_only)
    result: dict[str, Any] = {
        "status": "BLOCK", "capacity_status": "BLOCK", "runtime_status": "BLOCK",
        "block_reason": None, "capacity_block_reason": None, "runtime_block_reason": None,
        "warnings": [], "settings": None, "plan": None, "target": args.target,
        "scope": "theoretical_capacity" if capacity_only else "runtime_admission",
    }
    try:
        if args.target and args.model_config:
            raise BlockError("--target and --model-config cannot be used together. Do not mix design dimensions with a real config")
        if not args.target and not args.model_config:
            raise BlockError("--target or --model-config is required")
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
        settings = load_settings(args.config, overrides)
        result["settings"] = settings.model_dump()
        result["warnings"] = list(settings_warnings(settings))
        # runtime 判定は serve の実経路で行う（E-H15-4 段 3）。serve は --backend に cuda を持たず（cli.py:48）、
        # NVIDIA の実行は backend=torch・device=cuda:N（serve.py:_torch_placement）。cuda は専用 executor の名前で、
        # 実行に使わない。よって cuda の既定は torch・cuda:0 として判定し、その経路を結果に明記する。
        runtime_settings = settings
        if settings.backend == "cuda":
            runtime_settings = settings.model_copy(update={"backend": "torch", "device": "cuda:0"})
            result["runtime_path"] = "serve backend=torch device=cuda:0 (the NVIDIA serve path; the dedicated backend=cuda executor is not used)"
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
            hw = load_hardware_json(args.hardware_json) if args.hardware_json else detect_hardware(
                nvme_dir=settings.nvme_dir, backend=settings.backend)
        result["hardware"] = asdict(hw)
        from vtrino_engine.config.resolved import ResolvedExecutionPlan

        execution = ResolvedExecutionPlan.from_settings(settings)
        result["execution"] = execution.document()
        from vtrino_engine.config.placement import auto_kv_placement

        # E-H19: 構成から KV の置き場を選ぶ（serve と同じ規則。明示の値は変えない）
        settings, auto = auto_kv_placement(settings, geometry, hw, execution=execution)
        if auto is not None:
            result["settings"] = settings.model_dump()
            result["warnings"].append(auto)
        plan = compute_plan(settings, geometry, hw, execution=execution)
        result["plan"] = _plan_dict(plan)
        result["warnings"] += list(plan.warnings)
        require_fits(plan)
        result["capacity_status"] = "PASS"
    except (BlockError, ValueError, OSError) as exc:
        result["capacity_block_reason"] = str(exc)
    if result["capacity_status"] == "PASS" and (capacity_only or result["runtime_status"] == "PASS"):
        result["status"] = "PASS"
    result["block_reason"] = result["capacity_block_reason"] or (
        result["runtime_block_reason"] if not capacity_only else None)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        _print_text(result)
    return 0 if result["status"] == "PASS" else 1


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
