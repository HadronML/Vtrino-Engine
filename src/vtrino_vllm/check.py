"""設定検査・ハードウェア判定・メモリ内訳を表示する CLI。

    python -m vtrino_vllm.check --config vtrino.yaml --model-config config.json [--vtrino-*] [--json]

- 設定の読込順: 設定ファイル → CLI の --vtrino-*（CLI が優先。未指定は None としてファイルの値を残す）。
- ハードウェアは --hardware-json（検査用の注入）か、未指定なら実機（torch）から読む。
- BLOCK なら非0で終了する。262K 超の長さは警告のみで PASS。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from vtrino_vllm.config import load_settings, require_supported, settings_warnings
from vtrino_vllm.errors import BlockError
from vtrino_vllm.hardware import GiB, HardwareInfo, detect_hardware, load_hardware_json
from vtrino_vllm.memory import MemoryPlan, compute_plan, geometry_from_config, require_fits

_CLI_OPTIONS: dict[str, str] = {
    "max_total_tokens": "--vtrino-max-total-tokens",
    "max_output_tokens": "--vtrino-max-output-tokens",
    "routed_all": "--vtrino-routed-all",
    "prompt_pool": "--vtrino-prompt-pool",
    "token_active": "--vtrino-token-active",
    "ngram": "--vtrino-ngram",
    "ngram_cache_bytes": "--vtrino-ngram-cache-bytes",
    "ngram_prefetch_tokens": "--vtrino-ngram-prefetch-tokens",
    "ngram_os_cache_reserve_bytes": "--vtrino-ngram-os-cache-reserve-bytes",
    "nvme_dir": "--vtrino-nvme-dir",
    "kv_mode": "--vtrino-kv-mode",
    "p2t_budget_slots": "--vtrino-p2t-budget-slots",
    "tensor_parallel": "--vtrino-tensor-parallel",
}


def _parser() -> argparse.ArgumentParser:
    """引数定義。--vtrino-* は値を持たないものは None のままにし、ファイルの値を残す。"""
    p = argparse.ArgumentParser(prog="python -m vtrino_vllm.check", description="Vtrino-vLLM の起動時検査（CPU のみ）")
    p.add_argument("--config", type=Path, default=None, help="設定ファイル（JSON / YAML）")
    p.add_argument("--model-config", type=Path, required=True, help="モデルの config.json（model_type と text_config を含む）")
    p.add_argument("--hardware-json", type=Path, default=None, help="容量の JSON（指定なら実機を問い合わせない）")
    p.add_argument("--nvme-dir", default=None)
    p.add_argument("--vtrino-max-total-tokens", type=int, default=None)
    p.add_argument("--vtrino-max-output-tokens", type=int, default=None)
    p.add_argument("--vtrino-routed-all", choices=["cpu", "nvme"], default=None)
    p.add_argument("--vtrino-prompt-pool", choices=["gpu", "cpu"], default=None)
    p.add_argument("--vtrino-token-active", choices=["gpu", "cpu"], default=None)
    p.add_argument("--vtrino-ngram", choices=["gpu", "cpu", "nvme"], default=None)
    p.add_argument("--vtrino-ngram-cache-bytes", type=int, default=None)
    p.add_argument("--vtrino-ngram-prefetch-tokens", type=int, default=None)
    p.add_argument("--vtrino-ngram-os-cache-reserve-bytes", type=int, default=None)
    p.add_argument("--vtrino-nvme-dir", default=None)
    p.add_argument("--vtrino-kv-mode", choices=["k_fp8_v_nvfp4", "bf16"], default=None)
    p.add_argument("--vtrino-p2t-budget-slots", type=int, default=None)
    p.add_argument("--vtrino-tensor-parallel", type=int, default=None)
    p.add_argument("--json", action="store_true", help="結果を JSON で出す")
    return p


def _plan_dict(plan: MemoryPlan) -> dict[str, Any]:
    """内訳の JSON 表現。bytes と GiB の両方を出す。"""
    return {
        "items": [{"name": i.name, "declared": i.declared, "location": i.location, "bytes": i.bytes, "alias_of": i.alias_of,
                   "gib": round(i.bytes / GiB, 3)} for i in plan.items],
        "constraints": [{"name": c.name, "used_bytes": c.used, "capacity_bytes": c.capacity, "ok": c.ok}
                        for c in plan.constraints],
    }


def run(argv: list[str] | None = None) -> int:
    """CLI の本体。戻り値は終了コード（PASS 0、BLOCK 1）。"""
    args = _parser().parse_args(argv)
    overrides: dict[str, object] = {
        key: getattr(args, option.removeprefix("--").replace("-", "_"))
        for key, option in _CLI_OPTIONS.items()
    }
    overrides["nvme_dir"] = args.vtrino_nvme_dir or args.nvme_dir
    result: dict[str, Any] = {"status": "PASS", "block_reason": None, "warnings": [], "settings": None, "plan": None}
    try:
        settings = load_settings(args.config, overrides)
        result["settings"] = settings.model_dump()
        result["warnings"] = list(settings_warnings(settings))
        require_supported(settings)
        model = json.loads(args.model_config.read_text(encoding="utf-8"))
        if not isinstance(model, dict):
            raise BlockError("model config は object が必要")
        geometry = geometry_from_config(model)
        hw: HardwareInfo = load_hardware_json(args.hardware_json) if args.hardware_json else detect_hardware(
            nvme_dir=settings.nvme_dir)
        plan = compute_plan(settings, geometry, hw)
        result["plan"] = _plan_dict(plan)
        result["hardware"] = {"device": hw.device_name, "unified": hw.unified, "gpu_total_gib": round(hw.gpu_total_bytes / GiB, 2),
                              "host_ram_gib": round(hw.host_ram_bytes / GiB, 2)}
        result["warnings"] += list(plan.warnings)
        require_fits(plan)
    except (BlockError, ValueError, OSError, json.JSONDecodeError) as exc:
        result["status"] = "BLOCK"
        result["block_reason"] = str(exc)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        _print_text(result)
    return 0 if result["status"] == "PASS" else 1


def _print_text(result: dict[str, Any]) -> None:
    """人が読む表示。BLOCK の理由は block_reason に1回だけ出す（内訳の重複を避ける）。"""
    print(f"status: {result['status']}")
    for w in result["warnings"]:
        print(f"WARNING: {w}")
    if result["block_reason"]:
        print(result["block_reason"])
    elif result["plan"]:
        for c in result["plan"]["constraints"]:
            print(f"  [{'OK' if c['ok'] else '超過'}] {c['name']}: {c['used_bytes'] / GiB:.2f} / {c['capacity_bytes'] / GiB:.2f} GiB")
        for i in result["plan"]["items"]:
            alias = f"（{i['alias_of']} と共有）" if i.get("alias_of") else ""
            print(f"    - {i['name']} ({i['location']}): {i['gib']:.2f} GiB{alias}")


def main(argv: list[str] | None = None) -> int:
    """エントリーポイント。"""
    return run(argv)


if __name__ == "__main__":
    sys.exit(main())
