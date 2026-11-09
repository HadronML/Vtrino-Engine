"""vLLM の general plugin の入口。

vLLM が全 process で `register()` を呼ぶ。vLLM が import できない環境（CPU テスト等）では何もしない。
vLLM がある場合: 版を検査し（0.31.0 以外は BLOCK）、設定（環境変数で指す設定ファイル）を読み、
ハードウェア判定とメモリ計算を走らせて、収まらなければ BLOCK する。部品C/Eの hook は SHA 検査後に登録する。

設定の指定は環境変数で行う（vLLM の general plugin は引数を受けないため）。CLI の --vtrino-* は
check コマンド専用。serve の標準引数と設定の長さ・同時実行数は部品Eで一致検査する。
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from vtrino_vllm.config import VtrinoSettings, load_settings, require_supported, settings_warnings
from vtrino_vllm.errors import BlockError
from vtrino_vllm.hardware import HardwareInfo, detect_hardware
from vtrino_vllm.memory import compute_plan, geometry_from_config, require_fits
from vtrino_vllm.patches import PATCH_TARGETS, verify_patch_targets
from vtrino_vllm.vllm_ngram import install_ngram
from vtrino_vllm.vllm_server import install_server

logger = logging.getLogger(__name__)

REQUIRED_VLLM_VERSION = "0.31.0"
ENV_CONFIG = "VTRINO_VLLM_CONFIG"  # 設定ファイル（JSON/YAML）の path（任意）
ENV_MODEL_CONFIG = "VTRINO_VLLM_MODEL_CONFIG"  # モデルの config.json の path（必須）
ENV_NVME_DIR = "VTRINO_VLLM_NVME_DIR"  # NVMe 配置時の作業 dir
ENV_VLLM_ROOT = "VTRINO_VLLM_VLLM_ROOT"  # 差し込み SHA 検査に使う vLLM の root（任意）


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
    model_path = os.environ.get(ENV_MODEL_CONFIG)
    if not model_path:
        raise BlockError(f"{ENV_MODEL_CONFIG} が未設定（モデルの config.json の path が必要）")
    model_config = _read_json_object(Path(model_path))
    config_path = os.environ.get(ENV_CONFIG)
    settings = load_settings(Path(config_path) if config_path else None, {"nvme_dir": os.environ.get(ENV_NVME_DIR)})
    hw = detect_hardware(nvme_dir=settings.nvme_dir)
    check_startup(settings, model_config, hw)
    install_ngram(settings, Path(vllm_root) if vllm_root else None)
    install_server(settings, Path(vllm_root) if vllm_root else None)
    logger.info("vtrino-vllm の起動時検査・N-gram・標準サーバ接続登録 PASS")


def _read_json_object(path: Path) -> dict[str, Any]:
    """JSON の object を読む。失敗は BLOCK。"""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BlockError(f"model config を読めない: {path.name}: {exc}") from exc
    if not isinstance(data, dict):
        raise BlockError("model config は object が必要")
    return data
