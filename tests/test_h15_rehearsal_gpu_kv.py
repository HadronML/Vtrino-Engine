"""E-H15-4 段 2e: 本番と同じ経路で 12GB の既定配置（判断 1: KV は GPU）が通ることの CPU リハーサル（toy 配布・実 Engine）。

本番の経路: config 解決（resolve_distribution_config）→ preflight → Engine → receipt。偽物は toy の寸法（toy_geometry）だけ。
既存の `test_h15_startup.py` の経路に、判断 1 の既定（kv_placement 未指定＝gpu）と、ram_pinned の明示 BLOCK が
本番経路でも効くことを足す。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.dflash2_dist_support import write_distribution_with_drafter
from vtrino_engine.config import VtrinoSettings
from vtrino_engine.engine import Engine, toy_geometry
from vtrino_engine.serve import resolve_distribution_config


def test_default_config_resolves_the_kv_on_gpu_path(tmp_path: Path) -> None:
    """判断 1: 配布の本番経路で、kv_placement 未指定の既定は gpu（toy 配布で解決し receipt の配置と一致）。"""
    sha = write_distribution_with_drafter(tmp_path, toy_geometry(), block=4)
    settings_file = tmp_path.parent / (tmp_path.name + "-gpu-settings.json")
    settings_file.write_text(json.dumps({"max_total_tokens": 4096, "max_output_tokens": 8, "prefill_chunk_tokens": 96}))
    settings, cfg = resolve_distribution_config(tmp_path, manifest_sha256=sha, backend="reference", device=None,
                                                speculative="auto", settings_path=settings_file)
    assert settings.kv_placement == "gpu"
    assert cfg.execution_plan is not None
    eng = Engine.from_distribution(tmp_path, manifest_sha256=sha, config=cfg)
    assert eng.execution_plan == cfg.execution_plan


def test_explicit_ram_pinned_is_blocked_on_the_production_path_for_mlx(tmp_path: Path) -> None:
    """E-H19 7: 本番経路でも、MLX での ram_pinned の明示は理由付きで BLOCK（黙って読み替えない）。torch は受ける。

    本番経路（resolve_distribution_config）は設定の検査を BlockError（invalid config）に包むので、その型で理由を確かめる。
    """
    from vtrino_engine.errors import BlockError

    sha = write_distribution_with_drafter(tmp_path, toy_geometry(), block=4)
    with pytest.raises(BlockError, match="ram_pinned"):
        resolve_distribution_config(tmp_path, manifest_sha256=sha, backend="mlx", device=None,
                                    speculative="auto", overrides={"kv_placement": "ram_pinned"})


def test_settings_default_matches_the_resolved_default() -> None:
    """判断 1: 設定の既定と、本番経路で解決された既定が同じ（gpu）。"""
    assert VtrinoSettings().kv_placement == "gpu"
