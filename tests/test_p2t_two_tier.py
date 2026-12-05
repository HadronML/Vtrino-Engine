"""E-H8 段 3: 12GB 構成の設計対象と、P2T の動的 cache の 2 段（GPU 段の slot 数・RAM 段の slot 数）の容量検査。

- 設計対象 nvidia-24gb-12gb（VRAM 12GB・RAM 24GB）と nvidia-32gb-12gb（VRAM 12GB・RAM 32GB）を足す。
- p2t_gpu_slots（GPU 段の slot 数、既定 0）を指定した時だけ、prompt_pool を GPU 段と RAM 段に分けて計上する。
- 0 の時は既存の計算（8GB 構成の prompt_pool・検査）と完全に同じ（回帰防止）。
- GPU 段が多すぎる・RAM 段が多すぎる時は理由付きで BLOCK する（黙って縮めない）。
"""

from __future__ import annotations

import pytest

from vtrino_engine.config import VtrinoSettings
from vtrino_engine.config.hardware import target_hardware
from vtrino_engine.config.memory import compute_plan, require_fits, target_geometry
from vtrino_engine.errors import BlockError

_EXPERT = target_geometry().expert_nvfp4_bytes


def test_twelve_gb_design_targets_exist_with_the_stated_capacities() -> None:
    """設計対象の容量: VRAM 12GiB（3060 の実測 12288 MiB）、RAM は 24GB・32GB（親の決定）。"""
    for target, ram in (("nvidia-24gb-12gb", 24_000_000_000), ("nvidia-32gb-12gb", 32_000_000_000)):
        hw = target_hardware(target)
        assert hw.gpu_total_bytes == 12 * 2**30
        assert hw.host_ram_bytes == ram
        assert hw.unified is False


def test_gpu_slots_default_zero_keeps_the_existing_eight_gb_plan_unchanged() -> None:
    """回帰: p2t_gpu_slots 既定（0）の計画は、従来の prompt_pool（RAM 14.16GiB）と同じ。"""
    s = VtrinoSettings(backend="cuda")
    plan = compute_plan(s, target_geometry(), target_hardware("nvidia-32gb-12gb"))
    names = {i.name: i for i in plan.items}
    assert "prompt_pool_gpu" not in names
    assert names["prompt_pool"].location == "cpu"
    assert names["prompt_pool"].bytes == 5_500 * _EXPERT


def test_gpu_slots_split_the_dynamic_cache_into_gpu_and_ram_segments() -> None:
    """2 段: GPU 段の slot は GPU、残りは RAM。合計は動的 cache の論理量（5,500 slot）と一致する。"""
    s = VtrinoSettings(backend="cuda", p2t_gpu_slots=1040)
    plan = compute_plan(s, target_geometry(), target_hardware("nvidia-24gb-12gb"))
    names = {i.name: i for i in plan.items}
    assert names["prompt_pool_gpu"].location == "gpu"
    assert names["prompt_pool_gpu"].bytes == 1_040 * _EXPERT
    assert names["prompt_pool"].location == "cpu"
    assert names["prompt_pool"].bytes == (5_500 - 1_040) * _EXPERT
    assert names["prompt_pool"].bytes + names["prompt_pool_gpu"].bytes == 5_500 * _EXPERT


def test_gpu_slots_above_the_logical_pool_are_refused() -> None:
    """GPU 段が論理 slot 数を超える指定は BLOCK（黙って縮めない）。"""
    with pytest.raises(ValueError):
        VtrinoSettings(backend="cuda", p2t_gpu_slots=5_501)


def test_gpu_slots_must_be_non_negative_integers() -> None:
    """負の slot 数は BLOCK（Pydantic の値域）。"""
    with pytest.raises(ValueError):
        VtrinoSettings(backend="cuda", p2t_gpu_slots=-1)


def test_twelve_gb_plan_with_kv_in_host_ram_and_the_formula_split_fits_the_12gib_card() -> None:
    """E-H18（実機の作業領域を計上、workspace 2.75GiB）: KV を GPU に置くと GPU 段の slot を置く余地が無い（旧 1,040 slot は超過）。
    KV を RAM に置けば 750 slot の GPU 段でも VRAM 12GiB に収まる。boundary は 1 個分（小状態、約 0.11 GiB）。
    """
    old = compute_plan(VtrinoSettings(backend="cuda", kv_placement="gpu", p2t_gpu_slots=1040), target_geometry(),
                       target_hardware("nvidia-24gb-12gb"))
    assert old.fits is False  # E-H18 の前に収まるとしていた分割（実機の作業領域を数えていなかった）
    s = VtrinoSettings(backend="cuda", kv_placement="ram_pinned", p2t_gpu_slots=750)
    plan = compute_plan(s, target_geometry(), target_hardware("nvidia-24gb-12gb"))
    gpu_total = sum(i.bytes for i in plan.items if i.location == "gpu")
    assert gpu_total < 12 * 2**30 * s.gpu_memory_utilization
    assert next(i.bytes for i in plan.items if i.name == "conversation_boundary") < 2 * 262144 * 10464 / 10
    assert plan.fits is True


def test_gpu_segment_beyond_the_card_is_blocked_with_the_gpu_breakdown() -> None:
    """GPU 段を増やして枠（12GiB）を超えると、内訳付きの BLOCK（黙って縮めない）。"""
    s = VtrinoSettings(backend="cuda", kv_placement="gpu", p2t_gpu_slots=5_500)
    plan = compute_plan(s, target_geometry(), target_hardware("nvidia-24gb-12gb"))
    assert plan.fits is False
    with pytest.raises(BlockError, match="gpu VRAM"):
        require_fits(plan)
