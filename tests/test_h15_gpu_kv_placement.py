"""E-H15-4 段 2a: 12GB の KV 配置（device・判断 1）と 5070 target（判断 2）の契約テスト（CPU のみ）。

親の判断（request-H15-4-stage2.md）:
1. 12GB の KV の置き場は device（GPU）。planner・gpu_slots の式・receipt を全部この配置に合わせる。
   kv_placement=ram_pinned を明示した場合は、実行器が未対応なので理由付き BLOCK（設計 §5.5 の不一致を残さない）。
2. 5070（12,227MiB = 11.94GiB）は許す。target の VRAM は実カードの小さい方 11.94GiB。gpu_slots は当日の total で式を回す。
"""
from __future__ import annotations

import pytest

from vtrino_engine.config import VtrinoSettings
from vtrino_engine.config.hardware import GiB, target_hardware
from vtrino_engine.config.memory import compute_plan, target_geometry
from vtrino_engine.config.placement import default_gpu_slots, resolve_placement
from vtrino_engine.config.resolved import ResolvedExecutionPlan


def test_default_kv_placement_is_gpu() -> None:
    """判断 1: 既定の KV の置き場は device（GPU）。ram_pinned は既定から外す。"""
    assert VtrinoSettings().kv_placement == "gpu"


def test_explicit_ram_pinned_is_accepted_for_torch_and_blocked_for_mlx() -> None:
    """E-H19 7（2026-12-04）: 実行器が KV を host に置けるようになった（resident QSA の kv_host）。torch・CUDA は受け、
    MLX（unified）は理由付きで BLOCK する。設定の検査は `_cross_check` の ValueError（pydantic が ValidationError に包む）。
    """
    assert VtrinoSettings(kv_placement="ram_pinned").kv_placement == "ram_pinned"
    with pytest.raises(ValueError, match="ram_pinned"):
        VtrinoSettings(backend="mlx", kv_placement="ram_pinned")


def test_kv_is_counted_on_gpu_in_the_default_plan() -> None:
    """既定の plan は KV を GPU の項目として計上する（CPU には KV を置かない）。"""
    plan = compute_plan(VtrinoSettings(max_total_tokens=262144, max_output_tokens=65536),
                        target_geometry(), target_hardware("nvidia-32gb-12gb"))
    kv = [i for i in plan.items if i.name == "kv"]
    assert kv and all(i.location == "gpu" for i in kv)
    assert not any(i.name == "kv" and i.location == "cpu" for i in plan.items)


def test_gpu_slots_formula_uses_the_gpu_fixed_with_kv_on_device() -> None:
    """判断 1: gpu_slots の式は KV を GPU に置いた後の G_fixed で出す（ram_pinned の G_fixed を使わない）。"""
    settings = VtrinoSettings(max_total_tokens=262144, max_output_tokens=65536)
    execution = ResolvedExecutionPlan.from_settings(settings)
    placement = resolve_placement(settings, target_geometry(), target_hardware("nvidia-32gb-12gb"),
                                  execution=execution, backend="cuda")
    plan = compute_plan(settings, target_geometry(), target_hardware("nvidia-32gb-12gb"), execution=execution)
    gpu_fixed = sum(i.bytes for i in plan.items if i.declared == "gpu"
                    and i.name not in ("prompt_pool_gpu", "expert_cache"))
    assert placement.fixed_gpu_bytes == gpu_fixed
    assert any(i.name == "kv" and i.location == "gpu" for i in plan.items)
    assert placement.formula_gpu_slots == default_gpu_slots(
        vram_bytes=12 * GiB, fixed_gpu_bytes=gpu_fixed, expert_bytes=target_geometry().expert_nvfp4_bytes,
        cap=execution.reserve_slots + 5500)


def test_nvidia_12gb_formula_value_with_kv_on_device() -> None:
    """判断 1 の見込み確認: 3060（12GiB）の式は KV 配置の G_fixed で出し直した値（親の見込み『約 700 前後』は
    workspace・driver 等の計上込みで、式の値はそれより大きい。差は計上項目で説明できる）。"""
    settings = VtrinoSettings(max_total_tokens=262144, max_output_tokens=65536)
    execution = ResolvedExecutionPlan.from_settings(settings)
    placement = resolve_placement(settings, target_geometry(), target_hardware("nvidia-32gb-12gb"),
                                  execution=execution, backend="cuda")
    expert = target_geometry().expert_nvfp4_bytes
    assert placement.formula_gpu_slots == (12 * GiB - GiB - placement.fixed_gpu_bytes) // expert


def test_5070_target_is_the_card_minimum_11_94_gib() -> None:
    """判断 2: 5070（12,227MiB）を target として許す。VRAM は 11.94GiB（小さい方の実カード）。"""
    hw = target_hardware("nvidia-12gb-5070")
    assert hw.gpu_total_bytes == 12227 * 2**20
    assert round(hw.gpu_total_bytes / GiB, 2) == 11.94
    assert hw.unified is False


def test_3060_target_is_12_gib_exact() -> None:
    """3060（12,288MiB）の target は 12GiB のまま。"""
    assert target_hardware("nvidia-32gb-12gb").gpu_total_bytes == 12 * GiB


def test_5070_formula_uses_its_own_total_not_12_gib() -> None:
    """判断 2: gpu_slots は実機の total で式を回す。5070 の式は 3060 より小さい（同じ G_fixed）。"""
    settings = VtrinoSettings(max_total_tokens=262144, max_output_tokens=65536)
    execution = ResolvedExecutionPlan.from_settings(settings)
    p3060 = resolve_placement(settings, target_geometry(), target_hardware("nvidia-32gb-12gb"),
                              execution=execution, backend="cuda")
    p5070 = resolve_placement(settings, target_geometry(), target_hardware("nvidia-12gb-5070"),
                              execution=execution, backend="cuda")
    assert p5070.fixed_gpu_bytes == p3060.fixed_gpu_bytes
    assert p5070.formula_gpu_slots < p3060.formula_gpu_slots
    assert p5070.vram_bytes == 12227 * 2**20


def test_8gb_target_exists_again() -> None:
    """8GB target は 2026-12-04 に復活（容量の判定は check が行う）。"""
    assert target_hardware("nvidia-32gb-8gb").gpu_total_bytes == 8 * 2**30


def test_shared_drafter_head_moves_the_bf16_head_copy_into_the_gpu_segment() -> None:
    """E-H21: drafter が target の lm_head を共有すると、CUDA の drafter の BF16 の head の複製（vocab × hidden × 2 byte）の分だけ
    GPU 段の式の値が増える（既定の off は変わらない）。3060（RAM 上の KV）で 834 → 約 1,293 slot。"""
    settings = VtrinoSettings(max_total_tokens=262144, max_output_tokens=65536, kv_placement="ram_pinned")
    execution = ResolvedExecutionPlan.from_settings(settings)
    g = target_geometry()
    hw = target_hardware("nvidia-32gb-12gb")
    off = resolve_placement(settings, g, hw, execution=execution, backend="cuda")
    on = resolve_placement(settings, g, hw, execution=execution, backend="cuda", drafter_shared_head=True)
    head = g.vocab_size * g.hidden * 2
    assert on.fixed_gpu_bytes == off.fixed_gpu_bytes - head
    assert on.formula_gpu_slots - off.formula_gpu_slots in (head // g.expert_nvfp4_bytes, head // g.expert_nvfp4_bytes + 1)
    mlx = resolve_placement(settings, g, hw, execution=execution, backend="mlx", drafter_shared_head=True)
    assert mlx.fixed_gpu_bytes == off.fixed_gpu_bytes  # CUDA だけ（MLX は E-H19 で共有済み、計上も別）
