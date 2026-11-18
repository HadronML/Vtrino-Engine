"""主対象の寸法計算・理論容量・未実装実行の分離をCPUだけで検査する。"""
from __future__ import annotations

import builtins
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from vtrino_engine import check
from vtrino_engine.config import VtrinoSettings, load_settings, require_supported
from vtrino_engine.config.hardware import GiB, target_hardware
from vtrino_engine.config.memory import compute_plan, require_fits, target_geometry
from vtrino_engine.errors import BlockError


@pytest.mark.parametrize("target,backend", [("nvidia-32gb-8gb", "cuda")])
def test_target_cli_needs_neither_device_nor_model(
    target: str, backend: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """設計値の検査成功をbackend実行成功と混同しない。"""
    def forbidden(**kwargs: object) -> None:
        raise AssertionError("実機検出は禁止")

    monkeypatch.setattr(check, "detect_hardware", forbidden)
    assert check.main(["--target", target, "--json", "--vtrino-speculative-block", "0"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == out["capacity_status"] == "PASS"
    assert out["runtime_status"] == "BLOCK"
    assert ("nvme_dir" in out["runtime_block_reason"]) if out["settings"]["backend"] == "mlx" else ("not implemented" in out["runtime_block_reason"])
    assert out["settings"]["backend"] == backend
    assert out["settings"]["p2t_budget_slots"] == 5500
    assert out["settings"]["max_total_tokens"] == 262144
    assert out["plan"]["logical_pool_bytes"] == 5500 * 2764812
    assert out["plan"]["nvme_required_bytes"] > 100 * GiB


def test_nvidia_dimensions_and_itemized_budgets() -> None:
    """丸め合計ではなく実寸法bytesからRAM・VRAMの内訳を得る。投機なし（speculative_block=0）の既存の期待（既定の投機は別の検査）。"""
    s = VtrinoSettings(speculative_block=0)
    g = target_geometry()
    plan = compute_plan(s, g, target_hardware("nvidia-32gb-8gb"))
    items = {i.name: i for i in plan.items}
    assert g.expert_nvfp4_bytes == 2764812
    # embedding（BF16、1 token 1 行しか読まない）だけ CPU。lm_head（FP8、毎 token 全体を読む）は GPU（2026-11-11）。
    assert "embedding_head" not in items
    assert items["embedding"].bytes == 2 * 248320 * 2560 and items["embedding"].location == "cpu"
    assert items["non_routed"].bytes == g.non_routed_bytes() - items["embedding"].bytes
    assert items["prompt_pool"].bytes == 5500 * g.expert_nvfp4_bytes
    assert items["prompt_pool"].location == "cpu"
    assert items["expert_cache"].location == "gpu"
    assert items["expert_cache"].bytes == GiB // 4
    assert items["kv"].bytes == 262144 * 9696
    assert items["kv"].location == "cpu"
    assert items["kv_indexer"].bytes >= 262144 * 768
    # 5,500 slot（論理 pool 14.16 GiB）・router（P1s＋D1 の実 byte 0.16 GiB）・drafter（NVFP4 推定 0.32 GiB）の新しい既定の値。
    # 旧（6,300 slot・router 0.25 GiB）からの差 CPU −2.15 GiB・GPU +0.32 GiB は、算術で一致することを確かめた（2026-11-16）。
    assert sum(i.bytes for i in plan.items if i.location == "cpu") / GiB == pytest.approx(25.6234, abs=.002)
    assert sum(i.bytes for i in plan.items if i.location == "gpu") / GiB == pytest.approx(6.3354, abs=.002)
    assert all(i.alias_of is None for i in plan.items)
    require_fits(plan)


def test_apple_residency_does_not_shrink_logical_pool() -> None:
    """9GiBは物理cacheだけを制限し、未常駐expertも論理poolに残す。"""
    s = VtrinoSettings(backend="mlx", speculative_block=0)  # MLX は投機なし（既定の投機は MLX で E-G まで BLOCK）
    plan = compute_plan(s, target_geometry(), target_hardware("apple-32gb"))
    items = {i.name: i for i in plan.items}
    assert s.prompt_pool == "streamed" and s.token_active == "gpu"
    assert items["prompt_pool"].bytes == 9 * GiB
    assert plan.resident_pool_slots == 3495
    assert plan.logical_pool_bytes == 5500 * 2764812
    # 非 routed（QKV FP8・変種3成分）・router（0.16 GiB）・drafter（0.32 GiB、unified）を含む最終の固定値（2026-11-16）。
    assert plan.constraints[0].used / GiB == pytest.approx(26.3466, abs=.002)
    assert items["kv"].location == "unified"
    require_fits(plan)


@pytest.mark.parametrize("axis", ["host_ram_bytes", "gpu_total_bytes", "gpu_free_bytes"])
def test_capacity_shortage_has_reason_and_preserves_settings(axis: str) -> None:
    """RAM・VRAM・利用可能量の不足を個別に拒否する。"""
    hw = target_hardware("nvidia-32gb-8gb")
    changes: dict[str, Any] = {axis: GiB}
    if axis == "gpu_total_bytes":
        changes["gpu_free_bytes"] = GiB
    s = VtrinoSettings()
    plan = compute_plan(s, target_geometry(), replace(hw, **changes))
    with pytest.raises(BlockError, match="exceeds"):
        require_fits(plan)
    assert s.p2t_budget_slots == 5500 and s.max_total_tokens == 262144


def test_available_ram_and_metal_working_set_are_independent_constraints() -> None:
    """搭載32GBでも実効RAMやMetal上限が不足すればBLOCKする。"""
    hw = target_hardware("apple-32gb")
    for changes in ({"host_available_bytes": GiB}, {"metal_working_set_bytes": GiB}):
        plan = compute_plan(VtrinoSettings(backend="mlx"), target_geometry(), replace(hw, **changes))
        assert not plan.fits
        assert any(not c.ok and ("available" in c.name or "Metal" in c.name) for c in plan.constraints)


def test_kv_explicit_gpu_budget_spills_only_remainder_to_pinned_ram() -> None:
    """明示GPU枠を超えるKVをpinned RAMへ分け、総長と精度を維持する。"""
    s = VtrinoSettings(kv_gpu_budget_bytes=GiB // 4)
    plan = compute_plan(s, target_geometry(), target_hardware("nvidia-32gb-8gb"))
    items = {i.name: i for i in plan.items}
    assert items["kv_gpu"].bytes <= GiB // 4
    assert items["kv_gpu"].bytes % 9696 == 0
    assert items["kv_gpu"].bytes + items["kv"].bytes == 262144 * 9696
    assert s.max_total_tokens == 262144


def test_overlarge_resident_cache_blocks_instead_of_clamping() -> None:
    """物理cacheの過大指定を暗黙縮小しない。"""
    s = VtrinoSettings(backend="mlx", pool_resident_bytes=30 * GiB)
    plan = compute_plan(s, target_geometry(), target_hardware("apple-32gb"))
    assert not plan.fits
    assert next(i.bytes for i in plan.items if i.name == "prompt_pool") == 30 * GiB


@pytest.mark.parametrize("backend", ["cuda", "mlx"])
def test_backend_not_implemented_even_when_memory_fits(backend: str) -> None:
    """BF16比較設定でも未実装backendを実行可能とはしない。"""
    s = load_settings(None, {"backend": backend, "kv_mode": "bf16", "nvme_dir": "/not-read"})
    with pytest.raises(BlockError, match="backend=.*not implemented"):
        require_supported(s)


def test_config_route_keeps_overrides_and_reports_both_statuses(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], text_config: dict[str, Any],
) -> None:
    """既存のconfig・model・注入容量経路も内訳を返して実行はBLOCKする。"""
    from dataclasses import asdict

    config = tmp_path / "settings.json"
    config.write_text(json.dumps({"max_total_tokens": 4096, "max_output_tokens": 512}))
    model = tmp_path / "model.json"
    model.write_text(json.dumps(text_config))
    hardware = tmp_path / "hardware.json"
    hardware.write_text(json.dumps(asdict(target_hardware("nvidia-32gb-8gb"))))
    assert check.main(["--config", str(config), "--model-config", str(model), "--hardware-json", str(hardware),
                       "--vtrino-max-total-tokens", "8192", "--vtrino-speculative-block", "0", "--json"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["settings"]["max_total_tokens"] == 8192
    assert out["settings"]["max_output_tokens"] == 512
    assert out["capacity_status"] == "PASS" and out["runtime_status"] == "BLOCK"
    assert out["plan"]["items"]


@pytest.mark.parametrize("field,value", [("head_dim", 255), ("ple_embed_dim", 2559), ("top_k", 513)])
def test_invalid_geometry_cannot_silently_truncate_bytes(field: str, value: int) -> None:
    """割り切れない量子化groupや不正なtop-kを丸めず拒否する。"""
    with pytest.raises(ValueError):
        replace(target_geometry(), **{field: value})


def test_target_geometry_is_the_same_as_model_metadata(text_config: dict[str, Any]) -> None:
    """組込み設計寸法はconfig経路と同一の式に渡される。"""
    from vtrino_engine.config.memory import geometry_from_config

    assert target_geometry() == geometry_from_config(text_config)


def test_ngram_large_prefetch_is_rejected_without_reducing_it() -> None:
    """大きな先読みを指定した場合、bounded cache枠を超えればBLOCKする。"""
    s = VtrinoSettings(ngram_prefetch_tokens=16384)
    plan = compute_plan(s, target_geometry(), target_hardware("nvidia-32gb-8gb"))
    assert not plan.fits
    assert any(not c.ok and "N-gram bounded" in c.name for c in plan.constraints)
    assert s.ngram_prefetch_tokens == 16384


def test_explicit_legacy_pool_locations_are_preserved() -> None:
    """旧GPU/CPU配置をhybridやstreamedへ勝手に読み替えない。"""
    for placement in ("gpu", "cpu"):
        s = VtrinoSettings.model_validate({"prompt_pool": placement, "token_active": placement})
        plan = compute_plan(s, target_geometry(), target_hardware("nvidia-32gb-8gb"))
        assert next(i.location for i in plan.items if i.name == "prompt_pool") == placement
        assert s.token_active == placement
        assert next(i.location for i in plan.items if i.name == "kv") == "cpu"


def test_core_import_does_not_import_tensor_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    """設定・理論計算の実行経路へtorch/MLXを持ち込まない。"""
    original = builtins.__import__

    def guarded(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.split(".")[0] in {"torch", "mlx"}:
            raise AssertionError(name)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    require_fits(compute_plan(VtrinoSettings(speculative_block=0), target_geometry(), target_hardware("nvidia-32gb-8gb")))
