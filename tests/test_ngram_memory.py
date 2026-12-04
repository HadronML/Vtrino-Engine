"""PLE の3配置について GPU/CPU/NVMe/共有容量を数式で検査する。"""
from __future__ import annotations

from typing import Any

import pytest

from vtrino_engine.config import VtrinoSettings
from vtrino_engine.config.hardware import GiB, HardwareInfo
from vtrino_engine.config.memory import compute_plan, geometry_from_config


@pytest.mark.parametrize("placement", ["cpu", "gpu", "nvme"])
@pytest.mark.parametrize("unified", [False, True])
def test_ngram_plan_placement_and_staging(text_config: dict[str, Any], placement: str, unified: bool) -> None:
    """全表47.68GiBを正しい配置で一度だけ計上し、staging/LRU/OS余裕を分離する。"""
    settings = VtrinoSettings.model_validate({"ngram": placement, "nvme_dir": "/unused"})
    hw = HardwareInfo(gpu_total_bytes=512 * GiB, gpu_free_bytes=500 * GiB, host_ram_bytes=512 * GiB,
                      nvme_free_bytes=2000 * GiB, unified=unified, device_name="synthetic")
    geometry = geometry_from_config(text_config)
    plan = compute_plan(settings, geometry, hw)
    items = {i.name: i for i in plan.items}
    table = items["ngram"]
    assert geometry.ngram_bytes == 320_001_536 * 160 == 51_200_245_760
    assert table.bytes == geometry.ngram_bytes
    assert table.declared == placement
    assert table.location == ("unified" if unified and placement != "nvme" else placement)
    if placement == "nvme":
        assert items["ngram_cache"].bytes == settings.ngram_cache_bytes
        assert items["ngram_os_page_cache"].bytes == settings.ngram_os_cache_reserve_bytes
        assert items["ngram_host_staging"].bytes > 0
        # E-H19: embedding も file の memmap で NVMe 側に数える
        assert any(c.name.startswith("nvme") and c.used == geometry.ngram_bytes + geometry.num_layers * geometry.routed_experts * geometry.expert_nvfp4_bytes
                   + geometry.embedding_bytes for c in plan.constraints)
    if placement != "gpu":
        assert items["ngram_gpu_staging"].bytes == settings.ngram_prefetch_tokens * (geometry.ple_embed_dim + geometry.ngram_head_count * 8)
    assert plan.fits


def test_unified_nvme_capacity_is_not_skipped(text_config: dict[str, Any]) -> None:
    """共有メモリ機でも NVMe 不足を見逃さない。"""
    hw = HardwareInfo(gpu_total_bytes=512 * GiB, gpu_free_bytes=500 * GiB, host_ram_bytes=512 * GiB,
                      nvme_free_bytes=1, unified=True, device_name="synthetic")
    plan = compute_plan(VtrinoSettings(ngram="nvme", nvme_dir="/unused"), geometry_from_config(text_config), hw)
    assert not plan.fits
