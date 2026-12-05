"""torch backend の設定・事前計上・実行可否（決定 3）。

- backend=torch は device（cpu か cuda:N）が必須。cuda・mlx の未実装拒否は変えない。
- 事前計上: 32GB/8GB の既定 config の device（GPU）・host（RAM）bytes を計上し、上限超過は BLOCK（黙って縮めない）。
- torch の計上は cuda と同じ配置（non-routed・pool・expert cache・KV 等は GPU、embedding・P1s/D1H 等は CPU）を使う。
"""

from __future__ import annotations

import pytest

from vtrino_engine.config import VtrinoSettings, load_settings, require_supported
from vtrino_engine.config.hardware import GiB, HardwareInfo
from vtrino_engine.errors import BlockError


def test_torch_backend_requires_an_explicit_device() -> None:
    """backend=torch は device を明示する（cpu か cuda:N）。省略は BLOCK（黙って既定を選ばない）。"""
    with pytest.raises(BlockError, match="device"):
        require_supported(load_settings(None, {"backend": "torch"}))


def test_torch_backend_drops_only_the_backend_reason_from_the_gate() -> None:
    """backend=torch は「backend 未実装」の理由を出さない。KV の K FP8・V NVFP4 の格納は torch の演算で実装済み
    （reference の演算と E-H14 の常駐 QSA、`backends/torch_device/backend.py` の kv_append）なので理由に出さない。
    NVMe の実行に要る nvme_dir の不足は理由として残す（黙って通さない）。"""
    s = load_settings(None, {"backend": "torch", "device": "cpu"})
    with pytest.raises(BlockError) as info:
        require_supported(s)
    message = str(info.value)
    assert "backend=torch is not implemented" not in message
    assert "kv_mode=k_fp8_v_nvfp4" not in message
    assert "nvme_dir" in message
    require_supported(load_settings(None, {"backend": "torch", "device": "cpu", "nvme_dir": "/not-read"}))


def test_kv_storage_reason_remains_for_backends_without_an_implementation() -> None:
    """K FP8・V NVFP4 の格納の実装が無い backend（cuda の専用 executor）では、その理由を残す。"""
    with pytest.raises(BlockError, match="kv_mode=k_fp8_v_nvfp4 has no storage implementation"):
        require_supported(load_settings(None, {"backend": "cuda", "nvme_dir": "/not-read"}))


@pytest.mark.parametrize("backend", ["cuda"])
def test_cuda_stays_unimplemented(backend: str) -> None:
    """既存の cuda の未実装拒否は変えない（torch・mlx の追加で既存挙動を変えない）。"""
    with pytest.raises(BlockError, match=f"backend={backend}.*not implemented"):
        require_supported(load_settings(None, {"backend": backend, "nvme_dir": "/not-read"}))


def test_mlx_gate_clears_only_with_supported_kv_and_nvme_dir() -> None:
    """mlx は KV k_fp8_v_nvfp4 と nvme_dir の指定で gate を通る。bf16（比較用）は理由付きで止まる。"""
    require_supported(load_settings(None, {"backend": "mlx", "nvme_dir": "/not-read"}))
    with pytest.raises(BlockError, match="backend=mlx.*kv_mode"):
        require_supported(load_settings(None, {"backend": "mlx", "kv_mode": "bf16", "nvme_dir": "/not-read"}))
    with pytest.raises(BlockError, match="nvme_dir"):
        require_supported(load_settings(None, {"backend": "mlx"}))


def test_torch_device_must_be_cpu_or_cuda_index() -> None:
    """device の語彙は cpu と cuda:N だけ（他は設定の段で BLOCK する）。"""
    with pytest.raises(BlockError):
        load_settings(None, {"backend": "torch", "device": "mps"})


def test_32gb_12gb_default_budget_is_itemized_for_the_torch_device() -> None:
    """torch の既定計上は cuda と同じ配置。12GB の期待は項目の式（予備・snapshot・NVFP4 drafter を含む）と一致し、262K は理由付き BLOCK。"""
    from vtrino_engine.config.hardware import target_hardware
    from vtrino_engine.config.memory import compute_plan, require_fits, target_geometry

    s = load_settings(None, {"backend": "torch", "device": "cuda:0", "speculative_block": 0})  # 投機なしの既存の期待（既定の投機は別の検査）
    plan = compute_plan(s, target_geometry(), target_hardware("nvidia-32gb-12gb"))
    items = {i.name: i for i in plan.items}
    cpu_used = sum(i.bytes for i in plan.items if i.location == "cpu")
    gpu_used = sum(i.bytes for i in plan.items if i.location == "gpu")
    # 投機なしの予備 144 slot（CPU）と boundary の host 部（CPU）。E-H15-4 判断 1: KV と boundary（GPU 部）は GPU 側。
    # NVFP4 drafter（GPU）を式で含める。CPU は実寸法の CPU 項目の和（KV を含まない）。
    assert items["verify_reserve"].bytes == 144 * 2764812
    # E-H19: embedding は memmap（RAM に数えない）、OS の分は設計の目安 2GiB（旧 6GiB）
    assert cpu_used / GiB == pytest.approx(23.629301 - 2 * 248320 * 2560 / GiB - 4, abs=0.002)
    assert items["kv"].location == "gpu" and items["conversation_boundary"].location == "gpu"
    assert gpu_used / GiB == pytest.approx(8.999420 + 2.0, abs=0.002)  # E-H18: workspace 0.75 → 2.75 GiB
    assert plan.fits  # 段c の boundary 式で 12GB の 262K・B0 は容量内（実測）
    require_fits(plan)


def test_over_the_vram_budget_blocks_with_the_itemized_reason() -> None:
    """VRAM の上限を超える設定（常駐 pool を大きくする）は、理由付きで BLOCK する（黙って縮めない）。"""
    from vtrino_engine.config.memory import compute_plan, require_fits, target_geometry

    s = VtrinoSettings(backend="torch", device="cuda:0", pool_resident_bytes=12 * GiB)
    hw = HardwareInfo(gpu_total_bytes=8 * GiB, gpu_free_bytes=8 * GiB, host_ram_bytes=32 * GiB, nvme_free_bytes=0,
                      unified=False, device_name="設計対象 8GB", nvme_capacity_known=False)
    plan = compute_plan(s, target_geometry(), hw)
    assert not plan.fits
    with pytest.raises(BlockError, match="exceeds"):
        require_fits(plan)
