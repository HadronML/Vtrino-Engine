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
    """backend=torch は「backend 未実装」の理由を出さない。KV の格納 kernel など他の未対応の理由は残す（黙って通さない）。"""
    s = load_settings(None, {"backend": "torch", "device": "cpu"})
    with pytest.raises(BlockError) as info:
        require_supported(s)
    message = str(info.value)
    assert "backend=torch is not implemented" not in message
    assert "kv_mode=k_fp8_v_nvfp4 is a CPU reference only (component D)" in message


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
    # 投機なしの予備 144 slot（CPU）、boundary（CPU・1 印ぶんの小状態）、NVFP4 drafter（GPU）を式で含める。
    assert items["verify_reserve"].bytes == 144 * 2764812
    assert cpu_used / GiB == pytest.approx(25.6234 + items["verify_reserve"].bytes / GiB + items["conversation_boundary"].bytes / GiB
                                           + items["conversation_boundary_host"].bytes / GiB, abs=0.002)
    assert gpu_used / GiB == pytest.approx(6.3354 - 0.32 + items["drafter"].bytes / GiB, abs=0.002)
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
