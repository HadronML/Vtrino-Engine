"""Tests for plain `vtrino check` (local hardware auto-detection, disk check, and optimal settings)."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import NamedTuple

import pytest

from vtrino_engine import check, launch
from vtrino_engine.config.hardware import GiB, HardwareInfo, target_hardware
from vtrino_engine.errors import BlockError


class _DiskUsage(NamedTuple):
    total: int
    used: int
    free: int


def test_local_check_apple_32gb_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Plain `vtrino check` on a 32 GiB Apple Silicon Mac passes and prints MLX optimal settings."""
    hw = HardwareInfo(
        gpu_total_bytes=34_359_738_368,
        gpu_free_bytes=34_359_738_368,
        host_ram_bytes=34_359_738_368,
        nvme_free_bytes=0,
        unified=True,
        device_name="Apple M6 (recommended=26800603136, wired_limit_mb=0)",
        host_available_bytes=30 * GiB,
        metal_working_set_bytes=26_800_603_136,
        nvme_capacity_known=False,
    )
    monkeypatch.setattr(launch, "detect_default_backend", lambda: ("mlx", None, "MLX / Metal (Apple M6)"))
    monkeypatch.setattr(check, "detect_hardware", lambda **_kw: hw)
    monkeypatch.setattr(check.shutil, "disk_usage", lambda _p: _DiskUsage(500 * GiB, 200 * GiB, 300 * GiB))

    code = check.main(["--root", str(tmp_path / "model")])
    out = capsys.readouterr().out
    assert code == 0
    assert "status: PASS (scope=local_hardware)" in out
    assert "capacity: PASS; runtime: PASS" in out
    assert "Apple M6" in out
    assert "backend: mlx (Metal)" in out
    assert "pool_resident_all=true" in out
    assert "vtrino chat" in out
    assert "vtrino run" in out


def test_local_check_apple_16gb_blocks_with_guidance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Plain `vtrino check` on a 16 GiB Mac blocks with the 32 GB minimum requirement and toy hint."""
    hw = HardwareInfo(
        gpu_total_bytes=16 * GiB,
        gpu_free_bytes=16 * GiB,
        host_ram_bytes=16 * GiB,
        nvme_free_bytes=0,
        unified=True,
        device_name="Apple M2",
        host_available_bytes=10 * GiB,
        metal_working_set_bytes=11 * GiB,
        nvme_capacity_known=False,
    )
    monkeypatch.setattr(launch, "detect_default_backend", lambda: ("mlx", None, "MLX / Metal (Apple M2)"))
    monkeypatch.setattr(check, "detect_hardware", lambda **_kw: hw)
    monkeypatch.setattr(check.shutil, "disk_usage", lambda _p: _DiskUsage(500 * GiB, 200 * GiB, 300 * GiB))

    code = check.main(["--root", str(tmp_path / "model")])
    out = capsys.readouterr().out
    assert code == 1
    assert "status: BLOCK (scope=local_hardware)" in out
    assert "at least 32 GB unified memory" in out
    assert "vtrino chat --toy" in out
    # Non-verbose block output hides the 30-line per-component breakdown.
    assert "    - routed_all" not in out


def test_local_check_cuda_multi_gpu_auto_selects_most_free_and_suggests_second(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Multi-GPU CUDA host picks the GPU with the most free VRAM, computes gpu_slots, and hints 2nd instance."""
    gpus = [
        launch.CudaGpuInfo(index=0, name="RTX 3090", free_bytes=18 * GiB, total_bytes=24 * GiB),
        launch.CudaGpuInfo(index=1, name="RTX 3090", free_bytes=23 * GiB, total_bytes=24 * GiB),
    ]
    seen_device_indices: list[int] = []

    def fake_detect(*, nvme_dir: str | None = None, backend: str = "cuda", device_index: int = 0) -> HardwareInfo:
        assert backend == "cuda"
        seen_device_indices.append(device_index)
        return HardwareInfo(
            gpu_total_bytes=24 * GiB,
            gpu_free_bytes=23 * GiB,
            host_ram_bytes=64 * GiB,
            nvme_free_bytes=0,
            unified=False,
            device_name="RTX 3090",
            host_available_bytes=56 * GiB,
            nvme_capacity_known=False,
        )

    monkeypatch.setattr(launch, "detect_default_backend", lambda: ("torch", "cuda:1", "CUDA RTX 3090 (cuda:1, 23.0/24.0 GiB free; 2 GPUs)"))
    monkeypatch.setattr(launch, "list_cuda_gpus", lambda: gpus)
    monkeypatch.setattr(check, "detect_hardware", fake_detect)
    monkeypatch.setattr(check.shutil, "disk_usage", lambda _p: _DiskUsage(1000 * GiB, 200 * GiB, 800 * GiB))

    code = check.main(["--root", str(tmp_path / "model"), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert seen_device_indices == [1]
    assert payload["status"] == "PASS"
    assert payload["scope"] == "local_hardware"
    assert payload["capacity_status"] == "PASS"
    assert payload["runtime_status"] == "PASS"
    assert payload["recommended"]["device"] == "cuda:1"
    assert payload["recommended"]["kv_placement"] == "ram_pinned"
    assert payload["recommended"]["gpu_slots"] >= 5000
    assert payload["recommended"]["second_gpu_hint"]["device"] == "cuda:0"
    assert "--device cuda:0 --port 18086" in payload["recommended"]["second_gpu_hint"]["command"]
    assert len(payload["gpus"]) == 2
    assert payload["gpus"][1]["selected"] is True


def test_local_check_disk_shortage_blocks_unless_capacity_only_or_model_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Low free disk space blocks plain `vtrino check` when model is absent, but passes if manifest exists or --capacity-only."""
    hw = HardwareInfo(
        gpu_total_bytes=12 * GiB,
        gpu_free_bytes=12 * GiB,
        host_ram_bytes=32 * GiB,
        nvme_free_bytes=0,
        unified=False,
        device_name="RTX 3060",
        host_available_bytes=28 * GiB,
        nvme_capacity_known=False,
    )
    monkeypatch.setattr(launch, "detect_default_backend", lambda: ("torch", "cuda:0", "CUDA (RTX 3060)"))
    monkeypatch.setattr(launch, "list_cuda_gpus", lambda: [launch.CudaGpuInfo(0, "RTX 3060", 12 * GiB, 12 * GiB)])
    monkeypatch.setattr(check, "detect_hardware", lambda **_kw: hw)
    monkeypatch.setattr(check.shutil, "disk_usage", lambda _p: _DiskUsage(200 * GiB, 170 * GiB, 30 * GiB))

    model_dir = tmp_path / "Vtrino-V1-Flash"
    assert check.main(["--root", str(model_dir), "--json"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "BLOCK"
    assert out["capacity_status"] == "PASS"
    assert out["disk"]["ok"] is False
    assert "insufficient disk space" in out["block_reason"]

    # With --capacity-only, RAM/VRAM capacity alone decides exit code.
    assert check.main(["--root", str(model_dir), "--capacity-only", "--json"]) == 0
    out_cap = json.loads(capsys.readouterr().out)
    assert out_cap["status"] == "PASS"
    assert out_cap["scope"] == "theoretical_capacity"

    # Once vtrino-manifest.json is present, download space is no longer needed.
    model_dir.mkdir()
    (model_dir / "vtrino-manifest.json").write_text("{}", encoding="utf-8")
    assert check.main(["--root", str(model_dir), "--json"]) == 0
    out_ready = json.loads(capsys.readouterr().out)
    assert out_ready["status"] == "PASS"
    assert out_ready["disk"]["model_ready"] is True
    assert out_ready["disk"]["ok"] is True


def test_local_check_hardware_json_skips_local_probes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """`vtrino check --hardware-json` infers backend from JSON without touching local GPU or disk."""
    def forbidden(*_a: object, **_kw: object) -> object:
        raise AssertionError("local hardware detection must not run with --hardware-json")

    monkeypatch.setattr(launch, "detect_default_backend", forbidden)
    monkeypatch.setattr(check, "detect_hardware", forbidden)
    hw_file = tmp_path / "hw.json"
    hw_file.write_text(json.dumps(asdict(target_hardware("nvidia-32gb-12gb"))), encoding="utf-8")

    code = check.main(["--hardware-json", str(hw_file), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["status"] == "PASS"
    assert payload["recommended"]["backend"] == "torch"
    assert payload["recommended"]["kv_placement"] == "ram_pinned"
    assert payload["recommended"]["gpu_slots"] > 0
    assert "disk" not in payload


def test_local_check_no_accelerator_reports_install_hint(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """If no CUDA or MLX accelerator is available, plain `vtrino check` reports BLOCK with install instructions."""
    def no_gpu() -> tuple[str, str | None, str]:
        raise BlockError("BLOCK No supported GPU accelerator detected (NVIDIA CUDA or Apple Silicon MLX).")

    monkeypatch.setattr(launch, "detect_default_backend", no_gpu)
    code = check.main([])
    out = capsys.readouterr().out
    assert code == 1
    assert "status: BLOCK" in out
    assert "No supported GPU accelerator detected" in out


def test_target_rejects_device_and_root(capsys: pytest.CaptureFixture[str]) -> None:
    """Design targets must not mix with local-only flags `--device` or `--root`."""
    assert check.main(["--target", "nvidia-32gb-12gb", "--device", "cuda:0"]) == 1
    assert "--device cannot be used with --target" in capsys.readouterr().out
    assert check.main(["--target", "nvidia-32gb-12gb", "--root", "/tmp"]) == 1
    assert "--root cannot be used with --target" in capsys.readouterr().out


def test_required_download_threshold_is_at_least_130gb_and_formatted_in_gb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Download disk check requires >=130 GB (~130.9 GB with 5 GiB margin) and displays decimal GB."""
    from vtrino_engine.config.hardware import GB
    from vtrino_engine.config.memory import required_download_bytes, target_geometry

    req = required_download_bytes(target_geometry())
    assert 130 * GB <= req < 135 * GB

    hw = HardwareInfo(
        gpu_total_bytes=12 * GiB,
        gpu_free_bytes=12 * GiB,
        host_ram_bytes=32 * GiB,
        nvme_free_bytes=0,
        unified=False,
        device_name="RTX 3060",
        host_available_bytes=28 * GiB,
        nvme_capacity_known=False,
    )
    monkeypatch.setattr(launch, "detect_default_backend", lambda: ("torch", "cuda:0", "CUDA (RTX 3060)"))
    monkeypatch.setattr(launch, "list_cuda_gpus", lambda: [launch.CudaGpuInfo(0, "RTX 3060", 12 * GiB, 12 * GiB)])
    monkeypatch.setattr(check, "detect_hardware", lambda **_kw: hw)
    monkeypatch.setattr(check.shutil, "disk_usage", lambda _p: _DiskUsage(200 * GB, 72 * GB, 128 * GB))

    assert check.main(["--root", str(tmp_path / "model")]) == 1
    out_block = capsys.readouterr().out
    assert "128.0 GB free" in out_block
    assert "GB required" in out_block
    assert "[INSUFFICIENT]" in out_block

    monkeypatch.setattr(check.shutil, "disk_usage", lambda _p: _DiskUsage(200 * GB, 65 * GB, 135 * GB))
    assert check.main(["--root", str(tmp_path / "model")]) == 0
    out_ok = capsys.readouterr().out
    assert "135.0 GB free" in out_ok
    assert "[OK]" in out_ok
