"""ハードウェア容量の表現と判定。

判定は2層に分ける。
- 純粋層: HardwareInfo（注入可能な dataclass）と is_unified / unified_capacity。CPU テストはこれだけを使う。
- 実機層: detect_hardware。torch と OS へ問い合わせる薄い層で、torch が無い環境では BLOCK する。

ユニファイドメモリの判定根拠:
- vLLM 0.31.0 は `platforms/cuda.py:718-719` の `is_integrated_gpu` で
  `torch.cuda.get_device_properties(device_id).is_integrated` を読み、`utils/mem_utils.py:59`
  で UMA（CPU と GPU が同じ物理メモリ、例: DGX Spark・GB10、GH200、Jetson）として扱う。
- 本 repo も同じ属性を使う（CUDA の cudaDevAttrIntegrated に対応）。属性が無ければ False（discrete）とする。
- 注意: この判定は GPU 実機で未確認（CPU 環境では実行しない）。GB10 の実測値は未検証。
"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vtrino_engine.errors import BlockError

GiB = 2**30
GB = 10**9


@dataclass(frozen=True)
class HardwareInfo:
    """計算に使うハードウェア容量（バイト）。実機の問い合わせ結果をここに入れる。"""

    gpu_total_bytes: int
    gpu_free_bytes: int
    host_ram_bytes: int
    nvme_free_bytes: int
    unified: bool
    device_name: str
    host_available_bytes: int | None = None
    metal_working_set_bytes: int | None = None
    # 設計targetではNVMeの搭載量を仮定しない。必要bytesを別に表示する。
    nvme_capacity_known: bool = True

    def __post_init__(self) -> None:
        """容量は非負整数。ユニファイドかどうかは bool。"""
        for name in ("gpu_total_bytes", "gpu_free_bytes", "host_ram_bytes", "nvme_free_bytes"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be an integer ≥ 0")
        if type(self.unified) is not bool or type(self.nvme_capacity_known) is not bool:
            raise ValueError("unified and nvme_capacity_known must be bool")
        for name in ("host_available_bytes", "metal_working_set_bytes"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{name} must be an integer ≥ 0 or None")
        if self.host_available_bytes is not None and self.host_available_bytes > self.host_ram_bytes:
            raise ValueError("host_available_bytes must be ≤ host_ram_bytes")
        if self.gpu_free_bytes > self.gpu_total_bytes:
            raise ValueError("gpu_free_bytes must be ≤ gpu_total_bytes")


def is_unified(hw: HardwareInfo) -> bool:
    """ユニファイドメモリかどうか。"""
    return hw.unified


def linux_mem_available(meminfo: str) -> int:
    """/proc/meminfo の MemAvailable（kB）を bytes で返す（E-H19 5。無ければ ValueError）。"""
    for line in meminfo.splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1]) * 1024
    raise ValueError("MemAvailable not found in /proc/meminfo")


def macos_mem_available(vm_stat: str) -> int:
    """vm_stat から OS がすぐ回収できる空き RAM の目安（bytes）を返す（E-H19 5）。

    基本は `Pages free + Pages inactive + Pages speculative + Pages purgeable`。
    実機の `vm_stat` に `File-backed pages` がある場合は、active 側にあるファイルキャッシュも
    OS が回収できるため `Pages free + File-backed pages` と大きい方を採用する（`Pages free` と
    `File-backed pages` は互いに素な物理ページ集合で、anonymous / wired / compressor の
    実使用メモリを含まない）。
    """
    import re

    head = re.search(r"page size of (\d+) bytes", vm_stat)
    if head is None:
        raise ValueError("vm_stat page size not found")
    page = int(head.group(1))
    counts: dict[str, int] = {}
    for key in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"):
        m = re.search(rf"^{key}:\s+(\d+)\.", vm_stat, re.MULTILINE)
        if m is None:
            raise ValueError(f"vm_stat field not found: {key}")
        counts[key] = int(m.group(1))
    base = sum(counts.values())
    file_backed = re.search(r"^File-backed pages:\s+(\d+)\.", vm_stat, re.MULTILINE)
    if file_backed is not None:
        base = max(base, counts["Pages free"] + int(file_backed.group(1)))
    return base * page


def _host_available_bytes() -> int | None:
    """今使える RAM（Linux は MemAvailable、macOS は vm_stat）。読めなければ None（設計の目安で判定する）。"""
    import subprocess
    import sys

    try:
        if sys.platform.startswith("linux"):
            return linux_mem_available(Path("/proc/meminfo").read_text(encoding="utf-8"))
        if sys.platform == "darwin":
            done = subprocess.run(["vm_stat"], capture_output=True, text=True, check=False)
            return macos_mem_available(done.stdout) if done.returncode == 0 else None
    except (OSError, ValueError):
        return None
    return None


def unified_capacity(hw: HardwareInfo) -> int:
    """ユニファイド時の共有容量。GPU と CPU が同じ物理メモリを指すため、二重に足さず小さい方（同一値）を使う。"""
    if not hw.unified:
        raise ValueError("do not use unified_capacity on a non-unified device")
    return min(hw.gpu_total_bytes, hw.host_ram_bytes)


def load_hardware_json(path: Path) -> HardwareInfo:
    """テスト・手動検査用に、保存した容量 JSON を読む（実機問い合わせはしない）。"""
    import json

    try:
        data: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BlockError(f"cannot read hardware JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise BlockError("hardware JSON must be an object")
    try:
        return HardwareInfo(**data)
    except (TypeError, ValueError) as exc:
        raise BlockError(f"invalid hardware JSON: {exc}") from exc


def target_hardware(target: str) -> HardwareInfo:
    """設計対象の容量だけを作る。実機照会・NVMe容量の仮定をしない。"""
    if target == "nvidia-32gb-8gb":
        # 2026-12-04 ユーザー決定で復活（動かす構成: 8GB VRAM＋32GB RAM・12GB＋24GB・32GB unified。速さは 4060 8GB でも測る）。
        # 2026-12-07 ユーザー決定（方向）: Mac 以外は RAM 32GB＋VRAM 12GB に絞る。この target と nvidia-24gb-12gb は対象外（理論値は参考）。
        # 2026-11-28 の退役（NVIDIA の最低 12GB）はこの決定で取り消し。VRAM は RTX 4060 の公称 8GiB（実機の nvidia-smi 値は未測定）。
        return HardwareInfo(8 * 2**30, 8 * 2**30, 32_000_000_000, 0, False,
                            "design target NVIDIA RAM 32GB / VRAM 8GiB (RTX 4060 8GB; VRAM not measured; no hardware detected)",
                            nvme_capacity_known=False)
    if target == "nvidia-24gb-12gb":
        # 12GB 構成（E-H8、親の決定 2026-11-19）。VRAM は 3060 の実測（nvidia-smi 12288 MiB = 12 GiB）。RAM は推奨 32GB・最低 24GB。
        return HardwareInfo(12 * 2**30, 12 * 2**30, 24_000_000_000, 0, False,
                            "design target NVIDIA RAM 24GB / VRAM 12GiB (RTX 3060 12288 MiB measured; no hardware detected)", nvme_capacity_known=False)
    if target == "nvidia-32gb-12gb":
        return HardwareInfo(12 * 2**30, 12 * 2**30, 32_000_000_000, 0, False,
                            "design target NVIDIA RAM 32GB / VRAM 12GiB (RTX 3060 12288 MiB measured; no hardware detected)", nvme_capacity_known=False)
    if target == "nvidia-12gb-5070":
        # E-H15-4 判断 2（2026-11-28）: 5070 を許す。VRAM は実カードの小さい方（12,227MiB = 11.94GiB）。RAM は 3060 と同じ設計値（未確定）。
        return HardwareInfo(12227 * 2**20, 12227 * 2**20, 32_000_000_000, 0, False,
                            "design target NVIDIA RAM 32GB / VRAM 12,227MiB (RTX 5070 nominal; no hardware detected; RAM not measured)",
                            nvme_capacity_known=False)
    if target == "apple-32gb":
        # M6 32GiB の実機の値（2026-11-12 担当者の mx.device_info: memory_size 34,359,738,368・recommended 26,800,603,136、
        # wired_limit_mb 0）。搭載量は GiB で数える（旧値 32e9 bytes は保守的すぎ、実機と合わない）。
        return HardwareInfo(34_359_738_368, 34_359_738_368, 34_359_738_368, 0, True,
                            "design target Apple unified 32GiB (values measured on M6; no hardware detected)",
                            metal_working_set_bytes=26_800_603_136, nvme_capacity_known=False)
    if target == "apple-36gb":
        return HardwareInfo(36_000_000_000, 36_000_000_000, 36_000_000_000, 0, True,
                            "design target Apple unified 36GB (M6 36GB; no hardware detected)", metal_working_set_bytes=27_000_000_000,
                            nvme_capacity_known=False)
    raise BlockError(f"unknown design target: {target}")


def _iogpu_wired_limit_mb() -> int:
    """macOS の `sysctl iogpu.wired_limit_mb`（0 は既定＝未設定）。読めなければ BLOCK（黙って 0 にしない）。"""
    import subprocess

    done = subprocess.run(["sysctl", "-n", "iogpu.wired_limit_mb"], capture_output=True, text=True, check=False)
    if done.returncode != 0 or not done.stdout.strip().isdigit():
        raise BlockError(f"cannot read sysctl iogpu.wired_limit_mb: {done.stderr.strip() or done.stdout.strip()}")
    return int(done.stdout.strip())


def _detect_mlx(nvme_dir: str | None) -> HardwareInfo:
    """Apple unified の実機容量。Metal の上限は wired limit（設定時）か recommended working set（既定）。"""
    try:
        import mlx.core as mx  # type: ignore[import-not-found, unused-ignore]  # mlx extra でのみ入る
    except ImportError as exc:
        raise BlockError("mlx is not installed, so Metal capacity cannot be determined (uv sync --extra mlx)") from exc
    info = mx.device_info()
    memory = int(info["memory_size"])
    recommended = int(info["max_recommended_working_set_size"])
    wired_mb = _iogpu_wired_limit_mb()
    metal = wired_mb * 2**20 if wired_mb > 0 else recommended
    nvme_free = shutil.disk_usage(nvme_dir).free if nvme_dir else 0
    if nvme_dir and not Path(nvme_dir).is_dir():
        raise BlockError(f"nvme_dir does not exist: {nvme_dir}")
    name = f"{info.get('device_name', 'Apple')} (recommended={recommended}, wired_limit_mb={wired_mb})"
    available = _host_available_bytes()
    return HardwareInfo(gpu_total_bytes=memory, gpu_free_bytes=memory, host_ram_bytes=memory, nvme_free_bytes=int(nvme_free),
                        unified=True, device_name=name, metal_working_set_bytes=metal, nvme_capacity_known=bool(nvme_dir),
                        host_available_bytes=None if available is None else min(available, memory))


def cuda_device_index(device: str | None) -> int:
    """Parse a CUDA device string like `'cuda:1'` into its integer GPU index (default `0`)."""
    if not device or device == "cuda":
        return 0
    if device.startswith("cuda:"):
        tail = device.split(":", 1)[1]
        if tail.isdigit():
            return int(tail)
    return 0


def detect_hardware(*, nvme_dir: str | None = None, backend: str = "cuda", device_index: int = 0) -> HardwareInfo:
    """明示されたbackendだけを照会する（cuda は torch、mlx は mlx.core と sysctl）。他へ fallback しない。"""
    if backend == "mlx":
        return _detect_mlx(nvme_dir)
    if backend != "cuda":
        raise BlockError(f"backend={backend} hardware detection is not implemented. Use --target or --hardware-json")
    if nvme_dir and not Path(nvme_dir).is_dir():
        raise BlockError(f"nvme_dir does not exist: {nvme_dir}")
    try:
        import torch  # type: ignore[import-not-found, unused-ignore]  # GPU extra でのみ入る（core 依存にしない）
    except ImportError as exc:
        raise BlockError("torch is not installed, so GPU capacity cannot be determined (use --hardware-json in CPU environments)") from exc
    if not torch.cuda.is_available():
        raise BlockError("no CUDA device")
    count = int(torch.cuda.device_count())
    if device_index < 0 or device_index >= count:
        raise BlockError(f"BLOCK CUDA device cuda:{device_index} does not exist (detected {count} device(s))")
    props = torch.cuda.get_device_properties(device_index)
    free, total = torch.cuda.mem_get_info(device_index)
    unified = bool(getattr(props, "is_integrated", False))
    host_ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    nvme_free = shutil.disk_usage(nvme_dir).free if nvme_dir else 0
    if nvme_dir and not Path(nvme_dir).is_dir():
        raise BlockError(f"nvme_dir does not exist: {nvme_dir}")
    available = _host_available_bytes()
    return HardwareInfo(gpu_total_bytes=int(total), gpu_free_bytes=int(free), host_ram_bytes=int(host_ram),
                        nvme_free_bytes=int(nvme_free), unified=unified, device_name=str(props.name),
                        nvme_capacity_known=bool(nvme_dir),
                        host_available_bytes=None if available is None else min(available, int(host_ram)))
