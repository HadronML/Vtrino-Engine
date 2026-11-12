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
                raise ValueError(f"{name} は0以上の整数が必要")
        if type(self.unified) is not bool or type(self.nvme_capacity_known) is not bool:
            raise ValueError("unified / nvme_capacity_known は bool が必要")
        for name in ("host_available_bytes", "metal_working_set_bytes"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{name} は0以上の整数かNoneが必要")
        if self.host_available_bytes is not None and self.host_available_bytes > self.host_ram_bytes:
            raise ValueError("host_available_bytes は host_ram_bytes 以下が必要")
        if self.gpu_free_bytes > self.gpu_total_bytes:
            raise ValueError("gpu_free_bytes は gpu_total_bytes 以下が必要")


def is_unified(hw: HardwareInfo) -> bool:
    """ユニファイドメモリかどうか。"""
    return hw.unified


def unified_capacity(hw: HardwareInfo) -> int:
    """ユニファイド時の共有容量。GPU と CPU が同じ物理メモリを指すため、二重に足さず小さい方（同一値）を使う。"""
    if not hw.unified:
        raise ValueError("ユニファイドでない機器では unified_capacity を使わない")
    return min(hw.gpu_total_bytes, hw.host_ram_bytes)


def load_hardware_json(path: Path) -> HardwareInfo:
    """テスト・手動検査用に、保存した容量 JSON を読む（実機問い合わせはしない）。"""
    import json

    try:
        data: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BlockError(f"ハードウェア JSON を読めない: {exc}") from exc
    if not isinstance(data, dict):
        raise BlockError("ハードウェア JSON は object が必要")
    try:
        return HardwareInfo(**data)
    except (TypeError, ValueError) as exc:
        raise BlockError(f"ハードウェア JSON が不正: {exc}") from exc


def target_hardware(target: str) -> HardwareInfo:
    """設計対象の容量だけを作る。実機照会・NVMe容量の仮定をしない。"""
    if target == "nvidia-32gb-8gb":
        return HardwareInfo(8_000_000_000, 8_000_000_000, 32_000_000_000, 0, False,
                            "設計対象 NVIDIA RAM32GB/VRAM8GB（実機未検出）", nvme_capacity_known=False)
    if target == "apple-32gb":
        return HardwareInfo(32_000_000_000, 32_000_000_000, 32_000_000_000, 0, True,
                            "設計対象 Apple unified32GB（実機未検出）", metal_working_set_bytes=24_000_000_000,
                            nvme_capacity_known=False)
    if target == "apple-36gb":
        return HardwareInfo(36_000_000_000, 36_000_000_000, 36_000_000_000, 0, True,
                            "設計対象 Apple unified36GB（M6 36GB・実機未検出）", metal_working_set_bytes=27_000_000_000,
                            nvme_capacity_known=False)
    raise BlockError(f"未知の設計target: {target}")


def detect_hardware(*, nvme_dir: str | None = None, backend: str = "cuda") -> HardwareInfo:
    """明示されたbackendだけを照会する。MLX検出は未実装でありCUDAへfallbackしない。"""
    if backend != "cuda":
        raise BlockError(f"backend={backend} の実機検出は未実装。--target または --hardware-json を使う")
    if nvme_dir and not Path(nvme_dir).is_dir():
        raise BlockError(f"nvme_dir が存在しない: {nvme_dir}")
    try:
        import torch  # type: ignore[import-not-found, unused-ignore]  # GPU extra でのみ入る（core 依存にしない）
    except ImportError as exc:
        raise BlockError("torch が無いため GPU 容量を判定できない（CPU 環境では --hardware-json を使う）") from exc
    if not torch.cuda.is_available():
        raise BlockError("CUDA デバイスが無い")
    props = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info(0)
    unified = bool(getattr(props, "is_integrated", False))
    host_ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    nvme_free = shutil.disk_usage(nvme_dir).free if nvme_dir else 0
    if nvme_dir and not Path(nvme_dir).is_dir():
        raise BlockError(f"nvme_dir が存在しない: {nvme_dir}")
    return HardwareInfo(gpu_total_bytes=int(total), gpu_free_bytes=int(free), host_ram_bytes=int(host_ram),
                        nvme_free_bytes=int(nvme_free), unified=unified, device_name=str(props.name))
