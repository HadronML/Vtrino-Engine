"""device 汎用の torch backend（GPU backend 第1版）の部品。

- `TorchDeviceBackend`（backend.py）: `ReferenceBackend` を指定 device で使う。
- `parse_device`（device.py）: `cpu` / `cuda:N` の解析。CUDA が無ければ BLOCK。
- `HybridPolicy` / `select_route`（hybrid.py）: token 数による経路選択。
- `cpu_routed_moe` 等（cpu_route.py）: 常駐 pool から `NativeMoE` を呼ぶ CPU 経路の接続。

torch は計算の時に読み、パッケージ import では読まない（core の境界を保つ）。
"""

from __future__ import annotations

from typing import Any

__all__ = ["TorchDeviceBackend", "parse_device"]


def __getattr__(name: str) -> Any:
    """公開名は要求された時だけ import する（torch を読むのは backend を使う時）。"""
    if name == "TorchDeviceBackend":
        from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend

        return TorchDeviceBackend
    if name == "parse_device":
        from vtrino_engine.backends.torch_device.device import parse_device

        return parse_device
    raise AttributeError(name)
