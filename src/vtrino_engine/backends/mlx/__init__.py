"""MLX backend（Apple Silicon・Metal）。mlx を読むのは計算の時だけ（パッケージ import では読まない）。

- `MLXBackend`（backend.py）: Backend protocol の全操作。Metal GPU でない時は生成時に BLOCK する。
- `quant`（quant.py）: NVFP4・E4M3・E2M1 の部品（参照と同じ式、mlx.core だけに依存）。
- `MLXState`（state.py）: 単一 sequence の状態と checkpoint。
"""

from __future__ import annotations

from typing import Any

__all__ = ["MLXBackend"]


def __getattr__(name: str) -> Any:
    """公開名は要求された時だけ import する（mlx を読むのは backend を使う時）。"""
    if name == "MLXBackend":
        from vtrino_engine.backends.mlx.backend import MLXBackend

        return MLXBackend
    raise AttributeError(name)
