"""MLX の動的 cache の engine 配線（CPU で確かめる部分）。Metal が要る検査は metal_only で skip する。

- 動的 cache を実装していない MLX backend は、重みを読む前に明示 BLOCK する（黙って固定へ落とさない）。
- MLX backend は動的 cache の routing 関数（numpy 版）を持つ。
- 未確認（配線は未実装）: `from_distribution` で MLX の動的置き場（`MLXDynamicStore`）を使い、RAM の bytes 置き場を作らないこと。
  これは `load_distribution(dynamic=True)` の配線の変更を要するため、ここでは検査せず境界として残す。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from vtrino_engine.backends.base import Capabilities
from vtrino_engine.backends.reference.ops import ReferenceBackend
from vtrino_engine.engine import Engine, EngineConfig
from vtrino_engine.errors import BlockError

mx = pytest.importorskip("mlx.core")
_METAL = mx.default_device().type == mx.DeviceType.gpu
metal_only = pytest.mark.skipif(not _METAL, reason="MLX の既定 device が Metal GPU でない")


def test_unimplemented_mlx_dynamic_is_still_blocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """dynamic_route_fn を持たない MLX backend は、重みを読む前に明示 BLOCK する（黙って固定へ落とさない）。"""
    backend = ReferenceBackend()
    monkeypatch.setattr(backend, "capabilities", lambda: Capabilities("mlx", (), "bf16", 262144))
    with pytest.raises(BlockError, match="dynamic.*MLX"):
        Engine.from_distribution(tmp_path, manifest_sha256="0" * 64, config=EngineConfig(speculative=None), backend=backend)


@metal_only
def test_mlx_backend_declares_the_dynamic_route_function() -> None:
    """MLX backend は動的 cache の routing 関数（numpy 版）を持つ。返る関数は呼べる。"""
    from vtrino_engine.backends.mlx.backend import MLXBackend

    fn = MLXBackend().dynamic_route_fn()
    assert callable(fn)
