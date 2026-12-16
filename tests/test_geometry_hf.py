"""配布 config.json（qwen4_exp）から実行器の Geometry を作る対応の検査（CPU・torch 不要）。"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from vtrino_engine.backends.base import Geometry, geometry_from_hf, hf_config, hf_text_config

_REAL_ENV = os.environ.get("VTRINO_REAL_CONFIG")
REAL = Path(_REAL_ENV) if _REAL_ENV else None


def test_roundtrip_of_toy_geometry() -> None:
    """Geometry → HF config → Geometry が元に戻る（loader の検査で使う toy 配布の config を作る経路）。"""
    from vtrino_engine.engine import toy_geometry

    for g in (Geometry.toy(), toy_geometry()):
        assert geometry_from_hf(hf_config(g)) == g


@pytest.mark.skipif(REAL is None or not REAL.is_file(), reason="実 config（VTRINO_REAL_CONFIG）が未指定または無い")
def test_real_config_matches_default_geometry() -> None:
    """実 Vtrino-V1-Flash の config.json は既定 Geometry（実寸法）と一致する。"""
    assert REAL is not None
    config = json.loads(REAL.read_text(encoding="utf-8"))
    assert geometry_from_hf(config) == Geometry()


@pytest.mark.parametrize("change", [
    {"hc_count": 2}, {"num_experts_per_tok": 8}, {"full_attention_interval": 2}, {"indexer_compress_ratio": 3},
    {"mlp_only_layers": [0]}, {"attention_bias": True}, {"output_gate_type": "none"},
])
def test_unsupported_config_is_blocked(change: dict[str, Any]) -> None:
    """実行器が対応しない構造は、近い値へ丸めず BLOCK する。"""
    from vtrino_engine.errors import BlockError

    config = hf_config(Geometry.toy())
    config["text_config"] = {**hf_text_config(Geometry.toy()), **change}
    with pytest.raises((BlockError, ValueError)):
        geometry_from_hf(config)
