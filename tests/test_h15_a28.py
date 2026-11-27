"""固定A28を再生成せず現在のEngineで再生する。GPU/学習実装は呼ばない。"""
from __future__ import annotations

import os
from pathlib import Path

import pytest


@pytest.mark.parametrize("index", [0, 1], ids=["full-5500", "roomy"])
def test_fixed_a28_engine_adapter(index: int) -> None:
    """全routing値・load/touch順・採用0..8・最終LRUを固定fixtureと比較する。"""
    from tests.h15_a28_adapter import replay

    root = Path(os.environ.get("VTRINO_A28_SOURCE", str(Path(__file__).resolve().parents[2] / "Vtrino-V1-Flash")))
    if not root.is_dir():
        pytest.skip("fixed sibling fixture absent; set VTRINO_A28_SOURCE (no download/regeneration)")
    got, expected = replay(root, index)
    assert got == expected
    assert {(f["tokens"], f["accepted"]) for f in got["forwards"] if f["phase"] == "verify"} == {(8, n) for n in range(9)}
    assert got["policy"] == {"threshold": .01, "token_cap": 96, "layer_cap": 2, "prefill_cap": 8, "selection": "refill"}
