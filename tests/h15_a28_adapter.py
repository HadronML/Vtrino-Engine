"""学習repoの固定fixtureと既存入力driverを読むだけのadapter。fixtureは書かない。"""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

from vtrino_engine.errors import BlockError

FIXTURE_SHA256 = "05d3be7de9598f26a970a407126f80f89ef1c7506d757a4e75e802557c13fb45"
ENGINE_COMMIT = "5c3563737ccd005746692923c9469c2a9f070613"


def replay(root: Path, index: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """生成時のrun_variant（純粋なCPU手順）だけ再利用し、現在import中のEngineで再生する。"""
    payload = (root / "tests/fixtures/a28/engine_block.json.gz").read_bytes()
    if hashlib.sha256(payload).hexdigest() != FIXTURE_SHA256:
        raise BlockError("BLOCK fixed A28 fixture SHA mismatch")
    fixture = json.loads(gzip.decompress(payload))
    if fixture["schema"] != "a22b-engine-block-fixture-v1" or fixture["source"]["engine_commit"] != ENGINE_COMMIT:
        raise BlockError("BLOCK A28 fixture schema/source mismatch")
    for name, sha in fixture["source"]["generator"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != sha:
            raise BlockError("BLOCK A28 input driver SHA mismatch")
    name = "h15_fixed_a28_driver"
    spec = importlib.util.spec_from_file_location(name, root / "scripts/a22b_engine_block_fixture.py")
    if spec is None or spec.loader is None:
        raise BlockError("BLOCK A28 driver unavailable")
    driver = importlib.util.module_from_spec(spec)
    # main（archive/fixture書込み）は呼ばない。学習側からは決定的な入力関数だけimportする。
    old_path = list(sys.path)
    try:
        sys.path.insert(0, str(root / "src"))
        spec.loader.exec_module(driver)
        expected: dict[str, Any] = fixture["variants"][index]
        variant = {k: expected[k] for k in ("name", "seed", "capacity", "pool_size", "policy", "utilities", "prefill", "blocks")}
        if "layer_thresholds" not in variant["policy"]:
            variant["policy"] = {**variant["policy"], "layer_thresholds": None}
        got: dict[str, Any] = driver.run_variant(variant, driver._a22())
        if "layer_thresholds" not in expected["policy"]:
            got["policy"] = {k: v for k, v in got["policy"].items() if k != "layer_thresholds"}
    finally:
        sys.path[:] = old_path
    return got, expected
