"""prompt_logits（実重み parity の材料）の検査。toy 配布物（48 層×512 expert）と CPU 参照で行う。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tests.test_reference_loader import _write_distribution
from vtrino_engine.engine import Engine, EngineConfig, toy_geometry
from vtrino_engine.tools.prompt_logits import main, prompt_logits


@pytest.fixture(scope="module")
def dist(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    root = tmp_path_factory.mktemp("dist")
    _, sha = _write_distribution(root, toy_geometry())
    return root, sha


def test_kept_rows_equal_a_single_full_prefill(dist: tuple[Path, str]) -> None:
    """chunk に分けて取り出した行は、1 回の prefill の同じ位置の行と一致する（chunk 境界で状態を引き継ぐ）。"""
    root, sha = dist
    eng = Engine.from_distribution(root, manifest_sha256=sha, config=EngineConfig(speculative=None))
    tokens = tuple(range(3, 3 + 12))
    keep = (0, 5, 6, 11)
    chunked = prompt_logits(eng, tokens, keep, "xhigh", chunk=4)
    whole = prompt_logits(eng, tokens, keep, "xhigh", chunk=64)
    assert chunked["positions"].tolist() == list(keep)
    assert chunked["pool_sha256"] == whole["pool_sha256"]
    np.testing.assert_allclose(chunked["logits"], whole["logits"], atol=1e-2, rtol=1e-2)


def test_cli_writes_npz_and_summary_and_blocks_reuse(dist: tuple[Path, str], tmp_path: Path) -> None:
    root, sha = dist
    req = tmp_path / "req.json"
    req.write_text(json.dumps([{"id": "r1", "prompt_token_ids": [5, 6, 7, 8], "keep_positions": [1, 3], "effort": "xhigh"}]))
    out = tmp_path / "out"
    assert main(["--root", str(root), "--manifest-sha256", sha, "--backend", "reference", "--requests", str(req),
                 "--out", str(out)]) == 0
    data = np.load(out / "r1.npz")
    assert data["positions"].tolist() == [1, 3] and data["logits"].dtype == np.float32
    assert data["prefill_pool"].shape == (48, 512)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["requests"][0]["kept"] == 2 and len(summary["requests"][0]["pool_sha256"]) == 64
    assert main(["--root", str(root), "--manifest-sha256", sha, "--backend", "reference", "--requests", str(req),
                 "--out", str(out)]) == 2  # 既存 dir は上書きしない


@pytest.mark.parametrize("bad", [
    {"id": "../x", "prompt_token_ids": [1], "keep_positions": [0]},
    {"id": "r", "prompt_token_ids": [], "keep_positions": [0]},
    {"id": "r", "prompt_token_ids": [1, 2], "keep_positions": [2]},
    {"id": "r", "prompt_token_ids": [1, 2], "keep_positions": [0, 0]},
])
def test_cli_blocks_malformed_requests(dist: tuple[Path, str], tmp_path: Path, bad: dict[str, object]) -> None:
    root, sha = dist
    req = tmp_path / "req.json"
    req.write_text(json.dumps([bad]))
    assert main(["--root", str(root), "--manifest-sha256", sha, "--backend", "reference", "--requests", str(req),
                 "--out", str(tmp_path / "o")]) == 2
