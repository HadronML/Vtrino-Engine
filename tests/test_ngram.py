"""PLE の配置・連続行形式・先読み・hash 正本を CPU だけで検査する。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from vtrino_engine.errors import BlockError
from vtrino_engine.ngram import MmapTable

KEY = "model.layers.2.ple.ple_embedding.ngram_embedding.weight"


def make_table(root: Path, rows: int = 128, width: int = 4) -> tuple[Path, torch.Tensor]:
    """決定的な有限 FP8 表と配布用 manifest を作る。"""
    weight = (torch.arange(rows * width).reshape(rows, width) % 31 - 15).to(torch.float8_e4m3fn)
    path = root / "ngram.safetensors"
    save_file({KEY: weight, KEY.removesuffix("weight") + "weight_scale": torch.tensor([0.125])}, str(path))
    manifest = root / "ngram-manifest.json"
    manifest.write_text(json.dumps({"schema_version": 1, "file": path.name,
                                   "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                   "weight_key": KEY, "rows": rows, "width": width}), encoding="utf-8")
    return manifest, weight


def test_mmap_lookup_raw_bytes_cache_and_prefetch(tmp_path: Path) -> None:
    """重複・順不同・先読みでも同じ FP8 バイトを返し、LRU 上限を守る。"""
    manifest, weight = make_table(tmp_path)
    with MmapTable(manifest, cache_bytes=8, max_lookup_rows=64) as table:
        ids = np.array([[4, 1, 4], [127, 0, 2]], dtype=np.int64)
        result = table.prefetch(ids).result()
        expected = weight.view(torch.uint8)[torch.from_numpy(ids)].numpy()
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(table.lookup(ids), expected)
        assert result.dtype == np.uint8
        assert table.cache_used_bytes <= 8
        assert table.scale == 0.125
        assert table.read_runs < ids.size * 2
        for bad in (np.array([-1]), np.array([128]), np.array([True]), np.array([1.0]), np.zeros(65, dtype=np.int64)):
            with pytest.raises(BlockError):
                table.lookup(bad)
        np.testing.assert_array_equal(table.lookup(np.array([], dtype=np.int64)), np.empty((0, 4), dtype=np.uint8))
    with pytest.raises(BlockError, match="close"):
        table.lookup(np.array([0]))


def test_manifest_sha_and_file_validation(tmp_path: Path) -> None:
    """SHA・shape・path・schema・dtype の不整合は BLOCK。"""
    manifest, _ = make_table(tmp_path)
    original = json.loads(manifest.read_text())
    for change in ({"sha256": "0" * 64}, {"rows": 129}, {"file": "../ngram.safetensors"},
                   {"schema_version": 2}, {"extra": 1}, {"width": True}):
        manifest.write_text(json.dumps(original | change))
        with pytest.raises(BlockError):
            MmapTable(manifest, cache_bytes=0, max_lookup_rows=8)
    manifest.write_text(json.dumps(original))
    table_file = tmp_path / original["file"]
    table_file.write_bytes(table_file.read_bytes()[:-1])
    with pytest.raises(BlockError):
        MmapTable(manifest, cache_bytes=0, max_lookup_rows=8)


def test_no_silent_dtype_conversion(tmp_path: Path) -> None:
    """配布形式は FP8 の一形式のみで BF16 を暗黙量子化しない。"""
    manifest, _ = make_table(tmp_path)
    path = tmp_path / "ngram.safetensors"
    save_file({KEY: torch.ones(128, 4), KEY.removesuffix("weight") + "weight_scale": torch.tensor([1.0])}, str(path))
    data = json.loads(manifest.read_text())
    data["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(data))
    with pytest.raises(BlockError, match="FP8"):
        MmapTable(manifest, cache_bytes=0, max_lookup_rows=8)
