"""PLE の配置・連続行形式・先読み・hash 正本を CPU だけで検査する。"""
from __future__ import annotations

import hashlib
import json
import runpy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from vtrino_vllm.config import VtrinoSettings, require_supported
from vtrino_vllm.errors import BlockError
from vtrino_vllm.ngram import MmapTable, engram_options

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


@pytest.mark.parametrize("placement", ["gpu", "cpu", "nvme"])
def test_supported_and_engram_bridge(placement: str) -> None:
    """3配置を許可し、既存2配置は正しい標準設定へ写す。"""
    settings = VtrinoSettings.model_validate({"ngram": placement, "nvme_dir": "/unused", "kv_mode": "bf16"})
    require_supported(settings)
    assert engram_options(settings) == {"cpu_offload": placement == "cpu", "embedding_across_dp": False,
                                       "dp_shared_memory": False, "use_thp": False}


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


def test_hash_matches_vllm_cpu_reference(tmp_path: Path) -> None:
    """実 vLLM の CPU hash を AST から取り出し、分割・EOS・複数 request を検査する。"""
    from vtrino_vllm.ngram import reference_ngram_ids

    # 正本の CPU 式をそのまま実行する小規模 fixture（GPU/import の依存を取り除く）。
    source = Path(__file__).parent / "fixtures/ngram/vllm_hash.py"
    scope: dict[str, Any] = runpy.run_path(str(source))
    reference = scope["HashReference"]()
    reference.ngram_size = 3
    reference.heads_per_ngram = 2
    reference.eos_token_id = 0
    reference.layer_multipliers = torch.tensor([11, 23, 37], dtype=torch.int64)
    reference.ngram_heads_vocab_sizes = torch.tensor([17, 19, 23, 29], dtype=torch.int64)
    reference.ngram_heads_offsets = torch.tensor([0, 17, 36, 59], dtype=torch.int64)
    tokens = torch.tensor([7, 0, 4, 8, 1, 3, 9])
    starts = torch.tensor([0, 4, 7, 7])
    context = torch.tensor([[5, 6], [0, 2], [0, 0]])
    expected = reference.compute_ngram_ids(tokens, starts, context)
    actual = reference_ngram_ids(tokens, starts, context, reference.layer_multipliers,
                                 reference.ngram_heads_vocab_sizes, reference.ngram_heads_offsets, 0, 2)
    assert torch.equal(actual, expected)
    manifest, weight = make_table(tmp_path)
    with MmapTable(manifest, cache_bytes=0, max_lookup_rows=64) as table:
        raw = table.lookup(actual.numpy())
        assert torch.equal(torch.from_numpy(raw), weight.view(torch.uint8)[expected])
        # GPU/CPU の標準 gather と同じ storage bytes、同じ復元順序。
        restored = torch.from_numpy(raw).view(torch.float8_e4m3fn).to(torch.bfloat16) * torch.tensor(0.125).to(torch.bfloat16)
        native = weight.view(torch.uint8)[expected].view(torch.float8_e4m3fn).to(torch.bfloat16) * torch.tensor(0.125).to(torch.bfloat16)
        assert torch.equal(restored, native)
