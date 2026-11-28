"""E-H15-4 段 2d: N-gram の源 shard（index の weight_map から必要分だけ）の pin 作成（CPU・toy index）。

- 必要な tensor は `dist.contract.source_specs` の N-gram（`ngram_embedding.shard_{i}.weight` の parts 個）と、
  `ngram_heads_offsets`・`ngram_heads_vocab_sizes`、`weight_scale`（N-gram の scale）。
- index の weight_map から、それらの tensor が入る shard file の集合を作る。shard の全 file を取るのではなく、
  必要 tensor を含む file だけを pin に入れる（判断 5）。
- index に必要 tensor が無い・shard の所在が曖昧なら BLOCK（推測しない）。
"""
from __future__ import annotations

import pytest

from vtrino_engine.errors import BlockError


def _index(weight_map: dict[str, str]) -> dict[str, object]:
    return {"metadata": {"total_size": 0}, "weight_map": weight_map}


def test_selects_only_the_shards_that_hold_the_ngram_tensors() -> None:
    """N-gram の必要 tensor を含む shard だけを選ぶ（他の shard は落とす）。"""
    from vtrino_engine.dist.source_pins import ngram_shards

    prefix = "model.language_model.layers.3.ple.ple_embedding.ngram_embedding."
    wm = {
        prefix + "shard_0.weight": "model-00005.safetensors",
        prefix + "shard_1.weight": "model-00006.safetensors",
        prefix + "weight_scale": "model-00006.safetensors",
        prefix + "ngram_heads_offsets": "model-00006.safetensors",
        prefix + "ngram_heads_vocab_sizes": "model-00006.safetensors",
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight": "model-00001.safetensors",
        "model.language_model.embed_tokens.weight": "model-00002.safetensors",
    }
    needed = {
        prefix + "shard_0.weight", prefix + "shard_1.weight", prefix + "weight_scale",
        prefix + "ngram_heads_offsets", prefix + "ngram_heads_vocab_sizes",
    }
    got = ngram_shards(_index(wm), needed=needed)
    assert got == ("model-00005.safetensors", "model-00006.safetensors")


def test_missing_needed_tensor_blocks() -> None:
    """必要な tensor が index に無ければ BLOCK（推測しない）。"""
    from vtrino_engine.dist.source_pins import ngram_shards

    with pytest.raises(BlockError, match="missing"):
        ngram_shards(_index({}), needed={"x.weight"})


def test_index_must_be_a_weight_map() -> None:
    """index は weight_map を持つ object。無ければ BLOCK。"""
    from vtrino_engine.dist.source_pins import ngram_shards

    with pytest.raises(BlockError, match="weight_map"):
        ngram_shards({"metadata": {}}, needed=set())
