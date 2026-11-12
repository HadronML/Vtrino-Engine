"""配布物の期待集合を入力indexとは独立に導出する。"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import pytest

from vtrino_engine.dist.contract import (
    TensorSpec,
    _fused_groups,
    check_fused_groups,
    ngram_geometry,
    output_specs,
    recovery_specs,
    require_runtime,
    routed_specs,
    source_specs,
)
from vtrino_engine.errors import BlockError


def toy_config() -> dict:
    """全attention・小さいexpert数とPLEの決定的configを返す。"""
    return {"model_type": "qwen4_exp", "architectures": ["Qwen4ExpForCausalLM"],
            "text_config": {"hidden_size": 128, "num_hidden_layers": 2, "layer_types": ["full_attention"] * 2,
                            "vocab_size": 32, "num_experts": 2, "num_experts_per_tok": 1,
                            "moe_intermediate_size": 128, "shared_expert_intermediate_size": 128,
                            "hc_count": 2, "hc_lowrank": 4, "num_attention_heads": 2, "num_key_value_heads": 1,
                            "head_dim": 64, "indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 16,
                            "linear_num_key_heads": 1, "linear_key_head_dim": 16, "linear_num_value_heads": 2,
                            "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4,
                            "ple_layer_ids": [2], "ple_embed_dim": 16, "ngram_size": 2, "heads_per_ngram": 2,
                            "ngram_vocab_size_base": 5, "make_ngram_vocab_size_divisible_by": 4,
                            "split_ngram_parts": 2, "ple_conv_kernel_size": 4,
                            "attention_bias": False, "output_gate_type": "sigmoid", "mlp_only_layers": [],
                            "decoder_sparse_step": 1, "tie_word_embeddings": False}}


def test_independent_contract() -> None:
    """名前・量子化shape・行数はconfigだけから決める。"""
    config = toy_config()
    weight, rows, width, parts = ngram_geometry(config)
    assert (rows, width, parts) == (12, 8, 2)
    assert weight == "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight"
    routed = routed_specs(config)
    assert len(routed) == 2 * 2 * 3 * 3
    assert routed["model.language_model.layers.0.mlp.experts.0.gate_proj.weight"].shape == (128, 64)
    src, rec, out = source_specs(config), recovery_specs(config), output_specs(config)
    assert weight not in src and weight in out
    assert not any(".ngram" in n for n in rec)
    assert all(n in out for n in routed)
    scale = "model.language_model.layers.0.self_attn.q_proj.weight_scale"
    assert out[scale].dtype == "F32" and out[scale].shape == (2, 1, 1, 1)
    require_runtime(config)


def test_gdn_qkv_fp8_with_dense_variant_resolves_fusion() -> None:
    """最終形式（QKV FP8・in_proj_z FP8 の変種）では融合 group の dtype が揃い、runtime 検査を通る。"""
    from vtrino_engine.dist.contract import DENSE_FP8_COMPONENTS

    config = gdn_config()
    require_runtime(config, DENSE_FP8_COMPONENTS)
    out = output_specs(config, DENSE_FP8_COMPONENTS)
    qkv = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
    z = "model.language_model.layers.0.linear_attn.in_proj_z.weight"
    assert out[qkv].dtype == "F8_E4M3" and out[z].dtype == "F8_E4M3"
    assert recovery_specs(config, DENSE_FP8_COMPONENTS)[qkv].dtype == "F8_E4M3"


def test_gdn_qkv_fp8_without_variant_blocks_fusion_mix() -> None:
    """変種を外して in_proj_z だけ BF16 に残すと、融合 group の dtype 混在として BLOCK する。"""
    config = gdn_config()
    with pytest.raises(BlockError, match="mixed dtypes"):
        require_runtime(config, ())


def test_fused_dtype_mix_blocks() -> None:
    """融合 shard の一方だけ FP8 のまま残す出力は、標準vLLMの単一 parameter として拒否する。"""
    config = gdn_config()
    qkv = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
    good = {n: TensorSpec("BF16", (4, 4)) for g in _fused_groups(config) for n in g}
    check_fused_groups(good, config)
    broken = {**good, qkv: TensorSpec("F8_E4M3", (4, 4))}
    with pytest.raises(BlockError, match="mixed dtypes"):
        check_fused_groups(broken, config)



def gdn_config() -> dict:
    """1層目を GDN、128整列の寸法を持つ toy config（融合規則だけを検査する）。"""
    config = toy_config()
    config["text_config"]["layer_types"][0] = "linear_attention"
    config["text_config"]["hidden_size"] = 256
    config["text_config"]["linear_num_key_heads"] = 2
    config["text_config"]["linear_key_head_dim"] = 64
    config["text_config"]["linear_num_value_heads"] = 2
    config["text_config"]["linear_value_head_dim"] = 64
    return config



@pytest.mark.parametrize("key,value", [("attention_bias", True), ("decoder_sparse_step", 2),
                                        ("mlp_only_layers", [0]), ("split_ngram_parts", True),
                                        ("layer_types", ["full_attention"]), ("ple_layer_ids", [0])])
def test_unknown_geometry_blocks(key: str, value: object) -> None:
    """非対応構造やboolを寸法として通さない。"""
    config = copy.deepcopy(toy_config())
    config["text_config"][key] = value
    with pytest.raises(BlockError):
        output_specs(config)


def test_real_metadata_opt_in() -> None:
    """任意の実metadataがある環境だけで全148655 tensorを照合する。重みは読まない。"""
    root = os.environ.get("VTRINO_DIST_METADATA_ROOT")
    if root is None:
        pytest.skip("実metadataのopt-in path未指定")
    path = Path(root)
    config = json.loads((path / "config.json").read_text())
    metadata = json.loads((path / "tensor-headers.json").read_text())
    expected = source_specs(config)
    actual = {n:v for n,v in metadata.items() if n.startswith("model.language_model.") or n == "lm_head.weight"}
    assert len(expected) == len(actual) == 148655
    assert set(expected) == set(actual)
    assert all((s.dtype, s.shape, s.size) == (actual[n]["dtype"], tuple(actual[n]["shape"]), actual[n]["bytes"]) for n,s in expected.items())
    assert sum(s.size for s in recovery_specs(config).values()) == 7532457464
    assert ngram_geometry(config)[1:] == (320001536, 160, 128)
    # 最終形式（QKV FP8・dense 変種3成分）は融合 dtype が揃い runtime 検査を通る。
    from vtrino_engine.dist.contract import DENSE_FP8_COMPONENTS
    require_runtime(config, DENSE_FP8_COMPONENTS)
    out = output_specs(config, DENSE_FP8_COMPONENTS)
    assert out["model.language_model.layers.0.linear_attn.in_proj_qkv.weight"].dtype == "F8_E4M3"
