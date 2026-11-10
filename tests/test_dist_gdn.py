"""GDN QKV の BF16 QDQ を build→verify の端から端で検査する（128整列の toy、1層GDN）。

既存 `materials()` は全 tensor を単一値で埋めるため、GDN QKV のビット一致は見られない。ここでは QKV の
FP8 code と block scale を正本と同じ決定的生成式（`test_dist_precision.golden_inputs`）で作り、
出力の BF16 payload が正本 `exact_bf16` の SHA（`GOLDEN_BF16_SHA`）と一致することを確かめる。
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
from test_dist import materials
from test_dist_precision import golden_inputs

from vtrino_engine.dist import build, verify
from vtrino_engine.dist.contract import output_specs, recovery_specs, require_runtime
from vtrino_engine.dist.io import file_pin, read_tensors
from vtrino_engine.dist.precision import qdq_bf16_bits

QKV = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
QKV_SCALE = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight_scale_inv"
Z = "model.language_model.layers.0.linear_attn.in_proj_z.weight"
# toy の QKV（256x256）sub-block の正本 exact_bf16 出力 SHA。golden_inputs の左上 256x256 から作る。
QKV_SUBBLOCK_SHA = "160af8cb83f0d079955ace76b3bce161705e97d0444c43e83b8ee497ec236732"


def gdn_toy_config() -> dict[str, Any]:
    """1層目を GDN、QKV・out_proj の入出力幅を128整列にした最小 config。2層目は full attention。"""
    return {
        "model_type": "qwen4_exp", "architectures": ["Qwen4ExpForCausalLM"],
        "text_config": {
            "hidden_size": 256, "num_hidden_layers": 2, "layer_types": ["linear_attention", "full_attention"],
            "vocab_size": 32, "num_experts": 2, "num_experts_per_tok": 1,
            "moe_intermediate_size": 128, "shared_expert_intermediate_size": 128,
            "hc_count": 2, "hc_lowrank": 4, "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 64, "indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 16,
            "linear_num_key_heads": 1, "linear_key_head_dim": 64, "linear_num_value_heads": 2,
            "linear_value_head_dim": 64, "linear_conv_kernel_dim": 4,
            "ple_layer_ids": [2], "ple_embed_dim": 16, "ngram_size": 2, "heads_per_ngram": 2,
            "ngram_vocab_size_base": 5, "make_ngram_vocab_size_divisible_by": 4, "split_ngram_parts": 2,
            "ple_conv_kernel_size": 4, "attention_bias": False, "output_gate_type": "sigmoid",
            "mlp_only_layers": [], "decoder_sparse_step": 1, "tie_word_embeddings": False,
        },
    }


def _qkv_raw(config: dict[str, Any]) -> dict[str, bytes]:
    """GDN QKV の FP8 code と BF16 scale を、正本と同じ決定的生成の部分行列として作る。"""
    spec = recovery_specs(config)[QKV]
    rows, cols = spec.shape
    codes, scale_bits = golden_inputs()
    assert codes.shape[0] >= rows and codes.shape[1] >= cols, "toy の QKV が golden 入力より大きい"
    qcodes = np.ascontiguousarray(codes[:rows, :cols])
    bands, blocks = (rows + 127) // 128, (cols + 127) // 128
    qscale = np.ascontiguousarray(scale_bits[:bands, :blocks])
    assert qscale.shape == tuple(recovery_specs(config)[QKV_SCALE].shape)
    return {QKV: qcodes.tobytes(), QKV_SCALE: qscale.astype("<u2").tobytes()}


def test_contract_resolves_gdn_fusion() -> None:
    """GDN QKV を含む toy の出力は融合 dtype が揃い、runtime 検査を通る。"""
    config = gdn_toy_config()
    require_runtime(config)
    out = output_specs(config)
    assert out[QKV].dtype == "BF16" and out[Z].dtype == "BF16"
    assert QKV_SCALE.removesuffix("_inv") not in out


def test_build_verify_gdn_qkv_bf16_is_bit_exact(tmp_path: Path) -> None:
    """build→verify の出力 QKV（BF16）が正本 exact_bf16 の SHA とビット一致する。"""
    config = gdn_toy_config()
    plan, digest = materials(tmp_path / "inputs", config=config, recovery_raw=_qkv_raw(config))
    out = tmp_path / "dist"
    result = build(plan, expected_sha256=digest, output=out, buffer_bytes=7)
    assert result["origin"] == "toy"
    manifest_sha = file_pin(out / "vtrino-manifest.json")["sha256"]
    assert verify(out, manifest_sha256=manifest_sha)["origin"] == "toy"
    # 出力 layer-000 の QKV を実headerから読み、正本 SHA と照合する。
    rows = read_tensors(out / "non-routed/layer-000.safetensors")
    qkv = rows[QKV]
    assert qkv.spec.dtype == "BF16" and qkv.spec.shape == recovery_specs(config)[QKV].shape
    raw = b"".join(qkv.read(o, min(4096, qkv.spec.size - o)) for o in range(0, qkv.spec.size, 4096))
    # 全行列の golden（300x260）とは形状が違うため、正本 exact_bf16 で作った同じ sub-block の値と照合する。
    codes, scale_bits = golden_inputs()
    rows_n, cols_n = qkv.spec.shape
    direct = qdq_bf16_bits(np.ascontiguousarray(codes[:rows_n, :cols_n]),
                           np.ascontiguousarray(scale_bits[:(rows_n + 127) // 128, :(cols_n + 127) // 128]))
    assert raw == direct.astype("<u2").tobytes()
    assert hashlib.sha256(raw).hexdigest() == QKV_SUBBLOCK_SHA


def test_tampered_gdn_qkv_is_blocked(tmp_path: Path) -> None:
    """QKV の出力 payload を改変すると verify が BLOCK する（再 hash された manifest でも通さない）。"""
    from vtrino_engine.dist.io import json_bytes, read_json
    from vtrino_engine.errors import BlockError

    config = gdn_toy_config()
    plan, digest = materials(tmp_path / "inputs", config=config, recovery_raw=_qkv_raw(config))
    out = tmp_path / "dist"
    build(plan, expected_sha256=digest, output=out, buffer_bytes=7)
    target = out / "non-routed/layer-000.safetensors"
    data = bytearray(target.read_bytes())
    data[-1] ^= 0x01  # QKV の最後の byte を1 bit 変える
    target.write_bytes(bytes(data))
    # 外部pinは build 直後の manifest SHA。改変後に manifest を再hashしても、この pin では拒否される。
    pinned = file_pin(out / "vtrino-manifest.json")["sha256"]
    manifest = read_json(out / "vtrino-manifest.json")
    manifest["files"]["non-routed/layer-000.safetensors"] = file_pin(target)
    (out / "vtrino-manifest.json").write_bytes(json_bytes(manifest))
    import pytest
    with pytest.raises(BlockError, match="外部manifest SHA"):
        verify(out, manifest_sha256=pinned)
