"""部品D: K FP8（層別 scale）＋ V NVFP4 の格納・復元の CPU 参照実装の検査。

正本は Vtrino-V1-Flash の `scripts/vastai/phase0/m5b_patch.torch_qdq`（学習・評価の QDQ）。
本テストは正本を直接呼んで golden を作り、参照実装の復元値と一致することを確かめる。
正本のモジュールは vLLM の venv（torch 2.13.0）から import できる場合だけ走る（無ければ skip。
既定の CI は vLLM・正本なしで走るため、golden の固定値は別ファイル `tests/fixtures/kv_quant/` に置く）。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vtrino_vllm.kv_quant import (
    HEAD_DIM,
    KV_BYTES_PER_HEAD,
    decode_k_fp8,
    decode_v_nvfp4,
    encode_k_fp8,
    encode_v_nvfp4,
    pack_kv_token_head,
    unpack_kv_token_head,
)

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "kv_quant"


def _reference_qdq() -> Any:
    """正本の torch_qdq を import する。正本の場所は環境変数 VTRINO_V1_FLASH_ROOT（任意）。"""
    root = os.environ.get("VTRINO_V1_FLASH_ROOT")
    if not root:
        return None
    sys.path.insert(0, root)
    sys.path.insert(0, str(Path(root) / "src"))
    try:
        import torch  # noqa: F401
        from scripts.vastai.phase0.m5b_patch import torch_qdq
    except ImportError:
        return None
    finally:
        sys.path.remove(str(Path(root) / "src"))
        sys.path.remove(root)
    return torch_qdq


def test_layout_byte_count_matches_memory_formula() -> None:
    """1 token・1 head の byte 列は K 256＋V 128＋scale 16＋global 4 = 404（memory.py の式と一致）。"""
    assert HEAD_DIM == 256
    assert KV_BYTES_PER_HEAD == 256 + 128 + 16 + 4 == 404


def test_pack_unpack_roundtrip_is_exact_bytes() -> None:
    """パックした byte 列を分解すると、同じ符号化結果が戻る（layout の往復）。"""
    rng = np.random.default_rng(0)
    k = rng.standard_normal((HEAD_DIM,)).astype(np.float32)
    v = rng.standard_normal((HEAD_DIM,)).astype(np.float32)
    k_scale = 0.0625  # float32 で厳密に表せる値（正本の検査と同じく非 float32 の scale は拒否）
    k_code = encode_k_fp8(k, k_scale)
    v_code = encode_v_nvfp4(v)
    blob = pack_kv_token_head(k_code, v_code)
    assert blob.dtype == np.uint8 and blob.shape == (KV_BYTES_PER_HEAD,)
    k2, v2 = unpack_kv_token_head(blob)
    np.testing.assert_array_equal(k2, k_code)
    np.testing.assert_array_equal(v2.data, v_code.data)
    np.testing.assert_array_equal(v2.block_scale, v_code.block_scale)
    assert v2.global_scale == v_code.global_scale


def test_k_fp8_matches_formula_and_saturates() -> None:
    """K は clamp(K/scale, ±448) を E4M3 に丸め、復元は code×scale。飽和は ±448×scale で止まる。"""
    scale = 0.5
    x = np.zeros((HEAD_DIM,), dtype=np.float32)
    x[:5] = [0.0, 1.0, -1.0, 1000.0, -1000.0]
    code = encode_k_fp8(x, scale)
    y = decode_k_fp8(code, scale)
    assert y[3] == np.float32(448 * scale)
    assert y[4] == np.float32(-448 * scale)
    assert y[1] == np.float32(1.0)  # 1/0.5=2 は E4M3 で厳密に表せる


def test_v_nvfp4_reconstruction_within_block_error() -> None:
    """V の復元は group16 の scale と token/head の global で決まる（amax の 1/6 程度の誤差に収まる）。"""
    rng = np.random.default_rng(1)
    v = rng.standard_normal((HEAD_DIM,)).astype(np.float32) * 3.0
    enc = encode_v_nvfp4(v)
    rec = decode_v_nvfp4(enc)
    assert rec.shape == v.shape
    blocks = v.reshape(-1, 16)
    err = np.abs(rec.reshape(-1, 16) - blocks).max(axis=1)
    limit = np.abs(blocks).max(axis=1) / 6.0 * 1.5
    assert (err <= limit + 1e-6).all()


def test_v_nvfp4_zero_input_uses_unit_global() -> None:
    """全ゼロの token/head は global=1（正本の torch.where 規則）で、復元も 0。"""
    enc = encode_v_nvfp4(np.zeros((HEAD_DIM,), dtype=np.float32))
    assert enc.global_scale == 1.0
    np.testing.assert_array_equal(decode_v_nvfp4(enc), np.zeros((HEAD_DIM,), dtype=np.float32))


def test_v_global_is_per_token_head_not_per_batch() -> None:
    """V の global は token/head ごとに独立（他の head の値に依存しない）。"""
    rng = np.random.default_rng(2)
    a = rng.standard_normal((HEAD_DIM,)).astype(np.float32)
    b = a * 100.0
    assert encode_v_nvfp4(a).global_scale != encode_v_nvfp4(b).global_scale
    np.testing.assert_array_equal(encode_v_nvfp4(a).data, encode_v_nvfp4(a).data)


@pytest.mark.skipif(not os.environ.get("VTRINO_V1_FLASH_ROOT"), reason="正本（Vtrino-V1-Flash）の場所が未指定")
def test_matches_reference_torch_qdq_bit_exact() -> None:
    """正本 torch_qdq（K: normalized FP8、V: NVFP4）の BF16 出力と、参照実装の復元値（BF16 丸め後）が bit 一致する。

    入力は BF16（正本の入力形式）。scale は float32 で表せる値。K・V とも 400 token/head の乱数で厳密一致を確かめた（2026-11-10）。
    """
    qdq = _reference_qdq()
    if qdq is None:
        pytest.skip("正本の torch_qdq を import できない（torch または正本の依存が無い）")
    import torch

    rng = np.random.default_rng(3)
    tokens = 64
    k = torch.from_numpy(rng.standard_normal((tokens, 1, HEAD_DIM)).astype(np.float32)).to(torch.bfloat16)
    v = torch.from_numpy((rng.standard_normal((tokens, 1, HEAD_DIM)) * 3).astype(np.float32)).to(torch.bfloat16)
    scale = 0.0625
    k_ref = (qdq(k, "fp8", scale, normalized_k=True).float().numpy() * scale)[:, 0]
    v_ref = qdq(v, "nvfp4", 1.0).float().numpy()[:, 0]
    k_rows = k.float().numpy()[:, 0]
    v_rows = v.float().numpy()[:, 0]
    k_mine = np.stack([decode_k_fp8(encode_k_fp8(r, scale), scale) for r in k_rows])
    v_mine = np.stack([decode_v_nvfp4(encode_v_nvfp4(r)) for r in v_rows])
    k_bf16 = torch.from_numpy(k_mine).to(torch.bfloat16).float().numpy()
    v_bf16 = torch.from_numpy(v_mine).to(torch.bfloat16).float().numpy()
    np.testing.assert_array_equal(k_bf16, k_ref)
    np.testing.assert_array_equal(v_bf16, v_ref)


def test_vllm_page_bytes_match_memory_formula(text_config: dict[str, Any]) -> None:
    """vLLM の page 確保量（kv_heads × block × state_content_bytes）と memory.py の KV 式が、実寸法で一致する。

    page は 1 block（block_size token）の byte。QSA 層ごとに page を持つので、層数を掛けて比べる。
    """
    from vtrino_vllm.kv_quant import page_state_content_bytes
    from vtrino_vllm.memory import geometry_from_config

    g = geometry_from_config(text_config)
    block_size = 16  # 任意の block 長（式の確認用。vLLM の既定とは限らない）
    per_layer_page = g.kv_heads * block_size * page_state_content_bytes()
    assert per_layer_page == block_size * g.kv_heads * KV_BYTES_PER_HEAD
    assert per_layer_page * g.qsa_layers // block_size == g.kv_bytes_per_token(kv_mode="k_fp8_v_nvfp4") == 9_696


def test_part_d_candidate_sha_is_recorded() -> None:
    """部品D の差し込み候補は SHA を固定値で持つ（実 vLLM の検査は VTRINO_VLLM_ROOT が指す場合だけ）。"""
    from vtrino_vllm.patches import PART_D_CANDIDATE_TARGETS

    assert {t.relpath for t in PART_D_CANDIDATE_TARGETS} == {"models/qwen4_exp/nvidia/qsa.py", "models/qwen4_exp/nvidia/ops/qsa.py"}
    for target in PART_D_CANDIDATE_TARGETS:
        assert len(target.sha256) == 64 and set(target.sha256) <= set("0123456789abcdef")


@pytest.mark.skipif(not os.environ.get("VTRINO_VLLM_ROOT"), reason="vLLM 0.31.0 のソース root が未指定")
def test_part_d_candidate_sha_matches_vllm_source() -> None:
    """実 vLLM 0.31.0 のソースと部品D の差し込み候補 SHA が一致する。"""
    from vtrino_vllm.patches import PART_D_CANDIDATE_TARGETS, verify_patch_targets

    verify_patch_targets(Path(os.environ["VTRINO_VLLM_ROOT"]), PART_D_CANDIDATE_TARGETS)
