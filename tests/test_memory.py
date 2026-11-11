"""ハードウェア判定（注入可能な dataclass）と起動時メモリ計算の検査。CPU のみ、synthetic/実寸法 dict。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from vtrino_engine.config import VtrinoSettings
from vtrino_engine.config.hardware import GiB, HardwareInfo, is_unified, unified_capacity
from vtrino_engine.config.memory import (
    Geometry,
    GeometryError,
    MemoryPlan,
    compute_plan,
    geometry_from_config,
    require_fits,
)
from vtrino_engine.errors import BlockError


def _hw(**kw: Any) -> HardwareInfo:
    """テスト用ハードウェア。既定は 96GiB の discrete GPU＋256GiB RAM＋NVMe 2TB。"""
    base: dict[str, Any] = {"gpu_total_bytes": 96 * GiB, "gpu_free_bytes": 95 * GiB, "host_ram_bytes": 256 * GiB,
                            "nvme_free_bytes": 2000 * GiB, "unified": False, "device_name": "synthetic"}
    base.update(kw)
    return HardwareInfo(**base)


# --- hardware ---------------------------------------------------------------

def test_unified_flag_merges_gpu_and_host_capacity() -> None:
    """ユニファイドなら GPU と CPU を同じ容量として扱う（重複計上しない）。"""
    hw = _hw(unified=True, gpu_total_bytes=128 * GiB, host_ram_bytes=128 * GiB)
    assert is_unified(hw)
    assert unified_capacity(hw) == 128 * GiB  # 同一物理メモリを二重に数えない


def test_discrete_capacity_is_separate() -> None:
    """discrete GPU は GPU と CPU を別々に持つ。"""
    hw = _hw()
    assert not is_unified(hw)
    assert hw.gpu_total_bytes == 96 * GiB and hw.host_ram_bytes == 256 * GiB


def test_hardware_info_rejects_negative() -> None:
    """負の容量は受理しない。"""
    with pytest.raises(ValueError):
        _hw(host_ram_bytes=-1)


# --- geometry ---------------------------------------------------------------

def test_geometry_matches_real_config(text_config: dict[str, Any]) -> None:
    """実寸法（Vtrino-V1-Flash の config 相当）から geometry を作り、既知値と一致する。"""
    g = geometry_from_config(text_config)
    assert g.hidden == 2560
    assert g.num_layers == 48
    assert g.routed_experts == 512 and g.top_k == 10
    assert g.qsa_layers == 12 and g.gdn_layers == 36
    assert g.moe_intermediate == 640
    assert g.kv_heads == 2 and g.head_dim == 256


def _contract_non_routed(config: dict[str, Any]) -> int:
    """配布出力の非routed・非N-gram の bytes（memory と照合する独立の期待値。最終形式＝dense 変種3成分を含む）。"""
    from vtrino_engine.dist.contract import DENSE_FP8_COMPONENTS, ngram_geometry, output_specs, routed_specs

    out = output_specs(config, DENSE_FP8_COMPONENTS)
    routed = set(routed_specs(config))
    key, _, _, _ = ngram_geometry(config)
    ngram = {key, key.removesuffix("weight") + "weight_scale"}
    return sum(s.size for n, s in out.items() if n not in routed and n not in ngram)


def test_non_routed_bytes_match_distribution_output(text_config: dict[str, Any]) -> None:
    """non_routed は配布出力と一致する（dist_contract.output_specs の非routed・非N-gram の合計）。

    fixture（実寸法）に、配布 contract だけが要求する構造キーを足して両方で照合する。
    """
    # 値は実 metadata の config.json（gb-v1/dev4/payload/meta）と一致させる。欠けたkeyは既定値の代わりに作らない。
    config = {"model_type": "qwen4_exp", "tie_word_embeddings": False,
              "text_config": {**text_config["text_config"], "attention_bias": False, "output_gate_type": "sigmoid",
                              "tie_word_embeddings": False, "indexer_kv_heads": 1, "split_ngram_parts": 128,
                              "decoder_sparse_step": 1, "mlp_only_layers": []}}
    assert geometry_from_config(config).non_routed_bytes() == _contract_non_routed(config)


def test_non_routed_bytes_match_real_metadata_opt_in() -> None:
    """実 metadata（opt-in）の config でも一致する。重みは読まない。"""
    import json
    import os

    root = os.environ.get("VTRINO_DIST_METADATA_ROOT")
    if root is None:
        pytest.skip("実metadataのopt-in path未指定")
    config = json.loads((Path(root) / "config.json").read_text())
    assert geometry_from_config(config).non_routed_bytes() == _contract_non_routed(config)


def test_geometry_rejects_missing_key(text_config: dict[str, Any]) -> None:
    """必要な key が欠けたら推測せず拒否する。"""
    del text_config["text_config"]["linear_key_head_dim"]
    with pytest.raises(GeometryError):
        geometry_from_config(text_config)


def test_geometry_rejects_non_int(text_config: dict[str, Any]) -> None:
    """型が int でない値（bool 含む）は拒否する。"""
    text_config["text_config"]["hidden_size"] = True
    with pytest.raises(GeometryError):
        geometry_from_config(text_config)


def test_layer_types_must_match_count(text_config: dict[str, Any]) -> None:
    """layer_types の数が num_hidden_layers と違えば拒否する。"""
    text_config["text_config"]["layer_types"] = text_config["text_config"]["layer_types"][:-1]
    with pytest.raises(GeometryError):
        geometry_from_config(text_config)


def test_expert_bytes_match_census(text_config: dict[str, Any]) -> None:
    """1 expert の NVFP4 bytes は実寸法の式で求め、census の 4,915,200 param と一致する。

    gate/up/down の3行列 = 3 * 2560 * 640 = 4,915,200 param（Vtrino-V1-Flash
    technical_note/07 の routed 1 expert/layer 4,915,200 param と一致）。
    """
    g = geometry_from_config(text_config)
    assert g.expert_params == 4_915_200
    # NVFP4: 2 param/byte + 16 param ごとに FP8 scale 1 byte + テンソルごとの FP32 global 3本（gate/up/down）。
    # 出典: src/vtrino/analysis/phase0.py:54-64（PackedNVFP4.nbytes = data + scales + 4）。
    assert g.expert_nvfp4_bytes == 4_915_200 // 2 + 4_915_200 // 16 + 3 * 4


# --- memory plan ------------------------------------------------------------

def test_default_plan_passes_on_large_unified_hardware(text_config: dict[str, Any]) -> None:
    """十分大きい容量（ユニファイド 512GiB）では既定構成が収まる。"""
    plan = compute_plan(VtrinoSettings(), geometry_from_config(text_config), _hw(unified=True, gpu_total_bytes=512 * GiB, host_ram_bytes=512 * GiB))
    require_fits(plan)
    assert plan.fits
    assert {b.location for b in plan.items} <= {"gpu", "cpu", "nvme", "unified"}


def test_insufficient_capacity_blocks_with_breakdown(text_config: dict[str, Any]) -> None:
    """容量不足は内訳付きで BLOCK する。長さや配置を黙って変えない。"""
    settings = VtrinoSettings()
    plan = compute_plan(settings, geometry_from_config(text_config), _hw(gpu_total_bytes=4 * GiB, gpu_free_bytes=3 * GiB))
    assert not plan.fits
    with pytest.raises(BlockError) as info:
        require_fits(plan)
    message = str(info.value)
    for name in ("non_routed", "prompt_pool", "kv", "workspace"):
        assert name in message
    # 配置・長さは settings のまま（黙って変えない）。
    assert settings.max_total_tokens == 262_144 and settings.routed_all == "nvme"


def test_kv_bytes_per_token_follows_layout(text_config: dict[str, Any]) -> None:
    """KV の token あたり byte: QSA 12 層 × kv_heads 2 × head_dim 256 × (K FP8 1 byte + V NVFP4 0.5 byte + scale)。

    K/V の layout は Vtrino-V1-Flash `k7_kv_qdq` と `phase0_kv_qdq.nvfp4_qdq`（group16、token/head 単位の global）に従う。
    """
    g = geometry_from_config(text_config)
    # V の FP32 global は token/head ごとに 1 個（src/vtrino/analysis/phase0_kv_qdq.py:43-50）。
    per_head_token = g.head_dim * 1.0 + g.head_dim * 0.5 + (g.head_dim // 16) * 1.0 + 4
    assert g.kv_bytes_per_token(kv_mode="k_fp8_v_nvfp4") == pytest.approx(g.qsa_layers * g.kv_heads * per_head_token)
    assert g.kv_bytes_per_token(kv_mode="k_fp8_v_nvfp4") == 9_696  # 約9.6KB/token（参考値と一致）
    assert g.kv_bytes_per_token(kv_mode="bf16") == g.qsa_layers * g.kv_heads * g.head_dim * 2 * 2


def test_plan_items_are_explicit(text_config: dict[str, Any]) -> None:
    """内訳の項目名は固定（後段の部品が参照する）。"""
    plan = compute_plan(VtrinoSettings(), geometry_from_config(text_config), _hw(unified=True, gpu_total_bytes=512 * GiB, host_ram_bytes=512 * GiB))
    names = {b.name for b in plan.items}
    assert {"non_routed", "prompt_pool", "routed_all", "ngram", "kv", "workspace_graph"} <= names
    assert isinstance(plan, MemoryPlan)
    assert isinstance(plan.geometry, Geometry)


def test_unified_pool_does_not_assume_resident_alias(text_config: dict[str, Any]) -> None:
    """unified属性だけではaliasを証明できず、別のpoolコピーを計上する。"""
    hw = _hw(unified=True, gpu_total_bytes=256 * GiB, gpu_free_bytes=250 * GiB, host_ram_bytes=256 * GiB)
    settings = VtrinoSettings(routed_all="cpu", prompt_pool="gpu", token_active="gpu", ngram="cpu")
    plan = compute_plan(settings, geometry_from_config(text_config), hw)
    pool = next(i for i in plan.items if i.name == "prompt_pool")
    assert pool.bytes == settings.p2t_budget_slots * plan.geometry.expert_nvfp4_bytes
    assert pool.alias_of is None
    total = sum(i.bytes for i in plan.items if i.location == "unified")
    assert plan.constraints[0].used == total
    assert plan.fits
    assert not any("zero-copy" in w for w in plan.warnings)


def test_discrete_pool_is_separate_copy(text_config: dict[str, Any]) -> None:
    """GPU と CPU が別のメモリなら、pool は GPU 上の別コピーとして数える。"""
    plan = compute_plan(VtrinoSettings(), geometry_from_config(text_config), _hw())
    pool = next(i for i in plan.items if i.name == "prompt_pool")
    assert pool.bytes > 0 and pool.alias_of is None
