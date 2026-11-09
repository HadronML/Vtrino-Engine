"""設定スキーマ・読込元の優先順位・対応表の検査。"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from vtrino_vllm.config import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_MAX_TOTAL_TOKENS,
    NATIVE_CONTEXT_LENGTH,
    VtrinoSettings,
    load_settings,
    require_kv_cache_dtype,
    require_supported,
    settings_warnings,
)
from vtrino_vllm.errors import BlockError


def test_defaults_are_the_documented_values() -> None:
    """仕様 1節の既定値。"""
    s = VtrinoSettings()
    assert s.max_total_tokens == DEFAULT_MAX_TOTAL_TOKENS == 262_144
    assert s.max_output_tokens == DEFAULT_MAX_OUTPUT_TOKENS == 65_536
    assert (s.routed_all, s.prompt_pool, s.token_active, s.ngram) == ("cpu", "gpu", "gpu", "cpu")
    assert s.kv_mode == "k_fp8_v_nvfp4"  # 既定値は仕様どおり（実装は bf16 のみ・下の BLOCK テストで確認）
    assert s.p2t_budget_slots == 6_300
    assert s.tensor_parallel == 1


def test_bf16_combination_passes_support_check() -> None:
    """kv_mode=bf16 を明示した組合せは実装済みとして通る（既定の kv_mode は BLOCK、下のテストで確認）。"""
    require_supported(load_settings(None, {"kv_mode": "bf16"}))


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    """未知キーは拒否する（黙って無視しない）。"""
    path = tmp_path / "vtrino.json"
    path.write_text(json.dumps({"max_total_tokenz": 10}), encoding="utf-8")
    with pytest.raises(BlockError):
        load_settings(path, {})
    with pytest.raises(BlockError):
        load_settings(None, {"max_total_tokenz": 10})


def test_output_limit_must_not_exceed_total() -> None:
    """出力上限 ≤ 合計上限は必須。"""
    with pytest.raises(BlockError, match="max_output_tokens"):
        load_settings(None, {"max_total_tokens": 1000, "max_output_tokens": 2000})


def test_bool_is_not_an_integer() -> None:
    """bool を整数として受け付けない。"""
    with pytest.raises(BlockError):
        load_settings(None, {"p2t_budget_slots": True})


def test_nvme_placement_requires_directory() -> None:
    """NVMe を選ぶ場合は nvme_dir が必須。"""
    with pytest.raises(BlockError, match="nvme_dir"):
        load_settings(None, {"ngram": "nvme"})
    assert load_settings(None, {"ngram": "nvme", "nvme_dir": "/tmp/x"}).ngram == "nvme"


def test_length_above_native_context_is_only_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    """262K 超は BLOCK せず警告だけ出す。"""
    s = load_settings(None, {"max_total_tokens": NATIVE_CONTEXT_LENGTH + 1, "max_output_tokens": 65_536})
    assert s.max_total_tokens == NATIVE_CONTEXT_LENGTH + 1
    messages = settings_warnings(s)
    assert len(messages) == 1 and "262144" in messages[0]
    with caplog.at_level(logging.WARNING):
        for message in messages:
            logging.getLogger("vtrino_vllm").warning(message)
    assert "262144" in caplog.text


def test_no_warning_at_native_context() -> None:
    """ちょうど 262,144 は警告なし。"""
    assert settings_warnings(VtrinoSettings()) == ()


@pytest.mark.parametrize(
    ("overrides", "axis"),
    [
        ({"routed_all": "nvme", "nvme_dir": "/tmp/x"}, "routed_all"),
        ({"prompt_pool": "cpu"}, "prompt_pool"),
        ({"token_active": "cpu"}, "token_active"),
        ({"kv_mode": "k_fp8_v_nvfp4"}, "kv_mode"),
        ({"tensor_parallel": 2}, "tensor_parallel"),
    ],
)
def test_planned_combinations_are_blocked_with_reason(overrides: dict[str, object], axis: str) -> None:
    """未実装の組合せは理由付きで BLOCK し、既定へ戻さない。他項目の既定（kv_mode）は bf16 に固定して当該項目だけを見る。"""
    s = load_settings(None, {"kv_mode": "bf16", **overrides})
    with pytest.raises(BlockError) as info:
        require_supported(s)
    assert axis in str(info.value)
    assert "後段" in str(info.value)


def test_json_file_is_read(tmp_path: Path) -> None:
    """JSON の設定ファイルを読める。"""
    path = tmp_path / "vtrino.json"
    path.write_text(json.dumps({"max_total_tokens": 4096, "max_output_tokens": 512}), encoding="utf-8")
    s = load_settings(path, {})
    assert (s.max_total_tokens, s.max_output_tokens) == (4096, 512)


def test_yaml_file_is_read(tmp_path: Path) -> None:
    """YAML の設定ファイルを読める。"""
    path = tmp_path / "vtrino.yaml"
    path.write_text("max_total_tokens: 4096\nmax_output_tokens: 512\nngram: cpu\n", encoding="utf-8")
    s = load_settings(path, {})
    assert (s.max_total_tokens, s.ngram) == (4096, "cpu")


def test_cli_overrides_file(tmp_path: Path) -> None:
    """両方あれば CLI が優先する。"""
    path = tmp_path / "vtrino.json"
    path.write_text(json.dumps({"ngram": "cpu", "max_total_tokens": 4096, "max_output_tokens": 512}), encoding="utf-8")
    s = load_settings(path, {"ngram": "gpu"})
    assert s.ngram == "gpu"
    assert s.max_total_tokens == 4096


def test_cli_none_does_not_override_file(tmp_path: Path) -> None:
    """CLI で指定されなかった項目（None）はファイルの値を残す。"""
    path = tmp_path / "vtrino.json"
    path.write_text(json.dumps({"max_total_tokens": 4096, "max_output_tokens": 512}), encoding="utf-8")
    s = load_settings(path, {"max_total_tokens": None})
    assert s.max_total_tokens == 4096


def test_unsupported_suffix_is_blocked(tmp_path: Path) -> None:
    """YAML/JSON 以外の設定ファイルは BLOCK。"""
    path = tmp_path / "vtrino.toml"
    path.write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(BlockError):
        load_settings(path, {})


def test_default_kv_mode_is_blocked_until_part_d() -> None:
    """既定の kv_mode（K FP8＋V NVFP4）は格納 kernel（部品D）が無いため BLOCK する。黙って BF16 へ戻さない。"""
    s = VtrinoSettings()
    assert s.kv_mode == "k_fp8_v_nvfp4"
    with pytest.raises(BlockError, match="kv_mode") as info:
        require_supported(s)
    assert "部品D" in str(info.value)


def test_bf16_kv_mode_passes_support_check() -> None:
    """kv_mode=bf16（vLLM 標準の KV）は実装済みとして通る。"""
    require_supported(load_settings(None, {"kv_mode": "bf16"}))


def test_kv_cache_dtype_must_match_bf16_kv_mode() -> None:
    """kv_mode=bf16 のとき vLLM の --kv-cache-dtype は auto / bfloat16 のみ。fp8 等の不一致は BLOCK する。"""
    s = load_settings(None, {"kv_mode": "bf16"})
    require_kv_cache_dtype(s, "auto")
    require_kv_cache_dtype(s, "bfloat16")
    for cache_dtype in ("fp8", "fp8_e4m3", "fp8_e5m2"):
        with pytest.raises(BlockError, match="kv_mode=bf16"):
            require_kv_cache_dtype(s, cache_dtype)
