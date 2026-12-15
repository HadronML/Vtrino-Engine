"""設定スキーマ・読込元の優先順位・対応表の検査。"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from vtrino_engine.config import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_MAX_TOTAL_TOKENS,
    NATIVE_CONTEXT_LENGTH,
    VtrinoSettings,
    load_settings,
    require_supported,
    settings_warnings,
)
from vtrino_engine.errors import BlockError


def test_defaults_are_the_documented_values() -> None:
    """仕様 1節の既定値。"""
    s = VtrinoSettings()
    assert s.max_total_tokens == DEFAULT_MAX_TOTAL_TOKENS == 262_144
    assert s.max_output_tokens == DEFAULT_MAX_OUTPUT_TOKENS == 65_536
    assert (s.routed_all, s.prompt_pool, s.token_active, s.ngram) == ("nvme", "ram_gpu_cache", "hybrid", "nvme")
    assert s.kv_mode == "k_fp8_v_nvfp4"  # 格納式は既定どおり。専用backendはBF16を含め未実装
    assert s.p2t_budget_slots == 5_500
    assert s.tensor_parallel == 1


def test_bf16_combination_still_blocks_unimplemented_backend() -> None:
    """BF16を明示しても専用backendの実装完了にはならない。"""
    with pytest.raises(BlockError, match="backend=cuda.*not implemented"):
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
    """設計検査はpath不要、実行時にだけNVMe pathを要求する。"""
    settings = load_settings(None, {"ngram": "nvme"})
    with pytest.raises(BlockError, match="nvme_dir"):
        require_supported(settings)
    assert load_settings(None, {"ngram": "nvme", "nvme_dir": "/tmp/x"}).ngram == "nvme"


def test_length_above_native_context_is_only_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    """262K 超は BLOCK せず警告だけ出す。"""
    s = load_settings(None, {"max_total_tokens": NATIVE_CONTEXT_LENGTH + 1, "max_output_tokens": 65_536})
    assert s.max_total_tokens == NATIVE_CONTEXT_LENGTH + 1
    messages = settings_warnings(s)
    assert len(messages) == 1 and "262144" in messages[0]
    with caplog.at_level(logging.WARNING):
        for message in messages:
            logging.getLogger("vtrino_engine").warning(message)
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
    assert "backend=cuda" in str(info.value)
    assert "not implemented" in str(info.value)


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
    """既定の kv_mode（K FP8＋V NVFP4）は、格納の実装が無い backend（既定の専用 cuda executor）では BLOCK する。
    黙って BF16 へ戻さない。torch・mlx は格納を実装済みなので、その理由は出さない（tests/test_torch_device_config.py）。"""
    s = VtrinoSettings()
    assert s.kv_mode == "k_fp8_v_nvfp4"
    with pytest.raises(BlockError, match="kv_mode") as info:
        require_supported(s)
    assert "has no storage implementation for this backend" in str(info.value)


def test_bf16_kv_mode_does_not_enable_legacy_vllm_runtime() -> None:
    """旧vLLM標準KVを理由に新engineを実行可能とは扱わない。"""
    with pytest.raises(BlockError, match="backend=cuda.*not implemented"):
        require_supported(load_settings(None, {"kv_mode": "bf16"}))


def test_mlx_defaults_and_explicit_legacy_values_are_not_rewritten() -> None:
    """backend既定は未指定項目だけに適用し、明示の旧配置値を尊重する。"""
    mlx = load_settings(None, {"backend": "mlx"})
    assert (mlx.prompt_pool, mlx.token_active, mlx.kv_placement) == ("streamed", "gpu", "unified")
    assert mlx.pool_resident_bytes == 9 * 2**30
    explicit = load_settings(None, {"backend": "mlx", "prompt_pool": "cpu", "token_active": "cpu",
                                    "pool_resident_bytes": 0, "decode_miss_compute": "cpu"})
    assert explicit.prompt_pool == explicit.token_active == explicit.decode_miss_compute == "cpu"
    assert explicit.pool_resident_bytes == 0 and explicit.p2t_budget_slots == 5500


@pytest.mark.parametrize("field,value", [("backend", "auto"), ("pool_resident_bytes", True),
                                         ("workspace_reserve_gib", float("nan")), ("host_reserve_gib", float("inf")),
                                         ("gpu_memory_utilization", True)])
def test_new_schema_is_fail_closed(field: str, value: object) -> None:
    """未知backend・bool容量・非有限予約量を拒否する。"""
    with pytest.raises(BlockError):
        load_settings(None, {field: value})


def test_parallel_settings_are_calculable_but_not_executable() -> None:
    """受理した設定を暗黙に並列1へ縮小せず、実行時に対象外理由を返す。"""
    settings = load_settings(None, {"max_num_seqs": 2, "tensor_parallel": 2})
    assert settings.max_num_seqs == settings.tensor_parallel == 2
    with pytest.raises(BlockError, match="max_num_seqs") as info:
        require_supported(settings)
    assert "tensor_parallel" in str(info.value)


def test_p2pr_config_file_keys_work_and_reject_duplicate_aliases(tmp_path: Path) -> None:
    """設定ファイル（JSON/YAML）で公開キー `p2pr_*` が通り、CLI 上書きも効き、同一ファイル内の `p2pr_*`+`p2t_*` 重複は拒否する。"""
    cfg_file = tmp_path / "settings.json"
    cfg_file.write_text(
        json.dumps({
            "p2pr_threshold": 0.03,
            "p2pr_token_cap": 64,
            "p2pr_layer_cap": 3,
            "p2pr_prefill_cap": 12,
            "p2pr_selection": "drop",
            "p2pr_budget_slots": 4000,
            "p2pr_gpu_slots": 1500,
        }),
        encoding="utf-8",
    )
    loaded = load_settings(cfg_file, {})
    assert loaded.p2t_threshold == pytest.approx(0.03)
    assert loaded.p2t_layer_thresholds is None  # non-default threshold clears layer table
    assert (loaded.p2t_token_cap, loaded.p2t_layer_cap, loaded.p2t_prefill_cap) == (64, 3, 12)
    assert loaded.p2t_selection == "drop"
    assert (loaded.p2t_budget_slots, loaded.p2t_gpu_slots) == (4000, 1500)
    assert "p2t_gpu_slots" in loaded.model_fields_set

    # CLI override wins cleanly even when file uses p2pr_* and override uses p2t_* (or p2pr_*)
    overridden = load_settings(cfg_file, {"p2t_threshold": 0.02, "p2pr_budget_slots": 5000})
    assert overridden.p2t_threshold == pytest.approx(0.02)
    assert overridden.p2t_budget_slots == 5000

    # Duplicate p2pr_* and p2t_* in the same config file is rejected (fail closed)
    dup_file = tmp_path / "dup.json"
    dup_file.write_text(json.dumps({"p2pr_threshold": 0.03, "p2t_threshold": 0.02}), encoding="utf-8")
    with pytest.raises(BlockError, match="cannot specify both"):
        load_settings(dup_file, {})
