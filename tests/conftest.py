"""テスト共通の fixture。実モデルの重み・実機は使わず、公開 config と同じ形の toy/synthetic dict だけを使う。"""
from __future__ import annotations

from typing import Any

import pytest


def qwen_text_config() -> dict[str, Any]:
    """Vtrino-V1-Flash（Qwen3.8-Flash-Next 系、qwen4_exp）の text_config と同じ寸法の dict を返す。

    出典: Vtrino-V1-Flash `configs/base/qwen3.8-flash-next-fp8.yaml`（hidden 2560、48層、routed 512・top10、
    layer_types、linear_* 、head_dim 256、indexer 4/1/128、hc 4/320、ngram 3、ple_layer_ids [2]）。
    `shared_expert_intermediate_size`・`num_key_value_heads`・`num_attention_heads`・`moe_intermediate_size` は
    Vtrino-V1-Flash `gb2_real_config.py` の `_layer_config` が読む key と `gdn_fla_adapter.REAL_CONFIG`
    （key_heads 16、value_heads 48、key_dim/value_dim 128）に従う。
    """
    layer_types = (["linear_attention"] * 3 + ["full_attention"]) * 12
    return {
        "model_type": "qwen4_exp",
        "text_config": {
            "hidden_size": 2560,
            "num_hidden_layers": 48,
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "moe_intermediate_size": 640,
            "shared_expert_intermediate_size": 640,
            "num_attention_heads": 24,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "layer_types": layer_types,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "hc_count": 4,
            "hc_lowrank": 320,
            "ngram_size": 3,
            "ple_layer_ids": [2],
            "ple_embed_dim": 2560,
            "heads_per_ngram": 8,
            "ple_conv_kernel_size": 4,
            "vocab_size": 248320,
            "ngram_vocab_size_base": 20000000,
            "make_ngram_vocab_size_divisible_by": 128,
            "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 10000000.0},
        },
    }


@pytest.fixture
def text_config() -> dict[str, Any]:
    """テスト用の既定 geometry（toy ではなく実寸法の dict）。"""
    return qwen_text_config()


@pytest.fixture(scope="session")
def byte_tokenizer(tmp_path_factory: pytest.TempPathFactory) -> Any:
    """合成の byte 単位 tokenizer（merge なし）。特殊 token は配布と同じ ID で登録する。

    byte 0〜255 → ID 0〜255、配布の特殊 token（<|im_start|>=248045 など）は同じ ID。
    実配布 tokenizer は別の opt-in テストで検査する。
    """
    from vtrino_engine.chat.template import ChatTokenizer, build_byte_tokenizer

    path = tmp_path_factory.mktemp("tok") / "tokenizer.json"
    build_byte_tokenizer(path)
    return ChatTokenizer(path)


_NATIVE_BUILD_SKIP_REASON: str | None = None


def ensure_native_moe_lib() -> None:
    """C kernel の共有ライブラリが無ければ build し、compiler 不在や macOS SDK の tapi 破損時だけ skip する。"""
    global _NATIVE_BUILD_SKIP_REASON
    from pathlib import Path

    from vtrino_engine.backends.cpu import native
    from vtrino_engine.errors import BlockError

    if Path(native.__file__).with_name(native.LIB_NAME).is_file():
        return
    if _NATIVE_BUILD_SKIP_REASON is not None:
        pytest.skip(_NATIVE_BUILD_SKIP_REASON)
    try:
        native.build()
    except FileNotFoundError as exc:
        _NATIVE_BUILD_SKIP_REASON = f"C compiler not available to build {native.LIB_NAME}: {exc}"
        pytest.skip(_NATIVE_BUILD_SKIP_REASON)
    except BlockError as exc:
        msg = str(exc)
        if "tapi error" in msg or "No such file or directory" in msg:
            _NATIVE_BUILD_SKIP_REASON = (
                f"CPU native kernel build unavailable in this toolchain ({native.LIB_NAME}; "
                "set SDKROOT on macOS or install a C compiler)"
            )
            pytest.skip(_NATIVE_BUILD_SKIP_REASON)
        raise
