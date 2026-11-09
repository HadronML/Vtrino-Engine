"""設定スキーマ・読込元の優先順位・実装済み組合せの表（fail-closed）。

- 読込元は設定ファイル（JSON / YAML）と CLI 指定の2つ。両方あれば CLI が優先する（None は未指定扱い）。
- 未知キーは拒否する。黙って既定へ戻さない。
- N-gram は3配置を通す。未実装の値は理由と担当部品を付けて BLOCK する。
  routed の NVMe や P2T の CPU 配置などは部品B以降の担当。
"""
from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError, field_validator, model_validator

from vtrino_vllm.errors import BlockError

logger = logging.getLogger(__name__)

DEFAULT_MAX_TOTAL_TOKENS = 262_144
DEFAULT_MAX_OUTPUT_TOKENS = 65_536
NATIVE_CONTEXT_LENGTH = 262_144
NATIVE_LAYERS = 48
NATIVE_TOP_K = 10
DEFAULT_P2T_BUDGET_SLOTS = 6_300
# 48 層 × 512 expert の全 slot 数。budget は各層 K≥10 を満たす必要があるため下限は 48×10。
MIN_P2T_BUDGET_SLOTS = NATIVE_LAYERS * NATIVE_TOP_K
MAX_P2T_BUDGET_SLOTS = NATIVE_LAYERS * 512


class VtrinoSettings(BaseModel):
    """起動時設定。frozen・未知キー拒否。既定値は仕様 1節のとおり。"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_total_tokens: StrictInt = Field(default=DEFAULT_MAX_TOTAL_TOKENS, ge=1)
    max_output_tokens: StrictInt = Field(default=DEFAULT_MAX_OUTPUT_TOKENS, ge=1)
    routed_all: Literal["cpu", "nvme"] = "cpu"
    prompt_pool: Literal["gpu", "cpu"] = "gpu"
    token_active: Literal["gpu", "cpu"] = "gpu"
    ngram: Literal["gpu", "cpu", "nvme"] = "cpu"
    # NVMe の LRU payload 上限。OS page cache の上限ではない。
    ngram_cache_bytes: StrictInt = Field(default=64 * 1024**2, ge=0)
    # vLLM の max_num_batched_tokens（padding 込み）をこの値以下にする。
    ngram_prefetch_tokens: StrictInt = Field(default=8192, ge=1)
    # OS による page cache の計画余裕。強制上限ではなく、実使用量は OS が管理する。
    ngram_os_cache_reserve_bytes: StrictInt = Field(default=1024**3, ge=0)
    nvme_dir: str | None = None
    kv_mode: Literal["k_fp8_v_nvfp4", "bf16"] = "k_fp8_v_nvfp4"
    p2t_budget_slots: StrictInt = Field(default=DEFAULT_P2T_BUDGET_SLOTS, ge=MIN_P2T_BUDGET_SLOTS, le=MAX_P2T_BUDGET_SLOTS)
    tensor_parallel: StrictInt = 1
    # vLLM の既定（config/cache.py:103）。ここでは GPU 容量の上限にだけ使う（memory.py の設計を参照）。
    gpu_memory_utilization: float = Field(default=0.92, gt=0, le=1)
    # 同時に KV と GDN 状態を持つ request 数。vLLM の max_num_seqs に対応させる。既定は1（未確定の値）。
    max_num_seqs: StrictInt = Field(default=1, ge=1)
    # 作業領域・CUDA graph・OS などの余裕。未実測のため既定は0（check の出力で「未実測」と明示する）。
    workspace_reserve_gib: float = Field(default=0.0, ge=0)
    # 揮発 TurnStore（正常終了の request 記録）の上限件数。永続保存ではない。仮値（未実測）。
    turn_store_max_records: StrictInt = Field(default=64, ge=1)
    host_reserve_gib: float = Field(default=0.0, ge=0)

    @field_validator("tensor_parallel")
    @classmethod
    def _tp_range(cls, value: int) -> int:
        """TP は 1 か 2 のみ。"""
        if value not in (1, 2):
            raise ValueError("tensor_parallel は 1 か 2 のみ")
        return value

    @model_validator(mode="after")
    def _cross_check(self) -> VtrinoSettings:
        """出力上限 ≤ 合計上限、NVMe 選択時の nvme_dir 必須。"""
        if self.max_output_tokens > self.max_total_tokens:
            raise ValueError("max_output_tokens は max_total_tokens 以下である必要がある")
        uses_nvme = self.routed_all == "nvme" or self.ngram == "nvme"
        if uses_nvme and not self.nvme_dir:
            raise ValueError("NVMe を選んだ場合は nvme_dir が必要")
        return self


# 項目ごとの「実装済みの値」と「予定の値（担当部品）」。
IMPLEMENTED: dict[str, frozenset[object]] = {
    "routed_all": frozenset({"cpu"}),
    "prompt_pool": frozenset({"gpu"}),
    "token_active": frozenset({"gpu"}),
    "ngram": frozenset({"cpu", "gpu", "nvme"}),
    # 格納 kernel（部品D）が無いため、実装済みは vLLM 標準の BF16 KV のみ。既定の k_fp8_v_nvfp4 は BLOCK する。
    "kv_mode": frozenset({"bf16"}),
    "tensor_parallel": frozenset({1}),
}
PLANNED: dict[tuple[str, object], str] = {
    ("routed_all", "nvme"): "部品B（routed の NVMe 配置）",
    ("prompt_pool", "cpu"): "部品B（pool の CPU 配置）",
    ("token_active", "cpu"): "部品B（token router の CPU 計算）",
    ("kv_mode", "k_fp8_v_nvfp4"): "部品D（K FP8＋V NVFP4 の格納 kernel と page 確保。CPU の参照実装は実装済み、GPU 未検証）",
    ("tensor_parallel", 2): "部品F/G（TP2 は GPU 検証の後）",
}


def _load_file(path: Path) -> dict[str, Any]:
    """JSON / YAML の設定ファイルを読む。拡張子が違えば BLOCK。"""
    suffix = path.suffix.lower()
    try:
        text = path.read_text(encoding="utf-8")
        if suffix == ".json":
            data: Any = json.loads(text)
        elif suffix in (".yaml", ".yml"):
            data = yaml.safe_load(text)
        else:
            raise BlockError(f"設定ファイルは .json / .yaml / .yml のみ: {path.name}")
    except (OSError, json.JSONDecodeError, yaml.YAMLError) as exc:
        raise BlockError(f"設定ファイルを読めない: {path.name}: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise BlockError("設定ファイルの最上位は object（mapping）である必要がある")
    return data


def load_settings(path: Path | None, overrides: Mapping[str, object]) -> VtrinoSettings:
    """設定ファイルを読み、CLI 指定（None 以外）で上書きして検査する。CLI が優先する。"""
    merged: dict[str, Any] = dict(_load_file(path)) if path is not None else {}
    merged.update({key: value for key, value in overrides.items() if value is not None})
    try:
        return VtrinoSettings.model_validate(merged)
    except ValidationError as exc:
        details = "; ".join(f"{'.'.join(str(p) for p in e['loc']) or 'settings'}: {e['msg']}" for e in exc.errors())
        raise BlockError(f"設定が不正: {details}") from exc


def settings_warnings(settings: VtrinoSettings) -> tuple[str, ...]:
    """BLOCK しない注意事項。262K 超の長さは警告だけで許可する。"""
    messages: list[str] = []
    if settings.max_total_tokens > NATIVE_CONTEXT_LENGTH:
        messages.append(f"max_total_tokens={settings.max_total_tokens} は元モデルの文脈長 {NATIVE_CONTEXT_LENGTH} を超える（警告のみで許可）")
    return tuple(messages)


def require_supported(settings: VtrinoSettings) -> None:
    """実装済みの値だけを通す。未実装は理由と担当部品を付けて BLOCK する。黙って既定へ戻さない。"""
    for axis, implemented in IMPLEMENTED.items():
        value = getattr(settings, axis)
        if value in implemented:
            continue
        part = PLANNED.get((axis, value), "未定義の組合せ")
        raise BlockError(f"{axis}={value} は未実装（{part}）。後段の部品で実装するまで BLOCK する")


# kv_mode=bf16 のときに vLLM 側で許す --kv-cache-dtype（vLLM 標準の BF16 KV）。
BF16_KV_CACHE_DTYPES: frozenset[str] = frozenset({"auto", "bfloat16"})


def require_kv_cache_dtype(settings: VtrinoSettings, cache_dtype: str) -> None:
    """vLLM の --kv-cache-dtype が設定の kv_mode と一致するかを検査する。不一致なら BLOCK（黙って直さない）。

    kv_mode=bf16 のとき cache_dtype は auto か bfloat16 のみ許す。格納 kernel（部品D）の kv_mode は
    vLLM の cache_dtype（fp8 等）とは別の経路で検査するため、ここでは扱わない。
    """
    if settings.kv_mode == "bf16" and cache_dtype not in BF16_KV_CACHE_DTYPES:
        raise BlockError(
            f"kv_mode=bf16 なのに vLLM の --kv-cache-dtype={cache_dtype}（auto / bfloat16 のみ可）。設定と実際が食い違うため BLOCK する"
        )


__all__ = [
    "DEFAULT_MAX_OUTPUT_TOKENS",
    "DEFAULT_MAX_TOTAL_TOKENS",
    "NATIVE_CONTEXT_LENGTH",
    "VtrinoSettings",
    "load_settings",
    "require_supported",
    "settings_warnings",
]
