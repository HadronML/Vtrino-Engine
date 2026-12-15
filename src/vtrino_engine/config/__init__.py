"""専用engineの設定schema。論理pool・物理常駐量・計算先を分離する。

設定ファイルよりCLIが優先する。理論容量の計算とbackendの実装可否は別契約であり、
設定を読めることは実行可能の証拠ではない。旧配置値も保持し、暗黙に読み替えない。
"""
from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, ValidationError, field_validator, model_validator

from vtrino_engine.errors import BlockError
from vtrino_engine.routed.dynamic_types import LAYER_THRESHOLDS_14

logger = logging.getLogger(__name__)

# production drafter（学習側の寸法）の NVFP4 の実 bytes（線形 36 本の packed＋scale＋global＋残り BF16）。
# dist.drafter_layout.production_drafter_nvfp4_bytes() と一致することを tests/test_h15_stage2.py で確かめる（循環 import を避けて定数で持つ）。
PRODUCTION_DRAFTER_NVFP4_BYTES = 546_675_344


DEFAULT_MAX_TOTAL_TOKENS = 262_144
DEFAULT_MAX_OUTPUT_TOKENS = 65_536
NATIVE_CONTEXT_LENGTH = 262_144
NATIVE_LAYERS = 48
NATIVE_TOP_K = 10
DEFAULT_P2T_BUDGET_SLOTS = 5_500
# device の構文（parse_device と同じ語彙）。CUDA の有無は実行時に parse_device が検査する。
_DEVICE_SYNTAX = re.compile(r"cpu|cuda:(0|[1-9][0-9]*)")
# 48 層 × 512 expert の全 slot 数。budget は各層 K≥10 を満たす必要があるため下限は 48×10。
MIN_P2T_BUDGET_SLOTS = NATIVE_LAYERS * NATIVE_TOP_K
MAX_P2T_BUDGET_SLOTS = NATIVE_LAYERS * 512


_P2PR_TO_P2T: dict[str, str] = {
    "p2pr_threshold": "p2t_threshold",
    "p2pr_layer_thresholds": "p2t_layer_thresholds",
    "p2pr_token_cap": "p2t_token_cap",
    "p2pr_layer_cap": "p2t_layer_cap",
    "p2pr_prefill_cap": "p2t_prefill_cap",
    "p2pr_selection": "p2t_selection",
    "p2pr_budget_slots": "p2t_budget_slots",
    "p2pr_gpu_slots": "p2t_gpu_slots",
}


def _normalize_p2pr_keys(data: Mapping[str, Any]) -> dict[str, Any]:
    """公開設定キー `p2pr_*` を内部フィールド `p2t_*` へ正規化する（同一入力での重複指定は拒否）。"""
    out: dict[str, Any] = {}
    for key, val in data.items():
        canon = _P2PR_TO_P2T.get(key, key)
        if canon in out:
            raise ValueError(f"cannot specify both {key} and {canon}")
        out[canon] = val
    return out


class VtrinoSettings(BaseModel):
    """起動時設定。frozen・未知キー拒否。既定は32GB主対象の設計配置。"""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False, validate_default=True)

    backend: Literal["cuda", "mlx", "torch"] = "cuda"
    # 計算 device（backend=torch のときだけ使う）。cpu か cuda:N。torch 以外での指定は拒否する（_cross_check）。
    device: str | None = None
    max_total_tokens: StrictInt = Field(default=DEFAULT_MAX_TOTAL_TOKENS, ge=1)
    max_output_tokens: StrictInt = Field(default=DEFAULT_MAX_OUTPUT_TOKENS, ge=1)
    routed_all: Literal["cpu", "nvme"] = "nvme"
    prompt_pool: Literal["gpu", "cpu", "ram_gpu_cache", "streamed"] = "ram_gpu_cache"
    token_active: Literal["gpu", "cpu", "hybrid"] = "hybrid"
    # 物理cacheと論理許可集合は独立。Noneは論理pool全体のcanonical bytesを意味する。
    pool_resident_bytes: StrictInt | None = Field(default=None, ge=0)
    # 方針 A（2026-11-12 ユーザー決定）: 論理 pool を全部メモリに置く。足りなければ起動時に BLOCK し、Metal の上限を
    # 上げる sysctl の値を示す（engine は wired limit を自動で変えない）。pool_resident_bytes とは同時に指定できない。
    pool_resident_all: StrictBool = False
    pool_gpu_cache_bytes: StrictInt = Field(default=2**28, ge=0)
    decode_miss_compute: Literal["cpu", "gpu"] = "cpu"
    prefill_compute: Literal["gpu", "cpu"] = "gpu"
    # prefill の区切り（1 forward の最大 token 数）。RTX 3060 12GB 実測（E-H42）の既定 2,560（engine の EngineConfig.prefill_chunk_tokens と同じ値）
    prefill_chunk_tokens: StrictInt = Field(default=2560, ge=1)
    ngram: Literal["gpu", "cpu", "nvme"] = "nvme"
    ngram_cache_bytes: StrictInt = Field(default=64 * 1024**2, ge=0)
    ngram_prefetch_tokens: StrictInt = Field(default=256, ge=1)
    # OS page cacheの追加予備枠。基本の余裕はfile_cache_reserve_bytesで別計上する。
    ngram_os_cache_reserve_bytes: StrictInt = Field(default=0, ge=0)
    ngram_memory_budget_bytes: StrictInt = Field(default=2**28, ge=0)
    # 容量の設計検査だけならパスは不要。実行時検査で必須とする。
    nvme_dir: str | None = None
    kv_mode: Literal["k_fp8_v_nvfp4", "bf16"] = "k_fp8_v_nvfp4"
    # E-H15-4 判断 1（2026-11-28）: 既定は GPU（今の実行器は KV を device に置く）。ram_pinned は実行器が未対応なので BLOCK する。
    kv_placement: Literal["ram_pinned", "unified", "gpu"] = "gpu"
    # 明示GPU枠だけを使い、残りはpinned RAM。既定は全KVをRAMに置く保守案。
    kv_gpu_budget_bytes: StrictInt = Field(default=0, ge=0)
    p2t_threshold: float = Field(default=0.015, ge=0, le=1, strict=True)  # 基準閾値（一律指定時。DynamicPolicy と同じ）
    p2t_layer_thresholds: tuple[float, ...] | None = LAYER_THRESHOLDS_14  # E-H34 公式既定: 平均読込み ~14 個/tok の 48 層別閾値（'off' で一律）
    p2t_token_cap: StrictInt = Field(default=96, ge=0, le=480)
    p2t_layer_cap: StrictInt = Field(default=2, ge=0, le=10)
    p2t_prefill_cap: StrictInt = Field(default=8, ge=0, le=512)
    p2t_selection: Literal["refill", "drop"] = "refill"
    allow_legacy_policy: StrictBool = False
    p2t_budget_slots: StrictInt = Field(default=DEFAULT_P2T_BUDGET_SLOTS, ge=MIN_P2T_BUDGET_SLOTS, le=MAX_P2T_BUDGET_SLOTS)

    @field_validator("p2t_layer_thresholds", mode="before")
    @classmethod
    def _validate_layer_thresholds(cls, value: Any) -> tuple[float, ...] | None:
        from vtrino_engine.routed.dynamic_types import parse_layer_thresholds

        return parse_layer_thresholds(value)

    @property
    def dynamic_policy(self) -> Any:
        """設定とroutingが同じvalidatorを使う（循環importを避けて遅延する）。"""
        from vtrino_engine.routed.dynamic_types import DynamicPolicy

        return DynamicPolicy(threshold=self.p2t_threshold, token_cap=self.p2t_token_cap,
                             layer_cap=self.p2t_layer_cap, prefill_cap=self.p2t_prefill_cap,
                             selection=self.p2t_selection, layer_thresholds=self.p2t_layer_thresholds)
    # 2 段 cache（E-H8）: 動的 cache の slot のうち GPU 側に置く数。残りは RAM 側。0 は従来どおり（全 slot を prompt_pool の置き場に置く）。
    p2t_gpu_slots: StrictInt = Field(default=0, ge=0)
    tensor_parallel: StrictInt = 1
    gpu_memory_utilization: float = Field(default=1.0, gt=0, le=1, strict=True)
    max_num_seqs: StrictInt = Field(default=1, ge=1)
    # E-H18 実機（RTX 3060、2026-12-05）: 0.75 では足りなかった。計上より実際の GPU 使用が、短い prompt で 1.19GiB 以上、
    # 7.5K の prefill で 1.8GiB 以上多かった（KV を RAM・GPU slot 1,611 / 1,300 で CUDA OOM）。測った下限 1.8 に 0.2 を足した仮値。
    # 内訳は次の実機で `GET /v1/vtrino/memory` の cuda・cuda_census で取り、項目ごとの計上に置き換える（MLX は別の既定）。
    workspace_reserve_gib: float = Field(default=2.75, ge=0, strict=True)
    turn_store_max_records: StrictInt = Field(default=64, ge=1)
    host_reserve_gib: float = Field(default=0.0, ge=0, strict=True)
    os_reserve_bytes: StrictInt = Field(default=6 * 2**30, ge=0)
    # router: P1s（119,975,680 B）＋D1（51,806,400 B）の配布 safetensors の実 byte の合計（2026-11-16 実測）。
    router_reserve_bytes: StrictInt = Field(default=119_975_680 + 51_806_400, ge=0)
    # DFlash2 drafter（NVFP4）の予約。学習側 production の寸法から計算した NVFP4 の実 bytes（線形 36 本の packed＋scale＋global＋残り BF16）。
    # 旧の 0.32 GiB 固定値（推定）は誤りで、E-H15-3 段 2a で置換した（report-H15-3.md 参照）。
    drafter_reserve_bytes: StrictInt = Field(default=PRODUCTION_DRAFTER_NVFP4_BYTES, ge=0)
    # 容量計算用の投機の block（検証 block の token 数）と drafter の tap 窓（直近の行数）。0 は投機なし。
    # 実行時の block は配布の manifest の drafter 項目から取る（コードに既定値なし）。ここの 8 は許される最大の block で、
    # 容量を保守的に見積もるための値（block 4 の配布でも 8 で計上すれば収まる側に倒れる）。
    # 投機の容量計算用の block（暫定の既定 4。親の判断 4: 最終は 2026-11-17 の事前登録判定で決める）。
    # 容量の予備 slot は (token_cap+48)×B で計上する。実行時の block は配布の manifest の drafter 項目から取る。
    speculative_block: StrictInt = Field(default=4, ge=0)
    drafter_window_rows: StrictInt = Field(default=2048, ge=1)
    io_staging_bytes: StrictInt = Field(default=2**29, ge=0)
    cpu_tile_bytes: StrictInt = Field(default=2**28, ge=0)
    checkpoint_reserve_bytes: StrictInt = Field(default=2**28, ge=0)
    file_cache_reserve_bytes: StrictInt = Field(default=2**29, ge=0)
    extra_reserve_bytes: StrictInt = Field(default=0, ge=0)
    driver_reserve_bytes: StrictInt = Field(default=2**29, ge=0)
    repack_reserve_bytes: StrictInt = Field(default=(2**30 + 9) // 10, ge=0)

    @model_validator(mode="before")
    @classmethod
    def _threshold_override_clears_layer_default(cls, value: Any) -> Any:
        """`p2pr_*` キーを正規化し、`p2t_threshold` だけを既定と異なる値へ明示変更した時は層別表既定を None にする。"""
        if not isinstance(value, Mapping):
            return value
        normalized = _normalize_p2pr_keys(value)
        if ("p2t_threshold" in normalized
                and "p2t_layer_thresholds" not in normalized and normalized["p2t_threshold"] != 0.015):
            return {**normalized, "p2t_layer_thresholds": None}
        return normalized

    @model_validator(mode="before")
    @classmethod
    def _backend_defaults(cls, value: Any) -> Any:
        """MLXで未指定の項目だけを設計既定にする。明示値は一切変更しない。"""
        if not isinstance(value, Mapping) or value.get("backend", "cuda") != "mlx":
            return value
        defaults: dict[str, object] = {
            "prompt_pool": "streamed", "token_active": "gpu", "decode_miss_compute": "gpu",
            "pool_resident_bytes": 9 * 2**30, "pool_gpu_cache_bytes": 0, "kv_placement": "unified",
            "io_staging_bytes": 2**28, "cpu_tile_bytes": 0, "checkpoint_reserve_bytes": (3 * 2**30 + 19) // 20,
            # E-H28: Metal allocator cache 上限（256 MiB）と実測（M2 0.640 GiB）に基づき、部分常駐でも過剰な予約枠を圧縮（−1.35 GiB）
            "workspace_reserve_gib": 0.65, "file_cache_reserve_bytes": 2**28,
            "extra_reserve_bytes": 0, "driver_reserve_bytes": 0, "repack_reserve_bytes": 0,
        }
        if value.get("pool_resident_all") is True:
            defaults.pop("pool_resident_bytes")  # 全部常駐の時は部分常駐の既定を入れない
        return {**defaults, **value}

    @field_validator("tensor_parallel")
    @classmethod
    def _tp_range(cls, value: int) -> int:
        """TP は 1 か 2 のみ。"""
        if value not in (1, 2):
            raise ValueError("tensor_parallel must be 1 or 2")
        return value

    @model_validator(mode="after")
    def _cross_check(self) -> VtrinoSettings:
        """出力上限と device の構文だけを検査する。CUDA の有無などの実行時検査は実行の段で行う（core は torch を読まない）。"""
        if self.max_output_tokens > self.max_total_tokens:
            raise ValueError("max_output_tokens must be ≤ max_total_tokens")
        if self.pool_resident_all and self.pool_resident_bytes is not None:
            raise ValueError("pool_resident_all and pool_resident_bytes cannot be set together (all resident, or partial residency by bytes)")
        if self.p2t_gpu_slots > self.p2t_budget_slots:
            raise ValueError("p2t_gpu_slots must be ≤ p2t_budget_slots (the GPU segment is part of the dynamic cache)")
        if self.kv_placement == "ram_pinned" and self.backend == "mlx":
            # E-H19 7: ram_pinned は torch・CUDA の実行器（resident QSA の kv_host）だけ。MLX は unified なので意味がない
            raise ValueError("BLOCK kv_placement=ram_pinned is for the torch/CUDA executor; MLX uses unified memory")
        if self.kv_gpu_budget_bytes:
            # E-H19 7: ram_pinned は KV の全部を host に置く（GPU に一部を残す枠は未実装）。黙って無視せず BLOCK する。
            raise ValueError("BLOCK kv_gpu_budget_bytes (keeping part of the KV on the GPU) is not implemented; remove it")
        if self.backend == "torch":
            if self.device is None or not _DEVICE_SYNTAX.fullmatch(self.device):
                raise ValueError("backend=torch requires device (cpu or cuda:N)")
        elif self.device is not None:
            raise ValueError(f"device can only be set when backend=torch (backend={self.backend})")
        return self


# 専用backendの実行能力。旧pluginのBF16経路はengineの実装済み能力とは扱わない。
IMPLEMENTED: dict[str, frozenset[object]] = {"backend": frozenset()}
PLANNED: dict[tuple[str, object], str] = {
    ("backend", "cuda"): "CUDA-only executor, CPU W4A16 lane, pinned KV gather",
    ("backend", "mlx"): "MLX-only executor, bounded cache/tile, Metal KV kernel",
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
            raise BlockError(f"config file must be .json, .yaml, or .yml only: {path.name}")
    except (OSError, json.JSONDecodeError, yaml.YAMLError) as exc:
        raise BlockError(f"cannot read config file: {path.name}: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise BlockError("the top level of the config file must be an object (mapping)")
    try:
        return _normalize_p2pr_keys(data)
    except ValueError as exc:
        raise BlockError(f"invalid config: {exc}") from exc


def load_settings(path: Path | None, overrides: Mapping[str, object]) -> VtrinoSettings:
    """設定ファイルを読み、CLI 指定（None 以外）で上書きして検査する。CLI が優先する。"""
    merged: dict[str, Any] = dict(_load_file(path)) if path is not None else {}
    try:
        norm_overrides = _normalize_p2pr_keys({key: value for key, value in overrides.items() if value is not None})
    except ValueError as exc:
        raise BlockError(f"invalid config: {exc}") from exc
    merged.update(norm_overrides)
    try:
        return VtrinoSettings.model_validate(merged)
    except ValidationError as exc:
        details = "; ".join(f"{'.'.join(str(p) for p in e['loc']) or 'settings'}: {e['msg']}" for e in exc.errors())
        raise BlockError(f"invalid config: {details}") from exc


def settings_warnings(settings: VtrinoSettings) -> tuple[str, ...]:
    """BLOCK しない注意事項。262K 超の長さは警告だけで許可する。"""
    messages: list[str] = []
    if settings.max_total_tokens > NATIVE_CONTEXT_LENGTH:
        messages.append(f"max_total_tokens={settings.max_total_tokens} exceeds the original model context length {NATIVE_CONTEXT_LENGTH} (warning only; allowed)")
    return tuple(messages)


def require_supported(settings: VtrinoSettings) -> None:
    """理論上収まっても、専用backendが未実装なら理由を全て列挙して拒否する。

    backend=torch は「backend 未実装」の理由を出さない（device 汎用の torch backend が実装済み）。KV の格納 kernel 等、
    他の未対応の理由は cuda と同じく残す（黙って通さない）。
    """
    reasons: list[str] = []
    if settings.backend == "cuda":
        reasons.append("backend=cuda is not implemented (dedicated model executor, A16 kernel, KV storage, and transfer wiring are incomplete)")
    if settings.backend == "mlx" and settings.kv_mode != "k_fp8_v_nvfp4":
        reasons.append("backend=mlx supports only kv_mode=k_fp8_v_nvfp4 (bf16 is for comparison and is not implemented in MLX)")
    if settings.tensor_parallel != 1:
        reasons.append("tensor_parallel must be 1; multiple GPUs are out of scope")
    if settings.max_num_seqs != 1:
        reasons.append("max_num_seqs must be 1; parallel requests are out of scope")
    if (settings.routed_all == "nvme" or settings.ngram == "nvme") and not settings.nvme_dir:
        reasons.append("NVMe execution requires nvme_dir (not needed for design-capacity calculation alone)")
    if settings.kv_mode == "k_fp8_v_nvfp4" and settings.backend not in ("mlx", "torch"):
        # mlx と torch は KV の格納式（K FP8・V NVFP4）をそれぞれ MLX・torch の演算で実装済み（正しさの版。専用 kernel ではない）。
        # torch は reference の演算（device 上）と E-H14 の常駐 QSA（backends/torch_device/backend.py の kv_append）で行う。
        reasons.append("kv_mode=k_fp8_v_nvfp4 has no storage implementation for this backend (implemented for backend=torch and backend=mlx)")
    if not reasons:
        return
    raise BlockError("BLOCK " + "; ".join(reasons))


__all__ = [
    "DEFAULT_MAX_OUTPUT_TOKENS",
    "DEFAULT_MAX_TOTAL_TOKENS",
    "NATIVE_CONTEXT_LENGTH",
    "VtrinoSettings",
    "load_settings",
    "require_supported",
    "settings_warnings",
]
