"""動的 cache の型（torch 非依存）。routing の方針（閾値・上限）と、1 呼出しの結果の形だけを持つ。

core の Protocol（backends.base）から参照するため、ここでは torch を import しない。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from vtrino_engine.errors import BlockError

if TYPE_CHECKING:
    from typing import Any as Tensor  # torch（CPU 参照）と numpy（MLX）の双方の配列を受ける。型の名だけ。

Phase = Literal["decode", "prefill"]

LAYERS_COUNT = 48
MAX_TOKEN_CAP = 480  # 1 token の読込み上限は 48 層 × 10（learning の route_threshold と同じ上限）
MAX_LAYER_CAP = 10
MAX_PREFILL_CAP = 512
SELECTIONS = ("refill", "drop")  # 計算する expert の選び方（E-H11、ユーザー決定 2026-11-20）。既定は refill

# E-H34（2026-12-11 ユーザー決定: 平均読込み 14 個/tok の層別閾値）:
# A27/A29 実機 18,040 decode token の層別保持率・読込み量から最適化。
# 低保持率の QSA 層（L03, L15, L23, L31, L39, L43）と直後層を 0.005〜0.010 へ下げ、
# 高保持率層を 0.020〜0.030 へ上げることで、総読込み 13.99 個/tok（一律 0.015 の 15.11 比 −7.4%）で
# 48 層平均保持率 79.78%（一律 0.015: 79.50%）かつ最悪層保持率 75.13%（一律 0.015: 62.63% → +12.5 pt）を両立。
LAYER_THRESHOLDS_14: tuple[float, ...] = (
    0.03, 0.02, 0.015, 0.005, 0.01, 0.01, 0.02, 0.03,        # L00..L07
    0.02, 0.015, 0.02, 0.015, 0.03, 0.02, 0.02, 0.0075,      # L08..L15
    0.0075, 0.02, 0.03, 0.02, 0.015, 0.03, 0.03, 0.0075,     # L16..L23
    0.02, 0.015, 0.02, 0.015, 0.02, 0.02, 0.015, 0.0075,     # L24..L31
    0.0075, 0.015, 0.03, 0.015, 0.015, 0.02, 0.03, 0.0075,   # L32..L39
    0.0075, 0.0075, 0.02, 0.0075, 0.0075, 0.015, 0.015, 0.02,  # L40..L47
)
# Speed-priority opt-in preset (`--fast` / `--p2pr-layer-thresholds fast`):
# Calibrated 48-layer fast thresholds (0.025–0.055, mean 0.0398) derived from 3x scaling of
# LAYER_THRESHOLDS_14 with worst-layer rescue: caps starved high-threshold layers (L00, L01, L12,
# L13, L18, L34 at 0.035; L02, L06, L07, L10, L21, L22, L26, L28, L29, L38 at 0.040) while gently
# raising over-provisioned >84%-retention layers to 0.030 (L03: 0.025).
# Measured on 6-task multi-domain + topic-shift + 2K corpus (~1,500 decode tok vs FP8 1x exact):
#   loads/tok 15.13 -> 3.87 (-74%), mean retention 74.45%, worst layer 60.62% (vs 48.68% naive 3x),
#   KL 0.0848, PPL +4.38% (vs +11.25% at 5x), Top-1 90.2%, Top-5 99.7%.
LAYER_THRESHOLDS_FAST: tuple[float, ...] = (
    0.035, 0.035, 0.04, 0.025, 0.03, 0.03, 0.04, 0.04,        # L00..L07
    0.045, 0.045, 0.04, 0.045, 0.035, 0.035, 0.055, 0.03,     # L08..L15
    0.03, 0.055, 0.035, 0.055, 0.045, 0.04, 0.04, 0.03,       # L16..L23
    0.055, 0.045, 0.04, 0.045, 0.04, 0.04, 0.045, 0.03,       # L24..L31
    0.03, 0.045, 0.035, 0.045, 0.045, 0.045, 0.04, 0.03,      # L32..L39
    0.03, 0.03, 0.055, 0.03, 0.03, 0.045, 0.045, 0.055,       # L40..L47
)
FAST_MODE_THRESHOLD = 0.04
FAST_MODE_TOKEN_CAP = 48
FAST_MODE_LAYER_CAP = 1
LAYER_THRESHOLD_PRESETS: dict[str, tuple[float, ...]] = {
    "14": LAYER_THRESHOLDS_14,
    "fast": LAYER_THRESHOLDS_FAST,
}


def fast_mode_overrides() -> dict[str, Any]:
    """Return `VtrinoSettings` overrides for the opt-in `--fast` speed-priority routing preset."""
    return {
        "p2t_threshold": FAST_MODE_THRESHOLD,
        "p2t_layer_thresholds": LAYER_THRESHOLDS_FAST,
        "p2t_token_cap": FAST_MODE_TOKEN_CAP,
        "p2t_layer_cap": FAST_MODE_LAYER_CAP,
    }

# E-H37: 48 層別 GPU stand-in プリセット（実モデル RTX 3060 48 層個別 KL 感度スキャン＋3 ドメイン汎化検証）。
# - hiq (avg_K=3.00): 感度上位 8 層 K=6・次 8 層 K=4・残 32 層 K=2。3 ドメイン平均 KL=0.01035（均一 K=4 の 0.01285 より −19% 低 KL）。
# - balanced (avg_K=2.67): 構造ベース（4k+2 層＋L00,33,35,37 を K=4・残 K=2）。3 ドメイン平均 KL=0.01459（均一 K=2 の半分以下）。
# - fast (avg_K=2.33): 感度上位 8 層のみ K=4・残 40 層 K=2。3 ドメイン平均 KL=0.01520。
LAYER_STANDIN_HIQ: tuple[int, ...] = (
    4, 2, 2, 2, 2, 2, 2, 2,  # L00..L07
    4, 2, 2, 2, 2, 2, 2, 2,  # L08..L15
    2, 2, 6, 2, 2, 2, 6, 2,  # L16..L23
    2, 2, 4, 2, 2, 4, 6, 2,  # L24..L31
    4, 6, 6, 6, 4, 4, 6, 2,  # L32..L39
    2, 4, 6, 2, 2, 2, 2, 2,  # L40..L47
)
LAYER_STANDIN_BALANCED: tuple[int, ...] = tuple(
    4 if (i % 4 == 2 or i in (0, 33, 35, 37)) else 2 for i in range(LAYERS_COUNT)
)
LAYER_STANDIN_FAST: tuple[int, ...] = (
    2, 2, 2, 2, 2, 2, 2, 2,  # L00..L07
    2, 2, 2, 2, 2, 2, 2, 2,  # L08..L15
    2, 2, 4, 2, 2, 2, 4, 2,  # L16..L23
    2, 2, 2, 2, 2, 2, 4, 2,  # L24..L31
    2, 4, 4, 4, 2, 2, 4, 2,  # L32..L39
    2, 2, 4, 2, 2, 2, 2, 2,  # L40..L47
)
LAYER_STANDIN_PRESETS: dict[str, tuple[int, ...]] = {
    "hiq": LAYER_STANDIN_HIQ,
    "balanced": LAYER_STANDIN_BALANCED,
    "fast": LAYER_STANDIN_FAST,
}


def parse_gpu_standin(value: Any) -> tuple[int, tuple[int, ...] | None]:
    """`--gpu-standin` の指定（0..9 / プリセット名 'hiq'・'balanced'・'fast' / 48 要素カンマ区切り・列）を `(rank, layers)` へ正規化する。"""
    if value is None or value == 0:
        return 0, None
    if isinstance(value, bool):
        raise BlockError("BLOCK --gpu-standin must be an integer 0..9, preset name, or 48 integers")
    if isinstance(value, int):
        if not 0 <= value <= 9:
            raise BlockError(f"BLOCK --gpu-standin must be within [0, 9] (got {value})")
        return value, None
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("", "0", "off", "none"):
            return 0, None
        if text in LAYER_STANDIN_PRESETS:
            return 0, LAYER_STANDIN_PRESETS[text]
        if "," not in text:
            try:
                rank = int(text)
            except ValueError as exc:
                raise BlockError(f"BLOCK --gpu-standin must be 0..9, preset {tuple(LAYER_STANDIN_PRESETS)}, or 48 ints (got {value!r})") from exc
            if not 0 <= rank <= 9:
                raise BlockError(f"BLOCK --gpu-standin must be within [0, 9] (got {rank})")
            return rank, None
        parts = [p.strip() for p in text.split(",")]
        if len(parts) != LAYERS_COUNT:
            raise BlockError(f"BLOCK --gpu-standin layer list must have {LAYERS_COUNT} entries (got {len(parts)})")
        try:
            vals = tuple(int(p) for p in parts)
        except ValueError as exc:
            raise BlockError("BLOCK --gpu-standin layer list contains a non-integer value") from exc
    elif isinstance(value, (list, tuple)):
        if len(value) != LAYERS_COUNT or any(type(v) is not int for v in value):
            raise BlockError(f"BLOCK --gpu-standin layer sequence must have {LAYERS_COUNT} ints")
        vals = tuple(value)
    else:
        raise BlockError("BLOCK --gpu-standin must be 0..9, preset name, or 48 ints")
    if any(not 0 <= v <= 9 for v in vals):
        raise BlockError("BLOCK --gpu-standin per-layer values must be within [0, 9]")
    return 0, vals


def parse_layer_thresholds(value: Any) -> tuple[float, ...] | None:
    """層別閾値の指定（None / 'off' / プリセット名 '14' / 48 要素のカンマ区切り・列）を検証して tuple[float, ...] へ正規化する。"""
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("", "off", "none", "uniform"):
            return None
        if text in LAYER_THRESHOLD_PRESETS:
            return LAYER_THRESHOLD_PRESETS[text]
        parts = [p.strip() for p in text.split(",")]
        if len(parts) != LAYERS_COUNT:
            raise BlockError(f"BLOCK routed layer_thresholds must be a preset {tuple(LAYER_THRESHOLD_PRESETS)} or {LAYERS_COUNT} comma-separated floats")
        try:
            vals = tuple(float(p) for p in parts)
        except ValueError as exc:
            raise BlockError("BLOCK routed layer_thresholds contains a non-numeric value") from exc
    elif isinstance(value, (list, tuple)):
        if len(value) != LAYERS_COUNT:
            raise BlockError(f"BLOCK routed layer_thresholds must have {LAYERS_COUNT} entries (got {len(value)})")
        if any(type(v) not in (int, float) for v in value):
            raise BlockError("BLOCK routed layer_thresholds entries must be numbers")
        vals = tuple(float(v) for v in value)
    else:
        raise BlockError("BLOCK routed layer_thresholds must be None, a preset name, or 48 numbers")
    if any(not math.isfinite(v) or not 0.0 <= v <= 1.0 for v in vals):
        raise BlockError("BLOCK routed layer_thresholds values must be finite numbers in [0, 1]")
    return vals


@dataclass(frozen=True)
class DynamicPolicy:
    """動的 cache の読込み方針。既定は最終の配り方（層別閾値 `LAYER_THRESHOLDS_14`・基準閾値 1.5%・1 token 96・1 層 2・prefill 8・refill）。

    - threshold: full-512 softmax の確率の基準閾値。`layer_thresholds` が None のときに全層一律の閾値として使う。
    - layer_thresholds: 層ごとの閾値（48 要素、既定 `LAYER_THRESHOLDS_14` = 平均読込み ~14 個/tok）。None で全層一律 `threshold`。
    - token_cap: 1 token あたりの読込みの合計上限（全層）。既使用数を含む。
    - layer_cap: 1 層あたりの読込み上限。
    - prefill_cap: prefill の chunk 1 回・1 層あたりに読む cache 外 expert の上限（B_prefill）。
      既定 8 は設計の仮置き（GPU・実測で決める）。
    - selection: 計算する expert の選び方（読込みの決定は両方で同じ）。
      refill（既定、ユーザー決定 2026-11-20）: 使える集合 A = cache ∪ 読込み の中から router の logit 上位 10 個を選び直し、
      その 10 個の logit の softmax を重みにする（legacy と同じ式、学習側 V1-Flash `route_threshold` の refill）。
      drop（比較用、明示時だけ）: 元の top-10 のうち使えない lane を捨てて残りで再正規化する（2026-11-20 までの既定）。
    """

    threshold: float = 0.015  # 基準閾値（一律比較時の既定。層別閾値未設定時に全層へ適用）
    token_cap: int = 96
    layer_cap: int = 2
    prefill_cap: int = 8
    selection: str = "refill"
    layer_thresholds: tuple[float, ...] | None = LAYER_THRESHOLDS_14  # E-H34 公式既定: 平均読込み ~14 個/tok の 48 層別閾値

    def __post_init__(self) -> None:
        """範囲外・bool・非有限値・未知の選択は黙って補正せず BLOCK する。"""
        if type(self.threshold) not in (int, float) or not math.isfinite(self.threshold) or not 0.0 <= self.threshold <= 1.0:
            raise BlockError("BLOCK routed threshold must be a finite value in [0, 1]")
        if self.layer_thresholds is not None:
            if not isinstance(self.layer_thresholds, tuple) or len(self.layer_thresholds) != LAYERS_COUNT:
                raise BlockError(f"BLOCK routed layer_thresholds must be a tuple of {LAYERS_COUNT} floats")
            if any(type(v) not in (int, float) or not math.isfinite(v) or not 0.0 <= v <= 1.0 for v in self.layer_thresholds):
                raise BlockError("BLOCK routed layer_thresholds values must be finite numbers in [0, 1]")
        for name, value, high in (
            ("token_cap", self.token_cap, MAX_TOKEN_CAP),
            ("layer_cap", self.layer_cap, MAX_LAYER_CAP),
            ("prefill_cap", self.prefill_cap, MAX_PREFILL_CAP),
        ):
            if type(value) is not int or not 0 <= value <= high:
                raise BlockError(f"BLOCK routed {name} must be an integer in [0, {high}]")
        if type(self.selection) is not str or self.selection not in SELECTIONS:
            raise BlockError(f"BLOCK routed selection must be one of {SELECTIONS}: {self.selection!r}")

    def threshold_for(self, layer: int) -> float:
        """指定層の実効閾値を返す。`layer_thresholds` 未設定時は一律 `threshold`。"""
        if self.layer_thresholds is None:
            return float(self.threshold)
        if not 0 <= layer < len(self.layer_thresholds):
            raise BlockError(f"BLOCK layer index out of range for layer_thresholds: {layer}")
        return float(self.layer_thresholds[layer])

    def for_layer(self, layer: int) -> DynamicPolicy:
        """指定層の単一閾値へ解決した `DynamicPolicy` を返す（参照・MLX 経路の 1 層呼出し用）。"""
        if self.layer_thresholds is None:
            return self
        return DynamicPolicy(
            threshold=self.threshold_for(layer),
            token_cap=self.token_cap,
            layer_cap=self.layer_cap,
            prefill_cap=self.prefill_cap,
            selection=self.selection,
            layer_thresholds=None,
        )


@dataclass(frozen=True)
class DynamicRoute:
    """1 呼出し（1 層・1 forward の token 群）の routing 結果と観測。token ごとの値は長さ N の tuple。

    - ids・weights: 使う expert（int64 [N,10]）と重み（FP32 [N,10]、和 1）。
      refill: A（cache ∪ 読込み）の logit 上位 10 個（logit の降順）とその softmax。|A| < 10 の残りの lane は A の最小 ID・重み 0。
      drop: 残した lane を和 1 に再正規化。重み 0 の lane は残した最初の lane の ID を指す（既に使う ID のため新しい読込みを起こさない）。
    - added: token ごとに新たに読んだ expert 数（上限・強制救済を含む）。prefill は chunk 単位なので 0。
    - dropped: token ごとの捨てた mass（元の top-10 の正規化 mass のうち使えなかった分。refill では置き換えた分）。
    - forced: token ごとに top-1 を救済で読んだか。
    - hits: token ごとに、元の top-10 のうち cache にあって使った lane 数（refill でも意味は同じ。選び直した lane は含めない）。
    - misses: token ごとに cache に無かった top-10 の lane 数（読込みの候補の母数）。
    - loads: この呼出しで読んだ expert ID（重複なし、昇順）。
    - kept: この呼出しで計算に使った expert ID（重み > 0、重複なし、昇順）。即時の口の touch・追い出しの保護に使う。
    - used_out: token ごとの既使用数（token 上限の累積、decode の次の層へ渡す）。
    - refilled: token ごとに、元の top-10 の外から選び直して計算に使った lane 数（drop は常に 0）。
    """

    ids: Tensor
    weights: Tensor
    added: tuple[int, ...]
    dropped: tuple[float, ...]
    forced: tuple[bool, ...]
    hits: tuple[int, ...]
    misses: tuple[int, ...]
    loads: tuple[int, ...]
    kept: tuple[int, ...]
    used_out: tuple[int, ...]
    refilled: tuple[int, ...]


@dataclass(frozen=True)
class BlockRoute:
    """検証 block（B 位置を 1 回の forward で通す）の 1 層ぶんの routing 結果。DynamicRoute の全項目に加えて以下を持つ。

    - token_loads: token ごとに読む expert（読んだ順。候補の順・救済の top-1 を末尾に含む）。予備 slot と block 末の反映の正本。
    - lanes・lane_probs: token ごとの top-10 の ID と確率（mask 前・512 の softmax）。保持率と観測に使う。
    - keep: token ごとの元の top-10 の lane のうち使える（cache ∪ 見える読込み）lane。
    - retention: token ごとの保持率（この層で残した lane の確率和 ÷ top-10 の確率和）。refill でも意味は同じ。
    - used: token ごとに計算に使う expert（重み > 0）。block 末の使用（LRU の touch）の正本で、並びは touch の順
      （refill は選び直した順＝logit の降順、drop は lane の順）。
    - ids・weights の形は DynamicRoute と同じ [B, 10]。
    """

    ids: Tensor
    weights: Tensor
    added: tuple[int, ...]
    dropped: tuple[float, ...]
    forced: tuple[bool, ...]
    hits: tuple[int, ...]
    misses: tuple[int, ...]
    loads: tuple[int, ...]
    kept: tuple[int, ...]
    used_out: tuple[int, ...]
    refilled: tuple[int, ...]
    token_loads: tuple[tuple[int, ...], ...]
    lanes: tuple[tuple[int, ...], ...]
    lane_probs: tuple[tuple[float, ...], ...]
    keep: tuple[tuple[bool, ...], ...]
    retention: tuple[float, ...]
    used: tuple[tuple[int, ...], ...]
