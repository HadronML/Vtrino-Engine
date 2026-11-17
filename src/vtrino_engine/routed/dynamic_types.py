"""動的 cache の型（torch 非依存）。routing の方針（閾値・上限）と、1 呼出しの結果の形だけを持つ。

core の Protocol（backends.base）から参照するため、ここでは torch を import しない。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from vtrino_engine.errors import BlockError

if TYPE_CHECKING:
    from typing import Any as Tensor  # torch（CPU 参照）と numpy（MLX）の双方の配列を受ける。型の名だけ。

Phase = Literal["decode", "prefill"]

MAX_TOKEN_CAP = 480  # 1 token の読込み上限は 48 層 × 10（learning の route_threshold と同じ上限）
MAX_LAYER_CAP = 10
MAX_PREFILL_CAP = 512


@dataclass(frozen=True)
class DynamicPolicy:
    """動的 cache の読込み方針。既定は決定 2026-11-15〜16 の値（閾値 0.5%、1 token 16、1 層 2）。

    - threshold: full-512 softmax の確率の閾値。cache に無い top-10 の expert を、これ以上なら読む候補にする。
    - token_cap: 1 token あたりの読込みの合計上限（全層）。既使用数を含む。
    - layer_cap: 1 層あたりの読込み上限。
    - prefill_cap: prefill の chunk 1 回・1 層あたりに読む cache 外 expert の上限（B_prefill）。
      既定 8 は設計の仮置き（GPU・実測で決める）。
    """

    threshold: float = 0.005
    token_cap: int = 16
    layer_cap: int = 2
    prefill_cap: int = 8

    def __post_init__(self) -> None:
        """範囲外・bool・非有限値は黙って補正せず BLOCK する。"""
        if type(self.threshold) not in (int, float) or not math.isfinite(self.threshold) or not 0.0 <= self.threshold <= 1.0:
            raise BlockError("BLOCK routed threshold must be a finite value in [0, 1]")
        for name, value, high in (
            ("token_cap", self.token_cap, MAX_TOKEN_CAP),
            ("layer_cap", self.layer_cap, MAX_LAYER_CAP),
            ("prefill_cap", self.prefill_cap, MAX_PREFILL_CAP),
        ):
            if type(value) is not int or not 0 <= value <= high:
                raise BlockError(f"BLOCK routed {name} must be an integer in [0, {high}]")


@dataclass(frozen=True)
class DynamicRoute:
    """1 呼出し（1 層・1 forward の token 群）の routing 結果と観測。token ごとの値は長さ N の tuple。

    - ids・weights: 使う expert（int64 [N,10]）と重み（FP32 [N,10]、残した lane を和 1 に正規化）。重み 0 の lane は
      残した最初の lane の ID を指す（既に使う ID のため新しい読込みを起こさない）。
    - added: token ごとに新たに読んだ expert 数（上限・強制救済を含む）。prefill は chunk 単位なので 0。
    - dropped: token ごとの捨てた mass（元の top-10 の正規化 mass のうち残らなかった分）。
    - forced: token ごとに top-1 を救済で読んだか。
    - hits: token ごとに cache にあって使った expert 数。
    - misses: token ごとに cache に無かった top-10 の lane 数（読込みの候補の母数）。
    - loads: この呼出しで読んだ expert ID（重複なし、昇順）。
    - kept: この呼出しで使った expert ID（重複なし、昇順）。
    - used_out: token ごとの既使用数（token 上限の累積、decode の次の層へ渡す）。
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


@dataclass(frozen=True)
class BlockRoute:
    """検証 block（B 位置を 1 回の forward で通す）の 1 層ぶんの routing 結果。DynamicRoute の全項目に加えて以下を持つ。

    - token_loads: token ごとに読む expert（読んだ順。候補の順・救済の top-1 を末尾に含む）。予備 slot と block 末の反映の正本。
    - lanes・lane_probs: token ごとの top-10 の ID と確率（mask 前・512 の softmax）。block 末の使用（touch）の順と判定に使う。
    - retention: token ごとの保持率（この層で残した lane の確率和 ÷ top-10 の確率和）。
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
    token_loads: tuple[tuple[int, ...], ...]
    lanes: tuple[tuple[int, ...], ...]
    lane_probs: tuple[tuple[float, ...], ...]
    keep: tuple[tuple[bool, ...], ...]
    retention: tuple[float, ...]
