"""P2T の pool mask を vLLM の MoE 経路に差し込むための、vLLM 非依存の中核（torch・CPU で検査できる部分）。

差し込み位置（vLLM 0.31.0、`model_executor/layers/fused_moe/runner/moe_runner.py`）:
- `_forward_impl` の gate 出力（`router_logits`、:906-910）の直後・`_apply_quant_method`（:915）の前で、
  logits の pool 外を -inf にする。monolithic（`forward_monolithic`）と modular（`router.select_experts`、:626）
  の両経路が `router_logits` を経由するため、この1か所で両方を覆う。
- 正式な拡張点では足りない: `custom_routing_function` は Qwen4Exp が渡していない（`qwen3_next.py:227` は
  renormalize のみ）。gate の出力へ正式に差し込む hook は無い。よって `moe_runner.py` の SHA 検査付きの
  上書きが要る（`vtrino_vllm.patches.PATCH_TARGETS` に登録。不一致は起動時に BLOCK）。

CUDA graph との両立:
- mask は device 上の bool tensor `[layers, experts]` として確保し、graph の中ではその値だけを読む。
- pool が変わるときは graph の外で `copy_` により in-place 更新する。graph は tensor のアドレスを捕まえるので、
  値の更新は再キャプチャを要しない。pool の形（layers×experts）は固定。
- 差分更新（B 部品の slot 入替え）は別部品。ここでは全体の in-place 更新だけを行う。

バッチの制限（初回）:
- 同時に走る request は1件、または全 request が同じ pool を共有する場合だけ許す。
- 違反は BLOCK（request ごとに別の pool を1つの mask へ入れると、他 request の expert を誤って許すため）。
- 後で外すには、request 単位の mask（`[requests, layers, experts]` の行を `req_index` で引く）へ広げ、
  logits の行ごとに所有 request の mask を掛ける。その際、attention の batch 順と `req_index` の対応を
  `prepare_inputs` の `req_ids` から固定する（部品 B/D の設計と合わせる）。
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from vtrino_vllm.errors import BlockError

LAYERS = 48
EXPERTS = 512


@dataclass(frozen=True)
class PoolKey:
    """pool の同一性。request ID と、prefill／decode の別（phase）を持つ。"""

    request_id: str
    phase: str


class PoolMask:
    """1つの pool（layers×experts の bool）を device 上に持つ。形は固定、値だけ更新する。"""

    def __init__(self, device: torch.device | str, *, layers: int = LAYERS, experts: int = EXPERTS) -> None:
        """既定 48×512 の all-False の mask を確保する（pool 未設定は全 expert 禁止ではなく、使用時に BLOCK）。"""
        self.layers, self.experts = layers, experts
        self.device = torch.device(device)
        self._mask = torch.zeros((layers, experts), dtype=torch.bool, device=self.device)
        self._owner: PoolKey | None = None

    @property
    def tensor(self) -> torch.Tensor:
        """graph から読まれる device tensor 本体（アドレスは固定）。"""
        return self._mask

    @property
    def owner(self) -> PoolKey | None:
        """現在の pool の所有者。未設定なら None。"""
        return self._owner

    def set_pool(self, pool: torch.Tensor, owner: PoolKey) -> None:
        """graph の外で呼ぶ in-place 更新。形・dtype・層別の K 下限を検査してから書く。"""
        if pool.shape != (self.layers, self.experts) or pool.dtype != torch.bool:
            raise BlockError(f"BLOCK pool は {self.layers}×{self.experts} の bool が必要: {tuple(pool.shape)} {pool.dtype}")
        if bool((pool.sum(dim=1) < 10).any()):
            raise BlockError("BLOCK 層の K（最低10本）を満たさない pool")
        self._mask.copy_(pool.to(self.device))
        self._owner = owner

    def clear(self) -> None:
        """pool を解放する。以後の apply は BLOCK（黙って全許可・全禁止にしない）。"""
        self._mask.zero_()
        self._owner = None


def apply_pool(logits: torch.Tensor, mask: PoolMask, layer: int) -> torch.Tensor:
    """pool 外の logit を -inf にする（top-k の前）。pool 未設定なら BLOCK。

    logits は (tokens, experts)。gate 出力と同じ dtype を保つ。
    """
    if mask.owner is None:
        raise BlockError("BLOCK pool 未設定の request に mask を掛けようとした")
    if logits.dim() != 2 or logits.shape[1] != mask.experts:
        raise BlockError(f"BLOCK logits は (tokens, {mask.experts}) が必要")
    if not 0 <= layer < mask.layers:
        raise BlockError("BLOCK layer 番号が範囲外")
    allowed = mask.tensor[layer]
    return logits.masked_fill(~allowed.unsqueeze(0), float("-inf"))


def check_single_pool(keys: list[PoolKey]) -> PoolKey | None:
    """同時 batch の request の pool を検査する（初回の制限）。

    1件、または全 request が同じ key（同じ request・同じ phase）の場合だけ通す。
    複数の異なる pool が混ざる batch は BLOCK（1つの mask では表せないため）。
    空 batch は None を返す。
    """
    if not keys:
        return None
    first = keys[0]
    if any(k != first for k in keys[1:]):
        raise BlockError("BLOCK 同時 batch に異なる pool が混在（初回は1 request または同一 pool のみ）")
    return first
