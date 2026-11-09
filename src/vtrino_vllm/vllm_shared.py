"""共有 slot 置き場を vLLM の Marlin MoE へ渡す呼出し形（部品B2、CPU・torch のみ・vLLM 非依存）。

- Marlin へは共有置き場 `[slots, ...]` の重みを渡す。`E = w1.size(0)` は slot 数になる（vLLM 0.31.0
  `experts/marlin_moe.py:321`）。
- `global_num_experts` は論理 expert 数（512）を明示する。既定の −1 では `E`（slot 数）が使われ、
  `moe_align_block_size` のバケット数が expert_map の出力（置き場 index）の範囲と食い違う（`marlin_moe.py:334-338`）。
- `expert_map` は層ごとの対応表（論理 512 → 置き場 index、pool 外 −1、int32）。Marlin の
  `moe_align_block_size(..., expert_map, ignore_invalid_experts=True)` は −1 を黙って捨てる（`moe_align_block_size.py:128-165`）。
  そのため、呼出し前に topk が pool 内だけであることを検査する（`check_topk_inside_pool`）。
- `publish` は対応表の値を `copy_` で更新する（アドレス固定。graph は値だけを読む）。

本モジュールは実 kernel を呼ばない。GPU 上の Marlin 呼出しは `runner/moe_runner.py` の差し込み（部品B2 の GPU 検証）で行う。
"""

from __future__ import annotations

from typing import Any

import torch

from vtrino_vllm.errors import BlockError

LOGICAL_EXPERTS = 512
LAYERS = 48


def shared_marlin_call_kwargs(*, expert_map: torch.Tensor, logical_experts: int) -> dict[str, Any]:
    """Marlin 呼出しに渡す共有置き場の引数（global_num_experts と expert_map）を作る。

    expert_map は論理 expert 数の幅・int32 が必要。global_num_experts は論理数で固定する（slot 数で置き換えない）。
    """
    if expert_map.dtype != torch.int32 or expert_map.dim() != 1 or expert_map.shape[0] != logical_experts:
        raise BlockError("BLOCK expert_map は論理 expert 数の幅の int32 1次元が必要（slot 数と取り違えない）")
    return {"global_num_experts": logical_experts, "expert_map": expert_map}


def check_topk_inside_pool(topk_ids: torch.Tensor, expert_map: torch.Tensor) -> None:
    """topk の論理 expert が全て対応表の内側（≥0）であることを検査する。pool 外を含めば BLOCK。

    Marlin は −1 を黙って捨てるため、ここで止めないと pool 外の選択が静かに落ちる。
    """
    if topk_ids.dim() != 2 or topk_ids.dtype not in (torch.int32, torch.int64):
        raise BlockError("BLOCK topk_ids は（token×top-k）の整数テンソルが必要")
    if topk_ids.numel() and (int(topk_ids.min()) < 0 or int(topk_ids.max()) >= expert_map.shape[0]):
        raise BlockError("BLOCK topk_ids が論理 expert 番号の範囲外")
    inside = expert_map[topk_ids.long()] >= 0
    if not bool(inside.all()):
        raise BlockError("BLOCK mask 違反: pool 外の expert が topk に入った（Marlin は黙って捨てるため止める）")


class FakeMarlin:
    """Marlin 呼出しの偽物。引数と呼出し順を記録し、E（w1 の先頭次元）と global_num_experts の整合を検査する。"""

    def __init__(self) -> None:
        """空の記録を作る。"""
        self.calls: list[dict[str, Any]] = []
        self.order: list[str] = []

    def run(self, *, w1: torch.Tensor, expert_map: torch.Tensor, global_num_experts: int) -> None:
        """Marlin の入口の検査。E は w1 の先頭次元、global_num_experts は対応表の幅と一致が必要。"""
        if global_num_experts != expert_map.shape[0]:
            raise BlockError("BLOCK global_num_experts と expert_map の幅が不一致（E と取り違えた呼出し）")
        self.calls.append({"E": int(w1.shape[0]), "global_num_experts": global_num_experts})
        self.order.append("marlin")


class SharedRoutedDispatch:
    """共有置き場の対応表を保持し、forward ごとに「topk 検査 → Marlin 呼出し」の順で行う。"""

    def __init__(self, marlin: FakeMarlin | None, *, logical_experts: int, slots: int) -> None:
        """論理 expert 数と置き場の slot 数を受け取る。対応表は publish まで作らない。

        実 kernel 経路（`vllm_routed`）は `prepare_call` だけを使うため marlin は None でよい。
        """
        if logical_experts <= 0 or slots <= 0:
            raise BlockError("BLOCK 論理 expert 数と slot 数は正が必要")
        self._marlin = marlin
        self._logical = logical_experts
        self._slots = slots
        self._map: torch.Tensor | None = None

    @property
    def map_tensor(self) -> torch.Tensor:
        """現在の対応表（層×論理 expert、int32）。publish 前は BLOCK。"""
        if self._map is None:
            raise BlockError("BLOCK 対応表が未 publish")
        return self._map

    @property
    def map_address(self) -> int:
        """対応表の先頭アドレス（publish 後に変わらないことを検査する）。"""
        return int(self.map_tensor.data_ptr())

    def publish(self, mapping: torch.Tensor) -> None:
        """対応表を値の copy_ で更新する（初回だけ確保）。形と dtype を検査する。"""
        if mapping.dtype != torch.int32 or mapping.dim() != 2 or mapping.shape[1] != self._logical:
            raise BlockError("BLOCK 対応表は（層×論理 expert）の int32 が必要")
        if self._map is None:
            self._map = mapping.clone()
        else:
            if tuple(self._map.shape) != tuple(mapping.shape):
                raise BlockError("BLOCK 対応表の形が変わった（アドレス固定の前提が崩れる）")
            self._map.copy_(mapping)

    def prepare_call(self, *, layer: int, w1: torch.Tensor) -> dict[str, Any]:
        """層 layer の Marlin 呼出し引数（global_num_experts と expert_map）を返す。w1 は置き場の先頭次元が slot 数でなければ BLOCK。"""
        mapping = self.map_tensor
        if not 0 <= layer < mapping.shape[0]:
            raise BlockError("BLOCK 層番号が範囲外")
        if w1.shape[0] != self._slots:
            raise BlockError("BLOCK w1 の先頭次元が置き場の slot 数と不一致")
        return shared_marlin_call_kwargs(expert_map=mapping[layer], logical_experts=self._logical)

    def run(self, *, layer: int, topk_ids: torch.Tensor, w1: torch.Tensor) -> None:
        """層 layer の対応表で topk を検査してから Marlin を呼ぶ（偽の Marlin 用。実経路は prepare_call を使う）。"""
        if self._marlin is None:
            raise BlockError("BLOCK 偽の Marlin が無い dispatch で run を呼んだ（実経路は prepare_call）")
        mapping = self.map_tensor
        check_topk_inside_pool(topk_ids, mapping[layer])
        self._marlin.order.append("check")
        self._marlin.run(w1=w1, **self.prepare_call(layer=layer, w1=w1))
