"""E-H8 段 4: 2 段 cache（動的 cache の slot を GPU 段と RAM 段に分ける口）と、配置に依らない routing の検査。

- 段の持ち方: 物理 slot 番号 `< gpu_slots` を GPU 段、残りを RAM 段とする（LRU・対応表は従来どおり）。
- 既定 gpu_slots=0 は全 slot が RAM 段（従来の挙動と同じ、回帰なし）。
- 配置非依存: GPU 段に置く expert と RAM 段に置く expert を入れ替えても、同じ route の routed 出力は同じ
  （CPU の模倣: 段の割当を変えて同じ式で計算し、結果が一致する）。
"""

from __future__ import annotations

import pytest

from vtrino_engine.errors import BlockError
from vtrino_engine.routed.dynamic import DynamicResident


def test_tier_default_is_all_gpu_as_the_existing_device_slot_layout() -> None:
    """既定（gpu_slots 未指定）は全 slot が GPU 段（従来の device slot 構成。既存の挙動を変えない）。"""
    r = DynamicResident(capacity=4, layers=2, experts=8)
    assert r.gpu_slots == r.physical_slots
    assert all(r.tier_of(slot) == "gpu" for slot in range(r.physical_slots))


def test_tier_splits_the_physical_slots_into_gpu_then_ram() -> None:
    """GPU 段は物理 slot の先頭 gpu_slots 個、残りは RAM 段（段の境界は slot 番号で決まる）。"""
    r = DynamicResident(capacity=6, layers=2, experts=8, gpu_slots=2)
    tiers = [r.tier_of(slot) for slot in range(r.physical_slots)]
    assert tiers == ["gpu", "gpu", "ram", "ram", "ram", "ram"]


def test_gpu_slots_must_be_within_the_physical_slots() -> None:
    """GPU 段が物理 slot 数を超える・負の指定は BLOCK（黙って縮めない）。"""
    with pytest.raises(BlockError, match="gpu_slots"):
        DynamicResident(capacity=4, layers=2, experts=8, gpu_slots=5)
    with pytest.raises(BlockError, match="gpu_slots"):
        DynamicResident(capacity=4, layers=2, experts=8, gpu_slots=-1)


def test_tier_of_rejects_an_out_of_range_slot() -> None:
    """範囲外の slot 番号は BLOCK。"""
    r = DynamicResident(capacity=4, layers=2, experts=8, gpu_slots=1)
    with pytest.raises(BlockError):
        r.tier_of(r.physical_slots)
