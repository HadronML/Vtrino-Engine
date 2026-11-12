"""CPU 経路（decode）の接続検査（CPU・toy 配布物）。`NativeMoE`（C kernel）は作らない。

- 配布の位置表（`ExpertRecord.tensors`）から `ExpertLayout` を作る。全 expert で位置が同じことを検査する。
- 常駐 slot の bases は route の expert の先頭 address。pool 外の expert は file から黙って読まず BLOCK する。
- raw 経路の計算そのもの（参照とビット一致）は `tests/test_cpu_native.py::test_raw_slot_path_equals_tensor_path` が検査する。
  `NativeMoE` は process で1つだけ（`native.py` の `_created`）のため、この検査ファイルでは作らない。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tests.test_reference_loader import _write_distribution
from vtrino_engine.backends.base import Geometry, Route
from vtrino_engine.backends.torch_device.cpu_route import bases_from_resident, layout_from_record
from vtrino_engine.dist.io import read_json
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.resident import ResidentPool
from vtrino_engine.routed.shared_slot import SharedStore
from vtrino_engine.routed.source import ExpertSource, parse_offsets


def _resident(root: Path, g: Geometry) -> tuple[ResidentPool, ExpertSource]:
    table = parse_offsets(read_json(root / "routed" / "expert-offsets.json"), layers=g.layers, experts=g.experts, tensors_per_expert=9)
    source = ExpertSource(root, table)
    return ResidentPool(source, SharedStore(slots=g.layers * g.experts, layers=g.layers, experts=g.experts, min_k=10)), source


def test_layout_is_the_same_for_every_expert(tmp_path: Path) -> None:
    """配布の位置表から作る ExpertLayout は、全 expert で同じ 9 tensor の位置を持つ。"""
    g = Geometry.toy()
    _write_distribution(tmp_path, g)
    resident, _ = _resident(tmp_path, g)
    layout = layout_from_record(resident.source.record(0, 0), hidden=g.hidden, inter=g.intermediate)
    for expert in range(1, g.experts):
        other = layout_from_record(resident.source.record(0, expert), hidden=g.hidden, inter=g.intermediate)
        assert np.array_equal(layout.offsets, other.offsets)
        assert layout.nbytes == other.nbytes


def test_bases_point_at_resident_slots_and_zero_outside_the_route(tmp_path: Path) -> None:
    """bases は route の expert の常駐 slot の先頭 address。route に無い expert は 0（参照しない）。"""
    g = Geometry.toy()
    _write_distribution(tmp_path, g)
    resident, _ = _resident(tmp_path, g)
    resident.switch(np.ones((g.layers, g.experts), dtype=bool))
    ids = torch.tensor([list(range(g.top_k))], dtype=torch.int64)
    route = Route(ids, torch.full((1, g.top_k), 0.1, dtype=torch.float32))
    bases = bases_from_resident(resident, layer=0, route=route)
    assert bases.dtype == np.uint64 and bases.shape == (g.experts,)
    for expert in range(g.top_k):
        raw = resident.raw(0, expert)
        assert raw is not None and int(bases[expert]) == raw.ctypes.data
    assert int(bases[g.experts - 1]) == 0


def test_expert_outside_the_resident_pool_is_blocked_not_read_from_file(tmp_path: Path) -> None:
    """pool 外の expert は file から黙って読まず、bases を作る段で理由付きに BLOCK する。"""
    g = Geometry.toy()
    _write_distribution(tmp_path, g)
    resident, _ = _resident(tmp_path, g)
    pool = np.zeros((g.layers, g.experts), dtype=bool)
    pool[0, :10] = True  # 層 0 は K 下限 10 を満たす（残りの expert は pool 外）
    pool[1:, :] = True
    resident.switch(pool)
    ids = torch.tensor([[g.experts - 1] + list(range(g.top_k - 1))], dtype=torch.int64)
    route = Route(ids, torch.full((1, g.top_k), 1.0 / g.top_k, dtype=torch.float32))
    with pytest.raises(BlockError, match="常駐 pool の外"):
        bases_from_resident(resident, layer=0, route=route)

