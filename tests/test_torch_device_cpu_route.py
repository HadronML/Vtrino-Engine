"""CPU 経路（decode）の接続検査（CPU・toy 配布物）。

- 配布の位置表（`ExpertRecord.tensors`）から `ExpertLayout` を作る。全 expert で位置が同じことを検査する。
- 常駐 slot の bases は route の expert の先頭 address。pool 外の expert は file から黙って読まず BLOCK する。
- 接続から計算まで: 常駐 slot の bytes から `cpu_routed_moe`（`NativeMoE.shared()` の routed_moe_raw）を呼び、
  参照 `routed_moe` と一致することを検査する（許容差は test_cpu_native の基準）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tests.test_reference_loader import _write_distribution
from vtrino_engine.backends.base import Geometry, Route
from vtrino_engine.backends.cpu import native
from vtrino_engine.backends.reference.loader import _split_expert
from vtrino_engine.backends.reference.ops import ReferenceBackend
from vtrino_engine.backends.torch_device.cpu_route import bases_from_resident, cpu_routed_moe, layout_from_record
from vtrino_engine.dist.io import read_json
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.resident import ResidentPool
from vtrino_engine.routed.shared_slot import SharedStore
from vtrino_engine.routed.source import ExpertSource, parse_offsets


@pytest.fixture(scope="module")
def moe() -> native.NativeMoE:
    """process で共有する NativeMoE（既定 lib）。test_cpu_native と同じ instance を使う。"""
    if not Path(native.__file__).with_name(native.LIB_NAME).is_file():
        native.build()
    return native.NativeMoE.shared()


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


def _tensor_bank(resident: ResidentPool, layer: int, experts: int) -> dict[int, dict[str, torch.Tensor]]:
    """参照の入力: 常駐 slot の 9 tensor を参照の形（tensor dict）へ写す（loader と同じ位置規則）。"""
    bank: dict[int, dict[str, torch.Tensor]] = {}
    for e in range(experts):
        raw = resident.raw(layer, e)
        assert raw is not None
        bank[e] = _split_expert(layer, e, resident.source.record(layer, e), raw)
    return bank


def test_cpu_route_from_resident_slots_matches_reference(tmp_path: Path, moe: native.NativeMoE) -> None:
    """接続から計算まで: 常駐 slot の bytes から計算した CPU 経路は、同じ入力の参照 routed_moe と一致する。"""
    g = Geometry.toy()
    _write_distribution(tmp_path, g)
    resident, _ = _resident(tmp_path, g)
    resident.switch(np.ones((g.layers, g.experts), dtype=bool))
    gen = torch.Generator().manual_seed(7)
    x = (torch.randn((3, g.hidden), generator=gen) * 0.5).to(torch.bfloat16)
    logits = torch.randn((3, g.experts), generator=gen).to(torch.bfloat16)
    route = ReferenceBackend().route(logits, tuple(range(g.experts)))
    got = cpu_routed_moe(moe, x, route, resident, layer=0, hidden=g.hidden, inter=g.intermediate)
    want = ReferenceBackend().routed_moe(x, route, _tensor_bank(resident, 0, g.experts), {e: e for e in range(g.experts)})
    assert got.shape == x.shape and got.dtype == torch.bfloat16
    # 参照と FP32 の加算順・BF16 丸めだけが違う（test_cpu_native の基準: 寄与の大きさに比例する許容差）。
    assert bool((got.float() - want.float()).abs().max() <= 2e-2 + 2e-2 * want.float().abs().max())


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
    with pytest.raises(BlockError, match="outside the resident pool"):
        bases_from_resident(resident, layer=0, route=route)

