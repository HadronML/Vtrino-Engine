"""hybrid routed の検査（CPU・toy）: decode（CPU 経路）と prefill（device 経路）が、参照 routed_moe と同じ値を返す。

- 経路は token 数で決まる（hybrid.select_route）。どちらを使ったかは呼出しごとに記録する（silent fallback 禁止）。
- device 経路は、CPU の packed bytes を staging（上限付きの tile）から device へ送り、device 上で NVFP4 を復元して
  BF16 で積和する。expert の加算順は参照と同じ logical ID 昇順（FP32）。
- CPU で検査できるのは「経路の選択・記録・tile 分割・数値（参照との一致）」。転送の実時間と GPU の数値は gpu-pending。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tests.conftest import ensure_native_moe_lib
from tests.test_reference_loader import _write_distribution
from vtrino_engine.backends.base import Geometry
from vtrino_engine.backends.reference.ops import ReferenceBackend
from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
from vtrino_engine.backends.torch_device.hybrid import HybridPolicy, select_route
from vtrino_engine.dist.io import read_json
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.resident import ResidentPool
from vtrino_engine.routed.shared_slot import SharedStore
from vtrino_engine.routed.source import ExpertSource, parse_offsets


def _resident(root: Path, g: Geometry) -> ResidentPool:
    table = parse_offsets(read_json(root / "routed" / "expert-offsets.json"), layers=g.layers, experts=g.experts, tensors_per_expert=9)
    source = ExpertSource(root, table)
    return ResidentPool(source, SharedStore(slots=g.layers * g.experts, layers=g.layers, experts=g.experts, min_k=10))


def test_route_selection_is_by_token_count_and_is_explicit() -> None:
    """経路は token 数だけで決まり、0 token と不正なしきい値は BLOCK する（黙って既定に落とさない）。"""
    policy = HybridPolicy(device_min_tokens=16)
    assert select_route(1, policy) == "cpu"
    assert select_route(15, policy) == "cpu"
    assert select_route(16, policy) == "device"
    with pytest.raises(BlockError, match="integer ≥ 1"):
        select_route(0, policy)
    with pytest.raises(BlockError, match="positive integer"):
        HybridPolicy(device_min_tokens=0)


def test_device_path_tiles_are_bounded_and_ordered() -> None:
    """device 経路の tile は staging の上限（expert 数）以下で、expert ID 昇順に分ける（決定的）。"""
    from vtrino_engine.backends.torch_device.backend import expert_tiles

    tiles = expert_tiles([7, 3, 9, 1, 5], tile=2)
    assert tiles == [[1, 3], [5, 7], [9]]
    assert all(len(t) <= 2 for t in tiles)
    with pytest.raises(BlockError, match="positive"):
        expert_tiles([1], tile=0)


@pytest.mark.parametrize("tokens", [1, 3, 16])
def test_hybrid_routed_matches_reference_for_both_paths(tmp_path: Path, tokens: int) -> None:
    """1 token（CPU 経路）と 16 token（device 経路）の両方で、参照 routed_moe と一致する（許容差は参照の丸め差）。"""
    if tokens < 16:
        ensure_native_moe_lib()
    g = Geometry.toy()
    _write_distribution(tmp_path, g)
    resident = _resident(tmp_path, g)
    resident.switch(np.ones((g.layers, g.experts), dtype=bool))
    from vtrino_engine.backends.reference.loader import _split_expert

    bank = {}
    for e in range(g.experts):
        raw = resident.raw(0, e)
        assert raw is not None
        bank[e] = _split_expert(0, e, resident.source.record(0, e), raw)
    gen = torch.Generator().manual_seed(11)
    x = (torch.randn((tokens, g.hidden), generator=gen) * 0.5).to(torch.bfloat16)
    logits = torch.randn((tokens, g.experts), generator=gen).to(torch.bfloat16)
    route = ReferenceBackend().route(logits, tuple(range(g.experts)))
    want = ReferenceBackend().routed_moe(x, route, bank, {e: e for e in range(g.experts)})

    dev = TorchDeviceBackend("cpu", policy=HybridPolicy(device_min_tokens=16))
    dev.attach_residency(resident)
    got = dev.routed_moe_hybrid(x, route, layer=0)
    assert got.route == select_route(tokens, HybridPolicy(device_min_tokens=16))  # 経路を記録する
    assert got.output.shape == x.shape and got.output.dtype == torch.bfloat16
    diff = (got.output.float() - want.float()).abs()
    assert bool((diff <= 2e-2 + 2e-2 * want.float().abs()).all())
