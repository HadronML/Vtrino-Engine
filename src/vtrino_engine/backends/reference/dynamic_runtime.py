"""動的 cache の実行時の口（CPU 参照・torch 版の routing を結ぶ層）。

本体は torch 非依存の `vtrino_engine.routed.dynamic_runtime.DynamicRouting`。ここでは routing 関数に torch の
`dynamic_route`（学習側 route_threshold と同じ式の正本）を渡す。既存の呼出し（`DynamicRouting(resident, policy, ...)`）は変えない。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from vtrino_engine.backends.reference.dynamic_block_route import block_route as _torch_block_route
from vtrino_engine.backends.reference.dynamic_route import dynamic_route as _torch_route
from vtrino_engine.routed import dynamic_runtime as _core
from vtrino_engine.routed.dynamic import DynamicResident
from vtrino_engine.routed.dynamic_types import DynamicPolicy

LAYERS = _core.LAYERS
EXPERTS = _core.EXPERTS
DynamicStats = _core.DynamicStats


class DynamicRouting(_core.DynamicRouting):
    """torch の routing（`dynamic_route`・検証 block は `dynamic_block_route.block_route`）を使う動的 cache の口。挙動は core と同じ。"""

    def __init__(self, resident: DynamicResident, policy: DynamicPolicy, *, expert_bytes: int = 0,
                 overlap: str = "sync", transfers: Any = None, reads: Callable[[], dict[str, int]] | None = None) -> None:
        """core と同じ引数。routing 関数は torch の `dynamic_route`（検証 block は `block_route`）に固定する。"""
        super().__init__(resident, policy, route_fn=_torch_route, expert_bytes=expert_bytes, overlap=overlap,
                         transfers=transfers, reads=reads, block_route_fn=_torch_block_route)



__all__ = ["EXPERTS", "LAYERS", "DynamicRouting", "DynamicStats"]
