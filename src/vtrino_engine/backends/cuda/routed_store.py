"""routed の共有置き場（kernel 形式の領域ごと）と、その転送の束ね（部品B4から切出し、torch依存）。

- 置き場は領域（w13 weight・scale・global 等）ごとに `CopyChild` を1つ持つ。各子は `slots` 個の slot を持つ。
- 1 expert の転送は、6領域の子へ領域の byte 範囲を分けて copy する。record・done・synchronize は全子に適用する。
- 子の型は CUDA（`CudaCopyBackend`）か CPU の代用（`FakeCopyBackend`）。ここでは型と規則だけを持つ。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Protocol

import torch

from vtrino_engine.backends.cuda.routed_layout import Region
from vtrino_engine.errors import BlockError


class CopyChild(Protocol):
    """領域1つの置き場の転送 backend（`transfer_runner.CopyBackend` と同じ規則に synchronize を足す）。"""

    address: int

    def copy(self, slot: int, payload: bytes) -> None:
        """slot へ payload を発行する（非同期の可能性がある）。"""
        ...

    def record(self) -> None:
        """ここまでの copy の完了 event を記録する。"""
        ...

    def done(self) -> bool:
        """直近の event が完了したか（ブロックしない）。"""
        ...

    def synchronize(self) -> None:
        """直近の event の完了を待つ（graph の外・pool 切替えの境界でのみ使う）。"""
        ...


class RegionStore:
    """領域ごとの子を束ねた共有置き場。payload は expert 単位の kernel 形式の byte 列。"""

    def __init__(self, regions: Sequence[Region], slots: int, make_child: Callable[[int, int], CopyChild]) -> None:
        """領域の並びが連続であることと slot 数の正を検査し、領域ごとの子を作る。"""
        if slots <= 0 or not regions:
            raise BlockError("BLOCK shared store slot count and regions must be positive")
        cursor = 0
        for region in regions:
            if region.offset != cursor or region.nbytes <= 0:
                raise BlockError(f"BLOCK regions are not contiguous: {region.name}")
            cursor += region.nbytes
        self.regions: tuple[Region, ...] = tuple(regions)
        self.slots = slots
        self.payload_bytes = cursor
        self._children: tuple[CopyChild, ...] = tuple(make_child(slots, region.nbytes) for region in regions)
        self.address: int = self._children[0].address

    def child(self, name: str) -> CopyChild:
        """領域名の子を返す。未知の名前は BLOCK。"""
        for region, child in zip(self.regions, self._children, strict=True):
            if region.name == name:
                return child
        raise BlockError(f"BLOCK unknown region: {name}")

    def copy(self, slot: int, payload: bytes) -> None:
        """expert 1つ分の payload を領域ごとに分けて各子へ発行する。長さが一致しなければ BLOCK。"""
        if not 0 <= slot < self.slots:
            raise BlockError("BLOCK slot number out of range")
        if len(payload) != self.payload_bytes:
            raise BlockError(f"BLOCK payload byte count does not match the total of regions: {len(payload)} != {self.payload_bytes}")
        for region, child in zip(self.regions, self._children, strict=True):
            child.copy(slot, payload[region.offset : region.offset + region.nbytes])

    def record(self) -> None:
        """全子に完了 event を記録する。"""
        for child in self._children:
            child.record()

    def done(self) -> bool:
        """全子の event が完了したか。"""
        return all(child.done() for child in self._children)

    def synchronize(self) -> None:
        """全子の event の完了を待つ。"""
        for child in self._children:
            child.synchronize()

    def torch_view(self, name: str) -> torch.Tensor:
        """領域の torch view（slots, *shape）。CUDA 子の buffer（uint8）から作る。CPU の代用子では BLOCK する。"""
        region = next((r for r in self.regions if r.name == name), None)
        if region is None:
            raise BlockError(f"BLOCK unknown region: {name}")
        buffer: Any = getattr(self.child(name), "buffer", None)
        if not isinstance(buffer, torch.Tensor):
            raise BlockError(f"BLOCK region {name} has no torch buffer (CPU stand-in)")
        if region.shape == (1,):
            # global scale は expert ごとに1値（vLLM の g1_alphas 等は expert 軸だけを持つ）。
            return buffer.view(region.dtype).reshape((self.slots,))
        return buffer.view(region.dtype).reshape((self.slots, *region.shape))
