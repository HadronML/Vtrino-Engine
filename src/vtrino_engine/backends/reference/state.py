"""CPU 参照 backend の状態 handle と検査。共通側へ公開する形は不透明 handle のみ。"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import torch
from torch import Tensor

from vtrino_engine.backends.base import Geometry
from vtrino_engine.backends.handles import StateHandle, TensorHandle
from vtrino_engine.errors import BlockError


def check_tensor(value: TensorHandle, name: str, device: torch.device | None = None) -> Tensor:
    """指定 device（既定 CPU）の有限 tensor だけを受理する。別 backend・別 device の handle は拒否する。"""
    expected = torch.device("cpu") if device is None else device
    if not isinstance(value, Tensor) or value.device != expected:
        raise TypeError(f"{name}: {'CPU' if expected.type == 'cpu' else str(expected)} tensor handle is required")
    if value.is_floating_point() and not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name}: non-finite value")
    return value


def check_handle(value: TensorHandle, name: str, device: torch.device | None = None) -> Tensor:
    """型と device だけを検査する（有限検査は含まない）。device 経路の計算で、有限検査を `FiniteGuard` へ回すために使う。"""
    expected = torch.device("cpu") if device is None else device
    if not isinstance(value, Tensor) or value.device != expected:
        raise TypeError(f"{name}: {'CPU' if expected.type == 'cpu' else str(expected)} tensor handle is required")
    return value



class FiniteGuard:
    """device 経路の有限検査を、計算中に同期させずに積む。

    `check` は device 上の `isfinite().all()` を累積フラグ（device の bool）へ OR するだけで、host へ読み出さない。
    `flush`（forward の終わり）で 1 回だけ host へ読み、非有限が一つでもあれば BLOCK する。
    検査点の名前は積んだ順に保持し、BLOCK の本文に出す（どの検査点で非有限かを debug で特定する）。
    flush の後は状態を消す（次の forward へ持ち越さない）。
    """

    def __init__(self) -> None:
        """空の累積状態を作る。"""
        self._sites: list[str] = []
        self._bad: list[Tensor] = []

    def check(self, value: Tensor, site: str) -> Tensor:
        """値を返す（同じ tensor）。浮動小数でなければ何もしない。非有限の判定だけを累積へ積む。"""
        if not value.is_floating_point():
            return value
        bad = (~torch.isfinite(value)).any()
        self._bad.append(bad)
        self._sites.append(site)
        return value

    def flush(self) -> None:
        """積んだ検査を 1 回の取り出しで判定する。非有限なら BLOCK（検査点の名前を出す）。状態は消す。"""
        bad, sites = self._bad, self._sites
        self._bad, self._sites = [], []
        if not bad:
            return
        flags = torch.stack(bad).to("cpu").tolist()  # 1 回の取り出し（検査点ごとの同期を作らない）
        hits = [s for s, f in zip(sites, flags, strict=True) if f]
        if hits:
            raise BlockError(f"BLOCK non-finite value at {len(hits)} site(s): {', '.join(hits[:8])}")



@dataclass
class RefState:
    """単一 sequence の状態。owner と identity で checkpoint の束縛を検査する。"""

    cfg: Geometry
    identity: str
    owner: object = field(default_factory=object)
    data: dict[str, object] = field(default_factory=dict)
    frozen: bool = False


def check_state(value: StateHandle) -> RefState:
    """他 backend の状態を拒否する。"""
    if not isinstance(value, RefState):
        raise TypeError("CPU reference state handle is required")
    return value


def clone_data(data: dict[str, object]) -> dict[str, object]:
    """checkpoint と作業状態を分離する深いコピー。"""
    return copy.deepcopy(data)


def state_nbytes(value: object) -> int:
    """状態に含まれる tensor payload の byte 数。"""
    if isinstance(value, Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(state_nbytes(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(state_nbytes(v) for v in value)
    return 0
