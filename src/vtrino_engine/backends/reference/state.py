"""CPU 参照 backend の状態 handle と検査。共通側へ公開する形は不透明 handle のみ。"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import torch
from torch import Tensor

from vtrino_engine.backends.base import Geometry
from vtrino_engine.backends.handles import StateHandle, TensorHandle


def check_tensor(value: TensorHandle, name: str, device: torch.device | None = None) -> Tensor:
    """指定 device（既定 CPU）の有限 tensor だけを受理する。別 backend・別 device の handle は拒否する。"""
    expected = torch.device("cpu") if device is None else device
    if not isinstance(value, Tensor) or value.device != expected:
        raise TypeError(f"{name}: {'CPU' if expected.type == 'cpu' else str(expected)} tensor handle is required")
    if value.is_floating_point() and not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name}: non-finite value")
    return value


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
