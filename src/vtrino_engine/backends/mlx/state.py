"""MLX backend の状態 handle（参照 `RefState` と同じ項目。torch を読まない）。

MLX の配列は不変なので、checkpoint は辞書の深いコピーだけで足りる（配列そのものは共有してよい）。
owner・identity・geometry の束縛検査は参照と同じ。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import mlx.core as mx

from vtrino_engine.backends.base import Geometry
from vtrino_engine.backends.handles import StateHandle


@dataclass
class MLXState:
    """単一 sequence の状態。`data` の配列（mx.array）と小さな Python 値（履歴・位置）を持つ。

    会話 boundary の失効用に、書込み世代（conversation_writes）・印（conversation_marks）・epoch を持つ（参照 RefState と同じ規則）。
    """

    cfg: Geometry
    identity: str
    owner: object = field(default_factory=object)
    data: dict[str, object] = field(default_factory=dict)
    frozen: bool = False
    conversation_epoch: int = 0
    conversation_writes: int = 0
    conversation_marks: dict[str, object] = field(default_factory=dict)

    def retire_conversation(self) -> None:
        """会話の印を全て失効させ、epoch を進める（全 KV の退避は起こさない）。"""
        self.conversation_epoch += 1
        self.conversation_writes += 1
        self.conversation_marks.clear()


def check_state(value: StateHandle) -> MLXState:
    """他 backend の状態を拒否する。"""
    if not isinstance(value, MLXState):
        raise TypeError("MLX state handle is required")
    return value


def clone_data(value: Any) -> Any:
    """dict・list・tuple を再帰的にコピーする（配列は不変なので共有する）。"""
    if isinstance(value, dict):
        return {k: clone_data(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clone_data(v) for v in value]
    if isinstance(value, tuple):
        return tuple(clone_data(v) for v in value)
    return value


def state_nbytes(value: object) -> int:
    """状態に含まれる tensor payload の byte 数（参照 `state_nbytes` と同じ定義）。"""
    if isinstance(value, mx.array):
        return int(value.nbytes)
    if isinstance(value, dict):
        return sum(state_nbytes(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(state_nbytes(v) for v in value)
    return 0


__all__ = ["MLXState", "check_state", "clone_data", "state_nbytes"]
