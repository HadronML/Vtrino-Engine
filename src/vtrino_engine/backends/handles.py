"""共通層が中身を参照しない計算・状態 handle。"""

from collections.abc import Mapping
from typing import Protocol


class TensorHandle(Protocol):
    """backend 所有の tensor。不透明であり共通手順から演算・添字アクセスしない。"""


class StateHandle(Protocol):
    """backend 所有の可変状態。共通側は snapshot/restore 操作だけで扱う。"""


Weights = Mapping[str, TensorHandle]
