"""CPU 参照 backend（torch CPU、遅くてよい）。

土台の import（パッケージの walk・検査）で torch を読まないよう、ReferenceBackend は属性アクセス時にだけ読み込む。
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vtrino_engine.backends.reference.ops import ReferenceBackend

__all__ = ["ReferenceBackend"]


def __getattr__(name: str) -> Any:
    """ReferenceBackend を要求されたときだけ torch を含む実装を import する。"""
    if name == "ReferenceBackend":
        from vtrino_engine.backends.reference.ops import ReferenceBackend

        return ReferenceBackend
    raise AttributeError(name)
