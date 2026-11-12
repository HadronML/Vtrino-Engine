"""ユニファイド経路（部品B の 3）: slot を作らず、routed 全部を1つの device tensor から読む。

- 対応表は恒等（論理 expert 番号をそのまま使う）。slot 写像を持たない。
- 選択の制限は pool の mask だけ（共通poolと同じ形・同じ K 下限）。
- CPU で作る形と分岐だけを検査する。実際の zero-copy（統一メモリ上の同一領域）は GPU 実機で確認する。
"""

from __future__ import annotations

import numpy as np
import torch

from vtrino_engine.errors import BlockError

MIN_K = 10


def identity_map(*, layers: int, experts: int) -> np.ndarray:
    """論理 expert → 物理 expert の恒等対応表（層×expert の int32）。"""
    row = np.arange(experts, dtype=np.int32)
    return np.broadcast_to(row, (layers, experts)).copy()


def unified_routed_mask(pool: np.ndarray) -> torch.Tensor:
    """pool（層×expert の bool）を device 用の bool tensor にする（K 下限を検査）。

    ユニファイドでは slot を作らないため、容量の検査は要らず、K 下限だけを見る。
    """
    p = np.asarray(pool)
    if p.dtype != np.bool_ or p.ndim != 2:
        raise BlockError("BLOCK pool must be a bool of shape (layers×experts)")
    if bool((p.sum(axis=1) < MIN_K).any()):
        raise BlockError("BLOCK pool does not satisfy the per-layer K (at least 10)")
    return torch.from_numpy(p.copy())
