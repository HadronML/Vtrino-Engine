"""共有置き場の pool 切替え（部品B4、item 4）: pool を決めた時点で差分転送し、forward の前に完了と publish を確認する。

- `load_initial(pool)`: 起動時の初期配置（全量転送）。転送の完了を待ち、対応表を publish する（graph の外）。
- `apply_for_spans(spans, owner)`: WorkerBridge の pool 区間から、この forward の pool を決める。
  区間が2つ（prefill と decode を跨ぐ forward）は、mask が1つの pool しか表せないため BLOCK する。
  pool が前回と同じなら何もしない。違えば差分を発行し、graph の外で完了を待ってから publish し、mask を更新する。
  完了を待つのは、旧対応表で新 pool の forward を走らせないため（B2 の transfer_runner の規則）。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from vtrino_vllm.errors import BlockError
from vtrino_vllm.routed_store import RegionStore
from vtrino_vllm.transfer_runner import SharedTransferRunner
from vtrino_vllm.vllm_mask import PoolKey, PoolMask


class PoolSwitcher:
    """共有置き場と mask の pool 切替えを、forward の外で行う。"""

    def __init__(self, transfer: SharedTransferRunner, store: RegionStore, mask: PoolMask) -> None:
        """転送 runner・置き場・mask（logit 側の -inf 用）を受け取る。現在の pool は未設定。"""
        self._transfer = transfer
        self._store = store
        self._mask = mask
        self._current: np.ndarray | None = None

    @property
    def current(self) -> np.ndarray | None:
        """現在の置き場の pool（bool）。未設定なら None。"""
        return None if self._current is None else self._current.copy()

    def _settle(self) -> None:
        """発行済みの転送を graph の外で完了させ、対応表を publish する。未完了のまま forward へ進ませない。"""
        if self._transfer.busy:
            self._store.synchronize()
            self._transfer.ensure_ready()
        if self._transfer.busy:
            raise BlockError("BLOCK 転送の完了後も publish されない（forward を止める）")

    def load_initial(self, pool: np.ndarray) -> None:
        """起動時の初期配置。1回だけ。dummy run・capture の forward も初期 pool で mask を受ける（owner を設定する）。"""
        if self._current is not None:
            raise BlockError("BLOCK 初期配置は1回だけ")
        bool_pool = np.asarray(pool, dtype=np.bool_)
        self._transfer.initial_load(bool_pool)
        self._settle()
        self._mask.set_pool(torch.from_numpy(bool_pool.copy()), PoolKey("init", "init"))
        self._current = bool_pool.copy()

    def apply_for_spans(self, spans: Sequence[Any], owner: PoolKey) -> None:
        """この forward の pool を spans から決め、必要なら切り替える。spans は1区間だけを受け付ける。"""
        if self._current is None:
            raise BlockError("BLOCK 初期配置の前の pool 切替え")
        if len(spans) != 1:
            raise BlockError("BLOCK 1 forward に複数の pool（prefill と decode の跨ぎ）は未対応（mask は1つの pool）")
        pool = np.asarray(spans[0].pool, dtype=np.bool_)
        if not np.array_equal(pool, self._current):
            self._transfer.apply(pool)
            self._settle()
            self._current = pool.copy()
        self._mask.set_pool(torch.from_numpy(pool.copy()), owner)
