"""E-H18（prefill の内訳、実機 RTX 3060）: 値を変えない 2 つの改善の検査。

- 観測の取り出し（`observe_stack_host`）は numpy の配列で返し、pool の層ごとの和は従来の tuple の経路と bit 一致。
- host の表の行の引き（`_gather_rows`）は多い時に thread で分け、`table[ids]` と同じ値・順序。
"""
from __future__ import annotations

import numpy as np
import torch

from vtrino_engine.backends.reference.ops import ReferenceBackend
from vtrino_engine.backends.torch_device.backend import _GATHER_PARALLEL_MIN_ROWS, _gather_rows


def test_observe_stack_host_is_numpy_and_the_pool_sum_matches_the_tuple_path() -> None:
    g = torch.Generator().manual_seed(0)
    masses = [torch.rand(37, 512, generator=g) for _ in range(5)]
    got = ReferenceBackend().observe_stack_host(masses)
    assert len(got) == 5 and all(isinstance(a, np.ndarray) and a.shape == (37, 512) for a in got)
    old = [tuple(tuple(float(v) for v in row) for row in layer) for layer in torch.stack(masses).tolist()]
    for a, t in zip(got, old, strict=True):
        assert np.array_equal(np.asarray(a, np.float64).sum(axis=0), np.asarray(t, np.float64).sum(axis=0))


def test_gather_rows_equals_plain_indexing_for_large_and_small_requests() -> None:
    g = torch.Generator().manual_seed(1)
    table = torch.randint(0, 255, (50_000, 24), dtype=torch.uint8, generator=g)
    for n in (5, _GATHER_PARALLEL_MIN_ROWS + 123):
        ids = torch.randint(0, 50_000, (n,), generator=g)
        assert torch.equal(_gather_rows(table, ids), table[ids])
