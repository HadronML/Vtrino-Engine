"""E-H18: memory の report の GPU の内訳（`cuda_stats`・`cuda_census`）。観測だけで値は変えない。

- CPU（CUDA が無い・初期化されていない）では available=false と理由。
- CUDA（GPU host で流す）: object graph の CUDA tensor を root ごとに数え（同じ storage は 1 回）、peak は読んだ後に戻る。
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vtrino_engine.diag.memory import cuda_census, cuda_stats

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA が無い（GPU host で流す）")


@pytest.mark.skipif(torch.cuda.is_available(), reason="CPU の host の検査")
def test_cpu_reports_cuda_as_unavailable() -> None:
    assert cuda_stats()["available"] is False
    assert cuda_census(SimpleNamespace(a=torch.zeros(4)))["available"] is False


@needs_cuda
def test_cuda_census_counts_each_storage_once_by_root_and_peak_resets() -> None:
    big = torch.zeros(1 << 20, dtype=torch.uint8, device="cuda")  # 1 MiB
    view = big[: 1 << 10]
    root = SimpleNamespace(weights={"w": big, "v": view}, backend=SimpleNamespace(same=big, own=torch.zeros(1 << 18, device="cuda")),
                           host=torch.zeros(16))
    census = cuda_census(root, priority=("weights", "backend"))
    assert census["available"] is True
    assert census["by_root"]["weights"] == 1 << 20  # view は同じ storage（1 回だけ）
    assert census["by_root"]["backend"] == (1 << 18) * 4  # big は weights で数え済み、own だけ
    assert "host" not in census["by_root"]
    first = cuda_stats(reset_peak=True)
    assert first["available"] is True and first["peak_allocated_bytes"] >= first["allocated_bytes"] > 0
    tmp = torch.zeros(1 << 22, dtype=torch.uint8, device="cuda")
    del tmp
    after = cuda_stats(reset_peak=True)
    assert after["peak_allocated_bytes"] >= after["allocated_bytes"] + (1 << 22) - (1 << 20)
    assert cuda_stats()["peak_allocated_bytes"] < after["peak_allocated_bytes"]
