"""E-H21: host 常駐の表の行（`host_rows`）の非同期の転送が、続く呼出しの host の書込みで壊れない（CUDA）。

以前は 1 つの pinned の常駐 buffer を使い回し、host の書込み（CPU で即時）が前の非同期の転送より先に走ると前の行を上書きした。
層ごとの同期があった間は表に出ず、同期をなくした `--ram-handshake-loads` で生成が非決定的になった（3060、2026-12-07）。
stream を `torch.cuda._sleep` で遅らせ、転送が実行される前に次の呼出しを行って、1 回目の結果が 1 回目の行のままかを見る。
"""

from __future__ import annotations

import pytest
import torch

from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA が無い（host の GPU で実行）")


@needs_cuda
@pytest.mark.parametrize("checked", [False, True])
def test_back_to_back_host_rows_keep_their_own_rows(checked: bool) -> None:
    b = TorchDeviceBackend("cuda:0", device_slots=False)
    gen = torch.Generator().manual_seed(0)
    table = (torch.randn(64, 2560, generator=gen) * 0.5).to(torch.bfloat16)
    if checked:
        b._host_checked[id(table)] = table  # 配置時に検査済みの表の経路（`place_weights` と同じ印）
    ids_a = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
    ids_b = torch.tensor([10, 11, 12, 13], dtype=torch.int64)
    for _ in range(5):
        torch.cuda._sleep(int(2e8))  # stream を遅らせ、転送が実行される前に次の呼出しへ進む
        out_a = b.host_rows(table, ids_a, "table")
        out_b = b.host_rows(table, ids_b, "table")
        torch.cuda.synchronize()
        assert torch.equal(out_a.cpu(), table[ids_a])
        assert torch.equal(out_b.cpu(), table[ids_b])
