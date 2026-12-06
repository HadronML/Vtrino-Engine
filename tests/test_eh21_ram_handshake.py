"""E-H21 段 1: RAM 段の handshake の C worker（`RamHandshake`、CPU の経路）が、今の経路（`routed_pairs_raw`）と bit 一致する。

- addr が 0 でない expert（RAM 段）の pair だけを計算し、同じ token の同じ expert の lane は先頭だけ（畳み、今の計画と同じ）。
- 計算しない pair の行は触らない（呼出し側の pair 表の値のまま）。
- 範囲外の expert ID は worker が失敗を返し、BLOCK になる。
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tests.test_cpu_native import _case, _pack, _paths
from vtrino_engine.backends.cpu import native
from vtrino_engine.backends.torch_device.ram_handshake import RamHandshake
from vtrino_engine.errors import BlockError

LAYERS = 3


@pytest.fixture(scope="module")
def moe() -> Iterator[native.NativeMoE]:
    if not Path(native.__file__).with_name(native.LIB_NAME).is_file():
        native.build()
    shared = native.NativeMoE.shared()
    yield shared
    shared.set_path(shared.auto_path)


def _expected(moe: native.NativeMoE, x: torch.Tensor, ids: np.ndarray, bases_all: np.ndarray, ram: set[int],
              layout: native.ExpertLayout) -> tuple[np.ndarray, np.ndarray]:
    """今の経路の RAM 段の pair（畳んだ lane を除く）と、計算した pair の印。"""
    n = ids.shape[0]
    live = []
    for t in range(n):
        seen: set[int] = set()
        for lane in range(10):
            e = int(ids[t, lane])
            if e not in seen and e in ram:
                live.append((e, t * 10 + lane))
            seen.add(e)
    live.sort()
    experts = sorted({e for e, _ in live})
    start, tok, pair = [0], [], []
    for e in experts:
        for ee, p in live:
            if ee == e:
                tok.append(p // 10)
                pair.append(p)
        start.append(len(tok))
    out = moe.routed_pairs_raw(x, bases_all[np.array(experts, np.int64)], np.array(start, np.int32), np.array(tok, np.int32),
                               np.array(pair, np.int32), layout, pairs=n * 10)
    mask = np.zeros(n * 10, bool)
    mask[np.array(pair, np.int64)] = True
    return out, mask


@pytest.mark.parametrize(("n", "hidden", "inter"), [(1, 64, 32), (4, 64, 32), (8, 64, 32), (4, 2560, 640)])
def test_worker_pairs_equal_the_current_path(moe: native.NativeMoE, n: int, hidden: int, inter: int) -> None:
    experts = 16
    x, route, bank = _case(n * 7 + hidden, n, hidden, inter, experts)
    buf, offsets, _ = _pack(bank)
    layout = native.ExpertLayout.from_offsets(offsets, hidden=hidden, inter=inter)
    bases_all = np.array([buf[e].ctypes.data for e in range(experts)], np.uint64)
    ids = route.ids.numpy().copy()
    if n > 1:
        ids[1, 3] = ids[1, 0]  # 同じ token の同じ expert（畳み）
    ram = {e for e in range(experts) if e % 3 != 0}  # 3 の倍数は GPU 段（計算しない）
    hs = RamHandshake(torch.device("cpu"), layers=LAYERS, layout=layout, max_rows=8, moe=moe)
    try:
        addr = np.zeros(512, np.uint64)
        for e in ram:
            addr[e] = bases_all[e]
        hs.set_layer_addresses(1, addr)
        for name in _paths(moe):
            moe.set_path(name)
            want, mask = _expected(moe, x, ids, bases_all, ram, layout)
            sentinel = torch.full((n * 10, hidden), 7.0, dtype=torch.bfloat16)
            hs.publish(1, torch.from_numpy(ids).to(torch.int64), x)
            hs.collect(sentinel)
            got = sentinel.float().numpy()
            assert np.array_equal(got[mask], want[mask]), name
            assert np.all(got[~mask] == 7.0), name  # 計算しない pair の行は触らない
    finally:
        hs.close()


def test_out_of_range_expert_is_blocked(moe: native.NativeMoE) -> None:
    x, route, bank = _case(5, 2, 64, 32, 12)
    _buf, offsets, _ = _pack(bank)
    layout = native.ExpertLayout.from_offsets(offsets, hidden=64, inter=32)
    hs = RamHandshake(torch.device("cpu"), layers=LAYERS, layout=layout, max_rows=8, moe=moe)
    try:
        ids = route.ids.clone().to(torch.int64)
        ids[0, 0] = 600
        hs.publish(0, ids, x)
        with pytest.raises(BlockError, match="failed or timed out"):
            hs.collect(torch.zeros((20, 64), dtype=torch.bfloat16))
        with pytest.raises(BlockError):
            hs.publish(LAYERS, route.ids.to(torch.int64), x)  # 層の範囲外
    finally:
        hs.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA が無い（host の 3060 で実行）")
@pytest.mark.parametrize("n", [1, 4, 8])
def test_cuda_publish_and_collect_give_the_cpu_worker_pairs(moe: native.NativeMoE, n: int) -> None:
    """CUDA の publish（Triton）・wait・copy の経路が、CPU の経路と同じ pair を pair 表へ書く（計算しない行は触らない）。"""
    hidden, inter, experts = 2560, 640, 16
    x, route, bank = _case(n * 11, n, hidden, inter, experts)
    buf, offsets, _ = _pack(bank)
    layout = native.ExpertLayout.from_offsets(offsets, hidden=hidden, inter=inter)
    bases_all = np.array([buf[e].ctypes.data for e in range(experts)], np.uint64)
    ids = route.ids.numpy().copy()
    ram = {e for e in range(experts) if e % 2}
    want, mask = _expected(moe, x, ids, bases_all, ram, layout)
    dev = torch.device("cuda:0")
    hs = RamHandshake(dev, layers=LAYERS, layout=layout, max_rows=8, moe=moe)
    try:
        addr = np.zeros(512, np.uint64)
        for e in ram:
            addr[e] = bases_all[e]
        hs.set_layer_addresses(2, addr)
        for _ in range(3):  # seq を進めても毎回同じ
            pairs = torch.full((n * 10, hidden), 7.0, dtype=torch.bfloat16, device=dev)
            hs.publish(2, torch.from_numpy(ids).to(torch.int64).to(dev), x.to(dev))
            hs.collect(pairs)
            got = pairs.float().cpu().numpy()
            assert np.array_equal(got[mask], want[mask])
            assert np.all(got[~mask] == 7.0)
            flag = hs.error_flag()
            assert flag is not None and int(flag.item()) == 0
    finally:
        hs.close()
