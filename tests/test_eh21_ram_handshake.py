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


class _FileSource:
    """検査用の ExpertSource の代用: 1 つの file に expert の bytes を並べ、record・_fd を返す。"""

    def __init__(self, path: Path, bufs: list[np.ndarray], layers: int) -> None:
        import os
        from types import SimpleNamespace

        self.size = int(bufs[0].nbytes)
        with open(path, "wb") as fh:
            for layer in range(layers):
                fh.writelines(bufs[(layer * 7 + e) % len(bufs)].tobytes() for e in range(512))
        self._fh = os.open(path, os.O_RDONLY)
        self._ns = SimpleNamespace
        self.layers = layers

    def record(self, layer: int, expert: int) -> object:
        return self._ns(file="f", offset=(layer * 512 + expert) * self.size, size=self.size)

    def _fd(self, name: str) -> int:
        return self._fh


@pytest.mark.parametrize("n", [1, 4, 8])
def test_worker_loads_non_resident_experts_from_the_file(moe: native.NativeMoE, tmp_path: Path, n: int) -> None:
    """addr が 0 で GPU 段でもない expert は worker が file から読んで計算する。値は今の経路と bit 一致、読んだ bytes は file と同じ。"""
    hidden, inter, experts = 64, 32, 16
    x, route, bank = _case(n * 5 + 1, n, hidden, inter, experts)
    buf, offsets, _ = _pack(bank)
    layout = native.ExpertLayout.from_offsets(offsets, hidden=hidden, inter=inter)
    bufs = [np.ascontiguousarray(buf[e]) for e in range(experts)]
    layer = 1
    src = _FileSource(tmp_path / "experts.bin", bufs, LAYERS)
    # file の中の (layer, e) の bytes は bufs[(layer*7+e) % experts]。計算の正解はその bytes を base にした今の経路
    file_bases = np.array([bufs[(layer * 7 + e) % experts].ctypes.data for e in range(experts)], np.uint64)
    ids = route.ids.numpy().copy()
    resident = {e for e in range(experts) if e % 4 == 1}
    gpu = {e for e in range(experts) if e % 4 == 2}
    hs = RamHandshake(torch.device("cpu"), layers=LAYERS, layout=layout, max_rows=8, moe=moe, source=src, pool_size=64,
                      expert_bytes=src.size)
    try:
        addr = np.zeros(512, np.uint64)
        gmask = np.zeros(512, np.uint8)
        for e in resident:
            addr[e] = file_bases[e]
        for e in gpu:
            gmask[e] = 1
        hs.set_layer_addresses(layer, addr)
        hs.set_layer_gpu(layer, gmask)
        hs.begin_block()
        want, mask = _expected(moe, x, ids, file_bases, set(range(experts)) - gpu, layout)
        pairs = torch.full((n * 10, hidden), 7.0, dtype=torch.bfloat16)
        hs.publish(layer, torch.from_numpy(ids).to(torch.int64), x)
        hs.collect(pairs)
        got = pairs.float().numpy()
        assert np.array_equal(got[mask], want[mask])
        assert np.all(got[~mask] == 7.0)
        loaded = hs.take_loaded()
        used = {int(e) for e in ids.reshape(-1)}
        assert {k for k, _ in loaded} == {(layer, e) for e in used - resident - gpu}
        for (lay, e), data in loaded:
            assert data.tobytes() == bufs[(lay * 7 + e) % experts].tobytes()
        assert int(hs.loaded_n[0]) == 0
    finally:
        hs.close()


def test_prefetch_hint_reads_ahead_and_only_used_loads_are_returned(moe: native.NativeMoE, tmp_path: Path) -> None:
    """E-H21 段 3: 層 L に答えた後、層 L+1 の予測の expert を worker が先に読む。値は今の経路と bit 一致。

    block 末に返すのは計算に使った読込みだけ（予測が外れた先読みは pool に残す）。
    """
    import time

    hidden, inter, experts, n = 64, 32, 16, 4
    x, route, bank = _case(77, n, hidden, inter, experts)
    buf, offsets, _ = _pack(bank)
    layout = native.ExpertLayout.from_offsets(offsets, hidden=hidden, inter=inter)
    bufs = [np.ascontiguousarray(buf[e]) for e in range(experts)]
    src = _FileSource(tmp_path / "experts.bin", bufs, LAYERS)
    ids = route.ids.numpy().copy()
    hs = RamHandshake(torch.device("cpu"), layers=LAYERS, layout=layout, max_rows=8, moe=moe, source=src, pool_size=128,
                      expert_bytes=src.size)
    try:
        zero = np.zeros(512, np.uint64)
        nogpu = np.zeros(512, np.uint8)
        for layer in range(LAYERS):
            hs.set_layer_addresses(layer, zero)
            hs.set_layer_gpu(layer, nogpu)
        hs.begin_block()
        pairs = torch.zeros((n * 10, hidden), dtype=torch.bfloat16)
        hs.publish(0, torch.from_numpy(ids).to(torch.int64), x)
        hs.collect(pairs)
        used_1 = sorted({int(e) for e in ids[:2].reshape(-1)})  # 層 1 で使う expert の一部を予測として渡す（＋使わない 15）
        logits = torch.full((1, 512), -1e9)
        for e in [*used_1, 15]:
            logits[0, e] = 1.0
        hs.hint_next(1, logits.repeat(n, 1), per_row=len(used_1) + 1)
        for _ in range(200):  # worker が先読みを終えるまで待つ（CPU の経路は host が書くので、印で確かめる）
            if hs.stats()["prefetched"] > 0:
                break
            time.sleep(0.01)
        assert hs.stats()["prefetched"] > 0
        layer = 1
        file_bases = np.array([bufs[(layer * 7 + e) % experts].ctypes.data for e in range(experts)], np.uint64)
        want, mask = _expected(moe, x, ids, file_bases, set(range(experts)), layout)
        pairs = torch.full((n * 10, hidden), 7.0, dtype=torch.bfloat16)
        hs.publish(layer, torch.from_numpy(ids).to(torch.int64), x)
        hs.collect(pairs)
        got = pairs.float().numpy()
        assert np.array_equal(got[mask], want[mask])
        loaded = hs.take_loaded()
        keys = {k for k, _ in loaded}
        used = {int(e) for e in ids.reshape(-1)}
        assert keys == {(0, e) for e in used} | {(1, e) for e in used}
        assert (1, 15) not in keys or 15 in used  # 使わなかった先読みは返さない
    finally:
        hs.close()
