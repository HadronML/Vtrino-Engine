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
        self._root, self._name = path.parent, path.name  # mmap の版（E-H22b）は root と file 名から開く

    def record(self, layer: int, expert: int) -> object:
        return self._ns(file=self._name, offset=(layer * 512 + expert) * self.size, size=self.size)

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


def test_async_reads_overlap_compute_across_many_blocks(moe: native.NativeMoE, tmp_path: Path) -> None:
    """E-H22: 読込みは別の thread が行い、worker は常駐の expert を先に計算する。先読みの完了を待たずに次の要求・次の block へ
    進んでも、pair の値は今の経路と bit 一致し、返る読込みは計算に使ったものだけで、bytes は file と同じ。"""
    hidden, inter, experts, n = 64, 32, 16, 4
    _, _, bank = _case(5, n, hidden, inter, experts)
    buf, offsets, _ = _pack(bank)
    layout = native.ExpertLayout.from_offsets(offsets, hidden=hidden, inter=inter)
    bufs = [np.ascontiguousarray(buf[e]) for e in range(experts)]
    src = _FileSource(tmp_path / "experts.bin", bufs, LAYERS)
    hs = RamHandshake(torch.device("cpu"), layers=LAYERS, layout=layout, max_rows=8, moe=moe, source=src, pool_size=160,
                      expert_bytes=src.size)
    rng = np.random.default_rng(11)
    try:
        for block in range(40):
            resident = {int(e) for e in rng.choice(experts, size=int(rng.integers(0, 6)), replace=False)}
            gpu = {int(e) for e in rng.choice(experts, size=int(rng.integers(0, 4)), replace=False)} - resident
            bases = {}
            for layer in range(LAYERS):
                file_bases = np.array([bufs[(layer * 7 + e) % experts].ctypes.data for e in range(experts)], np.uint64)
                bases[layer] = file_bases
                addr = np.zeros(512, np.uint64)
                gmask = np.zeros(512, np.uint8)
                for e in resident:
                    addr[e] = file_bases[e]
                for e in gpu:
                    gmask[e] = 1
                hs.set_layer_addresses(layer, addr)
                hs.set_layer_gpu(layer, gmask)
            hs.begin_block()
            want_keys: set[tuple[int, int]] = set()
            for layer in range(LAYERS):
                x, route, _ = _case(1000 + block * 10 + layer, n, hidden, inter, experts)
                ids = route.ids.numpy().copy()
                want, mask = _expected(moe, x, ids, bases[layer], set(range(experts)) - gpu, layout)
                pairs = torch.full((n * 10, hidden), 7.0, dtype=torch.bfloat16)
                hs.publish(layer, torch.from_numpy(ids).to(torch.int64), x)
                hs.collect(pairs)
                got = pairs.float().numpy()
                assert np.array_equal(got[mask], want[mask]), (block, layer)
                assert np.all(got[~mask] == 7.0)
                want_keys |= {(layer, int(e)) for e in ids.reshape(-1)} - {(layer, e) for e in resident | gpu}
                if layer + 1 < LAYERS:
                    logits = torch.from_numpy(rng.standard_normal((n, 512)).astype(np.float32))
                    logits[:, experts:] = -1e9
                    hs.hint_next(layer + 1, logits, per_row=4)  # 当たり外れの混ざった予測。完了を待たずに次の層へ
            loaded = hs.take_loaded()
            assert {k for k, _ in loaded} == want_keys, block
            for (lay, e), data in loaded:
                assert data.tobytes() == bufs[(lay * 7 + e) % experts].tobytes()
    finally:
        hs.close()


def test_mmap_mode_computes_from_the_file_mapping_without_copies(moe: native.NativeMoE, tmp_path: Path) -> None:
    """E-H22b: `expert_mmap` は非常駐の expert を pool へ読まず、file の mmap から直接計算する。pair の値は今の経路と bit 一致、
    返るのは使った expert の mmap の view（file と同じ bytes・書込み不可・写しなし）。先読みして使わなかった分は返らない。"""
    hidden, inter, experts, n = 64, 32, 16, 4
    _, _, bank = _case(6, n, hidden, inter, experts)
    buf, offsets, _ = _pack(bank)
    layout = native.ExpertLayout.from_offsets(offsets, hidden=hidden, inter=inter)
    bufs = [np.ascontiguousarray(buf[e]) for e in range(experts)]
    src = _FileSource(tmp_path / "experts.bin", bufs, LAYERS)
    hs = RamHandshake(torch.device("cpu"), layers=LAYERS, layout=layout, max_rows=8, moe=moe, source=src, pool_size=160,
                      expert_bytes=src.size, expert_mmap=True)
    assert hs.expert_mmap and hs.pool == [] and len(hs._maps) == 1
    rng = np.random.default_rng(13)
    try:
        for block in range(30):
            resident = {int(e) for e in rng.choice(experts, size=int(rng.integers(0, 6)), replace=False)}
            gpu = {int(e) for e in rng.choice(experts, size=int(rng.integers(0, 4)), replace=False)} - resident
            bases = {}
            for layer in range(LAYERS):
                file_bases = np.array([bufs[(layer * 7 + e) % experts].ctypes.data for e in range(experts)], np.uint64)
                bases[layer] = file_bases
                addr = np.zeros(512, np.uint64)
                gmask = np.zeros(512, np.uint8)
                for e in resident:
                    addr[e] = file_bases[e]
                for e in gpu:
                    gmask[e] = 1
                hs.set_layer_addresses(layer, addr)
                hs.set_layer_gpu(layer, gmask)
            hs.begin_block()
            want_keys: set[tuple[int, int]] = set()
            for layer in range(LAYERS):
                x, route, _ = _case(2000 + block * 10 + layer, n, hidden, inter, experts)
                ids = route.ids.numpy().copy()
                want, mask = _expected(moe, x, ids, bases[layer], set(range(experts)) - gpu, layout)
                pairs = torch.full((n * 10, hidden), 7.0, dtype=torch.bfloat16)
                hs.publish(layer, torch.from_numpy(ids).to(torch.int64), x)
                hs.collect(pairs)
                got = pairs.float().numpy()
                assert np.array_equal(got[mask], want[mask]), (block, layer)
                assert np.all(got[~mask] == 7.0)
                want_keys |= {(layer, int(e)) for e in ids.reshape(-1)} - {(layer, e) for e in resident | gpu}
                if layer + 1 < LAYERS:
                    logits = torch.from_numpy(rng.standard_normal((n, 512)).astype(np.float32))
                    logits[:, experts:] = -1e9
                    hs.hint_next(layer + 1, logits, per_row=4)
            spare: list[np.ndarray] = [np.empty(src.size, np.uint8)]
            loaded = hs.take_loaded(spare=spare)
            assert len(spare) == 1  # mmap の版は使い回しの buffer を取らない
            assert {k for k, _ in loaded} == want_keys, block
            mapped = next(iter(hs._maps.values()))
            lo, hi = mapped.ctypes.data, mapped.ctypes.data + mapped.shape[0]
            for (lay, e), data in loaded:
                assert data.dtype == np.uint8 and data.shape == (src.size,) and not data.flags.writeable and data.base is not None
                assert lo <= data.ctypes.data and data.ctypes.data + src.size <= hi  # file の mapping を指す（写しではない）
                assert data.tobytes() == bufs[(lay * 7 + e) % experts].tobytes()
    finally:
        hs.close()


def test_mmap_mode_needs_worker_loads(moe: native.NativeMoE) -> None:
    hidden, inter, experts = 64, 32, 16
    _, _, bank = _case(7, 2, hidden, inter, experts)
    _, offsets, _ = _pack(bank)
    layout = native.ExpertLayout.from_offsets(offsets, hidden=hidden, inter=inter)
    with pytest.raises(BlockError, match="expert_mmap needs worker loads"):
        RamHandshake(torch.device("cpu"), layers=LAYERS, layout=layout, max_rows=8, moe=moe, expert_mmap=True)


def test_prefetch_rule_reads_only_what_the_load_rule_could_read(moe: native.NativeMoE, tmp_path: Path) -> None:
    """E-H22: `prefetch_rule` は、予測の上位 10 のうち常駐でなく・確率が閾値以上のものを、行ごとに cap 個までだけ先に読む。"""
    import time

    hidden, inter, experts, n = 64, 32, 16, 2
    x, route, bank = _case(81, n, hidden, inter, experts)
    buf, offsets, _ = _pack(bank)
    layout = native.ExpertLayout.from_offsets(offsets, hidden=hidden, inter=inter)
    bufs = [np.ascontiguousarray(buf[e]) for e in range(experts)]
    src = _FileSource(tmp_path / "experts.bin", bufs, LAYERS)
    ids = route.ids.numpy().copy()
    hs = RamHandshake(torch.device("cpu"), layers=LAYERS, layout=layout, max_rows=8, moe=moe, source=src, pool_size=128,
                      expert_bytes=src.size)
    hs.prefetch_rule = True
    try:
        zero, nogpu = np.zeros(512, np.uint64), np.zeros(512, np.uint8)
        for layer in range(LAYERS):
            hs.set_layer_addresses(layer, zero)
            hs.set_layer_gpu(layer, nogpu)
        hs.begin_block()
        pairs = torch.zeros((n * 10, hidden), dtype=torch.bfloat16)
        hs.publish(0, torch.from_numpy(ids).to(torch.int64), x)
        hs.collect(pairs)
        base = int(hs.loaded_n[0])
        # 行 0: 確率の高い順に 3（常駐）, 5, 9, 11（閾値未満）。行 1: 5（行 0 と重なる）, 2, 7
        logits = torch.full((n, 512), -30.0)
        logits[0, [3, 5, 9, 11]] = torch.tensor([6.0, 5.0, 4.0, -3.0])
        logits[1, [5, 2, 7]] = torch.tensor([6.0, 5.5, 5.0])
        resident = torch.zeros(512, dtype=torch.bool)
        resident[3] = True
        hs.hint_next(1, logits, resident=resident, threshold=0.01, cap=2)
        for _ in range(300):
            if int(hs.loaded_n[0]) >= base + 3:
                break
            time.sleep(0.01)
        time.sleep(0.05)
        got = {(int(hs.loaded[3 * i]), int(hs.loaded[3 * i + 1])) for i in range(base, int(hs.loaded_n[0]))}
        assert got == {(1, 5), (1, 9), (1, 2)}  # 行 0 は 5・9（3 は常駐、11 は閾値未満）、行 1 は 5・2（cap 2。7 は入らない）
    finally:
        hs.close()


def test_gpu_loads_requires_cuda_and_pool(moe: native.NativeMoE) -> None:
    """HS_FLAG_GPU_LOADS は CUDA・動的ロード・非 mmap pool を要求する。"""
    hidden, inter, experts = 64, 32, 16
    _, _, bank = _case(7, 2, hidden, inter, experts)
    _, offsets, _ = _pack(bank)
    layout = native.ExpertLayout.from_offsets(offsets, hidden=hidden, inter=inter)
    with pytest.raises(BlockError, match="gpu_loads needs CUDA"):
        RamHandshake(torch.device("cpu"), layers=LAYERS, layout=layout, max_rows=8, moe=moe, gpu_loads=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gpu_loads_cuda_graph_bit_exact_and_coherent(moe: native.NativeMoE, tmp_path: Path) -> None:
    """HS_FLAG_GPU_LOADS: 動的ロード・RAM 段 expert を pinned UVA 経由で GPU dp4a 計算し、
    CPU MoE 計算 0・直接 GPU dp4a と bit 一致・CUDA Graph 捕捉/再生・複数 block 跨ぎの pool 再利用整合性を確認する。"""
    from vtrino_engine.backends.torch_device.fused_routed_int8 import fused_pairs_int8_cuda
    from vtrino_engine.backends.torch_device.fused_routed_triton import DEFAULT_TILING
    from vtrino_engine.backends.torch_device.routed_fused import Layout, Proj, plan_routed

    hidden, inter, experts, n, layers = 256, 128, 16, 4, 2
    _, _, bank = _case(5, n, hidden, inter, experts)
    buf, offsets, _ = _pack(bank)
    elay = native.ExpertLayout.from_offsets(offsets, hidden=hidden, inter=inter)
    ebytes = int(buf.shape[1])
    o = elay.offsets
    lay = Layout(
        hidden=hidden, inter=inter, nbytes=ebytes,
        gate=Proj(int(o[0]), int(o[1]), int(o[2]), inter, hidden),
        up=Proj(int(o[3]), int(o[4]), int(o[5]), inter, hidden),
        down=Proj(int(o[6]), int(o[7]), int(o[8]), hidden, inter),
    )
    bufs = [np.ascontiguousarray(buf[e]) for e in range(experts)]
    device = torch.device("cuda:0")
    src = _FileSource(tmp_path / "experts.bin", bufs, layers)
    ram_set, gpu_set = {0, 1, 2}, {3, 4}
    bases = {
        layer: np.array([bufs[(layer * 7 + e) % experts].ctypes.data for e in range(experts)], np.uint64)
        for layer in range(layers)
    }

    def dp4a_ref(x_dev: torch.Tensor, ids_arr: np.ndarray, layer: int) -> torch.Tensor:
        plan = plan_routed(ids_arr.tolist(), [[1.0] * 10 for _ in range(len(ids_arr))])
        exps = list(plan.experts)
        rows_np = np.stack([bufs[(layer * 7 + e) % experts] for e in exps], axis=0)
        globs_np = np.zeros((len(exps), 3), dtype=np.float32)
        for i, e in enumerate(exps):
            b = bufs[(layer * 7 + e) % experts]
            globs_np[i, 0] = np.frombuffer(b, dtype=np.float32, count=1, offset=int(o[2]))[0]
            globs_np[i, 1] = np.frombuffer(b, dtype=np.float32, count=1, offset=int(o[5]))[0]
            globs_np[i, 2] = np.frombuffer(b, dtype=np.float32, count=1, offset=int(o[8]))[0]
        return fused_pairs_int8_cuda(
            x_dev, plan, lay, torch.from_numpy(rows_np).to(device),
            torch.from_numpy(globs_np).to(device), tiling=DEFAULT_TILING,
        )

    hs = RamHandshake(
        device, layers=layers, layout=elay, max_rows=n, moe=moe, source=src,
        pool_size=64, expert_bytes=src.size, gpu_loads=True,
    )
    try:
        for layer in range(layers):
            addr = np.zeros(512, np.uint64)
            gmask = np.zeros(512, np.uint8)
            for e in ram_set:
                addr[e] = bases[layer][e]
            for e in gpu_set:
                gmask[e] = 1
            hs.set_layer_addresses(layer, addr)
            hs.set_layer_gpu(layer, gmask)

        stage_buf = torch.empty((n * 10, ebytes), dtype=torch.uint8, device=device)
        x_cpu, route, _ = _case(101, n, hidden, inter, experts)
        ids_np = route.ids.numpy().copy()
        x_gpu = x_cpu.to(device)
        ids_gpu = torch.from_numpy(ids_np).to(dtype=torch.int64, device=device)
        _, mask0 = _expected(moe, x_cpu, ids_np, bases[0], set(range(experts)) - gpu_set, elay)
        _, mask1 = _expected(moe, x_cpu, ids_np, bases[1], set(range(experts)) - gpu_set, elay)

        c0 = hs.stats()["compute_s"]
        hs.begin_block()
        p0 = torch.full((n * 10, hidden), 7.0, dtype=torch.bfloat16, device=device)
        p1 = torch.full((n * 10, hidden), 7.0, dtype=torch.bfloat16, device=device)
        hs.publish(0, ids_gpu, x_gpu)
        hs.collect(p0, x=x_gpu, layout=lay, stage_buf=stage_buf, pairs_fn=fused_pairs_int8_cuda, tiling=DEFAULT_TILING)
        hs.publish(1, ids_gpu, x_gpu)
        hs.collect(p1, x=x_gpu, layout=lay, stage_buf=stage_buf, pairs_fn=fused_pairs_int8_cuda, tiling=DEFAULT_TILING)
        torch.cuda.synchronize()
        loaded = hs.take_loaded()
        assert hs.stats()["compute_s"] == c0
        m0_t, m1_t = torch.from_numpy(mask0).to(device), torch.from_numpy(mask1).to(device)
        assert torch.equal(p0[m0_t], dp4a_ref(x_gpu, ids_np, 0)[m0_t])
        assert torch.equal(p1[m1_t], dp4a_ref(x_gpu, ids_np, 1)[m1_t])
        assert torch.all(p0[~m0_t] == 7.0) and torch.all(p1[~m1_t] == 7.0)
        used = {int(e) for e in ids_np.reshape(-1)} - ram_set - gpu_set
        assert {k for k, _ in loaded} == {(0, e) for e in used} | {(1, e) for e in used}

        x_s, ids_s = x_gpu.clone(), ids_gpu.clone()
        p0_s = torch.full((n * 10, hidden), 7.0, dtype=torch.bfloat16, device=device)
        p1_s = torch.full((n * 10, hidden), 7.0, dtype=torch.bfloat16, device=device)
        s_cap = torch.cuda.Stream()
        s_cap.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_cap):
            hs.begin_block()
            hs.publish(0, ids_s, x_s)
            hs.collect(p0_s, x=x_s, layout=lay, stage_buf=stage_buf, pairs_fn=fused_pairs_int8_cuda, tiling=DEFAULT_TILING)
            hs.publish(1, ids_s, x_s)
            hs.collect(p1_s, x=x_s, layout=lay, stage_buf=stage_buf, pairs_fn=fused_pairs_int8_cuda, tiling=DEFAULT_TILING)
        torch.cuda.current_stream().wait_stream(s_cap)
        torch.cuda.synchronize()
        _ = hs.take_loaded()

        hs.begin_block()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            p0_s.fill_(7.0)
            hs.publish(0, ids_s, x_s)
            hs.collect(p0_s, x=x_s, layout=lay, stage_buf=stage_buf, pairs_fn=fused_pairs_int8_cuda, tiling=DEFAULT_TILING)
            p1_s.fill_(7.0)
            hs.publish(1, ids_s, x_s)
            hs.collect(p1_s, x=x_s, layout=lay, stage_buf=stage_buf, pairs_fn=fused_pairs_int8_cuda, tiling=DEFAULT_TILING)

        hs.begin_block()
        graph.replay()
        torch.cuda.synchronize()
        _ = hs.take_loaded()
        assert torch.equal(p0_s, p0) and torch.equal(p1_s, p1)

        for seed in (202, 303):
            x_new, r_new, _ = _case(seed, n, hidden, inter, experts)
            ids_new = r_new.ids.numpy().copy()
            x_s.copy_(x_new.to(device))
            ids_s.copy_(torch.from_numpy(ids_new).to(dtype=torch.int64, device=device))
            hs.begin_block()
            graph.replay()
            torch.cuda.synchronize()
            _ = hs.take_loaded()
            _, m0 = _expected(moe, x_new, ids_new, bases[0], set(range(experts)) - gpu_set, elay)
            _, m1 = _expected(moe, x_new, ids_new, bases[1], set(range(experts)) - gpu_set, elay)
            m0_t, m1_t = torch.from_numpy(m0).to(device), torch.from_numpy(m1).to(device)
            assert torch.equal(p0_s[m0_t], dp4a_ref(x_s, ids_new, 0)[m0_t])
            assert torch.equal(p1_s[m1_t], dp4a_ref(x_s, ids_new, 1)[m1_t])
            assert torch.all(p0_s[~m0_t] == 7.0) and torch.all(p1_s[~m1_t] == 7.0)
    finally:
        hs.close()
