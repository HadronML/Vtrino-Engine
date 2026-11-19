"""E-H10: C kernel の pair 出力の口（2 段 cache の RAM 段）。

- `routed_pairs_raw` は割当て（expert ID 昇順、expert ごとに連続）ごとの bf16(down) を、指定の pair の行へ FP32 で書く。
  重みは掛けず加算もしない（1 つの加算器は呼出側の combine が持つ）。書かない行は 0 のまま。
- pair の値を expert ID 昇順に acc + v·w（FP32、乗算と加算は別）で足すと、`routed_moe_raw`（C kernel の FP32 加算）と bit 一致する。
  つまり pair の口は同じ式の途中の値を返すだけで、計算は変わらない。
- 形・範囲・重複の不正は BLOCK（黙って書かない・別の行へ書かない）。
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tests.test_cpu_native import _case, _pack, _paths
from vtrino_engine.backends.cpu import native
from vtrino_engine.errors import BlockError


@pytest.fixture(scope="module")
def moe() -> Iterator[native.NativeMoE]:
    """共有の NativeMoE（lib が無ければ作る）。終了時に経路を自動値へ戻す。"""
    if not Path(native.__file__).with_name(native.LIB_NAME).is_file():
        native.build()
    shared = native.NativeMoE.shared()
    yield shared
    shared.set_path(shared.auto_path)


def _assignments(ids: np.ndarray, *, keep: set[int] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """route の ids から、expert ID 昇順の割当て（experts・start・tok・pair）を作る。keep を与えたらその expert だけ。"""
    flat = ids.reshape(-1)
    experts = sorted({int(e) for e in flat} if keep is None else {int(e) for e in flat} & keep)
    start, tok, pair = [0], [], []
    for e in experts:
        for p in np.nonzero(flat == e)[0]:
            tok.append(int(p) // 10)
            pair.append(int(p))
        start.append(len(tok))
    return (np.array(experts, np.int64), np.array(start, np.int32), np.array(tok, np.int32), np.array(pair, np.int32))


def _combine(pairs: np.ndarray, ids: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """pair の値を token ごとに expert ID 昇順で acc + v·w（FP32、乗算と加算は別）で足す。"""
    n = ids.shape[0]
    acc = np.zeros((n, pairs.shape[1]), np.float32)
    for t in range(n):
        for s in np.argsort(ids[t], kind="stable"):
            prod = pairs[t * 10 + s] * np.float32(weights[t, s])
            acc[t] = acc[t] + prod
    return acc


@pytest.mark.parametrize(("n", "hidden", "inter", "experts"), [(1, 64, 32, 12), (5, 64, 32, 16), (2, 2560, 640, 12)])
def test_pairs_combined_in_id_order_equal_the_fp32_sum(moe: native.NativeMoE, n: int, hidden: int, inter: int, experts: int) -> None:
    """pair の値を ID 昇順に足すと routed_moe_raw と bit 一致する（全経路）。"""
    x, route, bank = _case(n * 13 + hidden, n, hidden, inter, experts)
    buf, offsets, _ = _pack(bank)
    layout = native.ExpertLayout.from_offsets(offsets, hidden=hidden, inter=inter)
    bases_all = np.array([buf[e].ctypes.data for e in range(experts)], np.uint64)
    ids, w = route.ids.numpy(), route.weights.numpy()
    exps, start, tok, pair = _assignments(ids)
    for name in _paths(moe):
        moe.set_path(name)
        pairs = moe.routed_pairs_raw(x, bases_all[exps], start, tok, pair, layout, pairs=n * 10)
        assert pairs.dtype == np.float32 and pairs.shape == (n * 10, hidden)
        bf_exact = torch.from_numpy(pairs).to(torch.bfloat16).float().numpy()
        assert np.array_equal(bf_exact, pairs), "pair の値は BF16 の値（丸め済み）"
        want = moe.routed_moe_raw(x, ids, w, bases_all, layout)
        got = torch.from_numpy(_combine(pairs, ids, w)).to(torch.bfloat16)
        assert torch.equal(got.view(torch.int16), want.view(torch.int16)), name


def test_pairs_of_a_subset_write_only_their_rows(moe: native.NativeMoE) -> None:
    """一部の expert（RAM 段）の割当てだけ渡すと、その pair の行だけが書かれ、他の行は 0 のまま。値は全件の時と同じ。"""
    x, route, bank = _case(77, 3, 64, 32, 14)
    buf, offsets, _ = _pack(bank)
    layout = native.ExpertLayout.from_offsets(offsets, hidden=64, inter=32)
    bases_all = np.array([buf[e].ctypes.data for e in range(14)], np.uint64)
    ids = route.ids.numpy()
    full = moe.routed_pairs_raw(x, *_args(bases_all, ids, None), layout, pairs=30)
    keep = {int(e) for e in ids.reshape(-1)[::3]}
    exps, start, tok, pair = _assignments(ids, keep=keep)
    part = moe.routed_pairs_raw(x, bases_all[exps], start, tok, pair, layout, pairs=30)
    written = set(pair.tolist())
    for p in range(30):
        if p in written:
            assert np.array_equal(part[p], full[p]), p
        else:
            assert not part[p].any(), p


def _args(bases_all: np.ndarray, ids: np.ndarray, keep: set[int] | None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """routed_pairs_raw の (bases, start, tok, pair)。"""
    exps, start, tok, pair = _assignments(ids, keep=keep)
    return bases_all[exps], start, tok, pair


def test_pairs_reject_malformed_assignments(moe: native.NativeMoE) -> None:
    """pair の範囲外・重複、tok の範囲外、start の不整合、base の 0 は BLOCK（黙って書かない）。"""
    x, route, bank = _case(5, 2, 64, 32, 12)
    buf, offsets, _ = _pack(bank)
    layout = native.ExpertLayout.from_offsets(offsets, hidden=64, inter=32)
    bases_all = np.array([buf[e].ctypes.data for e in range(12)], np.uint64)
    bases, start, tok, pair = _args(bases_all, route.ids.numpy(), None)
    bad_pair = pair.copy()
    bad_pair[0] = 20
    with pytest.raises(BlockError, match="pair"):
        moe.routed_pairs_raw(x, bases, start, tok, bad_pair, layout, pairs=20)
    dup = pair.copy()
    dup[1] = dup[0]
    with pytest.raises(BlockError, match="pair"):
        moe.routed_pairs_raw(x, bases, start, tok, dup, layout, pairs=20)
    bad_tok = tok.copy()
    bad_tok[0] = 2
    with pytest.raises(BlockError, match="token"):
        moe.routed_pairs_raw(x, bases, start, bad_tok, pair, layout, pairs=20)
    with pytest.raises(BlockError, match="start"):
        moe.routed_pairs_raw(x, bases, start[:-1], tok, pair, layout, pairs=20)
    zero = bases.copy()
    zero[0] = 0
    with pytest.raises(BlockError, match="base"):
        moe.routed_pairs_raw(x, zero, start, tok, pair, layout, pairs=20)
