"""B6: SSD 無駄先読みの絞込み（`prefetch_top_k`・`prefetch_max_rows`・`prefetch_rule` の CLI/backend 配線）。

先読みは読む順番のヒントだけで出力は変えない。順位と行数を絞ることで、規則が読まない expert や却下される草案末尾の
無駄な SSD 読込みを削減する。
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.test_eh21_ram_handshake import LAYERS, _case, _FileSource, _pack
from vtrino_engine.backends.cpu import native
from vtrino_engine.backends.torch_device.ram_handshake import RamHandshake
from vtrino_engine.errors import BlockError


@pytest.fixture(scope="module")
def moe() -> native.NativeMoE:
    if not Path(native.__file__).with_name(native.LIB_NAME).is_file():
        native.build()
    return native.NativeMoE.shared()


def _make_hs(moe: native.NativeMoE, tmp_path: Path, n: int = 2) -> tuple[RamHandshake, np.ndarray, int]:
    hidden, inter, experts = 64, 32, 16
    x, route, bank = _case(91, n, hidden, inter, experts)
    buf, offsets, _ = _pack(bank)
    layout = native.ExpertLayout.from_offsets(offsets, hidden=hidden, inter=inter)
    bufs = [np.ascontiguousarray(buf[e]) for e in range(experts)]
    src = _FileSource(tmp_path / f"experts_{n}.bin", bufs, LAYERS)
    hs = RamHandshake(torch.device("cpu"), layers=LAYERS, layout=layout, max_rows=8, moe=moe, source=src, pool_size=128,
                      expert_bytes=src.size)
    zero, nogpu = np.zeros(512, dtype=np.uint64), np.zeros(512, dtype=np.uint8)
    for layer in range(LAYERS):
        hs.set_layer_addresses(layer, zero)
        hs.set_layer_gpu(layer, nogpu)
    hs.begin_block()
    pairs = torch.zeros((n * 10, hidden), dtype=torch.bfloat16)
    hs.publish(0, route.ids.to(torch.int64), x)
    hs.collect(pairs)
    return hs, route.ids.numpy().copy(), int(hs.loaded_n[0])


def test_prefetch_top_k_narrows_candidates_to_top_ranks(moe: native.NativeMoE, tmp_path: Path) -> None:
    """`prefetch_top_k=2` は上位 2 順位（0・1）だけを候補にし、3 順位目以降（閾値以上・非常駐でも）は先読みしない。"""
    hs, _ids, base = _make_hs(moe, tmp_path, n=1)
    hs.prefetch_rule = True
    hs.prefetch_top_k = 2
    try:
        # 順位 0: 3（常駐）, 順位 1: 5（非常駐・閾値以上）, 順位 2: 9（非常駐・閾値以上だが top_k=2 の外）
        logits = torch.full((1, 512), -30.0)
        logits[0, [3, 5, 9]] = torch.tensor([6.0, 5.5, 5.0])
        resident = torch.zeros(512, dtype=torch.bool)
        resident[3] = True
        hs.hint_next(1, logits, resident=resident, threshold=0.01, cap=2)
        for _ in range(200):
            if int(hs.loaded_n[0]) >= base + 1:
                break
            time.sleep(0.01)
        time.sleep(0.05)
        got = {(int(hs.loaded[3 * i]), int(hs.loaded[3 * i + 1])) for i in range(base, int(hs.loaded_n[0]))}
        assert got == {(1, 5)}
    finally:
        hs.close()


def test_prefetch_max_rows_skips_speculative_tail_rows(moe: native.NativeMoE, tmp_path: Path) -> None:
    """`prefetch_max_rows=1` は先頭 1 行分だけを先読みし、草案末尾（行 1 以降）の先読みを出さない。"""
    hs, _ids, base = _make_hs(moe, tmp_path, n=2)
    hs.prefetch_rule = True
    hs.prefetch_max_rows = 1
    try:
        logits = torch.full((2, 512), -30.0)
        logits[0, [5, 6]] = torch.tensor([6.0, 5.5])
        logits[1, [7, 8]] = torch.tensor([6.0, 5.5])  # 行 1 は max_rows=1 の外
        resident = torch.zeros(512, dtype=torch.bool)
        hs.hint_next(1, logits, resident=resident, threshold=0.01, cap=2)
        for _ in range(200):
            if int(hs.loaded_n[0]) >= base + 2:
                break
            time.sleep(0.01)
        time.sleep(0.05)
        got = {(int(hs.loaded[3 * i]), int(hs.loaded[3 * i + 1])) for i in range(base, int(hs.loaded_n[0]))}
        assert got == {(1, 5), (1, 6)}
    finally:
        hs.close()


def test_prefetch_narrowing_validation_blocks_invalid_values(moe: native.NativeMoE, tmp_path: Path) -> None:
    """不正な top_k / max_rows / scale は黙って丸めず BLOCK する。"""
    hs, _ids, _base = _make_hs(moe, tmp_path, n=1)
    logits = torch.zeros((1, 512))
    try:
        hs.prefetch_top_k = 0
        with pytest.raises(BlockError, match="prefetch_top_k"):
            hs.hint_next(1, logits)
        hs.prefetch_top_k = 11
        with pytest.raises(BlockError, match="prefetch_top_k"):
            hs.hint_next(1, logits)
        hs.prefetch_top_k = 2
        hs.prefetch_max_rows = -1
        with pytest.raises(BlockError, match="prefetch_max_rows"):
            hs.hint_next(1, logits)
        hs.prefetch_max_rows = 0
        hs.prefetch_scale = 0.0
        with pytest.raises(BlockError, match="prefetch_scale"):
            hs.hint_next(1, logits)
    finally:
        hs.close()


def test_cli_blocks_invalid_b6_prefetch_options(capsys: pytest.CaptureFixture[str]) -> None:
    """B6 の CLI flag は前提・範囲が合わなければ起動前に BLOCK（rc=2）する。"""
    from vtrino_engine.cli import main

    cases = [
        (["serve", "--toy", "--backend", "reference", "--prefetch-rule"], "BLOCK --prefetch-rule"),
        (["serve", "--toy", "--backend", "reference", "--prefetch-top-k", "2"], "BLOCK --prefetch-top-k"),
        (["serve", "--toy", "--backend", "reference", "--prefetch-top-k", "0"], "BLOCK --prefetch-top-k"),
        (["serve", "--toy", "--backend", "reference", "--prefetch-max-rows", "2"], "BLOCK --prefetch-max-rows"),
        (["serve", "--toy", "--backend", "reference", "--prefetch-scale", "0.0"], "BLOCK --prefetch-scale"),
    ]
    for argv, want in cases:
        assert main(argv) == 2
        assert want in capsys.readouterr().err
