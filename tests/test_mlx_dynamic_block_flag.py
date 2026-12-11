"""E-H18（実験、既定 off）: MLX の動的置き場の block の大きさ（`--mlx-dynamic-block`）。

- 既定は 32（従来）。1 は expert の読込みの書込みが速いが、prefill の数値が変わりうる（MLX の kernel の選び方）。
- decode の形（1〜8 token × top-10）では、実寸（hidden 2560・inter 640）で block 1 と 32 の出力が bit 一致する。
- toy の寸法（入力次元 16）は MLX 0.32.4 の gather_qmm が scale の末尾の先を読むので、block 1 の値の検査は実寸で行う。
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from vtrino_engine.errors import BlockError

HIDDEN, INTER, GROUP = 2560, 640, 16


def _expert(seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {}
    for proj, (o, i) in {"gate": (INTER, HIDDEN), "up": (INTER, HIDDEN), "down": (HIDDEN, INTER)}.items():
        out[proj] = rng.integers(0, 256, (o, i // 2), dtype=np.uint8)
        out[proj + ".scale"] = rng.integers(0x30, 0x38, (o, i // GROUP), dtype=np.uint8)
        out[proj + ".global"] = np.array([1.0], dtype=np.float32)
    return out


def test_backend_dynamic_block_defaults_to_32_and_reaches_the_store() -> None:
    from vtrino_engine.backends.mlx.backend import MLXBackend
    from vtrino_engine.routed.shared_slot import SharedStore

    store = SharedStore(slots=480, layers=48, experts=512, min_k=10, reserve=2)
    assert MLXBackend().make_dynamic_store(store, lambda layer, e: _expert(e)).block == 32
    assert MLXBackend(dynamic_block=1).make_dynamic_store(store, lambda layer, e: _expert(e)).block == 1
    with pytest.raises(BlockError, match="dynamic_block"):
        MLXBackend(dynamic_block=0)


def test_cli_flag_reaches_mlx_only(monkeypatch: pytest.MonkeyPatch) -> None:
    from vtrino_engine import cli, serve

    got: dict[str, Any] = {}

    def fake_run(**kwargs: Any) -> int:
        got.update(kwargs)
        return 0

    monkeypatch.setattr(serve, "run_distribution_server", fake_run)
    base = ["serve", "--root", "/nonexistent", "--manifest-sha256", "0" * 64]
    assert cli.main([*base, "--backend", "mlx", "--mlx-dynamic-block", "32"]) == 0
    assert got["mlx_dynamic_block"] == 32
    assert cli.main([*base, "--backend", "mlx"]) == 0
    assert got["mlx_dynamic_block"] == 1
    assert cli.main([*base, "--backend", "torch", "--device", "cpu", "--mlx-dynamic-block", "1"]) == 2
    assert cli.main([*base, "--backend", "mlx", "--mlx-dynamic-block", "0"]) == 2


def test_block_1_matches_block_32_bitwise_for_decode_shapes_at_real_size() -> None:
    """実寸の合成重み（24 expert）で、decode と検証 block の形（1・4・8 token × top-10）の routed の出力が block 1 と 32 で bit 一致。"""
    from vtrino_engine.backends.base import Route
    from vtrino_engine.backends.mlx.backend import MLXBackend
    from vtrino_engine.backends.mlx.dynamic_store import MLXDynamicStore

    pool = [_expert(e) for e in range(24)]
    outs: dict[int, list[np.ndarray]] = {}
    for blk in (32, 1):
        store = MLXDynamicStore(capacity=24, layers=48, experts=512, get_expert=lambda layer, e: pool[e], block=blk)
        store.resident.fill([(0, e) for e in np.random.default_rng(3).permutation(24).tolist()])
        backend = MLXBackend(dynamic_block=blk)
        rng = np.random.default_rng(7)
        res = []
        for n in (1, 4, 8):
            ids = np.stack([rng.choice(24, 10, replace=False) for _ in range(n)]).astype(np.int64)
            w = np.full((n, 10), 0.1, dtype=np.float32)
            x = mx.array(rng.standard_normal((n, HIDDEN)).astype(np.float32)).astype(mx.bfloat16)
            out = backend.routed_moe(x, Route(ids=ids, weights=w), store.layer(0), {e: e for e in range(512)})
            res.append(np.array(out.astype(mx.float32)))
        outs[blk] = res
    for a, b in zip(outs[32], outs[1], strict=True):
        assert np.array_equal(a, b)
