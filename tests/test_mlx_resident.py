"""MLX 第3段: routed expert の MLX 常駐（差分書換え）と gather_qmm の計算、FP8 dense linear の tile 復元。

toy 合成重みで検査する（実寸法の計測は probe）。参照（torch・CPU）と bf16 許容差で比べる。
"""

from __future__ import annotations

import numpy as np
import pytest

# MLX が無い環境（Linux・CUDA host、CPU-only CI）では収集で落とさず skip する。
mx = pytest.importorskip("mlx.core")
torch = pytest.importorskip("torch")


from vtrino_engine.backends.base import Geometry, Route
from vtrino_engine.backends.mlx import backend as backend_mod
from vtrino_engine.backends.mlx.backend import MLXBackend
from vtrino_engine.backends.mlx.resident import MLXResidentPool, expert_arrays
from vtrino_engine.backends.reference.ops import ReferenceBackend
from vtrino_engine.backends.reference.synthetic import synthetic_model
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.shared_slot import SharedStore


def _np(value: object) -> np.ndarray:
    if isinstance(value, mx.array):
        return np.array(value.astype(mx.float32))
    if isinstance(value, torch.Tensor):
        return value.detach().float().cpu().numpy()
    return np.asarray(value)


def _pool(model: object, slots: int, block: int) -> MLXResidentPool:
    cfg = model.cfg  # type: ignore[attr-defined]
    store = SharedStore(slots=slots, layers=cfg.layers, experts=cfg.experts, min_k=cfg.top_k)
    return MLXResidentPool(store, lambda layer, expert: model.experts[layer][expert], block=block)  # type: ignore[attr-defined]


def _pool_bits(sets: list[tuple[int, ...]], layers: int, experts: int) -> np.ndarray:
    pool = np.zeros((layers, experts), dtype=bool)
    for layer, allowed in enumerate(sets):
        pool[layer, list(allowed)] = True
    return pool


def _slot_row(pool: MLXResidentPool, slot: int, proj: str) -> tuple[np.ndarray, np.ndarray, float]:
    """置き場の 1 slot の (W, S, G)（検査用の読出し）。"""
    blk = pool.blocks[slot // pool.block]
    assert blk is not None
    i = slot % pool.block
    return np.array(blk.w[proj][i]), np.array(blk.s[proj][i]), float(np.array(blk.g[proj][i]))


def test_switch_rewrites_only_the_diff_and_keeps_other_slots() -> None:
    """pool の切替えは差分の slot だけを書き換える（書換え数＝差分数）。残った slot の bit は変わらない。"""
    model = synthetic_model(Geometry.toy())
    cfg = model.cfg
    pool = _pool(model, slots=4 * 11, block=4)
    a = [tuple(range(11)) for _ in range(cfg.layers)]
    assert pool.switch(_pool_bits(a, cfg.layers, cfg.experts)) == 44
    before = {(lay, e): int(pool.slots_of(lay, np.array([e]))[0]) for lay in range(cfg.layers) for e in range(11)}
    rows_before = {s: _slot_row(pool, s, "gate") for s in range(44)}
    b = [tuple(range(1, 12)) for _ in range(cfg.layers)]
    count = pool.switch(_pool_bits(b, cfg.layers, cfg.experts))
    assert count == cfg.layers  # 層ごとに expert 11 が新しく入る（expert 0 は追い出し）
    assert pool.loaded == 44 + count
    for lay in range(cfg.layers):
        for e in range(1, 11):
            assert int(pool.slots_of(lay, np.array([e]))[0]) == before[(lay, e)]  # 残った expert は同じ slot
    moved = {int(pool.slots_of(lay, np.array([11]))[0]) for lay in range(cfg.layers)}
    assert len(moved) == count
    for s in range(44):
        if s in moved:
            continue
        w0, s0, g0 = rows_before[s]
        w1, s1, g1 = _slot_row(pool, s, "gate")
        assert np.array_equal(w0, w1) and np.array_equal(s0, s1) and g0 == g1  # 差分外の slot は bit 一致
    with pytest.raises(BlockError, match="pool miss"):
        pool.slots_of(0, np.array([0]))


def test_rebuilds_are_per_touched_block_not_per_store() -> None:
    """1 切替えで作り直す block は差分を含む block だけ（全体の作り直しをしない）。"""
    model = synthetic_model(Geometry.toy())
    cfg = model.cfg
    pool = _pool(model, slots=cfg.layers * 10, block=4)
    pool.switch(_pool_bits([tuple(range(10))] * cfg.layers, cfg.layers, cfg.experts))
    base = pool.block_rebuilds
    one = [tuple(range(10))] * (cfg.layers - 1) + [tuple(range(1, 11))]
    count = pool.switch(_pool_bits(one, cfg.layers, cfg.experts))
    assert count == 1 and pool.block_rebuilds - base <= 1


def test_resident_bytes_equal_the_source_expert() -> None:
    """常駐の MLX 配列は元 expert の packed nibble・E4M3 生 byte・global をそのまま持つ（再量子化しない）。"""
    model = synthetic_model(Geometry.toy())
    cfg = model.cfg
    pool = _pool(model, slots=cfg.layers * cfg.experts, block=5)
    pool.switch(_pool_bits([tuple(range(cfg.experts))] * cfg.layers, cfg.layers, cfg.experts))
    for layer, expert in [(0, 0), (2, 7), (3, 11)]:
        slot = int(pool.slots_of(layer, np.array([expert]))[0])
        want = expert_arrays(model.experts[layer][expert])
        for proj in ("gate", "up", "down"):
            w, s, g = _slot_row(pool, slot, proj)
            assert np.array_equal(w, np.array(want[proj][0]))
            assert np.array_equal(s, np.array(want[proj][1]))
            assert float(np.array(g).reshape(-1)[0]) == float(np.array(want[proj][2]).reshape(-1)[0])


def test_gather_qmm_routed_moe_matches_reference_within_bf16() -> None:
    """常駐の gather_qmm（nvfp4・per-expert global）の routed_moe が参照（torch・FP32 加算）と bf16 許容差で一致する。"""
    torch.manual_seed(3)
    model = synthetic_model(Geometry.toy())
    cfg = model.cfg
    pool = _pool(model, slots=cfg.layers * cfg.experts, block=4)
    pool.switch(_pool_bits([tuple(range(cfg.experts))] * cfg.layers, cfg.layers, cfg.experts))
    layer = 1
    rng = np.random.default_rng(7)
    n = 9
    x = torch.from_numpy(rng.standard_normal((n, cfg.hidden), dtype=np.float32) * 0.5).to(torch.bfloat16)
    ids = np.stack([rng.choice(cfg.experts, size=10, replace=False) for _ in range(n)]).astype(np.int64)
    weights = torch.softmax(torch.from_numpy(rng.standard_normal((n, 10), dtype=np.float32)), dim=-1)
    want = _np(ReferenceBackend().routed_moe(x, Route(torch.from_numpy(ids), weights.float()), model.experts[layer],
                                             {e: e for e in range(cfg.experts)}))
    xm = mx.array(x.view(torch.int16).numpy()).view(mx.bfloat16)
    got = _np(MLXBackend().routed_moe(xm, Route(mx.array(ids), mx.array(weights.float().numpy())), pool.layer(layer),
                                      {e: e for e in range(cfg.experts)}))
    assert np.allclose(got, want, atol=0.01, rtol=0.01), float(np.abs(got - want).max())


def test_resident_moe_blocks_on_pool_miss_and_on_non_identity_map() -> None:
    """pool 外の expert は黙って 0 にせず BLOCK。expert_map が恒等でなければ BLOCK（参照の slot 写しを作らない）。"""
    model = synthetic_model(Geometry.toy())
    cfg = model.cfg
    pool = _pool(model, slots=cfg.layers * 10, block=4)
    pool.switch(_pool_bits([tuple(range(10))] * cfg.layers, cfg.layers, cfg.experts))
    mlx_b = MLXBackend()
    x = mx.zeros((1, cfg.hidden), dtype=mx.bfloat16)
    ok_ids = np.array([list(range(10))], dtype=np.int64)
    route_ok = Route(mx.array(ok_ids), mx.array(np.full((1, 10), 0.1, dtype=np.float32)))
    mlx_b.routed_moe(x, route_ok, pool.layer(0), {e: e for e in range(cfg.experts)})
    bad_ids = np.array([[0, 1, 2, 3, 4, 5, 6, 7, 8, 11]], dtype=np.int64)
    route_bad = Route(mx.array(bad_ids), mx.array(np.full((1, 10), 0.1, dtype=np.float32)))
    with pytest.raises(BlockError, match="pool miss"):
        mlx_b.routed_moe(x, route_bad, pool.layer(0), {e: e for e in range(cfg.experts)})
    with pytest.raises(BlockError, match="expert_map"):
        mlx_b.routed_moe(x, route_ok, pool.layer(0), {e: (e + 1) % cfg.experts for e in range(cfg.experts)})


def test_fp8_linear_tiled_restore_matches_single_tile(monkeypatch: pytest.MonkeyPatch) -> None:
    """FP8 block128 の dense linear を行 tile ごとに復元しても、1 tile（全体）の結果と一致する（tile 境界を跨ぐ）。

    512 行の合成 FP8（E4M3 code と BF16 block scale）を使う。tile は 128 行（4 格子）ずつ。
    """
    from vtrino_engine.backends.reference.ops import e4m3_encode

    rng = np.random.default_rng(1)
    out_f, in_f = 512, 256
    codes = e4m3_encode(torch.from_numpy(rng.standard_normal((out_f, in_f), dtype=np.float32) * 0.5))
    scale = torch.from_numpy(2.0 ** rng.integers(-3, 3, size=(out_f // 128, in_f // 128)).astype(np.float32)).to(torch.bfloat16)  # 2 の冪は厳密に表せる
    weights = {"w": backend_mod.as_mx(codes), "w.scale": backend_mod.as_mx(scale)}
    backend = MLXBackend()
    a = mx.array(rng.standard_normal((5, in_f), dtype=np.float32)).astype(mx.bfloat16)
    monkeypatch.setattr(backend_mod, "DENSE_TILE_ROWS", 10**9)
    full = _np(backend.linear(a, weights, "w"))
    monkeypatch.setattr(backend_mod, "DENSE_TILE_ROWS", 128)
    tiled = _np(backend.linear(a, weights, "w"))
    assert tiled.shape == full.shape == (5, out_f)
    assert np.array_equal(tiled, full), float(np.abs(tiled - full).max())


def test_fp8_tile_must_align_with_block_scale() -> None:
    """tile の行数は block128 の倍数でなければ BLOCK（scale の格子を跨いで黙って復元しない）。"""
    with pytest.raises(BlockError):
        backend_mod.check_dense_tile(100)
    backend_mod.check_dense_tile(256)
