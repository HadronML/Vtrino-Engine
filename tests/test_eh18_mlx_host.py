"""E-H18 B 段 1（値を変えない）: MLX の decode の host の手間の削減の検査。

1. 層ごとの常駐 ID の索引（`DynamicResident._by_layer`）が、どの操作の後も LRU から作り直したものと一致する。
2. expert の名前の解析（compile 済みの正規表現）が、従来の式（expert ごとに組み立てる）と同じ結果・同じ拒否になる。
3. MLX の dense FP8 の検査（NaN・BF16 厳密性）は同じ配列で 1 回だけ。2 回目以降の出力は 1 回目と bit 一致。NaN は 1 回目で拒否。
"""
from __future__ import annotations

import random
import re
from typing import Any

import numpy as np
import pytest

from vtrino_engine.errors import BlockError
from vtrino_engine.routed.dynamic import DynamicResident


def _index_from_lru(cache: DynamicResident) -> list[tuple[int, ...]]:
    return [tuple(sorted(e for (lay, e) in cache.order() if lay == layer)) for layer in range(cache.layers)]


def test_layer_index_matches_the_lru_after_every_operation() -> None:
    rng = random.Random(11)
    cache = DynamicResident(10, 3, 12, reserve_slots=6)
    cache.fill([(0, 1), (1, 2), (2, 3)])
    for step in range(200):
        op = rng.choice(["admit", "many", "touch", "reserve", "pool", "restore"])
        free_keys = [(layer, e) for layer in range(3) for e in range(12) if not cache.present((layer, e))]
        if op == "admit":
            cache.admit(rng.choice(free_keys))
        elif op == "many":
            cache.admit_many(rng.sample(free_keys, 3))
        elif op == "touch" and cache.order():
            cache.touch(rng.sample(cache.order(), min(2, len(cache.order()))))
        elif op == "reserve":
            cache.begin_reserve(4)
            keys = rng.sample(free_keys, 3)
            cache.reserve_keys(keys)
            for key in keys[:rng.randint(0, 3)]:
                cache.install_reserved(key, at_head=rng.random() < 0.5)
            cache.end_reserve()
        elif op == "pool":
            new = tuple(tuple(sorted(rng.sample(range(12), 3))) for _ in range(3))
            cache.pool_loader(None, new)
        elif op == "restore":
            snap = cache.snapshot()
            cache.admit_many(rng.sample(free_keys, 2))
            cache.restore(snap)
        want = _index_from_lru(cache)
        assert [cache.resident_ids(layer) for layer in range(3)] == want, (step, op)


def _old_expert_pieces(layer: int, expert: int, record: Any) -> list[Any]:
    """変更前の `expert_pieces`（expert ごとに正規表現を組み立てる）。比較の正本。"""
    from vtrino_engine.backends.reference.loader import PREFIX, ExpertPiece

    out = []
    pattern = rf"{re.escape(PREFIX)}layers\.{layer}\.mlp\.experts\.{expert}\.(gate|up|down)_proj\.(weight|weight_scale|weight_scale_2)"
    for t in record.tensors:
        m = re.fullmatch(pattern, t.name)
        if m is None:
            raise BlockError(f"BLOCK unexpected routed tensor name: {t.name}")
        key = m[1] + {"weight": "", "weight_scale": ".scale", "weight_scale_2": ".global"}[m[2]]
        out.append(ExpertPiece(key=key, begin=t.offset - record.offset, size=t.size, dtype=t.dtype, shape=t.shape))
    return out


def test_expert_pieces_matches_the_old_parser(tmp_path: Any) -> None:
    from dataclasses import replace

    from tests.test_reference_loader import _write_distribution
    from vtrino_engine.backends.reference.loader import expert_pieces
    from vtrino_engine.engine import Engine, EngineConfig, toy_geometry

    _, sha = _write_distribution(tmp_path, toy_geometry())
    eng = Engine.from_distribution(tmp_path, manifest_sha256=sha, config=EngineConfig(speculative=None))
    source = eng.dynamic.resident.source  # 配布の ExpertSource（SourceDynamicResident が持つ）
    g = toy_geometry()
    for layer in range(g.layers):
        for expert in range(g.experts):
            record = source.record(layer, expert)
            assert expert_pieces(layer, expert, record) == _old_expert_pieces(layer, expert, record)
    record = source.record(1, 2)
    for wrong_layer, wrong_expert in ((2, 2), (1, 3), (11, 2)):
        with pytest.raises(BlockError, match="unexpected routed tensor name"):
            expert_pieces(wrong_layer, wrong_expert, record)
    bad = replace(record, tensors=(replace(record.tensors[0], name=record.tensors[0].name.replace("layers.1.", "layers.01.")),
                                   *record.tensors[1:]))
    with pytest.raises(BlockError, match="unexpected routed tensor name"):
        expert_pieces(1, 2, bad)


def test_mlx_dense_fp8_is_checked_once_per_array_and_values_are_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    mx = pytest.importorskip("mlx.core")
    from vtrino_engine.backends.mlx import quant as q
    from vtrino_engine.backends.mlx.backend import MLXBackend

    rng = np.random.default_rng(0)
    codes = rng.integers(0x20, 0x50, (256, 256), dtype=np.uint8)  # 有限な E4M3（0x7F・0xFF を含まない）
    weights = {"w": mx.array(codes), "w.scale": mx.array(np.full((2, 2), 0.5, np.float32)).astype(mx.bfloat16)}
    x = mx.array(rng.standard_normal((3, 256)).astype(np.float32)).astype(mx.bfloat16)
    calls = {"checked": 0}
    real = q.e4m3_decode

    def counting(code: Any) -> Any:
        calls["checked"] += 1
        return real(code)

    monkeypatch.setattr(q, "e4m3_decode", counting)
    backend = MLXBackend()
    first = np.array(backend.linear(x, weights, "w").astype(mx.float32))
    n_first = calls["checked"]
    dense_first = np.array(backend._dense_bf16(weights, "w").astype(mx.float32))
    for _ in range(3):
        assert np.array_equal(np.array(backend.linear(x, weights, "w").astype(mx.float32)), first)
        assert np.array_equal(np.array(backend._dense_bf16(weights, "w").astype(mx.float32)), dense_first)
    assert n_first >= 1 and calls["checked"] == n_first  # 2 回目以降は検査なしの復元
    bad_codes = codes.copy()
    bad_codes[3, 5] = 0x7F  # E4M3 の NaN
    bad = {"w": mx.array(bad_codes), "w.scale": weights["w.scale"]}
    with pytest.raises(ValueError, match="NaN"):
        MLXBackend().linear(x, bad, "w")
    with pytest.raises(ValueError, match="NaN"):
        MLXBackend()._dense_bf16(bad, "w")


def test_mlx_compiled_dequant_matches_the_eager_formula_bitwise() -> None:
    """検査済みの FP8 の復元を mx.compile した経路（段 2）が、eager の式（block_dequant → BF16）と bit 一致（linear・_dense_bf16）。"""
    mx = pytest.importorskip("mlx.core")
    from vtrino_engine.backends.mlx import quant as q
    from vtrino_engine.backends.mlx.backend import DENSE_TILE_ROWS, MLXBackend

    rng = np.random.default_rng(1)
    codes = mx.array(rng.integers(0x20, 0x48, (640, 384), dtype=np.uint8))
    scale = mx.array((2.0 ** rng.integers(-9, -3, (5, 3))).astype(np.float32)).astype(mx.bfloat16)  # BF16 で厳密に表せる積になる 2 の冪
    weights = {"w": codes, "w.scale": scale}
    backend = MLXBackend()
    for n in (1, 8, 64):
        x = mx.array(rng.standard_normal((n, 384)).astype(np.float32)).astype(mx.bfloat16)
        backend.linear(x, weights, "w")  # 1 回目（検査）
        got = backend.linear(x, weights, "w")  # 2 回目（compile 済みの復元）
        parts = []
        for r0 in range(0, 640, DENSE_TILE_ROWS):
            r1 = min(640, r0 + DENSE_TILE_ROWS)
            tile = q.bf(q.block_dequant(codes[r0:r1], scale[r0 // 128:-(-r1 // 128)]))
            parts.append(mx.matmul(x, tile.T))
        want = mx.concatenate(parts, axis=1)
        assert np.array_equal(np.array(got.astype(mx.float32)), np.array(want.astype(mx.float32)))
    backend._dense_bf16(weights, "w")
    dense = backend._dense_bf16(weights, "w")
    assert np.array_equal(np.array(dense.astype(mx.float32)), np.array(q.bf(q.block_dequant(codes, scale)).astype(mx.float32)))


def test_mlx_gdn_small_chunk_is_bit_identical_to_chunk32_at_real_dims() -> None:
    """decode・検証 block の行数（1〜15）で、小さい chunk の再帰が chunk 32 と bit 一致する（実寸の head 数・次元）。"""
    mx = pytest.importorskip("mlx.core")
    from vtrino_engine.backends.mlx.backend import GDN_CHUNK, _gdn_chunk_for, _gdn_scan

    assert GDN_CHUNK == 32
    vh, kd, vd = 48, 128, 128
    for seed in range(2):
        rng = np.random.default_rng(seed)

        def arr(*shape: int, sc: float = 1.0, rng: Any = rng) -> Any:
            return mx.array((rng.standard_normal(shape) * sc).astype(np.float32))

        s0 = arr(vh, kd, vd, sc=0.1)
        for n in range(1, 16):
            q, k, v = arr(n, vh, kd, sc=0.1), arr(n, vh, kd, sc=0.1), arr(n, vh, vd)
            g, b = -mx.abs(arr(n, vh, sc=0.1)), mx.sigmoid(arr(n, vh))
            assert _gdn_chunk_for(n) < 32
            got = _gdn_scan(q, k, v, g, b, s0, _gdn_chunk_for(n))
            want = _gdn_scan(q, k, v, g, b, s0, 32)
            for x, y in zip(got, want, strict=True):
                assert np.array_equal(np.array(x), np.array(y)), (seed, n)
    assert _gdn_chunk_for(16) == 32 and _gdn_chunk_for(1000) == 32


def test_topk_stable_desc_matches_stable_argsort_including_ties() -> None:
    """drafter の候補（top-k）が `argsort(-x, stable)[:, :k]` と同じ index・同じ順になる（同値・±0・大きい語彙）。"""
    pytest.importorskip("mlx.core")
    from vtrino_engine.backends.mlx.drafter import topk_stable_desc

    rng = np.random.default_rng(3)
    cases = [rng.standard_normal((7, 248320)).astype(np.float32),
             rng.integers(-3, 4, (5, 1000)).astype(np.float32),  # 同値だらけ
             np.where(rng.random((4, 64)) < 0.5, 0.0, -0.0).astype(np.float32),  # +0 と -0
             np.full((2, 50), 1.5, dtype=np.float32)]
    cases[0][0, [10, 200, 30000]] = cases[0][0].max()  # 最大値の同値
    for values in cases:
        for k in (1, 8, 16):
            want = np.argsort(-values, axis=-1, kind="stable")[:, :k]
            assert np.array_equal(topk_stable_desc(values, k), want), (values.shape, k)
    nan = rng.standard_normal((2, 40)).astype(np.float32)
    nan[1, 7] = np.nan
    assert np.array_equal(topk_stable_desc(nan, 8), np.argsort(-nan, axis=-1, kind="stable")[:, :8])


def test_mlx_sample_with_top_k_matches_the_full_sort() -> None:
    """MLX の sample（top_k あり）が、全体を並べる従来の式と同じ token を返す（同値の logits・境界の uniform を含む）。"""
    mx = pytest.importorskip("mlx.core")
    from vtrino_engine.backends.base import Sampling
    from vtrino_engine.backends.mlx import backend as mb

    def old_sample(logits: np.ndarray, policy: Any, history: tuple[int, ...], uniform: float) -> int:
        a = logits.astype(np.float64).copy()
        counts = np.bincount(np.array(history, dtype=np.int64), minlength=a.size).astype(np.float64) if history else np.zeros(a.size)
        seen = counts > 0
        a = np.where(seen, np.where(a > 0, a / policy.repetition, a * policy.repetition), a)
        a = a - policy.presence * seen - policy.frequency * counts
        a = a / policy.temperature
        order = np.argsort(-a, kind="stable")[: policy.top_k]
        probs = mb._softmax_np(a[order])
        keep = probs >= probs[0] * policy.min_p
        order, probs = order[keep], probs[keep]
        cum = np.cumsum(probs)
        keep_top_p = (cum - probs) < policy.top_p
        order, probs = order[keep_top_p], probs[keep_top_p]
        probs = probs / probs.sum()
        index = int(np.searchsorted(np.cumsum(probs), uniform, side="right"))
        return int(order[min(index, len(order) - 1)])

    backend = mb.MLXBackend()
    rng = np.random.default_rng(4)
    for trial in range(40):
        vocab = int(rng.choice([50, 4096, 248320]))
        logits = rng.standard_normal(vocab).astype(np.float32) * 3
        if trial % 3 == 0:
            logits = np.round(logits).astype(np.float32)  # 同値を多く
        policy = Sampling(temperature=float(rng.choice([0.6, 1.0])), top_p=float(rng.choice([0.8, 0.95, 1.0])),
                          top_k=int(rng.choice([1, 20, 64, vocab + 5])), min_p=float(rng.choice([0.0, 0.05])),
                          presence=float(rng.choice([0.0, 0.5])), frequency=0.0, repetition=float(rng.choice([1.0, 1.1])))
        history = tuple(int(x) for x in rng.integers(0, vocab, int(rng.integers(0, 30))))
        uniform = float(rng.random())
        got = backend.sample(mx.array(logits), policy, history, uniform=uniform)
        assert got == old_sample(logits, policy, history, uniform), trial
