"""E-H19 1（メモリの削減）: MLX の drafter の常駐を減らす変更が、値を変えないこと。

- a 線形を BF16 で常駐（`nvfp4_decode` の出力のまま）。FP32 の左辺との積は、FP32 の重みで掛けた従来と bit 一致。
- b selector の codebook は numpy の写し 1 本だけ（mx の FP32 を持たない）。草案は従来と一致。
- c embed は target の行（`backend.embedding`）を使い、丸ごとの BF16 の複製を持たない。行は `dense_matrix_bf16` の行と bit 一致。
- d lm_head は target の `backend.linear` を使う（草案の logits は変わりうる。出力の一致は test_mlx_speculative が見る）。
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")


def _packed(shape: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    from tests.dflash2_dist_support import random_weights
    from tests.test_mlx_draft_source import _mx
    from vtrino_engine.backends.reference.drafter_nvfp4 import file_tensors

    named = random_weights(shape)
    return named, {name: _mx(value) for name, (_dtype, value) in file_tensors(named).items()}


def test_linear_weights_are_kept_in_bf16_and_products_match_fp32_weights_bitwise() -> None:
    from tests.dflash2_dist_support import drafter_shape
    from vtrino_engine.backends.mlx.drafter import mlx_weights
    from vtrino_engine.dist.drafter_layout import is_linear

    shape = drafter_shape(hidden=64, vocab=96)
    _, packed = _packed(shape)
    weights = mlx_weights(shape, packed)
    rng = np.random.default_rng(0)
    linear = [n for n in weights if is_linear(n)]
    assert linear and all(weights[n].dtype == mx.bfloat16 for n in linear)
    for name in linear:
        w = weights[name]
        x = mx.array(rng.standard_normal((5, w.shape[1])).astype(np.float32))
        got = x @ w.T  # 使う側と同じ形（FP32 の左辺 × BF16 の重み）
        want = x @ w.astype(mx.float32).T  # 従来（FP32 で常駐した重み）
        assert got.dtype == mx.float32
        assert np.array_equal(np.array(got), np.array(want)), name


def test_draft_source_keeps_one_host_copy_of_codebooks_and_no_full_embed_or_lm_head() -> None:
    from tests.dflash2_dist_support import drafter_shape
    from vtrino_engine.backends.mlx.draft_source import MLXDraftSource

    shape = drafter_shape(hidden=16, vocab=64)
    _, packed = _packed(shape)
    rng = np.random.default_rng(1)
    table = mx.array((rng.standard_normal((64, 16)) * 0.2).astype(np.float32)).astype(mx.bfloat16)
    src = MLXDraftSource.from_tensors(shape, packed, embed=lambda ids: mx.take(table, mx.array(ids), axis=0),
                                      lm_head=lambda x: (x @ table.T))
    assert "candidate_selector.predecessor_codebook" not in src.weights
    assert "candidate_selector.successor_codebook" not in src.weights
    assert all(isinstance(c, np.ndarray) for c in src.codebooks)
    assert callable(src.embed) and callable(src.lm_head)


def test_callable_embed_and_lm_head_give_the_same_drafts_as_full_arrays() -> None:
    """embed・lm_head を行・積の関数で渡しても、同じ値の関数なら草案は配列で渡した従来と同じ。"""
    from tests.dflash2_dist_support import drafter_shape
    from tests.test_mlx_draft_source import _rand_taps
    from vtrino_engine.backends.mlx.draft_source import MLXDraftSource

    shape = drafter_shape(hidden=16, vocab=64)
    _, packed = _packed(shape)
    rng = np.random.default_rng(7)
    embed = (rng.standard_normal((64, 16)) * 0.2).astype(np.float32)
    lm_head = (rng.standard_normal((64, 16)) * 0.2).astype(np.float32)
    e_bf, h_bf = mx.array(embed).astype(mx.bfloat16), mx.array(lm_head).astype(mx.bfloat16)
    old = MLXDraftSource.from_tensors(shape, packed, embed=embed, lm_head=lm_head)
    new = MLXDraftSource.from_tensors(shape, packed, embed=lambda ids: mx.take(e_bf, mx.array(ids), axis=0),
                                      lm_head=lambda x: x @ h_bf.T)
    taps = _rand_taps(rng, shape, 9)
    for src in (old, new):
        src.observe_inputs(tuple({k: mx.array(v[k]) for k in shape.layer_ids} for v in taps))
    for block in (4, 8):
        for anchor in (3, 1, 5):
            assert old.draft(anchor, block, old.observed) == new.draft(anchor, block, new.observed)


def test_backend_embedding_rows_match_the_dense_bf16_rows() -> None:
    from vtrino_engine.backends.mlx.backend import MLXBackend

    rng = np.random.default_rng(2)
    table = (rng.standard_normal((300, 32)) * 0.3).astype(np.float32)
    import torch

    weights = {"embed.weight": torch.from_numpy(table).to(torch.bfloat16)}
    backend = MLXBackend()
    placed, _ = backend.place_weights(weights)
    dense = np.array(backend.dense_matrix_bf16(placed, "embed.weight").astype(mx.float32))
    ids = (0, 5, 299, 5, 17)
    rows = np.array(backend.embedding(ids, placed["embed.weight"]).astype(mx.float32))
    assert np.array_equal(rows, dense[list(ids)])


def test_loader_opens_the_embedding_as_a_memmap_with_the_same_values(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """embedding は file の memmap（RAM へ全体を読まない）で開き、値は全体を読んだ場合と同じ（E-H19 2）。"""
    torch = pytest.importorskip("torch")
    from tests.test_reference_loader import _write_distribution
    from vtrino_engine.backends.reference import loader as ld
    from vtrino_engine.dist.io import read_tensors
    from vtrino_engine.engine import toy_geometry

    calls: list[np.memmap] = []
    real = ld._memmap_bf16

    def spy(path: Any, tensor: Any) -> Any:
        out = real(path, tensor)
        calls.append(out)
        return out

    monkeypatch.setattr(ld, "_memmap_bf16", spy)
    _, sha = _write_distribution(tmp_path, toy_geometry())
    loaded = ld.load_distribution(tmp_path, manifest_sha256=sha)
    embed = loaded.weights["embed.weight"]
    assert len(calls) == 1 and embed is calls[0] and embed.dtype == torch.bfloat16
    raw = read_tensors(tmp_path / "non-routed" / "global.safetensors")[ld.PREFIX + "embed_tokens.weight"]
    full = torch.frombuffer(bytearray(raw.read(0, raw.spec.size)), dtype=torch.bfloat16).reshape(raw.spec.shape)
    assert torch.equal(embed, full)
