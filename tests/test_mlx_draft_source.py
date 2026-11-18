"""MLX の drafter アダプタ（E-G）の検査: reference の DFlashDraftSource と同じ草案を出し、KV 再利用の snapshot/restore が働く。

Metal が要る（無ければ skip）。reference 側の torch は、比較の基準として本ファイルの中だけで読む（MLX 経路の実行には使わない）。
toy の tap（MLX と reference が同じ値を持つ）を観測し、位置を進めて草案を比べる。
"""

from __future__ import annotations

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
_METAL = mx.default_device().type == mx.DeviceType.gpu
metal_only = pytest.mark.skipif(not _METAL, reason="MLX の既定 device が Metal GPU でない")


def _rand_taps(rng: np.random.Generator, shape: object, n: int) -> list[dict[int, np.ndarray]]:
    """層ごとの tap（BF16 の値を FP32 で持つ・[H]）を n 行。"""
    h = shape.hidden  # type: ignore[attr-defined]
    rows = []
    for _ in range(n):
        rows.append({k: (rng.standard_normal(h) * 0.5).astype(np.float32) for k in shape.layer_ids})  # type: ignore[attr-defined]
    return rows


@metal_only
def test_mlx_draft_source_matches_reference_draft_source_on_the_same_taps() -> None:
    """同じ tap の列・同じ位置で、MLX アダプタの草案が reference アダプタの草案と一致する（block 4・8）。"""
    import torch

    from tests.dflash2_dist_support import drafter_shape, random_weights
    from vtrino_engine.backends.mlx.draft_source import MLXDraftSource
    from vtrino_engine.backends.reference.draft_source import DFlashDraftSource
    from vtrino_engine.backends.reference.drafter import DrafterWeights

    shape = drafter_shape(hidden=16, vocab=64)
    named = random_weights(shape)
    rng = np.random.default_rng(7)
    embed = (rng.standard_normal((64, 16)) * 0.2).astype(np.float32)
    lm_head = (rng.standard_normal((64, 16)) * 0.2).astype(np.float32)
    taps = _rand_taps(rng, shape, 9)

    ref = DFlashDraftSource(weights=DrafterWeights.from_tensors(shape, named), shape=shape,
                            embed=torch.from_numpy(embed).to(torch.bfloat16), lm_head=torch.from_numpy(lm_head).to(torch.bfloat16))
    mlx_src = MLXDraftSource.from_tensors(shape, {k: v.numpy() for k, v in named.items()},
                                          embed=embed, lm_head=lm_head)
    for src, label in ((ref, "ref"), (mlx_src, "mlx")):
        del label
        src.observe_inputs(tuple({k: _as(src, v[k]) for k in shape.layer_ids} for v in taps))
    for block in (4, 8):
        for anchor in (3, 1):
            position = mlx_src.observed
            a = ref.draft(anchor, block, position)
            b = mlx_src.draft(anchor, block, position)
            assert tuple(a) == tuple(b), (block, anchor, position)


def _as(src: object, value: np.ndarray) -> object:
    """reference は torch、MLX は mx の tensor を観測へ渡す（同じ値・それぞれの型）。"""
    if type(src).__module__.startswith("vtrino_engine.backends.mlx"):
        return mx.array(value).astype(mx.bfloat16)
    import torch

    return torch.from_numpy(value).to(torch.bfloat16)


@metal_only
def test_mlx_draft_source_snapshot_restore_round_trips_the_window() -> None:
    """KV 再利用（F4）: snapshot → 観測を進める → restore で、草案が snapshot 時点と一致する。"""
    from tests.dflash2_dist_support import drafter_shape, random_weights
    from vtrino_engine.backends.mlx.draft_source import MLXDraftSource

    shape = drafter_shape(hidden=16, vocab=64)
    rng = np.random.default_rng(11)
    embed = (rng.standard_normal((64, 16)) * 0.2).astype(np.float32)
    lm_head = (rng.standard_normal((64, 16)) * 0.2).astype(np.float32)
    src = MLXDraftSource.from_tensors(shape, {k: v.numpy() for k, v in random_weights(shape).items()},
                                      embed=embed, lm_head=lm_head)
    first = _rand_taps(rng, shape, 6)
    src.observe_inputs(tuple({k: mx.array(r[k]).astype(mx.bfloat16) for k in shape.layer_ids} for r in first))
    state = src.snapshot()
    before = src.draft(2, 4, src.observed)
    more = _rand_taps(rng, shape, 3)
    src.observe_inputs(tuple({k: mx.array(r[k]).astype(mx.bfloat16) for k in shape.layer_ids} for r in more))
    src.restore(state)
    assert tuple(src.draft(2, 4, src.observed)) == tuple(before)
    with pytest.raises(Exception, match="BLOCK"):
        src.restore(type(state)(observed=state.observed, tail=state.tail[:-1]))
