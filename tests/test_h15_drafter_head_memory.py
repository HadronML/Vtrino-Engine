"""2026-11-28 実機（RTX 3060）で見つけた drafter の起動時 OOM の回帰テスト（CPU）。

- lm_head（FP8）の BF16 への厳密復元を行の区切りごとに行い、全量の `dense_matrix` と bit 一致すること。
- embed（BF16）は target の tensor をそのまま参照し、複製しないこと。草案の行の参照は embed の device で行う。
"""

from __future__ import annotations

from typing import ClassVar

import pytest
import torch

from vtrino_engine.backends.reference.distribution_drafter import _bf16_head_on
from vtrino_engine.backends.reference.ops import dense_matrix
from vtrino_engine.errors import BlockError


def _fp8_head(rows: int, cols: int, seed: int = 0) -> dict[str, torch.Tensor]:
    """block128 の scale を持つ toy の FP8 head（code は E4M3 の有限値だけ、scale は 2 の冪で BF16 に厳密）。"""
    g = torch.Generator().manual_seed(seed)
    values = (torch.rand(rows, cols, generator=g) * 2 - 1) * 4
    codes = values.to(torch.float8_e4m3fn).view(torch.uint8)
    scale = (2.0 ** torch.randint(-4, 2, ((rows + 127) // 128, (cols + 127) // 128), generator=g).float()).to(torch.bfloat16)
    return {"lm_head.weight": codes, "lm_head.weight.scale": scale}


@pytest.mark.parametrize("rows,chunk", [(1000, 256), (384, 128), (130, 16384)])
def test_chunked_fp8_head_restore_is_bit_identical_to_the_full_restore(rows: int, chunk: int) -> None:
    weights = _fp8_head(rows, 96)
    full = dense_matrix(weights, "lm_head.weight", torch.device("cpu")).to(torch.bfloat16)
    got = _bf16_head_on(weights, "lm_head.weight", torch.device("cpu"), rows_per_chunk=chunk)
    assert got.dtype == torch.bfloat16 and torch.equal(got, full)


def test_chunk_must_follow_the_fp8_block() -> None:
    with pytest.raises(BlockError, match="multiple of the FP8 block"):
        _bf16_head_on(_fp8_head(256, 32), "lm_head.weight", torch.device("cpu"), rows_per_chunk=100)


def test_bf16_embed_is_referenced_not_copied(monkeypatch: pytest.MonkeyPatch) -> None:
    """distribution_drafter は BF16 の embed を複製しない（target の tensor そのものを渡す）。lm_head は BF16 の復元。"""
    from vtrino_engine.backends.reference import distribution_drafter as module

    embed = torch.randn(256, 16).to(torch.bfloat16)
    weights = {"embed.weight": embed, **_fp8_head(256, 16)}

    class _Weights:
        tensors: ClassVar[dict[str, torch.Tensor]] = {}
        logical = False

    class _FakeWeights:
        @staticmethod
        def from_tensors(shape: object, placed: object) -> object:
            return placed

    monkeypatch.setattr(module, "DrafterWeights", _FakeWeights)
    monkeypatch.setattr(module, "DFlashDraftSource", lambda **kw: kw)
    out = module.distribution_drafter(weights=_Weights(), shape=object(), target_weights=weights)  # type: ignore[arg-type]
    assert out["embed"] is embed
    full = dense_matrix(weights, "lm_head.weight", torch.device("cpu")).to(torch.bfloat16)
    assert torch.equal(out["lm_head"], full)


def test_draft_block_reads_embed_rows_on_the_embed_device() -> None:
    """草案の行の参照は embed の device で行い、結果だけを context の device へ送る（CPU どうしでも同じ式）。"""
    import inspect

    from vtrino_engine.backends.reference import drafter

    src = inspect.getsource(drafter.draft_block)
    assert "embed[ids.to(embed.device)].to(device=device, dtype=torch.float32)" in src
