"""DFlash2 本番アダプタ（DFlashDraftSource）の検査。F1 の fixture（tests/fixtures/dflash2）で、アダプタの草案が F1 の草案と一致する。CPU・toy のみ。"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tests.test_dflash2_drafter import _case, _fixture
from vtrino_engine.backends.reference.draft_source import DFlashDraftSource

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "dflash2"


@pytest.mark.parametrize(("case_name", "block"), [("c0", 4), ("c0", 8), ("c1", 4), ("c1", 8)])
def test_adapter_draft_matches_f1_draft(case_name: str, block: int) -> None:
    """アダプタ経由（入力ごとの tap を observe してから draft）の草案が、F1 の学習側 fixture の草案と完全一致する。"""
    meta, shape, weights, raw = _fixture()
    case = _case(meta, case_name)
    ctx = len(raw[f"{case_name}/tap{shape.layer_ids[0]}"])
    src = DFlashDraftSource(weights=weights, shape=shape, embed=raw["embed"], lm_head=raw["lm_head"])
    rows = [{k: raw[f"{case_name}/tap{k}"][i] for k in shape.layer_ids} for i in range(ctx)]
    src.observe_inputs(tuple(rows))
    got = src.draft(case["anchor_id"], block, ctx - 1)
    expected = tuple(meta["results"][f"{case_name}-b{block}"]["draft"])
    assert got == expected


def test_adapter_context_ignores_rows_after_the_anchor() -> None:
    """anchor より後ろの tap を変えても草案は変わらない（文脈は anchor 位置までの行だけ）。"""
    meta, shape, weights, raw = _fixture()
    case = _case(meta, "c0")
    ctx = len(raw[f"c0/tap{shape.layer_ids[0]}"])
    anchor_pos = 4
    rows = [{k: raw[f"c0/tap{k}"][i] for k in shape.layer_ids} for i in range(ctx)]
    base = DFlashDraftSource(weights=weights, shape=shape, embed=raw["embed"], lm_head=raw["lm_head"])
    base.observe_inputs(tuple(rows))
    want = base.draft(case["anchor_id"], 4, anchor_pos)
    changed = [dict(r) for r in rows]
    for i in range(anchor_pos + 1, ctx):
        changed[i] = {k: torch.full_like(v, 9.0) for k, v in changed[i].items()}
    other = DFlashDraftSource(weights=weights, shape=shape, embed=raw["embed"], lm_head=raw["lm_head"])
    other.observe_inputs(tuple(changed))
    assert other.draft(case["anchor_id"], 4, anchor_pos) == want


def test_adapter_fails_closed_without_taps() -> None:
    """tap が無い状態・位置が範囲外の草案は BLOCK（黙って空の文脈で作らない）。"""
    from vtrino_engine.errors import BlockError

    _meta, shape, weights, raw = _fixture()
    src = DFlashDraftSource(weights=weights, shape=shape, embed=raw["embed"], lm_head=raw["lm_head"])
    with pytest.raises(BlockError):
        src.draft(3, 4, 0)
    rows = [{k: raw[f"c0/tap{k}"][i] for k in shape.layer_ids} for i in range(3)]
    src.observe_inputs(tuple(rows))
    with pytest.raises(BlockError):
        src.draft(3, 4, 3)
