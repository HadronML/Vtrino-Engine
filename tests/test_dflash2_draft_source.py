"""DFlash2 本番アダプタ（DFlashDraftSource）の検査（E-F3d: 上流の推論と同じ文脈の切り方）。CPU・toy のみ。

規則（上流 z-lab/dflash `dflash_generate` と V1-Flash b6983a2 の DraftRecorder.hidden_float）:
- 草案の position は anchor の絶対位置 t。文脈は位置 [lo, t) の tap（lo = max(0, t+1-window)）。anchor 自身の位置 t の tap は入らない。
- block の RoPE 位置は文脈の先頭 lo から連続し、block は t から始まる（draft_block の context_start = lo）。
- fixture（tests/fixtures/dflash2）は学習側の式で作ったもの（anchor の位置 t の tap は行 t にある）。
"""

from __future__ import annotations

import pytest
import torch

from tests.test_dflash2_drafter import _case, _fixture
from vtrino_engine.backends.reference.draft_source import DFlashDraftSource
from vtrino_engine.backends.reference.drafter import draft_block, project_context
from vtrino_engine.errors import BlockError


def _adapter(weights, shape, raw) -> DFlashDraftSource:  # type: ignore[no-untyped-def]
    return DFlashDraftSource(weights=weights, shape=shape, embed=raw["embed"], lm_head=raw["lm_head"])


def _rows(raw, shape, case_name: str, count: int) -> list[dict[int, torch.Tensor]]:  # type: ignore[no-untyped-def]
    return [{k: raw[f"{case_name}/tap{k}"][i] for k in shape.layer_ids} for i in range(count)]


@pytest.mark.parametrize(("case_name", "block"), [("c0", 4), ("c0", 8), ("c1", 4), ("c1", 8)])
def test_adapter_draft_matches_training_side_fixture(case_name: str, block: int) -> None:
    """位置 0..t-1 の tap を観測してから、anchor の絶対位置 t で草案を作る。学習側 fixture の草案と完全一致する。"""
    meta, shape, weights, raw = _fixture()
    case = _case(meta, case_name)
    t = int(case["anchor_pos"])
    src = _adapter(weights, shape, raw)
    src.observe_inputs(tuple(_rows(raw, shape, case_name, t)))
    got = src.draft(case["anchor_id"], block, t)
    assert got == tuple(meta["results"][f"{case_name}-b{block}"]["draft"])


def test_anchor_row_is_not_context() -> None:
    """(ii) anchor 自身の位置 t の tap（行 t）を書き換えても草案は変わらない（文脈は [lo, t) だけ）。"""
    meta, shape, weights, raw = _fixture()
    case = _case(meta, "c0")
    t = int(case["anchor_pos"])
    rows = _rows(raw, shape, "c0", t + 1)  # 行 t（anchor の行）まで観測した状態
    base = _adapter(weights, shape, raw)
    base.observe_inputs(tuple(rows[:t]))
    want = base.draft(case["anchor_id"], 4, t)
    changed = [dict(r) for r in rows[:t]] + [{k: torch.full_like(v, 9.0) for k, v in rows[t].items()}]
    other = _adapter(weights, shape, raw)
    other.observe_inputs(tuple(changed[:t]))
    other.observe_inputs((changed[t],))
    assert other.draft(case["anchor_id"], 4, t) == want


def test_context_window_is_exactly_lo_to_anchor() -> None:
    """(iii) 文脈の窓は [lo, t)（lo = max(0, t+1-window)）。窓の外（lo より前）の行は結果に効かず、窓の内の行は効く。

    RoPE は相対位置の内積なので、文脈と block を同じだけずらしても logits は変わらない（probe で確認済み、E-F3d）。
    よって位置の検査は窓の行の範囲で行う。probe の実測: 窓の先頭行を落とすと logits が 7.95 動き、窓の前の行を
    足しても 0.0（窓の外）。窓の内の行の値を変えると 6.6 動く。
    """
    meta, shape, weights, raw = _fixture()
    case = _case(meta, "c0")
    t = int(case["anchor_pos"])
    lo = max(0, t + 1 - shape.window)
    assert lo > 0, "the fixture must exercise a window that drops early rows"
    rows = _rows(raw, shape, "c0", t)
    src = _adapter(weights, shape, raw)
    src.observe_inputs(tuple(rows))
    got = src.draft(case["anchor_id"], 4, t)
    stacked = {k: torch.stack([rows[i][k] for i in range(lo, t)]) for k in shape.layer_ids}
    context = project_context(weights, shape, stacked, anchor_pos=t - lo - 1)
    right = draft_block(weights, shape, context=context, anchor_id=case["anchor_id"], embed=raw["embed"],
                        lm_head=raw["lm_head"], block=4, context_start=lo)
    assert got == right.draft_tokens
    # 窓の外（lo-1 の行）を足しても結果は同じ（上流の窓の規則）。probe の実測は 0.0。
    wider = {k: torch.stack([rows[i][k] for i in range(lo - 1, t)]) for k in shape.layer_ids}
    wide_ctx = project_context(weights, shape, wider, anchor_pos=t - lo)
    wide_ctx_out = draft_block(weights, shape, context=wide_ctx, anchor_id=case["anchor_id"], embed=raw["embed"],
                               lm_head=raw["lm_head"], block=4, context_start=lo - 1)
    assert torch.equal(wide_ctx_out.logits, right.logits)
    # 窓の内の行（先頭の lo 行）を落とすと、結果が変わる（窓の範囲に効くこと）。
    narrower = {k: torch.stack([rows[i][k] for i in range(lo + 1, t)]) for k in shape.layer_ids}
    narrow_ctx = project_context(weights, shape, narrower, anchor_pos=t - lo - 2)
    narrow = draft_block(weights, shape, context=narrow_ctx, anchor_id=case["anchor_id"], embed=raw["embed"],
                         lm_head=raw["lm_head"], block=4, context_start=lo + 1)
    assert not torch.equal(narrow.logits, right.logits), "a row inside the window must change the logits"


def test_block_position_relative_to_the_context_changes_the_draft() -> None:
    """RoPE の検査（相対位置）: 文脈の長さ（最後の文脈行と block の先頭の相対位置）が 1 変わると草案の数値が動く。

    新式: 文脈 [lo, t)、block は t から（anchor の行は文脈に入らない）。旧式（[:t+1]）: 文脈 [lo, t+1)（anchor の行を含む）、
    block は t+1 から。どちらも同じ tap の行から作るため、差は文脈に 1 行多いことと、block の位置が 1 つ後ろになることだけ。
    一様なずれ（文脈と block を同じだけずらす）は相対位置の内積で消える（probe で確認済み）ので、長さの差で検査する。
    """
    meta, shape, weights, raw = _fixture()
    case = _case(meta, "c0")
    t = int(case["anchor_pos"])
    lo = max(0, t + 1 - shape.window)
    new_stack = {k: raw[f"c0/tap{k}"][lo:t] for k in shape.layer_ids}
    new_ctx = project_context(weights, shape, new_stack, anchor_pos=t - lo - 1)
    right = draft_block(weights, shape, context=new_ctx, anchor_id=case["anchor_id"], embed=raw["embed"],
                        lm_head=raw["lm_head"], block=4, context_start=lo)
    old_stack = {k: raw[f"c0/tap{k}"][lo:t + 1] for k in shape.layer_ids}
    old_ctx = project_context(weights, shape, old_stack, anchor_pos=t - lo)
    old = draft_block(weights, shape, context=old_ctx, anchor_id=case["anchor_id"], embed=raw["embed"],
                      lm_head=raw["lm_head"], block=4, context_start=lo)
    assert not torch.equal(old.logits, right.logits), "the old [:t+1] context must change the logits (relative position)"


def test_observed_rows_may_be_one_by_hidden() -> None:
    """Engine の検証 forward の tap は [1, H] で届く。[H] と同じ結果になる（形を黙って誤らない）。"""
    meta, shape, weights, raw = _fixture()
    case = _case(meta, "c1")
    t = int(case["anchor_pos"])
    flat = _adapter(weights, shape, raw)
    flat.observe_inputs(tuple(_rows(raw, shape, "c1", t)))
    shaped = _adapter(weights, shape, raw)
    shaped.observe_inputs(tuple({k: v.reshape(1, -1) for k, v in r.items()} for r in _rows(raw, shape, "c1", t)))
    assert shaped.draft(case["anchor_id"], 4, t) == flat.draft(case["anchor_id"], 4, t)


def test_adapter_fails_closed_on_missing_or_misaligned_taps() -> None:
    """tap が無い・位置 0・観測より後ろの位置・tap の形が違う は BLOCK（黙って空の文脈で作らない）。"""
    meta, shape, weights, raw = _fixture()
    case = _case(meta, "c0")
    t = int(case["anchor_pos"])
    src = _adapter(weights, shape, raw)
    with pytest.raises(BlockError):
        src.draft(case["anchor_id"], 4, t)
    src.observe_inputs(tuple(_rows(raw, shape, "c0", t)))
    with pytest.raises(BlockError):
        src.draft(case["anchor_id"], 4, 0)
    with pytest.raises(BlockError):
        src.draft(case["anchor_id"], 4, t + 1)
    bad = _adapter(weights, shape, raw)
    with pytest.raises(BlockError):
        bad.observe_inputs(({k: torch.zeros(3) for k in shape.layer_ids},))


@pytest.mark.parametrize("block", [4, 8])
def test_graph_draft_equals_eager_draft(block: int) -> None:
    """E-H22c: 文脈が窓いっぱい（window-1 行）の時の graph の経路（OpGraphs、CPU は代用の graph）は、eager と同じ草案を返す。

    1 回目は eager（形の控え）、2 回目は capture、3 回目以降は再生。行を 1 つずつ観測して anchor も変え、入力の写しが効くことを見る。
    窓より短い文脈（観測の始まり）では graph を使わない（形が毎回変わるため）。
    """
    from vtrino_engine.backends.torch_device.op_graphs import OpGraphs, ReplayGraph

    _meta, shape, weights, raw = _fixture()
    rows = _rows(raw, shape, "c0", 12)
    eager = _adapter(weights, shape, raw)
    graphed = _adapter(weights, shape, raw)
    eager.context_cache = graphed.context_cache = False  # graph の経路は文脈の K/V の控え（E-H23b）を使わない時だけ
    graphs = OpGraphs(torch.device("cpu"), None, factory=ReplayGraph)
    graphed.graphs_of = lambda: graphs
    seen = []
    for i, row in enumerate(rows):
        eager.observe_inputs((row,))
        graphed.observe_inputs((row,))
        anchor = (7 * i + 3) % shape.vocab
        before = graphs.stats["replays"] + graphs.stats["eager"]
        got = graphed.draft(anchor, block, i + 1)
        assert got == eager.draft(anchor, block, i + 1)
        seen.append(graphs.stats["replays"] + graphs.stats["eager"] - before)
    assert seen[: shape.window - 2] == [0] * (shape.window - 2)  # 窓より短い文脈は graph を通らない
    assert graphs.stats["replays"] >= len(rows) - shape.window


@pytest.mark.parametrize("block", [4, 8])
def test_context_cache_drafts_equal_the_uncached_drafts(block: int) -> None:
    """E-H23b: 文脈の K/V を位置ごとに控える経路の草案は、毎回全体を射影する経路の草案と同じ（窓を超えて行が抜ける所、
    会話の復元で別の行に替わる所を含む）。新しく射影するのは控えに無い行だけ。
    """
    _meta, shape, weights, raw = _fixture()
    rows = _rows(raw, shape, "c0", 12)
    plain = _adapter(weights, shape, raw)
    plain.context_cache = False
    cached = _adapter(weights, shape, raw)
    assert cached.context_cache  # 既定 on
    snap_plain = snap_cached = None
    for i, row in enumerate(rows):
        plain.observe_inputs((row,))
        cached.observe_inputs((row,))
        if i == 5:
            snap_plain, snap_cached = plain.snapshot(), cached.snapshot()
        anchor = (5 * i + 1) % shape.vocab
        assert cached.draft(anchor, block, i + 1) == plain.draft(anchor, block, i + 1), i
    assert cached.kv_cache_stats["rows_projected"] == len(rows)  # 各行を 1 回だけ射影した
    # 会話の復元（位置 6 から別の tap の行）: 控えは tap の行の同一性で見るので射影し直す
    assert snap_plain is not None and snap_cached is not None
    plain.restore(snap_plain)
    cached.restore(snap_cached)
    other = _rows(raw, shape, "c1", 5)
    for i in range(6, 11):
        plain.observe_inputs((other[i - 6],))
        cached.observe_inputs((other[i - 6],))
        anchor = (3 * i + 2) % shape.vocab
        assert cached.draft(anchor, block, i + 1) == plain.draft(anchor, block, i + 1), i
