"""DFlash2 drafter の reference 実行器（F1）の検査。学習側（Vtrino-V1-Flash）の toy fixture と照合する。

- fixture は scripts/make_dflash2_drafter_fixture.py が学習側の draft_block から作った（toy 形状・乱数重み・固定 seed）。
- 合格基準（fixture の json に実行前に宣言した値）: 草案・候補・経路は完全一致、hidden・logits は最大絶対誤差 1e-5 以下。
- 実重み・GPU・課金は使わない。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file

from vtrino_engine.backends.base import Geometry
from vtrino_engine.backends.reference import ReferenceBackend
from vtrino_engine.backends.reference.drafter import (
    DrafterShape,
    DrafterWeights,
    block_input_ids,
    draft_block,
    greedy_path,
    hc_mean,
    project_context,
)
from vtrino_engine.backends.reference.synthetic import synthetic_model
from vtrino_engine.model import Executor, TwoPhasePool, full_diff_loader

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "dflash2"


def _meta() -> dict[str, Any]:
    return json.loads((FIXTURE_DIR / "drafter_toy.json").read_text(encoding="utf-8"))


def _shape(meta: dict[str, Any]) -> DrafterShape:
    s = meta["shape"]
    return DrafterShape(hidden=s["hidden"], layers=s["layers"], heads=s["heads"], kv_heads=s["kv_heads"],
                        head_dim=s["head_dim"], intermediate=s["intermediate"], layer_ids=tuple(s["layer_ids"]),
                        vocab=s["vocab"], mask_id=s["mask_id"], rank=s["rank"], top_k=s["top_k"], group=s["group"],
                        taps=s["taps"], window=s["window"], rope_theta=s["rope_theta"], eps=s["eps"])


def _fixture() -> tuple[dict[str, Any], DrafterShape, DrafterWeights, dict[str, torch.Tensor]]:
    meta = _meta()
    shape = _shape(meta)
    raw = load_file(str(FIXTURE_DIR / "drafter_toy.safetensors"))
    # 学習側 golden の論理 F32 の表（参照）。配布の形式（NVFP4）とは別の受け口を使う。
    weights = DrafterWeights.from_logical(shape, {k.removeprefix("weights/"): v for k, v in raw.items() if k.startswith("weights/")})
    return meta, shape, weights, raw


def _case(meta: dict[str, Any], name: str) -> dict[str, Any]:
    return next(c for c in meta["cases"] if c["name"] == name)


# ---- 形状・入力の規則（学習側と同じ式） ------------------------------------------------------


def test_hc_mean_is_stream_mean_in_training_layout() -> None:
    """学習側 reshape(N, streams, H).mean(dim=1) と同じ式（stream 主順）。"""
    n, streams, h = 3, 4, 5
    x = torch.arange(n * streams * h, dtype=torch.float64).reshape(n, streams * h)
    assert torch.equal(hc_mean(x, streams=streams, hidden_size=h), x.reshape(n, streams, h).mean(dim=1))


def test_block_input_is_anchor_then_masks() -> None:
    """block 入力は [anchor, mask×(B-1)]。B は 4 か 8 だけ。"""
    assert block_input_ids(7, 3, 4) == (7, 3, 3, 3)
    assert block_input_ids(7, 3, 8) == (7, 3, 3, 3, 3, 3, 3, 3)
    with pytest.raises(ValueError, match="BLOCK"):
        block_input_ids(7, 3, 5)


def test_context_is_prefix_through_anchor_inclusive() -> None:
    """文脈は taps[: anchor+1]（anchor 自身の HC を含む）。anchor より後ろの行は結果に効かない（A21b）。"""
    meta, shape, weights, raw = _fixture()
    case = _case(meta, "c0")
    taps = {k: raw[f"{case['name']}/tap{k}"] for k in shape.layer_ids}
    anchor_pos = 4
    prefix = project_context(weights, shape, taps, anchor_pos=anchor_pos)
    assert prefix.shape == (anchor_pos + 1, shape.hidden)
    # 後ろの行を別の値に変えても、anchor までの文脈は同じ
    changed = {k: torch.cat([v[: anchor_pos + 1], torch.zeros_like(v[anchor_pos + 1:]) + 9.0]) for k, v in taps.items()}
    assert torch.equal(project_context(weights, shape, changed, anchor_pos=anchor_pos), prefix)
    # 行を切り出して渡した場合と同じ
    truncated = {k: v[: anchor_pos + 1] for k, v in taps.items()}
    assert torch.equal(project_context(weights, shape, truncated, anchor_pos=anchor_pos), prefix)


def test_context_blocks_bad_anchor_and_tap_set() -> None:
    _meta, shape, weights, raw = _fixture()
    taps = {k: raw[f"c0/tap{k}"] for k in shape.layer_ids}
    with pytest.raises(ValueError, match="BLOCK"):
        project_context(weights, shape, taps, anchor_pos=len(taps[shape.layer_ids[0]]))
    with pytest.raises(ValueError, match="BLOCK"):
        project_context(weights, shape, {k: v for k, v in taps.items() if k != shape.layer_ids[0]}, anchor_pos=0)


# ---- greedy walk（argmax ではない） ------------------------------------------------------


def test_greedy_walk_follows_previous_slot_candidate_not_argmax() -> None:
    """スロット 0 は p=0 行の argmax、以後は前スロットで選んだ候補の行の argmax（単純 argmax と区別する）。"""
    scores = torch.zeros(1, 2, 2, 2)
    scores[0, 0, 0] = torch.tensor([0.0, 5.0])  # スロット0: 候補 1 が最大
    scores[0, 1, 1] = torch.tensor([9.0, 0.0])  # 候補 1 の後の行では候補 0 が最大
    scores[0, 1, 0] = torch.tensor([0.0, 100.0])  # 候補 0 の後の行（walk では使わない）
    assert greedy_path(scores)[0].tolist() == [1, 0]


def test_fixture_walk_differs_from_plain_argmax() -> None:
    """fixture の c0-b8 は walk が argmax と異なる経路を取る（walk を検査できる入力であること）。"""
    meta = _meta()
    info = meta["results"]["c0-b8"]
    assert info["walk_differs_from_argmax"] is True
    assert info["draft"] != info["argmax_top1"]


# ---- 学習側 fixture との一致 ---------------------------------------------------------------


@pytest.mark.parametrize(("case_name", "block"), [("c0", 8), ("c0", 4), ("c1", 8), ("c1", 4)])
def test_draft_matches_training_side_fixture(case_name: str, block: int) -> None:
    """草案・候補・経路は完全一致、hidden（位置 1..B-1）・logits は宣言した許容差以内。"""
    meta, shape, weights, raw = _fixture()
    case = _case(meta, case_name)
    # E-F3d: fixture は上流の推論と同じ式（anchor の位置 t、文脈は [lo, t)、block は lo から連続して t から）。
    t = int(case["anchor_pos"])
    lo = max(0, t + 1 - shape.window)
    taps = {k: raw[f"{case_name}/tap{k}"][lo:t] for k in shape.layer_ids}
    context = project_context(weights, shape, taps, anchor_pos=t - lo - 1)
    out = draft_block(weights, shape, context=context, anchor_id=case["anchor_id"], embed=raw["embed"],
                      lm_head=raw["lm_head"], block=block, context_start=lo)
    key = f"{case_name}/b{block}"
    tol = meta["tolerance"]
    assert list(out.draft_tokens) == meta["results"][f"{case_name}-b{block}"]["draft"]
    assert out.draft_tokens == tuple(raw[f"{key}/draft"].tolist())
    assert torch.equal(out.candidate_ids, raw[f"{key}/candidates"])
    assert list(out.path_indices) == raw[f"{key}/path"].tolist()
    assert out.hidden.shape == (block - 1, shape.hidden)
    assert out.logits.shape == (block - 1, shape.vocab)
    assert (out.hidden - raw[f"{key}/hidden"]).abs().max().item() <= tol["hidden_max_abs"]
    assert (out.logits - raw[f"{key}/logits"]).abs().max().item() <= tol["logits_max_abs"]


def test_draft_candidates_break_logit_ties_by_token_id(monkeypatch: pytest.MonkeyPatch) -> None:
    """同点の top-K は MLX と同じ ID 昇順にし、torch.topk の未定義順序に依存しない。"""
    from vtrino_engine.backends.reference import drafter

    _meta, shape, weights, raw = _fixture()
    context = project_context(weights, shape, {k: raw[f"c0/tap{k}"] for k in shape.layer_ids}, anchor_pos=2)
    hidden = torch.zeros(4, shape.hidden)
    hidden[:, 0] = 1
    monkeypatch.setattr(drafter, "backbone_forward", lambda *args: hidden)
    head = torch.zeros_like(raw["lm_head"])
    head[15, 0] = 2
    head[[4, 11], 0] = 1
    out = draft_block(weights, shape, context=context, anchor_id=7, embed=raw["embed"], lm_head=head, block=4)
    assert out.logits[:, [15, 4, 11]].tolist() == [[2, 1, 1]] * 3
    assert out.candidate_ids.tolist() == [[15, 4, 11]] * 3


def test_draft_rejects_bad_block_and_anchor() -> None:
    _meta, shape, weights, raw = _fixture()
    context = project_context(weights, shape, {k: raw[f"c0/tap{k}"] for k in shape.layer_ids}, anchor_pos=11)
    with pytest.raises(ValueError, match="BLOCK"):
        draft_block(weights, shape, context=context, anchor_id=7, embed=raw["embed"], lm_head=raw["lm_head"], block=6)
    with pytest.raises(ValueError, match="BLOCK"):
        draft_block(weights, shape, context=context, anchor_id=shape.vocab, embed=raw["embed"], lm_head=raw["lm_head"], block=4)


# ---- 重みの検査（fail-closed） ----------------------------------------------------------


def test_weights_missing_extra_or_misshaped_block() -> None:
    """論理表（学習側 golden の名前・形）の検査は fail-closed。欠落・余剰・形状違い・dtype 違いは BLOCK。"""
    _meta, shape, _weights, raw = _fixture()
    named = {k.removeprefix("weights/"): v for k, v in raw.items() if k.startswith("weights/")}
    missing = dict(named)
    del missing["fc.weight"]
    with pytest.raises(ValueError, match="BLOCK"):
        DrafterWeights.from_logical(shape, missing)
    extra = dict(named, **{"unexpected.weight": torch.zeros(1)})
    with pytest.raises(ValueError, match="BLOCK"):
        DrafterWeights.from_logical(shape, extra)
    wrong = dict(named, **{"fc.weight": torch.zeros(shape.hidden, shape.hidden)})
    with pytest.raises(ValueError, match="BLOCK"):
        DrafterWeights.from_logical(shape, wrong)
    # 配布の形式（NVFP4）として見ると、論理 F32 の表は名前が一致しないので BLOCK（取り違えを通さない）。
    with pytest.raises(ValueError, match="BLOCK"):
        DrafterWeights.from_tensors(shape, named)


def test_shape_rejects_invalid_geometry() -> None:
    base: dict[str, Any] = {"hidden": 32, "layers": 5, "heads": 4, "kv_heads": 2, "head_dim": 8, "intermediate": 48,
                            "layer_ids": (5, 15, 25, 35, 45), "vocab": 20, "mask_id": 3, "rank": 4, "top_k": 3,
                            "group": 16, "taps": 2, "window": 3, "rope_theta": 10000.0, "eps": 1e-6}
    DrafterShape(**base)
    for bad in ({"heads": 3}, {"group": 5}, {"taps": 3}, {"head_dim": 7}, {"window": 1}):
        with pytest.raises(ValueError, match="BLOCK"):
            DrafterShape(**{**base, **bad})


# ---- Engine の executor の taps を読んで drafter へ渡す（target の計算は変えない） ----------------


def test_executor_taps_feed_drafter_without_changing_target_logits() -> None:
    """既存の executor の taps（層出力の HC 平均・BF16）を drafter の入力に使える。taps の取出しは target の logits を変えない。"""
    cfg = Geometry.toy()
    model = synthetic_model(cfg)
    allowed = tuple(tuple(range(cfg.experts)) for _ in range(cfg.layers))

    def run(spec_taps: tuple[int, ...]) -> Any:
        pool = TwoPhasePool(allowed, lambda _m: allowed, cfg.layers, full_diff_loader, cfg.experts)
        ex = Executor(ReferenceBackend(), cfg, model.weights, model.experts, pool, model.kv_scale, "toy", spec_taps=spec_taps)
        return ex.forward((3, 7, 1, 9), phase="prefill")

    plain = run(())
    tapped = run((0, 1, 2))
    assert torch.equal(plain.logits.float(), tapped.logits.float())
    assert set(tapped.taps) == {0, 1, 2}

    # 文脈は tap の 3 層（toy の executor が出す層 0・1・2）を使い、drafter の層数は 2 とする。
    shape = DrafterShape(hidden=cfg.hidden, layers=2, heads=2, kv_heads=1, head_dim=8, intermediate=16, layer_ids=(0, 1),
                         vocab=cfg.vocab, mask_id=5, rank=4, top_k=3, group=4, taps=2, window=3, rope_theta=10000.0, eps=1e-6)
    gen = torch.Generator().manual_seed(20261117)
    random_named = {name: (torch.randn(shp, generator=gen) * 0.2).float() for name, shp in shape.tensor_shapes().items()}
    for name in list(random_named):
        if name.endswith("base_kernel"):
            random_named[name][:, 0] = 1.0
    weights = DrafterWeights.from_logical(shape, random_named)
    taps = {k: tapped.taps[k] for k in shape.layer_ids}
    context = project_context(weights, shape, taps, anchor_pos=3)
    out = draft_block(weights, shape, context=context, anchor_id=3, embed=model.weights["embed.weight"],
                      lm_head=model.weights["lm_head.weight"], block=4)
    assert out.hidden.shape == (3, cfg.hidden)
    assert len(out.draft_tokens) == 3
    assert all(0 <= t < cfg.vocab for t in out.draft_tokens)
