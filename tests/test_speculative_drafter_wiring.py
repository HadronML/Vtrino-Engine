"""E-F3d: 本番 drafter（DFlashDraftSource）の Engine 配線と、上流の文脈の切り方。CPU・toy のみ。

検査項目（依頼 E-F3d 親の決定 1 の (i)〜(iii)）:
- (iii) 草案の位置は anchor の絶対位置（prompt 長＋生成上の index）。最初の草案は prefill の全位置の観測の後。
- (i)  上流の手順（文脈 [lo, t)、block は lo から）を直接書いた参照と、Engine 経由の草案が各 round で一致する。
- (ii) anchor 自身の tap（行 t）を書き換えても位置 t の草案が変わらない。

drafter の寸法は Engine の toy（hidden 16・48 層・4 stream）に合わせる。F1 の fixture（hidden 32）は学習側の式の検査用で、
Engine の tap と寸法が合わないため使わない（寸法が違えば BLOCK することは test_dflash2_draft_source で検査済み）。
重みは乱数（固定 seed）の toy。実重みではない。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from vtrino_engine.backends.base import Sampling
from vtrino_engine.backends.reference.draft_source import DFlashDraftSource
from vtrino_engine.backends.reference.drafter import DrafterShape, DrafterWeights, draft_block, project_context
from vtrino_engine.backends.reference.synthetic import synthetic_model
from vtrino_engine.chat.template import ChatTemplate, ChatTokenizer
from vtrino_engine.engine import Engine, EngineConfig, toy_geometry
from vtrino_engine.speculative import SpeculativeConfig

GREEDY = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)
NO_THINK = {"enable_thinking": False}
TEMPLATE = Path(__file__).parent / "fixtures/chat/chat_template.jinja"
FULL = 48 * 512
LAYER_IDS = (5, 15, 25, 35, 45)
SEED = 20261118


class _Recorder:
    """DFlashDraftSource を包む記録用の drafter。草案は変えない。呼出し時点の（anchor・位置・観測数）を残す。

    tap 状態の保存・復元（snapshot・restore・reset）は内側へ転送する（KV 再利用の会話の検査に必要）。
    """

    def __init__(self, inner: DFlashDraftSource) -> None:
        self.inner = inner
        self.calls: list[tuple[int, int, int]] = []

    def observe_inputs(self, taps: Any) -> None:
        self.inner.observe_inputs(taps)

    def draft(self, anchor: int, block: int, position: int) -> tuple[int, ...]:
        self.calls.append((anchor, position, self.inner.observed))
        return self.inner.draft(anchor, block, position)

    def snapshot(self) -> Any:
        return self.inner.snapshot()

    def restore(self, state: Any) -> None:
        self.inner.restore(state)

    def reset(self) -> None:
        self.inner.reset()


def _drafter_parts() -> tuple[DrafterShape, DrafterWeights, torch.Tensor, torch.Tensor]:
    """Engine の toy 寸法（hidden 16）に合わせた drafter（乱数・固定 seed）と、Engine の embed・lm_head。"""
    cfg = toy_geometry()
    model = synthetic_model(cfg)
    shape = DrafterShape(hidden=cfg.hidden, layers=len(LAYER_IDS), heads=2, kv_heads=1, head_dim=8, intermediate=16,
                         layer_ids=LAYER_IDS, vocab=cfg.vocab, mask_id=5, rank=4, top_k=3, group=4, taps=2, window=3,
                         rope_theta=10000.0, eps=1e-6)
    gen = torch.Generator().manual_seed(SEED)
    named = {name: (torch.randn(shp, generator=gen) * 0.2).float() for name, shp in shape.tensor_shapes().items()}
    for name in list(named):
        if name.endswith("base_kernel"):
            named[name][:, 0] = 1.0
    weights = DrafterWeights.from_tensors(shape, named)
    return shape, weights, model.weights["embed.weight"], model.weights["lm_head.weight"]


def _engine(tok: ChatTokenizer, *, block: int, drafter: Any) -> Engine:
    """全常駐の toy Engine（投機あり）。drafter は DraftSource。"""
    eng = Engine.toy(tokenizer=tok, template=ChatTemplate(TEMPLATE.read_text()),
                     config=EngineConfig(p2t_budget_slots=FULL, speculative=SpeculativeConfig(block=block)),
                     draft_source=drafter)
    eng.residency.fill([(layer, e) for layer in range(48) for e in range(512)])
    return eng


def _run(eng: Engine, rid: str, *, max_tokens: int) -> Any:
    msgs = [{"role": "user", "content": "q"}]
    return eng.generate(msgs, sampling=GREEDY, max_tokens=max_tokens, stop=(), request_id=rid, template_kwargs=NO_THINK)


def _adapter(shape: DrafterShape, weights: DrafterWeights, embed: torch.Tensor, lm_head: torch.Tensor) -> DFlashDraftSource:
    return DFlashDraftSource(weights=weights, shape=shape, embed=embed, lm_head=lm_head)


# ---- (iii) 草案の位置と観測の開始 -------------------------------------------------------------


def test_drafter_is_called_at_the_absolute_anchor_position_after_the_prefill(byte_tokenizer: ChatTokenizer) -> None:
    """(iii) 最初の草案は prefill の全位置の観測の後、位置は prompt 長（anchor の絶対位置）。以後の草案は観測の範囲内。"""
    shape, weights, embed, lm_head = _drafter_parts()
    rec = _Recorder(_adapter(shape, weights, embed, lm_head))
    eng = _engine(byte_tokenizer, block=4, drafter=rec)
    out = _run(eng, "pos", max_tokens=8)
    assert rec.calls, "the drafter must be called during speculative decode"
    prompt_len = len(out.prompt_ids)
    _anchor, position, observed = rec.calls[0]
    assert position == prompt_len, (position, prompt_len)
    assert observed == prompt_len, (observed, prompt_len)
    for _anchor, pos, seen in rec.calls:
        assert pos <= seen, "the drafter must not draft at a position whose tap was not observed"


# ---- (i) 上流の手順を直接書いた参照と一致 -------------------------------------------------------


def _upstream_draft(shape: DrafterShape, weights: DrafterWeights, embed: torch.Tensor, lm_head: torch.Tensor,
                    taps: list[dict[int, torch.Tensor]], anchor: int, t: int, block: int) -> tuple[int, ...]:
    """上流（dflash_generate）の文脈の切り方を直接書いた参照。位置 t の草案: 文脈 [lo, t)、block の RoPE は lo から。"""
    lo = max(0, t + 1 - shape.window)
    stacked = {k: torch.stack([taps[i][k].reshape(shape.hidden) for i in range(lo, t)]) for k in shape.layer_ids}
    ctx = project_context(weights, shape, stacked, anchor_pos=t - lo - 1)
    res = draft_block(weights, shape, context=ctx, anchor_id=anchor, embed=embed, lm_head=lm_head, block=block,
                      context_start=lo)
    return res.draft_tokens


def test_engine_drafts_match_the_upstream_context_procedure(byte_tokenizer: ChatTokenizer) -> None:
    """(i) Engine 経由の各 round の草案が、上流の文脈の切り方を直接書いた参照と一致する（呼出し時点の観測で比べる）。

    草案は生成中に呼出し時点の観測だけから作られる。その時点の観測の履歴（全行）を参照に渡し、同じ草案になるかを見る。
    """
    shape, weights, embed, lm_head = _drafter_parts()
    seen: list[dict[int, torch.Tensor]] = []
    drafted: list[tuple[int, int, tuple[int, ...]]] = []

    class _Tap(_Recorder):
        def observe_inputs(self, taps: Any) -> None:
            seen.extend({k: v for k, v in row.items()} for row in taps)
            self.inner.observe_inputs(taps)

        def draft(self, anchor: int, block: int, position: int) -> tuple[int, ...]:
            got = super().draft(anchor, block, position)
            drafted.append((anchor, position, got))
            return got

    rec = _Tap(_adapter(shape, weights, embed, lm_head))
    eng = _engine(byte_tokenizer, block=4, drafter=rec)
    _run(eng, "upstream", max_tokens=8)
    assert len(drafted) >= 2, drafted
    for anchor, t, got in drafted:
        assert got == _upstream_draft(shape, weights, embed, lm_head, seen[:t], anchor, t, 4)


# ---- (ii) anchor 自身の tap は文脈に入らない ----------------------------------------------------


def test_anchor_tap_does_not_change_the_draft_at_the_anchor_position() -> None:
    """(ii) 位置 t の tap（anchor 自身の行）を書き換えても、位置 t の草案は変わらない（文脈は [lo, t) だけ）。"""
    shape, weights, embed, lm_head = _drafter_parts()
    gen = torch.Generator().manual_seed(SEED + 1)
    t = 6
    rows = [{k: torch.randn(shape.hidden, generator=gen).to(torch.bfloat16) for k in LAYER_IDS} for _ in range(t + 1)]
    base = _adapter(shape, weights, embed, lm_head)
    base.observe_inputs(tuple(rows[:t]))
    want = base.draft(7, 4, t)
    other = _adapter(shape, weights, embed, lm_head)
    other.observe_inputs(tuple(rows[:t]))
    other.observe_inputs(({k: torch.full_like(v, 9.0) for k, v in rows[t].items()},))
    assert other.draft(7, 4, t) == want
