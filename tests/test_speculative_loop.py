"""投機ループ（Executor の草案→検証→採否→巻戻し→commit）と Engine 配線の検査。CPU・toy のみ。

検査項目（依頼 E-F3 の完了条件）:
- (a) block=1 相当（草案 0 個）は既存の decode と logits・cache 状態が bit 一致。
- (b) greedy: 偽 drafter（常に正解・常に外す）で確定数（B と 1）と出力を、同じ block 規則の参照（採用分を検証 forward＋
      commit_verify で流す）と比べる。decode の即時 LRU と block の token 順 LRU は規則が違うため、block の参照で比べる。
- (d) 巻戻し後の KV・GDN・QSA・P2T 観測・動的 cache が、不採用 token を流さなかった場合（採用分を同じ block 規則で流した
      参照）と一致。不採用の読込みは LRU 先頭に残す。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

from tests.test_p2t_block import PREFILL, _executor, _experts_view, _FixedRouteRouting, _toy48
from vtrino_engine.backends.base import Sampling
from vtrino_engine.engine import EngineConfig
from vtrino_engine.errors import BlockError
from vtrino_engine.model import Executor
from vtrino_engine.routed.dynamic_types import DynamicPolicy
from vtrino_engine.speculative import SpeculativeConfig

GREEDY = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)


def _seq(ex: Executor, tokens: tuple[int, ...]) -> torch.Tensor:
    """decode 1 token ずつ（既存の経路）。各位置の logits を返す。"""
    outs = []
    for t in tokens:
        outs.append(ex.forward((t,), phase="decode", last_only=True).logits)
    return torch.cat(outs, dim=0)


def _block_reference(ref: Executor, tokens: tuple[int, ...]) -> torch.Tensor:
    """同じ block 規則の参照: 採用分を検証 forward＋commit_verify(len) で流し、各位置の logits を返す。"""
    verify = ref.forward_verify(tokens)
    ref.commit_verify(len(tokens))
    return verify.logits


def test_config_is_explicit_only_and_default_is_none() -> None:
    """既定は auto（配布の drafter で解決。E-F4）。明示の投機は p2t_mode=dynamic だけで、予備の物理 slot を block 長に合わせる。

    None は投機なし（比較用の明示 off）。auto は EngineConfig の中では解決しない（配布の manifest の block が要る）。
    """
    from vtrino_engine.engine import SPECULATIVE_AUTO

    assert EngineConfig().speculative == SPECULATIVE_AUTO
    assert EngineConfig(speculative=None).speculative is None
    cfg = EngineConfig(speculative=SpeculativeConfig(block=4))
    assert cfg.speculative is not None and cfg.max_verify_block == 4
    assert cfg.reserve_slots == (96 + 48) * 4
    with pytest.raises(BlockError):
        EngineConfig(speculative=SpeculativeConfig(block=8), p2t_mode="fixed")
    with pytest.raises(BlockError):
        EngineConfig(speculative=SpeculativeConfig(block=8), max_verify_block=4)  # 矛盾する指定は黙って直さない
    with pytest.raises(BlockError):
        EngineConfig(speculative="x")  # type: ignore[arg-type]


def test_one_round_with_no_draft_is_bit_identical_to_the_decode_path() -> None:
    """(a) 草案 0 個（block=1）の投機 round は既存の decode と logits・cache 状態が bit 一致する。"""
    cfg, model = _toy48()
    a, res_a, _ = _executor(model, cfg)
    b, res_b, _ = _executor(model, cfg)
    a.forward(PREFILL, phase="prefill")
    b.forward(PREFILL, phase="prefill")
    ref = _seq(a, (2, 6, 8))
    rng = np.random.default_rng(0)
    got = []
    for t in (2, 6, 8):
        out = b.speculate_round(t, drafts=(), policy=GREEDY, histories=[()], rng=rng)
        got.append(out.logits)
        assert out.accepted == 0 and out.replayed == 0 and len(out.tokens) == 1
    assert torch.equal(ref, torch.cat(got, dim=0))
    assert res_a.order() == res_b.order()
    assert (res_a.loads, res_a.evictions, res_a.hits) == (res_b.loads, res_b.evictions, res_b.hits)
    assert a.position == b.position and a.observed_tokens == b.observed_tokens


def test_wrong_drafter_accepts_one_token_and_matches_the_block_reference() -> None:
    """(b) 偽 drafter（常に外す）: 確定数は 1（bonus のみ）。出力は同じ block 規則の参照（anchor だけを検証 forward）の greedy と一致。"""
    cfg, model = _toy48()
    spec, _, _ = _executor(model, cfg)
    ref, _, _ = _executor(model, cfg)
    spec.forward(PREFILL, phase="prefill")
    ref.forward(PREFILL, phase="prefill")
    ref_logits = _block_reference(ref, (2,))
    ref_next = int(torch.argmax(ref_logits[0]))
    # 参照は採用 anchor のみで、次の位置の予測は ref_next。草案はそれと必ず違う値にする。
    wrong = (ref_next + 1) % cfg.vocab
    got = spec.speculate_round(2, drafts=(wrong,), policy=GREEDY, histories=[(), ()], rng=np.random.default_rng(0))
    assert got.accepted == 0 and got.tokens == (ref_next,)
    assert got.replayed == 1  # anchor だけ採用（k=1<B=2）なので、anchor を検証時の routing で再 forward する
    assert spec.position == ref.position


def test_right_drafter_accepts_all_and_matches_the_block_reference() -> None:
    """(b) 偽 drafter（常に正解）: 草案 1 個と bonus の 2 token が確定する。同じ block 規則の参照（採用分を検証 forward）と一致する。"""
    cfg, model = _toy48()
    spec, _, _ = _executor(model, cfg)
    ref, _, _ = _executor(model, cfg)
    spec.forward(PREFILL, phase="prefill")
    ref.forward(PREFILL, phase="prefill")
    # 正解の列: anchor の次の greedy（t1）と、その次（t2）。参照は block 規則で 2 token 流して求める。
    first = _block_reference(ref, (2,))
    t1 = int(torch.argmax(first[0]))
    second = _block_reference(ref, (t1,))
    t2 = int(torch.argmax(second[0]))
    got = spec.speculate_round(2, drafts=(t1,), policy=GREEDY, histories=[(), ()], rng=np.random.default_rng(0))
    assert got.tokens == (t1, t2) and got.accepted == 1 and got.replayed == 0
    assert spec.position == ref.position == len(PREFILL) + 2


@pytest.mark.parametrize("selection,semantics", [("drop", "union"), ("refill", "causal")])
def test_rollback_state_equals_a_run_that_fed_only_the_accepted_tokens(selection: str, semantics: str) -> None:
    """(d) 採用 k<B の巻戻し後の状態は、採用分 k 個だけを同じ block 規則で流した状態と一致する。

    規則（依頼 E-F3・学習側 block_replay）: 不採用 token の読込みは cache に残し、LRU の先頭（最も古い）へ置く。
    よって期待は「採用分の参照の並び」の先頭に、不採用 token の読込み（予備にあったもの）を並べたもの。
    KV・GDN・QSA は採用分の状態と一致し、続きの 1 token の logits で確かめる。

    E-H11: この性質は「採用 token の routing が不採用 token の読込みに依らない」時だけ成り立つ。drop＋union（従来の既定）は
    toy でそうなっている（従来の検査）。refill＋union（新しい既定）は union の規則で採用 token が不採用 token の読込み
    （自分の top-10 の外も）を計算に選びうるため成り立たない（別の検査
    `test_union_refill_rollback_keeps_the_verify_time_routing_of_the_accepted_tokens`）。refill は causal で検査する。
    refill では計算する expert が cache の中身（元の top-10 の外）にも依存し、不採用の読込みは規則どおり cache に残って
    他の expert を追い出すので、続きの 1 token は spec の検証 block の routing（ids・weights）に固定して参照へ与え、
    KV・GDN・QSA の状態だけを比べる。drop は従来どおり各自の routing で比べる。
    """
    cfg, model = _toy48()
    policy = DynamicPolicy(threshold=0.005, token_cap=16, layer_cap=2, prefill_cap=8, selection=selection)
    spec, res_s, _ = _executor(model, cfg, policy=policy)
    ref, res_r, _ = _executor(model, cfg, policy=policy)
    spec.verify_semantics = ref.verify_semantics = semantics
    spec.forward(PREFILL, phase="prefill")
    ref.forward(PREFILL, phase="prefill")
    got = spec.speculate_round(2, drafts=(300, 301), policy=GREEDY, histories=[(), (), ()], rng=np.random.default_rng(0))
    assert got.accepted == 0 and got.replayed == 1
    # 不採用 token（位置 1）の読込みは speculate_round が commit 前に観測して返す（commit 後の block は閉じている）
    rejected_loads = set(got.rejected_loads)
    assert rejected_loads, "the rejected draft must have loaded at least one expert"
    _block_reference(ref, (2,))  # 採用分（anchor の 1 token）だけを同じ block 規則で流す
    assert spec.position == ref.position and spec.observed_tokens == ref.observed_tokens
    # 規則（学習側 block_replay）: 不採用の読込みは LRU の先頭（最も古い側）へ入る。その後の採用分の読込みで
    # 追い出しが起きれば、先頭の不採用の読込みから消えうる（先頭＝追い出し候補のため）。よって検査は次に限る:
    # (1) 読込みの件数（予備の発行の数）は参照＋不採用の読込みの数、(2) 不採用の読込みは、残っているものが
    # 全て先頭側（参照の追い出しの後の並びでも、参照の並びより古い側）にある。
    assert res_s.loads == res_r.loads + len(rejected_loads)
    spec_order = res_s.order()
    surviving = [k for k in spec_order if k in rejected_loads]
    assert surviving == spec_order[: len(surviving)], "the surviving rejected loads must be at the LRU head"
    # KV・GDN・QSA の状態は、続きの 1 token の logits で確かめる（同じ状態なら同じ logits）
    if selection == "drop":
        a = spec.forward((5,), phase="decode", last_only=True).logits
        b = ref.forward((5,), phase="decode", last_only=True).logits
        assert torch.equal(a, b)
        return
    _assert_next_token_equal_with_fixed_routing(spec, ref, model, cfg)


def _assert_next_token_equal_with_fixed_routing(spec: Executor, ref: Executor, model: Any, cfg: Any) -> None:
    """続きの 1 token を spec の検証 block（B=1）の routing に固定して参照へ与え、logits の bit 一致で KV・GDN・QSA の状態を比べる。"""
    verify = spec.forward_verify((5,))
    rows = dict(spec.dynamic.block_layers())
    spec.commit_verify(1)
    ref.dynamic = _FixedRouteRouting(rows)  # spec と同じ routing（ids・weights）を層ごとに与える（読込みは無い）
    ref.experts = _experts_view(model, cfg)  # 参照の expert 表は合成モデルの全 expert（cache に依らない同じ値）
    b = ref.forward((5,), phase="decode", last_only=True).logits
    assert torch.equal(verify.logits, b)


def test_union_refill_rollback_keeps_the_verify_time_routing_of_the_accepted_tokens() -> None:
    """E-H11: refill＋union（既定）の巻戻しは、採用 token を検証時の routing のまま再 forward した状態になる。

    union では、採用 token（anchor）の使える集合に同じ block の不採用 token の読込みが入り、refill はそれを（top-10 の外でも）
    計算に選びうる。`speculate_round` は再 forward で routing を再計算しない（検証時の routing を固定する）ので、巻戻し後の
    状態は「採用分だけを流した状態」ではなく「採用分を検証時の routing で流した状態」に一致する。
    参照: anchor を検証時の routing（3 token の block の行 0）に固定して流し、続きの 1 token も同じ routing で比べる。
    """
    cfg, model = _toy48()
    spec, _, _ = _executor(model, cfg)
    ref, _, _ = _executor(model, cfg)
    assert spec.dynamic.policy.selection == "refill" and spec.verify_semantics == "union"
    spec.forward(PREFILL, phase="prefill")
    ref.forward(PREFILL, phase="prefill")
    captured: dict[int, Any] = {}
    commit = spec.dynamic.commit_block

    def capture(accepted: int, **kwargs: Any) -> int:
        """commit の直前に、検証 block の層ごとの routing を控える（commit 後は block が閉じる）。"""
        captured.update(dict(spec.dynamic.block_layers()))
        return int(commit(accepted, **kwargs))

    spec.dynamic.commit_block = capture
    got = spec.speculate_round(2, drafts=(300, 301), policy=GREEDY, histories=[(), (), ()], rng=np.random.default_rng(0))
    spec.dynamic.commit_block = commit
    assert got.accepted == 0 and got.replayed == 1
    rejected = set(got.rejected_loads)
    # anchor（行 0）の計算に、不採用 token の読込み（union で見える）が入った層がある（refill の選び直しによる）
    assert any((layer, e) in rejected for layer, route in captured.items() for e in route.used[0])
    dynamic_ref, experts_ref = ref.dynamic, ref.experts
    ref.dynamic = _FixedRouteRouting(captured)
    ref.experts = _experts_view(model, cfg)
    ref.forward((2,), phase="decode", last_only=True)  # anchor を検証時の routing（行 0）で流す
    ref.dynamic, ref.experts = dynamic_ref, experts_ref
    assert spec.position == ref.position and spec.observed_tokens == ref.observed_tokens
    _assert_next_token_equal_with_fixed_routing(spec, ref, model, cfg)
