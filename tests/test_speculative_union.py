"""投機の union 規則と投機なし decode の差（E-F3c の index 9 の切り分け）。CPU・toy のみ。

判別の 2 条件（依頼 E-F3c §1）:
- (A) 容量を全 expert 数以上にした動的 cache（初期で全常駐・読込み 0・追い出し 0）。union の効果は出ない。
  ここで「常に外す偽 drafter」の投機が投機なしの greedy と token 列一致すれば、差は union（読込み）由来。
- (B) 通常容量（480）では、同じ block 規則の参照と一致すること。参照は Engine の投機経路（speculate_round）を使わず、
  executor の公開 API（forward_verify・commit_verify と F2 の固定 routing の replay）だけで 1 round ずつ作る。

参照の出発点は、通常の Engine（投機なし）で max_tokens=1 の prefill だけ行った後の実行器（会話に残る実行器の
prefill 末の状態）。投機の round 本体は参照に入れない。
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

from tests.test_p2t_block import _FixedRouteRouting
from tests.test_speculative_engine import GREEDY, NO_THINK, TEMPLATE, _ScriptedDrafter
from vtrino_engine.chat.template import ChatTemplate, ChatTokenizer
from vtrino_engine.engine import Engine, EngineConfig, GenerationResult
from vtrino_engine.p2t import LAYERS
from vtrino_engine.speculative import SpeculativeConfig

EXPERTS = 512
FULL = LAYERS * EXPERTS  # 全 expert 数（条件 A の容量）
DEFAULT_BUDGET = 480  # 通常容量（tests の既存 Engine と同じ）
TRUTH_LEN = 12
VOCAB = 248320
FILLER = 248320


def _msgs() -> list[dict[str, Any]]:
    """検査用の 1 turn の入力（既存の検査と同じ）。"""
    return [{"role": "user", "content": "q"}]


def _engine(tok: ChatTokenizer, *, budget: int, spec: SpeculativeConfig | None = None, draft: Any = None,
            fill: bool = False) -> Engine:
    """Engine を作る。fill=True なら全 expert を初期常駐にする（条件 A。読込み 0・追い出し 0 の前提）。"""
    cfg = EngineConfig(p2t_budget_slots=budget, speculative=spec)
    eng = Engine.toy(tokenizer=tok, template=ChatTemplate(Path(TEMPLATE).read_text()), config=cfg, draft_source=draft)
    if fill:
        eng.residency.fill([(layer, e) for layer in range(LAYERS) for e in range(EXPERTS)])
    return eng


def _run(eng: Engine, rid: str, *, max_tokens: int) -> GenerationResult:
    """本物の生成経路（greedy）で 1 request を実行する。"""
    return eng.generate(_msgs(), sampling=GREEDY, max_tokens=max_tokens, stop=(), request_id=rid,
                        template_kwargs=NO_THINK)


def _plain(tok: ChatTokenizer, *, budget: int, fill: bool) -> tuple[int, ...]:
    """投機なしの greedy の列（正解の参照）。"""
    return tuple(_run(_engine(tok, budget=budget, fill=fill), "plain", max_tokens=TRUTH_LEN).generated)


def _argmax(row: torch.Tensor) -> int:
    """1 行の argmax（同点は ID の小さい方）。"""
    return int(torch.argmax(row).item())


def _reference_from_prefill(tok: ChatTokenizer, *, budget: int, fill: bool, block: int) -> tuple[Any, int, Any, int]:
    """投機なし Engine の prefill 末の実行器・最初の anchor（generated[0]）・生の expert 表・prompt 長を返す。

    参照の予備 slot は投機の Engine と同じ（block 長に合わせた max_verify_block）にする。投機の round は使わず、
    prefill の後に投機なしの 1 token の生成（max_tokens=1）だけ行う。会話に残る実行器は prefill 末の状態のまま。
    観測の口（observer）は参照に不要なので外す。生の expert 表は合成モデルの packed tensor（参照の forward が読む）。
    prompt 長は drafter の位置（絶対位置 = prompt 長＋生成上の index）を参照で Engine と同じにするために返す。
    """
    eng = _engine(tok, budget=budget, fill=fill, spec=SpeculativeConfig(block=block), draft=_wrong_none())
    out = _run(eng, "prefill-only", max_tokens=1)
    conv = eng._conversation
    assert conv is not None, "the prefill-end executor must be kept by the conversation"
    ex = conv.executor
    ex.observer = None
    return ex, out.generated[0], eng._source_experts, len(out.prompt_ids)


def _wrong_none() -> Any:
    """参照の生成は投機を使わないので、draft_source は呼ばれない（投機なしの 1 token の生成に使う空の出し手）。"""

    class _Never:
        def observe_inputs(self, taps: Any) -> None:
            """観測は受けるが、草案は作らない（契約上の観測の呼出しは許す。草案の呼出しだけを禁じる）。"""
            del taps

        def draft(self, anchor: int, block: int, position: int) -> tuple[int, ...]:
            raise AssertionError("the reference must not call the drafter")

    return _Never()



def _reference_rounds(ex: Any, anchor: int, *, block: int, drafter: Callable[[int, int, int], tuple[int, ...]],
                      generated: list[int], limit: int, raw_experts: Any, prompt_len: int) -> tuple[list[int], list[dict[str, Any]]]:
    """投機なしの参照を、block 規則の 1 round ずつ作る（投機の round 本体を共有しない）。

    1 round: (1) 検証 block（anchor＋草案）を forward_verify で流す（cache は block 中は変わらない）
    (2) 位置ごとの argmax で greedy の採否を自前で決める（採用 k・bonus）
    (3) KV・GDN の状態を round 前へ戻し、採用分だけを検証時の routing を固定して decode で流す（F2 の参照の作り方）
    (4) 位置・観測を round 前へ戻し、commit_verify(採用入力数) で cache を block 末に反映する。
    戻りは生成列（limit で打ち切り）と、round ごとの記録（anchor の位置・草案・採否・層ごとの BlockRoute）。
    草案の位置は Engine と同じ絶対位置（prompt 長＋生成上の index）。
    """
    records: list[dict[str, Any]] = []
    while len(generated) < limit:
        position = prompt_len + len(generated) - 1
        drafts = drafter(anchor, block, position)
        if len(drafts) != block - 1:
            raise AssertionError("reference drafter must return block-1 tokens")
        blk = (anchor, *drafts)
        p0, o0 = ex.position, ex.observed_tokens
        snap = ex.backend.snapshot(ex.state)
        verify = ex.forward_verify(blk)
        rows = verify.logits.reshape(len(blk), -1)
        routes = dict(ex.dynamic.block_layers())
        k = 0
        while k < len(drafts) and _argmax(rows[k]) == drafts[k]:
            k += 1
        new_tokens = [*drafts[:k], _argmax(rows[k])]
        inputs = 1 + k
        ex.backend.restore(ex.state, snap)
        ex.position, ex.observed_tokens = p0, o0
        real_dyn, real_experts = ex.dynamic, ex.experts
        ex.dynamic, ex.experts = _FixedRouteRouting(routes), raw_experts
        for j in range(inputs):
            ex.forward((blk[j],), phase="decode", last_only=True)
        ex.dynamic, ex.experts = real_dyn, real_experts
        ex.position, ex.observed_tokens = p0, o0
        ex.commit_verify(inputs)
        records.append({"position": position, "anchor": anchor, "drafts": drafts, "accepted": k, "routes": routes,
                        "inputs": inputs})
        for t in new_tokens:
            if len(generated) >= limit:
                break
            generated.append(t)
        anchor = new_tokens[-1]
    return generated, records


def _wrong(truth: list[int]) -> _ScriptedDrafter:
    """常に外す偽 drafter（正解列から切り出し、必ず違う値）。"""
    return _ScriptedDrafter(truth, "wrong", VOCAB)


# --- 条件 A: 全常駐（union の効果が無い） ---------------------------------------------------


@pytest.mark.parametrize("block", [4, 8])
def test_condition_a_full_residency_wrong_drafter_matches_plain_greedy(byte_tokenizer: ChatTokenizer,
                                                                       block: int) -> None:
    """(A) 全常駐（読込み 0・追い出し 0）では、常に外す偽 drafter の投機が投機なしの greedy と token 列一致する。

    一致すれば、通常容量での差は union（読込み）由来と言える。一致しなければ実装の欠陥（仮説 B）。
    """
    truth = _plain(byte_tokenizer, budget=FULL, fill=True)
    eng = _engine(byte_tokenizer, budget=FULL, spec=SpeculativeConfig(block=block), draft=_wrong(list(truth)), fill=True)
    out = _run(eng, f"A{block}", max_tokens=TRUTH_LEN)
    assert out.generated == truth
    assert out.speculative is not None and out.speculative["block"] == block


# --- 条件 B: 通常容量。参照（block 規則）と一致 ----------------------------------------------


@pytest.mark.parametrize("block", [4, 8])
def test_condition_b_default_capacity_engine_matches_block_rule_reference(byte_tokenizer: ChatTokenizer,
                                                                          block: int) -> None:
    """(B) 通常容量の投機の token 列は、同じ block 規則の参照（投機経路を使わない）と一致する。

    一致すれば、Engine の投機 round は block 規則を正しく実装している（実装の欠陥ではない）。
    """
    truth = _plain(byte_tokenizer, budget=DEFAULT_BUDGET, fill=False)
    ex, anchor, raw, prompt_len = _reference_from_prefill(byte_tokenizer, budget=DEFAULT_BUDGET, fill=False, block=block)
    drafter = _wrong(list(truth))
    # 参照の drafter も Engine と同じ契約（prefill の全位置の観測を先に受ける、位置は絶対位置）で呼ぶ。
    drafter.observe_inputs(tuple({} for _ in range(prompt_len)))
    ref, _ = _reference_rounds(ex, anchor, block=block, drafter=drafter.draft, generated=[anchor],
                               limit=TRUTH_LEN, raw_experts=raw, prompt_len=prompt_len)
    eng = _engine(byte_tokenizer, budget=DEFAULT_BUDGET, spec=SpeculativeConfig(block=block), draft=_wrong(list(truth)))
    out = _run(eng, f"B{block}", max_tokens=TRUTH_LEN)
    assert tuple(ref) == out.generated, f"engine {out.generated} vs block-rule reference {tuple(ref)}"


@pytest.mark.parametrize("block", [4, 8])
def test_decode_pool_is_decided_once_per_turn_across_rounds(byte_tokenizer: ChatTokenizer, block: int) -> None:
    """巻戻し（`_restore_round`）が pool の decode 決定を戻さない: D1 の並び（decide の set_order）は turn に 1 回だけ。

    回帰（E-F3c の index 9）: 巻戻しが pool を丸ごと戻し、毎 round decode を決め直して LRU の使用順を D1 の並びで
    上書きしていた。投機なしの decode は turn に 1 回しか決めない。
    """
    truth = _plain(byte_tokenizer, budget=DEFAULT_BUDGET, fill=False)
    eng = _engine(byte_tokenizer, budget=DEFAULT_BUDGET, spec=SpeculativeConfig(block=block), draft=_wrong(list(truth)))
    calls: list[str] = []
    original = eng.residency.set_order

    def counting(order: Any, *args: Any, **kwargs: Any) -> Any:
        import traceback
        calls.append(traceback.extract_stack(limit=3)[-2].name)
        return original(order, *args, **kwargs)

    eng.residency.set_order = counting  # type: ignore[method-assign]
    out = _run(eng, f"once{block}", max_tokens=TRUTH_LEN)
    assert out.speculative is not None and out.speculative["verify_steps"] > 1
    assert calls.count("decide") == 1, calls
