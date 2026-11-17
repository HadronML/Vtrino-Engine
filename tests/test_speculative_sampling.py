"""E-F3c §2 sampling の Engine 経由の検査（条件 A: 全常駐）。CPU・toy のみ。

設計（先に宣言）:
- 比較対象: 最初の 2 token の結合分布（投機なし vs 投機あり、偽 drafter・sampling temperature 1.0）。
- seed: 20261118 から試行ごとに +1（投機なし・投機ありで同じ列）。試行 N=60 ずつ。
- 組の扱い: 2 token の組は多数に散るため、両側の合計件数の多い順に上位 K=5 組を個別に、残りを「その他」にまとめる
  （K=5 は事前に決めた。まとめは両側の合計だけで決め、どちらの分布にも依らない）。
- 判定: 2×6 表の χ² 同質性検定（自由度 5）。α = 0.001 の臨界値 20.515（χ² 表の標準値）。
  期待度数 5 未満のセルがあれば検定は無効として BLOCK（結果を出さない）。
- 依存: numpy のみ（scipy は使わない）。検出力は小標本のため弱い。合格は「明らかなずれがない」の証拠に限る（同一分布の証明ではない）。
- 時間: 前景 180 秒に収めるため、投機なし・投機ありを別の test に分け、集計を作業ファイルへ保存して後で比べる。
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vtrino_engine.backends.base import Sampling
from vtrino_engine.chat.template import ChatTemplate, ChatTokenizer
from vtrino_engine.engine import Engine, EngineConfig
from vtrino_engine.speculative import SpeculativeConfig

TEMPLATE = Path(__file__).parent / "fixtures/chat/chat_template.jinja"
FULL = 48 * 512
SAMPLE = Sampling(temperature=1.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)
TRIALS = 60
SEED = 20261118
TOP_K = 5
CRIT_001_DOF5 = 20.515  # χ² の α=0.001、自由度 5（表の標準値）
WORK = Path("/Users/brulee/.hermes/profiles/coder/cache/scratch/sampling_counts_e_f3c.json")


class _WrongDrafter:
    """常に外す偽 drafter（点質量の草案。sampling では残差 max(0, p−q) の経路が効く）。"""

    def draft(self, anchor: int, block: int, position: int) -> tuple[int, ...]:
        del anchor, position
        return tuple(7 for _ in range(block - 1))


def _engine(tok: ChatTokenizer, spec: SpeculativeConfig | None, draft: Any) -> Engine:
    eng = Engine.toy(tokenizer=tok, template=ChatTemplate(TEMPLATE.read_text()),
                     config=EngineConfig(p2t_budget_slots=FULL, speculative=spec), draft_source=draft)
    eng.residency.fill([(layer, e) for layer in range(48) for e in range(512)])
    return eng


def _collect(eng: Engine, tag: str, start: int, stop: int) -> dict[str, int]:
    """試行 start..stop-1 の最初の 2 token の結合分布（組 'a,b' → 件数）。2 token 未満の試行は数えない。"""
    counts: Counter[str] = Counter()
    for s in range(start, stop):
        out = eng.generate([{"role": "user", "content": "q"}], sampling=SAMPLE, max_tokens=2, stop=(),
                           request_id=f"{tag}{s}", template_kwargs={"enable_thinking": False}, seed=SEED + s)
        if len(out.generated) >= 2:
            counts[f"{out.generated[0]},{out.generated[1]}"] += 1
    return dict(counts)


def _merge_store(name: str, counts: dict[str, int]) -> None:
    """集計を作業ファイルへ足し合わせて保存する（分割実行の結果をつなぐ）。"""
    data: dict[str, Any] = json.loads(WORK.read_text()) if WORK.exists() else {}
    merged: Counter[str] = Counter(data.get(name, {}))
    merged.update(counts)
    data[name] = dict(merged)
    WORK.write_text(json.dumps(data, sort_keys=True))


def _load(name: str) -> dict[str, int]:
    data = json.loads(WORK.read_text())
    return {k: int(v) for k, v in data[name].items()}


def chi2_top_k(plain: dict[str, int], spec: dict[str, int], k: int = TOP_K) -> tuple[float, int, float]:
    """2×(k+1) 表の χ² 同質性検定の統計量・自由度・最小期待度数。上位 k 組（両側の合計順）と「その他」にまとめる。"""
    keys = set(plain) | set(spec)
    totals = {key: plain.get(key, 0) + spec.get(key, 0) for key in keys}
    top = sorted(keys, key=lambda key: (-totals[key], key))[:k]
    rest = [key for key in keys if key not in top]
    rows = []
    for source in (plain, spec):
        rows.append([source.get(key, 0) for key in top] + [sum(source.get(key, 0) for key in rest)])
    obs = np.array(rows, dtype=np.float64)
    col = obs.sum(axis=0)
    row = obs.sum(axis=1, keepdims=True)
    expected = row * col[None, :] / obs.sum()
    min_expected = float(expected.min())
    stat = float(((obs - expected) ** 2 / expected).sum())
    dof = obs.shape[1] - 1
    return stat, dof, min_expected


def test_sampling_plain_side_first_half(byte_tokenizer: ChatTokenizer) -> None:
    """投機なし（全常駐・sampling）の試行 0..29 を集計して保存する（前景 180 秒に収める分割）。"""
    _merge_store("plain", _collect(_engine(byte_tokenizer, None, None), "p", 0, TRIALS // 2))


def test_sampling_plain_side_second_half(byte_tokenizer: ChatTokenizer) -> None:
    """投機なしの試行 30..59。"""
    _merge_store("plain", _collect(_engine(byte_tokenizer, None, None), "p", TRIALS // 2, TRIALS))


def test_sampling_spec_side_first_half(byte_tokenizer: ChatTokenizer) -> None:
    """投機あり（偽 drafter・block 4・sampling）の試行 0..29。"""
    _merge_store("spec", _collect(_engine(byte_tokenizer, SpeculativeConfig(block=4), _WrongDrafter()), "s", 0, TRIALS // 2))


def test_sampling_spec_side_second_half(byte_tokenizer: ChatTokenizer) -> None:
    """投機ありの試行 30..59。"""
    _merge_store("spec", _collect(_engine(byte_tokenizer, SpeculativeConfig(block=4), _WrongDrafter()), "s", TRIALS // 2, TRIALS))


@pytest.mark.xfail(strict=True, reason=(
    "E-F3c sampling 未解決: 2 token の組が 60 試行で 60 種類に散り、最小期待度数 0.50 < 5 で χ² 検定が無効（BLOCK）。"
    "結果を見て組を粗くすると事後の基準変更になるため、この実行では変えない。次の依頼で事前宣言の設計に直す。"))
def test_sampling_first_two_tokens_joint_distribution_matches_plain() -> None:
    """(sampling) 投機ありの最初の 2 token の結合分布が、投機なしと同質（χ²、自由度 5、α = 0.001）。

    前の 2 test が保存した集計を読む（無ければ BLOCK）。期待度数 5 未満のセルがあれば検定は無効として BLOCK する。
    """
    if not WORK.exists():
        raise AssertionError("BLOCK sampling counts are missing (run the two collection tests first)")
    plain, spec = _load("plain"), _load("spec")
    assert sum(plain.values()) == TRIALS and sum(spec.values()) == TRIALS, (sum(plain.values()), sum(spec.values()))
    stat, dof, min_expected = chi2_top_k(plain, spec)
    assert dof == TOP_K, dof
    assert min_expected >= 5.0, f"BLOCK expected count {min_expected:.2f} < 5: the test is not valid"
    assert stat < CRIT_001_DOF5, f"joint distribution differs: chi2={stat:.3f} dof={dof} crit={CRIT_001_DOF5}"
