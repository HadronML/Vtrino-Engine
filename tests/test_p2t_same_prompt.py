"""同じ prompt を、直前の生成が 1 token（forward 済みの生成が 0 個）だった後に送り直しても止まらない（2026-11-29 に見つけた不具合）。

直前の turn の P2T の記録の prefix は「prompt＋forward 済みの生成」で、生成が 1 token の時は prompt と同じになる。
同じ prompt を送ると、P1s の入力（記録の末尾より後の区間）が空になり、`p1s_utility` が BLOCK していた
（例: max_tokens=1 の疎通確認の直後に、同じ request を送る client）。
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("torch")


def test_resending_the_same_prompt_after_a_one_token_generation(tmp_path: Path) -> None:
    """記録の prefix が prompt 全体と一致する時は、P1s の入力を prompt 全体にし、その出所を full と記録する。"""
    from tests.test_reference_loader import _write_distribution
    from vtrino_engine.backends.base import Sampling
    from vtrino_engine.engine import Engine, EngineConfig, toy_geometry

    greedy = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)
    _, sha = _write_distribution(tmp_path, toy_geometry())
    eng = Engine.from_distribution(tmp_path, manifest_sha256=sha, config=EngineConfig(speculative=None))
    msgs = [{"role": "user", "content": "ping"}]
    first = eng.generate(msgs, sampling=greedy, max_tokens=1, stop=(), request_id="r1")
    second = eng.generate(msgs, sampling=greedy, max_tokens=2, stop=(), request_id="r2")
    assert len(first.generated) == 1 and len(second.generated) >= 1
    assert second.p2t.p1s_source == "full"
