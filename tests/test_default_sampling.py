"""配布の既定 sampling（2026-11-11 ユーザー決定: presence penalty 1.5）。"""
from __future__ import annotations

import pytest

from vtrino_engine.backends.base import Sampling
from vtrino_engine.dist import BlockError, check_generation_config


def test_engine_default_is_qwen_thinking_with_presence_1_5() -> None:
    """Qwen 推奨の思考あり（1.0/0.95/20/0）に presence 1.5 を足した既定。実機 S7 で loop 8→6/98・16K 打切り 12→7。"""
    s = Sampling()
    assert (s.temperature, s.top_p, s.top_k, s.min_p) == (1.0, 0.95, 20, 0.0)
    assert (s.presence, s.frequency, s.repetition) == (1.5, 0.0, 1.0)


def test_distributed_generation_config_must_match_engine_default() -> None:
    """配布 generation_config.json の既定が engine と食い違うと BLOCK（vLLM/HF 利用者と既定を揃える）。"""
    ok = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}
    check_generation_config(ok)
    for bad in ({**ok, "presence_penalty": 0.0}, {k: v for k, v in ok.items() if k != "presence_penalty"},
                {**ok, "temperature": 0.7}):
        with pytest.raises(BlockError):
            check_generation_config(bad)
