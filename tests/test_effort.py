"""chat_template_kwargs から P2T の effort を決める規則（CPU のみ）。"""

from __future__ import annotations

import pytest

from vtrino_vllm.effort import effort_from_chat_kwargs
from vtrino_vllm.errors import BlockError


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        (None, "xhigh"),  # 無指定は思考あり・template 既定の xhigh
        ({}, "xhigh"),
        ({"enable_thinking": True}, "xhigh"),
        ({"enable_thinking": True, "reasoning_effort": "low"}, "low"),
        ({"enable_thinking": True, "reasoning_effort": "medium"}, "medium"),
        ({"enable_thinking": True, "reasoning_effort": "xhigh"}, "xhigh"),
        ({"reasoning_effort": "low"}, "low"),  # enable_thinking 無指定は思考あり
        ({"enable_thinking": False}, "non-thinking"),
        ({"unrelated": 1}, "xhigh"),  # P2T と無関係な key は無視する
    ],
)
def test_effort_mapping(kwargs: dict[str, object] | None, expected: str) -> None:
    """chat template の既定どおりの写像（無指定は xhigh、enable_thinking=false は non-thinking）。"""
    assert effort_from_chat_kwargs(kwargs) == expected


@pytest.mark.parametrize(
    "kwargs",
    [
        {"enable_thinking": False, "reasoning_effort": "low"},  # 矛盾
        {"enable_thinking": True, "reasoning_effort": "high"},  # 語彙外
        {"enable_thinking": True, "reasoning_effort": "non-thinking"},  # 語彙は思考あり 3 段のみ
        {"enable_thinking": True, "reasoning_effort": None},
        {"enable_thinking": "false"},  # 型違い
        {"enable_thinking": None},
        {"enable_thinking": 0},
        {"reasoning_effort": 3},
    ],
)
def test_effort_mapping_blocks_unknown_or_conflicting_values(kwargs: dict[str, object]) -> None:
    """語彙外・型違い・矛盾は BLOCK する（黙った既定値へ退避しない）。"""
    with pytest.raises(BlockError):
        effort_from_chat_kwargs(kwargs)
