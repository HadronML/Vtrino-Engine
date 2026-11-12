"""OpenAI 互換 request の chat_template_kwargs から P2T の effort を決める（CPU・vLLM 非依存）。

出典: Vtrino-V1-Flash `src/vtrino/analysis/run12_effort_v1.py`（effort 正本と enable_thinking・reasoning_effort の写像）。
規則（Qwen3.8-Flash-Next-FP8 の chat_template.jinja:46-56 と照合済み）:
- 無指定（kwargs が None・空、または enable_thinking と reasoning_effort の両方が無い）は xhigh（思考あり）。
- enable_thinking 無指定・true は思考あり。reasoning_effort は low・medium・xhigh のいずれか、無指定なら xhigh。
- enable_thinking=false は non-thinking。reasoning_effort は値を検証せず無視し、ログに残す。
- bool 以外の enable_thinking、および思考ありでの reasoning_effort の型違い・語彙外・None は BLOCK。
"""

from __future__ import annotations

import logging
from collections.abc import Mapping

from vtrino_engine.errors import BlockError

logger = logging.getLogger(__name__)

NON_THINKING = "non-thinking"
THINKING_EFFORTS: tuple[str, ...] = ("low", "medium", "xhigh")
DEFAULT_EFFORT = "xhigh"


def effort_from_chat_kwargs(kwargs: Mapping[str, object] | None) -> str:
    """chat_template_kwargs から P2T の effort（low・medium・non-thinking・xhigh）を決める。

    P2T と無関係な key は無視する。値が規則に合わなければ BLOCK する。
    """
    values: Mapping[str, object] = {} if kwargs is None else kwargs
    thinking: object = values.get("enable_thinking", True)
    if type(thinking) is not bool:
        raise BlockError(f"BLOCK enable_thinking must be a bool: {thinking!r}")
    has_effort = "reasoning_effort" in values
    if not thinking:
        if has_effort:
            logger.info("enable_thinking=false: ignore reasoning_effort and use non-thinking")
        return NON_THINKING
    if not has_effort:
        return DEFAULT_EFFORT
    effort = values["reasoning_effort"]
    if type(effort) is not str or effort not in THINKING_EFFORTS:
        raise BlockError(f"BLOCK reasoning_effort must be one of {THINKING_EFFORTS} : {effort!r}")
    return effort
