"""起動経路の接続の順序と BLOCK の検査（CPU・偽の runner）。vLLM は import しない。"""

from __future__ import annotations

from typing import Any

import pytest

from vtrino_vllm.errors import BlockError
from vtrino_vllm.startup_wiring import ATTACH_ATTR, attach_moe_runners, bind_order_check


class _Runner:
    """MoE runner の偽物（属性を持てる最小の object）。"""

    def __init__(self, layer: int) -> None:
        self.layer_id = layer


def test_attach_once_per_runner_in_order() -> None:
    """全 runner に attach を1回ずつ呼ぶ。件数を返す。"""
    runners = [_Runner(i) for i in range(3)]
    seen: list[int] = []
    count = attach_moe_runners(runners, lambda r: seen.append(r.layer_id))
    assert count == 3
    assert seen == [0, 1, 2]
    assert all(getattr(r, ATTACH_ATTR) for r in runners)


def test_empty_runner_list_blocks() -> None:
    """runner が0件はモデル構築前の呼出しとみなして BLOCK（黙って何も差さない）。"""
    with pytest.raises(BlockError, match="0件"):
        attach_moe_runners([], lambda r: None)


def test_double_attach_blocks() -> None:
    """同じ runner への二重 attach は BLOCK（hook の二重包みを防ぐ）。"""
    runner = _Runner(0)
    attach_moe_runners([runner], lambda r: None)
    with pytest.raises(BlockError, match="二重"):
        attach_moe_runners([runner], lambda r: None)


def test_attach_exception_propagates_without_marking() -> None:
    """attach が失敗したら例外を返し、その runner は attach 済みにしない（再試行できる状態を保つ）。"""
    runner = _Runner(0)

    def boom(_: Any) -> None:
        raise BlockError("SHA 不一致")

    with pytest.raises(BlockError, match="SHA"):
        attach_moe_runners([runner], boom)
    assert not getattr(runner, ATTACH_ATTR, False)


def test_correct_startup_order_passes() -> None:
    """attach → bind → 初期 pool 転送 → forward の順は通る。"""
    bind_order_check(("attach_moe", "bind_runner", "initial_pool_load", "forward"))


def test_missing_step_blocks() -> None:
    """起動段が1つでも欠ければ BLOCK（未接続のまま forward させない）。"""
    for missing in ("attach_moe", "bind_runner", "initial_pool_load"):
        steps = tuple(s for s in ("attach_moe", "bind_runner", "initial_pool_load") if s != missing)
        with pytest.raises(BlockError, match=missing):
            bind_order_check(steps)


def test_out_of_order_blocks() -> None:
    """bind が attach より前、または初期 pool 転送より後なら BLOCK。"""
    with pytest.raises(BlockError, match="順序"):
        bind_order_check(("bind_runner", "attach_moe", "initial_pool_load"))
    with pytest.raises(BlockError, match="順序"):
        bind_order_check(("attach_moe", "initial_pool_load", "bind_runner"))


def test_forward_before_pool_load_blocks() -> None:
    """初期 pool 転送より前の forward は BLOCK（pool 未配置で読ませない）。"""
    with pytest.raises(BlockError, match="forward"):
        bind_order_check(("attach_moe", "forward", "bind_runner", "initial_pool_load"))
