"""起動経路の接続（部品B3、item 2・3・6）。vLLM の実オブジェクトは GPU でしか作れないため、CPU では呼出し順と BLOCK を検査する。

起動の順序（vLLM 0.31.0 のモデル構築後）:
1. `load_model` の後（モデル構築完了後）に、MoE runner ごとに `MoeRunnerHook.attach` を1回だけ呼ぶ。
   runner は `load_model` の後にしか存在しない（plugin.register の時点では無い）。
2. `bind_runner` で `P2TRoutingBackend` を接続する。P1s/D1H は配布形式 F の `prouter/` から読む。
3. 共有置き場の確保と初期 pool の転送（`SharedTransferRunner.initial_load`）は、`bind_runner` の後・初回 forward の前。
4. 置き場の寸法は budget（既定 6,300）。routed 全 expert の GPU 確保は行わない（item 6）。

このモジュールは vLLM を import しない。呼出し側（GPU 上の起動経路）が、各段の戻り値を渡す。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from vtrino_vllm.errors import BlockError

ATTACH_ATTR = "_vtrino_moe_hook_attached"


@dataclass(frozen=True)
class StartupPlan:
    """起動経路の段の順序（検査用）。steps は実行された段の名前の列。"""

    steps: tuple[str, ...]


def attach_moe_runners(runners: Sequence[Any], attach: Callable[[Any], None]) -> int:
    """MoE runner 群へ MoeRunnerHook を1回ずつ attach する。runner が空・二重は BLOCK。

    attach は `MoeRunnerHook.attach` を包んだ関数。戻り値は attach した件数（層数と一致するかは呼出し側が検査する）。
    """
    if not runners:
        raise BlockError("BLOCK MoE runner が0件（モデル構築前に attach している可能性）")
    count = 0
    for runner in runners:
        if getattr(runner, ATTACH_ATTR, False):
            raise BlockError("BLOCK MoE runner への二重 attach")
        attach(runner)
        setattr(runner, ATTACH_ATTR, True)
        count += 1
    return count


def bind_order_check(steps: Sequence[str]) -> None:
    """起動段の順序を検査する。attach → bind → 共有置き場の初期転送 → forward の順が必須。"""
    required = ("attach_moe", "bind_runner", "initial_pool_load")
    positions = []
    for name in required:
        if name not in steps:
            raise BlockError(f"BLOCK 起動段が欠けている: {name}")
        positions.append(steps.index(name))
    if positions != sorted(positions):
        raise BlockError(f"BLOCK 起動段の順序が不正（期待 {required}）")
    if "forward" in steps and steps.index("forward") < positions[-1]:
        raise BlockError("BLOCK 初期 pool 転送の前に forward が走った")
