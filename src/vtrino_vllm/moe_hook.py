"""MoE runner への P2T 差し込み（部品B2）: pool の mask と mask 前の観測（CPU・vLLM 非依存の本体）。

差し込み位置（vLLM 0.31.0、`model_executor/layers/fused_moe/runner/moe_runner.py`）:
- `_apply_quant_method`（:595）の入口。gate の直後で、monolithic（`forward_monolithic`）と modular
  （`router.select_experts`）の両経路が通る共通の入口。gate の出力 `router_logits` は :903-910 で作られ、
  `_apply_quant_method` は :921 で呼ばれる。
- 処理: (1) pool 未設定なら BLOCK、(2) 層番号と logits の形・有限性を検査、(3) mask 前の logits を観測先へ渡す、
  (4) pool 外を -inf にした logits を元の `_apply_quant_method` へ渡す。
- 観測は mask より前。BLOCK は元の処理を呼ぶ前に起きる。

差し込み対象は `PATCH_TARGETS` に SHA 固定で登録する（`install_moe_hook`）。SHA が一致しない vLLM では登録しない。
vLLM の import は `install_moe_hook` の中でだけ行う（CPU のテストは vLLM 無しで本体を検査する）。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

import torch

from vtrino_vllm.errors import BlockError
from vtrino_vllm.patches import PatchTarget, verify_patch_targets
from vtrino_vllm.vllm_mask import PoolMask, apply_pool

ORIGINAL_ATTR = "_vtrino_original_apply_quant_method"
MOE_RUNNER_RELPATH = "model_executor/layers/fused_moe/runner/moe_runner.py"
MOE_RUNNER_SHA256 = "2c6e1fffba1f4fd2e4c5d3981c4d26f7c0de802fc9c35865748b113c30235da5"


class MaskObserver(Protocol):
    """mask 前の logits を層付きで受ける観測先（部品A2 の集約）。"""

    def observe(self, layer: int, logits: torch.Tensor) -> None:
        """層 layer の mask 前 logits（token×expert）を受ける。"""
        ...


class MoeRunnerHook:
    """MoE runner の `_apply_quant_method` を包み、mask 前の観測と pool の mask を行う。"""

    def __init__(self, mask: PoolMask, observer: MaskObserver, *, check_finite: bool = True) -> None:
        """mask（pool の device tensor）と観測先を受け取る。runner は attach で渡す。

        check_finite=False は CUDA graph の内側で使う（有限性の検査は readback 時に行う。graph 内で同期させない）。
        """
        self._mask = mask
        self._observer = observer
        self._check_finite = check_finite

    def attach(self, runner: Any) -> None:
        """runner の `_apply_quant_method` を包む。元のメソッドは runner に退避する（二重 attach は BLOCK）。"""
        if hasattr(runner, ORIGINAL_ATTR):
            raise BlockError("BLOCK 同じ runner への P2T 差し込みの二重登録")
        original: Callable[..., Any] = runner._apply_quant_method
        setattr(runner, ORIGINAL_ATTR, original)

        def wrapped(hidden_states: torch.Tensor, router_logits: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            """mask 前観測 → mask → 元の処理。BLOCK は元の処理の前に起きる。"""
            layer = int(runner.layer_id)
            logits = self._checked_logits(router_logits)
            self._observer.observe(layer, logits)
            masked = apply_pool(router_logits, self._mask, layer)
            return original(hidden_states, masked, *args, **kwargs)

        runner._apply_quant_method = wrapped

    def detach(self, runner: Any) -> None:
        """包みを外して元のメソッドへ戻す。attach していなければ BLOCK。"""
        if not hasattr(runner, ORIGINAL_ATTR):
            raise BlockError("BLOCK 差し込みが無い runner の detach")
        runner._apply_quant_method = getattr(runner, ORIGINAL_ATTR)
        delattr(runner, ORIGINAL_ATTR)

    def _checked_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """観測前の logits の形・dtype・有限性を検査する（mask で隠す前に止める）。"""
        if logits.dim() != 2 or logits.shape[1] != self._mask.experts:
            raise BlockError(f"BLOCK router_logits は (token, {self._mask.experts}) が必要")
        if not self._check_finite:
            return logits
        if not torch.isfinite(logits).all():
            raise BlockError("BLOCK 観測前の router_logits が非有限")
        return logits


def install_moe_hook(vllm_root: Any, targets: tuple[PatchTarget, ...]) -> tuple[PatchTarget, ...]:
    """差し込み対象の SHA を検査し、検査を通った対象だけを返す。不一致・欠落は BLOCK（何も差し込まない）。

    実際の上書き（`MoeRunnerHook.attach`）は呼出し側が、この戻り値を確認した後に行う。
    CPU では vLLM を import せず、SHA の検査だけを行う。
    """
    verify_patch_targets(vllm_root, targets)
    return targets
