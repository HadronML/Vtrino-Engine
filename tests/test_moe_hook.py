"""MoE runner への P2T 差し込み（mask・観測）の呼出し順と BLOCK の検査。CPU・偽の vLLM モジュールのみ。

既存の fake module の流儀（`test_server_install.py`）に合わせ、`moe_runner` のクラスを偽の module で再現する。
検査するのは規則のみ:
- SHA（`moe_runner.py` の 2c6e1fff…）が一致しなければ登録しない（BLOCK）。
- 差し込みは `_apply_quant_method` の入口（gate の直後・monolithic/modular の両経路の共通入口）で、
  mask 前の router_logits を観測し、pool 外を −inf にしてから元の処理を呼ぶ。
- 観測は mask より前。mask 後の値を観測に入れない。
- pool 未設定（owner なし）なら BLOCK（全許可・全禁止にしない）。
- 観測の全層完了後にだけ bridge.end() 相当を進める（bridge は別テストで検査済み）。
- graph 内は decode のみで pool を変えない（pool の切替えは graph 外の apply でだけ）。
"""

from __future__ import annotations

import hashlib
import importlib.machinery
import sys
import types
from pathlib import Path

import pytest
import torch

from vtrino_vllm.errors import BlockError
from vtrino_vllm.moe_hook import MoeRunnerHook, install_moe_hook
from vtrino_vllm.patches import PatchTarget
from vtrino_vllm.vllm_mask import PoolKey, PoolMask

LAYERS = 4
EXPERTS = 512


class FakeRunner:
    """`_apply_quant_method` の呼出しを記録する偽の MoE runner（layer_id を持つ）。"""

    def __init__(self, layer_id: int) -> None:
        """層番号と呼出し記録を持つ。"""
        self.layer_id = layer_id
        self.seen_logits: list[torch.Tensor] = []

    def _apply_quant_method(self, hidden_states: torch.Tensor, router_logits: torch.Tensor) -> torch.Tensor:
        """元の処理。受け取った router_logits（mask 後の値）を記録して返す。"""
        self.seen_logits.append(router_logits.clone())
        return hidden_states


def _pool(seed: int) -> torch.Tensor:
    """各層 10 本以上の決定的な bool pool。"""
    g = torch.Generator().manual_seed(seed)
    scores = torch.rand((LAYERS, EXPERTS), generator=g)
    pool = torch.zeros((LAYERS, EXPERTS), dtype=torch.bool)
    pool.scatter_(1, scores.topk(12, dim=1).indices, True)
    return pool


class Observer:
    """mask 前の観測を記録する偽の観測先（部品A2 の集約の代用）。"""

    def __init__(self) -> None:
        """空の記録を作る。"""
        self.observed: list[tuple[int, torch.Tensor]] = []

    def observe(self, layer: int, logits: torch.Tensor) -> None:
        """mask 前の logits を層付きで記録する。"""
        self.observed.append((layer, logits.clone()))


def test_hook_masks_outside_pool_before_original_call() -> None:
    """差し込みは pool 外を -inf にしてから元の処理へ渡す。pool 内は元の値。"""
    mask = PoolMask("cpu", layers=LAYERS, experts=EXPERTS)
    pool = _pool(1)
    mask.set_pool(pool, PoolKey("r1", "prefill"))
    observer = Observer()
    runner = FakeRunner(layer_id=2)
    hook = MoeRunnerHook(mask, observer)
    hook.attach(runner)
    logits = torch.randn((3, EXPERTS), generator=torch.Generator().manual_seed(7))
    runner._apply_quant_method(torch.zeros(3, 4), logits)
    passed = runner.seen_logits[-1]
    assert torch.isneginf(passed[:, ~pool[2]]).all()
    assert torch.equal(passed[:, pool[2]], logits[:, pool[2]])


def test_hook_observes_pre_mask_logits_not_masked_ones() -> None:
    """観測は mask 前の値。mask 後の -inf を観測に入れない。"""
    mask = PoolMask("cpu", layers=LAYERS, experts=EXPERTS)
    mask.set_pool(_pool(2), PoolKey("r1", "decode"))
    observer = Observer()
    runner = FakeRunner(layer_id=0)
    MoeRunnerHook(mask, observer).attach(runner)
    logits = torch.randn((2, EXPERTS), generator=torch.Generator().manual_seed(8))
    runner._apply_quant_method(torch.zeros(2, 4), logits)
    layer, observed = observer.observed[-1]
    assert layer == 0
    assert torch.equal(observed, logits)
    assert torch.isfinite(observed).all()


def test_hook_blocks_when_pool_is_not_set() -> None:
    """pool 未設定の request に掛けようとしたら BLOCK（黙って全許可しない）。"""
    mask = PoolMask("cpu", layers=LAYERS, experts=EXPERTS)
    runner = FakeRunner(layer_id=1)
    MoeRunnerHook(mask, Observer()).attach(runner)
    with pytest.raises(BlockError):
        runner._apply_quant_method(torch.zeros(1, 4), torch.zeros((1, EXPERTS)))


def test_hook_blocks_non_finite_logits_before_masking() -> None:
    """観測前の logit が非有限なら BLOCK（mask で隠さない）。"""
    mask = PoolMask("cpu", layers=LAYERS, experts=EXPERTS)
    mask.set_pool(_pool(3), PoolKey("r1", "prefill"))
    runner = FakeRunner(layer_id=0)
    MoeRunnerHook(mask, Observer()).attach(runner)
    bad = torch.zeros((1, EXPERTS))
    bad[0, 0] = float("nan")
    with pytest.raises(BlockError):
        runner._apply_quant_method(torch.zeros(1, 4), bad)
    assert runner.seen_logits == []


def test_hook_blocks_layer_outside_range() -> None:
    """層番号が 0..LAYERS−1 の外なら BLOCK（mask の行を取り違えない）。"""
    mask = PoolMask("cpu", layers=LAYERS, experts=EXPERTS)
    mask.set_pool(_pool(4), PoolKey("r1", "prefill"))
    runner = FakeRunner(layer_id=LAYERS)
    MoeRunnerHook(mask, Observer()).attach(runner)
    with pytest.raises(BlockError):
        runner._apply_quant_method(torch.zeros(1, 4), torch.zeros((1, EXPERTS)))


def test_hook_observes_without_changing_when_graph_decode_is_used() -> None:
    """graph 内の decode では pool の値を変えず、既存の mask 行だけを読む（copy_ は graph の外）。"""
    mask = PoolMask("cpu", layers=LAYERS, experts=EXPERTS)
    pool = _pool(5)
    mask.set_pool(pool, PoolKey("r1", "decode"))
    address = mask.tensor.data_ptr()
    runner = FakeRunner(layer_id=3)
    MoeRunnerHook(mask, Observer()).attach(runner)
    runner._apply_quant_method(torch.zeros(1, 4), torch.zeros((1, EXPERTS)))
    assert mask.tensor.data_ptr() == address
    assert torch.equal(mask.tensor, pool)


def test_install_checks_sha_before_hooking(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """install は SHA 一致の時だけ対象を返す。不一致・欠落は BLOCK（何も差し込まない）。"""
    target = tmp_path / "fused_moe" / "runner" / "moe_runner.py"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"class MoERunner:\n    pass\n")
    fake = types.ModuleType("vllm")
    fake.__spec__ = importlib.machinery.ModuleSpec("vllm", loader=None, is_package=True)
    fake.__spec__.submodule_search_locations = [str(tmp_path)]
    monkeypatch.setitem(sys.modules, "vllm", fake)
    wrong = (PatchTarget("fused_moe/runner/moe_runner.py", "0" * 64),)
    with pytest.raises(BlockError, match="SHA"):
        install_moe_hook(tmp_path, wrong)
    good_sha = hashlib.sha256(target.read_bytes()).hexdigest()
    good = (PatchTarget("fused_moe/runner/moe_runner.py", good_sha),)
    assert install_moe_hook(tmp_path, good) == good
    missing = (PatchTarget("fused_moe/runner/absent.py", good_sha),)
    with pytest.raises(BlockError):
        install_moe_hook(tmp_path, missing)


def test_hook_detach_restores_original_method() -> None:
    """detach で元のメソッドに戻る（mask 無しの呼出しへ戻る）。"""
    mask = PoolMask("cpu", layers=LAYERS, experts=EXPERTS)
    mask.set_pool(_pool(6), PoolKey("r1", "prefill"))
    runner = FakeRunner(layer_id=0)
    hook = MoeRunnerHook(mask, Observer())
    hook.attach(runner)
    hook.detach(runner)
    logits = torch.randn((1, EXPERTS))
    runner._apply_quant_method(torch.zeros(1, 4), logits)
    assert torch.equal(runner.seen_logits[-1], logits)


def test_patch_targets_register_moe_runner_with_recorded_sha() -> None:
    """PATCH_TARGETS は moe_runner.py を、記録済みの SHA（部品A の候補）で登録する。"""
    from vtrino_vllm.patches import PATCH_TARGETS

    assert ("model_executor/layers/fused_moe/runner/moe_runner.py", "2c6e1fffba1f4fd2e4c5d3981c4d26f7c0de802fc9c35865748b113c30235da5") in [
        (t.relpath, t.sha256) for t in PATCH_TARGETS
    ]
