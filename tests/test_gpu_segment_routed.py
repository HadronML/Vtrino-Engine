"""E-H8b 段 4: GPU 段の選び方（GpuSegment）と 2 段の routed（two_tier）を結ぶ、配置に依らない出力の CPU 検査。

- 方針（D1 の有用度の上位）で選んだ GPU 段を、two_tier_routed_cpu の gpu_experts に渡す。
- 別の選び方（有用度の下位・逆順・全 RAM・全 GPU）でも、同じ route の routed 出力が bit 一致する（配置に依らない）。
- GPU 段の件数は capacity 以下、GPU 段の expert 件数は route が使う集合から数える。
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tests.test_torch_device_two_tier import TOP_K, H, _case
from vtrino_engine.backends.torch_device.two_tier import two_tier_routed_cpu
from vtrino_engine.routed.gpu_segment import GpuSegment, TopUtilityPolicy

LAYER = 0
POOL = 16


class _Reversed:
    """別の選び方（有用度の下位）。方針の口に差し替えられることを示す。"""

    def choose(self, utility: np.ndarray, capacity: int) -> frozenset[tuple[int, int]]:
        """有用度の最下位 capacity 件。"""
        flat = utility.reshape(-1)
        order = np.argsort(flat, kind="stable")[:capacity]
        experts = utility.shape[1]
        return frozenset((int(i // experts), int(i % experts)) for i in order)


def _gpu_set(policy: object, utility: np.ndarray, capacity: int) -> set[int]:
    """方針で GPU 段を選び、層 LAYER の expert 番号の集合にする。"""
    seg = GpuSegment(layers=utility.shape[0], experts=utility.shape[1], capacity=capacity, policy=policy)  # type: ignore[arg-type]
    seg.begin_turn(utility)
    return {e for (layer, e) in seg.gpu_keys if layer == LAYER}


@pytest.mark.parametrize("tokens", [1, 4])
def test_segment_choice_does_not_change_the_routed_output(tokens: int) -> None:
    """D1 上位・下位・全 RAM・全 GPU のどの段割当でも、routed の出力は bit 一致（配置に依らない routing）。"""
    x, route, experts = _case(51, tokens, POOL)
    utility = np.random.default_rng(3).random((1, POOL))
    results = []
    for gpu in (
        _gpu_set(TopUtilityPolicy(), utility, capacity=5),
        _gpu_set(_Reversed(), utility, capacity=5),
        set(),
        set(range(POOL)),
    ):
        got, _ = two_tier_routed_cpu(x, route.ids, route.weights, experts, gpu_experts=gpu, hidden=H)
        results.append(got)
    for other in results[1:]:
        assert torch.equal(results[0], other)


def test_top_policy_segment_is_what_the_routed_uses_as_gpu_tier() -> None:
    """D1 上位で選んだ GPU 段の expert は、route が使うもののうち GPU 段に入った分だけを計数する。"""
    x, route, experts = _case(52, 2, POOL)
    utility = np.random.default_rng(4).random((1, POOL))
    gpu = _gpu_set(TopUtilityPolicy(), utility, capacity=5)
    _, counts = two_tier_routed_cpu(x, route.ids, route.weights, experts, gpu_experts=gpu, hidden=H)
    used = {int(v) for v in route.ids.flatten().tolist()}
    assert counts.gpu == len(used & gpu)
    assert counts.gpu + counts.ram == len(used)
    assert route.ids.shape[1] == TOP_K
