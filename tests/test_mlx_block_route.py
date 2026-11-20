"""MLX 経路の検証 block の routing（numpy 版 `backends.mlx.dynamic_route.block_route`）の検査。CPU・numpy・fixture のみ。

- 式の正本は `routed.dynamic_block.plan_block`。MLX 版は同じ式を numpy で 1 層ぶん書く薄いラッパー（torch を読まない）。
- 検査: (1) torch 版 `reference.dynamic_block_route.block_route` と全項目が一致する（同じ入力・同じ規則）。
  (2) 学習側 `block_replay` の fixture（union・causal、block 1・4・8、全 draft 採用）を、MLX 版の routing で再生した
  保持率・読込み/token・block あたり最大読込みが一致する。
- 置き場の物理 slot（容量 C ＋ 予備 R）は `DynamicResident` の規則で検査する（ここでは置き場を経由して block を回す）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vtrino_engine.backends.mlx.dynamic_route import block_route as mlx_block_route
from vtrino_engine.backends.reference.dynamic_block_route import block_route as torch_block_route
from vtrino_engine.routed.dynamic import DynamicResident
from vtrino_engine.routed.dynamic_runtime import DynamicRouting
from vtrino_engine.routed.dynamic_types import DynamicPolicy

torch = pytest.importorskip("torch")

LAYERS = 48
EXPERTS = 512
TOP = 10
RESERVE = (16 + LAYERS) * 8
FIXTURE = Path(__file__).parent / "fixtures" / "p2t_block"


def _policy() -> DynamicPolicy:
    return DynamicPolicy(threshold=0.005, token_cap=16, layer_cap=2, prefill_cap=8)


def _raw_logits(seed: int, tokens: int) -> np.ndarray:
    """決定的な mask 前 logit（token×512）。確率が閾値の近くに分布するように散らす。"""
    rng = np.random.default_rng(seed)
    return (rng.normal(size=(tokens, EXPERTS)) * 3.0).astype(np.float32)


@pytest.mark.parametrize("selection", ["refill", "drop"])
@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("semantics", ["union", "causal"])
@pytest.mark.parametrize("count_forced", [True, False])
def test_mlx_block_route_matches_the_torch_block_route_bit_for_bit(seed: int, semantics: str, count_forced: bool,
                                                                   selection: str) -> None:
    """MLX 経路の numpy 版は torch 版と同じ決定（ids・読込み・使用・保持率）と同じ捨てた mass を返す。

    重みは FP32 の softmax の丸めの順序だけが違い（実測の最大差 6e-8、1 ulp 程度）、許容差 1e-6 で比べる。
    決定（ids・読込み・使用）は完全一致を要求する。選択（refill 既定・drop 明示）の両方で検査する（E-H11）。
    """
    raw = _raw_logits(seed, tokens=4)
    resident = tuple(sorted({int(e) for e in np.random.default_rng(seed + 100).choice(EXPERTS, size=40, replace=False)}))
    used = (0, 3, 7, 15)
    policy = DynamicPolicy(threshold=0.005, token_cap=16, layer_cap=2, prefill_cap=8, selection=selection)
    a = mlx_block_route(raw, resident, used, policy, semantics=semantics, count_forced_in_used=count_forced)
    b = torch_block_route(torch.from_numpy(raw), resident, used, policy, semantics=semantics,
                          count_forced_in_used=count_forced)
    assert np.array_equal(np.asarray(a.ids), b.ids.numpy())
    assert np.allclose(np.asarray(a.weights), b.weights.numpy(), rtol=0.0, atol=1e-6)
    assert a.token_loads == b.token_loads and a.loads == b.loads and a.kept == b.kept
    assert a.added == b.added and a.forced == b.forced and a.hits == b.hits and a.misses == b.misses
    assert a.used_out == b.used_out and a.used == b.used and a.refilled == b.refilled
    assert np.allclose(a.dropped, b.dropped, rtol=0.0, atol=1e-6)
    assert np.allclose(a.retention, b.retention, rtol=0.0, atol=1e-6)


def test_mlx_block_route_rejects_bad_shapes_and_semantics() -> None:
    """形・semantics の不正は黙って直さず BLOCK する（torch 版と同じ）。"""
    from vtrino_engine.errors import BlockError

    with pytest.raises(BlockError):
        mlx_block_route(np.zeros((2, 100), np.float32), (), (0, 0), _policy(), semantics="union", count_forced_in_used=True)
    with pytest.raises(BlockError):
        mlx_block_route(_raw_logits(0, 2), (), (0, 0), _policy(), semantics="bogus", count_forced_in_used=True)


def _replay_mlx(ids: np.ndarray, probs: np.ndarray, initial: np.ndarray, block: int, semantics: str) -> dict[str, Any]:
    """学習側の fixture を、MLX 経路の numpy 版 routing で置き場（物理 slot 付き）に通して再生する（全 draft 採用）。"""
    capacity = len(initial)
    res = DynamicResident(capacity, LAYERS, EXPERTS, loader=lambda layer, expert: (layer, expert), expert_bytes=1,
                          reserve_slots=RESERVE)
    res.fill([(int(a), int(b)) for a, b in initial])

    def stub(inputs: Any, resident: tuple[int, ...], used: tuple[int, ...], policy: DynamicPolicy, *,
             semantics: str, count_forced_in_used: bool) -> Any:
        lanes, pr = inputs
        from vtrino_engine.routed.dynamic_block import block_route_from_plan, plan_block

        order = np.stack([np.lexsort((lanes[j], -pr[j])) for j in range(lanes.shape[0])])
        plan = plan_block(lanes, pr, order, resident=frozenset(resident), used=used, threshold=policy.threshold,
                          token_cap=policy.token_cap, layer_cap=policy.layer_cap, semantics=semantics,
                          count_forced_in_used=count_forced_in_used)
        zeros = np.zeros(lanes.shape, np.float32)
        return block_route_from_plan(plan, lanes=lanes, probs=pr, ids=lanes, weights=zeros,
                                     dropped=(0.0,) * lanes.shape[0])

    routing = DynamicRouting(res, _policy(), route_fn=lambda *a, **k: None, expert_bytes=1, block_route_fn=stub)
    decode = ids.shape[0]
    retained: list[float] = []
    block_loads: list[int] = []
    for start in range(0, decode, block):
        size = min(block, decode - start)
        routing.begin_block(size, semantics=semantics, count_forced_in_used=False)
        for layer in range(LAYERS):
            lanes = ids[start:start + size, layer].astype(np.int64)
            pr = probs[start:start + size, layer].astype(np.float32)
            routing.route_block_layer(layer, (lanes, pr))
            routing.await_block_loads()
        per_layer = [out.retention for _, out in routing.block_layers()]
        for j in range(size):
            retained.append(float(np.mean([per_layer[layer][j] for layer in range(LAYERS)])))
        block_loads.append(routing.commit_block(size))
    loads = np.asarray(block_loads)
    return {
        "retention_mean": float(np.mean(retained)),
        "retention_p5": float(np.percentile(retained, 5)),
        "retention_min": float(np.min(retained)),
        "loads_per_token": float(loads.sum() / decode),
        "loads_per_block_max": int(loads.max()),
    }


@pytest.mark.parametrize("semantics", ["union", "causal"])
@pytest.mark.parametrize("block", [1, 4, 8])
def test_mlx_block_routing_replays_the_learning_side_fixture(semantics: str, block: int) -> None:
    """MLX 経路の routing で学習側 `block_replay`（全 draft 採用）を再生し、保持率・読込み/token・最大読込みが一致する。"""
    data = np.load(FIXTURE / "block_toy.npz")
    expected = json.loads((FIXTURE / "block_toy.json").read_text())[f"{semantics}-{block}"]
    got = _replay_mlx(data["expert_ids"], data["probabilities"], data["initial_keys"], block, semantics)
    assert got["loads_per_block_max"] == expected["loads_per_block_max"]
    for key in ("retention_mean", "retention_p5", "retention_min", "loads_per_token"):
        assert got[key] == pytest.approx(expected[key], rel=1e-9, abs=1e-12), key
