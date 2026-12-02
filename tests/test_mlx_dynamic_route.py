"""MLX 経路の動的 cache の routing（numpy 版、torch 非依存）の検査。

- 学習側 `route_threshold` の fixture（`tests/fixtures/p2t/threshold_route_v2.json`）と、decode の重み・加算数・
  捨てた mass・使用カウンタが一致すること（既存の CPU 参照 `test_dynamic_route` と同じ正本）。
- 参照（torch の `dynamic_route`）と、ランダムな入力で全フィールドが一致すること（torch が無い環境では skip）。
- MLX 経路の routing モジュールは torch を読まない（MLX 経路の実行時に torch を持ち込まない）。
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vtrino_engine.backends.mlx.dynamic_route import dynamic_route
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.dynamic_types import DynamicPolicy

FIXTURE = Path(__file__).parent / "fixtures" / "p2t" / "threshold_route_v2.json"
EXPERTS = 512


def _cases() -> list[dict[str, Any]]:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))["cases"]


@pytest.mark.parametrize("case", _cases(), ids=lambda c: f"seed{c['seed']}-t{c['tokens']}")
def test_decode_matches_learning_route_threshold(case: dict[str, Any]) -> None:
    """学習側 route_threshold（drop、E-H11 より前の正本）と同じ入力で、重み・加算数・捨てた mass・使用カウンタが一致する。

    この fixture は drop の出力なので drop を明示して読む。refill の一致は `test_p2t_refill.py`。
    """
    policy = DynamicPolicy(threshold=case["threshold"], token_cap=case["token_cap"], layer_cap=case["layer_cap"],
                           selection="drop")
    resident = tuple(i for i, v in enumerate(case["allowed"][0]) if v)
    raw = np.asarray(case["raw"], dtype=np.float32)
    out = dynamic_route(raw, resident, tuple(case["used_in"]), policy, phase="decode")
    expected_w = np.asarray(case["weights"], dtype=np.float32)
    expected_ids = np.asarray(case["ids"], dtype=np.int64)
    assert out.ids.dtype == np.int64 and out.weights.dtype == np.float32
    np.testing.assert_allclose(out.weights, expected_w, rtol=1e-6, atol=1e-7)
    kept = expected_w > 0
    assert np.array_equal(out.ids[kept], expected_ids[kept])
    assert list(out.added) == case["added"]
    np.testing.assert_allclose(np.asarray(out.dropped, dtype=np.float64), np.asarray(case["dropped"], dtype=np.float64),
                               rtol=1e-6, atol=1e-7)
    assert list(out.used_out) == case["used_out"]
    assert not any(case["empty"])


def test_module_does_not_import_torch_or_mlx() -> None:
    """MLX 経路の routing・動的 cache の core は torch を読まない（別 process で import して確かめる）。

    mlx の `mlx.core` は routing 自体には不要なので、routing と core の import では読まないことも確かめる。
    """
    code = (
        "import sys\n"
        "import vtrino_engine.backends.mlx.dynamic_route\n"
        "import vtrino_engine.routed.dynamic\n"
        "import vtrino_engine.routed.dynamic_runtime\n"
        "bad = {'torch', 'mlx'} & sys.modules.keys()\n"
        "assert not bad, bad\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


def test_input_shape_and_range_are_checked_not_repaired() -> None:
    """形・有限性・常駐 ID の範囲・used の長さは黙って直さず BLOCK する。"""
    policy = DynamicPolicy(threshold=0.005, token_cap=16, layer_cap=2)
    ok = np.zeros((2, EXPERTS), dtype=np.float32)
    with pytest.raises(BlockError):
        dynamic_route(np.zeros((2, 10), dtype=np.float32), (), (0, 0), policy, phase="decode")
    bad = ok.copy()
    bad[0, 0] = np.nan
    with pytest.raises(BlockError):
        dynamic_route(bad, (), (0, 0), policy, phase="decode")
    with pytest.raises(BlockError):
        dynamic_route(ok, (0, 0), (0, 0), policy, phase="decode")  # 重複
    with pytest.raises(BlockError):
        dynamic_route(ok, (), (0,), policy, phase="decode")  # used の長さ不一致
    with pytest.raises(BlockError):
        dynamic_route(ok, (), (0, 0), policy, phase="chunk")  # 未知の phase


def test_decode_resident_lanes_hits_and_mass_follow_the_reference_rules() -> None:
    """常駐の lane は残り、hits に数える。読込みは 0。捨てた mass は元の top-10 の正規化 mass。"""
    x = np.zeros((1, EXPERTS), dtype=np.float32)
    x[0, :10] = np.arange(10, 0, -1, dtype=np.float32)
    out = dynamic_route(x, tuple(range(10)), (0,), DynamicPolicy(threshold=0.5, token_cap=16, layer_cap=2), phase="decode")
    assert out.hits == (10,) and out.added == (0,) and out.dropped == (0.0,) and out.loads == ()
    assert out.kept == tuple(range(10))


def test_prefill_loads_top_demand_outside_the_cache_with_cap() -> None:
    """prefill は chunk の需要が高い cache 外 expert を prefill_cap 個だけ読む。token ごとの上限は使わない。"""
    chunk = np.zeros((3, EXPERTS), dtype=np.float32)
    chunk[:, 300] = 4.0
    chunk[0, 301] = 3.9
    chunk[1, 302] = 3.9
    chunk[2, 303] = 3.9
    out = dynamic_route(chunk, (), (0, 0, 0), DynamicPolicy(threshold=0.005, token_cap=16, layer_cap=2, prefill_cap=2),
                        phase="prefill")
    assert out.loads[0] == 300 and len(out.loads) == 2
    assert out.added == (0, 0, 0)


def test_prefill_rescues_a_token_with_no_lane_left() -> None:
    """chunk の読込みで token の lane が 1 つも残らなければ、その token の top-1 を救済で読む（forced）。"""
    chunk = np.zeros((2, EXPERTS), dtype=np.float32)
    chunk[0, 10] = 9.0
    chunk[1, 20] = 9.0
    chunk[1, 21] = 8.9
    out = dynamic_route(chunk, (), (0, 0), DynamicPolicy(threshold=0.005, token_cap=16, layer_cap=2, prefill_cap=1), phase="prefill")
    assert out.forced[1] is True
    assert 20 in out.loads


def _random_inputs(seed: int, n: int) -> tuple[np.ndarray, tuple[int, ...]]:
    """決定的な乱数の logits と、常駐の部分集合（同じ seed で同じ）。"""
    rng = np.random.default_rng(seed)
    raw = (rng.standard_normal((n, EXPERTS)) * 2.0).astype(np.float32)
    resident = tuple(sorted(int(e) for e in rng.choice(EXPERTS, size=40, replace=False)))
    return raw, resident


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_decode_and_prefill_equal_the_torch_reference_on_random_inputs(seed: int) -> None:
    """MLX 版（numpy）と torch の参照の routing 判定は完全一致し、重み・捨て mass は FP32 の 1 ulp 級の誤差内で一致する。

    numpy と torch の exp は SIMD 実装が違うため、softmax の値は bit 一致しない（実測の最大差 6e-8）。
    判定（候補・救済・上限・読込み・使用数）は閾値比較なので完全一致を要求する。
    """
    torch = pytest.importorskip("torch")
    from vtrino_engine.backends.reference.dynamic_route import dynamic_route as ref_route

    policy = DynamicPolicy(threshold=0.02, token_cap=16, layer_cap=2, prefill_cap=3)
    raw, resident = _random_inputs(seed, 4)
    used = tuple(range(4))
    mine = dynamic_route(raw, resident, used, policy, phase="decode")
    want = ref_route(torch.from_numpy(raw), resident, used, policy, phase="decode")
    assert np.array_equal(mine.ids, want.ids.numpy())
    np.testing.assert_allclose(mine.weights, want.weights.numpy(), rtol=1e-6, atol=1e-7)
    assert mine.added == want.added and mine.forced == want.forced and mine.hits == want.hits
    assert mine.misses == want.misses and mine.loads == want.loads and mine.kept == want.kept
    assert mine.used_out == want.used_out
    np.testing.assert_allclose(np.asarray(mine.dropped), np.asarray(want.dropped), rtol=1e-6, atol=1e-7)

    mine_p = dynamic_route(raw, resident, (0,) * 4, policy, phase="prefill")
    want_p = ref_route(torch.from_numpy(raw), resident, (0,) * 4, policy, phase="prefill")
    assert np.array_equal(mine_p.ids, want_p.ids.numpy())
    np.testing.assert_allclose(mine_p.weights, want_p.weights.numpy(), rtol=1e-6, atol=1e-7)
    assert mine_p.loads == want_p.loads and mine_p.kept == want_p.kept and mine_p.forced == want_p.forced


@pytest.mark.parametrize("probability,expected_loads", [(0.015 - 1e-6, ()), (0.015 + 1e-6, (334,))])
def test_final_policy_block_threshold_boundary_matches_torch(probability: float, expected_loads: tuple[int, ...]) -> None:
    """H15-2fix: 最終の閾値（2026-12-02 から .015、それまで .01）±1e-6で読込みは変わるが、同じ入力のtorch/numpyは完全に同じ判定。

    常駐346をtop-1にして救済を避け、既使用38で新cap96を実際に使う（旧cap16なら読めない）。
    境界を丸めたりepsilonで候補を補うのではなく、full-512 softmaxの>=を検査する。
    """
    torch = pytest.importorskip("torch")
    from vtrino_engine.backends.mlx.dynamic_route import block_route
    from vtrino_engine.backends.reference.dynamic_block_route import block_route as reference

    raw = np.zeros((1, EXPERTS), dtype=np.float32)
    raw[0, 346] = 4.0
    # 他511個のexp和から、expert334のfull-softmax確率を作る。
    raw[0, 334] = np.log(probability * (np.exp(4.0) + 510) / (1.0 - probability))
    policy = DynamicPolicy()
    assert (policy.threshold, policy.token_cap, policy.layer_cap, policy.prefill_cap) == (.015, 96, 2, 8)
    kwargs = {"semantics": "union", "count_forced_in_used": True}
    actual = block_route(raw, (346,), (38,), policy, **kwargs)
    expected = reference(torch.from_numpy(raw), (346,), (38,), policy, **kwargs)
    assert actual.loads == expected.loads == expected_loads
    assert actual.used_out == expected.used_out == (38 + len(expected_loads),)
    assert actual.forced == expected.forced == (False,)
    assert np.array_equal(actual.ids, expected.ids.numpy())
    np.testing.assert_allclose(actual.weights, expected.weights.numpy(), rtol=1e-6, atol=1e-7)
