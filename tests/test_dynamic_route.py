"""動的 cache の routing（閾値・2 段上限・top-1 救済・prefill の chunk 単位読込み）の検査。CPU・決定的 fixture。

- 学習側 `Vtrino-V1-Flash/src/vtrino/train/gb2_threshold_routing.py` の `route_threshold` を正本とし、同じ入力
  （`tests/fixtures/p2t/threshold_route_v2.json`、正本の出力を生成して保存）で、重み・加算数・捨てた mass・used が一致することを検査する。
  学習側の `empty` は常に偽（救済で必ず 1 lane 残るため）。本実装の救済は別の出力 `forced` で数える。
  filler（重み 0 の lane の ID）は学習側と違う（本実装は残した lane の ID）。数値に効くのは重み > 0 の lane だけなので、その lane だけを比べる。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from vtrino_engine.backends.reference.dynamic_route import dynamic_route
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.dynamic_types import DynamicPolicy

FIXTURE = Path(__file__).parent / "fixtures" / "p2t" / "threshold_route_v2.json"


def _cases() -> list[dict]:  # type: ignore[type-arg]
    return json.loads(FIXTURE.read_text(encoding="utf-8"))["cases"]


@pytest.mark.parametrize("case", _cases(), ids=lambda c: f"seed{c['seed']}-t{c['tokens']}")
def test_decode_matches_learning_route_threshold(case: dict) -> None:  # type: ignore[type-arg]
    """学習側 route_threshold（drop、E-H11 より前の正本）と同じ入力で、重み・加算数・捨てた mass・使用カウンタが一致する。

    この fixture は drop の出力なので、drop を明示して読む（旧い記録を既定の refill で読み替えない）。
    refill の一致は `test_p2t_refill.py`（`threshold_route_refill_v1.json`）。
    """
    policy = DynamicPolicy(threshold=case["threshold"], token_cap=case["token_cap"], layer_cap=case["layer_cap"],
                           selection="drop")
    resident = tuple(i for i, v in enumerate(case["allowed"][0]) if v)
    raw = torch.tensor(case["raw"], dtype=torch.float32)
    out = dynamic_route(raw, resident, tuple(case["used_in"]), policy, phase="decode")
    expected_w = torch.tensor(case["weights"], dtype=torch.float32)
    expected_ids = torch.tensor(case["ids"], dtype=torch.int64)
    torch.testing.assert_close(out.weights, expected_w, rtol=1e-6, atol=1e-7)
    kept = expected_w > 0
    assert torch.equal(out.ids[kept], expected_ids[kept])
    assert list(out.added) == case["added"]
    torch.testing.assert_close(
        torch.tensor(out.dropped, dtype=torch.float64), torch.tensor(case["dropped"], dtype=torch.float64), rtol=1e-6, atol=1e-7
    )
    assert list(out.used_out) == case["used_out"]
    assert not any(case["empty"])


def test_layer_cap_is_enforced_and_top1_is_rescued_only_when_nothing_is_left() -> None:
    """層の上限 2 を超えない。常駐にも読込みにも残らない時だけ top-1 を 1 個救済で読む。"""
    logits = torch.zeros(1, 512)
    logits[0, 100:110] = torch.linspace(5.0, 4.0, 10)
    out = dynamic_route(logits, tuple(range(10)), (0,), DynamicPolicy(threshold=0.0001, token_cap=16, layer_cap=2), phase="decode")
    assert out.added == (2,) and out.forced == (False,)
    out2 = dynamic_route(logits, (0,), (16,), DynamicPolicy(threshold=1.0, token_cap=16, layer_cap=2), phase="decode")
    assert out2.forced == (True,) and out2.added == (1,) and out2.loads == (100,)


def test_token_cap_limits_total_loads_per_token() -> None:
    """token の上限（既使用数を含む）を超える読込みは行わない。残り 1 個なら 1 個だけ読む。"""
    logits = torch.zeros(1, 512)
    logits[0, 100:110] = torch.linspace(5.0, 4.0, 10)
    out = dynamic_route(logits, (), (15,), DynamicPolicy(threshold=0.0001, token_cap=16, layer_cap=2), phase="decode")
    assert out.added == (1,)
    assert out.forced == (False,)
    assert out.used_out == (16,)


def test_resident_top10_lanes_are_always_kept_and_counted_as_hits() -> None:
    """常駐の lane は閾値に関係なく残り、hits に数える。読込みも捨て mass も 0。"""
    logits = torch.zeros(1, 512)
    logits[0, :10] = torch.arange(10, 0, -1, dtype=torch.float32)
    out = dynamic_route(logits, tuple(range(10)), (0,), DynamicPolicy(threshold=0.5, token_cap=16, layer_cap=2), phase="decode")
    assert out.hits == (10,) and out.added == (0,) and out.dropped == (0.0,) and out.loads == ()
    assert out.kept == tuple(range(10))


def test_dropped_mass_is_outside_the_kept_set_and_kept_weights_sum_to_one() -> None:
    """捨てた mass は元の top-10 の正規化 mass。残した lane の重みは和 1 に再正規化する。"""
    logits = torch.zeros(1, 512)
    logits[0, :10] = torch.arange(10, 0, -1, dtype=torch.float32)
    out = dynamic_route(logits, (0, 1), (0,), DynamicPolicy(threshold=1.0, token_cap=16, layer_cap=2), phase="decode")
    assert out.forced == (False,)
    assert float(out.weights[0].sum()) == pytest.approx(1.0, abs=1e-6)
    assert out.dropped[0] > 0.0


def test_prefill_loads_top_demand_experts_per_chunk_with_cap() -> None:
    """prefill は chunk 内の需要（top-10 の重みの和）が高い cache 外 expert を prefill_cap 個だけ読む。"""
    chunk = torch.zeros(3, 512)
    chunk[:, 300] = 4.0
    chunk[0, 301] = 3.9
    chunk[1, 302] = 3.9
    chunk[2, 303] = 3.9
    out = dynamic_route(chunk, (), (0, 0, 0), DynamicPolicy(threshold=0.005, token_cap=16, layer_cap=2, prefill_cap=2), phase="prefill")
    assert out.loads[0] == 300 and len(out.loads) == 2
    assert out.added == (0, 0, 0)


def test_prefill_rescues_a_token_whose_top10_is_all_outside_the_loaded_set() -> None:
    """chunk の読込みで token の lane が 1 つも残らないときは、その token の top-1 を読んで使う（forced）。"""
    chunk = torch.zeros(2, 512)
    chunk[0, 10] = 9.0
    chunk[1, 20] = 9.0
    chunk[1, 21] = 8.9
    out = dynamic_route(chunk, (), (0, 0), DynamicPolicy(threshold=0.005, token_cap=16, layer_cap=2, prefill_cap=1), phase="prefill")
    assert out.forced[1] is True
    assert 20 in out.loads


def test_policy_rejects_out_of_range_values() -> None:
    """閾値・上限は黙って補正せず BLOCK する。bool の上限も拒否する。"""
    with pytest.raises(BlockError):
        DynamicPolicy(threshold=1.5, token_cap=16, layer_cap=2)
    with pytest.raises(BlockError):
        DynamicPolicy(threshold=0.005, token_cap=-1, layer_cap=2)
    with pytest.raises(BlockError):
        DynamicPolicy(threshold=0.005, token_cap=16, layer_cap=True)
    with pytest.raises(BlockError):
        DynamicPolicy(threshold=0.005, token_cap=16, layer_cap=2, prefill_cap=-1)
