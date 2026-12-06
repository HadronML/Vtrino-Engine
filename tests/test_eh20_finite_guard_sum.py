"""E-H20: FiniteGuard の通常の検査を 1 回の FP32 の総和にした（判定は flush でまとめて）。検出の保証は従来と同じ。

- NaN・+inf・-inf・+inf と -inf の同居（総和が NaN）を、どの dtype（FP32・BF16・FP16）でも検査点の名前つきで BLOCK する。
- 有限の値は通る。非浮動小数は検査しない。FP64 は従来の判定のまま。flush の後は状態を持ち越さない。
- 有限値の総和の overflow は BLOCK 側に倒れる（見逃さない向きの誤検出だけ）。
"""

from __future__ import annotations

import pytest
import torch

from vtrino_engine.backends.reference.state import FiniteGuard
from vtrino_engine.errors import BlockError


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("poison", [float("nan"), float("inf"), float("-inf"), "both"])
def test_any_non_finite_value_is_blocked_with_its_site(dtype: torch.dtype, poison: object) -> None:
    g = FiniteGuard()
    g.check(torch.ones(5, dtype=dtype), "ok")
    bad = torch.zeros(7, dtype=dtype)
    if poison == "both":
        bad[1], bad[4] = float("inf"), float("-inf")
    else:
        bad[3] = poison  # type: ignore[assignment]
    g.check(bad, "site-x")
    with pytest.raises(BlockError, match="site-x"):
        g.flush()
    g.flush()  # 状態は消えている


def test_finite_values_pass_and_extra_rides_along() -> None:
    g = FiniteGuard()
    g.check(torch.randn(4, 8, dtype=torch.bfloat16), "a")
    g.check(torch.randn(3), "b")
    g.check(torch.arange(5), "ints")  # 非浮動小数は検査しない
    g.check(torch.tensor([1.0, 2.0], dtype=torch.float64), "f64")
    assert g.flush(extra=torch.tensor([7, 9])) == [7, 9]


def test_float64_keeps_the_previous_check() -> None:
    g = FiniteGuard()
    g.check(torch.tensor([1.0, float("nan")], dtype=torch.float64), "f64-nan")
    with pytest.raises(BlockError, match="f64-nan"):
        g.flush()


def test_overflowing_finite_sum_fails_closed() -> None:
    g = FiniteGuard()
    g.check(torch.full((4,), 3.0e38, dtype=torch.float32), "huge")
    with pytest.raises(BlockError, match="huge"):
        g.flush()
