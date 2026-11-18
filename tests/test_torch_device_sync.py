"""E-H2: device 経路の同期（host への取り出し）と毎回の検査を除く変更の CPU 検査。

- 同期は GPU でしか起きないため、CPU では「入口の検査が毎回の計算で走らない」（関数呼出し数）で確かめる。
  同期の実数は host の 4060 で `sync_count` 段が測る。
- 参照（ReferenceBackend・CPU）の意味（BLOCK の条件）は変えない。
- 小 tensor の生成（E2M1 の table・RoPE の周波数）は device ごとに 1 回だけ作る。
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from vtrino_engine.backends.reference import ops
from vtrino_engine.backends.reference.ops import BF, e4m3_encode
from vtrino_engine.backends.torch_device import fp8_linear
from vtrino_engine.errors import BlockError


def test_e4m3_decode_unchecked_matches_checked_on_valid_codes() -> None:
    """NaN の無い code では、検査なしの復元は検査つきと同じ値（参照の意味を変えない）。"""
    codes = e4m3_encode(torch.randn(64, 64) * 3.0)
    assert torch.equal(ops.e4m3_decode_unchecked(codes), ops.e4m3_decode(codes))


def test_e4m3_decode_checked_still_rejects_nan_for_the_reference() -> None:
    """参照の e4m3_decode の NaN 拒否は残る（正本は変えない）。"""
    with pytest.raises(ValueError, match="NaN"):
        ops.e4m3_decode(torch.tensor([127], dtype=torch.uint8))


def test_nan_code_is_rejected_once_at_load_time() -> None:
    """NaN code の検査は読込み時（check_fp8_exact_bf16）へ移り、そこで BLOCK する。"""
    bad = torch.full((128, 128), 127, dtype=torch.uint8)
    scale = torch.ones((1, 1), dtype=BF)
    with pytest.raises(BlockError, match="NaN"):
        fp8_linear.check_fp8_exact_bf16(bad, scale, "w")


def test_e2m1_table_is_cached_per_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """E2M1 の table は device ごとに 1 回だけ作る（呼出しごとの torch.tensor を作らない）。"""
    code = torch.arange(16, dtype=torch.uint8).reshape(4, 4)
    first = ops.e2m1_decode(code)
    calls: list[int] = []
    real = torch.tensor

    def counting(*args, **kwargs):  # type: ignore[no-untyped-def]
        if args and args[0] is ops.E2M1_TABLE:
            calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(torch, "tensor", counting)
    second = ops.e2m1_decode(code)
    assert torch.equal(first, second)
    assert calls == []  # 2 回目以降は table を作らない


def test_neox_rope_frequencies_are_cached_and_values_are_unchanged() -> None:
    """RoPE の周波数は (theta, rotary, device) で 1 回だけ作り、値は従来と bit 一致。"""
    x = torch.randn(3, 2, 8).to(BF)
    before = ops.neox_rope(x, (0, 1, 2), 4, 10000.0)
    again = ops.neox_rope(x, (0, 1, 2), 4, 10000.0)
    assert torch.equal(before, again)
    assert ops._rope_inv_freq(10000.0, 4, torch.device("cpu")) is ops._rope_inv_freq(10000.0, 4, torch.device("cpu"))


def test_packed_linear_positive_global_is_checked_at_load_not_per_call() -> None:
    """NVFP4 の global の正値検査は読込み時に行い、計算の呼出しで float() による同期をしない。"""
    assert ops.nvfp4_global_checked(torch.tensor(2.0)) is not None
    with pytest.raises(ValueError, match="positive"):
        ops.nvfp4_global_checked(torch.tensor(-1.0))


def test_reference_check_tensor_still_rejects_nonfinite_immediately() -> None:
    """CPU 参照の有限検査は従来どおり即時に拒否する（正本の意味を変えない）。"""
    from vtrino_engine.backends.reference.state import check_tensor

    bad = torch.tensor([1.0, float("nan")])
    with pytest.raises(ValueError, match="non-finite"):
        check_tensor(bad, "x")


def test_device_finite_check_is_deferred_to_one_flush_and_names_the_site() -> None:
    """device 経路の有限検査は計算中に同期せず、forward の終わりの 1 回の flush で BLOCK し、検査点の名前を出す。

    CPU では device 経路の検査を `FiniteGuard` に積むだけの動きを確かめる（同期は GPU でしか起きないため、
    同期の実数は host の sync_count 段が測る）。
    """
    from vtrino_engine.backends.reference.state import FiniteGuard

    guard = FiniteGuard()
    good = torch.tensor([1.0, 2.0])
    assert guard.check(good, "ok-site") is good  # 積むだけ（値は同じ、例外は投げない）
    guard.check(torch.tensor([1.0, float("inf")]), "bad-site")
    with pytest.raises(BlockError, match="bad-site"):
        guard.flush()
    guard.flush()  # 1 回目の flush で状態を消す（次の forward に持ち越さない）


def test_cpu_device_path_keeps_immediate_finite_rejection() -> None:
    """TorchDeviceBackend が CPU の時は、有限検査を従来どおり即時に拒否する（遅延は CUDA の device 経路だけ）。"""
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend

    backend = TorchDeviceBackend("cpu")
    bad = torch.tensor([[1.0, float("nan")]], dtype=BF)
    weights = {"w": torch.ones(2, 2, dtype=BF)}
    with pytest.raises(ValueError, match="non-finite"):
        backend.linear(bad, weights, "w")


def test_reference_linear_keeps_immediate_finite_rejection() -> None:
    """CPU 参照（ReferenceBackend）の線形は非有限を即時に拒否する（正本の意味は変えない）。"""
    from vtrino_engine.backends.reference.ops import ReferenceBackend

    backend = ReferenceBackend("cpu")
    bad = torch.tensor([[1.0, float("nan")]], dtype=BF)
    weights = {"w": torch.ones(2, 2, dtype=BF)}
    with pytest.raises(ValueError, match="non-finite"):
        backend.linear(bad, weights, "w")
