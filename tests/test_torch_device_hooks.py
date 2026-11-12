"""高速 kernel の差し込み口（hook）の検査: 名前付きで登録し、登録が無ければ参照を使い、登録の失敗は BLOCK する。

- 今回は実装しない（Marlin FP8 の linear・FLA の GDN・Triton の QSA）。差し込み口と呼出し点だけを作る。
- 登録は明示。未登録の名前は既定（参照）を使い、その事実を観測できる（silent fallback を見えるようにする）。
- 登録された hook が例外を投げたら、参照へ黙って戻さず BLOCK する。
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from vtrino_engine.backends.torch_device.hooks import KNOWN_HOOKS, KernelHooks
from vtrino_engine.errors import BlockError


def test_known_hook_names_are_the_three_planned_kernels() -> None:
    """差し込み口は決まった名前だけ（Marlin FP8 linear・FLA GDN・Triton QSA）。"""
    assert set(KNOWN_HOOKS) == {"linear_fp8_marlin", "gdn_fla", "qsa_triton"}


def test_unregistered_hook_is_reported_as_reference() -> None:
    """未登録の hook は参照を使い、その事実（参照）を観測できる。"""
    hooks = KernelHooks()
    assert hooks.resolve("linear_fp8_marlin") == "reference"


def test_registered_hook_is_called_and_unknown_name_is_blocked() -> None:
    """登録した hook は呼ばれ、語彙外の名前は登録も解決もできない（BLOCK）。"""
    hooks = KernelHooks()
    calls: list[int] = []
    hooks.register("gdn_fla", lambda *args: calls.append(1) or args[0])
    assert hooks.resolve("gdn_fla") == "registered"
    assert hooks.call("gdn_fla", 7) == 7 and calls == [1]
    with pytest.raises(BlockError, match="unknown hook name"):
        hooks.register("not_a_kernel", lambda *args: None)


def test_failing_registered_hook_is_blocked_not_silently_reverted() -> None:
    """登録済み hook が失敗したら、参照へ黙って戻さず BLOCK する。"""
    hooks = KernelHooks()

    def broken(*args: object) -> object:
        raise RuntimeError("kernel failed")

    hooks.register("qsa_triton", broken)
    with pytest.raises(BlockError, match="qsa_triton"):
        hooks.call("qsa_triton", 1)
