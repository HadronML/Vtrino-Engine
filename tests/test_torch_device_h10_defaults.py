"""E-H10: CUDA の既定経路の切替え（GDN は FLA、HC は融合、CUDA graph、融合 routed）と、FLA の依存の扱い。

- CPU の既定は従来どおり（参照の GDN・torch の HC・graph なし・融合 routed なし・routed は CPU 経路）。
- CUDA の既定は FLA・融合 HC・graph・融合 routed・routed は全 token を device 経路（CUDA の検査は host で実行）。
- FLA が読めない環境は理由付き BLOCK（参照へ黙って戻さない）。FLA の import 前の固定 flags は、未設定なら固定値を入れ、
  別の値が設定済みなら変えずに BLOCK する。
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")

from vtrino_engine.backends.torch_device import gdn_fla
from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend


def test_cpu_defaults_stay_on_the_reference_paths() -> None:
    """CPU の既定は従来の経路のまま（bit 一致の参照を保つ）。"""
    b = TorchDeviceBackend("cpu")
    assert (b.gdn_kernel, b.hc_kernel, b.cuda_graphs, b.fused_routed) == ("reference", "torch", False, False)
    assert b.policy.device_min_tokens is None
    assert b.hooks.resolve("gdn_fla") != "registered"


def test_pin_environment_fills_missing_flags_and_keeps_conflicting_ones(monkeypatch: pytest.MonkeyPatch) -> None:
    """未設定の flags は固定値で入れる。別の値が設定済みなら変えず、検査（validate_environment）が BLOCK する。"""
    if any(n == "fla" or n.startswith("fla.") for n in sys.modules):
        pytest.skip("FLA is already imported in this process")
    for name in gdn_fla.REQUIRED_ENV:
        monkeypatch.delenv(name, raising=False)
    gdn_fla.pin_environment()
    for name, value in gdn_fla.REQUIRED_ENV.items():
        assert os.environ[name] == value
    gdn_fla.validate_environment()
    name = next(iter(gdn_fla.REQUIRED_ENV))
    monkeypatch.setenv(name, "something-else")
    gdn_fla.pin_environment()
    assert os.environ[name] == "something-else"
    from vtrino_engine.errors import BlockError

    with pytest.raises(BlockError, match=name):
        gdn_fla.validate_environment()


def test_a_missing_fla_blocks_with_the_reason() -> None:
    """FLA（fla-core 0.5.2）が入っていない環境で FLA の経路を読むと、理由付きで BLOCK する（別 process、環境を汚さない）。"""
    code = ("from vtrino_engine.backends.torch_device import gdn_fla\n"
            "from vtrino_engine.errors import BlockError\n"
            "import importlib.metadata as m\n"
            "try:\n    m.distribution('fla-core')\n    print('INSTALLED')\n    raise SystemExit(0)\n"
            "except m.PackageNotFoundError:\n    pass\n"
            "gdn_fla.pin_environment()\n"
            "try:\n    gdn_fla.load_runtime()\nexcept BlockError as exc:\n    print('BLOCK', exc)\n")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    if done.stdout.startswith("INSTALLED"):
        pytest.skip("fla-core is installed here (the CUDA host); the CUDA default test covers it")
    assert "BLOCK" in done.stdout and "fla-core 0.5.2" in done.stdout


def test_cuda_defaults_use_fla_fused_hc_graphs_and_the_fused_routed_path() -> None:
    """CUDA の既定は FLA・融合 HC・graph・融合 routed・全 token を device 経路（host の 3060 で実行。Mac は skip）。"""
    if not torch.cuda.is_available():
        pytest.skip("CUDA が無い（Mac は skip。host で実行）")
    b = TorchDeviceBackend("cuda:0")
    assert (b.gdn_kernel, b.hc_kernel, b.cuda_graphs, b.fused_routed) == ("fla", "triton", True, True)
    assert b.policy.device_min_tokens == 1
    assert b.hooks.resolve("gdn_fla") == "registered"
    legacy = TorchDeviceBackend("cuda:0", gdn_kernel="reference", hc_kernel="torch", cuda_graphs=False, fused_routed=False)
    assert (legacy.gdn_kernel, legacy.hc_kernel, legacy.cuda_graphs, legacy.fused_routed) == ("reference", "torch", False, False)
    # E-H12d: CUDA graph ありの既定は device routing の check（graph）、graph なしの既定は host routing
    # E-H13 (2): 2 段 cache も CUDA graph ありなら check（RAM 段のある層は host の計画）
    assert (b.routing_choice.routing, b.routing_choice.source, b.routing_choice.graphs, b.device_routing) == (
        "device_check", "default", True, "check")
    assert (legacy.routing_choice.routing, legacy.routing_choice.source, legacy.device_routing) == ("host", "default", None)
    two_tier = TorchDeviceBackend("cuda:0", gpu_slots=0)
    assert (two_tier.routing_choice.routing, two_tier.routing_choice.source, two_tier.device_routing) == (
        "device_check", "default", "check")
