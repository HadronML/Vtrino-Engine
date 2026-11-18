"""配布名・CLIとbackend非依存のimport境界を別processで検査する。"""
from __future__ import annotations

import json
import subprocess
import sys
from importlib.metadata import distribution
from pathlib import Path

import pytest


def test_package_metadata_has_only_engine_entrypoints() -> None:
    """旧general pluginを登録せずCUDA/MLX/CPU（numba）/dev extraを提供する。"""
    package = distribution("vtrino-engine")
    assert set(package.metadata.get_all("Provides-Extra") or []) == {"cuda", "mlx", "cpu", "dev"}
    assert any(e.group == "console_scripts" and e.name == "vtrino" for e in package.entry_points)
    assert not any(e.group.startswith("vllm.") for e in package.entry_points)


def test_all_core_modules_import_without_tensor_runtime() -> None:
    """計算backendを拒否する新processで全coreをimportし、副作用も検査する。"""
    code = """
import importlib, importlib.abc, pkgutil, sys
class RejectTensor(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'mlx', 'vllm'}:
            raise AssertionError('coreが計算backendをimport: ' + fullname)
sys.meta_path.insert(0, RejectTensor())
import vtrino_engine
for entry in pkgutil.walk_packages(vtrino_engine.__path__, 'vtrino_engine.'):
    if not entry.name.startswith(('vtrino_engine.backends.cuda', 'vtrino_engine.backends.reference', 'vtrino_engine.backends.torch_device', 'vtrino_engine.backends.mlx')):
        importlib.import_module(entry.name)
assert not {'torch', 'mlx', 'vllm'} & sys.modules.keys()
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("target", ["nvidia-32gb-8gb", "apple-32gb"])
def test_real_engine_cli_capacity(target: str) -> None:
    """実entryとmoduleの両方で262Kの理論検査が動き、runtimeはBLOCKする（既定の投機 block 8 の予備 slot・tap 窓を含む）。"""
    for prefix in ([sys.executable, "-m", "vtrino_engine"], [str(Path(sys.executable).parent / "vtrino")]):
        result = subprocess.run([*prefix, "check", "--target", target, "--json"], capture_output=True, text=True, check=False)
        out = json.loads(result.stdout)
        assert out["settings"]["max_total_tokens"] == 262144 and out["runtime_status"] == "BLOCK"
        if target == "apple-32gb":
            # 5,500 slot の動的 cache（全部動的・LRU）は Metal の推奨上限（24.96GiB）に収まる（余裕 約 1.46GiB、2026-11-16 の決定）。
            # 旧（6,300 の全部常駐）は超過して sysctl の値を示した。その BLOCK 経路は test_mlx_pool_residency で別途検査する。
            assert result.returncode == 0, result.stdout + result.stderr
            assert out["capacity_status"] == "PASS"
        else:
            assert result.returncode == 0, result.stdout + result.stderr
            assert out["capacity_status"] == "PASS"


def test_nvidia_capacity_with_default_speculation_counts_reserve_with_the_cache() -> None:
    """既定の投機（block 8）の予備 slot と tap の窓を計上し、予備は cache と同じ置き場（8GB 構成では RAM）で容量 PASS。"""
    result = subprocess.run([sys.executable, "-m", "vtrino_engine", "check", "--target", "nvidia-32gb-8gb", "--json"],
                            capture_output=True, text=True, check=False)
    out = json.loads(result.stdout)
    assert out["capacity_status"] == "PASS"
    assert "verify_reserve" in result.stdout and "drafter_tap_window" in result.stdout


def test_serve_without_toy_is_refused_not_faked() -> None:
    """実重みの読込は未実装。serve は --toy なしで非 0 終了し、成功を装わない（検査は test_cli_serve）。"""
    result = subprocess.run([sys.executable, "-m", "vtrino_engine", "serve"], capture_output=True, text=True, check=False)
    assert result.returncode != 0
    assert "--toy" in result.stderr
