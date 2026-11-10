"""配布名・CLIとbackend非依存のimport境界を別processで検査する。"""
from __future__ import annotations

import json
import subprocess
import sys
from importlib.metadata import distribution
from pathlib import Path

import pytest


def test_package_metadata_has_only_engine_entrypoints() -> None:
    """旧general pluginを登録せずCUDA/MLX/dev extraを提供する。"""
    package = distribution("vtrino-engine")
    assert set(package.metadata.get_all("Provides-Extra") or []) == {"cuda", "mlx", "dev"}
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
    if not entry.name.startswith(('vtrino_engine.backends.cuda', 'vtrino_engine.backends.reference')):
        importlib.import_module(entry.name)
assert not {'torch', 'mlx', 'vllm'} & sys.modules.keys()
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("target", ["nvidia-32gb-8gb", "apple-32gb"])
def test_real_engine_cli_capacity(target: str) -> None:
    """実entryとmoduleの両方で262Kの理論検査が動き、runtimeはBLOCKする。"""
    for prefix in ([sys.executable, "-m", "vtrino_engine"], [str(Path(sys.executable).parent / "vtrino")]):
        result = subprocess.run([*prefix, "check", "--target", target, "--json"], capture_output=True, text=True, check=False)
        assert result.returncode == 0, result.stdout + result.stderr
        out = json.loads(result.stdout)
        assert out["settings"]["max_total_tokens"] == 262144
        assert out["capacity_status"] == "PASS" and out["runtime_status"] == "BLOCK"


def test_serve_is_not_a_stub_success() -> None:
    """後段のサーバを実装済みと誤認させず、未対応コマンドを拒否する。"""
    result = subprocess.run([sys.executable, "-m", "vtrino_engine", "serve"], capture_output=True, text=True, check=False)
    assert result.returncode != 0
