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


@pytest.mark.parametrize("target", ["nvidia-32gb-12gb", "apple-32gb"])
def test_real_engine_cli_capacity(target: str) -> None:
    """実entryとmoduleの両方で262Kの理論検査が動く（段c の boundary 式・実測）。

    nvidia-32gb-12gb は既定（投機 4）の容量 PASS・runtime BLOCK。apple-32gb は既定（全常駐 B8）の容量 BLOCK
    （理由は Metal 推奨上限の超過。旧式の snapshot ではない）。長さは黙って縮めない。
    """
    for prefix in ([sys.executable, "-m", "vtrino_engine"], [str(Path(sys.executable).parent / "vtrino")]):
        result = subprocess.run([*prefix, "check", "--target", target, "--json"], capture_output=True, text=True, check=False)
        out = json.loads(result.stdout)
        assert out["settings"]["max_total_tokens"] == 262144 and out["runtime_status"] == "BLOCK"
        if target == "apple-32gb":
            assert out["capacity_status"] == "BLOCK" and result.returncode == 1, result.stdout + result.stderr
            assert "Metal limit is insufficient" in out["capacity_block_reason"]
            assert "iogpu.wired_limit_mb=" in out["capacity_block_reason"]
        else:
            assert out["capacity_status"] == "PASS" and result.returncode == 0, result.stdout + result.stderr
            assert out["capacity_block_reason"] is None


def test_nvidia_capacity_with_default_speculation_counts_reserve_with_the_cache() -> None:
    """既定の投機（block 4）の予備 slot と tap の窓を計上し、予備は cache と同じ置き場（12GB 構成では RAM）。

    262K は段c の boundary 式で容量 PASS（実測）。予備・窓の項目は内訳（stdout）に出る。
    """
    result = subprocess.run([sys.executable, "-m", "vtrino_engine", "check", "--target", "nvidia-32gb-12gb", "--json"],
                            capture_output=True, text=True, check=False)
    out = json.loads(result.stdout)
    assert out["capacity_status"] == "PASS" and result.returncode == 0
    assert "verify_reserve" in result.stdout and "drafter_tap_window" in result.stdout
    assert out["capacity_block_reason"] is None


def test_nvidia_8gb_target_blocks_at_262k_and_passes_at_128k() -> None:
    """nvidia-32gb-8gb（2026-12-04 復活）: 既定の 262K 文脈は VRAM 超過で BLOCK、128K なら理論容量 PASS。"""
    base = [sys.executable, "-m", "vtrino_engine", "check", "--target", "nvidia-32gb-8gb", "--capacity-only", "--json"]
    full = subprocess.run(base, capture_output=True, text=True, check=False)
    assert full.returncode == 1 and json.loads(full.stdout)["capacity_status"] == "BLOCK"
    half = subprocess.run(base + ["--vtrino-max-total-tokens", "131072"], capture_output=True, text=True, check=False)
    assert json.loads(half.stdout)["capacity_status"] == "PASS"


def test_serve_without_toy_is_refused_not_faked() -> None:
    """実重みの読込は未実装。serve は --toy なしで非 0 終了し、成功を装わない（検査は test_cli_serve）。"""
    result = subprocess.run([sys.executable, "-m", "vtrino_engine", "serve"], capture_output=True, text=True, check=False)
    assert result.returncode != 0
    assert "--toy" in result.stderr
