"""GPU 確認 script（scripts/gpu_check_ea.py）の段が CPU device で例外なく最後まで走ること（レンタル前のリハーサル）。

2026-11-17 の CPU リハーサルで `w4a16`（RoutedExperts 無しで BLOCK）と `slot_compare`（toy の hidden と 2560 の不一致）が落ちた回帰。
CPU の値は GPU の結果ではない（時間・帯域は GPU でだけ数値として使う）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.mark.parametrize("stage", ["env", "w4a16", "wait", "vram", "slot_compare"])
def test_stage_runs_on_cpu(stage: str, capsys: pytest.CaptureFixture[str]) -> None:
    import gpu_check_ea

    assert gpu_check_ea.main([stage, "cpu"]) in (0, None)
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    assert lines and lines[-1]["stage"] == stage
    if stage == "w4a16":
        assert set(lines[-1]["seconds"]) == {"1", "4", "16", "64", "256"} or set(lines[-1]["seconds"]) == {1, 4, 16, 64, 256}
        assert lines[-1]["expert_bytes"] == 2_764_812
    if stage == "slot_compare":
        assert set(lines[-1]["counters"]) == {"slot", "host"}
        assert lines[-1]["counters"]["slot"]["device_slot_reads"] > 0
        assert lines[-1]["counters"]["host"]["host_staged_reads"] > 0


def test_toy_root_separates_explicit_budgets_and_reuses_the_pinned_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """480 の比較用配布を既定5,500と分離し、再読込み時は成功済み配布を作り直さない。"""
    import gpu_check_ea

    from vtrino_engine import engine
    from vtrino_engine.backends.base import Geometry
    from vtrino_engine.dist.preflight import preflight

    monkeypatch.setattr(engine, "toy_geometry", Geometry.toy)
    monkeypatch.setattr(gpu_check_ea, "_TOY_ROOT", tmp_path / "toy")
    default_root, default_sha = gpu_check_ea._toy_root()
    root, sha = gpu_check_ea._toy_root(budget=480)
    assert root != default_root
    assert preflight(default_root, manifest_sha256=default_sha).manifest["budget"] == 5500
    assert preflight(root, manifest_sha256=sha).manifest["budget"] == 480
    from tests import test_reference_loader

    def no_rebuild(*args: object, **kwargs: object) -> None:
        pytest.fail("成功済みの配布を再生成した")

    monkeypatch.setattr(test_reference_loader, "_write_distribution", no_rebuild)
    assert gpu_check_ea._toy_root(budget=480) == (root, sha)


def test_toy_root_rejects_a_pinned_tree_with_a_different_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """外部SHAが合っても、別budgetの固定配布を480用として黙って使わない。"""
    import gpu_check_ea

    from vtrino_engine import engine
    from vtrino_engine.backends.base import Geometry
    from vtrino_engine.dist.io import file_pin
    from vtrino_engine.errors import BlockError

    monkeypatch.setattr(engine, "toy_geometry", Geometry.toy)
    monkeypatch.setattr(gpu_check_ea, "_TOY_ROOT", tmp_path / "toy")
    root, _ = gpu_check_ea._toy_root(budget=480)
    path = root / "vtrino-manifest.json"
    doc = json.loads(path.read_text())
    doc["budget"] = 5500
    path.write_text(json.dumps(doc))
    root.with_name(root.name + ".sha256").write_text(file_pin(path)["sha256"] + "\n")
    with pytest.raises(BlockError, match="budget"):
        gpu_check_ea._toy_root(budget=480)
