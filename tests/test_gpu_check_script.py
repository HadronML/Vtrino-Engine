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
