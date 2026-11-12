"""MLX の作業領域 probe（方針 A'）の CLI が実寸法の hidden で動き、JSON の必須項目を出すこと。"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("mlx.core")


def test_probe_geometry_keeps_real_hidden_and_rejects_bad_layers() -> None:
    from vtrino_engine.backends.base import Geometry
    from vtrino_engine.backends.mlx.probe import probe_geometry

    g = probe_geometry(4, 32, 4096)
    assert (g.hidden, g.layers, g.experts, g.vocab) == (Geometry().hidden, 4, 32, 4096)
    with pytest.raises(ValueError):
        probe_geometry(3, 32, 4096)
    with pytest.raises(ValueError):
        probe_geometry(4, 4, 4096)


def test_probe_cli_reports_workspace(capsys: pytest.CaptureFixture[str]) -> None:
    from vtrino_engine.backends.mlx.probe import main

    assert main(["--layers", "4", "--context", "64", "--chunk", "64", "--decode", "1", "--experts", "12", "--vocab", "4096"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["geometry"]["hidden"] == 2560 and out["prefill_chunk_workspace_peak_gib"] > 0
    assert out["decode_workspace_peak_gib"] is not None
