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


def test_probe_profile_reports_each_operation_class(capsys: pytest.CaptureFixture[str]) -> None:
    """`--profile` は処理ごとの時間・呼出し回数・作業領域を出す（主要な処理が全て入る）。計測なしの出力は変わらない。"""
    from vtrino_engine.backends.mlx.probe import main

    assert main(["--layers", "4", "--context", "64", "--chunk", "64", "--decode", "1", "--experts", "12",
                 "--vocab", "4096", "--profile"]) == 0
    out = json.loads(capsys.readouterr().out)
    prof = out["profile"]
    for key in ("routed", "gdn", "qsa_index", "qsa_attention", "ple", "hc", "lm_head", "routing_gate"):
        assert key in prof, key
        assert prof[key]["calls"] >= 1 and prof[key]["seconds"] >= 0.0 and prof[key]["peak_gib"] >= 0.0
    assert prof["lm_head"]["calls"] == 2  # prefill 1 回 + decode 1 回
    assert list(prof) == sorted(prof, key=lambda k: -prof[k]["seconds"])  # 秒の大きい順
