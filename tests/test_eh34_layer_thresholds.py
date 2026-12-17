"""E-H34: 層別 P2T 閾値（平均読込み 14 個/tok プリセット `LAYER_THRESHOLDS_14`）の検査・全経路一致テスト。"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from tests.dflash2_dist_support import write_distribution_with_drafter
from vtrino_engine import cli
from vtrino_engine.backends.mlx.dynamic_route import block_route as mlx_block_route
from vtrino_engine.backends.reference.dynamic_block_route import block_route as ref_block_route
from vtrino_engine.backends.torch_device.device_dynamic import DeviceDynamicRouting
from vtrino_engine.config import VtrinoSettings
from vtrino_engine.config.resolved import policy_from_document
from vtrino_engine.engine import Engine, toy_geometry
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.dynamic import DynamicResident
from vtrino_engine.routed.dynamic_runtime import DynamicRouting
from vtrino_engine.routed.dynamic_types import (
    FAST_MODE_LAYER_CAP,
    FAST_MODE_THRESHOLD,
    FAST_MODE_TOKEN_CAP,
    LAYER_THRESHOLDS_14,
    LAYER_THRESHOLDS_FAST,
    LAYERS_COUNT,
    DynamicPolicy,
    parse_layer_thresholds,
)
from vtrino_engine.serve import resolve_distribution_config


def test_layer_thresholds_14_and_parser() -> None:
    """プリセット '14'・カンマ区切り・無効入力の検査。"""
    assert len(LAYER_THRESHOLDS_14) == LAYERS_COUNT
    assert parse_layer_thresholds("14") == LAYER_THRESHOLDS_14
    assert parse_layer_thresholds("off") is None
    assert parse_layer_thresholds("uniform") is None
    assert parse_layer_thresholds(None) is None
    csv_val = ",".join(str(v) for v in LAYER_THRESHOLDS_14)
    assert parse_layer_thresholds(csv_val) == LAYER_THRESHOLDS_14
    # 低保持率の QSA 層は下がり、高保持率層は上がっている
    assert LAYER_THRESHOLDS_14[3] == 0.005
    assert LAYER_THRESHOLDS_14[15] == 0.0075
    assert LAYER_THRESHOLDS_14[0] == 0.03

    for bad in ("unknown", "0.01,0.02", [0.01] * 47, [1.5] * 48, [-0.01] * 48, [float("nan")] * 48, [True] * 48):
        with pytest.raises(BlockError):
            parse_layer_thresholds(bad)


def test_policy_document_roundtrip_and_settings() -> None:
    """`policy_from_document` は従来の 5 項目（一律）と `layer_thresholds` 付き 6 項目（既定）の両方を受理する。"""
    base = DynamicPolicy()
    assert base.layer_thresholds == LAYER_THRESHOLDS_14
    uniform = DynamicPolicy(layer_thresholds=None)
    assert policy_from_document({"threshold": 0.015, "token_cap": 96, "layer_cap": 2, "prefill_cap": 8, "selection": "refill"}) == uniform
    p14 = DynamicPolicy(layer_thresholds=LAYER_THRESHOLDS_14)
    doc = asdict(p14)
    doc["layer_thresholds"] = list(LAYER_THRESHOLDS_14)
    assert policy_from_document(doc) == p14 == base
    assert p14.threshold_for(0) == 0.03
    assert p14.threshold_for(3) == 0.005
    assert p14.for_layer(15).threshold == 0.0075
    assert p14.for_layer(15).layer_thresholds is None

    assert VtrinoSettings().dynamic_policy == p14
    assert VtrinoSettings(p2t_layer_thresholds="14").dynamic_policy == p14  # type: ignore[arg-type]
    assert VtrinoSettings(p2t_layer_thresholds="off").dynamic_policy == uniform  # type: ignore[arg-type]


def test_per_layer_threshold_parity_across_ref_device_mlx() -> None:
    """Reference / Device (torch) / MLX (numpy) の 3 経路が層別閾値で 100% 一致し、層ごとの判定差が効く。"""
    policy = DynamicPolicy(threshold=0.015, token_cap=96, layer_cap=2, prefill_cap=8,
                           selection="refill", layer_thresholds=LAYER_THRESHOLDS_14)
    # 512 expert のうち、常駐は ID 0..99。ID 100（非駐在）の確率が約 0.012 になる logit を作る:
    # L00 (thr=0.030) では読まず、L03 (thr=0.005) と L15 (thr=0.0075) では読む。
    raw = torch.zeros((2, 512), dtype=torch.float32)
    raw[:, 0:9] = 4.0      # 9 個の常駐が大きい確率を占める
    raw[:, 100] = 2.5      # prob(100) ≈ 0.0121（>0.0075 かつ <0.015 かつ <0.030）
    probs = torch.softmax(raw, dim=-1)
    p100 = float(probs[0, 100].item())
    assert 0.008 < p100 < 0.014, f"unexpected prob(100)={p100}"

    initial = [(layer, e) for layer in range(LAYERS_COUNT) for e in range(100)]
    res_ref = DynamicResident(5500, LAYERS_COUNT, 512, loader=lambda layer, e: (layer, e), expert_bytes=1, reserve_slots=288)
    res_ref.fill(initial)
    rt_ref = DynamicRouting(res_ref, policy, route_fn=lambda *a, **k: None, expert_bytes=1, block_route_fn=ref_block_route)

    res_dev = DynamicResident(5500, LAYERS_COUNT, 512, loader=lambda layer, e: (layer, e), expert_bytes=1, reserve_slots=288)
    res_dev.fill(initial)
    rt_dev = DeviceDynamicRouting(res_dev, policy, device=torch.device("cpu"), expert_bytes=1, miss_mode="check")

    res_mlx = DynamicResident(5500, LAYERS_COUNT, 512, loader=lambda layer, e: (layer, e), expert_bytes=1, reserve_slots=288)
    res_mlx.fill(initial)
    rt_mlx = DynamicRouting(res_mlx, policy, route_fn=lambda *a, **k: None, expert_bytes=1, block_route_fn=mlx_block_route)

    for rt in (rt_ref, rt_dev, rt_mlx):
        rt.begin_block(2, semantics="union")

    raw_np = raw.numpy()
    for layer in range(LAYERS_COUNT):
        out_ref = rt_ref.route_block_layer(layer, raw)
        out_dev = rt_dev.route_block_layer(layer, raw)
        out_mlx = rt_mlx.route_block_layer(layer, raw_np)
        # 閾値に応じた期待動作: L00 (0.030) -> 読まない、L03 (0.005) / L15 (0.0075) -> ID 100 を読む
        if layer == 0:
            assert out_ref.loads == ()
        elif layer in (3, 15):
            assert out_ref.loads == (100,)
        assert out_ref.loads == out_mlx.loads
        assert tuple(int(e) for e in torch.nonzero(out_dev.loads).flatten().tolist()) == out_ref.loads
        assert torch.equal(out_dev.ids, out_ref.ids)
        assert np.array_equal(out_mlx.ids, out_ref.ids.numpy())

    assert rt_ref.commit_block(2) == rt_dev.commit_block(2) == rt_mlx.commit_block(2)
    assert rt_ref.document()["policy"]["layer_thresholds"] == list(LAYER_THRESHOLDS_14)


def test_cli_and_serve_wire_layer_thresholds_14(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """層別閾値 '14' が既定配布と一致し、`off` への実験上書きも CLI・serve・Engine まで正しく伝播する。"""
    from vtrino_engine import serve

    got: dict[str, Any] = {}

    def fake_run(**kwargs: Any) -> int:
        got.update(kwargs)
        return 0

    monkeypatch.setattr(serve, "run_distribution_server", fake_run)
    base = ["serve", "--root", "/nonexistent", "--manifest-sha256", "0" * 64, "--backend", "reference"]
    assert cli.main([*base, "--p2t-layer-thresholds", "14"]) == 0
    assert got["policy_experiment"] is False
    assert got["settings_overrides"]["p2t_layer_thresholds"] == "14"

    sha = write_distribution_with_drafter(tmp_path, toy_geometry(), block=4)
    _, cfg = resolve_distribution_config(tmp_path, manifest_sha256=sha, backend="reference", device=None,
                                         speculative=None)
    assert cfg.dynamic_policy.layer_thresholds == LAYER_THRESHOLDS_14
    eng = Engine.from_distribution(tmp_path, manifest_sha256=sha, config=cfg)
    assert eng.dynamic is not None
    assert eng.dynamic.policy.layer_thresholds == LAYER_THRESHOLDS_14
    assert eng.dynamic.document()["policy"]["layer_thresholds"] == list(LAYER_THRESHOLDS_14)

    _, cfg_off = resolve_distribution_config(tmp_path, manifest_sha256=sha, backend="reference", device=None,
                                             speculative=None, overrides={"p2t_layer_thresholds": "off"},
                                             policy_experiment=True)
    assert cfg_off.dynamic_policy.layer_thresholds is None


def test_fast_preset_and_resolve_fast_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """`fast` プリセットと `--fast` 解決が 5x 層別閾値・上限を適用し、明示上書き・通常時 BLOCK 契約を保つ。"""
    from vtrino_engine import serve

    assert len(LAYER_THRESHOLDS_FAST) == LAYERS_COUNT
    assert parse_layer_thresholds("fast") == LAYER_THRESHOLDS_FAST
    for base_v, fast_v in zip(LAYER_THRESHOLDS_14, LAYER_THRESHOLDS_FAST, strict=True):
        assert fast_v == pytest.approx(base_v * 5.0)
        assert 0.0 < fast_v <= 1.0

    sha = write_distribution_with_drafter(tmp_path, toy_geometry(), block=4)

    # Without fast_mode or policy_experiment, using 'fast' preset is still blocked
    with pytest.raises(BlockError, match="differs from the distribution"):
        resolve_distribution_config(
            tmp_path, manifest_sha256=sha, backend="reference", device=None,
            speculative=None, overrides={"p2t_layer_thresholds": "fast"},
        )

    # With fast_mode=True, applies 5x preset + caps and logs clearly to stderr
    _, cfg_fast = resolve_distribution_config(
        tmp_path, manifest_sha256=sha, backend="reference", device=None,
        speculative=None, fast_mode=True,
    )
    assert cfg_fast.dynamic_policy.threshold == FAST_MODE_THRESHOLD
    assert cfg_fast.dynamic_policy.layer_thresholds == LAYER_THRESHOLDS_FAST
    assert cfg_fast.dynamic_policy.layer_cap == FAST_MODE_LAYER_CAP
    assert cfg_fast.dynamic_policy.token_cap == FAST_MODE_TOKEN_CAP
    assert cfg_fast.policy_experiment is True
    assert "fast mode enabled" in capsys.readouterr().err

    # Explicit overrides take precedence over fast defaults (including uniform threshold override)
    _, cfg_custom = resolve_distribution_config(
        tmp_path, manifest_sha256=sha, backend="reference", device=None,
        speculative=None, overrides={"p2t_token_cap": 32}, fast_mode=True,
    )
    assert cfg_custom.dynamic_policy.layer_thresholds == LAYER_THRESHOLDS_FAST
    assert cfg_custom.dynamic_policy.token_cap == 32
    assert cfg_custom.dynamic_policy.layer_cap == FAST_MODE_LAYER_CAP

    _, cfg_uniform = resolve_distribution_config(
        tmp_path, manifest_sha256=sha, backend="reference", device=None,
        speculative=None, overrides={"p2pr_threshold": 0.05}, fast_mode=True,
    )
    assert cfg_uniform.dynamic_policy.threshold == 0.05
    assert cfg_uniform.dynamic_policy.layer_thresholds is None
    assert cfg_uniform.dynamic_policy.token_cap == FAST_MODE_TOKEN_CAP

    # `vtrino serve --fast` forwards fast_mode=True; `--fast --toy` is rejected
    got: dict[str, Any] = {}

    def fake_run(**kwargs: Any) -> int:
        got.update(kwargs)
        return 0

    monkeypatch.setattr(serve, "run_distribution_server", fake_run)
    assert cli.main([
        "serve", "--root", str(tmp_path), "--manifest-sha256", sha, "--backend", "reference", "--fast",
    ]) == 0
    assert got["fast_mode"] is True

    # On MLX, `--fast` disables default `expert_prefetch` (94%+ hit layers), while explicit `--expert-prefetch` still wins
    got.clear()
    assert cli.main([
        "serve", "--root", str(tmp_path), "--manifest-sha256", sha, "--backend", "mlx", "--fast",
    ]) == 0
    assert got["fast_mode"] is True
    assert got["expert_prefetch"] is False

    got.clear()
    assert cli.main([
        "serve", "--root", str(tmp_path), "--manifest-sha256", sha, "--backend", "mlx", "--fast", "--expert-prefetch",
    ]) == 0
    assert got["fast_mode"] is True
    assert got["expert_prefetch"] is True

    assert cli.main(["serve", "--toy", "--backend", "reference", "--fast"]) == 2
    assert "--fast cannot be combined with --toy" in capsys.readouterr().err
