"""H15共通設定のCPU起動リハーサル。Metal/CUDA/実サーバは起動しない。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.dflash2_dist_support import write_distribution_with_drafter
from vtrino_engine.config.hardware import target_hardware
from vtrino_engine.config.memory import compute_plan, target_geometry
from vtrino_engine.dist.io import file_pin
from vtrino_engine.engine import Engine, toy_geometry
from vtrino_engine.errors import BlockError
from vtrino_engine.serve import resolve_distribution_config


def test_config_plan_capacity_engine_receipt(tmp_path: Path) -> None:
    """manifest/config/明示CLIを実解決しcapacityとEngineのreceiptを一致させる。"""
    sha = write_distribution_with_drafter(tmp_path, toy_geometry(), block=8)
    settings_file = tmp_path.parent / (tmp_path.name + "-settings.json")
    settings_file.write_text(json.dumps({"max_total_tokens": 4096, "max_output_tokens": 8, "prefill_chunk_tokens": 96}))
    settings, cfg = resolve_distribution_config(tmp_path, manifest_sha256=sha, backend="reference", device=None,
                                                speculative="auto", settings_path=settings_file,
                                                overrides={"prefill_chunk_tokens": 48})
    plan = cfg.execution_plan
    assert plan is not None and plan.speculative_block == 8 and plan.reserve_slots == 1152
    assert plan.prefill_chunk_tokens == 48
    capacity = compute_plan(settings, target_geometry(), target_hardware("nvidia-32gb-12gb"), execution=plan)
    assert next(i.bytes for i in capacity.items if i.name == "verify_reserve") == 1152 * 2764812
    eng = Engine.from_distribution(tmp_path, manifest_sha256=sha, config=cfg)
    assert eng.execution_plan == plan
    assert eng.routing_receipt["execution"] == plan.document()
    assert eng.routing_receipt["execution"]["d1_identity"]["sha256"] == file_pin(tmp_path / "prouter/D1/model.safetensors")["sha256"]
    assert eng.dynamic.policy == plan.policy
    with pytest.raises(BlockError, match="policy/budget"):
        resolve_distribution_config(tmp_path, manifest_sha256=sha, backend="reference", device=None,
                                    speculative=None, overrides={"p2t_token_cap": 16})
    settings_file.write_text(json.dumps({"speculative_block": 0}))
    _, off_cfg = resolve_distribution_config(tmp_path, manifest_sha256=sha, backend="reference", device=None,
                                              speculative="auto", speculative_explicit=False, settings_path=settings_file)
    assert off_cfg.speculative is None and off_cfg.reserve_slots == 144
    _, auto_cfg = resolve_distribution_config(tmp_path, manifest_sha256=sha, backend="reference", device=None,
                                               speculative="auto", speculative_explicit=True, settings_path=settings_file)
    assert auto_cfg.execution_plan is not None and auto_cfg.execution_plan.speculative_block == 8
    manifest_path = tmp_path / "vtrino-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.pop("routing_policy")
    manifest["schema_version"] = 1
    manifest_path.write_text(json.dumps(manifest))
    legacy_sha = file_pin(manifest_path)["sha256"]
    with pytest.raises(BlockError, match="legacy"):
        resolve_distribution_config(tmp_path, manifest_sha256=legacy_sha, backend="reference", device=None, speculative=None)
    _, legacy_cfg = resolve_distribution_config(tmp_path, manifest_sha256=legacy_sha, backend="reference", device=None,
                                                 speculative=None, overrides={"allow_legacy_policy": True})
    assert legacy_cfg.dynamic_policy.threshold == .005 and legacy_cfg.dynamic_policy.token_cap == 16



def test_policy_experiment_allows_only_explicit_policy_override(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """E-H18（実験、既定 off）: 配布と違う閾値は --p2t-policy-experiment を明示した時だけ通り、Engine・結果に実際の値が出る。

    明示なしは従来どおり BLOCK。policy が同じなのに実験の印を付けるのも BLOCK（黙って実験扱いにしない）。budget の違いは常に BLOCK。
    """
    sha = write_distribution_with_drafter(tmp_path, toy_geometry(), block=8)
    over = {"p2t_threshold": .03}
    with pytest.raises(BlockError, match="policy/budget"):
        resolve_distribution_config(tmp_path, manifest_sha256=sha, backend="reference", device=None, speculative=None, overrides=over)
    _, cfg = resolve_distribution_config(tmp_path, manifest_sha256=sha, backend="reference", device=None, speculative=None,
                                         overrides=over, policy_experiment=True)
    assert cfg.policy_experiment is True and cfg.dynamic_policy.threshold == .03 and cfg.dynamic_policy.token_cap == 96
    assert "EXPERIMENT routing policy" in capsys.readouterr().err
    eng = Engine.from_distribution(tmp_path, manifest_sha256=sha, config=cfg)
    assert eng.dynamic.policy.threshold == .03
    assert eng.dynamic.document()["policy"] == {"threshold": .03, "token_cap": 96, "layer_cap": 2, "prefill_cap": 8}
    with pytest.raises(BlockError, match="needs a policy that differs"):
        resolve_distribution_config(tmp_path, manifest_sha256=sha, backend="reference", device=None, speculative=None,
                                    policy_experiment=True)
    with pytest.raises(BlockError, match="policy/budget"):
        resolve_distribution_config(tmp_path, manifest_sha256=sha, backend="reference", device=None, speculative=None,
                                    overrides={**over, "p2t_budget_slots": 4000}, policy_experiment=True)
    from dataclasses import replace as _replace
    with pytest.raises(BlockError, match="distribution policy/budget"):
        Engine.from_distribution(tmp_path, manifest_sha256=sha, config=_replace(cfg, policy_experiment=False, execution_plan=None))


def test_mlx_entrance_uses_capabilities_not_blanket_block(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """実MLXをimportせず、解決済みB8/dynamicが能力検査へ到達する正例を通す。"""
    from vtrino_engine import serve
    from vtrino_engine.backends.reference.ops import ReferenceBackend

    sha = write_distribution_with_drafter(tmp_path, toy_geometry(), block=8)
    reached: dict[str, Any] = {}
    monkeypatch.setattr(serve, "_mlx_backend", lambda **_kw: ReferenceBackend())  # serve は dynamic_block・fp8_kernel 等を渡す

    def gate(root: Path, **kwargs: Any) -> Any:
        reached.update(kwargs)
        raise BlockError("CAPACITY_SENTINEL")

    monkeypatch.setattr(serve, "mlx_capacity_gate", gate)
    assert serve.run_distribution_server(root=str(tmp_path), manifest_sha256=sha, backend="mlx", speculative="auto",
                                         host="127.0.0.1", port=9999, max_queue=1, request_timeout=1) == 2
    assert reached["execution"].policy.token_cap == 96
    assert reached["execution"].speculative_block == 8
    assert reached["settings"].dynamic_policy == reached["execution"].policy
    config = tmp_path.parent / (tmp_path.name + "-mlx-settings.json")
    config.write_text(json.dumps({"pool_resident_all": False}))
    with pytest.raises(BlockError, match="partial.*not wired"):
        resolve_distribution_config(tmp_path, manifest_sha256=sha, backend="mlx", device=None,
                                    speculative="auto", settings_path=config)


def test_cli_passes_policy_experiment_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    """`vtrino serve --p2t-policy-experiment` が serve に渡る（既定 False）。"""
    from vtrino_engine import cli, serve

    got: dict[str, Any] = {}

    def fake_run(**kwargs: Any) -> int:
        got.update(kwargs)
        return 0

    monkeypatch.setattr(serve, "run_distribution_server", fake_run)
    base = ["serve", "--root", "/nonexistent", "--manifest-sha256", "0" * 64, "--backend", "reference"]
    assert cli.main([*base, "--p2t-threshold", ".03", "--p2t-policy-experiment"]) == 0
    assert got["policy_experiment"] is True and got["settings_overrides"]["p2t_threshold"] == .03
    assert cli.main(base) == 0 and got["policy_experiment"] is False
