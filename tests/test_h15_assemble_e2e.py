"""E-H15-4 段 4: 組立て driver と drafter 再梱包の end-to-end（CPU・toy）。

経路: toy の vLLM 形式 drafter artifact → repack_drafter（Engine 形式の 2 file）→ toy の材料＋drafter の plan
→ dist.build → dist.verify → dist.preflight → report。実重み・GPU・HF は使わない。
toy の plan は origin=toy（production の固定 revision・budget 5,500 の検査は test_h15_assembly.py で別に見る）。
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from test_dist import materials
from test_h15_drafter_repack import TOY_GEOMETRY, _toy_weights, write_vllm_artifact

from vtrino_engine.dist import build, verify
from vtrino_engine.dist.io import file_pin, json_bytes, read_json
from vtrino_engine.dist.preflight import preflight
from vtrino_engine.errors import BlockError

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "scripts"


def _drafter_material(tmp_path: Path, *, weights: dict[str, torch.Tensor] | None = None,
                      globals_: dict[str, float] | None = None) -> Path:
    """toy の drafter 材料（再梱包の出力: config.json と model.safetensors）を作る。"""
    from vtrino_engine.dist.drafter_repack import repack_drafter

    if weights is None or globals_ is None:
        weights, globals_ = _toy_weights(seed=11)
    src = write_vllm_artifact(tmp_path / "drafter-artifact", weights)
    out = tmp_path / "drafter-repacked"
    repack_drafter(src, out, hidden=TOY_GEOMETRY["hidden"], globals_in=globals_)
    return out


def _plan_with_drafter(tmp_path: Path, drafter_root: Path, *, block: int = 4) -> tuple[Path, str]:
    """toy の材料（materials）に drafter の材料を足し、外部 SHA 付きの plan を作る。"""
    plan_path, _ = materials(tmp_path / "inputs")
    plan = read_json(plan_path)
    files = {p.name: file_pin(p) for p in sorted(drafter_root.iterdir()) if p.is_file()}
    plan["materials"]["drafter"] = {"root": str(drafter_root), "repo_id": "toy/drafter", "revision": "c" * 40,
                                    "files": {"config.json": file_pin(drafter_root / "config.json"),
                                              "model.safetensors": file_pin(drafter_root / "model.safetensors")}}
    assert set(files) == {"config.json", "model.safetensors"}
    plan["drafter"] = {"repo_id": "toy/drafter", "revision": "c" * 40, "default_block": block, "supported_blocks": [4, 8]}
    plan_path.write_bytes(json_bytes(plan))
    return plan_path, file_pin(plan_path)["sha256"]


def test_repacked_drafter_is_built_into_the_distribution_and_verified(tmp_path: Path) -> None:
    """再梱包した drafter が build の配布に入り、verify と preflight を通る。"""
    drafter = _drafter_material(tmp_path)
    plan, digest = _plan_with_drafter(tmp_path, drafter)
    out = tmp_path / "dist"
    build(plan, expected_sha256=digest, output=out, buffer_bytes=7)
    manifest_sha = file_pin(out / "vtrino-manifest.json")["sha256"]
    assert verify(out, manifest_sha256=manifest_sha)["origin"] == "toy"
    assert preflight(out, manifest_sha256=manifest_sha).manifest["drafter"]["default_block"] == 4
    assert (out / "drafter" / "model.safetensors").exists()


def test_drafter_bytes_in_the_distribution_are_the_repacked_bytes(tmp_path: Path) -> None:
    """配布の drafter の 2 file は、再梱包の出力とバイト一致する（build が値を変えない）。"""
    drafter = _drafter_material(tmp_path)
    plan, digest = _plan_with_drafter(tmp_path, drafter)
    out = tmp_path / "dist"
    build(plan, expected_sha256=digest, output=out, buffer_bytes=7)
    for name in ("config.json", "model.safetensors"):
        assert (out / "drafter" / name).read_bytes() == (drafter / name).read_bytes(), name


def test_tampered_repacked_drafter_is_blocked_by_build(tmp_path: Path) -> None:
    """再梱包の出力（drafter の材料）の pin と実 file が違えば build は BLOCK（黙って通さない）。"""
    drafter = _drafter_material(tmp_path)
    plan, digest = _plan_with_drafter(tmp_path, drafter)
    (drafter / "config.json").write_bytes((drafter / "config.json").read_bytes() + b" ")
    with pytest.raises(BlockError):
        build(plan, expected_sha256=digest, output=tmp_path / "dist")


def test_verify_blocks_a_drafter_file_changed_after_build(tmp_path: Path) -> None:
    """配布の drafter の file を書き換えると、verify（外部 manifest SHA）が BLOCK する。"""
    drafter = _drafter_material(tmp_path)
    plan, digest = _plan_with_drafter(tmp_path, drafter)
    out = tmp_path / "dist"
    build(plan, expected_sha256=digest, output=out, buffer_bytes=7)
    manifest_sha = file_pin(out / "vtrino-manifest.json")["sha256"]
    target = out / "drafter" / "model.safetensors"
    target.write_bytes(target.read_bytes()[:-1] + bytes([target.read_bytes()[-1] ^ 1]))
    with pytest.raises(BlockError):
        verify(out, manifest_sha256=manifest_sha)


def test_plan_stage_refuses_a_wrong_origin_and_budget(tmp_path: Path) -> None:
    """組立て plan の段は production の budget 5,500 だけを受ける（toy・他の budget は BLOCK）。"""
    from vtrino_engine.dist.assembly import build_assembly_plan

    with pytest.raises(BlockError):
        build_assembly_plan(origin="toy", budget=5500, materials={}, drafter=None, dense_fp8_components=[])
    with pytest.raises(BlockError):
        build_assembly_plan(origin="production", budget=6300, materials={}, drafter=None, dense_fp8_components=[])


def _run(script: str, *args: str) -> tuple[int, dict[str, Any]]:
    """scripts の CLI を別プロセスで実行し、1 行の JSON を返す（rc と出力）。"""
    proc = subprocess.run([sys.executable, str(SCRIPTS / script), *args], text=True, capture_output=True, check=False)
    line = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "{}"
    return proc.returncode, json.loads(line)


def test_repack_cli_writes_the_two_files_and_reports_one_json_line(tmp_path: Path) -> None:
    """再梱包 CLI: 2 file を書き、1 行の JSON（status REPACKED）を出す。"""
    weights, globals_ = _toy_weights(seed=5)
    src = write_vllm_artifact(tmp_path / "artifact", weights)
    gpath = tmp_path / "globals.json"
    gpath.write_text(json.dumps(globals_))
    out = tmp_path / "out"
    rc, doc = _run("drafter_repack.py", "--artifact", str(src), "--out", str(out),
                   "--hidden", str(TOY_GEOMETRY["hidden"]), "--globals", str(gpath))
    assert rc == 0 and doc["status"] == "REPACKED"
    assert (out / "config.json").exists() and (out / "model.safetensors").exists()


def test_repack_cli_blocks_with_rc2_on_missing_global(tmp_path: Path) -> None:
    """再梱包 CLI: global が欠ければ rc 2 と BLOCK（推測で埋めない）。"""
    weights, globals_ = _toy_weights(seed=5)
    src = write_vllm_artifact(tmp_path / "artifact", weights)
    gpath = tmp_path / "globals.json"
    gpath.write_text(json.dumps({k: v for k, v in globals_.items() if k != "fc.weight"}))
    rc, doc = _run("drafter_repack.py", "--artifact", str(src), "--out", str(tmp_path / "out"),
                   "--hidden", str(TOY_GEOMETRY["hidden"]), "--globals", str(gpath))
    assert rc == 2 and doc["status"] == "BLOCK" and "global" in doc["error"]


def test_assemble_stages_run_in_order_and_each_is_resumable(tmp_path: Path) -> None:
    """組立て driver: build → verify → preflight → report を個別に実行し、2 回目の build は完了 file を再利用する。"""
    drafter = _drafter_material(tmp_path)
    plan, digest = _plan_with_drafter(tmp_path, drafter)
    out = tmp_path / "dist"
    rc, doc = _run("assemble_final.py", "--stage", "build", "--plan", str(plan), "--plan-sha256", digest, "--output", str(out))
    assert rc == 0 and doc["status"] == "toy-verified"
    manifest_sha = file_pin(out / "vtrino-manifest.json")["sha256"]
    before = {p: p.stat().st_mtime_ns for p in out.rglob("*") if p.is_file()}
    rc2, doc2 = _run("assemble_final.py", "--stage", "build", "--plan", str(plan), "--plan-sha256", digest, "--output", str(out))
    assert rc2 == 0 and doc2["status"] == "toy-verified"
    assert before == {p: p.stat().st_mtime_ns for p in before}
    rc3, doc3 = _run("assemble_final.py", "--stage", "verify", "--output", str(out), "--manifest-sha256", manifest_sha)
    assert rc3 == 0 and doc3["status"] == "VERIFIED"
    rc4, _ = _run("assemble_final.py", "--stage", "preflight", "--output", str(out), "--manifest-sha256", manifest_sha)
    assert rc4 == 0
    report = tmp_path / "report.json"
    rc5, doc5 = _run("assemble_final.py", "--stage", "report", "--output", str(out), "--manifest-sha256", manifest_sha,
                     "--report", str(report))
    assert rc5 == 0 and doc5["status"] == "REPORTED"
    body = read_json(report)
    assert body["manifest_sha256"] == manifest_sha and body["files"] >= 1
    assert body["non_routed_check"].startswith("pending")


def test_assemble_verify_blocks_a_wrong_external_pin(tmp_path: Path) -> None:
    """組立て driver の verify は外部 manifest SHA が違えば BLOCK（rc 2）。"""
    drafter = _drafter_material(tmp_path)
    plan, digest = _plan_with_drafter(tmp_path, drafter)
    out = tmp_path / "dist"
    build(plan, expected_sha256=digest, output=out, buffer_bytes=7)
    rc, doc = _run("assemble_final.py", "--stage", "verify", "--output", str(out), "--manifest-sha256", "0" * 64)
    assert rc == 2 and doc["status"] == "BLOCK"
