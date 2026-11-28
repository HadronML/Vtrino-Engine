#!/usr/bin/env python3
"""最終配布の組立て driver（E-H15-4 段 4）。元 plan の材料（固定 revision の pin）と host の root から、配布を段ごとに組み立てて検証する。

段（個別に再実行できる。成功済みの段は繰り返さない）:
  plan    : 材料と drafter の再梱包出力から組立て plan を作る（build_assembly_plan。production は budget 5,500 のみ）。
            plan を書き出し、その SHA を外部 pin（--plan-sha256-out）へ書く。既存 plan と一致すれば再利用。
  build   : dist.build(plan, expected_sha256, output)。既存の resume state（`<output>.build-state.json`）で完了 file を再利用。
  verify  : dist.verify(output, manifest_sha256)。manifest の SHA は外部 pin（--manifest-sha256）と照合する。
  preflight: dist.preflight.preflight(output, manifest_sha256)。
  report  : manifest の SHA と、non-routed・routed の SHA 照合の結果を JSON で出す（評価 snapshot を取らない場合は照合の根拠を記録）。

使い方（host、repo を cwd に。runtime の python で実行）:
  <python> scripts/assemble_final.py --stage plan --plan-in <assembly-input.json> --plan-out <plan.json> --plan-sha256-out <pin.txt>
  <python> scripts/assemble_final.py --stage build --plan <plan.json> --plan-sha256 <sha> --output <dir>
  <python> scripts/assemble_final.py --stage verify --output <dir> --manifest-sha256 <sha>
  <python> scripts/assemble_final.py --stage report --output <dir> --manifest-sha256 <sha> --report <out.json>

stage の出力は 1 行の JSON。失敗は BLOCK（rc 2）。巨大な出力は標準出力へ出さない。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from vtrino_engine.dist.io import file_pin, json_bytes, read_json
from vtrino_engine.errors import BlockError


def _emit(doc: dict[str, Any]) -> None:
    """1 行の JSON を標準出力へ出す（大きい値は含めない）。"""
    print(json.dumps(doc, ensure_ascii=False, sort_keys=True))


def stage_plan(args: argparse.Namespace) -> int:
    """入力（材料の pin・drafter の再梱包の出力）から組立て plan を作り、書き出して SHA を pin する。"""
    from vtrino_engine.dist.assembly import build_assembly_plan

    doc = read_json(args.plan_in)
    plan = build_assembly_plan(origin=doc["origin"], budget=doc["budget"], materials=doc["materials"],
                               drafter=doc.get("drafter"), dense_fp8_components=doc["dense_fp8_components"])
    raw = json_bytes(plan)
    if args.plan_out.exists():
        if file_pin(args.plan_out)["sha256"] != _sha256_bytes(raw):
            raise BlockError("BLOCK existing plan differs from the new plan (not overwritten)")
    else:
        args.plan_out.parent.mkdir(parents=True, exist_ok=True)
        args.plan_out.write_bytes(raw)
    sha = file_pin(args.plan_out)["sha256"]
    args.plan_sha256_out.write_text(sha + "\n", encoding="utf-8")
    _emit({"stage": "plan", "status": "PLANNED", "plan_sha256": sha, "roles": sorted(plan["materials"])})
    return 0


def _sha256_bytes(raw: bytes) -> str:
    """bytes の SHA256（hex）。"""
    import hashlib

    return hashlib.sha256(raw).hexdigest()


def stage_build(args: argparse.Namespace) -> int:
    """dist.build を外部 pin 付きで実行する（完了 file は resume state で再利用される）。build の戻りは verify の結果（files は件数）。"""
    from vtrino_engine.dist import build

    result = build(args.plan, expected_sha256=args.plan_sha256, output=args.output)
    _emit({"stage": "build", "status": result.get("status", "BUILT"), "origin": result.get("origin"),
           "files": result.get("files")})
    return 0


def stage_verify(args: argparse.Namespace) -> int:
    """dist.verify を外部 manifest SHA 付きで実行する。"""
    from vtrino_engine.dist import verify

    result = verify(args.output, manifest_sha256=args.manifest_sha256)
    _emit({"stage": "verify", "status": "VERIFIED", "origin": result.get("origin")})
    return 0


def stage_preflight(args: argparse.Namespace) -> int:
    """preflight（外部 pin → schema → 全 file）を実行する。"""
    from vtrino_engine.dist.preflight import preflight

    verified = preflight(args.output, manifest_sha256=args.manifest_sha256)
    _emit({"stage": "preflight", "status": "PREFLIGHT_OK", "manifest_sha256": verified.manifest_sha256})
    return 0


def stage_report(args: argparse.Namespace) -> int:
    """manifest の SHA と non-routed・routed の SHA の照合結果を JSON で作る。評価 snapshot は取らない（照合は pin 経由）。"""
    from vtrino_engine.dist.preflight import preflight

    verified = preflight(args.output, manifest_sha256=args.manifest_sha256)
    manifest = verified.manifest
    files = manifest["files"]
    routed = sorted(n for n in files if n.startswith("routed/"))
    non_routed = sorted(n for n in files if n.startswith("non-routed/"))
    report = {
        "status": "REPORTED",
        "manifest_sha256": args.manifest_sha256,
        "plan_sha256": manifest["plan_sha256"],
        "files": len(files),
        "routed_files": len(routed),
        "non_routed_files": len(non_routed),
        "materials": {role: {"repo_id": m["repo_id"], "revision": m["revision"]} for role, m in manifest["materials"].items()},
        "non_routed_check": "pending: 評価 snapshot との bit 照合は親の判断（runbook §4-4）。根拠は technical_note/03-part-f-dist.md:56-70",
        "routed_check": "pending: routed の SHA は元 cache の pin と照合する（runbook §5）",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_bytes(json_bytes(report))
    _emit({"stage": "report", "status": "REPORTED", "files": report["files"], "report": str(args.report)})
    return 0


def main(argv: list[str] | None = None) -> int:
    """段を 1 つ実行する。失敗は BLOCK として rc 2。"""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True, choices=["plan", "build", "verify", "preflight", "report"])
    p.add_argument("--plan-in", type=Path)
    p.add_argument("--plan-out", type=Path)
    p.add_argument("--plan-sha256-out", type=Path)
    p.add_argument("--plan", type=Path)
    p.add_argument("--plan-sha256")
    p.add_argument("--output", type=Path)
    p.add_argument("--manifest-sha256")
    p.add_argument("--report", type=Path)
    a = p.parse_args(argv)
    try:
        if a.stage == "plan":
            _require(a, "plan_in", "plan_out", "plan_sha256_out")
            return stage_plan(a)
        if a.stage == "build":
            _require(a, "plan", "plan_sha256", "output")
            return stage_build(a)
        if a.stage == "verify":
            _require(a, "output", "manifest_sha256")
            return stage_verify(a)
        if a.stage == "preflight":
            _require(a, "output", "manifest_sha256")
            return stage_preflight(a)
        _require(a, "output", "manifest_sha256", "report")
        return stage_report(a)
    except (BlockError, ValueError, OSError, KeyError, TypeError) as exc:
        _emit({"stage": a.stage, "status": "BLOCK", "error": str(exc)})
        return 2


def _require(a: argparse.Namespace, *names: str) -> None:
    """段に必要な引数が揃っているかを確かめる（欠ければ BLOCK）。"""
    missing = [n for n in names if getattr(a, n) in (None, "")]
    if missing:
        raise BlockError(f"BLOCK stage {a.stage} requires: {', '.join('--' + m.replace('_', '-') for m in missing)}")


if __name__ == "__main__":
    sys.exit(main())
