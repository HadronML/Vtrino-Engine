#!/usr/bin/env python3
"""Vtrino-Engine（`vtrino serve`）向けの DeepSWE v1.1 段階評価ランナー & 集計スクリプト。

段階ゲート方式（1-task pilot → 固定 8-task → 固定 32-task → 残り全タスク）を単一の
`--output-root` でシームレスに再開（`GRADED` 済みタスクは再実行しない）しつつ、
公式 Pier (`datacurve-pier 0.3.1`) ＋ 組み込み `mini-swe-agent v2.4.6` の契約を厳守して実行する。

特徴:
- `vtrino serve` は同時実行 1 件固定のため `--n-concurrent 1`・`--model openai/Vtrino-V1-Flash`・
  `reasoning_effort=xhigh`・`timeout=10800` を明示指定する。
- 実行前に `/health`・`/v1/models` の疎通を確認し、各タスク前後の `/v1/vtrino/stats` 差分から
  KV splice 再利用率・`tool_call_malformed` 件数・平均 tok/s を自動記録する。
- 各タスク完了ごとに `episode-result.json` と `campaign-summary.json`（＋ Markdown 集計表）を更新するため、
  どの段階でも中断・結果確認・次段階への進行判断ができる。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

MODEL_NAME = "Vtrino-V1-Flash"
AGENT_TIMEOUT_SEC = 10_800
VERIFIER_TIMEOUT_SEC = 1_800

# 既存の Vtrino DeepSWE v1.1 freeze 順（1 → 8 → 32 が完全な入れ子になる）
PILOT1_TASKS: tuple[str, ...] = ("abs-module-cache-flags",)

FIXED8_TASKS: tuple[str, ...] = (
    "abs-module-cache-flags",
    "awilix-async-container-initialization",
    "fastapi-implicit-head-options",
    "httpx-streaming-json-iteration",
    "kcp-go-multiplexed-kcp-streams",
    "opa-rego-rule-profiling",
    "opa-template-string-reconstruction",
    "superjson-error-stack-serialization",
)

FIXED32_TASKS_SORTED: tuple[str, ...] = (
    "abs-module-cache-flags",
    "arcane-drift-detection-baselines",
    "awilix-async-container-initialization",
    "bandit-incremental-cache-control",
    "boa-hierarchical-evaluation-cancellation",
    "cattrs-partial-structuring-recovery",
    "dateutil-rfc5545-timezone-interop",
    "dynamodb-toolbox-lazy-recursive-schemas",
    "eicrud-keyset-pagination-cursor",
    "fastapi-implicit-head-options",
    "gql-incremental-graphql-delivery",
    "happy-dom-abort-pending-body-reads",
    "httpx-deterministic-cookie-store",
    "httpx-streaming-json-iteration",
    "igel-persist-feature-schema",
    "kcp-go-multiplexed-kcp-streams",
    "kysely-window-grouping-helpers",
    "mnamer-daemon-watch-lifecycle",
    "ofetch-per-origin-circuit-breaker",
    "opa-rego-rule-profiling",
    "opa-template-string-reconstruction",
    "oxvg-structural-selector-preservation",
    "quill-shared-toolbar-focus",
    "scriggo-method-declarations",
    "superjson-error-stack-serialization",
    "termenv-preserve-ansi-resets",
    "testem-per-launcher-reports",
    "textual-richlog-follow-state",
    "vulture-persistent-analysis-cache",
    "wazero-multi-module-snapshots",
    "yaegi-go-embed-directives",
    "ytt-jsonpath-query-api",
)

# 32-task は fixed8 を先頭に並べ、残り 24 件を辞書順で続ける（入れ子順序）
FIXED32_TASKS_NESTED: tuple[str, ...] = FIXED8_TASKS + tuple(
    t for t in FIXED32_TASKS_SORTED if t not in set(FIXED8_TASKS)
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_stage_tasks(stage: str, tasks_root: Path, *, explicit_ids: list[str] | None = None) -> list[str]:
    """段階名（pilot1 / fixed8 / fixed32 / all）から実行対象の task_id 列を確定順で返す。"""
    if explicit_ids:
        if len(set(explicit_ids)) != len(explicit_ids):
            raise ValueError("duplicate task IDs in --task-id")
        return list(explicit_ids)
    if stage == "pilot1":
        return list(PILOT1_TASKS)
    if stage == "fixed8":
        return list(FIXED8_TASKS)
    if stage == "fixed32":
        return list(FIXED32_TASKS_NESTED)
    if stage == "all":
        discovered = sorted(
            p.name for p in tasks_root.iterdir()
            if p.is_dir() and (p / "task.toml").is_file()
        )
        if not discovered:
            raise ValueError(f"no Harbor task directories (with task.toml) found under {tasks_root}")
        known = set(FIXED32_TASKS_NESTED)
        prefix = [t for t in FIXED32_TASKS_NESTED if t in set(discovered)]
        rest = [t for t in discovered if t not in known]
        return prefix + rest
    raise ValueError(f"unknown stage: {stage!r}")


def validate_task_dirs(tasks_root: Path, task_ids: list[str]) -> list[dict[str, str]]:
    """全タスクのディレクトリと task.toml の存在を事前検証し、SHA256 台帳を返す。"""
    items: list[dict[str, str]] = []
    for tid in task_ids:
        tdir = tasks_root / tid
        toml = tdir / "task.toml"
        if not tdir.is_dir() or not toml.is_file():
            raise FileNotFoundError(f"missing DeepSWE task or task.toml: {toml}")
        items.append({"task_id": tid, "path": str(tdir), "task_toml_sha256": sha256_file(toml)})
    return items


def _http_get_json(url: str, *, timeout: float = 10.0) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status} from {url}")
        data = json.loads(resp.read().decode("utf-8"))
        if not isinstance(data, dict):
            raise TypeError(f"expected JSON object from {url}")
        return data


def api_root(base_url: str) -> str:
    return base_url.rstrip("/").removesuffix("/v1")


def check_vtrino_endpoint(base_url: str) -> dict[str, Any]:
    """`vtrino serve` の `/health`・`/v1/models`・`/v1/vtrino/stats` を確認する。"""
    root = api_root(base_url)
    health = _http_get_json(f"{root}/health")
    if health.get("status") != "ok":
        raise RuntimeError(f"unexpected /health payload: {health}")
    models = _http_get_json(f"{root}/v1/models")
    ids = [m.get("id") for m in models.get("data", []) if isinstance(m, dict)]
    if MODEL_NAME not in ids:
        raise RuntimeError(f"expected model {MODEL_NAME!r} in /v1/models, got {ids}")
    stats: dict[str, Any] | None = None
    try:
        stats = _http_get_json(f"{root}/v1/vtrino/stats")
    except (OSError, urllib.error.URLError, RuntimeError):
        stats = None
    return {"health": health, "models": ids, "stats": stats}


def fetch_vtrino_stats(base_url: str) -> dict[str, Any] | None:
    try:
        return _http_get_json(f"{api_root(base_url)}/v1/vtrino/stats", timeout=5.0)
    except (OSError, urllib.error.URLError, RuntimeError):
        return None


def build_pier_command(
    *,
    pier_bin: Path,
    tasks_root: Path,
    task_id: str,
    jobs_dir: Path,
    job_name: str,
    model_base_url: str,
    reasoning_effort: str = "xhigh",
    http_timeout: int = AGENT_TIMEOUT_SEC,
    pier_entry_python: Path | None = None,
    pier_entry_module: str | None = None,
) -> list[str]:
    """公式 Pier + mini-swe-agent v2.4.6 の 1 タスク実行コマンドを組み立てる。"""
    base_url = model_base_url.rstrip("/")
    if not base_url.endswith("/v1"):
        base_url = f"{base_url}/v1"
    model_kwargs = json.dumps({"num_retries": 0, "timeout": http_timeout}, separators=(",", ":"))
    pier_args = [
        "run",
        "--path", str(tasks_root),
        "--agent", "mini-swe-agent",
        "--model", f"openai/{MODEL_NAME}",
        "--agent-kwarg", "model_class=litellm",
        "--agent-kwarg", f"model_kwargs={model_kwargs}",
        "--agent-kwarg", f"reasoning_effort={reasoning_effort}",
        "--agent-env", f"OPENAI_BASE_URL={base_url}",
        "--agent-env", f"OPENAI_API_BASE={base_url}",
        "--agent-env", "OPENAI_API_KEY=not-needed-loopback",
        "--agent-env", "MSWEA_API_KEY=not-needed-loopback",
        "--agent-env", "MSWEA_CONFIGURED=true",
        "--agent-env", "MSWEA_COST_TRACKING=ignore_errors",
        "--agent-env", "LITELLM_LOCAL_MODEL_COST_MAP=true",
        "--agent-env", "MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT=1",
        "--n-concurrent", "1",
        "--n-attempts", "1",
        "--jobs-dir", str(jobs_dir),
        "--job-name", job_name,
        "--include-task-name", task_id,
        "-y",
    ]
    if pier_entry_python is not None and pier_entry_module:
        return [
            "env",
            f"VTRINO_PIER_EGRESS_READ_TIMEOUT_SECONDS={http_timeout}",
            str(pier_entry_python), "-m", pier_entry_module,
            *pier_args,
        ]
    return [str(pier_bin), *pier_args]


def parse_pier_result(episode_root: Path, job_name: str, task_id: str) -> dict[str, Any]:
    """Pier / Harbor の job 結果ディレクトリから公式の採点（GRADED/INVALID・resolved）を抽出する。"""
    job_dir = episode_root / "jobs" / job_name
    job_result_path = job_dir / "result.json"
    if not job_result_path.is_file():
        return {"status": "INVALID", "resolved": None, "validation_error": f"missing {job_result_path}"}
    # trial ディレクトリ配下の result.json を探索（Harbor は <job_dir>/<task_id>__<hash>/result.json に書く）
    trial_results = sorted(p for p in job_dir.glob("*/result.json") if p.is_file())
    if not trial_results:
        return {"status": "INVALID", "resolved": None, "validation_error": "no trial result.json found"}
    trial = json.loads(trial_results[0].read_text(encoding="utf-8"))
    trial_task_name = str(trial.get("task_name") or "")
    if trial_task_name and trial_task_name.rsplit("/", 1)[-1] != task_id:
        return {"status": "INVALID", "resolved": None, "validation_error": f"task_name mismatch: {trial_task_name}"}
    exc_info = trial.get("exception_info")
    verifier = trial.get("verifier_result")
    rewards = verifier.get("rewards") if isinstance(verifier, dict) else None
    if not isinstance(rewards, dict) or "reward" not in rewards:
        return {
            "status": "INVALID",
            "resolved": None,
            "exception_info": exc_info,
            "validation_error": "missing verifier_result.rewards.reward",
        }
    reward_val = float(rewards["reward"])
    resolved = reward_val >= 1.0
    agent_res = trial.get("agent_result") if isinstance(trial.get("agent_result"), dict) else {}
    return {
        "status": "GRADED",
        "resolved": resolved,
        "reward": reward_val,
        "exception_info": exc_info,
        "agent_completed_cleanly": exc_info is None,
        "n_input_tokens": agent_res.get("n_input_tokens"),
        "n_output_tokens": agent_res.get("n_output_tokens"),
        "trial_result_path": str(trial_results[0]),
    }


def summarize_vtrino_stats_delta(before: dict[str, Any] | None, after: dict[str, Any] | None) -> dict[str, Any]:
    """エピソード前後の `/v1/vtrino/stats` から新規リクエスト分の KV splice・速度集計を抽出する。"""
    if not isinstance(after, dict):
        return {}
    after_recent = after.get("recent", [])
    before_ids = {r.get("request_id") for r in (before.get("recent", []) if isinstance(before, dict) else [])
                  if isinstance(r, dict)}
    new_reqs = [r for r in after_recent if isinstance(r, dict) and r.get("request_id") not in before_ids]
    if not new_reqs:
        return {"vtrino_requests_observed": 0}
    kv_paths: dict[str, int] = {}
    reused_total = 0
    gen_total = 0
    sec_total = 0.0
    for r in new_reqs:
        kp = str(r.get("kv_path") or "unknown")
        kv_paths[kp] = kv_paths.get(kp, 0) + 1
        reused_total += int(r.get("kv_reused_tokens") or 0)
        gen_total += int(r.get("completion_tokens") or r.get("generated_tokens") or 0)
        sec_total += float(r.get("seconds") or 0.0)
    return {
        "vtrino_requests_observed": len(new_reqs),
        "kv_paths": kv_paths,
        "kv_reused_tokens_sum": reused_total,
        "generated_tokens_sum": gen_total,
        "mean_end_to_end_tok_s": round(gen_total / sec_total, 2) if sec_total > 0 else None,
    }


def build_summary(
    *,
    stage: str,
    task_ids: list[str],
    records_by_id: dict[str, dict[str, Any]],
    profile_note: str,
) -> dict[str, Any]:
    """段階別および全体の集計 dict を生成する。"""
    ordered = [records_by_id[tid] for tid in task_ids if tid in records_by_id]
    graded = [r for r in ordered if r.get("status") == "GRADED"]
    invalid = [r for r in ordered if r.get("status") == "INVALID"]
    resolved = [r for r in graded if r.get("resolved") is True]

    def _subset_stats(sub_ids: tuple[str, ...]) -> dict[str, Any]:
        sub = [records_by_id[t] for t in sub_ids if t in records_by_id]
        sub_g = [r for r in sub if r.get("status") == "GRADED"]
        sub_r = [r for r in sub_g if r.get("resolved") is True]
        return {
            "total": len(sub_ids),
            "attempted": len(sub),
            "graded": len(sub_g),
            "resolved": len(sub_r),
            "resolve_rate_pct": round(100.0 * len(sub_r) / len(sub_g), 2) if sub_g else None,
        }

    return {
        "schema_version": "vtrino.engine.deepswe-campaign.v1",
        "stage": stage,
        "profile_note": profile_note,
        "scheduled": len(task_ids),
        "attempted": len(ordered),
        "graded": len(graded),
        "invalid": len(invalid),
        "resolved": len(resolved),
        "resolve_rate_pct": round(100.0 * len(resolved) / len(graded), 2) if graded else None,
        "nested_subsets": {
            "pilot1": _subset_stats(PILOT1_TASKS),
            "fixed8": _subset_stats(FIXED8_TASKS),
            "fixed32": _subset_stats(FIXED32_TASKS_NESTED),
        },
        "episodes": ordered,
    }


def render_markdown_summary(summary: dict[str, Any]) -> str:
    """人間が見て次段階（pilot1 → fixed8 → fixed32 → all）の進行判断をしやすい Markdown 表を生成する。"""
    lines = [
        f"# DeepSWE v1.1 Campaign Summary (`stage={summary['stage']}`)",
        "",
        f"- Profile: `{summary['profile_note']}`",
        (
            f"- Scheduled: **{summary['scheduled']}** / Attempted: **{summary['attempted']}** / "
            f"Graded: **{summary['graded']}** / Invalid: **{summary['invalid']}**"
        ),
        (
            f"- Resolved: **{summary['resolved']} / {summary['graded']}** ({summary['resolve_rate_pct']}%)"
            if summary["graded"]
            else "- Resolved: **0 / 0**"
        ),
        "",
        "| # | Task ID | Status | Resolved | Wall (min) | Reqs | KV Paths |",
        "|---:|---|---|---|---:|---:|---|",
    ]
    for idx, ep in enumerate(summary["episodes"], start=1):
        wall_min = f"{ep.get('wall_seconds', 0.0) / 60.0:.1f}" if ep.get("wall_seconds") is not None else "-"
        vs = ep.get("vtrino_stats", {}) or {}
        reqs = vs.get("vtrino_requests_observed", "-")
        kv_paths = json.dumps(vs.get("kv_paths", {}), ensure_ascii=False) if vs.get("kv_paths") else "-"
        res_mark = "PASS" if ep.get("resolved") is True else ("FAIL" if ep.get("resolved") is False else "-")
        lines.append(f"| {idx} | `{ep['task_id']}` | {ep.get('status')} | {res_mark} | {wall_min} | {reqs} | `{kv_paths}` |")
    lines.append("")
    return "\n".join(lines)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("pilot1", "fixed8", "fixed32", "all"), default="pilot1",
                        help="実行段階（pilot1=1件, fixed8=8件, fixed32=32件, all=全件）")
    parser.add_argument("--task-id", action="append", dest="task_ids", default=None,
                        help="明示的に実行する task_id（複数指定可。指定時は --stage より優先）")
    parser.add_argument("--tasks-root", type=Path, required=True,
                        help="Harbor task ディレクトリ群の親パス（各 <task_id>/task.toml を含む）")
    parser.add_argument("--output-root", type=Path, required=True,
                        help="結果保存先（同一ディレクトリで段階を進めると GRADED 済みタスクを自動スキップ）")
    parser.add_argument("--model-base-url", default="http://127.0.0.1:8000/v1",
                        help="vtrino serve の OpenAI base URL（例: http://127.0.0.1:8000/v1）")
    parser.add_argument("--pier-bin", type=Path, default=Path("pier"),
                        help="datacurve-pier 実行ファイルパス")
    parser.add_argument("--pier-entry-python", type=Path, default=None,
                        help="egress timeout 延長ラッパー用 Python パス（任意）")
    parser.add_argument("--pier-entry-module", default=None,
                        help="egress timeout 延長ラッパーモジュール名（例: scripts.vastai.pier_egress_timeout_entry）")
    parser.add_argument("--source-root", type=Path, default=None,
                        help="Pier 実行時の cwd（--pier-entry-module 使用時に指定）")
    parser.add_argument("--rootless-docker", action="store_true",
                        help="Ubuntu rootless Docker 用環境変数（VTRINO_PIER_ROOTLESS_DOCKER=1 等）を付与")
    parser.add_argument("--rootless-patch-dir", type=Path, default=None,
                        help="rootless Docker 用 PYTHONPATH パッチディレクトリ（任意）")
    parser.add_argument("--reasoning-effort", default="xhigh",
                        help="mini-swe-agent に渡す reasoning_effort（公式既定: xhigh）")
    parser.add_argument("--http-timeout", type=int, default=AGENT_TIMEOUT_SEC,
                        help="litellm / egress proxy の HTTP タイムアウト秒（既定: 10800）")
    parser.add_argument("--profile-note", default="vtrino-engine cuda 16gb ram_pinned gpu-standin=0 spec=4",
                        help="集計ファイルに記録する構成メモ")
    parser.add_argument("--rerun-graded", action="store_true",
                        help="既に GRADED 済みのタスクも再実行する（既定はスキップ）")
    parser.add_argument("--stop-on-invalid", action="store_true",
                        help="INVALID が出た時点で後続タスクを停止する（pilot や初期検証向け）")
    parser.add_argument("--dry-run", action="store_true",
                        help="Pier を起動せず、タスク検証と実行コマンド表示のみ行う")
    args = parser.parse_args(argv)

    task_ids = resolve_stage_tasks(args.stage, args.tasks_root, explicit_ids=args.task_ids)
    validated = validate_task_dirs(args.tasks_root, task_ids)

    if not args.dry_run:
        ep_check = check_vtrino_endpoint(args.model_base_url)
        print(f"[preflight] endpoint OK: models={ep_check['models']}", file=sys.stderr)

    args.output_root.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(args.output_root / f"stage-{args.stage}-tasks.json", {
        "stage": args.stage,
        "profile_note": args.profile_note,
        "model_base_url": args.model_base_url,
        "reasoning_effort": args.reasoning_effort,
        "http_timeout": args.http_timeout,
        "tasks": validated,
    })

    # 既存の episode-result.json を読み込んで resume 状態を作る
    records_by_id: dict[str, dict[str, Any]] = {}
    for tid in task_ids:
        res_file = args.output_root / tid / "episode-result.json"
        if res_file.is_file():
            records_by_id[tid] = json.loads(res_file.read_text(encoding="utf-8"))

    env = os.environ.copy()
    if args.rootless_docker:
        env["VTRINO_PIER_ROOTLESS_DOCKER"] = "1"
        env["PATH"] = f"/home/linuxbrew/.linuxbrew/bin:{env.get('PATH', '')}"
    if args.rootless_patch_dir is not None:
        cur_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = os.pathsep.join(p for p in (str(args.rootless_patch_dir), cur_pp) if p)

    for idx, tid in enumerate(task_ids, start=1):
        prev = records_by_id.get(tid)
        if prev is not None and prev.get("status") == "GRADED" and not args.rerun_graded:
            print(f"[{idx}/{len(task_ids)}] SKIP (already GRADED, resolved={prev.get('resolved')}): {tid}", flush=True)
            continue

        ep_root = args.output_root / tid
        attempt = int(prev.get("attempt", 0)) + 1 if prev is not None else 1
        job_name = f"vtrino-{tid}-a{attempt}"
        cmd = build_pier_command(
            pier_bin=args.pier_bin,
            tasks_root=args.tasks_root,
            task_id=tid,
            jobs_dir=ep_root / "jobs",
            job_name=job_name,
            model_base_url=args.model_base_url,
            reasoning_effort=args.reasoning_effort,
            http_timeout=args.http_timeout,
            pier_entry_python=args.pier_entry_python,
            pier_entry_module=args.pier_entry_module,
        )
        if args.dry_run:
            print(f"[{idx}/{len(task_ids)}] DRY-RUN {tid}: {' '.join(cmd)}", flush=True)
            continue

        ep_root.mkdir(parents=True, exist_ok=True)
        stats_before = fetch_vtrino_stats(args.model_base_url)
        started = time.time()
        print(f"[{idx}/{len(task_ids)}] START {tid} (attempt {attempt}) ...", flush=True)
        log_path = ep_root / f"pier-a{attempt}.log"
        with log_path.open("wb") as log_f:
            proc = subprocess.run(
                cmd,
                cwd=args.source_root,
                env=env,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                check=False,
            )
        wall_sec = round(time.time() - started, 2)
        stats_after = fetch_vtrino_stats(args.model_base_url)
        parsed = parse_pier_result(ep_root, job_name, tid)
        record: dict[str, Any] = {
            "schema_version": "vtrino.engine.deepswe-episode.v1",
            "task_id": tid,
            "attempt": attempt,
            "job_name": job_name,
            "pier_exit_code": proc.returncode,
            "wall_seconds": wall_sec,
            "command": cmd,
            "vtrino_stats": summarize_vtrino_stats_delta(stats_before, stats_after),
            **parsed,
        }
        _write_json_atomic(ep_root / "episode-result.json", record)
        records_by_id[tid] = record
        summary = build_summary(stage=args.stage, task_ids=task_ids, records_by_id=records_by_id,
                                profile_note=args.profile_note)
        _write_json_atomic(args.output_root / "campaign-summary.json", summary)
        (args.output_root / "campaign-summary.md").write_text(render_markdown_summary(summary), encoding="utf-8")
        print(
            f"[{idx}/{len(task_ids)}] DONE {tid}: status={record['status']} resolved={record.get('resolved')} "
            f"wall={wall_sec/60:.1f}m",
            flush=True,
        )
        if args.stop_on_invalid and record["status"] != "GRADED":
            print(f"[stop-on-invalid] stopping after INVALID task {tid}", file=sys.stderr)
            return 1

    if not args.dry_run:
        summary = build_summary(stage=args.stage, task_ids=task_ids, records_by_id=records_by_id,
                                profile_note=args.profile_note)
        _write_json_atomic(args.output_root / "campaign-summary.json", summary)
        (args.output_root / "campaign-summary.md").write_text(render_markdown_summary(summary), encoding="utf-8")
        print(render_markdown_summary(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
