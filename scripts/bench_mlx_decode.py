"""MLX の decode の速さを、配布物（実重み・procedural・toy）で測る（E-H18 B、32GB 級の Mac での実寸の確認用）。

使い方（Engine の repo の root で）:
    uv run python scripts/bench_mlx_decode.py --root <配布 dir> --manifest-sha256 <SHA> --tokens 64 \
        [--fp8-kernel on|off] [--speculative auto|off] [--procedural] [--budget N] [--json out.json]

- 1 回目の generate（warm、4 token）で重みの検査（FP8 の NaN・BF16 厳密性）と cache の初期化を済ませ、2 回目を測る。
- 1 token の generate（prefill＋1 token）と N token の generate の時間の差から、decode の token あたりの時間を出す
  （prefill の KV は request ごとに作り直すので、2 回とも同じ prefill を含む。会話の KV の再利用が効く場合は差に注意）。
- `--procedural` は手続き生成の routed（合成）を読む検査用の指定。実重みの配布では付けない。
- 速さだけを測る。品質（KL・DeepSWE）は別の手順で、配布と同じ規則で測る。
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx

from vtrino_engine.backends.base import Sampling
from vtrino_engine.backends.mlx.backend import MLXBackend
from vtrino_engine.engine import SPECULATIVE_AUTO, Engine, EngineConfig

GREEDY = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)


def _peak_bytes() -> dict[str, int]:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # macOS は bytes
    return {
        "max_rss_bytes": int(rss),
        "mlx_peak_bytes": int(mx.get_peak_memory()),
        "mlx_active_bytes": int(mx.get_active_memory()),
        "mlx_cache_bytes": int(mx.get_cache_memory()),
    }


def _log_mem(stage: str, elapsed_s: float) -> None:
    """段階ごとの RSS・MLX Metal 使用量を stderr へ出す（32GB 実機でのスパイク追跡用）。"""
    m = _peak_bytes()
    gib = 2**30
    print(
        f"[bench_mlx_decode] {stage} ({elapsed_s:.2f}s): "
        f"rss_max={m['max_rss_bytes'] / gib:.2f}GiB "
        f"mlx_active={m['mlx_active_bytes'] / gib:.2f}GiB "
        f"mlx_peak={m['mlx_peak_bytes'] / gib:.2f}GiB "
        f"mlx_cache={m['mlx_cache_bytes'] / gib:.2f}GiB",
        file=sys.stderr,
        flush=True,
    )


class _PhaseProfiler:
    """余分な GPU 同期を入れずに pool_loader・GPU同期・route/SSD読込・drafter・observe の実時間を集計する軽量プロファイラ。"""

    def __init__(self, eng: Any) -> None:
        self._eng = eng
        self._restores: list[tuple[Any, str, Any]] = []
        self.times: dict[str, float] = {}
        self.counts: dict[str, int] = {}
        self._store: Any = getattr(eng.experts.get(0), "pool", None) if isinstance(getattr(eng, "experts", None), dict) else None
        self._rebuilds0 = int(getattr(self._store, "block_rebuilds", 0)) if self._store is not None else 0

    def _wrap(self, obj: Any, attr: str, label: str) -> None:
        if obj is None or not hasattr(obj, attr):
            return
        orig = getattr(obj, attr)
        self._restores.append((obj, attr, orig))

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            t0 = time.perf_counter()
            try:
                return orig(*args, **kwargs)
            finally:
                self.times[label] = self.times.get(label, 0.0) + (time.perf_counter() - t0)
                self.counts[label] = self.counts.get(label, 0) + 1

        setattr(obj, attr, wrapped)

    def install(self) -> None:
        from vtrino_engine.model.executor import Executor

        self._wrap(getattr(self._eng, "residency", None), "pool_loader", "pool_switch")
        dyn = getattr(self._eng, "dynamic", None)
        self._wrap(dyn, "route_layer", "prefill_route_load")
        self._wrap(dyn, "route_block_layer", "decode_route_load")
        self._wrap(dyn, "finish_deferred_reserve", "decode_ssd_wait")
        self._wrap(dyn, "finish_deferred_admit", "prefill_ssd_wait")
        self._wrap(dyn, "commit_block", "commit_block")
        self._wrap(Executor, "_dynamic_logits", "gpu_sync_logits")
        self._wrap(Executor, "_flush_observe", "flush_observe")
        ds = getattr(self._eng, "draft_source", None)
        self._wrap(ds, "draft", "drafter_draft")
        self._wrap(ds, "draft_sample", "drafter_draft")
        self._wrap(ds, "observe_inputs", "drafter_observe")
        self._wrap(getattr(self._eng, "backend", None), "routed_moe", "routed_moe_dispatch")
        self._wrap(getattr(self._eng, "backend", None), "routed_moe_split", "routed_moe_split")
        # 定常ステップ計測（step 0 の pool_switch を除いた step 1..N の真の decode 速度）
        self.steady_steps = 0
        self.steady_tokens = 0
        self.steady_start_s: float | None = None
        self.steady_end_s: float | None = None
        orig_spec = Executor.speculate_round
        self._restores.append((Executor, "speculate_round", orig_spec))
        step_idx = [0]

        def wrapped_spec(exec_self: Any, *args: Any, **kwargs: Any) -> Any:
            if step_idx[0] == 1 and self.steady_start_s is None:
                self.steady_start_s = time.perf_counter()
            res = orig_spec(exec_self, *args, **kwargs)
            if step_idx[0] >= 1:
                self.steady_steps += 1
                self.steady_tokens += len(res.tokens)
                self.steady_end_s = time.perf_counter()
            step_idx[0] += 1
            return res

        Executor.speculate_round = wrapped_spec  # type: ignore[method-assign]

    def restore(self) -> None:
        for obj, attr, orig in reversed(self._restores):
            setattr(obj, attr, orig)
        self._restores.clear()

    def summary(self) -> dict[str, Any]:
        rebuilds = (int(getattr(self._store, "block_rebuilds", 0)) - self._rebuilds0) if self._store is not None else 0
        out: dict[str, Any] = {f"{k}_ms": round(v * 1000.0, 1) for k, v in sorted(self.times.items())}
        out["counts"] = dict(sorted(self.counts.items()))
        out["block_rebuilds"] = rebuilds
        return out


def _eval_nested(value: Any) -> None:
    """戻り値に含まれる全 mx.array を評価して Metal GPU 実行を完了させる（op 内訳計測専用）。"""
    arrays: list[mx.array] = []

    def _collect(v: Any) -> None:
        if isinstance(v, mx.array):
            arrays.append(v)
        elif isinstance(v, (tuple, list)):
            for item in v:
                _collect(item)
        elif isinstance(v, dict):
            for item in v.values():
                _collect(item)

    _collect(value)
    if arrays:
        mx.eval(*arrays)
    mx.synchronize()


class _OpProfiler:
    """本計測とは別に短い生成を流し、演算カテゴリ別の GPU 実時間を prefill / decode 別に集計する。"""

    def __init__(self, eng: Any) -> None:
        self._eng = eng
        self._restores: list[tuple[Any, str, Any]] = []
        self._depth = 0
        self._phase = "prefill"
        self.times: dict[str, dict[str, float]] = {"prefill": {}, "decode": {}}
        self.counts: dict[str, dict[str, int]] = {"prefill": {}, "decode": {}}

    def _wrap(self, obj: Any, attr: str, label: str, *, sync: bool = True, switch_to_decode_after: bool = False) -> None:
        if obj is None or not hasattr(obj, attr):
            return
        orig = getattr(obj, attr)
        self._restores.append((obj, attr, orig))

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            if self._depth > 0:
                return orig(*args, **kwargs)
            self._depth += 1
            phase = self._phase
            t0 = time.perf_counter()
            try:
                res = orig(*args, **kwargs)
                if sync:
                    _eval_nested(res)
                return res
            finally:
                dt = time.perf_counter() - t0
                self._depth -= 1
                self.times[phase][label] = self.times[phase].get(label, 0.0) + dt
                self.counts[phase][label] = self.counts[phase].get(label, 0) + 1
                if switch_to_decode_after:
                    self._phase = "decode"

        setattr(obj, attr, wrapped)

    def _wrap_linear(self, backend: Any) -> None:
        if backend is None or not hasattr(backend, "linear"):
            return
        orig = backend.linear
        self._restores.append((backend, "linear", orig))

        def wrapped(x: Any, weights: Any, key: str, *args: Any, **kwargs: Any) -> Any:
            if self._depth > 0:
                return orig(x, weights, key, *args, **kwargs)
            label = "lm_head" if key == "lm_head.weight" else "linear_other"
            self._depth += 1
            phase = self._phase
            t0 = time.perf_counter()
            try:
                res = orig(x, weights, key, *args, **kwargs)
                _eval_nested(res)
                return res
            finally:
                dt = time.perf_counter() - t0
                self._depth -= 1
                self.times[phase][label] = self.times[phase].get(label, 0.0) + dt
                self.counts[phase][label] = self.counts[phase].get(label, 0) + 1

        backend.linear = wrapped

    def install(self) -> None:
        from vtrino_engine.model.executor import Executor

        b = getattr(self._eng, "backend", None)
        self._wrap(b, "ple", "ple")
        self._wrap(b, "ple_rows_capture", "ple")
        self._wrap(b, "hc_mix", "hc")
        self._wrap(b, "hc_combine", "hc")
        self._wrap(b, "gdn", "gdn")
        self._wrap(b, "gdn_rows_capture", "gdn")
        self._wrap(b, "qsa_project", "qsa")
        self._wrap(b, "kv_append", "qsa", sync=False)
        self._wrap(b, "qsa_index", "qsa")
        self._wrap(b, "qsa_attention", "qsa")
        self._wrap(b, "routed_moe", "routed_moe")
        self._wrap(b, "routed_moe_split", "routed_moe")
        self._wrap(b, "shared_expert", "shared_expert")
        self._wrap_linear(b)
        self._wrap(b, "sample", "sample", sync=False, switch_to_decode_after=True)
        dyn = getattr(self._eng, "dynamic", None)
        self._wrap(dyn, "route_layer", "route_load", sync=False)
        self._wrap(dyn, "route_block_layer", "route_load", sync=False)
        self._wrap(dyn, "commit_block", "commit_block", sync=False)
        self._wrap(Executor, "_flush_observe", "flush_observe", sync=False)
        ds = getattr(self._eng, "draft_source", None)
        self._wrap(ds, "draft", "drafter_draft", sync=False)
        self._wrap(ds, "observe_inputs", "drafter_observe", sync=False)

    def restore(self) -> None:
        for obj, attr, orig in reversed(self._restores):
            setattr(obj, attr, orig)
        self._restores.clear()

    def summary(self, *, generated: int, verify_steps: int | None) -> dict[str, Any]:
        dec_ms = {k: round(v * 1000.0, 1) for k, v in sorted(self.times["decode"].items(), key=lambda kv: -kv[1])}
        pre_ms = {k: round(v * 1000.0, 1) for k, v in sorted(self.times["prefill"].items(), key=lambda kv: -kv[1])}
        steps = verify_steps if verify_steps and verify_steps > 0 else max(1, generated - 1)
        return {
            "generated": generated,
            "decode_steps": steps,
            "prefill_ms": pre_ms,
            "decode_ms": dec_ms,
            "decode_ms_per_step": {k: round(v / steps, 2) for k, v in dec_ms.items()},
            "decode_counts": dict(sorted(self.counts["decode"].items())),
        }


def _install_phase_profiler(eng: Any) -> _PhaseProfiler:
    prof = _PhaseProfiler(eng)
    prof.install()
    return prof


def _run_op_profile(eng: Any, messages: list[dict[str, str]], *, tokens: int) -> dict[str, Any]:
    """本計測・メモリ計測の後に短い生成で演算別 GPU 時間を測る。"""
    prof = _OpProfiler(eng)
    prof.install()
    try:
        out = eng.generate(messages, sampling=GREEDY, max_tokens=tokens, stop=(), request_id="op-profile")
    finally:
        prof.restore()
    vsteps = out.speculative.get("verify_steps") if isinstance(out.speculative, dict) else None
    return prof.summary(generated=len(out.generated), verify_steps=vsteps)


def _auto_expert_cache_bytes(root: Path, *, budget: int, speculative_off: bool) -> int | None:
    """実機の空き RAM（`detect_hardware(backend="mlx")`）から、スワップを起こさない安全な常駐 expert 枠（bytes）を算出する。"""
    from vtrino_engine.config import load_settings
    from vtrino_engine.config.hardware import detect_hardware
    from vtrino_engine.config.memory import compute_plan, geometry_from_config
    from vtrino_engine.dist.io import read_json, safe_path

    cfg_path = safe_path(root, "config.json")
    if not cfg_path.is_file():
        return None
    hw = detect_hardware(backend="mlx")
    if not hw.unified or hw.host_available_bytes is None:
        return None
    geom = geometry_from_config(read_json(cfg_path))
    expert_b = geom.expert_nvfp4_bytes
    # まず pool 以外（non_routed・KV・Drafter・verify_reserve・作業領域・OS 予約）の合計を求める
    s = load_settings(None, {
        "backend": "mlx",
        "pool_resident_bytes": 0,
        "p2t_budget_slots": budget,
        "speculative_block": 0 if speculative_off else 4,
    })
    plan = compute_plan(s, geom, hw)
    non_pool = sum(i.bytes for i in plan.items if i.location == "unified" and i.name != "prompt_pool")
    avail = hw.host_ram_bytes - non_pool
    if avail <= 0:
        return expert_b * 256
    safe_slots = min(budget, avail // expert_b)
    return int(safe_slots * expert_b)


def run(args: argparse.Namespace) -> dict[str, Any]:
    """配布を読み、warm の後に 1 回の generate を測って結果の dict を返す。"""
    if args.cache_limit_mb is not None and args.cache_limit_mb >= 0:
        mx.set_cache_limit(int(args.cache_limit_mb) * 2**20)
    t0 = time.perf_counter()
    backend = MLXBackend(
        dynamic_block=args.dynamic_block,
        fp8_kernel=args.fp8_kernel == "on",
        gdn_kernel=args.gdn_kernel == "on",
        routed_kernel=args.routed_kernel == "on",
    )
    config_kwargs: dict[str, Any] = {
        "speculative": None if args.speculative == "off" else SPECULATIVE_AUTO,
        "allow_legacy_policy": bool(args.allow_legacy_policy),
        "spec_state_capture": bool(args.spec_state_capture),
        "expert_prefetch": bool(args.expert_prefetch),
    }
    if args.allow_legacy_policy:
        from vtrino_engine.routed.dynamic_types import DynamicPolicy

        config_kwargs["dynamic_policy"] = DynamicPolicy(layer_thresholds=None)
    if args.budget is not None:
        config_kwargs["p2t_budget_slots"] = args.budget
    budget = args.budget if args.budget is not None else 5500
    expert_cache_bytes: int | None = None
    if args.resident_slots is not None:
        from vtrino_engine.config.memory import geometry_from_config
        from vtrino_engine.dist.io import read_json, safe_path

        geom = geometry_from_config(read_json(safe_path(Path(args.root), "config.json")))
        expert_cache_bytes = int(args.resident_slots) * geom.expert_nvfp4_bytes
    elif not args.no_auto_resident:
        expert_cache_bytes = _auto_expert_cache_bytes(Path(args.root), budget=budget, speculative_off=args.speculative == "off")
    eng = Engine.from_distribution(Path(args.root), manifest_sha256=args.manifest_sha256, config=EngineConfig(**config_kwargs),
                                   backend=backend, expert_cache_bytes=expert_cache_bytes, procedural_routed=args.procedural)
    mx.clear_cache()
    load_s = time.perf_counter() - t0
    _log_mem("after_load", load_s)
    messages = [{"role": "user", "content": args.prompt}]
    sampling = (
        GREEDY
        if args.temperature <= 0.0
        else Sampling(
            temperature=float(args.temperature),
            top_p=float(args.top_p),
            top_k=int(args.top_k),
            min_p=0.0,
            presence=0.0,
            frequency=0.0,
            repetition=1.0,
        )
    )
    t1 = time.perf_counter()
    eng.generate(messages, sampling=sampling, max_tokens=4, stop=(), request_id="warm", seed=42)
    mx.clear_cache()
    warm_s = time.perf_counter() - t1
    _log_mem("after_warm", warm_s)
    # on_delta は文字列の区切りでまとめて呼ばれることがあるので使わない。1 token と N token の 2 回の差で decode を出す。
    t2 = time.perf_counter()
    eng.generate(messages, sampling=sampling, max_tokens=1, stop=(), request_id="bench-1", seed=42)
    one_s = time.perf_counter() - t2
    t3 = time.perf_counter()
    prof = _install_phase_profiler(eng) if args.profile else None
    try:
        out = eng.generate(messages, sampling=sampling, max_tokens=args.tokens, stop=(), request_id="bench", seed=42)
    finally:
        if prof is not None:
            prof.restore()
    end = time.perf_counter()
    n = len(out.generated)
    decode_s = (end - t3) - one_s
    steady_tok_s: float | None = None
    steady_ms_step: float | None = None
    if prof is not None and prof.steady_steps > 0 and prof.steady_start_s is not None and prof.steady_end_s is not None:
        steady_elapsed = prof.steady_end_s - prof.steady_start_s
        if steady_elapsed > 0:
            steady_tok_s = round(prof.steady_tokens / steady_elapsed, 3)
            steady_ms_step = round((steady_elapsed * 1000.0) / prof.steady_steps, 2)
    res_slots = getattr(getattr(eng, "residency", None), "capacity", None)
    dyn_doc = eng.dynamic.document() if eng.dynamic is not None else {}
    breakdown = prof.summary() if prof is not None else None
    routes_snapshot = dict(backend.route_counts)
    mem_snapshot = _peak_bytes()
    if breakdown is not None:
        print(f"[bench_mlx_decode] breakdown: {json.dumps(breakdown, ensure_ascii=False)}", file=sys.stderr, flush=True)
    prof_msgs = [{"role": "user", "content": f"{args.prompt}\n"}]
    op_breakdown = _run_op_profile(eng, prof_msgs, tokens=args.profile_ops_tokens) if args.profile_ops else None
    if op_breakdown is not None:
        print(f"[bench_mlx_decode] op_breakdown: {json.dumps(op_breakdown, ensure_ascii=False)}", file=sys.stderr, flush=True)
    return {
        "root": str(args.root), "dynamic_block": args.dynamic_block,
        "fp8_kernel": args.fp8_kernel, "gdn_kernel": args.gdn_kernel, "routed_kernel": args.routed_kernel,
        "speculative": args.speculative,
        "spec_state_capture": bool(args.spec_state_capture), "expert_prefetch": bool(args.expert_prefetch),
        "procedural": args.procedural, "cache_limit_mb": args.cache_limit_mb,
        "wired_limit_bytes": int(getattr(backend, "wired_limit_bytes", 0)),
        "resident_slots": res_slots,
        "load_s": round(load_s, 2), "warm_s": round(warm_s, 2), "prompt_tokens": len(out.prompt_ids), "generated": n,
        "first_output_s": round(one_s, 3), "prefill_tok_per_s": round(len(out.prompt_ids) / one_s, 1),
        "decode_tok_per_s": None if n < 2 or decode_s <= 0 else round((n - 1) / decode_s, 3),
        "steady_decode_tok_per_s": steady_tok_s,
        "steady_ms_per_step": steady_ms_step,
        "temperature": float(args.temperature),
        "total_s": round(end - t3, 3), "routes": routes_snapshot,
        "speculative_stats": out.speculative,
        "prefetch_stats": dyn_doc.get("prefetch_process_total"),
        "phase_breakdown": breakdown,
        "op_breakdown": op_breakdown,
        **mem_snapshot,
    }


def main(argv: list[str] | None = None) -> int:
    """引数を読み、結果を表示（と `--json` へ保存）する。"""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--manifest-sha256", required=True)
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--dynamic-block", type=int, default=1, help="MLX dynamic store block size (既定 1 = ゼロコピー更新、32 で従来互換)")
    p.add_argument("--fp8-kernel", choices=("on", "off"), default="on")
    p.add_argument("--gdn-kernel", choices=("on", "off"), default="on")
    p.add_argument("--routed-kernel", choices=("on", "off"), default="on",
                   help="block=1 NVFP4 routed MoE 融合 Metal カーネル（既定 on）")
    p.add_argument("--speculative", choices=("auto", "off"), default="auto")
    p.add_argument("--spec-state-capture", action=argparse.BooleanOptionalAction, default=True,
                   help="部分採用時の再 forward を省く状態切替（既定 on）")
    p.add_argument("--expert-prefetch", action=argparse.BooleanOptionalAction, default=True,
                   help="次層 expert の並列先読み（既定 on）")
    p.add_argument("--temperature", type=float, default=0.0, help="サンプリング温度（既定 0.0 = greedy）")
    p.add_argument("--top-k", type=int, default=20, help="temperature > 0 時の top-k（既定 20）")
    p.add_argument("--top-p", type=float, default=0.95, help="temperature > 0 時の top-p（既定 0.95）")
    p.add_argument("--profile", action=argparse.BooleanOptionalAction, default=True,
                   help="bench 実行時のフェーズ別時間内訳を出力する（既定 on）")
    p.add_argument("--profile-ops", action=argparse.BooleanOptionalAction, default=True,
                   help="本計測後に短い追加生成で演算別 GPU 実時間内訳を出力する（既定 on）")
    p.add_argument("--profile-ops-tokens", type=int, default=8,
                   help="演算別 GPU プロファイルの生成トークン数（既定 8）")
    p.add_argument("--procedural", action="store_true")
    p.add_argument("--budget", type=int, default=None, help="P2T の slot 数（既定は Engine の既定 5500。配布の budget と一致させる）")
    p.add_argument("--resident-slots", type=int, default=None, help="RAM 常駐の expert slot 数（省略時は空き RAM から自動算出）")
    p.add_argument("--no-auto-resident", action="store_true", help="空き RAM からの自動常駐枠調整を無効化し全 budget 枠を常駐する")
    p.add_argument("--cache-limit-mb", type=int, default=256, help="MLX Metal allocator cache 上限 MiB（既定 256、負数で無制限）")
    p.add_argument("--allow-legacy-policy", action="store_true", help="旧 5 項目 policy（一律 0.015）の配布で実行する場合に指定")
    p.add_argument("--prompt", default="Write a short Python function that reverses a string, and explain it.")
    p.add_argument("--json", default=None)
    args = p.parse_args(argv)
    result = run(args)
    text = json.dumps(result, ensure_ascii=False, indent=1, default=str)
    print(text)
    if args.json:
        Path(args.json).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
