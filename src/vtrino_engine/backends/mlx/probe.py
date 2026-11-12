"""MLX の作業領域（一時的な peak）を実寸法で測る probe（方針 A'、2026-11-12 ユーザー決定）。

目的: 容量計画の予約（workspace 1.0 GiB など）を実測で詰め、32GiB 機で pool 全部常駐が入るかを判断する。
- 実寸法（hidden 2560・HC 4・GDN/QSA・PLE・top-10・中間 640）で数層だけの合成重みを作る（層は順に計算するので
  作業領域は層数で増えない）。expert 数・語彙・N-gram 表は作業領域に効かないので縮める（読み出すのは選んだ行・expert だけ）。
- prefill を chunk ごとに流し、各 forward の前後で `mx.get_peak_memory()` を測り、常駐（重み・state）を引いた差を出す。
- 測るのは現在の MLX backend（正しさの版）の値。Metal kernel を入れたら測り直す。

使い方: `python -m vtrino_engine.backends.mlx.probe [--layers 4] [--context 2048] [--chunk 256] [--decode 8]`
出力は 1 行の JSON（英語）。
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import time
from dataclasses import replace
from typing import Any

import mlx.core as mx
import numpy as np

from vtrino_engine.backends.base import Geometry
from vtrino_engine.backends.mlx.backend import MLXBackend
from vtrino_engine.backends.mlx.resident import MLXResidentPool
from vtrino_engine.backends.reference.synthetic import synthetic_model
from vtrino_engine.model.executor import Executor
from vtrino_engine.model.pool import TwoPhasePool, full_diff_loader
from vtrino_engine.routed.shared_slot import SharedStore

GIB = 2**30
# 処理ごとの計測（`--profile`）の分類。Executor が呼ぶ backend の操作だけを数える（内部の入れ子は外側の操作に含める）。
_PROFILED = frozenset({"embedding", "hc_expand", "hc_mix", "hc_combine", "hc_mean", "add", "rows", "gdn", "qsa_project",
                       "kv_append", "qsa_index", "qsa_attention", "ple", "observe", "route", "routed_moe", "shared_expert",
                       "linear"})


def _category(name: str, args: tuple[Any, ...]) -> str:
    """操作名 → 計測の分類。linear は重みの名前で分ける（lm_head・router・QSA の出力射影）。"""
    if name == "linear":
        weight = str(args[2]) if len(args) > 2 else ""
        if weight.startswith("lm_head"):
            return "lm_head"
        if weight.endswith("mlp.gate.weight"):
            return "routing_gate"
        if "o_proj" in weight:
            return "qsa_o_proj"
        return "linear_other"
    if name.startswith("hc_") or name == "add":
        return "hc" if name != "add" else "residual_add"
    return {"embedding": "embedding", "gdn": "gdn", "qsa_project": "qsa_project", "kv_append": "kv_append",
            "qsa_index": "qsa_index", "qsa_attention": "qsa_attention", "ple": "ple", "observe": "routing",
            "route": "routing", "routed_moe": "routed", "shared_expert": "shared", "rows": "rows"}[name]


def _sync(value: Any) -> None:
    """操作の結果を評価して、その操作の時間と作業領域を切り分ける（計測の時だけ使う）。"""
    if isinstance(value, mx.array):
        mx.eval(value)
    elif isinstance(value, (tuple, list)):
        for v in value:
            _sync(v)
    elif hasattr(value, "ids") and hasattr(value, "weights"):
        _sync(value.ids)
        _sync(value.weights)


class _Profiler:
    """backend の操作を 1 つずつ時間と作業領域の peak で数える（`--profile`）。

    計測のために操作ごとに評価するので、総時間は計測なしより長い（内訳の比率を見るための道具）。
    """

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.seconds: dict[str, float] = {}
        self.calls: dict[str, int] = {}
        self.peak_bytes: dict[str, int] = {}
        # forward 全体の絶対 peak（各操作の開始で reset されるため、forward 末尾の get_peak_memory() は最後の操作だけを表す）。
        self.max_abs_peak = 0

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._inner, name)
        if name not in _PROFILED:
            return attr

        def timed(*args: Any, **kwargs: Any) -> Any:
            key = _category(name, args)
            before = mx.get_active_memory()
            mx.reset_peak_memory()
            t0 = time.perf_counter()
            out = attr(*args, **kwargs)
            _sync(out)
            self.max_abs_peak = max(self.max_abs_peak, mx.get_peak_memory())
            dt = time.perf_counter() - t0
            self.seconds[key] = self.seconds.get(key, 0.0) + dt
            self.calls[key] = self.calls.get(key, 0) + 1
            self.peak_bytes[key] = max(self.peak_bytes.get(key, 0), mx.get_peak_memory() - before)
            return out

        return timed

    def report(self) -> dict[str, dict[str, float | int]]:
        """分類ごとの合計秒（小数 3 桁）・呼出し回数・作業領域の最大 GiB（小数 3 桁）。秒の大きい順。"""
        rows = sorted(self.seconds, key=lambda k: -self.seconds[k])
        return {k: {"seconds": round(self.seconds[k], 3), "calls": self.calls[k],
                    "peak_gib": round(self.peak_bytes[k] / GIB, 3)} for k in rows}


def probe_geometry(layers: int, experts: int, vocab: int) -> Geometry:
    """実寸法の Geometry から、作業領域に効かない次元（層数・expert 数・語彙・N-gram 表）だけを縮める。"""
    real = Geometry()
    if layers % 4 or layers < 4:
        raise ValueError("layers must be a positive multiple of 4 (to include a QSA layer)")
    if experts < real.top_k:
        raise ValueError("experts must be at least top_k")
    return replace(real, layers=layers, experts=experts, vocab=vocab, ngram_base=13, vocab_divisor=8, eos=vocab - 1)


def run(layers: int, context: int, chunk: int, decode: int, experts: int, vocab: int, seed: int,
        routed: str = "resident", profile: bool = False) -> dict[str, object]:
    """合成重みで prefill（chunk ごと）と decode を流し、作業領域の peak を測る。

    routed="resident": routed expert を MLX 常駐の置き場へ写す（第3段の経路）。routed="dict": 従来の torch dict から毎回複写。
    profile=True: 操作ごとの時間と作業領域を `profile` に入れる（操作ごとに評価するので、総時間は計測なしより長い）。
    """
    if routed not in ("resident", "dict"):
        raise ValueError("routed must be resident or dict")
    cfg = probe_geometry(layers, experts, vocab)
    # 測定中の Mac を swap させない: MLX の buffer cache を小さく保ち、MLX へ写した後の torch の重みを解放する。
    mx.set_cache_limit(64 * 2**20)
    backend = MLXBackend()
    model = synthetic_model(cfg, seed=seed)
    weights, kept = backend.place_weights(model.weights)
    for name in [n for n in model.weights if n not in kept]:
        del model.weights[name]
    gc.collect()
    allowed = tuple(tuple(range(cfg.experts)) for _ in range(cfg.layers))
    if routed == "resident":
        store = SharedStore(slots=cfg.layers * cfg.experts, layers=cfg.layers, experts=cfg.experts, min_k=cfg.top_k)
        resident = MLXResidentPool(store, lambda layer, expert: model.experts[layer][expert])
        resident.switch(np.ones((cfg.layers, cfg.experts), dtype=bool))
        experts_view: Any = {layer: resident.layer(layer) for layer in range(cfg.layers)}
        model.experts.clear()  # 常駐の後は torch 側の expert を持たない（二重持ちを作らない）
        gc.collect()
        pool = TwoPhasePool(allowed, lambda _m: allowed, cfg.layers, resident.pool_loader, cfg.experts)
    else:
        experts_view = model.experts
        pool = TwoPhasePool(allowed, lambda _m: allowed, cfg.layers, full_diff_loader, cfg.experts)
    prof = _Profiler(backend) if profile else None
    exec_backend: Any = prof if prof is not None else backend
    ex = Executor(exec_backend, cfg, weights, experts_view, pool, model.kv_scale, "probe")
    mx.eval(*[v for v in weights.values() if isinstance(v, mx.array)])
    resident0 = mx.get_active_memory()
    tokens = [(i * 7919 + 13) % (cfg.vocab - 1) for i in range(context + decode)]
    chunk_peaks: list[int] = []
    t0 = time.perf_counter()
    def _forward_peak(before: int) -> int:
        """forward の絶対 peak から before を引く。profile 時は各操作の peak の最大も含める（末尾の get_peak は最後の操作だけ）。"""
        peak = mx.get_peak_memory()
        if prof is not None:
            peak = max(peak, prof.max_abs_peak)
        return peak - before

    for start in range(0, context, chunk):
        before = mx.get_active_memory()
        mx.reset_peak_memory()
        if prof is not None:
            prof.max_abs_peak = 0
        out = ex.forward(tuple(tokens[start:start + chunk]), phase="prefill", last_only=True)
        mx.eval(out.logits)
        chunk_peaks.append(_forward_peak(before))
        mx.clear_cache()
    prefill_s = time.perf_counter() - t0
    decode_peaks: list[int] = []
    t1 = time.perf_counter()
    for i in range(decode):
        before = mx.get_active_memory()
        mx.reset_peak_memory()
        if prof is not None:
            prof.max_abs_peak = 0
        out = ex.forward((tokens[context + i],), phase="decode")
        mx.eval(out.logits)
        decode_peaks.append(_forward_peak(before))
        mx.clear_cache()
    decode_s = time.perf_counter() - t1
    report: dict[str, object] = {
        "device": mx.device_info().get("device_name", platform.machine()),
        "mlx": getattr(mx, "__version__", "unknown"),
        "geometry": {"layers": cfg.layers, "hidden": cfg.hidden, "experts": cfg.experts, "vocab": cfg.vocab},
        "context": context, "chunk": chunk, "decode": decode, "routed": routed,
        "resident_before_gib": round(resident0 / GIB, 3),
        "resident_after_gib": round(mx.get_active_memory() / GIB, 3),
        "prefill_chunk_workspace_peak_gib": round(max(chunk_peaks) / GIB, 3),
        "prefill_chunk_workspace_last_gib": round(chunk_peaks[-1] / GIB, 3),
        "decode_workspace_peak_gib": round(max(decode_peaks) / GIB, 3) if decode_peaks else None,
        "prefill_seconds": round(prefill_s, 1), "decode_seconds": round(decode_s, 1),
        "note": "workspace = peak minus active memory before each forward; measured on the correctness MLX backend",
    }
    if prof is not None:
        report["profile"] = prof.report()
    return report


def main(argv: list[str] | None = None) -> int:
    """CLI。結果を 1 行の JSON で出す。"""
    p = argparse.ArgumentParser(prog="python -m vtrino_engine.backends.mlx.probe",
                                description="Measure the MLX workspace peak at real hidden dimensions (synthetic weights)")
    p.add_argument("--layers", type=int, default=4, help="number of layers (multiple of 4; includes one QSA layer per 4)")
    p.add_argument("--context", type=int, default=2048, help="prefill tokens")
    p.add_argument("--chunk", type=int, default=256, help="prefill chunk tokens")
    p.add_argument("--decode", type=int, default=8, help="decode steps after prefill")
    p.add_argument("--experts", type=int, default=32, help="routed experts per layer (only top-10 are computed)")
    p.add_argument("--vocab", type=int, default=32768, help="vocabulary size (logits are computed for the last row only)")
    p.add_argument("--seed", type=int, default=20261112)
    p.add_argument("--routed", choices=("resident", "dict"), default="resident",
                   help="resident: routed expert kept in MLX (gather_qmm); dict: copy the torch expert per call (previous path)")
    p.add_argument("--profile", action="store_true",
                   help="per-operation time and workspace peak (evaluates each op, so total time is larger than without)")
    a = p.parse_args(argv)
    print(json.dumps(run(a.layers, a.context, a.chunk, a.decode, a.experts, a.vocab, a.seed, a.routed, a.profile)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
