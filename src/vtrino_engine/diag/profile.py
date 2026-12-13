"""decode の時間の内訳を、動いている Engine（serve を含む）で取る診断（E-H17）。値・呼出し順は変えない。

使い方: `session = start(engine, mode=...)` → 何回か generate → `report = stop(session)`。serve では
`POST /v1/vtrino/profile/start {"mode": ...}` と `POST /v1/vtrino/profile/stop`。

mode:
- `layers`: 層の演算・P2T の routing・expert の読込み・標本化などを class の関数ごとに包み、回数と合計の時間を数える。
  CUDA では各呼出しの前後で同期する（GPU の時間をその呼出しに帰属させる）。そのため wall は包まない時より大きい。
  包みは入れ子になる（例 `routed_moe_hybrid` は `two_tier_routed` を含む）。各 label の時間はその呼出しの中の全部。
- `wall`: 同期を足さずに forward の wall だけを数える（包みの影響を受けない速さの値）。
- `cprofile`: 生成の thread の Python の関数を cProfile で数える（同期は足さない）。

既存の toy 用の計測（`scripts/gpu_check_ea.py` の `stage_decode_layers`・`stage_decode_profile`）と同じ包み方を、
実配布の serve でも使えるように切り出したもの。
"""

from __future__ import annotations

import cProfile
import pstats
import statistics
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from vtrino_engine.errors import BlockError

SCHEMA = "vtrino.profile.v1"
MODES = ("layers", "wall", "cprofile", "cuda")
_LOCK = threading.Lock()
_ACTIVE: list[Session] = []


@dataclass
class Session:
    """開いている計測 1 回分（包んだ関数の元・集計）。"""

    mode: str
    sync: Callable[[], None]
    restore: list[tuple[type, str, Any]] = field(default_factory=list)
    labels: dict[str, list[float]] = field(default_factory=dict)
    forwards: dict[str, list[float]] = field(default_factory=dict)
    profiles: list[cProfile.Profile] = field(default_factory=list)
    cuda_kernels: list[dict[str, Any]] = field(default_factory=list)
    started: float = field(default_factory=time.perf_counter)
    counters: dict[str, Any] = field(default_factory=dict)  # 開始時の backend の観測の counter（E-H18 M2・M3）
    backend: Any = None
    depth: threading.local = field(default_factory=threading.local)


def _targets() -> list[tuple[type, str, str]]:
    """包む (class, 関数名, label)。class に定義がある関数だけを包む（継承元を二重に包まない）。"""
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
    from vtrino_engine.backends.torch_device.device_dynamic import DeviceDynamicRouting
    from vtrino_engine.backends.torch_device.device_routing import DeviceLRU
    from vtrino_engine.backends.torch_device.device_slots import DeviceSlotMirror
    from vtrino_engine.engine import Engine
    from vtrino_engine.model.executor import Executor
    from vtrino_engine.routed.dynamic import SourceDynamicResident
    from vtrino_engine.routed.dynamic_runtime import DynamicRouting

    out: list[tuple[type, str, str]] = []
    for name in ("gdn", "qsa_project", "qsa_index", "qsa_attention", "kv_append", "hc_mix", "hc_combine", "shared_expert",
                 "linear", "host_rows", "routed_moe_hybrid", "_two_tier_routed", "_cpu_ram_pairs",
                 "_staged_ram_pairs", "_device_routed_planned", "_device_routed_fused", "begin_gpu_turn", "observe_mass",
                 "observe_stack_host", "finite_flush", "finite_flush_with"):
        out.append((TorchDeviceBackend, name, name.lstrip("_")))
    for cls in (DynamicRouting, DeviceDynamicRouting):
        prefix = "device_" if cls is DeviceDynamicRouting else ""
        for name in ("route_layer", "route_block_layer", "begin_block", "commit_block", "discard_block", "await_loads",
                     "await_block_loads", "block_layers", "resolve_forward"):
            out.append((cls, name, prefix + name))
    out.append((DeviceLRU, "push", "device_lru_push"))
    out.append((DeviceLRU, "order", "device_lru_pull"))
    out.append((DeviceSlotMirror, "retier", "retier"))
    out.append((DeviceSlotMirror, "issue", "slot_issue"))
    out.append((SourceDynamicResident, "_read", "expert_read"))
    out.append((Executor, "_flush_observe", "observe_flush"))
    out.append((Engine, "_choose", "sample"))
    return [(c, n, label) for c, n, label in out if n in c.__dict__]


def _sync_for(engine: Any) -> Callable[[], None]:
    """engine の device が CUDA なら同期の関数、それ以外は何もしない関数。"""
    device = getattr(getattr(engine, "backend", None), "device", None)
    if getattr(device, "type", None) == "cuda":
        import torch

        return lambda: torch.cuda.synchronize(device)
    return lambda: None


def _wrap(session: Session, cls: type, name: str, label: str, *, synced: bool) -> None:
    """cls.name を計測で包む（戻り値・例外はそのまま）。"""
    real = cls.__dict__[name]

    def timed(*args: Any, **kwargs: Any) -> Any:
        if synced:
            session.sync()
        t0 = time.perf_counter()
        try:
            return real(*args, **kwargs)
        finally:
            if synced:
                session.sync()
            session.labels.setdefault(label, []).append(time.perf_counter() - t0)

    timed.__wrapped__ = real  # type: ignore[attr-defined]
    session.restore.append((cls, name, real))
    setattr(cls, name, timed)


def _wrap_forward(session: Session, *, synced: bool) -> None:
    """Executor.forward・forward_verify の wall を phase ごとに数える（decode は 1 token の forward）。"""
    from vtrino_engine.model.executor import Executor

    for name in ("forward", "forward_verify"):
        if name not in Executor.__dict__:
            continue
        real = Executor.__dict__[name]

        def timed(self: Any, tokens: Any, *args: Any, _real: Any = real, _name: str = name, **kwargs: Any) -> Any:
            if synced:
                session.sync()
            t0 = time.perf_counter()
            try:
                return _real(self, tokens, *args, **kwargs)
            finally:
                if synced:
                    session.sync()
                phase = kwargs.get("phase", "verify" if _name == "forward_verify" else "?")
                key = f"{phase}:{len(tokens)}" if phase != "prefill" else "prefill"
                session.forwards.setdefault(key, []).append(time.perf_counter() - t0)

        session.restore.append((Executor, name, real))
        setattr(Executor, name, timed)


def _wrap_generate(session: Session, engine: Any) -> None:
    """Engine.generate を、その thread だけ cProfile で数える形に包む（cprofile の mode）。"""
    cls = type(engine)
    real = cls.__dict__.get("generate")
    if real is None:
        raise BlockError("BLOCK engine class has no generate to profile")

    def profiled(self: Any, *args: Any, **kwargs: Any) -> Any:
        prof = cProfile.Profile()
        prof.enable()
        try:
            return real(self, *args, **kwargs)
        finally:
            prof.disable()
            session.profiles.append(prof)

    session.restore.append((cls, "generate", real))
    cls.generate = profiled


def _wrap_generate_cuda(session: Session, engine: Any) -> None:
    """Engine.generate を生成スレッド上で CUPTI CUDA profiler に包む（cuda mode）。"""
    import torch

    cls = type(engine)
    real = cls.__dict__.get("generate")
    if real is None:
        raise BlockError("BLOCK engine class has no generate to profile")

    def profiled(self: Any, *args: Any, **kwargs: Any) -> Any:
        acts = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=acts) as prof:
            out = real(self, *args, **kwargs)
            session.sync()
        rows: list[dict[str, Any]] = []
        for evt in prof.key_averages():
            dev_us = float(getattr(evt, "self_device_time_total", 0.0) or getattr(evt, "self_cuda_time_total", 0.0))
            if dev_us <= 0.0:
                continue
            rows.append({
                "kernel": str(evt.key),
                "calls": int(evt.count),
                "device_ms": round(dev_us / 1000.0, 3),
                "avg_us": round(dev_us / max(int(evt.count), 1), 2),
            })
        rows.sort(key=lambda r: -float(r["device_ms"]))
        session.cuda_kernels = rows[:50]
        return out

    session.restore.append((cls, "generate", real))
    cls.generate = profiled


def _counters(backend: Any) -> dict[str, Any]:
    """backend の観測の counter の写し（2 段 cache の段ごとの expert 数・位置、RAM 段の C kernel の bytes と時間）。無ければ空。"""
    import copy

    out: dict[str, Any] = {}
    for name in ("tier_by_rows", "ram_tier_kernel_stats", "read_counts"):
        value = getattr(backend, name, None)
        if isinstance(value, dict):
            out[name] = copy.deepcopy(value)
    hs = getattr(backend, "_handshake", None)
    stats_fn = getattr(hs, "stats", None) if hs is not None else None
    if callable(stats_fn):
        out["handshake"] = {k: float(v) for k, v in stats_fn().items()}
    return out


def _delta(now: Any, then: Any) -> Any:
    """入れ子の dict の数値の差。"""
    if isinstance(now, dict):
        return {k: _delta(v, then.get(k, 0) if isinstance(then, dict) else 0) for k, v in now.items()}
    return now - then


def _derived(delta: dict[str, Any]) -> dict[str, Any]:
    """差分から g（GPU 段の割合）・u（位置あたりの expert の種類 / 10）・C kernel の実効帯域を出す（分母 0 は None）。"""
    out: dict[str, Any] = {}
    for key, b in (delta.get("tier_by_rows") or {}).items():
        experts = b["gpu"] + b["ram"]
        out[key] = {"gpu_fraction": (b["gpu"] / experts) if experts else None,
                    "experts_per_position_over_top10": (experts / (10 * b["positions"])) if b["positions"] else None,
                    "calls": b["calls"], "positions": b["positions"]}
    k = delta.get("ram_tier_kernel_stats") or {}
    if k:
        out["ram_tier_kernel"] = {"calls": k["calls"], "experts": k["experts"], "gb": k["bytes"] / 1e9, "seconds": k["seconds"],
                                  "gb_per_s": (k["bytes"] / 1e9 / k["seconds"]) if k["seconds"] else None}
    return out


def start(engine: Any, *, mode: str) -> Session:
    """計測を始める。同時に 1 つだけ（開いていれば BLOCK）。mode が未知なら BLOCK。"""
    if mode not in MODES:
        raise BlockError(f"BLOCK profile mode must be one of {MODES}: {mode!r}")
    with _LOCK:
        if _ACTIVE:
            raise BlockError("BLOCK a profile session is already active (stop it first)")
        backend = getattr(engine, "backend", None)
        session = Session(mode=mode, sync=_sync_for(engine), counters=_counters(backend), backend=backend)
        try:
            if mode == "layers":
                for cls, name, label in _targets():
                    _wrap(session, cls, name, label, synced=True)
                _wrap_forward(session, synced=True)
            elif mode == "wall":
                _wrap_forward(session, synced=False)
            elif mode == "cuda":
                _wrap_forward(session, synced=False)
                _wrap_generate_cuda(session, engine)
            else:
                _wrap_forward(session, synced=False)
                _wrap_generate(session, engine)
        except BaseException:
            _restore(session)
            raise
        _ACTIVE.append(session)
        return session


def _restore(session: Session) -> None:
    """包んだ順の逆に元へ戻す。"""
    for cls, name, real in reversed(session.restore):
        setattr(cls, name, real)
    session.restore.clear()


def _summary(values: list[float]) -> dict[str, float | int]:
    """回数・合計・平均・中央値（ms）。"""
    return {"calls": len(values), "total_ms": round(sum(values) * 1e3, 3), "mean_ms": round(statistics.fmean(values) * 1e3, 3),
            "median_ms": round(statistics.median(values) * 1e3, 3)}


def _top(stats: pstats.Stats, key: str, limit: int) -> list[dict[str, Any]]:
    """pstats の上位（関数・回数・自身の時間・累積の時間）。"""
    rows = []
    entries = stats.stats  # type: ignore[attr-defined]
    for func, (cc, nc, tt, ct, _callers) in sorted(entries.items(), key=lambda kv: kv[1][3 if key == "cumulative" else 2], reverse=True)[:limit]:
        filename, line, name = func
        rows.append({"function": f"{filename.split('src/')[-1]}:{line}({name})", "calls": int(nc), "primitive_calls": int(cc),
                     "tottime_ms": round(tt * 1e3, 3), "cumtime_ms": round(ct * 1e3, 3)})
    return rows


def stop(session: Session) -> dict[str, Any]:
    """計測を止めて元の関数へ戻し、report を返す。"""
    with _LOCK:
        if session not in _ACTIVE:
            raise BlockError("BLOCK this profile session is not active")
        _restore(session)
        _ACTIVE.remove(session)
    # decode の forward: forward(phase="decode") があればそれ、無ければ検証 forward（投機の block の大きさ別、"verify:<B>"）を合わせる
    # （入れ子の二重計上をしない。2026-11-29 実機: 投機 block 4 では "verify:4" だけが出て、"verify:1" を探して 0 件になっていた）
    decode = [v for k, vs in session.forwards.items() if k.startswith("decode:") for v in vs]
    if not decode:
        decode = [v for k, vs in session.forwards.items() if k.startswith("verify:") for v in vs]
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "mode": session.mode,
        "synced_per_call": session.mode == "layers",
        "seconds": round(time.perf_counter() - session.started, 3),
        "forwards": {k: _summary(v) for k, v in sorted(session.forwards.items())},
        "decode_forwards": {"count": len(decode), **({k: v for k, v in _summary(decode).items() if k != "calls"} if decode else {})},
        "labels": {k: _summary(v) for k, v in sorted(session.labels.items(), key=lambda kv: -sum(kv[1]))},
        "note": ("layers: each wrapped call is synchronized before/after on CUDA and nested labels include their children; "
                 "use mode=wall for undisturbed speed"),
    }
    delta = _delta(_counters(session.backend), session.counters)
    report["backend_counters"] = delta
    report["tiers"] = _derived(delta)
    if session.mode == "cuda":
        report["cuda_kernels"] = session.cuda_kernels
    if session.mode == "cprofile":
        if not session.profiles:
            report["top_cumulative"] = []
            report["top_tottime"] = []
        else:
            stats = pstats.Stats(session.profiles[0])
            for prof in session.profiles[1:]:
                stats.add(prof)
            report["top_cumulative"] = _top(stats, "cumulative", 60)
            report["top_tottime"] = _top(stats, "tottime", 60)
    return report


def active() -> Session | None:
    """開いている計測（無ければ None）。"""
    with _LOCK:
        return _ACTIVE[0] if _ACTIVE else None


__all__ = ["MODES", "SCHEMA", "Session", "active", "start", "stop"]
