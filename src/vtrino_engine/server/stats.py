"""serve の実行統計（`GET /v1/vtrino/stats`）と `vtrino top` の表示（U3、Strata の terminal monitor を参考）。

統計は request の終わりに 1 件ずつ記録する（生成の時間・最初の差分までの時間・token 数・KV の再利用・動的 cache の hit 率）。値は観測だけで
生成には触れない。`vtrino top` は stats を一定間隔で読み、端末に表として出す（curses は使わず、画面の消去は ANSI の escape だけ）。
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import asdict, dataclass
from typing import Any

SCHEMA = "vtrino.stats.v1"
RECENT = 32


@dataclass(frozen=True)
class RequestRecord:
    """1 request の観測（終端後に記録）。"""

    request_id: str
    api: str
    status: str
    prompt_tokens: int
    completion_tokens: int
    seconds: float
    first_delta_seconds: float | None
    kv_path: str | None
    kv_reused_tokens: int | None
    hit_rate: float | None
    finished_at: float
    prefill_tokens: int | None = None
    prefill_seconds: float | None = None

    @property
    def tokens_per_second(self) -> float | None:
        """生成 token / (全体 − 最初の差分まで)。最初の差分が無い・0 秒なら None。"""
        if self.first_delta_seconds is None:
            return None
        span = self.seconds - self.first_delta_seconds
        return (self.completion_tokens / span) if span > 0 else None

    @property
    def prefill_tokens_per_second(self) -> float | None:
        """実際に新規 prefill した token 数 / prefill 所要時間（KV 再利用分は除く）。"""
        tokens = (
            self.prefill_tokens
            if self.prefill_tokens is not None
            else max(0, self.prompt_tokens - (self.kv_reused_tokens or 0))
        )
        span = self.prefill_seconds if self.prefill_seconds is not None else self.first_delta_seconds
        if tokens <= 0 or span is None or span <= 0:
            return None
        return tokens / span


class ServerStats:
    """serve の統計（thread 安全）。直近 RECENT 件と累計を持つ。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.started = time.time()
        self.recent: deque[RequestRecord] = deque(maxlen=RECENT)
        self.totals = {"requests": 0, "ok": 0, "failed": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def record(self, rec: RequestRecord) -> None:
        with self._lock:
            self.recent.append(rec)
            self.totals["requests"] += 1
            self.totals["ok" if rec.status == "ok" else "failed"] += 1
            self.totals["prompt_tokens"] += rec.prompt_tokens
            self.totals["completion_tokens"] += rec.completion_tokens

    def document(self, *, engine_failure: str | None, memory: dict[str, Any] | None) -> dict[str, Any]:
        with self._lock:
            recent = [
                {
                    **asdict(r),
                    "tokens_per_second": r.tokens_per_second,
                    "prefill_tokens_per_second": r.prefill_tokens_per_second,
                }
                for r in self.recent
            ]
            totals = dict(self.totals)
        return {"schema": SCHEMA, "uptime_seconds": round(time.time() - self.started, 1), "engine_failure": engine_failure,
                "totals": totals, "recent": recent, "memory": memory}


def _fmt(value: Any, spec: str, empty: str = "-") -> str:
    return empty if value is None else format(value, spec)


def _prefill_tps(r: dict[str, Any]) -> float | None:
    """stats レコードから prefill tok/s を取り出す（旧 JSON 互換フォールバック付き）。"""
    val = r.get("prefill_tokens_per_second")
    if isinstance(val, (int, float)):
        return float(val)
    tokens = r.get("prefill_tokens")
    if not isinstance(tokens, int):
        prompt = r.get("prompt_tokens")
        reused = r.get("kv_reused_tokens") or 0
        tokens = max(0, int(prompt) - int(reused)) if isinstance(prompt, int) else 0
    span = r.get("prefill_seconds")
    if not isinstance(span, (int, float)):
        span = r.get("first_delta_seconds")
    if tokens > 0 and isinstance(span, (int, float)) and span > 0:
        return tokens / float(span)
    return None


def render(doc: dict[str, Any]) -> str:
    """stats の文書を端末向けの表にする（vtrino top の 1 画面）。"""
    head = (f"Vtrino-Engine  uptime {doc['uptime_seconds']:.0f}s  requests {doc['totals']['requests']} "
            f"(ok {doc['totals']['ok']}, failed {doc['totals']['failed']})")
    lines = [head]
    if doc.get("engine_failure"):
        lines.append(f"ENGINE FAILED: {doc['engine_failure']}")
    mem = doc.get("memory") or {}
    if mem:
        lines.append("memory  " + "  ".join(f"{k} {v / 2**30:.2f}GiB" for k, v in mem.items() if isinstance(v, (int, float))))
    lines.append("")
    lines.append(f"{'request':<14}{'api':<10}{'status':<8}{'prompt':>8}{'out':>7}{'prefill':>9}{'decode':>8}{'ttft':>7} {'kv':>17}{'hit':>6}")
    for r in reversed(doc.get("recent", [])[-12:]):
        kv = r.get("kv_path") or "-"
        if r.get("kv_reused_tokens"):
            kv = f"{kv}+{r['kv_reused_tokens']}"
        lines.append(f"{r['request_id'][-12:]:<14}{r['api']:<10}{r['status']:<8}{r['prompt_tokens']:>8}{r['completion_tokens']:>7}"
                     f"{_fmt(_prefill_tps(r), '.1f'):>9}{_fmt(r.get('tokens_per_second'), '.1f'):>8}"
                     f"{_fmt(r.get('first_delta_seconds'), '.1f'):>7} {kv:>17}"
                     f"{_fmt(r.get('hit_rate'), '.2f'):>6}")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    """stats を一定間隔で読んで表示する。--once は 1 回だけ。届かない時は理由を出して非 0。"""
    parser = argparse.ArgumentParser(prog="vtrino top", description="Watch the running server (speed, cache, memory, requests)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18085)
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args(argv)
    url = f"http://{args.host}:{args.port}/v1/vtrino/stats"
    try:
        while True:
            try:
                with urllib.request.urlopen(url, timeout=5) as res:
                    doc = json.loads(res.read())
            except (urllib.error.URLError, OSError, ValueError) as exc:
                print(f"BLOCK cannot read {url}: {exc}")
                return 2
            screen = render(doc)
            if args.once:
                print(screen)
                return 0
            print("\x1b[2J\x1b[H" + screen, flush=True)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        return 0


__all__ = ["RequestRecord", "ServerStats", "main", "render"]
