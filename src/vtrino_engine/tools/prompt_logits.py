"""実重みの parity 用: 配布物から指定 prompt の位置ごとの logits を取り出す（vtrino-engine 側）。

学生 engine（vLLM、Vtrino-V1-Flash）が同じ request・同じ位置で出す logits と比べるための材料を作る。
- pool は engine と同じ P1s の prefill pool（`Engine._new_pool`）。pool の SHA を出力し、学生側の pool と照合できるようにする。
- prefill を chunk ごとに流し、keep の位置の行だけを FP32 で保存する（全位置×全語彙を持たない）。
- 結果: `<out>/<id>.npz`（positions int64、logits float32 [k, vocab]、prefill_pool bool [48, 512]）と `<out>/summary.json`。

使い方:
  python -m vtrino_engine.tools.prompt_logits --root <配布> --manifest-sha256 <pin> --backend torch --device cuda:0 \\
      --requests requests.json --out <新しい dir>
requests.json: [{"id": "...", "prompt_token_ids": [...], "keep_positions": [...], "effort": "xhigh"}]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from vtrino_engine.errors import BlockError

MAX_KEEP = 4096  # 1 request の保存行の上限（語彙 248,320 × 4096 × 4 B ≈ 4 GB）


def _check_request(item: Any, vocab: int) -> tuple[str, tuple[int, ...], tuple[int, ...], str]:
    """request の形を検査する（id・token・位置・effort）。不正は BLOCK。"""
    if not isinstance(item, dict) or set(item) - {"id", "prompt_token_ids", "keep_positions", "effort"}:
        raise BlockError("BLOCK request must be an object with id, prompt_token_ids, keep_positions, effort")
    rid, tokens, keep, effort = item.get("id"), item.get("prompt_token_ids"), item.get("keep_positions"), item.get("effort", "xhigh")
    if not isinstance(rid, str) or not rid or "/" in rid or rid.startswith("."):
        raise BlockError(f"BLOCK invalid request id: {rid!r}")
    if not isinstance(tokens, list) or not tokens or any(type(t) is not int or not 0 <= t < vocab for t in tokens):
        raise BlockError(f"BLOCK request {rid}: prompt_token_ids must be non-empty token ids within the vocabulary")
    if (not isinstance(keep, list) or not keep or len(keep) > MAX_KEEP or len(set(keep)) != len(keep)
            or any(type(p) is not int or not 0 <= p < len(tokens) for p in keep)):
        raise BlockError(f"BLOCK request {rid}: keep_positions must be unique positions inside the prompt (at most {MAX_KEEP})")
    if not isinstance(effort, str):
        raise BlockError(f"BLOCK request {rid}: effort must be a string")
    return rid, tuple(tokens), tuple(sorted(keep)), effort


def prompt_logits(engine: Any, tokens: tuple[int, ...], keep: tuple[int, ...], effort: str, chunk: int) -> dict[str, Any]:
    """P1s の prefill pool で prompt を chunk ごとに流し、keep の位置の logits（FP32）と pool を返す。"""
    from vtrino_engine.engine import _to_numpy_fp32
    from vtrino_engine.model.executor import Executor

    pool = engine._new_pool(tokens, effort)
    prefill = np.zeros((engine.cfg.layers, engine.cfg.experts), dtype=bool)
    for layer, allowed in enumerate(pool.prefill):
        prefill[layer, list(allowed)] = True
    ex = Executor(engine.backend, engine.cfg, engine.weights, engine.experts, pool, engine.kv_scale, identity="parity")
    wanted = set(keep)
    rows: list[np.ndarray] = []
    positions: list[int] = []
    for start in range(0, len(tokens), chunk):
        part = tokens[start:start + chunk]
        out = ex.forward(part, phase="prefill")
        local = [p - start for p in range(start, start + len(part)) if p in wanted]
        if local:
            logits = _to_numpy_fp32(out.logits)
            if logits.shape[0] != len(part):
                raise BlockError(f"BLOCK forward returned {logits.shape[0]} rows for {len(part)} tokens")
            rows.append(logits[local])
            positions.extend(start + i for i in local)
    return {"positions": np.asarray(positions, np.int64), "logits": np.concatenate(rows).astype(np.float32),
            "prefill_pool": prefill, "pool_sha256": hashlib.sha256(np.packbits(prefill).tobytes()).hexdigest()}


def main(argv: list[str] | None = None) -> int:
    """CLI。配布物を読み、request ごとに npz と summary.json を書く（out は新しい dir）。"""
    p = argparse.ArgumentParser(prog="python -m vtrino_engine.tools.prompt_logits",
                                description="Dump per-position logits from a distribution for real-weight parity checks")
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--manifest-sha256", required=True)
    p.add_argument("--backend", choices=["reference", "torch"], default="torch")
    p.add_argument("--device", default=None, help="cpu or cuda:N (backend=torch only)")
    p.add_argument("--requests", required=True, type=Path)
    # 既定は配布の設計の区切り（EngineConfig の既定 1,680、2026-11-21 案 A）。学生 engine と比べる時はこの既定のまま測る
    p.add_argument("--chunk", type=int, default=1680)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args(argv)
    from vtrino_engine.engine import Engine, EngineConfig

    try:
        if a.out.exists():
            raise BlockError(f"BLOCK output directory already exists: {a.out}")
        if a.chunk < 1:
            raise BlockError("BLOCK chunk must be positive")
        backend: Any = None
        if a.backend == "torch":
            from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
            from vtrino_engine.config import load_settings
            from vtrino_engine.serve import _torch_placement

            if a.device is None:
                raise BlockError("BLOCK backend=torch needs --device")
            # 配置の GPU 段は serve と同じ規則で明示する（TorchDeviceBackend の既定 None に任せない。取りこぼしの検査 E-H15-3 段 2）。
            settings = load_settings(None, {"backend": "torch", "device": a.device})
            placement = _torch_placement(root=a.root, settings=settings, device=a.device)
            backend = TorchDeviceBackend(a.device, gpu_slots=None if placement is None else placement.gpu_slots)
        elif a.device is not None:
            raise BlockError("BLOCK --device is only for backend=torch")
        requests = json.loads(a.requests.read_text(encoding="utf-8"))
        if not isinstance(requests, list) or not requests:
            raise BlockError("BLOCK requests must be a non-empty list")
        t0 = time.perf_counter()
        engine = Engine.from_distribution(a.root, manifest_sha256=a.manifest_sha256, config=EngineConfig(speculative=None), backend=backend)
        load_s = time.perf_counter() - t0
        checked = [_check_request(r, engine.cfg.vocab) for r in requests]
        if len({c[0] for c in checked}) != len(checked):
            raise BlockError("BLOCK duplicate request ids")
        a.out.mkdir(parents=True)
        summary: dict[str, Any] = {"manifest_sha256": a.manifest_sha256, "backend": a.backend, "device": a.device,
                                   "chunk": a.chunk, "load_seconds": round(load_s, 1), "requests": []}
        for rid, tokens, keep, effort in checked:
            t1 = time.perf_counter()
            result = prompt_logits(engine, tokens, keep, effort, a.chunk)
            np.savez(a.out / f"{rid}.npz", positions=result["positions"], logits=result["logits"],
                     prefill_pool=result["prefill_pool"])
            summary["requests"].append({"id": rid, "tokens": len(tokens), "kept": len(keep), "effort": effort,
                                        "pool_sha256": result["pool_sha256"],
                                        "seconds": round(time.perf_counter() - t1, 1)})
        (a.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    except BlockError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps({"out": str(a.out), "requests": len(summary["requests"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
