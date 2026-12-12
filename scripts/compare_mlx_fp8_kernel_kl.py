"""`--mlx-fp8-kernel` の on と off の出力の差（KL・top-1 の一致）を、Engine の実際の経路で測る（E-H18 B）。

使い方（Engine の repo の root で）:
    uv run python scripts/compare_mlx_fp8_kernel_kl.py --root <配布 dir> --manifest-sha256 <SHA> --tokens 64 [--json out.json]

手順（配布と同じ規則: P2T の既定・同じ prompt・greedy）:
1. off の Engine で各 prompt を greedy に生成し、各 step の logits（sample に渡る行）を記録する。
2. off の Engine を捨て、on の Engine で同じ prompt を、1 の token 列を強制して（teacher forcing）流し、各 step の logits を記録する。
3. step ごとに KL(p_off ‖ p_on)（FP64 の softmax）と、top-1 が一致するかを出す。

- RAM は Engine 1 個分（2 個を同時に持たない）。記録する logits は step あたり 語彙×4B（実語彙で約 1MB）。
- 投機は off（`--speculative off`）で測る。kernel が効く 1〜8 行のうち、1 行（decode）の経路を測る。検証 block（2〜8 行）は対象外。
- `--procedural` は手続き生成の routed（合成）。重みが乱数なので品質の判断には使えない（script の動作確認用）。
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from vtrino_engine.backends.base import Sampling
from vtrino_engine.backends.mlx.backend import MLXBackend, as_np
from vtrino_engine.engine import Engine, EngineConfig

GREEDY = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)
DEFAULT_PROMPTS = (
    "Write a short Python function that reverses a string, and explain it.",
    "日本の首都はどこですか。理由も含めて 2 文で答えてください。",
    "Fix the bug: def add(a, b): return a - b",
    "List three differences between TCP and UDP.",
)


def _log_softmax(row: np.ndarray) -> np.ndarray:
    a = row.astype(np.float64)
    m = a.max()
    return a - (m + np.log(np.exp(a - m).sum()))


def _engine(args: argparse.Namespace, on: bool) -> tuple[Engine, MLXBackend]:
    """比べる対象（--target）だけを on/off にした Engine。もう一方の flag は既定のまま。"""
    if args.target == "fp8":
        backend = MLXBackend(fp8_kernel=on)
    else:
        backend = MLXBackend(gdn_kernel=on)
    kwargs: dict[str, Any] = {"speculative": None}
    if args.budget is not None:
        kwargs["p2t_budget_slots"] = args.budget
    eng = Engine.from_distribution(Path(args.root), manifest_sha256=args.manifest_sha256, config=EngineConfig(**kwargs),
                                   backend=backend, procedural_routed=args.procedural)
    return eng, backend


def _run(eng: Engine, backend: MLXBackend, prompt: str, tokens: int, forced: tuple[int, ...] | None,
         request_id: str) -> tuple[tuple[int, ...], list[np.ndarray]]:
    """1 prompt を流し、(sample が返した token 列, 各 step の logits) を返す。forced があればその token を返す（teacher forcing）。

    注: `out.generated` は EOS（`<|im_end|>` 等）を除いた列を返すため、EOS で早期終了した prompt では
    `len(out.generated) == len(rows) - 1` になる。EOS 自体も含めて teacher forcing しないと強制側が
    終了できず 1 step 余分に走ってしまうため、ここでは sample の戻り値列 `sampled` を記録して返す。
    """
    rows: list[np.ndarray] = []
    sampled: list[int] = []
    real_sample = MLXBackend.sample

    def recording(logits: Any, policy: Sampling, history: tuple[int, ...], *, uniform: float) -> int:
        rows.append(np.asarray(as_np(logits), dtype=np.float32).reshape(-1).copy())
        if forced is not None:
            i = len(rows) - 1
            if i >= len(forced):
                raise RuntimeError("forced run produced more steps than the reference run")
            tok = forced[i]
        else:
            tok = real_sample(backend, logits, policy, history, uniform=uniform)
        sampled.append(tok)
        return tok

    backend.sample = recording  # type: ignore[method-assign]
    try:
        eng.generate([{"role": "user", "content": prompt}], sampling=GREEDY, max_tokens=tokens, stop=(),
                     request_id=request_id)
    finally:
        del backend.sample
    return tuple(sampled), rows


def compare(args: argparse.Namespace) -> dict[str, Any]:
    """off で生成・記録し、on で同じ token 列を強制して比べる。"""
    prompts = DEFAULT_PROMPTS if args.prompts is None else tuple(
        line for line in Path(args.prompts).read_text(encoding="utf-8").splitlines() if line.strip())
    eng, backend = _engine(args, on=False)
    reference: list[tuple[tuple[int, ...], list[np.ndarray]]] = []
    for i, prompt in enumerate(prompts):
        reference.append(_run(eng, backend, prompt, args.tokens, None, f"off-{i}"))
    del eng, backend
    gc.collect()
    mx.clear_cache()
    eng, backend = _engine(args, on=True)
    per_prompt: list[dict[str, Any]] = []
    all_kl: list[float] = []
    for i, prompt in enumerate(prompts):
        ids, ref_rows = reference[i]
        got_ids, rows = _run(eng, backend, prompt, args.tokens, ids, f"on-{i}")
        if got_ids != ids or len(rows) != len(ref_rows):
            raise RuntimeError(f"prompt {i}: forced run did not follow the reference tokens")
        kls, top1 = [], []
        for a, b in zip(ref_rows, rows, strict=True):
            la, lb = _log_softmax(a), _log_softmax(b)
            kls.append(float(np.sum(np.exp(la) * (la - lb))))
            top1.append(int(np.argmax(a)) == int(np.argmax(b)))
        first_diff = next((j for j, same in enumerate(top1) if not same), None)
        per_prompt.append({"prompt": i, "steps": len(kls), "kl_mean": float(np.mean(kls)), "kl_max": float(np.max(kls)),
                           "top1_agree": float(np.mean(top1)), "first_top1_diff_step": first_diff,
                           "logits_bit_equal_steps": int(sum(np.array_equal(a, b) for a, b in zip(ref_rows, rows, strict=True)))})
        all_kl.extend(kls)
    return {"root": str(args.root), "target": args.target, "procedural": args.procedural, "tokens": args.tokens, "prompts": len(prompts),
            "kl_mean": float(np.mean(all_kl)), "kl_max": float(np.max(all_kl)), "per_prompt": per_prompt,
            "kernel_calls_on": {k: v for k, v in backend.route_counts.items() if k != "mlx"}}


def main(argv: list[str] | None = None) -> int:
    """引数を読み、結果を表示（と `--json` へ保存）する。"""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--manifest-sha256", required=True)
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--prompts", default=None, help="1 行 1 prompt の text file（既定は内蔵の 4 本）")
    p.add_argument("--target", choices=("fp8", "gdn"), default="fp8", help="on/off を比べる flag（fp8: --mlx-fp8-kernel、gdn: --mlx-gdn-kernel）")
    p.add_argument("--procedural", action="store_true")
    p.add_argument("--budget", type=int, default=None)
    p.add_argument("--json", default=None)
    args = p.parse_args(argv)
    result = compare(args)
    text = json.dumps(result, ensure_ascii=False, indent=1)
    print(text)
    if args.json:
        Path(args.json).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
