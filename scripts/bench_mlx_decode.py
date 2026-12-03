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
    return {"max_rss_bytes": int(rss), "mlx_peak_bytes": int(mx.get_peak_memory())}


def run(args: argparse.Namespace) -> dict[str, Any]:
    """配布を読み、warm の後に 1 回の generate を測って結果の dict を返す。"""
    t0 = time.perf_counter()
    backend = MLXBackend(fp8_kernel=args.fp8_kernel == "on", gdn_kernel=args.gdn_kernel == "on")
    config_kwargs: dict[str, Any] = {"speculative": None if args.speculative == "off" else SPECULATIVE_AUTO}
    if args.budget is not None:
        config_kwargs["p2t_budget_slots"] = args.budget
    eng = Engine.from_distribution(Path(args.root), manifest_sha256=args.manifest_sha256, config=EngineConfig(**config_kwargs),
                                   backend=backend, procedural_routed=args.procedural)
    load_s = time.perf_counter() - t0
    messages = [{"role": "user", "content": args.prompt}]
    t1 = time.perf_counter()
    eng.generate(messages, sampling=GREEDY, max_tokens=4, stop=(), request_id="warm")
    warm_s = time.perf_counter() - t1
    # on_delta は文字列の区切りでまとめて呼ばれることがあるので使わない。1 token と N token の 2 回の差で decode を出す。
    t2 = time.perf_counter()
    eng.generate(messages, sampling=GREEDY, max_tokens=1, stop=(), request_id="bench-1")
    one_s = time.perf_counter() - t2
    t3 = time.perf_counter()
    out = eng.generate(messages, sampling=GREEDY, max_tokens=args.tokens, stop=(), request_id="bench")
    end = time.perf_counter()
    n = len(out.generated)
    decode_s = (end - t3) - one_s
    return {
        "root": str(args.root), "fp8_kernel": args.fp8_kernel, "gdn_kernel": args.gdn_kernel, "speculative": args.speculative, "procedural": args.procedural,
        "load_s": round(load_s, 2), "warm_s": round(warm_s, 2), "prompt_tokens": len(out.prompt_ids), "generated": n,
        "first_output_s": round(one_s, 3), "prefill_tok_per_s": round(len(out.prompt_ids) / one_s, 1),
        "decode_tok_per_s": None if n < 2 or decode_s <= 0 else round((n - 1) / decode_s, 3),
        "total_s": round(end - t3, 3), "routes": dict(backend.route_counts),
        "speculative_stats": out.speculative, **_peak_bytes(),
    }


def main(argv: list[str] | None = None) -> int:
    """引数を読み、結果を表示（と `--json` へ保存）する。"""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--manifest-sha256", required=True)
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--fp8-kernel", choices=("on", "off"), default="on")
    p.add_argument("--gdn-kernel", choices=("on", "off"), default="off")
    p.add_argument("--speculative", choices=("auto", "off"), default="auto")
    p.add_argument("--procedural", action="store_true")
    p.add_argument("--budget", type=int, default=None, help="P2T の slot 数（既定は Engine の既定 5500。配布の budget と一致させる）")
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
