"""配布物のローカル変換とmetadata-onlyサイズ見積もりCLI。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from vtrino_engine.dist import build, estimate
from vtrino_engine.dist.io import json_bytes, read_json
from vtrino_engine.errors import BlockError


def main() -> int:
    """実変換とmetadata-only見積もりを明確に分け、失敗は非0で返す。"""
    parser = argparse.ArgumentParser(description="Converts locally pinned materials (revision/SHA). Does not download or upload")
    parser.add_argument("--plan", type=Path, help="material allowlist JSON")
    parser.add_argument("--plan-sha256", help="byte SHA256 of the independently saved plan")
    parser.add_argument("--output", type=Path, help="distribution directory")
    parser.add_argument("--buffer-bytes", type=int, default=2**20, help="stream copy buffer limit (default 1MiB, max 64MiB)")
    parser.add_argument("--max-router-bytes", type=int, default=256*2**20, help="router payload limit passed to the A loader (max 512MiB)")
    parser.add_argument("--estimate-config", type=Path, help="Without converting, estimate candidate checkpoint size from the config only")
    args = parser.parse_args()
    try:
        if args.estimate_config is not None:
            if args.plan is not None or args.plan_sha256 is not None or args.output is not None:
                parser.error("estimate and actual conversion arguments cannot be used together")
            result = estimate(read_json(args.estimate_config))
            sys.stdout.buffer.write(json_bytes(result))
            return 2 if result["status"] == "BLOCK" else 0
        if args.plan is None or args.plan_sha256 is None or args.output is None:
            parser.error("conversion requires --plan/--plan-sha256/--output")
        result = build(args.plan, expected_sha256=args.plan_sha256, output=args.output,
                       buffer_bytes=args.buffer_bytes, max_router_bytes=args.max_router_bytes)
        sys.stdout.buffer.write(json_bytes(result))
        return 0
    except (BlockError, ValueError, OSError, KeyError, TypeError, OverflowError) as exc:
        print(f"BLOCK distribution conversion: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
