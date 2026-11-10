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
    parser = argparse.ArgumentParser(description="revision/SHA固定のローカル材料を変換する。download/uploadは行わない")
    parser.add_argument("--plan", type=Path, help="材料allowlist JSON")
    parser.add_argument("--plan-sha256", help="独立に保存したplanのbyte SHA256")
    parser.add_argument("--output", type=Path, help="配布ディレクトリ")
    parser.add_argument("--buffer-bytes", type=int, default=2**20, help="ストリームcopy buffer上限（既定1MiB、最大64MiB）")
    parser.add_argument("--max-router-bytes", type=int, default=256*2**20, help="A loaderへ渡すrouter payload上限（最大512MiB）")
    parser.add_argument("--estimate-config", type=Path, help="実変換せず、configだけから候補checkpointサイズを計算する")
    args = parser.parse_args()
    try:
        if args.estimate_config is not None:
            if args.plan is not None or args.plan_sha256 is not None or args.output is not None:
                parser.error("見積もりと実変換の引数は併用不可")
            result = estimate(read_json(args.estimate_config))
            sys.stdout.buffer.write(json_bytes(result))
            return 2 if result["status"] == "BLOCK" else 0
        if args.plan is None or args.plan_sha256 is None or args.output is None:
            parser.error("変換には --plan/--plan-sha256/--output が必要")
        result = build(args.plan, expected_sha256=args.plan_sha256, output=args.output,
                       buffer_bytes=args.buffer_bytes, max_router_bytes=args.max_router_bytes)
        sys.stdout.buffer.write(json_bytes(result))
        return 0
    except (BlockError, ValueError, OSError, KeyError, TypeError, OverflowError) as exc:
        print(f"BLOCK 配布変換: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
