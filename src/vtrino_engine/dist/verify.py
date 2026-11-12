"""配布ディレクトリの全file・parameter・offset・loader検証CLI。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from vtrino_engine.dist import verify
from vtrino_engine.dist.io import json_bytes
from vtrino_engine.errors import BlockError


def main() -> int:
    """外部manifest SHAを必須にし、検証失敗を非0で返す。"""
    parser = argparse.ArgumentParser(description="Verifies the distribution on CPU. This is not proof of GPU startup")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--manifest-sha256", required=True, help="byte SHA256 of the independently held manifest")
    parser.add_argument("--max-router-bytes", type=int, default=256*2**20)
    args = parser.parse_args()
    try:
        result = verify(args.directory, manifest_sha256=args.manifest_sha256, max_router_bytes=args.max_router_bytes)
        sys.stdout.buffer.write(json_bytes(result))
        return 0
    except (BlockError, ValueError, OSError, KeyError, TypeError, OverflowError) as exc:
        print(f"BLOCK distribution verification: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
