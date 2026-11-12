"""配布物と評価 snapshot の non-routed を bit 比較する CLI（CPU のみ・download/upload なし）。

使い方:
  python -m vtrino_engine.dist.parity DIST_DIR --dist-manifest-sha256 SHA --evaluation EVAL_DIR --eval-manifest-sha256 SHA

両方の manifest は、独立に保持した外部 SHA で束縛する（中身だけでは照合しない）。
検査は tensor ごとに streaming し、ピーク RSS（既定の上限 4GiB）を結果に含める。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from vtrino_engine.dist.io import json_bytes
from vtrino_engine.errors import BlockError


def main() -> int:
    """照合結果を JSON で出す。不一致・外部 SHA 不一致は非0で返す。"""
    parser = argparse.ArgumentParser(description="Bit-compare the non-routed tensors of the distribution and the evaluation snapshot on CPU")
    parser.add_argument("dist", type=Path, help="distribution directory")
    parser.add_argument("--dist-manifest-sha256", required=True, help="SHA256 of the independently held distribution manifest")
    parser.add_argument("--evaluation", type=Path, required=True, help="evaluation snapshot directory")
    parser.add_argument("--eval-manifest-sha256", required=True, help="SHA256 of the independently held evaluation manifest")
    args = parser.parse_args()
    try:
        from vtrino_engine.dist.parity import compare
        result = compare(args.dist, dist_manifest_sha256=args.dist_manifest_sha256, evaluation=args.evaluation,
                         eval_manifest_sha256=args.eval_manifest_sha256)
        sys.stdout.buffer.write(json_bytes(result))
        return 0
    except (BlockError, ValueError, OSError, KeyError, TypeError) as exc:
        print(f"BLOCK distribution comparison: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
