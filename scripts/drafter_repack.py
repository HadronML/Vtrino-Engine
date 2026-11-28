#!/usr/bin/env python3
"""drafter の再梱包 CLI（E-H15-4 段 4）: vLLM 形式の BF16 QDQ artifact → Engine の config.json＋NVFP4 の model.safetensors。

使い方（host、repo を cwd に。runtime の python で実行）:
  <runtime python> scripts/drafter_repack.py --artifact <dir> --out <dir> --hidden 2560 --globals <globals.json>

--globals は線形 36 本の NVFP4 の FP32 global（論理名 → 値）の JSON。QDQ 済みの BF16 から global を推測しない。
global の出どころ（学習側の記録または元の重みの amax）は未決のため、このスクリプトは値の出どころを決めない。
出力は 1 行の JSON（status と件数）。失敗は BLOCK として rc 2。標準出力は要約だけ（巨大な値は出さない）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from vtrino_engine.dist.io import read_json
from vtrino_engine.errors import BlockError


def main(argv: list[str] | None = None) -> int:
    """artifact を配布の 2 file へ再梱包し、検査結果を 1 行で出す。"""
    from vtrino_engine.dist.drafter_repack import repack_drafter

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifact", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--hidden", type=int, required=True)
    p.add_argument("--globals", type=Path, required=True, dest="globals_path")
    a = p.parse_args(argv)
    try:
        raw = read_json(a.globals_path)
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in raw.values()):
            raise BlockError("BLOCK drafter globals must map names to numbers")
        result = repack_drafter(a.artifact, a.out, hidden=a.hidden, globals_in={k: float(v) for k, v in raw.items()})
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
        return 0
    except (BlockError, ValueError, OSError, KeyError, TypeError) as exc:
        print(json.dumps({"status": "BLOCK", "error": str(exc)}, ensure_ascii=False))
        return 2


if __name__ == "__main__":
    sys.exit(main())
