"""E-H4c: 48×512 の procedural 配布（routed は手続き生成、非 routed は実寸法）を host の disk へ作る（repo の外の build スクリプト）。

使い方（host の /workspace/engine で）: python .h4c/h4c_build.py <出力 dir> [ngram_base]

- Geometry は実寸法（layers 48・experts 512・hidden 2560・intermediate 640・vocab 248320）。
- 非 routed の重みは `synthetic_model` の乱数（実寸法）。routed の実 file は作らず、offset 表だけ作る（procedural）。
- N-gram 表（PLE）だけ ngram_base を縮める（実寸法 320M 行は disk に入らない。routed の計算量には効かない）。
- manifest の SHA を <dir>.sha256 へ書く。実重みは使わない。HF へは書かない。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, "/workspace/engine")

from dataclasses import replace

from vtrino_engine.backends.base import Geometry


def main(argv: list[str]) -> int:
    """Geometry（実寸法）を作って procedural の配布を書く。ngram_base は引数（既定 13）。"""
    out = Path(argv[0]).resolve()
    ngram_base = int(argv[1]) if len(argv) > 1 else 13
    if out.exists():
        print(f"BLOCK output exists: {out} (refusing to overwrite)")
        return 2
    g = replace(Geometry(), ngram_base=ngram_base, vocab_divisor=128)
    from tests.test_procedural_routed import _write_procedural

    sha = _write_procedural(out, g)
    (out.parent / (out.name + ".sha256")).write_text(sha + "\n", encoding="utf-8")
    print(f"WROTE {out} sha={sha} layers={g.layers} experts={g.experts} hidden={g.hidden} intermediate={g.intermediate}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
