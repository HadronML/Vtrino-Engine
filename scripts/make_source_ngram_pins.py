#!/usr/bin/env python3
"""N-gram の源（Qwen FP8）の pin を作る（E-H15-4 段 2d、host の CPU 段。index を読むだけ）。

使い方（host）:
  python scripts/make_source_ngram_pins.py --index <model.safetensors.index.json> --index-sha256 <0419e2c2…> \
      --plan-config <source config.json> --out <payload/pins/source-ngram.json>

- index の SHA を外部 pin（0419e2c2…、17,410,140 B）と照合してから読む。違えば BLOCK。
- 必要 tensor は config（`dist.contract.ngram_geometry`）から作る。shard の所在は index の weight_map。
- 出力の pin は、必要 shard の file 名・size・sha256（HF の LFS sha256 は取得後の readback で確認）。
  shard の sha256 は index からは分からないため、pin は「名前のみ」を出し、SHA は取得後に既存 CLI が照合する。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    """index を外部 SHA で検査し、N-gram の必要 shard の一覧を書き出す。失敗は BLOCK（rc 2）。"""
    from vtrino_engine.dist.contract import ngram_geometry, source_specs
    from vtrino_engine.dist.source_pins import ngram_shards
    from vtrino_engine.errors import BlockError

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--index-sha256", required=True)
    p.add_argument("--plan-config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    try:
        raw = a.index.read_bytes()
        if hashlib.sha256(raw).hexdigest() != a.index_sha256:
            raise BlockError("BLOCK source index SHA does not match the external pin")
        index = json.loads(raw)
        config = json.loads(a.plan_config.read_bytes())
        key, rows, width, parts = ngram_geometry(config)
        pre = key.removesuffix("weight")
        needed = {pre + f"shard_{i}.weight" for i in range(parts)}
        needed |= {pre + "weight_scale"}
        needed |= {n for n in source_specs(config) if n.endswith(("ngram_heads_offsets", "ngram_heads_vocab_sizes"))}
        shards = ngram_shards(index, needed=needed)
        out = {"schema_version": 1, "index_sha256": a.index_sha256, "shards": list(shards), "parts": parts,
               "rows": rows, "width": width, "weight_key": key}
        a.out.write_text(json.dumps(out, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({"status": "PINNED", "shards": len(shards)}))
        return 0
    except BlockError as exc:
        print(json.dumps({"status": "BLOCK", "error": str(exc)}))
        return 2


if __name__ == "__main__":
    sys.exit(main())
