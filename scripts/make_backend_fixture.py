"""backend fixture（tests/fixtures/backend/v1.json）を CPU 参照 backend から再生成する。

使い方: uv run python scripts/make_backend_fixture.py
同じ入力から同じ bytes を出す（sort_keys・固定 seed）。出力先を変えるなら引数で指定する。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from vtrino_engine.backends.reference.conformance import check_document, document

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "tests" / "fixtures" / "backend" / "v1.json"


def main(argv: list[str]) -> int:
    """fixture を書き出し、形式を検査する。"""
    out = Path(argv[1]) if len(argv) > 1 else DEFAULT
    doc = document()
    check_document(doc)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(f"wrote {out} cases={len(doc['cases'])} weights_sha256={doc['weights_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
