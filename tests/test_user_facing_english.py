"""利用者に見える文字列（ログ・CLI・BLOCK 文面・例外・API エラー）が英語であることの再発防止テスト。

src の文字列リテラル（docstring とコメントを除く）と f-string の固定部分に日本語（ひらがな・カタカナ・
漢字・全角記号）が残っていないことを、ast で検査する。日本語のままでよいデータ文字列は ALLOWLIST に
理由つきで書く（現在は無し）。
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "vtrino_engine"
JAPANESE = re.compile("[\u3000-\u303f\u3040-\u30ff\u4e00-\u9fff\uff00-\uffef]")

# (ファイル名, 文字列の先頭40字) → 日本語のままにする理由。空のまま保つ（必要が出たら理由を添えて足す）。
ALLOWLIST: dict[tuple[str, str], str] = {}


def _docstring_ids(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                ids.add(id(body[0].value))
    return ids


def _user_facing_japanese() -> list[str]:
    found: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        skip = _docstring_ids(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if id(node) in skip or not JAPANESE.search(node.value):
                    continue
                text = node.value
            elif isinstance(node, ast.JoinedStr):
                parts = [v.value for v in node.values if isinstance(v, ast.Constant) and isinstance(v.value, str)]
                text = "".join(parts)
                if not JAPANESE.search(text):
                    continue
            else:
                continue
            if (path.name, text[:40]) in ALLOWLIST:
                continue
            found.append(f"{path.relative_to(SRC.parents[1])}:{node.lineno}: {text[:60]!r}")
    return found


def test_user_facing_strings_are_english() -> None:
    """ログ・CLI・BLOCK・例外・API エラーの文字列リテラルに日本語を残さない（docstring・コメントは対象外）。"""
    leftovers = _user_facing_japanese()
    assert leftovers == [], "利用者向け文字列に日本語が残っている（英語にする。データなら ALLOWLIST に理由を書く）:\n" + "\n".join(leftovers)


def test_allowlist_entries_still_needed() -> None:
    """ALLOWLIST の項目は実在する日本語文字列に対応する（古い許可を残さない）。"""
    all_japanese: list[str] = []
    for path in SRC.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        skip = _docstring_ids(tree)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in skip
                and JAPANESE.search(node.value)
            ):
                all_japanese.append(f"{path.name}\x00{node.value}")
    for path_name, prefix in ALLOWLIST:
        assert any(s.startswith(path_name + "\x00") and s.split("\x00", 1)[1][:40] == prefix for s in all_japanese), (
            f"不要な allowlist 項目: {path_name} {prefix!r}"
        )
