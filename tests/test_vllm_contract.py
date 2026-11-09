"""B4 の接続点の検査: vLLM 0.31.0 の実ソースに対する AST 照合と、SHA 固定（CPU・vLLM 非依存）。

- 実ソースの root は環境変数 `VTRINO_VLLM_VLLM_ROOT`（無ければ skip）。CI（CPU・vLLM なし）では skip する。
- ここで照合するのは、偽 object が写す名前・引数・代入の有無。実 object の挙動（dtype・shape・bit 一致）は GPU で確かめる。
- SHA は `vllm_contract.FILE_SHA256` に固定（ソースを変えたら必ず落ちる）。
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from vtrino_vllm.errors import BlockError
from vtrino_vllm.patches import PATCH_TARGETS
from vtrino_vllm.vllm_contract import FILE_SHA256, SITES, check_site, check_sites, sha256_file

VLLM_ROOT_ENV = "VTRINO_VLLM_VLLM_ROOT"


def _root() -> Path:
    """実 vLLM 0.31.0 のソース root。無ければ skip。"""
    value = os.environ.get(VLLM_ROOT_ENV)
    if not value or not (Path(value) / "_custom_ops.py").is_file():
        pytest.skip(f"{VLLM_ROOT_ENV} に vLLM 0.31.0 のソース root が無い（CPU のみの検査）")
    return Path(value)


def test_patch_targets_include_every_contract_file_with_recorded_sha() -> None:
    """契約が触る全ファイルが PATCH_TARGETS に SHA 固定で登録されている（登録漏れを止める）。"""
    registered = {t.relpath: t.sha256 for t in PATCH_TARGETS}
    for relpath, sha in FILE_SHA256.items():
        assert registered.get(relpath) == sha, relpath


def test_contract_covers_every_site_file() -> None:
    """接続点の全ファイルが SHA 固定の一覧に含まれる（宣言だけ増えて SHA が無い状態を防ぐ）。"""
    assert {site.relpath for site in SITES} <= set(FILE_SHA256)


def test_check_site_blocks_on_wrong_parameter_list() -> None:
    """引数の並びが期待と違えば理由付きで不一致になる（AST 照合の規則の単体検査）。"""
    import ast

    tree = ast.parse("class A:\n    def f(self, x):\n        pass\n")
    from vtrino_vllm.vllm_contract import Site

    site = Site("x.py", "A", "f", "def", ("self", "y"))
    reason = check_site(site, tree)
    assert reason is not None and "引数が期待と不一致" in reason


def test_check_site_accepts_attribute_assigned_through_tuple_unpacking() -> None:
    """`self.a, self.b = ...` のようなタプル展開の代入も self 属性として認める。"""
    import ast

    from vtrino_vllm.vllm_contract import Site

    tree = ast.parse("class A:\n    def __init__(self):\n        self.a, self.b = 1, 2\n")
    assert check_site(Site("x.py", "A", "a", "attr"), tree) is None


def test_check_site_blocks_missing_class() -> None:
    """接続先のクラスが無ければ BLOCK（黙って次へ進まない）。"""
    import ast

    from vtrino_vllm.vllm_contract import Site

    with pytest.raises(BlockError, match="接続先のクラスが無い"):
        check_site(Site("x.py", "Missing", "f", "def", ("self",)), ast.parse("class A: pass\n"))


def test_real_vllm_sources_match_recorded_sha() -> None:
    """実ソースの SHA が固定値と一致する（vLLM 版が変わったら必ず落ちる）。"""
    root = _root()
    for relpath, sha in FILE_SHA256.items():
        assert sha256_file(root / relpath) == sha, relpath


def test_real_vllm_sources_match_every_declared_site() -> None:
    """実ソースに対して、宣言した全接続点（クラス・関数・属性・引数の並び）を AST で照合する。"""
    check_sites(_root())


def test_check_sites_reports_all_failures_at_once(tmp_path: Path) -> None:
    """ファイルが無い・不一致は全件まとめて BLOCK する（最初の1件で止めない）。"""
    with pytest.raises(BlockError, match="不一致"):
        check_sites(tmp_path)
