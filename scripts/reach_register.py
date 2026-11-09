"""register からの呼出し到達を AST で機械的に調べる（B5 報告の接続一覧表の根拠）。

方法: src/vtrino_vllm 内の全 FunctionDef を名前で索引し、register の本体から呼ばれる名前（Call の関数名・属性名・
関数内の参照名）を再帰的に辿る。名前ベースのため、同名の別関数があると過大評価する（その場合は表で注記する）。
出力は、対象の各関数が register から到達するか（yes/no）と、到達経路の最初の一つ。
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

SRC = Path("src/vtrino_vllm")
TARGETS = [
    "register",
    "install_routed",
    "_routed_factories",
    "make_stage",
    "make_apply",
    "run_load_model_stage",
    "build_stage_factory",
    "build_apply_factory",
    "moe_runners_of",
    "attach_moe_runners",
    "convert_layer_to_bytes",
    "expert_kernel_bytes",
    "kernel_regions",
    "convert_expert",
    "marlin_repack_adapter",
    "load_prouter_params",
    "RegionStore",
    "SharedTransferRunner",
    "PoolSwitcher",
    "bind_runner",
    "ObserverFeed",
    "StaticObserver",
    "SharedMarlinApply",
    "SharedRoutedDispatch",
    "count_outside_pool",
    "read_violations",
    "CudaCopyBackend",
    "PoolMask",
    "MoeRunnerHook",
    "WorkerBridge",
    "TurnStore",
    "load_offset_document",
    "parse_expert_tensors",
    "load_all_to_pinned",
    "bind_order_check",
    "_verify_patch",
]


def _index() -> dict[str, list[tuple[str, ast.AST]]]:
    """全関数（トップ・メソッド・ネスト）を名前で索引する。値は (ファイル, ノード)。"""
    index: dict[str, list[tuple[str, ast.AST]]] = {}
    for path in sorted(SRC.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                index.setdefault(node.name, []).append((path.name, node))
    return index


def _callees(node: ast.AST) -> set[str]:
    """ノード内で参照される名前（呼出し先の関数名・属性名・クラス名）。"""
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            func = sub.func
            if isinstance(func, ast.Name):
                names.add(func.id)
            elif isinstance(func, ast.Attribute):
                names.add(func.attr)
        elif isinstance(sub, ast.Name):
            names.add(sub.id)
        elif isinstance(sub, ast.Attribute):
            names.add(sub.attr)
    return names


def reach(start: str) -> dict[str, str]:
    """start から呼出し名で到達する関数の集合（名前 → 経路の説明）。"""
    index = _index()
    seen: dict[str, str] = {start: start}
    stack = [start]
    while stack:
        current = stack.pop()
        for _file, node in index.get(current, []):
            for callee in _callees(node):
                if callee in index and callee not in seen:
                    seen[callee] = f"{seen[current]} -> {callee}"
                    stack.append(callee)
    return seen


def main() -> None:
    """register からの到達を、宣言した対象ごとに出力する（JSON）。"""
    reached = reach("register")
    index = _index()
    rows = []
    for name in TARGETS:
        via = reached.get(name)
        rows.append(
            {
                "name": name,
                "defined_in": sorted({f for f, _ in index.get(name, [])}),
                "reachable_from_register": via is not None,
                "path": via or "",
            }
        )
    print(json.dumps(rows, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
