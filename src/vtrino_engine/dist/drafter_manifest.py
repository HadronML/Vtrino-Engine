"""配布の DFlash2 drafter の manifest 項目と file の検査（torch を読まない・reference と MLX の両方から使う）。

検査内容は reference の `_load_drafter` と同じ（片方だけは BLOCK・repo_id・40 桁の revision・block は 4 か 8・
file の pin（SHA・size）・形状のキー集合と hidden/層数の一致）。重みの読込み（dtype・名前・形状）は呼出側（reference は
torch、MLX は mx）が行う。
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from vtrino_engine.dist.io import file_pin, read_json, safe_path
from vtrino_engine.errors import BlockError

DRAFTER_BLOCKS: tuple[int, ...] = (4, 8)  # drafter が対応する block（drafter/ の学習側の計測値）
HEX40 = re.compile(r"[0-9a-f]{40}")
DRAFTER_FILES = ("drafter/config.json", "drafter/model.safetensors")
DRAFTER_SHAPE_KEYS = ("hidden", "layers", "heads", "kv_heads", "head_dim", "intermediate", "layer_ids", "vocab", "mask_id",
                      "rank", "top_k", "group", "taps", "window", "rope_theta", "eps")


def check_drafter_item(root: Path, manifest: dict[str, Any], files: dict[str, Any]) -> dict[str, Any] | None:
    """manifest の drafter 項目と file を検査する。どちらも無ければ None。片方だけ・不正は BLOCK。

    戻りは検査済みの項目（repo_id・revision・block）。file の pin は manifest の files と照合済み。
    """
    has_files = all(name in files for name in DRAFTER_FILES)
    item = manifest.get("drafter")
    if item is None and not has_files:
        return None
    if item is None or not has_files:
        raise BlockError("BLOCK drafter: manifest drafter item and the drafter files must both be present (one of them is missing)")
    if not isinstance(item, dict) or set(item) != {"repo_id", "revision", "block"}:
        raise BlockError("BLOCK drafter manifest item must hold repo_id, revision and block")
    repo_id, revision, block = item["repo_id"], item["revision"], item["block"]
    if not isinstance(repo_id, str) or not repo_id:
        raise BlockError("BLOCK drafter repo_id must be a non-empty string")
    if not isinstance(revision, str) or HEX40.fullmatch(revision) is None:
        raise BlockError("BLOCK drafter revision must be a 40-digit commit SHA")
    if type(block) is not int or block not in DRAFTER_BLOCKS:
        raise BlockError(f"BLOCK drafter block must be one of {DRAFTER_BLOCKS} (the manifest's drafter block)")
    for name in DRAFTER_FILES:
        if file_pin(safe_path(root, name)) != files[name]:
            raise BlockError(f"BLOCK drafter file SHA/size mismatch: {name}")
    return {"repo_id": repo_id, "revision": revision, "block": block}


def drafter_shape_doc(doc: dict[str, Any]) -> dict[str, Any]:
    """drafter/config.json の形状の項目を検査して返す（キーの集合が一致しなければ BLOCK）。"""
    if set(doc) != set(DRAFTER_SHAPE_KEYS):
        raise BlockError("BLOCK drafter config keys do not match the drafter shape")
    layer_ids = doc["layer_ids"]
    if not isinstance(layer_ids, list) or any(type(i) is not int for i in layer_ids):
        raise BlockError("BLOCK drafter layer_ids must be a list of integers")
    return dict(doc, layer_ids=tuple(layer_ids))


__all__ = ["DRAFTER_BLOCKS", "DRAFTER_FILES", "DRAFTER_SHAPE_KEYS", "check_drafter_item", "drafter_shape_doc", "read_json", "safe_path"]
