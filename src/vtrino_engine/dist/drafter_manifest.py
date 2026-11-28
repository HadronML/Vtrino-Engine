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


def normalize_drafter_item(item: Any) -> dict[str, Any]:
    """既定blockと対応集合を検査する。対応集合だけでruntime資格を広げない。"""
    if not isinstance(item, dict):
        raise BlockError("BLOCK drafter manifest item must be an object")
    old = {"repo_id", "revision", "block"}
    new = {"repo_id", "revision", "default_block", "supported_blocks"}
    if set(item) not in (old, new):
        raise BlockError("BLOCK drafter manifest item must hold repo_id, revision and block or default_block/supported_blocks")
    repo, revision = item["repo_id"], item["revision"]
    if not isinstance(repo, str) or not repo:
        raise BlockError("BLOCK drafter repo_id must be a non-empty string")
    if not isinstance(revision, str) or HEX40.fullmatch(revision) is None:
        raise BlockError("BLOCK drafter revision must be a 40-digit commit SHA")
    block = item.get("block", item.get("default_block"))
    if set(item) == old and (type(block) is not int or block not in DRAFTER_BLOCKS):
        raise BlockError("BLOCK drafter block must be 4 or 8 in the legacy manifest schema")
    choices = item.get("supported_blocks", [block])
    if (not isinstance(choices, list) or not choices or any(type(b) is not int or b not in (1, 2, 4, 8) for b in choices)
            or len(set(choices)) != len(choices) or type(block) is not int or block not in choices):
        raise BlockError("BLOCK drafter block/default/supported set mismatch")
    result = {"repo_id": repo, "revision": revision, "block": block}
    if "supported_blocks" in item:
        result["supported_blocks"] = list(choices)
    return result


def check_drafter_item(root: Path, manifest: dict[str, Any], files: dict[str, Any]) -> dict[str, Any] | None:
    """manifest の drafter 項目と file を検査する。どちらも無ければ None。片方だけ・不正は BLOCK。

    戻りは検査済みの項目（repo_id・revision・block）。file の pin は manifest の files と照合済み。
    """
    present = [name in files for name in DRAFTER_FILES]
    has_files = all(present)
    item = manifest.get("drafter")
    if item is None and not any(present):
        return None
    if item is None or not has_files:
        raise BlockError("BLOCK drafter: manifest drafter item and the drafter files must both be present (one of them is missing)")
    checked = normalize_drafter_item(item)
    if manifest.get("origin") == "production":
        from vtrino_engine.dist import pinned_drafter_identity

        if (checked["repo_id"], checked["revision"]) != pinned_drafter_identity():
            raise BlockError("BLOCK production drafter identity mismatch")
    for name in DRAFTER_FILES:
        if file_pin(safe_path(root, name)) != files[name]:
            raise BlockError(f"BLOCK drafter file SHA/size mismatch: {name}")
    return checked


def drafter_shape_doc(doc: dict[str, Any]) -> dict[str, Any]:
    """drafter/config.json の形状の項目を検査して返す（キーの集合が一致しなければ BLOCK）。"""
    if set(doc) != set(DRAFTER_SHAPE_KEYS):
        raise BlockError("BLOCK drafter config keys do not match the drafter shape")
    layer_ids = doc["layer_ids"]
    if not isinstance(layer_ids, list) or any(type(i) is not int for i in layer_ids):
        raise BlockError("BLOCK drafter layer_ids must be a list of integers")
    return dict(doc, layer_ids=tuple(layer_ids))


def validate_drafter_payload(root: Path, *, hidden: int, max_bytes: int = 8 * 2**30) -> dict[str, Any]:
    """drafter の payload を共通検査する（E-H15-3 段 2a）。線形 36 本は NVFP4（U8・F8_E4M3 group16・F32 global）、残りは BF16。

    名前・形・dtype は `dist.drafter_layout` の形式と 1 対 1。scale の有限性・global の正値・payload 上限を検査する。
    未知のvLLM形式を推測変換しない。
    """

    import numpy as np

    from vtrino_engine.dist.drafter_layout import check_file_form, file_layout
    from vtrino_engine.dist.io import read_tensors

    shape = drafter_shape_doc(read_json(safe_path(root, "config.json")))
    _check_geometry(shape, hidden)
    logical = _logical_shapes(shape)
    tensors = read_tensors(safe_path(root, "model.safetensors"))
    actual = {name: (t.spec.dtype, tuple(t.spec.shape)) for name, t in tensors.items()}
    check_file_form(file_layout(logical), actual)
    if sum(t.spec.size for t in tensors.values()) > max_bytes:
        raise BlockError("BLOCK drafter payload exceeds the size limit")
    for name, tensor in tensors.items():
        if tensor.spec.dtype == "BF16" and not name.endswith(".weight_scale"):
            _check_finite_bf16(tensor, name)
        if name.endswith(".weight_scale_2"):
            glob = np.frombuffer(tensor.read(0, 4), dtype="<f4")
            if not (np.isfinite(glob).all() and float(glob[0]) > 0):
                raise BlockError(f"BLOCK NVFP4 global must be a finite positive FP32: {name}")
        if name.endswith(".weight_scale"):
            raw = np.frombuffer(tensor.read(0, tensor.spec.size), dtype=np.uint8)
            if (raw & 127 == 127).any() or (raw & 128).any():
                raise BlockError(f"BLOCK NVFP4 block scale must be a non-NaN E4M3 without a sign bit: {name}")
    return shape


def _check_finite_bf16(tensor: Any, name: str) -> None:
    """BF16 の tensor の有限性（指数部が全 1 の値を拒否）。"""
    import numpy as np

    from vtrino_engine.dist.io import CHUNK

    for offset in range(0, tensor.spec.size, CHUNK):
        raw = np.frombuffer(tensor.read(offset, min(CHUNK, tensor.spec.size - offset)), dtype="<u2")
        if ((raw & 0x7F80) == 0x7F80).any():
            raise BlockError(f"BLOCK non-finite drafter tensor: {name}")


def _logical_shapes(shape: dict[str, Any]) -> dict[str, tuple[int, ...]]:
    """drafter の形状から論理名の表を作る（dist.drafter_layout が正本）。"""
    from vtrino_engine.dist.drafter_layout import logical_shapes

    return logical_shapes(shape)


def _check_geometry(shape: dict[str, Any], hidden: int) -> None:
    """形状の寸法の前提（hidden・層・head・group・taps・window）を検査する。"""
    import math

    integers = set(DRAFTER_SHAPE_KEYS) - {"layer_ids", "rope_theta", "eps", "mask_id"}
    if any(type(shape[k]) is not int or shape[k] <= 0 for k in integers):
        raise BlockError("BLOCK drafter shape positive integer required")
    if (shape["hidden"] != hidden or shape["layers"] != len(shape["layer_ids"])
            or len(set(shape["layer_ids"])) != shape["layers"]
            or any(type(i) is not int or not 0 <= i < 48 for i in shape["layer_ids"])
            or shape["heads"] % shape["kv_heads"] or shape["head_dim"] % 2 or shape["hidden"] % shape["group"]
            or shape["taps"] != 2 or shape["window"] < 2
            or type(shape["mask_id"]) is not int or not 0 <= shape["mask_id"] < shape["vocab"]):
        raise BlockError("BLOCK drafter hidden/layers/shape geometry mismatch")
    if any(type(shape[k]) not in (int, float) or not math.isfinite(shape[k]) or shape[k] <= 0 for k in ("rope_theta", "eps")):
        raise BlockError("BLOCK drafter rope/eps must be finite and positive")


def nvfp4_drafter_bytes(*, hidden: int, layers: int, heads: int, kv_heads: int, head_dim: int, intermediate: int,
                        taps: int, rank: int, vocab: int, layer_ids: tuple[int, ...] | None = None, group: int = 16) -> int:
    """NVFP4 化した drafter の実 bytes（線形 36 tensor の packed＋scale＋global＋残りの BF16）。容量式の入力。

    taps は畳み込みの幅（学習側 conv_kernel_size=2）。層の tap 数は layer_ids の長さ（既定は層数）。
    """
    from vtrino_engine.dist.drafter_layout import file_nvfp4_bytes, logical_shapes

    ids: tuple[int, ...] = tuple(layer_ids) if layer_ids is not None else tuple(range(layers))
    geom: dict[str, object] = {"hidden": hidden, "layers": layers, "heads": heads, "kv_heads": kv_heads,
                               "head_dim": head_dim, "intermediate": intermediate, "vocab": vocab, "rank": rank,
                               "taps": taps, "group": group, "layer_ids": ids}
    return file_nvfp4_bytes(logical_shapes(geom))



__all__ = [
    "DRAFTER_BLOCKS",
    "DRAFTER_FILES",
    "DRAFTER_SHAPE_KEYS",
    "check_drafter_item",
    "drafter_shape_doc",
    "normalize_drafter_item",
    "nvfp4_drafter_bytes",
    "read_json",
    "safe_path",
    "validate_drafter_payload",
]