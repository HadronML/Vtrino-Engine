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
    """再梱包済みF32材料の名前/形/有限性を共通検査する。未知のvLLM形式を推測変換しない。"""
    import math

    import numpy as np

    from vtrino_engine.dist.io import CHUNK, read_tensors

    shape = drafter_shape_doc(read_json(safe_path(root, "config.json")))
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
    h, rank, vocab = shape["hidden"], shape["rank"], shape["vocab"]
    expected = {"fc.weight": (h, len(shape["layer_ids"]) * h), "hidden_norm.weight": (h,), "norm.weight": (h,),
                "candidate_selector.hidden_projection.weight": (rank, h),
                "candidate_selector.predecessor_codebook": (vocab, rank), "candidate_selector.successor_codebook": (vocab, rank)}
    for layer in range(shape["layers"]):
        p = f"layers.{layer}."
        q, kv, inter = shape["heads"] * shape["head_dim"], shape["kv_heads"] * shape["head_dim"], shape["intermediate"]
        expected.update({p + "input_layernorm.weight": (h,), p + "post_attention_layernorm.weight": (h,),
                         p + "self_attn.q_proj.weight": (q, h), p + "self_attn.k_proj.weight": (kv, h),
                         p + "self_attn.v_proj.weight": (kv, h), p + "self_attn.o_proj.weight": (h, q),
                         p + "self_attn.q_norm.weight": (shape["head_dim"],), p + "self_attn.k_norm.weight": (shape["head_dim"],),
                         p + "mlp.gate_proj.weight": (inter, h), p + "mlp.up_proj.weight": (inter, h), p + "mlp.down_proj.weight": (h, inter)})
        for conv in ("attention_conv", "mlp_conv"):
            expected[p + conv + ".base_kernel"] = (2, shape["taps"], h)
            expected[p + conv + ".kernel_projection.weight"] = (2 * shape["taps"] * (h // shape["group"]), h)
    tensors = read_tensors(safe_path(root, "model.safetensors"))
    if (set(tensors) != set(expected) or sum(t.spec.size for t in tensors.values()) > max_bytes
            or any(tensors[n].spec.dtype != "F32" or tensors[n].spec.shape != dims for n, dims in expected.items())):
        raise BlockError("BLOCK drafter tensor names/shape/F32/payload limit mismatch")
    for tensor in tensors.values():
        for offset in range(0, tensor.spec.size, CHUNK):
            if not np.isfinite(np.frombuffer(tensor.read(offset, min(CHUNK, tensor.spec.size - offset)), dtype="<f4")).all():
                raise BlockError("BLOCK non-finite drafter tensor")
    return shape


__all__ = ["DRAFTER_BLOCKS", "DRAFTER_FILES", "DRAFTER_SHAPE_KEYS", "check_drafter_item", "drafter_shape_doc", "read_json", "safe_path",
           "normalize_drafter_item", "validate_drafter_payload"]