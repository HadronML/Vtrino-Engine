"""配布の DFlash2 drafter を MLX で読む（E-G）。torch を読まない。

manifest・file の検査は `dist.drafter_manifest`（reference と共有）。重みは MLX の `mx.load` で読み、F32 だけを受ける
（reference と同じ dtype の規則）。形状・名前・形状の一致は `MLXDrafterShape`・`mlx_weights` が検査する。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mlx.core as mx

from vtrino_engine.backends.mlx.draft_source import MLXDraftSource
from vtrino_engine.backends.mlx.drafter import MLXDrafterShape
from vtrino_engine.dist.drafter_manifest import check_drafter_item, drafter_shape_doc
from vtrino_engine.dist.io import read_json, safe_path
from vtrino_engine.errors import BlockError


def load_mlx_drafter(root: Path, manifest: dict[str, Any], files: dict[str, Any], *, hidden: int,
                     embed: mx.array, lm_head: mx.array) -> tuple[dict[str, Any], MLXDraftSource] | None:
    """配布の drafter を検査して MLX の草案の出し手を作る。drafter が無ければ None。

    戻りは (検査済みの manifest 項目, MLXDraftSource)。embed・lm_head は BF16 の配布の表（呼出側が MLX へ置く）。
    形状は配布の hidden と一致すること（不一致は BLOCK）。
    """
    checked = check_drafter_item(root, manifest, files)
    if checked is None:
        return None
    from vtrino_engine.dist.drafter_manifest import validate_drafter_payload

    validate_drafter_payload(safe_path(root, "drafter"), hidden=hidden)
    doc = drafter_shape_doc(read_json(safe_path(root, "drafter/config.json")))
    try:
        shape = MLXDrafterShape(hidden=doc["hidden"], layers=doc["layers"], heads=doc["heads"], kv_heads=doc["kv_heads"],
                                head_dim=doc["head_dim"], intermediate=doc["intermediate"], layer_ids=doc["layer_ids"],
                                vocab=doc["vocab"], mask_id=doc["mask_id"], rank=doc["rank"], top_k=doc["top_k"],
                                group=doc["group"], taps=doc["taps"], window=doc["window"],
                                rope_theta=float(doc["rope_theta"]), eps=float(doc["eps"]))
    except (TypeError, ValueError) as exc:
        raise BlockError(f"BLOCK drafter shape is invalid: {exc}") from exc
    if shape.hidden != hidden or shape.layers != len(shape.layer_ids):
        raise BlockError(f"BLOCK drafter hidden/layers do not match the distribution (drafter hidden {shape.hidden}, model hidden {hidden})")
    loaded = mx.load(str(safe_path(root, "drafter/model.safetensors")))
    if not isinstance(loaded, dict):
        raise BlockError("BLOCK drafter file must hold named tensors")
    tensors: dict[str, mx.array] = {}
    for name, value in loaded.items():
        # 配布の形式（reference の loader と同じ規則）: 線形の U8（packed）・F8_E4M3 の scale（raw の uint8）・F32 の global・BF16 の残り。
        # mx に F8 は無いので、scale は名前（.weight_scale）で uint8 の raw code として受ける。mlx_weights が形と名前を検査する。
        ok = value.dtype in (mx.float32, mx.bfloat16) or (value.dtype == mx.uint8 and name.endswith(("weight", "weight_scale")))
        if not ok:
            raise BlockError(f"BLOCK drafter tensor has an unsupported dtype: {name} {value.dtype}")
        tensors[name] = value
    src = MLXDraftSource.from_tensors(shape, tensors, embed=embed, lm_head=lm_head)
    return checked, src


__all__ = ["load_mlx_drafter"]
