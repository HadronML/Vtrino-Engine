"""配布のFP8 headを厳密復元し、drafterのdeviceを明示する。"""
from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor

from vtrino_engine.backends.reference.draft_source import DFlashDraftSource
from vtrino_engine.backends.reference.drafter import DrafterShape, DrafterWeights
from vtrino_engine.backends.reference.ops import dense_matrix
from vtrino_engine.errors import BlockError


def distribution_drafter(*, weights: DrafterWeights, shape: DrafterShape,
                          target_weights: Mapping[str, Tensor]) -> DFlashDraftSource:
    """targetのheadのdeviceへdrafterと表をそろえる。codeをそのまま行列として使わない。"""
    device = target_weights["lm_head.weight"].device
    # 全headの復元は起動時だけ。追加BF16/一時FP32の実peakはH15-3の資格対象。
    matrices: dict[str, Tensor] = {}
    for name in ("embed.weight", "lm_head.weight"):
        local = {name: target_weights[name]}
        if name + ".scale" in target_weights:
            local[name + ".scale"] = target_weights[name + ".scale"]
        matrix = dense_matrix(local, name, local[name].device).to(torch.bfloat16)
        matrices[name] = matrix.to(device)
    placed = {name: value.to(device) for name, value in weights.tensors.items()}
    # 有限性は浮動小数の tensor だけ検査する（NVFP4 の packed U8 と block code は有限性の対象外。scale の NaN は読込み時に検査済み）。
    if any(value.is_floating_point() and not bool(torch.isfinite(value.float()).all()) for value in placed.values()):
        raise BlockError("BLOCK non-finite drafter weights")
    checked = DrafterWeights.from_logical(shape, placed) if weights.logical else DrafterWeights.from_tensors(shape, placed)
    return DFlashDraftSource(weights=checked, shape=shape, embed=matrices["embed.weight"], lm_head=matrices["lm_head.weight"])
