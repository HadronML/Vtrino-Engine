"""配布のFP8 headを厳密復元し、drafterのdeviceを明示する。"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor

from vtrino_engine.backends.reference.draft_source import DFlashDraftSource
from vtrino_engine.backends.reference.drafter import DrafterShape, DrafterWeights
from vtrino_engine.backends.reference.ops import dense_matrix
from vtrino_engine.errors import BlockError


def _bf16_head_on(target_weights: Mapping[str, Tensor], name: str, device: torch.device, *, rows_per_chunk: int = 16384) -> Tensor:
    """FP8 の head を行の区切りごとに厳密復元し、BF16 で device に置く（FP32 の全量の一時領域を作らない）。

    2026-11-28 実機（RTX 3060）で、全量を FP32 に戻す一時 2.37GiB で OOM した。区切りは FP8 の block（128 行）の倍数。
    値は全量の `dense_matrix` と同じ（区切りは行方向だけで、各要素の式は変わらない）。
    """
    codes = target_weights[name]
    if codes.dtype == torch.bfloat16:
        return codes.to(device)
    if rows_per_chunk % 128:
        raise BlockError("BLOCK FP8 head restore chunk must be a multiple of the FP8 block (128 rows)")
    scale = target_weights.get(name + ".scale")
    if scale is None:
        raise BlockError(f"BLOCK {name}: FP8 code has no block scale")
    out = torch.empty(codes.shape, dtype=torch.bfloat16, device=device)
    for r0 in range(0, codes.shape[0], rows_per_chunk):
        r1 = min(r0 + rows_per_chunk, codes.shape[0])
        local = {name: codes[r0:r1], name + ".scale": scale[r0 // 128:(r1 + 127) // 128]}
        out[r0:r1] = dense_matrix(local, name, codes.device).to(torch.bfloat16).to(device)
    return out


# 巨大 codebook（BF16 約 244 MiB）は毎 draft で上位 K 行（数 KB）しか参照しないため、CUDA では CPU に置き VRAM を節約する
_HOST_CODEBOOKS: frozenset[str] = frozenset({
    "candidate_selector.predecessor_codebook",
    "candidate_selector.successor_codebook",
})


def distribution_drafter(*, weights: DrafterWeights, shape: DrafterShape,
                          target_weights: Mapping[str, Tensor], head_fn: Any = None) -> DFlashDraftSource:
    """targetのheadのdeviceへdrafterと表をそろえる。codeをそのまま行列として使わない。

    embed は target の BF16 をそのまま参照する（複製しない。CUDA では host に置かれ、草案の数行だけ device へ送る）。
    lm_head は行の区切りごとに BF16 へ厳密復元して head の device に置く（全量 FP32 の一時領域を作らない）。
    CUDA では `candidate_selector.{predecessor,successor}_codebook`（約 244 MiB）を CPU に置き、VRAM を GPU 段 expert 枠へ回す。
    """
    device = target_weights["lm_head.weight"].device
    embed = target_weights["embed.weight"]
    if embed.dtype != torch.bfloat16 or "embed.weight.scale" in target_weights:
        embed = dense_matrix({k: v for k, v in target_weights.items() if k.startswith("embed.weight")},
                             "embed.weight", embed.device).to(torch.bfloat16)
    # E-H21: head_fn（target の lm_head の線形）を与えれば BF16 の head の複製（約 1.27GB）を作らない（lm_head は device を示すだけ）
    head = target_weights["lm_head.weight"] if head_fn is not None else _bf16_head_on(target_weights, "lm_head.weight", device)
    matrices: dict[str, Tensor] = {"embed.weight": embed, "lm_head.weight": head}
    placed = {
        name: (value.to("cpu") if device.type == "cuda" and name in _HOST_CODEBOOKS else value.to(device))
        for name, value in weights.tensors.items()
    }
    # 有限性は浮動小数の tensor だけ検査する（NVFP4 の packed U8 と block code は有限性の対象外。scale の NaN は読込み時に検査済み）。
    if any(value.is_floating_point() and not bool(torch.isfinite(value.float()).all()) for value in placed.values()):
        raise BlockError("BLOCK non-finite drafter weights")
    checked = DrafterWeights.from_logical(shape, placed) if weights.logical else DrafterWeights.from_tensors(shape, placed)
    return DFlashDraftSource(weights=checked, shape=shape, embed=matrices["embed.weight"], lm_head=matrices["lm_head.weight"],
                             head_fn=head_fn)
