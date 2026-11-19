"""2 段 cache の routed（E-H8 段 4）: GPU 段の expert と RAM 段の expert を別経路で計算し、同じ式・同じ加算順で足す。

- 数式の正本は ops.py の routed_moe（expert ごとに、token の行へ FP32 で加算し、最後に BF16）。
- 段の割当（GPU 段に置く expert の集合）は、どの expert を誰の経路で計算するかだけを決める。
  加算順は logical ID 昇順（段に依らない）なので、割当を変えても出力は変わらない。
- GPU 段の経路は融合（routed_fused）の式の CPU 模倣（同じ復元・同じ SwiGLU の丸め）。RAM 段は参照の式（C kernel と同じ式）。
  どちらも数式は ops.py の packed_linear 相当。CUDA の kernel は host の検査で別に確かめる。
- route に無い expert を読まない: 表に無い expert は BLOCK（黙って別の expert を読まない）。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import Tensor

from vtrino_engine.backends.reference.ops import BF, bf, packed_linear
from vtrino_engine.errors import BlockError

F32 = torch.float32


@dataclass(frozen=True)
class TierCounts:
    """今回の呼出しで、段ごとに計算した expert の件数（計数は観測用。出力には影響しない）。"""

    gpu: int
    ram: int


def two_tier_routed_cpu(
    x: Tensor,
    ids: Tensor,
    rw: Tensor,
    experts: Mapping[int, Mapping[str, Tensor]],
    *,
    gpu_experts: set[int],
    hidden: int,
) -> tuple[Tensor, TierCounts]:
    """2 段の routed（CPU 模倣）。gpu_experts の expert は GPU 段の経路、残りは RAM 段の経路で計算する。

    どちらの経路も expert ごとに同じ式（packed_linear・SwiGLU の丸め）を使い、加算は logical ID 昇順の FP32、最後に BF16。
    入力: x BF16[N, hidden]、ids int64[N, 10]、rw FP32[N, 10]。出力: BF16[N, hidden] と段ごとの件数。
    """
    if x.dtype != BF or x.dim() != 2 or x.shape[1] != hidden:
        raise BlockError("BLOCK two-tier routed input must be BF16 [N, hidden]")
    n = int(x.shape[0])
    if ids.dtype != torch.int64 or ids.shape != (n, 10) or rw.shape != ids.shape or rw.dtype != F32:
        raise BlockError("BLOCK two-tier routed route dtype/shape invalid")
    chosen = sorted({int(v) for v in ids.flatten().tolist()})
    for e in chosen:
        if e not in experts:
            raise BlockError(f"BLOCK expert {e} is not in the two-tier table (no silent read of another expert)")
    out = torch.zeros(n, hidden, dtype=F32)
    gpu_count = ram_count = 0
    for e in chosen:
        if e in gpu_experts:
            gpu_count += 1
        else:
            ram_count += 1
        mask = ids == e
        rows = torch.nonzero(mask.any(dim=1)).flatten()
        weight = (rw * mask.float()).sum(dim=1)[rows]
        w = experts[e]
        xr = x[rows]
        gate = packed_linear(xr, w, "gate")
        up = packed_linear(xr, w, "up")
        mixed = bf(bf(torch.nn.functional.silu(gate.float())).float() * up.float())
        down = packed_linear(mixed, w, "down")
        out[rows] = out[rows] + down.float() * weight[:, None]
    return bf(out), TierCounts(gpu=gpu_count, ram=ram_count)


__all__ = ["TierCounts", "two_tier_routed_cpu"]
