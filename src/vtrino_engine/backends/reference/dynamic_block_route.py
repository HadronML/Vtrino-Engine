"""検証 block の routing（torch・CPU 参照）。1 層ぶんの式。`dynamic_route.decode_route` と同じ式で、block=1 で bit 一致する。

- 決定（どの lane を読み、元の top-10 のどの lane が使えるか）は `vtrino_engine.routed.dynamic_block.plan_block`（numpy の正本）で行う。
- 重み（ids・weights）・捨てた mass は `decode_route` と同じ演算で作る（元の top-10 の softmax・補助 tensor の device）。
  refill（既定）は token j の使える集合 A_j = cache ∪ plan.visible[j]（union / causal の見え方）から `refill_select` で選び直す。
  drop（明示）は使える lane だけを再正規化する。
- 検証 block の規則（union・causal・予備 slot・block 末の反映）は `routed/dynamic_runtime.py` が持つ。ここは 1 層の式だけ。
"""

from __future__ import annotations

import numpy as np
import torch
from numpy.typing import NDArray

from vtrino_engine.backends.reference.dynamic_route import refill_select, refilled_counts
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.dynamic_block import block_route_from_plan, plan_block
from vtrino_engine.routed.dynamic_types import BlockRoute, DynamicPolicy

TOP_K = 10
EXPERTS = 512


def _top10(raw: torch.Tensor) -> torch.Tensor:
    """mask 前 logit の上位 10 expert（降順、同点は ID 昇順）。`dynamic_route._top10` と同じ。"""
    return torch.argsort(raw, dim=-1, descending=True, stable=True)[:, :TOP_K]


def _probability_order(probs: NDArray[np.float32], lanes: NDArray[np.int64]) -> NDArray[np.int64]:
    """各 token の lane を確率の降順（同点は ID 昇順）に並べた添字（token×10）。学習側 `_needed` の lexsort と同じ。"""
    out = np.empty(probs.shape, dtype=np.int64)
    for j in range(probs.shape[0]):
        out[j] = np.lexsort((lanes[j], -probs[j]))
    return out


def block_route(
    raw: torch.Tensor,
    resident: tuple[int, ...],
    used: tuple[int, ...],
    policy: DynamicPolicy,
    *,
    semantics: str,
    count_forced_in_used: bool,
) -> BlockRoute:
    """検証 block の 1 層ぶんの routing（token×512 の mask 前 logit）。lane の順は元の top-10（降順・同点は ID 昇順）。"""
    if raw.ndim != 2 or raw.shape[1] != EXPERTS or not torch.isfinite(raw).all():
        raise BlockError("BLOCK verify logits must be a finite [N, 512] tensor")
    x = raw.float()
    before = _top10(x)
    original = torch.softmax(x.gather(1, before), dim=-1)
    probability = torch.softmax(x, dim=-1).gather(1, before)
    lanes = before.cpu().numpy().astype(np.int64)
    probs = probability.cpu().numpy().astype(np.float32)
    plan = plan_block(
        lanes, probs, _probability_order(probs, lanes), resident=frozenset(resident), used=used,
        threshold=policy.threshold, token_cap=policy.token_cap, layer_cap=policy.layer_cap,
        semantics=semantics, count_forced_in_used=count_forced_in_used,
    )
    dev = raw.device
    keep = torch.as_tensor(plan.keep, device=dev)
    dropped = (original * ~keep).sum(1)
    if policy.selection == "drop":
        selected = original * keep
        weights = selected / selected.sum(1, keepdim=True).clamp_min(torch.finfo(selected.dtype).tiny)
        first_kept = keep.to(torch.int32).argmax(1, keepdim=True)
        filler = before.gather(1, first_kept).expand_as(before)
        ids = torch.where(keep, before, filler)
        return block_route_from_plan(
            plan,
            lanes=lanes,
            probs=probs,
            ids=ids.to(torch.int64),
            weights=weights.to(torch.float32),
            dropped=tuple(float(v) for v in dropped.tolist()),
        )
    # refill: token j の使える集合 A_j = cache ∪ その token に見える読込み（union / causal の規則のまま）。
    n = x.shape[0]
    mask = np.zeros((n, EXPERTS), dtype=bool)
    if resident:
        mask[:, list(resident)] = True
    for j, seen in enumerate(plan.visible):
        if seen:
            mask[j, sorted(seen)] = True
    ids, weights, usable = refill_select(x, torch.as_tensor(mask, device=dev))
    ids_host = ids.cpu().tolist()
    usable_host = usable.cpu().tolist()
    used_rows = tuple(tuple(int(e) for e, u in zip(ids_host[j], usable_host[j], strict=True) if u) for j in range(n))
    return block_route_from_plan(
        plan,
        lanes=lanes,
        probs=probs,
        ids=ids.to(torch.int64),
        weights=weights.to(torch.float32),
        dropped=tuple(float(v) for v in dropped.tolist()),
        used=used_rows,
        refilled=tuple(int(v) for v in refilled_counts(ids, usable, before).tolist()),
    )


__all__ = ["block_route"]
