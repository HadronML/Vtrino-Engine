"""検証 block の routing 規則（torch 非依存・numpy）。P2T v2 の DFlash2 検証 block（docs: technical_note/40 §5c）。

1 層ぶんの規則（学習側 `prouter_prefetch_replay.block_replay` の `_needed` と同じ式、token 順）:
- 候補は「cache に無い・確率が閾値以上・確率 > 0」の lane。候補の並びは呼出側が `order` で与える（確率順・ID 順など）。
- token j の読込みは、その層で既に他 token が読んだものを除き、候補の先頭から room 個（room = min(layer_cap, token_cap − 既使用)）。
- 使える lane（union は block 中の全 token の読込み ∪ block 開始時の cache、causal は token 0..j の読込み ∪ cache）が
  1 個も無い token は、order の先頭（top-1）を上限外で 1 個だけ読む（救済・forced）。
- 既使用数は層を跨いで累積する。救済を既使用に数えるかは count_forced_in_used（既定の decode 経路と同じ true）。

この関数は routing の決定（どの lane を読み、元の top-10 のどの lane が使えるか）だけを返す。計算する expert の選択
（refill: 使える集合 A_j = cache ∪ visible[j] の logit 上位 10 個、drop: 使える lane だけ）は呼出側（torch・numpy の
block_route）が決める。置き場への書込み（予備 slot）と block 末の LRU 反映は `DynamicResident`／`DynamicRouting` が行う。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from vtrino_engine.errors import BlockError
from vtrino_engine.routed.dynamic_types import BlockRoute

TOP = 10
EXPERTS = 512
SEMANTICS = ("union", "causal")


@dataclass(frozen=True)
class BlockPlan:
    """1 層の決定（lane は入力の順）。keep は token×10 の bool（使う lane）。

    visible は token ごとに、その token が使える読込み（union は token j の決定の時点の block の読込み全体、causal は
    token 0..j の読込み。どちらも token j の救済を含む）。refill の使える集合 A_j = cache ∪ visible[j] に使う。
    """

    keep: NDArray[np.bool_]
    forced: tuple[bool, ...]
    token_loads: tuple[tuple[int, ...], ...]
    loads: tuple[int, ...]
    hits: tuple[int, ...]
    misses: tuple[int, ...]
    added: tuple[int, ...]
    used_out: tuple[int, ...]
    retention: tuple[float, ...]
    kept: tuple[int, ...]
    visible: tuple[frozenset[int], ...]


def _check_inputs(lanes: NDArray[Any], probs: NDArray[Any], order: NDArray[Any], used: tuple[int, ...],
                  resident: frozenset[int], semantics: str, token_cap: int, layer_cap: int) -> None:
    """形・範囲・順序の置換・有限性を検査する（黙って直さない）。"""
    if semantics not in SEMANTICS:
        raise BlockError(f"BLOCK verify semantics must be union or causal: {semantics!r}")
    if lanes.ndim != 2 or lanes.shape[1] != TOP or lanes.shape[0] < 1:
        raise BlockError("BLOCK verify lanes must be a non-empty [tokens, 10] array")
    n = lanes.shape[0]
    if probs.shape != lanes.shape or not np.isfinite(probs).all() or np.any(probs < 0):
        raise BlockError("BLOCK verify probabilities must be finite, non-negative and shaped like lanes")
    if np.any(lanes < 0) or np.any(lanes >= EXPERTS) or any(len(set(row.tolist())) != TOP for row in lanes):
        raise BlockError("BLOCK verify lanes must be distinct expert IDs in [0, 512) per token")
    if order.shape != lanes.shape or any(sorted(row.tolist()) != list(range(TOP)) for row in order):
        raise BlockError("BLOCK verify order must be a permutation of the 10 lanes per token")
    if len(used) != n or any(type(u) is not int or u < 0 for u in used):
        raise BlockError("BLOCK verify used counts must be one non-negative integer per token")
    if any(type(e) is not int or not 0 <= e < EXPERTS for e in resident):
        raise BlockError("BLOCK verify resident expert IDs must be in [0, 512)")
    if type(token_cap) is not int or type(layer_cap) is not int or token_cap < 0 or layer_cap < 0:
        raise BlockError("BLOCK verify caps must be non-negative integers")


def plan_block(
    lanes: NDArray[Any],
    probs: NDArray[Any],
    order: NDArray[Any],
    *,
    resident: frozenset[int],
    used: tuple[int, ...],
    threshold: float,
    token_cap: int,
    layer_cap: int,
    semantics: str,
    count_forced_in_used: bool,
    resident_mask: NDArray[np.bool_] | None = None,
    trusted_inputs: bool = False,
) -> BlockPlan:
    """1 層の検証 block の routing を決める。lanes・probs は token×10（lane は入力の順）、order は読込みの優先順。

    probs は full-512 softmax の確率。閾値との比較は probs 自身の精度で行う（torch の FP32 経路は FP32、学習側の
    fixture は FP64 から比べる。どちらも閾値を同じ型へ丸めてから比較する）。
    """
    lanes_a = np.asarray(lanes, dtype=np.int64)
    probs_a = np.asarray(probs)
    if probs_a.dtype not in (np.float32, np.float64):
        raise BlockError("BLOCK verify probabilities must be float32 or float64")
    order_a = np.asarray(order, dtype=np.int64)
    if trusted_inputs:
        if semantics not in SEMANTICS:
            raise BlockError(f"BLOCK verify semantics must be union or causal: {semantics!r}")
        if lanes_a.ndim != 2 or lanes_a.shape[1] != TOP or lanes_a.shape[0] < 1:
            raise BlockError("BLOCK verify lanes must be a non-empty [tokens, 10] array")
        if len(used) != lanes_a.shape[0] or type(token_cap) is not int or type(layer_cap) is not int or token_cap < 0 or layer_cap < 0:
            raise BlockError("BLOCK verify caps or used counts invalid")
    else:
        _check_inputs(lanes_a, probs_a, order_a, used, resident, semantics, token_cap, layer_cap)
    n = lanes_a.shape[0]
    if resident_mask is not None:
        res_lane = resident_mask[lanes_a]
    else:
        res_lane = np.array([[int(e) in resident for e in row] for row in lanes_a], dtype=bool)
    thr = probs_a.dtype.type(threshold)
    cand = (~res_lane) & (probs_a >= thr) & (probs_a > 0)

    lanes_list: list[list[int]] = lanes_a.tolist()
    order_list: list[list[int]] = order_a.tolist()
    cand_list: list[list[bool]] = cand.tolist()

    per_token: list[list[int]] = []
    loaded: set[int] = set()  # 同じ層で既に読むと決まった expert（token 順に増える）
    for j in range(n):
        room = min(layer_cap, max(0, token_cap - used[j]))
        mine: list[int] = []
        if room > 0:
            lj = lanes_list[j]
            cj = cand_list[j]
            for k in order_list[j]:
                if cj[k]:
                    e = lj[k]
                    if e not in loaded:
                        mine.append(e)
                        if len(mine) >= room:
                            break
        per_token.append(mine)
        if mine:
            loaded.update(mine)

    forced = [False] * n
    keep = res_lane.copy()
    visible_of: list[frozenset[int]] = []
    if semantics == "union":
        if loaded:
            for j in range(n):
                lj = lanes_list[j]
                for k in range(TOP):
                    if lj[k] in loaded:
                        keep[j, k] = True
        any_keep_list: list[bool] = np.any(keep, axis=1).tolist()
        if all(any_keep_list):
            vis_union = frozenset(loaded)
            visible_of = [vis_union] * n
        else:
            for j in range(n):
                lj = lanes_list[j]
                if loaded:
                    for k in range(TOP):
                        if lj[k] in loaded:
                            keep[j, k] = True
                if not bool(keep[j].any()):
                    top_k = order_list[j][0]
                    top = lj[top_k]
                    per_token[j].append(top)
                    loaded.add(top)
                    forced[j] = True
                    keep[j, top_k] = True
                visible_of.append(frozenset(loaded))
    else:
        cum_vis: set[int] = set()
        for j in range(n):
            if per_token[j]:
                cum_vis.update(per_token[j])
            if cum_vis:
                lj = lanes_list[j]
                for k in range(TOP):
                    if lj[k] in cum_vis:
                        keep[j, k] = True
            if not bool(keep[j].any()):
                top_k = order_list[j][0]
                top = lanes_list[j][top_k]
                per_token[j].append(top)
                loaded.add(top)
                cum_vis.add(top)
                forced[j] = True
                keep[j, top_k] = True
            visible_of.append(frozenset(cum_vis))

    token_loads = tuple(tuple(m) for m in per_token)
    added = tuple(len(m) for m in per_token)
    used_out = tuple(used[j] + (added[j] if count_forced_in_used else added[j] - int(forced[j])) for j in range(n))
    probs64 = probs_a.astype(np.float64, copy=False)
    total = probs64.sum(axis=1)
    kept_sum = (probs64 * keep).sum(axis=1)
    retention = tuple(
        float(ks / tot) if tot > 0 else 0.0 for ks, tot in zip(kept_sum.tolist(), total.tolist(), strict=True)
    )
    hits = tuple((res_lane & keep).sum(axis=1).tolist())
    misses = tuple((~res_lane).sum(axis=1).tolist())
    kept = tuple(sorted(set(lanes_a[keep].tolist())))
    return BlockPlan(keep=keep, forced=tuple(forced), token_loads=token_loads, loads=tuple(sorted(loaded)),
                     hits=hits, misses=misses, added=added, used_out=used_out, retention=retention, kept=kept,
                     visible=tuple(visible_of))


def block_route_from_plan(plan: BlockPlan, *, lanes: NDArray[Any], probs: NDArray[Any], ids: Any, weights: Any,
                          dropped: tuple[float, ...], used: tuple[tuple[int, ...], ...] | None = None,
                          refilled: tuple[int, ...] | None = None) -> BlockRoute:
    """決定と、呼出側が作った ids・weights（形 [token, 10]）・捨てた mass から BlockRoute を作る。

    lanes・probs は保持と読込みの検査に使う値（学習側と同じ lane の順）。
    used・refilled は refill の選択（token ごとの計算に使う expert と、top-10 の外から選び直した lane 数）。省略は drop の
    選択（使う expert は残した lane を lane の順、選び直しは 0）で、学習側の記録（lane・確率だけ）の再生にも使う。
    kept は used の和集合（drop では plan.kept と同じ集合）。
    """
    lanes_a = np.asarray(lanes, dtype=np.int64)
    probs_a = np.asarray(probs, dtype=np.float64)
    keep = plan.keep
    n = lanes_a.shape[0]
    lanes_t = tuple(tuple(row) for row in lanes_a.tolist())
    probs_t = tuple(tuple(row) for row in probs_a.tolist())
    keep_t = tuple(tuple(row) for row in keep.tolist())
    used_rows = used if used is not None else tuple(
        tuple(e for e, ok in zip(lrow, krow, strict=True) if ok)
        for lrow, krow in zip(lanes_t, keep_t, strict=True)
    )
    refilled_rows = refilled if refilled is not None else (0,) * n
    if len(used_rows) != n or len(refilled_rows) != n or any(not row for row in used_rows):
        raise BlockError("BLOCK verify route must use at least one expert per token")
    return BlockRoute(
        ids=ids,
        weights=weights,
        added=plan.added,
        dropped=dropped,
        forced=plan.forced,
        hits=plan.hits,
        misses=plan.misses,
        loads=plan.loads,
        kept=tuple(sorted({e for row in used_rows for e in row})),
        used_out=plan.used_out,
        refilled=refilled_rows,
        token_loads=plan.token_loads,
        lanes=lanes_t,
        lane_probs=probs_t,
        keep=keep_t,
        retention=plan.retention,
        used=used_rows,
    )


__all__ = ["BlockPlan", "block_route_from_plan", "plan_block"]
