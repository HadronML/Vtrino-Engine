"""動的 cache の routing 本体（MLX 経路・numpy・1 層ぶん）。torch を読まない。

式の正本は `backends/reference/dynamic_route.py`（学習側 `route_threshold` と一致を fixture で検査済み）。ここは同じ式を
numpy で書く。MLX 経路の実行時に torch を持ち込まないため、routing の入力は numpy 配列（logits は MLX から
host へ 1 回だけ写す）。出力の形（ids・weights・各観測）は torch 版と同じ `DynamicRoute` を返す。

- decode: 元の top-10 は mask 前 logit の降順（同点は expert 番号の昇順）。確率は full-512 softmax。
- prefill: chunk 内の需要が高い cache 外 expert を prefill_cap 個だけ読む（閾値は使わない）。
- 計算する expert の選択（`DynamicPolicy.selection`、E-H11）は torch 版と同じ: refill（既定）は使える集合 A の logit 上位 10 個を
  選び直してその softmax、drop（明示）は残した lane を再正規化。numpy と torch の exp の差で重みは FP32 の 1 ulp 級ずれうる
  （判定・ids は完全一致）。
"""

from __future__ import annotations

import numpy as np

from vtrino_engine.errors import BlockError
from vtrino_engine.routed.dynamic_block import block_route_from_plan, plan_block
from vtrino_engine.routed.dynamic_types import BlockRoute, DynamicPolicy, DynamicRoute, Phase

TOP_K = 10
EXPERTS = 512
_LANE_IDENTITY = np.arange(TOP_K, dtype=np.int64)
_ROW_IDX_CACHE: dict[int, np.ndarray] = {}
_PREFILL_TOP10_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def pop_prefill_top10(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """`prefill_route` が計算済みの `(top_ids, top_vals)` を同一配列オブジェクト一致時のみ取り出す（重複 argsort 排除）。"""
    hit = _PREFILL_TOP10_CACHE.pop(id(arr), None)
    if hit is not None and hit[0] is arr:
        return hit[1], hit[2]
    return None


def clear_prefill_top10() -> None:
    """prefill 末尾の観測完了後に top-10 キャッシュを解放する。"""
    _PREFILL_TOP10_CACHE.clear()


def _row_idx(n: int) -> np.ndarray:
    hit = _ROW_IDX_CACHE.get(n)
    if hit is None:
        hit = np.arange(n, dtype=np.intp)[:, None]
        if n <= 32:
            _ROW_IDX_CACHE[n] = hit
    return hit


def _top10_with_vals(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """mask 前 logit の上位 10 の `(ids, vals)`（降順・同点は ID 昇順）。stable argsort と完全一致。"""
    n_cols = raw.shape[-1]
    if raw.ndim == 2:
        r = _row_idx(raw.shape[0])
        if n_cols <= 16:
            top = np.argsort(-raw, axis=-1, kind="stable")[:, :TOP_K]
            return top, raw[r, top]
        cands = np.argpartition(raw, -TOP_K, axis=-1)[:, -TOP_K:]
        cand_vals = raw[r, cands]
        val_ord = np.argsort(-cand_vals, axis=-1)
        top_vals = cand_vals[r, val_ord]
        top = cands[r, val_ord]
    else:
        if n_cols <= 16:
            top = np.argsort(-raw, axis=-1, kind="stable")[..., :TOP_K]
            return top, np.take_along_axis(raw, top, axis=-1)
        cands = np.argpartition(raw, -TOP_K, axis=-1)[..., -TOP_K:]
        cand_vals = np.take_along_axis(raw, cands, axis=-1)
        val_ord = np.argsort(-cand_vals, axis=-1)
        top_vals = np.take_along_axis(cand_vals, val_ord, axis=-1)
        top = np.take_along_axis(cands, val_ord, axis=-1)
    strict_inner = (top_vals[..., :-1] > top_vals[..., 1:]).all(axis=-1)
    tenth_unique = (raw >= top_vals[..., TOP_K - 1:TOP_K]).sum(axis=-1) == TOP_K
    tied = ~(strict_inner & tenth_unique)
    if bool(tied.any()):
        for loc in zip(*np.nonzero(tied), strict=True):
            exact = np.argsort(-raw[loc], kind="stable")[:TOP_K]
            top[loc] = exact
            top_vals[loc] = raw[loc][exact]
    return top, top_vals


def _top10(raw: np.ndarray) -> np.ndarray:
    """mask 前 logit の上位 10（降順、同点は ID 昇順）。argpartition＋境界同点フォールバックで stable argsort と完全一致。"""
    return _top10_with_vals(raw)[0]


def _softmax(x: np.ndarray) -> np.ndarray:
    """行ごとの softmax（最大値を引く）。正本（torch の softmax）と同じく FP32 で計算する。"""
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    out: np.ndarray = e / e.sum(axis=-1, keepdims=True)
    return out


def refill_select(x: np.ndarray, available: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """refill の選択（torch 版 `reference.dynamic_route.refill_select` と同じ式）: 使える集合の中の logit 上位 10 個と softmax。

    戻りは (ids int64 [N,10], weights FP32 [N,10], usable bool [N,10])。usable が偽の lane は重み 0・ID は A の最小 ID。
    使える expert が 1 個も無い token は BLOCK（救済があるので routing の中では起きない）。
    """
    if available.shape != x.shape or available.dtype != np.bool_:
        raise BlockError("BLOCK refill available mask must be a bool array shaped like the logits")
    if not bool(available.any(axis=1).all()):
        raise BlockError("BLOCK refill has no available expert for a token (the rescue must keep at least one)")
    neg = np.float32(-np.inf)
    masked = np.where(available, x, neg)
    order, top_vals = _top10_with_vals(masked)  # 降順・同点は ID 昇順（torch の stable 降順と同じ）
    usable = available[_row_idx(x.shape[0]), order]
    if bool(usable.all()):
        weights = _softmax(top_vals).astype(np.float32, copy=False)
        return order.astype(np.int64, copy=False), weights, usable
    chosen = np.where(usable, top_vals, neg)
    weights = np.where(usable, _softmax(chosen), np.float32(0.0)).astype(np.float32)
    filler = np.argmax(available.astype(np.int32), axis=1)[:, None].repeat(TOP_K, axis=1)
    ids = np.where(usable, order, filler).astype(np.int64)
    return ids, weights, usable


def refilled_counts(ids: np.ndarray, usable: np.ndarray, before: np.ndarray) -> np.ndarray:
    """token ごとに、計算に使う lane（usable）のうち元の top-10 の外から選び直した数。"""
    in_top = (ids[:, :, None] == before[:, None, :]).any(axis=-1)
    out: np.ndarray = (usable & ~in_top).sum(axis=1)
    return out


def _check_inputs(raw: np.ndarray, resident: tuple[int, ...], used: tuple[int, ...], phase: str) -> None:
    """形・有限性・常駐の範囲・used の長さ・phase を検査する（黙って直さない）。"""
    if raw.ndim != 2 or raw.shape[1] != EXPERTS or not np.isfinite(raw).all():
        raise BlockError("BLOCK dynamic routing logits must be a finite [N, 512] array")
    if phase not in ("decode", "prefill"):
        raise BlockError("BLOCK dynamic routing phase must be decode or prefill")
    if phase == "decode" and len(used) != raw.shape[0]:
        raise BlockError("BLOCK used counts must have one entry per token")
    if any(type(e) is not int or not 0 <= e < EXPERTS for e in resident) or len(set(resident)) != len(resident):
        raise BlockError("BLOCK resident expert IDs must be unique integers in [0, 512)")


def _resident_mask(resident: tuple[int, ...]) -> np.ndarray:
    """常駐 expert の bool マスク [512]。"""
    mask = np.zeros(EXPERTS, dtype=bool)
    if resident:
        mask[list(resident)] = True
    return mask


def decode_route(raw: np.ndarray, resident: tuple[int, ...], used: tuple[int, ...], policy: DynamicPolicy) -> DynamicRoute:
    """decode の routing（学習側 route_threshold と同じ規則）。raw は token×512 の mask 前 logit。"""
    _check_inputs(raw, resident, used, "decode")
    x = raw.astype(np.float32)
    n = x.shape[0]
    before = _top10(x)
    original = _softmax(np.take_along_axis(x, before, axis=1))
    probability = np.take_along_axis(_softmax(x), before, axis=1)
    res = _resident_mask(resident)
    resident_lane = res[before]
    candidate = ~resident_lane & (probability >= policy.threshold)
    rank = np.cumsum(candidate.astype(np.int32), axis=1)
    used_t = np.asarray(used, dtype=np.int32)
    remaining = np.maximum(policy.token_cap - used_t, 0)
    extra = candidate & (rank <= policy.layer_cap) & (rank <= remaining[:, None])
    none_left = ~(resident_lane | extra).any(axis=1)
    forced = np.zeros_like(extra)
    forced[:, 0] = none_left  # 救済: 上限を超えても top-1 を 1 個だけ読む
    extra = extra | forced
    keep = resident_lane | extra
    if policy.selection == "drop":
        selected = original * keep
        weights = selected / np.maximum(selected.sum(axis=1, keepdims=True), np.finfo(np.float64).tiny)
        first_kept = np.argmax(keep.astype(np.int32), axis=1)[:, None]
        filler = np.take_along_axis(before, first_kept, axis=1).repeat(TOP_K, axis=1)
        ids = np.where(keep, before, filler)
        kept = tuple(sorted({int(e) for e in ids[keep].tolist()}))
        refilled: tuple[int, ...] = tuple(0 for _ in range(n))
    else:
        # refill: 読込んだ lane を使える集合へ足し、使える中の logit 上位 10 個で softmax（torch 版と同じ式）。
        available = np.repeat(res[None, :], n, axis=0)
        np.put_along_axis(available, before, extra | np.take_along_axis(available, before, axis=1), axis=1)
        ids, weights, usable = refill_select(x, available)
        kept = tuple(sorted({int(e) for e in ids[usable].tolist()}))
        refilled = tuple(int(v) for v in refilled_counts(ids, usable, before).tolist())
    dropped = (original * ~keep).sum(axis=1)
    added = extra.sum(axis=1).astype(np.int64)
    hits = (resident_lane & keep).sum(axis=1).astype(np.int64)
    misses = (~resident_lane).sum(axis=1).astype(np.int64)
    loads = tuple(sorted({int(e) for e in before[extra].tolist()}))
    used_out = tuple(int(v) for v in (used_t + added.astype(np.int32)).tolist())
    return DynamicRoute(
        ids=ids.astype(np.int64),
        weights=weights.astype(np.float32),
        added=tuple(int(v) for v in added.tolist()),
        dropped=tuple(float(v) for v in dropped.tolist()),
        forced=tuple(bool(v) for v in forced[:, 0].tolist()) if n else (),
        hits=tuple(int(v) for v in hits.tolist()),
        misses=tuple(int(v) for v in misses.tolist()),
        loads=loads,
        kept=kept,
        used_out=used_out,
        refilled=refilled,
    )


def prefill_route(raw: np.ndarray, resident: tuple[int, ...], policy: DynamicPolicy) -> DynamicRoute:
    """prefill の chunk の routing。chunk 内の需要（top-10 の重みの和）が高い cache 外 expert を prefill_cap 個だけ読む。

    refill の使える集合は、chunk の全 token で共通の cache ∪ chunk の読込み（救済の top-10/top-1 を含む）。
    """
    _check_inputs(raw, resident, (0,) * raw.shape[0], "prefill")
    x = raw.astype(np.float32, copy=False)
    n = x.shape[0]
    before, top_vals = _top10_with_vals(x)
    if len(_PREFILL_TOP10_CACHE) >= 64:
        _PREFILL_TOP10_CACHE.clear()
    _PREFILL_TOP10_CACHE[id(raw)] = (raw, before, top_vals)
    original = _softmax(top_vals)
    demand = np.bincount(
        before.reshape(-1),
        weights=original.reshape(-1).astype(np.float64),
        minlength=EXPERTS,
    )
    res = _resident_mask(resident)
    out_ids = np.flatnonzero(~res & (demand > 0))
    if out_ids.size > policy.prefill_cap:
        ord_out = np.argsort(-demand[out_ids], kind="stable")
        loads_arr = out_ids[ord_out[: policy.prefill_cap]]
    else:
        loads_arr = out_ids
    loads_set = set(loads_arr.tolist())
    pool = res.copy()
    if loads_arr.size:
        pool[loads_arr] = True
    in_pool = pool[before]
    any_left = in_pool.any(axis=1)
    forced = ~any_left
    if bool(forced.any()):
        in_pool = in_pool.copy()
        for row in np.flatnonzero(forced).tolist():
            top1 = int(before[row, 0])
            loads_set.add(top1)
            pool[top1] = True
            in_pool[row, 0] = True
    keep = in_pool
    if policy.selection == "drop":
        selected = original * keep
        weights = selected / np.maximum(selected.sum(axis=1, keepdims=True), np.finfo(np.float64).tiny)
        first_kept = np.argmax(keep.astype(np.int32), axis=1)[:, None]
        ids = np.where(keep, before, np.take_along_axis(before, first_kept, axis=1).repeat(TOP_K, axis=1))
        kept = tuple(sorted({int(e) for e in np.unique(ids[keep]).tolist()}))
        refilled: tuple[int, ...] = tuple(0 for _ in range(n))
    else:
        all_kept = keep.all(axis=1)
        if bool(all_kept.all()):
            ids = before.astype(np.int64, copy=False)
            weights = original.astype(np.float32, copy=False)
            usable = np.ones((n, TOP_K), dtype=bool)
            refilled = tuple(0 for _ in range(n))
        else:
            pool_ids = np.flatnonzero(pool)
            need = np.flatnonzero(~all_kept)
            if pool_ids.size >= TOP_K:
                # pool_ids は昇順のため、列スライス上での同点タイブレークは元 ID 昇順と完全一致する
                ord_sub, vals_sub = _top10_with_vals(x[need][:, pool_ids])
                ids_sub = pool_ids[ord_sub].astype(np.int64, copy=False)
                w_sub = _softmax(vals_sub).astype(np.float32, copy=False)
                u_sub = np.ones(ids_sub.shape, dtype=bool)
            else:
                ids_sub, w_sub, u_sub = refill_select(x[need], np.repeat(pool[None, :], need.size, axis=0))
            if need.size == n:
                ids, weights, usable = ids_sub, w_sub, u_sub
            else:
                ids = before.astype(np.int64, copy=True)
                weights = original.astype(np.float32, copy=True)
                usable = np.ones((n, TOP_K), dtype=bool)
                ids[need] = ids_sub
                weights[need] = w_sub
                usable[need] = u_sub
            ref_arr = np.zeros(n, dtype=np.int64)
            ref_arr[need] = refilled_counts(ids_sub, u_sub, before[need])
            refilled = tuple(int(v) for v in ref_arr.tolist())
        kept = tuple(sorted({int(e) for e in np.unique(ids[usable]).tolist()}))
    dropped = (original * ~keep).sum(axis=1)
    res_bef = res[before]
    hits = (res_bef & keep).sum(axis=1).astype(np.int64)
    misses = (~res_bef).sum(axis=1).astype(np.int64)
    zeros = tuple(0 for _ in range(n))
    return DynamicRoute(
        ids=ids.astype(np.int64, copy=False),
        weights=weights.astype(np.float32, copy=False),
        added=zeros,
        dropped=tuple(float(v) for v in dropped.tolist()),
        forced=tuple(bool(v) for v in forced.tolist()),
        hits=tuple(int(v) for v in hits.tolist()),
        misses=tuple(int(v) for v in misses.tolist()),
        loads=tuple(sorted(loads_set)),
        kept=kept,
        used_out=zeros,
        refilled=refilled,
    )


def block_route(raw: np.ndarray, resident: tuple[int, ...], used: tuple[int, ...], policy: DynamicPolicy, *,
                semantics: str, count_forced_in_used: bool,
                resident_mask: np.ndarray | None = None) -> BlockRoute:
    """検証 block の 1 層ぶん（numpy・MLX 経路）。torch 版 reference.dynamic_block_route.block_route と同じ式。

    決定は routed.dynamic_block.plan_block（numpy の正本）を使い、ここは ids・重み・捨てた mass を作るだけ。
    lane の順は元の top-10（降順・同点は ID 昇順）。raw は token×512 の mask 前 logit。
    refill は token j の使える集合 A_j = cache ∪ plan.visible[j] から選び直す。
    """
    if resident_mask is not None:
        if raw.ndim != 2 or raw.shape[1] != EXPERTS or not np.isfinite(raw).all():
            raise BlockError("BLOCK dynamic routing logits must be a finite [N, 512] array")
        if len(used) != raw.shape[0]:
            raise BlockError("BLOCK used counts must have one entry per token")
        res_mask = resident_mask
    else:
        _check_inputs(raw, resident, used, "decode")
        res_mask = _resident_mask(resident)
    x = raw.astype(np.float32, copy=False)
    before, top_vals = _top10_with_vals(x)
    row_max = top_vals[:, :1]
    e_top = np.exp(top_vals - row_max)
    original = e_top / e_top.sum(axis=-1, keepdims=True)
    e_all_sum = np.exp(x - row_max).sum(axis=-1, keepdims=True)
    probability = e_top / e_all_sum
    lanes = before.astype(np.int64, copy=False)
    probs = probability.astype(np.float32, copy=False)
    # before は (-x, +id) 順なので probs も広義単調減少。隣接の厳密な同点が無ければ order は常に [0..9]
    if bool((probs[:, :-1] > probs[:, 1:]).all()):
        order = np.broadcast_to(_LANE_IDENTITY, probs.shape)
    else:
        order = np.empty(probs.shape, dtype=np.int64)
        for j in range(probs.shape[0]):
            if bool((probs[j, :-1] > probs[j, 1:]).all()):
                order[j] = _LANE_IDENTITY
            else:
                order[j] = np.lexsort((lanes[j], -probs[j]))
    plan = plan_block(
        lanes, probs, order, resident=frozenset(), used=used,
        threshold=policy.threshold, token_cap=policy.token_cap, layer_cap=policy.layer_cap,
        semantics=semantics, count_forced_in_used=count_forced_in_used,
        resident_mask=res_mask, trusted_inputs=True,
    )
    keep = plan.keep
    dropped = (original * ~keep).sum(axis=1)
    if policy.selection == "drop":
        selected = original * keep
        weights = selected / np.maximum(selected.sum(axis=1, keepdims=True), np.finfo(np.float64).tiny)
        first_kept = np.argmax(keep.astype(np.int32), axis=1)[:, None]
        filler = np.take_along_axis(before, first_kept, axis=1).repeat(TOP_K, axis=1)
        ids = np.where(keep, before, filler)
        return block_route_from_plan(
            plan, lanes=lanes, probs=probs, ids=ids.astype(np.int64), weights=weights.astype(np.float32),
            dropped=tuple(float(v) for v in dropped.tolist()),
        )
    n = x.shape[0]
    all_kept_list = [bool(v) for v in np.all(keep, axis=1)]
    if all(all_kept_list):
        # 全 token の元の top-10 がすべて利用可能集合 A_j に含まれるため refill 再ソートは不要（値は bit 一致）
        used_rows = tuple(tuple(row) for row in lanes.tolist())
        return block_route_from_plan(
            plan, lanes=lanes, probs=probs, ids=lanes, weights=original.astype(np.float32),
            dropped=tuple(float(v) for v in dropped.tolist()), used=used_rows,
            refilled=(0,) * n,
        )
    need = np.asarray([j for j, ok in enumerate(all_kept_list) if not ok], dtype=np.intp)
    avail_sub = np.repeat(res_mask[None, :], need.size, axis=0)
    for k_i, j in enumerate(need.tolist()):
        seen = plan.visible[j]
        if seen:
            avail_sub[k_i, list(seen)] = True
    ids_sub, w_sub, usable_sub = refill_select(x[need], avail_sub)
    if need.size == n:
        ids, weights, usable = ids_sub, w_sub, usable_sub
        ref_counts = refilled_counts(ids, usable, before)
    else:
        ids = lanes.copy()
        weights = original.astype(np.float32).copy()
        usable = np.ones((n, TOP_K), dtype=bool)
        ids[need] = ids_sub
        weights[need] = w_sub
        usable[need] = usable_sub
        ref_counts = np.zeros(n, dtype=np.int64)
        ref_counts[need] = refilled_counts(ids_sub, usable_sub, before[need])
    used_rows = tuple(
        tuple(row) if all_kept_list[j] else tuple(int(e) for e, u in zip(ids[j].tolist(), usable[j].tolist(), strict=True) if u)
        for j, row in enumerate(ids.tolist())
    )
    return block_route_from_plan(
        plan, lanes=lanes, probs=probs, ids=ids, weights=weights,
        dropped=tuple(float(v) for v in dropped.tolist()), used=used_rows,
        refilled=tuple(int(v) for v in ref_counts.tolist()),
    )


def dynamic_route(raw: np.ndarray, resident: tuple[int, ...], used: tuple[int, ...], policy: DynamicPolicy, *,
                  phase: Phase) -> DynamicRoute:
    """phase に応じて decode・prefill の routing を選ぶ（torch 版 `dynamic_route` と同じ入出力）。"""
    if phase == "decode":
        return decode_route(raw, resident, used, policy)
    if phase == "prefill":
        return prefill_route(raw, resident, policy)
    raise BlockError("BLOCK dynamic routing phase must be decode or prefill")


__all__ = ["block_route", "decode_route", "dynamic_route", "prefill_route", "refill_select", "refilled_counts"]
