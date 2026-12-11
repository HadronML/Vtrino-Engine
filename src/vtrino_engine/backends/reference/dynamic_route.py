"""動的 cache の routing 本体（torch・CPU 参照・1 層ぶん）。学習側 `route_threshold` と数式を一致させる。

torch を使うため core（routed・p2t・model）には置かず、CPU 参照 backend の側に置く（core の不変条件は tests/test_package.py）。
型（DynamicPolicy・DynamicRoute・Phase）だけは core の `routed.dynamic_types` を使う。

decode（1 token ずつ、または少数の token）:
- 元の top-10 は mask 前の raw logit の降順（同点は expert 番号の昇順）。元の重みは top-10 内の softmax。
- 確率は full-512 softmax（再正規化前）。cache に無く確率が閾値以上の lane を候補にする。
- 候補のうち順位が layer_cap 以内、かつ token の残り上限（token_cap − 既使用）以内のものを読む。
- 常駐にも読込みにも何も残らない token は、上限を超えても top-1 を 1 個だけ読む（救済、forced）。
- 捨てた mass は元の top-10 の正規化 mass のうち使えなかった分（選択の方式に依らない）。

prefill（chunk 単位）:
- chunk 内の需要（token ごとの元の top-10 の重みの和）を expert ごとに足す。cache に無い expert のうち需要の高い
  prefill_cap 個だけ読む（閾値は使わない）。読んだ expert を chunk の間だけ使える。
- chunk の中で lane が 1 つも残らない token は top-1 を救済で読む（forced）。読込み数は loads に含める。

計算する expert の選択（`DynamicPolicy.selection`、E-H11）:
- refill（既定）: 使える集合 A = cache ∪ 読込み（decode はその token の読込み、prefill は chunk の読込み全体）から router の
  logit 上位 10 個を選び直し（同点は ID 昇順）、その 10 個の logit の softmax を重みにする（legacy と同じ式。学習側
  V1-Flash `route_threshold` の refill と同じ演算列）。|A| < 10 の残りの lane は A の最小 ID・重み 0（学習側と同じ）。
- drop（比較用）: 残した lane（常駐＋読込み）の重みを和 1 に再正規化する。フィラー lane（重み 0）は残した最初の lane の ID に
  向ける（常に有効な ID で、新しい読込みを起こさない。学習側は常駐の最小 ID だが、重み 0 の lane は数値に効かない）。
"""

from __future__ import annotations

import torch

from vtrino_engine.errors import BlockError
from vtrino_engine.routed.dynamic_types import DynamicPolicy, DynamicRoute, Phase

TOP_K = 10
EXPERTS = 512


def _top10(raw: torch.Tensor) -> torch.Tensor:
    """mask 前 logit の上位 10 expert（降順、同点は ID 昇順）。"""
    if raw.device.type == "cuda" and raw.ndim == 2 and int(raw.shape[1]) == EXPERTS and int(raw.shape[0]) >= 1:
        from vtrino_engine.backends.torch_device.fused_routed_int8 import top10_e512_cuda

        fast = top10_e512_cuda(raw)
        if fast is not None:
            return fast
    return torch.argsort(raw, dim=-1, descending=True, stable=True)[:, :TOP_K]


def refill_select(x: torch.Tensor, available: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """refill の選択: 使える集合（token×512 の bool）の中の logit 上位 10 個と、その 10 個の softmax の重み。

    学習側 V1-Flash `route_threshold`（selection='refill'）と同じ演算列（mask → 安定降順 argsort → gather → softmax）。
    戻りは (ids int64 [N,10], weights [N,10]（x の dtype）, usable bool [N,10])。usable が偽の lane は重み 0・ID は A の最小 ID。
    使える expert が 1 個も無い token は BLOCK（救済があるので routing の中では起きない）。
    """
    if available.shape != x.shape or available.dtype != torch.bool:
        raise BlockError("BLOCK refill available mask must be a bool tensor shaped like the logits")
    if not bool(available.any(1).all()):
        raise BlockError("BLOCK refill has no available expert for a token (the rescue must keep at least one)")
    return refill_select_core(x, available)


def refill_select_core(x: torch.Tensor, available: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`refill_select` の演算列だけ（検査なし・host への読出しなし・固定 shape）。E-H12 の device routing が使う。

    使える expert が無い token の検査は呼出側が持つ（device routing は救済で構造上起きないことを error 印で確かめる）。
    """
    masked = x.masked_fill(~available, -torch.inf)
    order = torch.argsort(masked, dim=1, descending=True, stable=True)[:, :TOP_K]
    usable = available.gather(1, order)
    chosen = x.gather(1, order).masked_fill(~usable, -torch.inf)
    weights = torch.softmax(chosen, -1).masked_fill(~usable, 0.0)
    filler = available.to(torch.int32).argmax(1, keepdim=True).expand_as(order)
    ids = torch.where(usable, order, filler)
    return ids, weights, usable


def refilled_counts(ids: torch.Tensor, usable: torch.Tensor, before: torch.Tensor) -> torch.Tensor:
    """token ごとに、計算に使う lane（usable）のうち元の top-10 の外から選び直した数。"""
    in_top = (ids[:, :, None] == before[:, None, :]).any(-1)
    return (usable & ~in_top).sum(1)


def _check_inputs(logits: torch.Tensor, resident: tuple[int, ...], used: tuple[int, ...], phase: Phase, *,
                  check_finite: bool = True) -> None:
    """形・範囲・語彙を検査する（黙って直さない）。"""
    if logits.ndim != 2 or logits.shape[1] != EXPERTS or (check_finite and not torch.isfinite(logits).all()):
        raise ValueError("BLOCK dynamic routing logits must be a finite [N, 512] tensor")
    if phase not in ("decode", "prefill"):
        raise ValueError("BLOCK dynamic routing phase must be decode or prefill")
    if phase == "decode" and len(used) != logits.shape[0]:
        raise ValueError("BLOCK used counts must have one entry per token")
    if any(type(e) is not int or not 0 <= e < EXPERTS for e in resident) or len(set(resident)) != len(resident):
        raise ValueError("BLOCK resident expert IDs must be unique integers in [0, 512)")


def decode_route(raw: torch.Tensor, resident: tuple[int, ...], used: tuple[int, ...], policy: DynamicPolicy) -> DynamicRoute:
    """decode の routing（学習側 route_threshold と同じ規則）。raw は token×512 の mask 前 logit（FP32）。"""
    _check_inputs(raw, resident, used, "decode")
    x = raw.float()
    n = x.shape[0]
    before = _top10(x)
    logits10 = x.gather(1, before)
    original = torch.softmax(logits10, dim=-1)
    probability = torch.softmax(x, dim=-1).gather(1, before)
    dev = raw.device  # 生成する補助 tensor は入力と同じ device（CUDA の入力に CPU の補助を混ぜない）
    res_mask = torch.zeros(EXPERTS, dtype=torch.bool, device=dev)
    if resident:
        res_mask[list(resident)] = True
    resident_lane = res_mask[before]
    candidate = ~resident_lane & (probability >= policy.threshold)
    rank = candidate.to(torch.int32).cumsum(1)
    used_t = torch.tensor(used, dtype=torch.int32, device=dev)
    remaining = (policy.token_cap - used_t).clamp(min=0)
    extra = candidate & (rank <= policy.layer_cap) & (rank <= remaining[:, None])
    none_left = ~(resident_lane | extra).any(1)
    forced = torch.zeros_like(extra)
    forced[:, 0] = none_left  # 救済: 上限を超えても top-1 を 1 個だけ読む
    extra = extra | forced
    keep = resident_lane | extra
    if policy.selection == "drop":
        selected = original * keep
        weights = selected / selected.sum(1, keepdim=True).clamp_min(torch.finfo(selected.dtype).tiny)
        first_kept = keep.to(torch.int32).argmax(1, keepdim=True)
        filler = before.gather(1, first_kept).expand_as(before)
        ids = torch.where(keep, before, filler)
        kept = tuple(sorted({int(e) for e in ids[keep].tolist()}))
        refilled = tuple(0 for _ in range(n))
    else:
        # refill: 読込んだ lane を使える集合へ足し、使える中の logit 上位 10 個で softmax（学習側と同じ演算列）。
        available = res_mask.expand(n, EXPERTS).clone()
        available.scatter_(1, before, extra | available.gather(1, before))
        ids, weights, usable = refill_select(x, available)
        kept = tuple(sorted({int(e) for e in ids[usable].tolist()}))
        refilled = tuple(int(v) for v in refilled_counts(ids, usable, before).tolist())
    dropped = (original * ~keep).sum(1)
    added = extra.sum(1).to(torch.int64)
    hits = (resident_lane & keep).sum(1).to(torch.int64)
    misses = (~resident_lane).sum(1).to(torch.int64)  # top-10 のうち常駐でない lane（読込みの候補の母数）
    loads = tuple(sorted({int(e) for e in before[extra].tolist()}))
    used_out = tuple(int(v) for v in (used_t + added.to(torch.int32)).tolist())
    return DynamicRoute(
        ids=ids.to(torch.int64),
        weights=weights.to(torch.float32),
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


def prefill_route(raw: torch.Tensor, resident: tuple[int, ...], policy: DynamicPolicy) -> DynamicRoute:
    """prefill の chunk の routing。chunk 内の需要（top-10 の重みの和）が高い cache 外 expert を prefill_cap 個だけ読む。

    refill の使える集合は、chunk の全 token で共通の cache ∪ chunk の読込み（救済の top-1 を含む。読込みは計算の前に全て揃う）。
    """
    dev = raw.device  # 生成する補助 tensor は入力と同じ device（CUDA の入力に CPU の補助を混ぜない）
    defer_fin = dev.type == "cuda"
    _check_inputs(raw, resident, (0,) * raw.shape[0], "prefill", check_finite=not defer_fin)
    x = raw.float()
    n = x.shape[0]
    before = _top10(x)
    original = torch.softmax(x.gather(1, before), dim=-1)
    demand = torch.zeros(EXPERTS + (1 if defer_fin else 0), dtype=torch.float64, device=dev)
    demand[:EXPERTS].index_add_(0, before.reshape(-1), original.reshape(-1).double())
    if defer_fin:
        demand[EXPERTS] = torch.isfinite(raw).all().to(torch.float64)
    res_set = set(resident)
    # E-H19/E-H30/E-H38c: 有限フラグと demand を 1 回の D2H へ束ね、層先頭の余分な GPU 同期を省く（検査・値は bit 一致）。
    host_demand = demand.to("cpu").tolist()
    if defer_fin and host_demand[EXPERTS] == 0.0:
        raise ValueError("BLOCK dynamic routing logits must be a finite [N, 512] tensor")
    ranked = sorted((e for e in range(EXPERTS) if e not in res_set and host_demand[e] > 0), key=lambda e: (-host_demand[e], e))
    loads_set = set(ranked[: policy.prefill_cap])
    # E-H40e: res_mask と pool を CPU で連続配列として一括構築し 1 回の H2D で転送する（fancy indexing の暗黙同期を排除）
    masks_host = torch.zeros((2, EXPERTS), dtype=torch.bool, device="cpu")
    if resident:
        masks_host[0, list(resident)] = True
        masks_host[1, list(resident)] = True
    if loads_set:
        masks_host[1, sorted(loads_set)] = True
    masks_dev = masks_host.to(dev, non_blocking=(dev.type == "cuda"))
    res_mask = masks_dev[0]
    pool = masks_dev[1]
    in_pool = pool[before]
    any_left = in_pool.any(1)
    forced = torch.zeros(n, dtype=torch.bool, device=dev)
    if not bool(any_left.all()):
        for row in torch.nonzero(~any_left).flatten().tolist():
            forced[row] = True
            top1 = int(before[row, 0])
            loads_set.add(top1)
            pool[top1] = True
            in_pool[row, 0] = True
    keep = in_pool
    if policy.selection == "drop":
        selected = original * keep
        weights = selected / selected.sum(1, keepdim=True).clamp_min(torch.finfo(selected.dtype).tiny)
        first_kept = keep.to(torch.int32).argmax(1, keepdim=True)
        ids = torch.where(keep, before, before.gather(1, first_kept).expand_as(before))
        kept_mask = torch.zeros(EXPERTS, dtype=torch.int32, device=dev).scatter_add_(
            0, ids.reshape(-1), keep.reshape(-1).to(torch.int32)
        ) > 0
        refilled_t: torch.Tensor | None = None
    else:
        fast_refill = None
        if dev.type == "cuda" and x.shape[1] == EXPERTS and (res_set or loads_set):
            from vtrino_engine.backends.torch_device.fused_routed_int8 import refill_select_e512_cuda

            fast_refill = refill_select_e512_cuda(x, pool)
        if fast_refill is not None:
            ids, weights, usable = fast_refill
        else:
            ids, weights, usable = refill_select(x, pool.expand(n, EXPERTS).clone())
        # E-H40e: `ids[usable]` は暗黙の nonzero D2H 同期を起こすため scatter_add_ で GPU 完結させる
        kept_mask = torch.zeros(EXPERTS, dtype=torch.int32, device=dev).scatter_add_(
            0, ids.reshape(-1), usable.reshape(-1).to(torch.int32)
        ) > 0
        refilled_t = refilled_counts(ids, usable, before).to(torch.int64)
    dropped = (original * ~keep).sum(1)
    hits = (res_mask[before] & keep).sum(1).to(torch.int64)
    misses = (~res_mask[before]).sum(1).to(torch.int64)
    zeros = (0,) * n
    # E-H30 / E-H40: 統計 tensor と kept_mask を一括で host へ移し、不要な Python int()/float() ループを排除（bit 一致）
    if dev.type == "cuda":
        int_rows = [hits, misses, forced.to(torch.int64)]
        if refilled_t is not None:
            int_rows.append(refilled_t)
        packed_cpu = torch.stack(int_rows, dim=0).to("cpu", non_blocking=True)
        dropped_cpu = dropped.to("cpu", non_blocking=True)
        kept_cpu = kept_mask.to("cpu")  # ここで 1 回だけ同期
        packed_list = packed_cpu.tolist()
        hits_t = tuple(packed_list[0])
        misses_t = tuple(packed_list[1])
        forced_t = tuple(bool(v) for v in packed_list[2])
        refilled = tuple(packed_list[3]) if refilled_t is not None else zeros
        dropped_t = tuple(dropped_cpu.tolist())
        kept = tuple(i for i, flag in enumerate(kept_cpu.tolist()) if flag)
    else:
        hits_t = tuple(int(v) for v in hits.tolist())
        misses_t = tuple(int(v) for v in misses.tolist())
        forced_t = tuple(bool(v) for v in forced.tolist())
        refilled = tuple(int(v) for v in refilled_t.tolist()) if refilled_t is not None else zeros
        dropped_t = tuple(float(v) for v in dropped.tolist())
        kept = tuple(i for i, flag in enumerate(kept_mask.tolist()) if flag)
    return DynamicRoute(
        ids=ids.to(torch.int64),
        weights=weights.to(torch.float32),
        added=zeros,
        dropped=dropped_t,
        forced=forced_t,
        hits=hits_t,
        misses=misses_t,
        loads=tuple(sorted(loads_set)),
        kept=kept,
        used_out=zeros,
        refilled=refilled,
    )


def dynamic_route(
    raw: torch.Tensor, resident: tuple[int, ...], used: tuple[int, ...], policy: DynamicPolicy, *, phase: Phase
) -> DynamicRoute:
    """phase に応じて decode・prefill の routing を選ぶ。学習側との一致は decode_route で検査する。"""
    if phase == "decode":
        return decode_route(raw, resident, used, policy)
    return prefill_route(raw, resident, policy)
