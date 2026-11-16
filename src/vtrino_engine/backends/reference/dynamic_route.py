"""動的 cache の routing 本体（torch・CPU 参照・1 層ぶん）。学習側 `route_threshold` と数式を一致させる。

torch を使うため core（routed・p2t・model）には置かず、CPU 参照 backend の側に置く（core の不変条件は tests/test_package.py）。
型（DynamicPolicy・DynamicRoute・Phase）だけは core の `routed.dynamic_types` を使う。

decode（1 token ずつ、または少数の token）:
- 元の top-10 は mask 前の raw logit の降順（同点は expert 番号の昇順）。元の重みは top-10 内の softmax。
- 確率は full-512 softmax（再正規化前）。cache に無く確率が閾値以上の lane を候補にする。
- 候補のうち順位が layer_cap 以内、かつ token の残り上限（token_cap − 既使用）以内のものを読む。
- 常駐にも読込みにも何も残らない token は、上限を超えても top-1 を 1 個だけ読む（救済、forced）。
- 残した lane（常駐＋読込み）の重みを和 1 に再正規化する。捨てた mass は元の top-10 の正規化 mass。

prefill（chunk 単位）:
- chunk 内の需要（token ごとの元の top-10 の重みの和）を expert ごとに足す。cache に無い expert のうち需要の高い
  prefill_cap 個だけ読む（閾値は使わない）。読んだ expert を chunk の間だけ使える。
- chunk の中で lane が 1 つも残らない token は top-1 を救済で読む（forced）。読込み数は loads に含める。

フィラー lane（重み 0）は残した最初の lane の ID に向ける（常に有効な ID で、新しい読込みを起こさない）。
学習側は常駐の最小 ID を使うが、重み 0 の lane は数値に効かない。
"""

from __future__ import annotations

import torch

from vtrino_engine.routed.dynamic_types import DynamicPolicy, DynamicRoute, Phase

TOP_K = 10
EXPERTS = 512


def _top10(raw: torch.Tensor) -> torch.Tensor:
    """mask 前 logit の上位 10 expert（降順、同点は ID 昇順）。"""
    return torch.argsort(raw, dim=-1, descending=True, stable=True)[:, :TOP_K]


def _check_inputs(logits: torch.Tensor, resident: tuple[int, ...], used: tuple[int, ...], phase: Phase) -> None:
    """形・範囲・語彙を検査する（黙って直さない）。"""
    if logits.ndim != 2 or logits.shape[1] != EXPERTS or not torch.isfinite(logits).all():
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
    selected = original * keep
    weights = selected / selected.sum(1, keepdim=True).clamp_min(torch.finfo(selected.dtype).tiny)
    first_kept = keep.to(torch.int32).argmax(1, keepdim=True)
    filler = before.gather(1, first_kept).expand_as(before)
    ids = torch.where(keep, before, filler)
    dropped = (original * ~keep).sum(1)
    added = extra.sum(1).to(torch.int64)
    hits = (resident_lane & keep).sum(1).to(torch.int64)
    misses = (~resident_lane).sum(1).to(torch.int64)  # top-10 のうち常駐でない lane（読込みの候補の母数）
    loads = tuple(sorted({int(e) for e in before[extra].tolist()}))
    kept = tuple(sorted({int(e) for e in ids[keep].tolist()}))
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
    )


def prefill_route(raw: torch.Tensor, resident: tuple[int, ...], policy: DynamicPolicy) -> DynamicRoute:
    """prefill の chunk の routing。chunk 内の需要（top-10 の重みの和）が高い cache 外 expert を prefill_cap 個だけ読む。"""
    _check_inputs(raw, resident, (0,) * raw.shape[0], "prefill")
    x = raw.float()
    n = x.shape[0]
    before = _top10(x)
    original = torch.softmax(x.gather(1, before), dim=-1)
    dev = raw.device  # 生成する補助 tensor は入力と同じ device（CUDA の入力に CPU の補助を混ぜない）
    demand = torch.zeros(EXPERTS, dtype=torch.float64, device=dev)
    demand.index_add_(0, before.reshape(-1), original.reshape(-1).double())
    res_mask = torch.zeros(EXPERTS, dtype=torch.bool, device=dev)
    if resident:
        res_mask[list(resident)] = True
    outside = (~res_mask).nonzero().flatten()
    ranked = sorted((int(e) for e in outside.tolist() if demand[e] > 0), key=lambda e: (-float(demand[e]), e))
    loads_set = set(ranked[: policy.prefill_cap])
    pool = res_mask.clone()
    for e in loads_set:
        pool[e] = True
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
    selected = original * keep
    weights = selected / selected.sum(1, keepdim=True).clamp_min(torch.finfo(selected.dtype).tiny)
    first_kept = keep.to(torch.int32).argmax(1, keepdim=True)
    ids = torch.where(keep, before, before.gather(1, first_kept).expand_as(before))
    dropped = (original * ~keep).sum(1)
    hits = (res_mask[before] & keep).sum(1).to(torch.int64)
    misses = (~res_mask[before]).sum(1).to(torch.int64)
    zeros = tuple(0 for _ in range(n))
    return DynamicRoute(
        ids=ids.to(torch.int64),
        weights=weights.to(torch.float32),
        added=zeros,
        dropped=tuple(float(v) for v in dropped.tolist()),
        forced=tuple(bool(v) for v in forced.tolist()),
        hits=tuple(int(v) for v in hits.tolist()),
        misses=tuple(int(v) for v in misses.tolist()),
        loads=tuple(sorted(loads_set)),
        kept=tuple(sorted({int(e) for e in ids[keep].tolist()})),
        used_out=zeros,
    )


def dynamic_route(
    raw: torch.Tensor, resident: tuple[int, ...], used: tuple[int, ...], policy: DynamicPolicy, *, phase: Phase
) -> DynamicRoute:
    """phase に応じて decode・prefill の routing を選ぶ。学習側との一致は decode_route で検査する。"""
    if phase == "decode":
        return decode_route(raw, resident, used, policy)
    return prefill_route(raw, resident, policy)
