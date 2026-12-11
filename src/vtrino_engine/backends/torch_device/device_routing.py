"""E-H12 段 1: P2T v2 の検証 block の routing と LRU の touch を、device 上の固定 shape の tensor 演算にする。

正本は reference（`backends/reference/dynamic_block_route.block_route`・`routed/dynamic_block.plan_block`・
`routed/dynamic_runtime.DynamicRouting.commit_block`）。ここは同じ演算列を、host への読出し（item・tolist・cpu・numpy・
bool 判定）と可変長の tensor（nonzero・masked_select・unique・bool の添字）を使わずに書いたもの。CUDA graph に入れられる。

1 層の routing（`device_block_route`）:
- 元の top-10（安定降順の argsort）、top-10 内の softmax、full-512 の softmax の確率、読込みの候補（cache に無い・
  確率 ≥ 閾値・確率 > 0）、読込みの優先順（確率の降順・同点は ID 昇順。numpy の lexsort と同じ）。
- token ごとの読込み（room = min(layer_cap, max(0, token_cap − 既使用))、同じ層で先の token が読んだものは除く）は
  token の逐次（B ≤ 8 の固定回数の Python ループ、各回は固定 shape の演算）。
- 救済（使える lane が無い token は top-1 を 1 個）と見える読込み（union は block 全体、causal は 0..j）も token の逐次。
- 計算する expert は refill（使える集合 A_j = cache ∪ 見える読込み の logit 上位 10 個と softmax、`refill_select_core`）
  か drop（使える lane の再正規化）。式は reference と同じ torch 演算。
- 戻りは `DeviceBlockRoute`（全て device の tensor）。読込みが要るか（`n_loads`）も device の値で、host は必要な時だけ読む。

block 末の反映（`device_touch_commit`）:
- 読込みの無い block（全 hit）は、LRU の変化が「計算に使った常駐の touch」だけになる。touch の並び（token 順 → 層順 →
  touch 順）の事象番号を stamp にし、`scatter_reduce(amax)` で最後の touch を各 key の stamp にする。並び＝stamp の昇順で、
  OrderedDict の move_to_end の列と同じ（新しい stamp は既存の全 stamp より大きい）。
- 読込みのある block は、host が置き場への byte 転送に関わる（読込みの発行）ので、追い出しを含む反映は host の正本
  （`DynamicRouting.commit_block`）で行い、結果を device へ写す（`DeviceLRU.push`）。host の並びは device の stamp から
  戻す（`DeviceLRU.order`）。この分担は `DeviceDynamicRouting`（`device_dynamic.py`）が持つ。

error 印（`DeviceErrors`）: host で即時に BLOCK できない検査（非有限の logits、救済後も使える expert が無い token）は
device の印に OR し、forward 末の 1 回の読出しで BLOCK する（黙って続けない）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from vtrino_engine.backends.reference.dynamic_route import refill_select_core, refilled_counts
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.dynamic import DynamicResident, Key
from vtrino_engine.routed.dynamic_types import DynamicPolicy

TOP = 10
EXPERTS = 512
LAYERS = 48
SEMANTICS = ("union", "causal")
ERR_NONFINITE = 1  # router の logits に非有限値
ERR_NO_AVAILABLE = 2  # 救済の後も使える expert が無い token（構造上起きない。起きたら BLOCK）
ERR_NAMES = {ERR_NONFINITE: "non-finite router logits", ERR_NO_AVAILABLE: "a token has no available expert after the rescue"}


def max_token_loads(policy: DynamicPolicy) -> int:
    """1 token・1 層の読込みの最大数（layer_cap ＋ 救済 1）。`DeviceBlockRoute.token_loads` の列数。"""
    return policy.layer_cap + 1


@dataclass(frozen=True)
class DeviceBlockRoute:
    """1 層の検証 block の routing（device の tensor だけ）。形は B（token 数）と policy だけで決まる（固定 shape）。

    - ids・weights: routed_moe へ渡す [B,10]（int64・FP32）。reference の `BlockRoute.ids・weights` と bit 一致。
    - token_loads: token ごとの読込み（読んだ順、救済の top-1 は末尾）。[B, layer_cap+1]、空きは −1。
    - used_ids: token ごとに計算に使う expert（touch の順。refill は logit の降順、drop は lane の順）。[B,10]、空きは −1。
    - used_out: token ごとの既使用数（次の層へ渡す）。[B] int64。
    - loads: この層で読む expert の印（全 token の和集合・救済を含む）。[512] bool。n_loads はその数（[] int64）。
    - added・forced・hits・misses・refilled・dropped・retention: reference の BlockRoute と同じ意味の token ごとの値。
    - lanes・lane_probs・keep: 元の top-10 の ID・確率（FP32）・使える lane。
    """

    ids: Tensor
    weights: Tensor
    token_loads: Tensor
    used_ids: Tensor
    used_out: Tensor
    loads: Tensor
    n_loads: Tensor
    added: Tensor
    forced: Tensor
    hits: Tensor
    misses: Tensor
    refilled: Tensor
    dropped: Tensor
    retention: Tensor
    lanes: Tensor
    lane_probs: Tensor
    keep: Tensor


def _probability_order(probs: Tensor, lanes: Tensor) -> Tensor:
    """lane の添字を確率の降順・同点は ID 昇順に並べる（numpy の `np.lexsort((lanes, -probs))` と同じ順）。

    先に ID の昇順へ並べ（lane の ID は token 内で相異なる）、次に −確率で安定に並べる（同点は ID の昇順が残る）。
    """
    by_id = torch.argsort(lanes, dim=1, stable=True)
    neg = (-probs).gather(1, by_id)
    return by_id.gather(1, torch.argsort(neg, dim=1, stable=True))


def _scatter_mask(index: Tensor, values: Tensor, size: int) -> Tensor:
    """index（1 次元、相異なる）の位置に values（bool）を置いた [size] の bool。固定 shape。"""
    return torch.zeros(size, dtype=torch.bool, device=index.device).scatter(0, index, values)


def device_block_route(raw: Tensor, *, resident_row: Tensor, used: Tensor, policy: DynamicPolicy, semantics: str,
                       count_forced_in_used: bool, errors: Tensor | None = None,
                       gpu_row: Tensor | None = None, gpu_standin_rank: int = 0,
                       threshold: float | Tensor | None = None) -> DeviceBlockRoute:
    """検証 block の 1 層の routing（reference `block_route` と同じ演算列、host への読出しなし）。

    raw は [B,512] の mask 前 logit（B は 1〜8）、resident_row はこの層の常駐の印 [512] bool、used は token ごとの
    既使用数 [B] int64（device）。errors（[] int64、device）を与えると、host で即時に検査できない条件の印を OR する。
    形・型の検査（host の値だけを見る）は即時に BLOCK する。
    """
    if semantics not in SEMANTICS:
        raise BlockError(f"BLOCK verify semantics must be union or causal: {semantics!r}")
    if raw.ndim != 2 or raw.shape[1] != EXPERTS or not 1 <= raw.shape[0]:
        raise BlockError("BLOCK verify logits must be a [N, 512] tensor")
    if resident_row.shape != (EXPERTS,) or resident_row.dtype != torch.bool:
        raise BlockError("BLOCK resident row must be a [512] bool tensor")
    n = int(raw.shape[0])
    if used.shape != (n,) or used.dtype != torch.int64:
        raise BlockError("BLOCK used counts must be an int64 tensor with one entry per token")
    dev = raw.device
    x = raw.float()
    if errors is not None:
        errors.bitwise_or_(torch.where(torch.isfinite(x).all(), 0, ERR_NONFINITE))
    lanes = torch.argsort(x, dim=-1, descending=True, stable=True)[:, :TOP]
    original = torch.softmax(x.gather(1, lanes), dim=-1)
    probs = torch.softmax(x, dim=-1).gather(1, lanes)
    res_lane = resident_row[lanes]
    thr: float | Tensor = float(np.float32(policy.threshold)) if threshold is None else (
        threshold if isinstance(threshold, Tensor) else float(np.float32(threshold))
    )  # 閾値は確率と同じ FP32 に丸めてから比べる（plan_block と同じ）。層別閾値時は device の float32[1] をそのまま比較
    cand = (~res_lane) & (probs >= thr) & (probs > 0)
    use_standin = gpu_row is not None and 0 < gpu_standin_rank < TOP
    if use_standin:
        # E-H32 (Strata-HotRod GPU stand-in, opt-in): 上位 K 順位だけ SSD 読込候補とし、下位順位のミスは GPU 常駐で代用する
        cand = cand & (torch.arange(TOP, device=dev)[None, :] < gpu_standin_rank)
    order = _probability_order(probs, lanes)
    lanes_o = lanes.gather(1, order)
    cand_o = cand.gather(1, order)
    room = torch.clamp(policy.token_cap - used, min=0).clamp(max=policy.layer_cap)
    lmax = max_token_loads(policy)

    # 1) token ごとの読込み（token の逐次。先の token が同じ層で読むと決めた expert は除く）
    loaded = torch.zeros(EXPERTS, dtype=torch.bool, device=dev)
    mine_rows: list[Tensor] = []
    loads_rows: list[Tensor] = []
    count_rows: list[Tensor] = []
    for j in range(n):
        ok = cand_o[j] & ~loaded[lanes_o[j]]
        rank = torch.cumsum(ok.to(torch.int64), 0)
        take = ok & (rank <= room[j])
        mine = _scatter_mask(lanes_o[j], take, EXPERTS)
        loaded = loaded | mine
        slot = torch.where(take, rank - 1, lmax)  # 読んだ順の位置（空きは捨て列）
        row = torch.full((lmax + 1,), -1, dtype=torch.int64, device=dev).scatter(0, slot, torch.where(take, lanes_o[j], -1))
        mine_rows.append(mine)
        loads_rows.append(row[:lmax])
        count_rows.append(take.sum())

    # 2) 使える lane・救済・見える読込み（token の逐次。union は block 全体、causal は 0..j）
    prefix = torch.zeros(EXPERTS, dtype=torch.bool, device=dev)
    lane_pos = torch.arange(TOP, device=dev)
    keep_rows: list[Tensor] = []
    forced_rows: list[Tensor] = []
    visible_rows: list[Tensor] = []
    for j in range(n):
        if semantics == "union":
            visible = loaded
        else:
            prefix = prefix | mine_rows[j]
            visible = prefix
        keep = res_lane[j] | visible[lanes[j]]
        forced = ~keep.any()
        top_k = order[j, :1]  # [1]（0 次元の tensor で添字すると host へ読み出すので、gather で取る）
        top = lanes[j].gather(0, top_k)
        keep = keep | (forced & (lane_pos == top_k))
        top_mask = _scatter_mask(top, forced.reshape(1), EXPERTS)
        loaded = loaded | top_mask
        prefix = prefix | top_mask
        visible = visible | top_mask
        # 救済の top-1 は token の読込みの末尾（位置 = 救済前の読込み数 ≤ layer_cap）
        at = torch.where(forced, count_rows[j], lmax)
        loads_rows[j] = torch.cat([loads_rows[j], loads_rows[j].new_full((1,), -1)]).scatter(0, at.reshape(1), top)[:lmax]
        keep_rows.append(keep)
        forced_rows.append(forced)
        visible_rows.append(visible)

    keep = torch.stack(keep_rows)
    forced_t = torch.stack(forced_rows)
    token_loads = torch.stack(loads_rows)
    added = torch.stack(count_rows) + forced_t.to(torch.int64)
    used_out = used + (added if count_forced_in_used else added - forced_t.to(torch.int64))
    probs64 = probs.double()
    total = probs64.sum(1)
    retention = torch.where(total > 0, (probs64 * keep).sum(1) / torch.where(total > 0, total, 1.0), 0.0)
    hits = (res_lane & keep).sum(1)
    misses = (~res_lane).sum(1)
    dropped = (original * ~keep).sum(1)
    if policy.selection == "drop":
        selected = original * keep
        weights = selected / selected.sum(1, keepdim=True).clamp_min(torch.finfo(selected.dtype).tiny)
        first_kept = keep.to(torch.int32).argmax(1, keepdim=True)
        ids = torch.where(keep, lanes, lanes.gather(1, first_kept).expand_as(lanes))
        used_ids = torch.where(keep, lanes, -1)
        refilled = torch.zeros(n, dtype=torch.int64, device=dev)
    else:
        available = resident_row.unsqueeze(0) | torch.stack(visible_rows)
        if use_standin and gpu_row is not None:
            top_k_mask = torch.zeros((n, EXPERTS), dtype=torch.bool, device=dev)
            top_k_mask.scatter_(1, lanes[:, :gpu_standin_rank], True)
            standin_avail = (available & top_k_mask) | gpu_row.unsqueeze(0)
            available = torch.where(gpu_row.sum() >= TOP, standin_avail, available)
        if errors is not None:
            errors.bitwise_or_(torch.where(available.any(1).all(), 0, ERR_NO_AVAILABLE))
        ids, weights, usable = refill_select_core(x, available)
        used_ids = torch.where(usable, ids, -1)
        refilled = refilled_counts(ids, usable, lanes)
    return DeviceBlockRoute(
        ids=ids.to(torch.int64), weights=weights.to(torch.float32), token_loads=token_loads, used_ids=used_ids.to(torch.int64),
        used_out=used_out, loads=loaded, n_loads=loaded.sum(), added=added, forced=forced_t, hits=hits, misses=misses,
        refilled=refilled.to(torch.int64), dropped=dropped, retention=retention, lanes=lanes, lane_probs=probs, keep=keep,
    )


class DeviceLRU:
    """動的 cache の常駐の印・LRU の並び（stamp）・物理 slot の対応表の device 側の写し。

    host の `DynamicResident` が置き場（bytes・追い出し・予備）の正本で、device はその写しに全 hit の block の touch を
    積む（`touch_commit`）。並びは stamp の昇順（先頭が最も古い＝追い出し候補）。stamp は相異なる int64。
    - `push(resident)`: host の並び・常駐・slot を device へ写す（host が置き場を変えた後）。
    - `order()`: device の並びを host の key 列で返す（host への読出し 1 回）。host の操作の前に戻すのに使う。
    """

    def __init__(self, device: torch.device, *, layers: int = LAYERS, experts: int = EXPERTS) -> None:
        """寸法だけを受ける（中身は push で入れる）。stamp と slot は捨て列 1 個を末尾に持つ（固定 shape の scatter 用）。"""
        self.device = device
        self.layers, self.experts = layers, experts
        keys = layers * experts
        self.keys = keys
        self.resident = torch.zeros((layers, experts), dtype=torch.bool, device=device)
        self.stamp = torch.zeros(keys + 1, dtype=torch.int64, device=device)
        self.slot = torch.full((keys + 1,), -1, dtype=torch.int64, device=device)
        self.tail = torch.zeros((), dtype=torch.int64, device=device)  # 最後に使った stamp（次の touch は tail+1 から）
        self.touches = torch.zeros((), dtype=torch.int64, device=device)  # host へ戻していない touch の数（DynamicResident.hits）
        self._events: dict[tuple[int, int], Tensor] = {}  # (accepted, layers) → 事象番号の表（形ごとに 1 回作る）
        # E-H35d: CUDA の push() で pageable H2D 同期（3 回/step）を消すための pinned staging buffer
        if self.device.type == "cuda":
            self._pin_res: Tensor | None = torch.zeros((layers, experts), dtype=torch.bool, pin_memory=True)
            self._pin_stamp: Tensor | None = torch.zeros((keys + 1,), dtype=torch.int64, pin_memory=True)
            self._pin_slot: Tensor | None = torch.full((keys + 1,), -1, dtype=torch.int64, pin_memory=True)
            self._pin_ev: torch.cuda.Event | None = torch.cuda.Event()  # type: ignore[no-untyped-call]
            self._pin_inflight = False
        else:
            self._pin_res = self._pin_stamp = self._pin_slot = None
            self._pin_ev = None
            self._pin_inflight = False

    def push(self, resident: DynamicResident) -> None:
        """host の常駐の並び（先頭が古い）・常駐の印・slot の対応表（常駐と予備）を device へ写す（host → device）。"""
        if resident.layers != self.layers or resident.experts != self.experts:
            raise BlockError("BLOCK device LRU geometry does not match the dynamic cache")
        order = resident.order_slots()
        res = np.zeros(self.keys, dtype=bool)
        stamp = np.zeros(self.keys + 1, dtype=np.int64)
        slot = np.full(self.keys + 1, -1, dtype=np.int64)
        flat, slots = order
        if flat.size and (int(flat.min()) < 0 or int(flat.max()) >= self.keys):
            raise BlockError("BLOCK resident key out of the device LRU range")
        # E-H17: 常駐（約 5,500）を Python の key ごとの slot_of で写していたのを、配列でまとめて写す（値は同じ）。
        res[flat] = True
        stamp[flat] = np.arange(flat.size, dtype=np.int64)
        slot[flat] = slots
        for (layer, expert), s in resident.reserved_items():
            slot[layer * self.experts + expert] = s
        if self._pin_res is not None and self._pin_stamp is not None and self._pin_slot is not None:
            if self._pin_inflight and self._pin_ev is not None:
                self._pin_ev.synchronize()
                self._pin_inflight = False
            self._pin_res.numpy()[:] = res.reshape(self.layers, self.experts)
            self._pin_stamp.numpy()[:] = stamp
            self._pin_slot.numpy()[:] = slot
            self.resident.copy_(self._pin_res, non_blocking=True)
            self.stamp.copy_(self._pin_stamp, non_blocking=True)
            self.slot.copy_(self._pin_slot, non_blocking=True)
            if self._pin_ev is not None:
                self._pin_ev.record()
                self._pin_inflight = True
        else:
            self.resident.copy_(torch.from_numpy(res.reshape(self.layers, self.experts)))
            self.stamp.copy_(torch.from_numpy(stamp))
            self.slot.copy_(torch.from_numpy(slot))
        self.tail.fill_(int(flat.size) - 1)
        self.touches.zero_()

    def order(self) -> tuple[list[Key], int]:
        """device の並び（stamp の昇順の key 列）と、host へ戻していない touch の数（host への読出し 1 回）。"""
        res = self.resident.reshape(-1).to("cpu").numpy()
        stamp = self.stamp[: self.keys].to("cpu").numpy()
        touches = int(self.touches.to("cpu"))
        keys = np.flatnonzero(res)
        ranked = keys[np.argsort(stamp[keys], kind="stable")]
        if len(np.unique(stamp[keys])) != len(keys):
            raise BlockError("BLOCK device LRU stamps are not unique (the device order is corrupt)")
        return [(int(k) // self.experts, int(k) % self.experts) for k in ranked], touches

    def set_slots(self, items: list[tuple[Key, int]]) -> None:
        """予備の key の slot を device の対応表へ書く（host が読込みの slot を決めた後。小さい host → device の写し）。"""
        if not items:
            return
        both = torch.tensor([[layer * self.experts + expert for (layer, expert), _ in items], [s for _, s in items]], dtype=torch.int64)
        if self.device.type == "cuda":
            # E-H20: pinned から 1 回の非同期の転送（pageable の 2 回の転送は host と同期していた。値は同じ）
            dev = both.pin_memory().to(self.device, non_blocking=True)
        else:
            dev = both.to(self.device)
        self.slot.index_copy_(0, dev[0], dev[1])

    def _event_index(self, accepted: int, layers: int) -> Tensor:
        """touch の事象番号（token 順 → 層順 → touch 順）の表 [accepted, layers, 10]（形ごとに 1 回だけ作る）。"""
        key = (accepted, layers)
        table = self._events.get(key)
        if table is None:
            table = torch.arange(accepted * layers * TOP, dtype=torch.int64, device=self.device).reshape(accepted, layers, TOP)
            self._events[key] = table
        return table

    def touch_commit(self, used_ids: Tensor, accepted: int) -> None:
        """読込みの無い block の反映（device の演算だけ、host への読出しなし）。

        used_ids は層ごとの `DeviceBlockRoute.used_ids` を層の順に積んだ [B, layers, 10]（空きは −1）。先頭 accepted 個の
        token の touch を、事象の順（token → 層 → touch の順）に stamp へ反映する。不採用 token は touch しない
        （reference の commit_block と同じ）。読込みが無いので常駐の集合・slot は変わらない。
        """
        if type(accepted) is not int or accepted < 1 or accepted > used_ids.shape[0]:
            raise BlockError("BLOCK device touch commit needs 1 ≤ accepted ≤ block size")
        layers = int(used_ids.shape[1])
        if layers != self.layers or used_ids.shape[2] != TOP:
            raise BlockError("BLOCK device touch commit needs [B, layers, 10] used experts")
        used = used_ids[:accepted]
        base = torch.arange(layers, dtype=torch.int64, device=self.device).reshape(1, layers, 1) * self.experts
        valid = used >= 0
        keys = torch.where(valid, base + used.clamp(min=0), self.keys)  # 空きは捨て列
        events = self._event_index(accepted, layers) + self.tail + 1
        self.stamp.scatter_reduce_(0, keys.reshape(-1), events.reshape(-1), reduce="amax", include_self=True)
        self.tail.add_(accepted * layers * TOP)
        self.touches.add_(valid.sum())


def raise_errors(value: int) -> None:
    """device の error 印（host へ読み出した値）を理由付きの BLOCK にする。0 なら何もしない。"""
    if value:
        names = [name for bit, name in ERR_NAMES.items() if value & bit]
        raise BlockError("BLOCK device routing check failed: " + "; ".join(names))


__all__ = ["DeviceBlockRoute", "DeviceLRU", "device_block_route", "max_token_loads", "raise_errors"]
