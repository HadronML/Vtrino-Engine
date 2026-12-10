"""E-H12 段 2: 融合 routed の計画（`routed_fused.plan_routed`＋`make_device_index`）を device の固定 shape の演算で作る。

host の計画（整数の Python）と同じ意味の index を、host への読出しなしで作る。違いは 2 点だけ:
- block の数は固定（10×token 数）。実際の block 数 D は device の値（`n_blocks`）で、D 以降の block は空（全行 −1）。
- 行（rows）は「使う expert を集めた配列」ではなく、device slot の buffer 全体を指す（blk_row・pair_row は物理 slot の番号）。
  使う expert の bytes を毎層 `torch.stack` で複製しない（変更前は D 個×2.76MB を層ごとに device 内で複製していた）。

前提: token 数 N ≤ BM（=16）。1 token の同じ expert は畳むので、1 expert の計算に入る pair は N 個以下で 1 block に収まる
（host の計画も同じ block 分けになる）。decode（1）と検証 block（≤ 8）が対象で、prefill は host の計画のまま。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from vtrino_engine.backends.reference.ops import BF, bf
from vtrino_engine.backends.torch_device.fused_routed_triton import DeviceIndex
from vtrino_engine.backends.torch_device.routed_fused import BM, TOP_K, Layout, _linear_bf16, dequant_matrix_torch
from vtrino_engine.errors import BlockError

EXPERTS = 512


@dataclass(frozen=True)
class DevicePlan:
    """device の計画。index は融合 kernel の引数（行は物理 slot）、weights は畳んだ重み（combine の引数）。

    n_blocks は実際の block 数（device の 0 次元 int64）、experts は block ごとの expert ID（空き block は 512）。
    """

    index: DeviceIndex
    weights: Tensor
    n_blocks: Tensor
    experts: Tensor
    blocks: int  # 固定の block 数（10×N、kernel の grid）


def device_plan(ids: Tensor, weights: Tensor, slots: Tensor) -> DevicePlan:
    """route の ids・weights（[N,10]、device）と、この層の物理 slot の表（[512] int64、常駐・予備でない expert は −1）から計画を作る。

    畳み（同じ token の同じ expert の lane）は host の `_fold_lanes` と同じ: 先頭の lane だけを計算に入れ、重みは同じ expert の
    lane の重みを lane の順に FP64 で足して FP32 へ丸める（host は Python の float の逐次和を FP32 の tensor にする）。
    """
    if ids.ndim != 2 or ids.shape[1] != TOP_K or weights.shape != ids.shape:
        raise BlockError("BLOCK device plan needs ids and weights shaped [tokens, 10]")
    n = int(ids.shape[0])
    if not 1 <= n <= BM:
        raise BlockError(f"BLOCK device plan supports 1..{BM} tokens (one block per expert): {n}")
    if slots.shape != (EXPERTS,) or slots.dtype != torch.int64:
        raise BlockError("BLOCK device plan needs the layer slot table as int64[512]")
    dev = ids.device
    pairs = n * TOP_K
    if dev.type == "cuda":
        from vtrino_engine.backends.torch_device.fused_routed_int8 import device_plan_cuda

        fast = device_plan_cuda(ids, weights, slots)
        if fast is not None:
            blk_row, blk_tok, blk_pair, slot_index, pair_tok, pair_row, folded, n_blocks, experts = fast
            return DevicePlan(
                index=DeviceIndex(blk_row=blk_row, blk_tok=blk_tok, blk_pair=blk_pair,
                                  slot_index=slot_index, pair_tok=pair_tok, pair_row=pair_row),
                weights=folded, n_blocks=n_blocks, experts=experts, blocks=pairs,
            )
    lane = torch.arange(TOP_K, device=dev)
    same = ids[:, :, None] == ids[:, None, :]  # [N, s, t]
    live = ~(same & (lane[None, :] < lane[:, None])).any(-1)  # lane s は先に同じ expert の lane が無ければ計算に入る
    acc = torch.zeros((n, TOP_K), dtype=torch.float64, device=dev)
    for t in range(TOP_K):  # lane の順の逐次和（host の Python の float と同じ順・同じ FP64）
        acc = acc + torch.where(same[:, :, t], weights[:, t:t + 1].double(), 0.0)
    folded = torch.where(live, acc.float(), 0.0)

    flat_e = ids.reshape(-1)
    flat_live = live.reshape(-1)
    present = torch.zeros(EXPERTS, dtype=torch.int64, device=dev).scatter_reduce(
        0, flat_e, flat_live.to(torch.int64), reduce="amax", include_self=True) > 0
    rank = torch.cumsum(present.to(torch.int64), 0) - 1  # expert → block（ID の昇順）
    n_blocks = present.sum()
    pid = torch.arange(pairs, device=dev)
    before = (flat_e[:, None] == flat_e[None, :]) & flat_live[None, :] & (pid[None, :] < pid[:, None])
    row = rank[flat_e] * BM + before.sum(1)  # block の中の行は pair 番号の昇順
    grid = pairs * BM
    row_pair = torch.full((grid + 1,), -1, dtype=torch.int64, device=dev).scatter(
        0, torch.where(flat_live, row, grid), torch.where(flat_live, pid, -1))[:grid]
    experts = torch.full((pairs + 1,), EXPERTS, dtype=torch.int64, device=dev).scatter(
        0, torch.where(present, rank, pairs), torch.arange(EXPERTS, device=dev))[:pairs]
    blk_row = torch.where(experts < EXPERTS, slots[experts.clamp(max=EXPERTS - 1)], 0).clamp(min=0)
    index = DeviceIndex(
        blk_row=blk_row,
        blk_tok=torch.where(row_pair >= 0, row_pair // TOP_K, -1).to(torch.int32).reshape(pairs, BM).contiguous(),
        blk_pair=row_pair.contiguous(),
        slot_index=torch.argsort(ids, dim=1, stable=True).to(torch.int32).contiguous(),
        pair_tok=torch.where(flat_live, pid // TOP_K, -1).to(torch.int32),
        pair_row=torch.where(flat_live, slots[flat_e], 0).clamp(min=0),
    )
    return DevicePlan(index=index, weights=folded, n_blocks=n_blocks, experts=experts, blocks=pairs)


def tier_rows(slots: Tensor, row_table: Tensor) -> Tensor:
    """E-H13 (2): 層の slot の表（int64[512]、非常駐は −1）を 2 段 cache の device の row へ引き直す（host 読出しなし）。

    row_table は `DeviceSlotMirror.row_table`（物理 slot → GPU 段の row、RAM 段は −1）。戻りは int64[512]（GPU 段の row、
    RAM 段・非常駐は −1）。`device_plan` へ slot の表の代わりに渡すと、計画の行は GPU 段の buffer の行になる。
    """
    return torch.where(slots >= 0, row_table[slots.clamp(min=0)], -1)


def gpu_only(plan: DevicePlan, rows: Tensor) -> DeviceIndex:
    """E-H21: 計画の index から RAM 段（row < 0）の expert の block・pair を無効（−1）にする（融合 kernel は全行が無効の block を飛ばす）。

    `device_plan` は row < 0 の expert にも block を割り当て、blk_row を 0 へ丸める（そのままでは row 0 の重みで計算する）。RAM 段の
    pair は C の worker が計算して pair 表へ写すので、GPU では計算しない。slot_index（combine の並び）と畳んだ重みは変えない。
    """
    from vtrino_engine.backends.torch_device.fused_routed_triton import DeviceIndex as Index

    idx = plan.index
    ram_block = (plan.experts < EXPERTS) & (rows[plan.experts.clamp(max=EXPERTS - 1)] < 0)  # [blocks]
    blk_tok = torch.where(ram_block[:, None], torch.full_like(idx.blk_tok, -1), idx.blk_tok)
    blk_pair = torch.where(ram_block.repeat_interleave(BM), torch.full_like(idx.blk_pair, -1), idx.blk_pair)
    return Index(blk_row=idx.blk_row, blk_tok=blk_tok.contiguous(), blk_pair=blk_pair.contiguous(), slot_index=idx.slot_index,
                 pair_tok=idx.pair_tok, pair_row=idx.pair_row)


def tier_counts(experts: Tensor, rows: Tensor) -> Tensor:
    """E-H13 (2): 計画の expert（`DevicePlan.experts`、未使用は 512）のうち RAM 段（row < 0）と GPU 段の数 int64[2]＝[n_ram, n_gpu]。

    host の計画（`plan_routed` の experts）を `DeviceSlotMirror.is_gpu` で分けた数と同じ（device の計画の expert の集合は host と同じ）。
    """
    valid = experts < EXPERTS
    gpu = rows[experts.clamp(max=EXPERTS - 1)] >= 0
    return torch.stack([(valid & ~gpu).sum(), (valid & gpu).sum()]).to(torch.int64)


def slot_globals(buffer: Tensor, offsets: tuple[int, int, int]) -> Tensor:
    """device slot の buffer 全体（uint8[S, bytes]）から、gate・up・down の global（FP32[S, 3]）を作る（行 = 物理 slot）。

    `backend._globals_of_rows` と同じ読み方（4 byte の列を写して FP32 として読む）。融合 kernel の globals_ の引数（行は blk_row）。
    """
    cols = [buffer[:, o:o + 4].clone().view(torch.float32) for o in offsets]
    return torch.cat(cols, dim=1)


def emulate_planned(x: Tensor, plan: DevicePlan, layout: Layout, buffer: Tensor) -> Tensor:
    """device の計画で融合 kernel（pair の出力 → combine）が計算する値の CPU 模倣（検査用。index を host で読む）。

    `routed_fused.FusedRouted.run_blocks`・`combine_pairs` と同じ式・同じ順。違いは行を slot の buffer 全体から blk_row で引くこと
    と、空き block（全行 −1）を飛ばすことだけ。
    """
    n = int(x.shape[0])
    out = torch.zeros((n * TOP_K, layout.hidden), dtype=BF, device=x.device)
    pair_grid = plan.index.blk_pair.tolist()
    rows = plan.index.blk_row.tolist()
    for b in range(plan.blocks):
        pairs = [p for p in pair_grid[b * BM:(b + 1) * BM] if p >= 0]
        if not pairs:
            continue
        row = buffer[rows[b]]
        wg = dequant_matrix_torch(row, layout.gate, layout.inter, layout.hidden)
        wu = dequant_matrix_torch(row, layout.up, layout.inter, layout.hidden)
        wd = dequant_matrix_torch(row, layout.down, layout.hidden, layout.inter)
        xa = x[torch.tensor([p // TOP_K for p in pairs], dtype=torch.int64)]
        gate = _linear_bf16(xa, wg)
        up = _linear_bf16(xa, wu)
        mixed = bf(bf(torch.nn.functional.silu(gate.float())).float() * up.float())
        out[torch.tensor(pairs, dtype=torch.int64)] = _linear_bf16(mixed, wd)
    slot_index = plan.index.slot_index.to(torch.int64)
    w = plan.weights.float()
    token = torch.arange(n)
    mid = out.reshape(n, TOP_K, layout.hidden)
    acc = torch.zeros((n, layout.hidden), dtype=torch.float32)
    for rank in range(TOP_K):
        slot = slot_index[:, rank]
        acc = acc + mid[token, slot].float() * w[token, slot][:, None]
    return bf(acc)


__all__ = ["DevicePlan", "device_plan", "slot_globals", "tier_counts", "tier_rows"]
