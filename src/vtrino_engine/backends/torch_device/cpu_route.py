"""CPU 経路（decode）: 常駐 pool の置き場から `NativeMoE.routed_moe_raw` を呼ぶ接続（torch は routed 入出力だけ）。

- `layout_from_record`: 配布の位置表（`ExpertRecord.tensors`）から `ExpertLayout` を作る。expert 内の 9 tensor の
  相対位置をそのまま使う（同じ expert の連続範囲の先頭からの offset）。key は `ExpertLayout` の LAYOUT_KEYS と一致させる。
- `cpu_routed_moe`: 置き場（`ResidentPool | SourceDynamicResident`）の slot の先頭 address を bases にして raw 経路を呼ぶ。
  pool 外の expert は黙って file から読まず BLOCK する（miss の計数は呼出側の既存の規則を使う）。
"""

from __future__ import annotations

import numpy as np
from torch import Tensor

from vtrino_engine.backends.base import Route
from vtrino_engine.backends.cpu.native import LAYOUT_KEYS, ExpertLayout, NativeMoE
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.dynamic import SourceDynamicResident
from vtrino_engine.routed.resident import ResidentPool
from vtrino_engine.routed.source import ExpertRecord

# 配布の tensor 名の末尾 → ExpertLayout の key（loader の _split_expert と同じ写像）。
_SUFFIX_TO_KEY = {"weight": "", "weight_scale": ".scale", "weight_scale_2": ".global"}


def layout_from_record(record: ExpertRecord, *, hidden: int, inter: int) -> ExpertLayout:
    """配布の位置表から ExpertLayout を作る。9 tensor の並びと key は検査し、外れたら BLOCK する。"""
    offsets: dict[str, int] = {}
    for entry in record.tensors:
        proj_suffix = entry.name.rsplit(".", 1)[-1]
        proj = entry.name.split(".")[-2].removesuffix("_proj")
        if proj not in ("gate", "up", "down") or proj_suffix not in _SUFFIX_TO_KEY:
            raise BlockError(f"BLOCK unexpected routed tensor name (CPU path layout): {entry.name}")
        offsets[proj + _SUFFIX_TO_KEY[proj_suffix]] = entry.offset - record.offset
    if set(offsets) != set(LAYOUT_KEYS):
        raise BlockError("BLOCK routed expert does not have all 9 tensors (CPU path layout)")
    try:
        return ExpertLayout.from_offsets(offsets, hidden=hidden, inter=inter)
    except ValueError as exc:
        raise BlockError(f"BLOCK expert layout does not match the dimensions: {exc}") from exc


def bases_from_resident(resident: ResidentPool | SourceDynamicResident, *, layer: int, route: Route) -> np.ndarray:
    """route に使う expert の常駐 slot の先頭 address（uint64、長さ = 論理 expert 数）。使わない expert は 0。

    route の expert が常駐 pool に無ければ BLOCK する（file から黙って読まない）。
    """
    ids = np.asarray(route.ids.numpy())  # type: ignore[attr-defined]  # route は CPU の Tensor（参照 backend の handle）
    bases = np.zeros(resident.store.experts, dtype=np.uint64)
    for expert in np.unique(ids):
        expert_id = int(expert)
        if isinstance(resident, SourceDynamicResident):
            # 動的 cache: 常駐に加え、検証 block 中の予備 slot の bytes も計算に使う（get は予備も読み、無ければ BLOCK）。
            raw = resident.get(layer, expert_id)
        else:
            raw = resident.raw(layer, expert_id)
        if raw is None:
            raise BlockError(f"BLOCK expert is outside the resident pool (layer={layer} expert={expert_id}). The CPU path does not read from a file")
        if not isinstance(raw, np.ndarray):
            raise BlockError(f"BLOCK expert bytes live on the device (GPU tier) and not on the host (layer={layer} expert={expert_id}); "
                             "the CPU path must not read them")
        bases[expert_id] = raw.ctypes.data
    return bases


def cpu_routed_moe(moe: NativeMoE, x: Tensor, route: Route, resident: ResidentPool | SourceDynamicResident, *, layer: int, hidden: int,
                   inter: int) -> Tensor:
    """置き場の slot から直接 routed MoE を計算する（decode の CPU 経路）。pool 外の expert は BLOCK する。

    layout は全 expert で同じ（配布の位置表を検査済み）ため、どの expert の record から作ってもよい。
    """
    ids = np.asarray(route.ids.numpy())  # type: ignore[attr-defined]
    weights = np.asarray(route.weights.numpy(), dtype=np.float32)  # type: ignore[attr-defined]
    bases = bases_from_resident(resident, layer=layer, route=route)
    layout = layout_from_record(resident.source.record(layer, int(ids.reshape(-1)[0])), hidden=hidden, inter=inter)
    out: Tensor = moe.routed_moe_raw(x, ids, weights, bases, layout)
    return out
