"""routed の kernel 形式（1 expert の領域配置）と、配布形式 F の expert からの変換（部品B4、CPU・torch）。

- kernel 形式 1 expert は6領域の連続 byte 列: w13 weight・w13 scale・w13 global、w2 weight・w2 scale・w2 global。
  各領域の dtype と shape は vLLM `prepare_nvfp4_moe_layer_for_marlin`（`quantization/utils/marlin_utils_fp4.py`）の
  expert 単位の式から導く（padded_N は `routed_convert.padded_mid`）。
- repack op（`gptq_marlin_repack`、`_custom_ops.py:1091`）の出力は `(size_k//16, size_n*2)` の int32 と仮定する。
  この仮定は GPU の実 op との byte 照合で確かめる（報告 §3）。
- 1 expert の合計は `routed_convert.KERNEL_EXPERT_BYTES`（hidden 2560・mid 640 で 2,764,808 B）と一致しなければ BLOCK する。
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from vtrino_engine.backends.cuda.routed_convert import (
    ConvertedExpert,
    RepackFn,
    convert_expert,
    layer_factors,
    padded_mid,
)
from vtrino_engine.dist.io import safe_path
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.source import ExpertRecord

_FILE_DTYPES: dict[str, torch.dtype] = {
    "U8": torch.uint8,
    "F8_E4M3": torch.float8_e4m3fn,
    "F32": torch.float32,
    "BF16": torch.bfloat16,
}

# 配布の tensor 名の末尾（expert 番号の後）→ convert_expert の入力 key。
_SUFFIX_KEYS: dict[str, str] = {
    "gate_proj.weight": "gate_weight",
    "up_proj.weight": "up_weight",
    "down_proj.weight": "down_weight",
    "gate_proj.weight_scale": "gate_scale",
    "up_proj.weight_scale": "up_scale",
    "down_proj.weight_scale": "down_scale",
    "gate_proj.weight_scale_2": "gate_scale_2",
    "up_proj.weight_scale_2": "up_scale_2",
    "down_proj.weight_scale_2": "down_scale_2",
}


@dataclass(frozen=True)
class Region:
    """kernel 形式 1 expert の1領域。offset は expert 先頭からの byte 位置。"""

    name: str
    dtype: torch.dtype
    shape: tuple[int, ...]
    offset: int
    nbytes: int


def _element_size(dtype: torch.dtype) -> int:
    """dtype の1要素の byte 数。"""
    return int(torch.empty((), dtype=dtype).element_size())


def kernel_regions(hidden: int, mid: int) -> tuple[Region, ...]:
    """kernel 形式 1 expert の6領域を、vLLM の一括変換の expert 単位の形から作る。寸法は正・16 と 64 の倍数が必要。"""
    if min(hidden, mid) <= 0 or hidden % 64 != 0 or mid % 16 != 0:
        raise BlockError("BLOCK invalid routed dimensions (hidden must be a multiple of 64, mid a multiple of 16)")
    padded = padded_mid(mid, hidden)
    specs: tuple[tuple[str, torch.dtype, tuple[int, ...]], ...] = (
        ("w13_weight", torch.int32, (hidden // 16, 2 * padded * 2)),
        ("w13_scale", torch.float8_e4m3fn, (hidden // 16, 2 * padded)),
        ("w13_scale_2", torch.float32, (1,)),
        ("w2_weight", torch.int32, (padded // 16, hidden * 2)),
        ("w2_scale", torch.float8_e4m3fn, (padded // 16, hidden)),
        ("w2_scale_2", torch.float32, (1,)),
    )
    regions: list[Region] = []
    offset = 0
    for name, dtype, shape in specs:
        nbytes = math.prod(shape) * _element_size(dtype)
        regions.append(Region(name, dtype, shape, offset, nbytes))
        offset += nbytes
    return tuple(regions)


def kernel_expert_nbytes(regions: Sequence[Region]) -> int:
    """領域の合計 byte 数（1 expert）。"""
    return sum(region.nbytes for region in regions)


def marlin_repack_adapter(op: Callable[..., torch.Tensor], *, device: torch.device) -> RepackFn:
    """vLLM の `marlin_utils_fp4._repack_marlin_experts`（310行）と同じ入出力に合わせた repack の関数を作る。

    入力 weight は (size_n, size_k/2) の uint8（連続、CPU）。内部で `view(int32).T.contiguous()` して op を呼ぶ。
    op は実機では `vllm._custom_ops.gptq_marlin_repack`（CUDA）。vLLM と同じ引数名（b_q_weight・size_k・size_n・num_bits・
    is_a_8bit）で呼ぶ。入力は device へ移し、出力は CPU へ戻す（保存先は CPU）。
    CPU テストでは同じ引数名の偽 op を cpu device で注入する。
    """

    def repack(name: str, weight: torch.Tensor) -> torch.Tensor:
        """1 expert の weight を Marlin 形式へ repack する（name は検査メッセージ用）。"""
        if weight.dtype != torch.uint8 or weight.dim() != 2 or not weight.is_contiguous():
            raise BlockError(f"BLOCK repack input must be a contiguous 2-D uint8 array: {name}")
        size_n, half_k = int(weight.shape[0]), int(weight.shape[1])
        size_k = half_k * 2
        if half_k % 4 != 0:
            raise BlockError(f"BLOCK repack input columns are not aligned to int32 boundaries: {name}")
        qweight = weight.to(device).view(torch.int32).T.contiguous()
        out = op(b_q_weight=qweight, size_k=size_k, size_n=size_n, num_bits=4, is_a_8bit=False)
        return out.cpu()

    return repack


def expert_kernel_bytes(converted: ConvertedExpert, regions: Sequence[Region]) -> bytes:
    """変換済み1 expert を領域の順に連結した byte 列へ変える。各領域の byte 数と全体の合計が一致しなければ BLOCK する。

    dtype・shape は検査しない（repack op の出力形は GPU の byte 照合で確定する。報告 §3）。
    領域の byte 数は vLLM の expert 単位の式（`padded_mid` と scale の並び）から導いたもの。
    """
    parts: list[bytes] = []
    for region in regions:
        tensor = converted.tensors.get(region.name)
        if tensor is None:
            raise BlockError(f"BLOCK conversion result has no region: {region.name}")
        raw = tensor.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        if len(raw) != region.nbytes:
            raise BlockError(f"BLOCK region byte count mismatch: {region.name} {len(raw)} != {region.nbytes}")
        parts.append(raw)
    payload = b"".join(parts)
    expected = kernel_expert_nbytes(regions)
    if len(payload) != expected:
        raise BlockError(f"BLOCK kernel-format byte count per expert mismatch: {len(payload)} != {expected}")
    return payload


def parse_expert_tensors(raw: bytes, record: ExpertRecord) -> dict[str, torch.Tensor]:
    """配布形式 F の1 expert（連続 byte 列）を、convert_expert の入力 key の tensor 辞書へ変える。未知の名前は BLOCK。"""
    prefix = f".experts.{record.expert}."
    out: dict[str, torch.Tensor] = {}
    for entry in record.tensors:
        if prefix not in entry.name:
            raise BlockError(f"BLOCK expert tensor name does not match expert number: {entry.name}")
        key = _SUFFIX_KEYS.get(entry.name.split(prefix, 1)[1])
        dtype = _FILE_DTYPES.get(entry.dtype)
        if key is None or dtype is None:
            raise BlockError(f"BLOCK unknown tensor name or dtype: {entry.name} {entry.dtype}")
        start = entry.offset - record.offset
        chunk = raw[start : start + entry.size]
        if len(chunk) != entry.size:
            raise BlockError(f"BLOCK expert read range is too short: {entry.name}")
        flat = torch.frombuffer(bytearray(chunk), dtype=torch.uint8)
        out[key] = flat.view(dtype).reshape(entry.shape)
    return out


def convert_layer_to_bytes(
    experts: Mapping[int, Mapping[str, torch.Tensor]], *, hidden: int, mid: int, repack: RepackFn
) -> dict[int, bytes]:
    """層の全 expert を kernel 形式の byte 列へ変換する。factor は層全体で共通（scale だけから作る）。

    expert 番号は 0.. の連続が必要。寸法が期待と違えば領域の検査で BLOCK する。
    """
    if not experts:
        raise BlockError("BLOCK an empty layer cannot be converted")
    order = sorted(experts)
    if order != list(range(len(order))):
        raise BlockError("BLOCK expert numbers are not contiguous from 0 (missing or duplicate)")
    factors = layer_factors([experts[index] for index in order])
    regions = kernel_regions(hidden, mid)
    return {
        index: expert_kernel_bytes(convert_expert(experts[index], factors=factors, repack=repack, expert_index=index), regions)
        for index in order
    }


@dataclass
class RoutedKernelTable:
    """kernel 形式の expert 単位の byte 列（CPU のメモリ）。`ExpertBytes.read` を満たす。"""

    _data: dict[tuple[int, int], bytes] = field(default_factory=dict, repr=False)

    def put(self, layer: int, expert: int, payload: bytes) -> None:
        """(層, expert) の byte 列を登録する。二重登録は BLOCK。"""
        if (layer, expert) in self._data:
            raise BlockError(f"BLOCK duplicate kernel-format registration: layer={layer} expert={expert}")
        self._data[(layer, expert)] = payload

    def read(self, layer: int, expert: int) -> bytes:
        """(層, expert) の byte 列を返す。未登録は BLOCK（黙って0埋めしない）。"""
        payload = self._data.get((layer, expert))
        if payload is None:
            raise BlockError(f"BLOCK kernel format not registered: layer={layer} expert={expert}")
        return payload

    def __len__(self) -> int:
        """登録件数。"""
        return len(self._data)


def load_offset_document(root: Path) -> dict[str, Any]:
    """配布 dir の routed の offset 表（`routed/expert-offsets.json`）を読む。失敗は BLOCK。"""
    path = safe_path(root, "routed/expert-offsets.json")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BlockError(f"BLOCK cannot read expert offset table: {exc}") from exc
    if not isinstance(doc, dict):
        raise BlockError("BLOCK expert offset table must be an object")
    return doc
