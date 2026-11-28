"""DFlash2 drafter の変換（vLLM 形式の header → Engine の NVFP4 layout）（E-H15-4 段 2c）。

- header（名前・dtype・shape）だけを読む。重みのデータ部は読まない。
- 名前・dtype・shape を Engine の論理 layout（`dist.drafter_layout`）と 1 対 1 に照合する。
  欠落・余剰・dtype・shape の不一致は BLOCK（未知の名前は推測変換しない）。
- 線形 36 本（fc と層ごとの 7 本）は NVFP4 の 3 tensor へ、残り（BF16）は同名のまま。
- 値の exact 検査（QDQ の 36 tensor を詰めて戻し BF16 と bit 一致）は host の CPU 段の script（`scripts/`）で行う。
"""
from __future__ import annotations

import struct
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vtrino_engine.dist.drafter_layout import file_layout, is_linear, logical_shapes
from vtrino_engine.dist.io import MAX_HEADER, parse_json
from vtrino_engine.errors import BlockError

BF16_DTYPE = "BF16"


@dataclass(frozen=True)
class HeaderPlan:
    """照合済みの変換計画。linear は NVFP4 に詰める論理名、kept は BF16 のまま残す論理名。"""

    linear: tuple[str, ...]
    kept: tuple[str, ...]


def read_header(path: Path) -> dict[str, Any]:
    """safetensors の header だけを読む（データ部は読まない）。`__metadata__` は含めない。"""
    with path.open("rb") as stream:
        raw = stream.read(8)
        if len(raw) != 8:
            raise BlockError("BLOCK drafter safetensors header missing")
        length = struct.unpack("<Q", raw)[0]
        if not 2 <= length <= MAX_HEADER:
            raise BlockError("BLOCK drafter safetensors header limit or length invalid")
        header = parse_json(stream.read(length))
    if len(header) and not isinstance(header.get("__metadata__", {}), dict):
        raise BlockError("BLOCK drafter safetensors metadata invalid")
    return {k: v for k, v in header.items() if k != "__metadata__"}


def _actual_form(header: dict[str, Any]) -> dict[str, tuple[str, tuple[int, ...]]]:
    """header の各 tensor の (dtype, shape)。形式（キー・整数形状）を検査する。`__metadata__` は tensor ではないので除く。"""
    out: dict[str, tuple[str, tuple[int, ...]]] = {}
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(entry, dict) or set(entry) != {"dtype", "shape", "data_offsets"}:
            raise BlockError(f"BLOCK drafter header entry malformed: {name}")
        shape = entry["shape"]
        if not isinstance(shape, list) or not shape or any(type(v) is not int or v <= 0 for v in shape):
            raise BlockError(f"BLOCK drafter shape invalid: {name}")
        if not isinstance(entry["dtype"], str):
            raise BlockError(f"BLOCK drafter dtype invalid: {name}")
        out[name] = (entry["dtype"], tuple(shape))
    return out


def match_header(header: dict[str, Any], geometry: Mapping[str, Any] | None = None) -> HeaderPlan:
    """学習側の論理 layout（既定は production 寸法）と header を 1 対 1 に照合する。

    論理名は学習側の名前（backbone. を外した形）で header と比べる。線形は NVFP4 の 3 tensor の形式、
    残りは BF16 の同形状として照合する。欠落・余剰・不一致は BLOCK（推測変換しない）。
    geometry は drafter の形状の項目（再梱包は vLLM の config から作った寸法を渡す）。
    """
    from vtrino_engine.dist.drafter_layout import PRODUCTION_DRAFTER_GEOMETRY

    logical = logical_shapes(PRODUCTION_DRAFTER_GEOMETRY if geometry is None else geometry)
    actual = _actual_form(header)
    expected_bf16 = {name: (BF16_DTYPE, dims) for name, dims in logical.items() if not is_linear(name)}
    expected_linear = file_layout({n: d for n, d in logical.items() if is_linear(n)})
    # 線形は header 上も論理形状（BF16 相当）で来る前提。NVFP4 の 3 tensor は変換後に現れるので、ここでは論理形状で照合する。
    linear_logical = {n: (BF16_DTYPE, d) for n, d in logical.items() if is_linear(n)}
    expected = {**expected_bf16, **linear_logical}
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    if missing:
        raise BlockError(f"BLOCK drafter tensor names missing={missing[:3]}")
    if extra:
        raise BlockError(f"BLOCK drafter tensor names extra={extra[:3]}")
    for name, want in expected.items():
        if actual[name] != want:
            raise BlockError(f"BLOCK drafter tensor {name} is {actual[name]}, expected {want}")
    # 変換後の NVFP4 の形式（1 線形あたり 3 tensor）が学習側の layout と 1 対 1 に作れることも確かめる。
    if len(expected_linear) != 3 * len(linear_logical):
        raise BlockError("BLOCK drafter NVFP4 layout does not produce 3 tensors per linear")
    linear = tuple(sorted(linear_logical))
    kept = tuple(sorted(expected_bf16))
    return HeaderPlan(linear=linear, kept=kept)
