"""E-H4c: 合成 routed（手続き生成）の expert 源。配布に expert を保存せず、(層, expert) から決定的に bytes を作る。

- 用途は検査専用（48×512 の寸法を、実寸法の expert の bytes の大きさで配布の契約どおりに通すため）。
- 生成する bytes は NVFP4 の 1 射影 × 3（gate・up・down）の連続配置で、`expert_pieces` の 9 tensor の並びと同じ。
  code（U8、[out, in/2]）→ scale（F8_E4M3、[out, in/16]）→ global（F32 の 1 値）の順。
- 乱数は (層, expert) の hash を seed にした numpy の PCG64。scale は 0x00 と 0x7F（NaN）を避けた E4M3 の値。
- 本番の配布ではない。manifest の `routed_source` は `synthetic-procedural` と明記され、既定の読込みは BLOCK する。
"""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path
from typing import Any

import numpy as np

from vtrino_engine.errors import BlockError
from vtrino_engine.routed.source import ExpertRecord, ExpertSource

PROCEDURAL_SOURCE = "synthetic-procedural"
_GROUP = 16  # NVFP4 の block（16 要素ごとに 1 つの E4M3 scale）
_E4M3_SAFE_MAX = 0x76  # 0x7F（NaN）と 0x77 以上（大きい値）を避けた E4M3 の正の範囲（0x00〜0x76）


def _seed(layer: int, expert: int) -> int:
    """(層, expert) から決定的な seed（SHA-256 の先頭 8 byte）。"""
    digest = hashlib.sha256(f"E-H4c-routed:{layer}:{expert}".encode("ascii")).digest()
    return int.from_bytes(digest[:8], "little")


def _proj_bytes(rng: np.random.Generator, out_dim: int, in_dim: int) -> bytes:
    """1 射影の bytes（code・scale・global）。形は配布の契約（U8[out,in/2]・F8[out,in/16]・F32 の 1 値）。"""
    codes = rng.integers(0, 256, size=(out_dim, in_dim // 2), dtype=np.uint8)
    scale = rng.integers(0x30, _E4M3_SAFE_MAX + 1, size=(out_dim, in_dim // _GROUP), dtype=np.uint8)
    glob = np.float32(0.25 + 0.5 * rng.random())
    return codes.tobytes() + scale.tobytes() + struct.pack("<f", float(glob))


def procedural_expert_bytes(*, layer: int, expert: int, hidden: int, intermediate: int) -> bytes:
    """(層, expert) の連続 bytes（gate・up・down の順）。同じ引数は同じ bytes を返す。"""
    if hidden % _GROUP or intermediate % _GROUP or hidden <= 0 or intermediate <= 0:
        raise ValueError("procedural routed dimensions must be positive multiples of the NVFP4 group (16)")
    rng = np.random.default_rng(_seed(layer, expert))
    return (_proj_bytes(rng, intermediate, hidden) + _proj_bytes(rng, intermediate, hidden)
            + _proj_bytes(rng, hidden, intermediate))


def _proj_sizes(out_dim: int, in_dim: int) -> tuple[int, int, int]:
    """1 射影の 3 tensor の大きさ（code・scale・global）。"""
    return out_dim * in_dim // 2, out_dim * in_dim // _GROUP, 4


def procedural_offsets(*, layers: int, experts: int, hidden: int, intermediate: int) -> dict[str, Any]:
    """procedural の offset 表（`parse_offsets` が読む形）。file は配布の routed/layer-NNN、tensor は実配布と同じ名前・順。

    実ファイルは作らないが、offset の契約（連続・9 tensor・file 名）は実配布と同じ形で検査される。
    """
    rows: list[dict[str, Any]] = []
    proj_specs = (("gate", intermediate, hidden), ("up", intermediate, hidden), ("down", hidden, intermediate))
    per_expert = sum(sum(_proj_sizes(o, i)) for _, o, i in proj_specs)
    for layer in range(layers):
        file = f"routed/layer-{layer:03d}.safetensors"
        for expert in range(experts):
            begin = expert * per_expert  # 層 file の中の expert は連続（実配布と同じ並び）
            cursor = begin
            tensors: list[dict[str, Any]] = []
            prefix = f"model.language_model.layers.{layer}.mlp.experts.{expert}"
            for proj, out_dim, in_dim in proj_specs:
                code, scale, glob = _proj_sizes(out_dim, in_dim)
                for suffix, size, dtype, shape in (
                    ("weight", code, "U8", [out_dim, in_dim // 2]),
                    ("weight_scale", scale, "F8_E4M3", [out_dim, in_dim // _GROUP]),
                    ("weight_scale_2", glob, "F32", [1]),
                ):
                    tensors.append({"name": f"{prefix}.{proj}_proj.{suffix}", "offset": cursor, "size": size,
                                    "dtype": dtype, "shape": shape})
                    cursor += size
            rows.append({"layer": layer, "expert": expert, "file": file, "offset": begin,
                         "size": cursor - begin, "tensors": tensors})
    return {"schema_version": 1, "offset_origin": "file-start", "experts": rows}


__all__ = ["PROCEDURAL_SOURCE", "ProceduralExpertSource", "procedural_expert_bytes", "procedural_offsets"]


class ProceduralExpertSource(ExpertSource):
    """配布の offset 表（`parse_offsets`）と record の検査はそのまま使い、読みだけを生成に置き換える。

    file は読まない（配布に routed の実 file は無い）。`read` は (層, expert) から決定的に作った bytes を返す。
    生成結果は record の大きさと一致することを読みの都度検査する（黙って短い bytes を返さない）。
    """

    def __init__(self, root: Path, table: dict[tuple[int, int], ExpertRecord], *, hidden: int, intermediate: int) -> None:
        """表と寸法を受け取る。寸法は生成 bytes の大きさの検査に使う。"""
        super().__init__(root, table)
        self._hidden = hidden
        self._intermediate = intermediate

    def read(self, layer: int, expert: int) -> bytes:
        """(層, expert) の生成 bytes。record の大きさと違えば BLOCK する。"""
        record = self.record(layer, expert)
        raw = procedural_expert_bytes(layer=layer, expert=expert, hidden=self._hidden, intermediate=self._intermediate)
        if len(raw) != record.size:
            raise BlockError(f"BLOCK procedural expert size {len(raw)} does not match the offset table {record.size}")
        return raw
