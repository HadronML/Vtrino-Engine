"""E-H4c: 合成 routed（手続き生成）の expert 源。配布に expert を保存せず、(層, expert) から決定的に bytes を作る。

- 用途は検査専用（48×512 の寸法を、実寸法の expert の bytes の大きさで配布の契約どおりに通すため）。
- 生成する bytes は NVFP4 の 1 射影 × 3（gate・up・down）の連続配置で、`expert_pieces` の 9 tensor の並びと同じ。
  code（U8、[out, in/2]）→ scale（F8_E4M3、[out, in/16]）→ global（F32 の 1 値）の順。
- 乱数は (層, expert) の hash を seed にした numpy の PCG64。scale は 0x00 と 0x7F（NaN）を避けた E4M3 の値。
- 本番の配布ではない。manifest の `routed_source` は `synthetic-procedural` と明記され、既定の読込みは BLOCK する。
"""

from __future__ import annotations

import hashlib
import math
import os
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np

from vtrino_engine.errors import BlockError
from vtrino_engine.routed.source import ExpertRecord, ExpertSource

PROCEDURAL_SOURCE = "synthetic-procedural"
_GROUP = 16  # NVFP4 の block（16 要素ごとに 1 つの E4M3 scale）
# 実寸法の尺度（E-H8b）: E2M1 の値の RMS（一様な 8 値の二乗平均の平方根）と、scale 窓 0x18〜0x1F の RMS。
# 重み RMS が 1/sqrt(fan_in) に揃うよう global を取る（現行の 0x30〜0x76 は重み RMS 約 100 で、残差が発散した）。
_SCALE_LO, _SCALE_HI = 0x18, 0x1F
_E2M1_VALUES = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
_GLOBAL_JITTER = (0.75, 1.25)  # 基準 global に掛ける一様な揺れ（射影ごとに別の値）


def _e4m3_positive(code: np.ndarray) -> np.ndarray:
    """E4M3（符号なし、0x00〜0x7E）の値を float64 にする（指数 bias 7、指数 0 は非正規）。"""
    exp = (code.astype(np.int64) >> 3) & 15
    man = (code.astype(np.int64) & 7).astype(np.float64)
    return np.where(exp == 0, (man / 8.0) * 2.0 ** -6, (1.0 + man / 8.0) * 2.0 ** (exp - 7))


def _unit_weight_rms() -> float:
    """E2M1 の値と E4M3 scale 窓の積の RMS（global を 1 にした時の重みの RMS）。"""
    e2m1_rms = float(np.sqrt(np.mean(_E2M1_VALUES ** 2)))
    scale_rms = float(np.sqrt(np.mean(_e4m3_positive(np.arange(_SCALE_LO, _SCALE_HI + 1)) ** 2)))
    return e2m1_rms * scale_rms


def procedural_global(fan_in: int, factor: float) -> float:
    """射影の global（重み RMS を 1/sqrt(fan_in) に揃える基準 × factor）。factor は揺れの係数。"""
    return (1.0 / math.sqrt(fan_in)) / _unit_weight_rms() * factor


def _seed(layer: int, expert: int) -> int:
    """(層, expert) から決定的な seed（SHA-256 の先頭 8 byte）。"""
    digest = hashlib.sha256(f"E-H4c-routed:{layer}:{expert}".encode("ascii")).digest()
    return int.from_bytes(digest[:8], "little")


def _proj_bytes(rng: np.random.Generator, out_dim: int, in_dim: int) -> bytes:
    """1 射影の bytes（code・scale・global）。形は配布の契約（U8[out,in/2]・F8[out,in/16]・F32 の 1 値）。

    scale は窓 0x18〜0x1F（E4M3 の正の範囲内）、global は fan_in の 1/sqrt を基準に揺らす（E-H8b の尺度）。
    """
    codes = rng.integers(0, 256, size=(out_dim, in_dim // 2), dtype=np.uint8)
    scale = rng.integers(_SCALE_LO, _SCALE_HI + 1, size=(out_dim, in_dim // _GROUP), dtype=np.uint8)
    jitter = _GLOBAL_JITTER[0] + (_GLOBAL_JITTER[1] - _GLOBAL_JITTER[0]) * rng.random()
    glob = procedural_global(in_dim, float(jitter))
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
    E-H8b: 生成済み bytes を RAM に memo する（検査専用、既定上限 EA_PROC_MEMO_GB、既定 16GB）。
    生成にかかった時間は `generation_seconds` に積む（計測で decode の時間から引けるように、呼出し側が読む）。
    memo は同じ (hidden, intermediate, layer, expert) の bytes だけを返す（値は変えない）。
    """

    def __init__(self, root: Path, table: dict[tuple[int, int], ExpertRecord], *, hidden: int, intermediate: int) -> None:
        """表と寸法を受け取る。寸法は生成 bytes の大きさの検査に使う。"""
        super().__init__(root, table)
        self._hidden = hidden
        self._intermediate = intermediate

    def read(self, layer: int, expert: int) -> bytes:
        """(層, expert) の生成 bytes。record の大きさと違えば BLOCK する。memo が有れば生成しない。"""
        record = self.record(layer, expert)
        key = (self._hidden, self._intermediate, layer, expert)
        raw = _MEMO.get(key)
        if raw is None:
            t0 = time.perf_counter()
            raw = procedural_expert_bytes(layer=layer, expert=expert, hidden=self._hidden, intermediate=self._intermediate)
            _STATS["generation_seconds"] += time.perf_counter() - t0
            _STATS["generated"] += 1
            if _STATS["memo_bytes"] + len(raw) <= _memo_cap_bytes():
                _MEMO[key] = raw
                _STATS["memo_bytes"] += len(raw)
        else:
            _STATS["memo_hits"] += 1
        if len(raw) != record.size:
            raise BlockError(f"BLOCK procedural expert size {len(raw)} does not match the offset table {record.size}")
        return raw

    def read_into(self, layer: int, expert: int, out: np.ndarray) -> None:
        """生成 bytes を呼出側の buffer へ写す（file は読まない。buffer の検査は `ExpertSource.read_into` と同じ）。"""
        record = self.record(layer, expert)
        if out.dtype != np.uint8 or out.ndim != 1 or out.shape[0] != record.size or not out.flags.c_contiguous or not out.flags.writeable:
            raise BlockError(f"BLOCK read_into buffer must be a writable contiguous uint8[{record.size}]")
        out[:] = np.frombuffer(self.read(layer, expert), dtype=np.uint8)


_MEMO: dict[tuple[int, int, int, int], bytes] = {}
_STATS: dict[str, float] = {"generation_seconds": 0.0, "generated": 0, "memo_hits": 0, "memo_bytes": 0}


def _memo_cap_bytes() -> int:
    """memo の上限（bytes）。環境変数 EA_PROC_MEMO_GB（GiB、既定 16）。検査専用の上限で、超えたら memo せず生成する。"""
    return int(float(os.environ.get("EA_PROC_MEMO_GB", "16")) * (1 << 30))


def procedural_stats() -> dict[str, float]:
    """生成の計時と memo の状態（計測で decode の時間から生成時間を引くため）。コピーを返す。"""
    return dict(_STATS)
