"""配布形式 F の routed（`routed/expert-offsets.json`）を読む経路（CPU・標準ライブラリ・numpy のみ）。

- offset 表は dist が実 header から再計算した値（`dist.expert_offsets`）。ここでは形と被覆を再検査する。
- 読みは file 先頭基準の byte 範囲だけ。短読みは BLOCK する（黙って0埋めしない）。
- 1 expert = 9 tensor の連続範囲。範囲読みは1回で返す（CPU pinned への読込単位）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vtrino_engine.dist.io import safe_path
from vtrino_engine.errors import BlockError

OFFSET_SCHEMA_VERSION = 1
OFFSET_ORIGIN = "file-start"


@dataclass(frozen=True)
class TensorEntry:
    """expert 内の1 tensor。offset は file 先頭基準の絶対位置（offset 表の値）。"""

    name: str
    offset: int
    size: int
    dtype: str
    shape: tuple[int, ...]


@dataclass(frozen=True)
class ExpertRecord:
    """1 expert の file 内の連続範囲。file は `routed/layer-NNN.safetensors`。tensors は連続順の9 tensor。"""

    layer: int
    expert: int
    file: str
    offset: int
    size: int
    tensors: tuple[TensorEntry, ...] = ()


def parse_offsets(doc: dict[str, Any], *, layers: int, experts: int, tensors_per_expert: int) -> dict[tuple[int, int], ExpertRecord]:
    """offset 表を検査し、(層, expert) → 範囲 の辞書を返す。形・被覆・連続性が外れたら BLOCK する。"""
    if doc.get("schema_version") != OFFSET_SCHEMA_VERSION or doc.get("offset_origin") != OFFSET_ORIGIN:
        raise BlockError("BLOCK expert offset 表の schema_version・offset_origin が期待と不一致")
    rows = doc.get("experts")
    if not isinstance(rows, list) or len(rows) != layers * experts:
        raise BlockError("BLOCK expert offset 表の行数が層×expert と不一致")
    table: dict[tuple[int, int], ExpertRecord] = {}
    for row in rows:
        layer, expert = row.get("layer"), row.get("expert")
        if type(layer) is not int or type(expert) is not int or not (0 <= layer < layers and 0 <= expert < experts):
            raise BlockError("BLOCK expert offset 表の層・expert が範囲外")
        if (layer, expert) in table:
            raise BlockError("BLOCK expert offset 表に重複がある")
        tensors = row.get("tensors")
        if not isinstance(tensors, list) or len(tensors) != tensors_per_expert:
            raise BlockError("BLOCK expert の tensor 数が期待と不一致")
        cursor = row.get("offset")
        begin = cursor
        entries: list[TensorEntry] = []
        for entry in tensors:
            if entry.get("offset") != cursor:
                raise BlockError("BLOCK expert の tensor が連続していない（隙間・重なり）")
            size = entry.get("size")
            if type(size) is not int or size <= 0:
                raise BlockError("BLOCK tensor の size が正でない")
            name, dtype, shape = entry.get("name"), entry.get("dtype"), entry.get("shape")
            if not isinstance(name, str) or not isinstance(dtype, str) or not isinstance(shape, list):
                raise BlockError("BLOCK tensor の name・dtype・shape が不正")
            entries.append(TensorEntry(name, cursor, size, dtype, tuple(int(d) for d in shape)))
            cursor += size
        if row.get("size") != cursor - begin or type(begin) is not int or begin < 0:
            raise BlockError("BLOCK expert の範囲（offset・size）が tensor の合計と不一致")
        file = row.get("file")
        if file != f"routed/layer-{layer:03d}.safetensors":
            raise BlockError("BLOCK expert の file 名が層と不一致")
        table[(layer, expert)] = ExpertRecord(layer, expert, file, begin, cursor - begin, tuple(entries))
    if len(table) != layers * experts:
        raise BlockError("BLOCK expert offset 表の被覆が不完全")
    return table


class ExpertSource:
    """配布 dir の routed file から expert の連続範囲を読む（短読み・範囲外は BLOCK）。"""

    def __init__(self, root: Path, table: dict[tuple[int, int], ExpertRecord]) -> None:
        """表と配布 dir を受け取る。file は読み込まず、読む時に開く。"""
        self._root = root
        self._table = table

    def record(self, layer: int, expert: int) -> ExpertRecord:
        """(層, expert) の範囲を返す。範囲外は BLOCK。"""
        record = self._table.get((layer, expert))
        if record is None:
            raise BlockError(f"BLOCK expert の範囲外: layer={layer} expert={expert}")
        return record

    def read(self, layer: int, expert: int) -> bytes:
        """(層, expert) の連続 byte 列を1回の読みで返す。file が短い・読めない場合は BLOCK。"""
        record = self.record(layer, expert)
        path = safe_path(self._root, record.file)
        try:
            with path.open("rb") as handle:
                handle.seek(record.offset)
                raw = handle.read(record.size)
        except OSError as exc:
            raise BlockError(f"BLOCK routed file を読めない: {record.file}: {exc}") from exc
        if len(raw) != record.size:
            raise BlockError(f"BLOCK routed file が短い（表の範囲 {record.offset}+{record.size} を満たさない）: {record.file}")
        return raw
