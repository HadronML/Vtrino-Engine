"""配布形式 F の routed（`routed/expert-offsets.json`）を読む経路（CPU・標準ライブラリ・numpy のみ）。

- offset 表は dist が実 header から再計算した値（`dist.expert_offsets`）。ここでは形と被覆を再検査する。
- 読みは file 先頭基準の byte 範囲だけ。短読みは BLOCK する（黙って0埋めしない）。
- 1 expert = 9 tensor の連続範囲。範囲読みは1回で返す（CPU pinned への読込単位）。
"""

from __future__ import annotations

import contextlib
import mmap
import os
import stat
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from vtrino_engine.dist.io import safe_path
from vtrino_engine.errors import BlockError

OFFSET_SCHEMA_VERSION = 1
OFFSET_ORIGIN = "file-start"


def _disable_os_read_cache(fd: int) -> None:
    """macOS の Unified Buffer Cache (UBC) への二重キャッシュを `F_NOCACHE` で抑止する。

    Apple Silicon の統一メモリ（32 GB 等）では、routed expert（15.2 GiB）を Metal wired バッファへ
    読み込む際に OS のファイルページキャッシュ（UBC）へ同じ 15.2 GiB が二重堆積すると、合計 30+ GiB の
    瞬間圧迫で `memory_pressure level 4 (CRITICAL)` と大量スワップを起こす。`F_NOCACHE` は unaligned
    `preadv` にも対応し、UBC をバイパスして Metal バッファだけへ読み込む。非対応 FS は無視する。
    """
    if sys.platform != "darwin":
        return
    import fcntl

    nocache = getattr(fcntl, "F_NOCACHE", 48)
    with contextlib.suppress(OSError):
        fcntl.fcntl(fd, nocache, 1)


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
        raise BlockError("BLOCK expert offset table schema_version/offset_origin does not match the expectation")
    rows = doc.get("experts")
    if not isinstance(rows, list) or len(rows) != layers * experts:
        raise BlockError("BLOCK expert offset table row count does not match layers×experts")
    table: dict[tuple[int, int], ExpertRecord] = {}
    for row in rows:
        layer, expert = row.get("layer"), row.get("expert")
        if type(layer) is not int or type(expert) is not int or not (0 <= layer < layers and 0 <= expert < experts):
            raise BlockError("BLOCK expert offset table layer/expert out of range")
        if (layer, expert) in table:
            raise BlockError("BLOCK expert offset table has duplicates")
        tensors = row.get("tensors")
        if not isinstance(tensors, list) or len(tensors) != tensors_per_expert:
            raise BlockError("BLOCK expert tensor count does not match the expectation")
        cursor = row.get("offset")
        begin = cursor
        entries: list[TensorEntry] = []
        for entry in tensors:
            if entry.get("offset") != cursor:
                raise BlockError("BLOCK expert tensors are not contiguous (gap or overlap)")
            size = entry.get("size")
            if type(size) is not int or size <= 0:
                raise BlockError("BLOCK tensor size is not positive")
            name, dtype, shape = entry.get("name"), entry.get("dtype"), entry.get("shape")
            if not isinstance(name, str) or not isinstance(dtype, str) or not isinstance(shape, list):
                raise BlockError("BLOCK invalid tensor name, dtype, or shape")
            entries.append(TensorEntry(name, cursor, size, dtype, tuple(int(d) for d in shape)))
            cursor += size
        if row.get("size") != cursor - begin or type(begin) is not int or begin < 0:
            raise BlockError("BLOCK expert range (offset, size) does not match the sum of tensors")
        file = row.get("file")
        if file != f"routed/layer-{layer:03d}.safetensors":
            raise BlockError("BLOCK expert file name does not match the layer")
        table[(layer, expert)] = ExpertRecord(layer, expert, file, begin, cursor - begin, tuple(entries))
    if len(table) != layers * experts:
        raise BlockError("BLOCK expert offset table coverage is incomplete")
    return table


class ExpertSource:
    """配布 dir の routed file から expert の連続範囲を読む（短読み・範囲外は BLOCK）。

    E-H17: file は最初の読みで 1 回だけ検査（`safe_path`：公開相対 path・親を含む symlink の拒否、O_NOFOLLOW、通常 file）して開き、
    以後は同じ fd を `os.pread`/`os.preadv` で使う（位置指定の読みなので thread 間で共有してよい）。読みごとの path 検査・open・seek を
    しない（実機の decode は 1 token で約 67 expert を読み、従来は 1 読みごとに path 検査と open をしていた）。
    開いた後に path が差し替わっても、読むのは検査した inode（従来の「読みの都度の検査」より差替えに強い）。
    """

    def __init__(self, root: Path, table: dict[tuple[int, int], ExpertRecord]) -> None:
        """表と配布 dir を受け取る。file は読み込まず、最初に読む時に開く。"""
        self._root = root
        self._table = table
        self._fds: dict[str, int] = {}
        self._mmaps: dict[str, tuple[mmap.mmap, np.ndarray]] = {}
        self._lock = threading.Lock()

    def record(self, layer: int, expert: int) -> ExpertRecord:
        """(層, expert) の範囲を返す。範囲外は BLOCK。"""
        record = self._table.get((layer, expert))
        if record is None:
            raise BlockError(f"BLOCK expert out of range: layer={layer} expert={expert}")
        return record

    def _fd(self, name: str) -> int:
        """file の読み取り専用 fd（最初の 1 回だけ検査して開く）。"""
        fd = self._fds.get(name)
        if fd is not None:
            return fd
        with self._lock:
            fd = self._fds.get(name)
            if fd is not None:
                return fd
            path = safe_path(self._root, name)
            try:
                fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0))
            except OSError as exc:
                raise BlockError(f"BLOCK cannot read routed file: {name}: {exc}") from exc
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                os.close(fd)
                raise BlockError(f"BLOCK routed file is not a regular file: {name}")
            _disable_os_read_cache(fd)
            self._fds[name] = fd
            return fd

    def read_into(self, layer: int, expert: int, out: np.ndarray) -> None:
        """(層, expert) の連続 byte 列を、呼出側の uint8 の連続 1 次元 buffer（大きさ = record.size）へ直接読む。

        buffer の形が違う・file が短い・読めない場合は BLOCK（一部だけ読んだ buffer を返さない）。
        """
        record = self.record(layer, expert)
        if out.dtype != np.uint8 or out.ndim != 1 or out.shape[0] != record.size or not out.flags.c_contiguous or not out.flags.writeable:
            raise BlockError(f"BLOCK read_into buffer must be a writable contiguous uint8[{record.size}]")
        fd = self._fd(record.file)
        view = memoryview(out).cast("B")
        done = 0
        try:
            while done < record.size:
                got = os.preadv(fd, [view[done:]], record.offset + done)
                if got <= 0:
                    break
                done += got
        except OSError as exc:
            raise BlockError(f"BLOCK cannot read routed file: {record.file}: {exc}") from exc
        if done != record.size:
            raise BlockError(f"BLOCK routed file is too short (table range {record.offset}+{record.size} is not satisfied): {record.file}")

    def mmap_view(self, layer: int, expert: int) -> np.ndarray | None:
        """(層, expert) の連続範囲を read-only mmap の 0 コピー view として返す（利用不可なら None）。"""
        record = self.record(layer, expert)
        pair = self._mmaps.get(record.file)
        if pair is None:
            fd = self._fd(record.file)
            with self._lock:
                pair = self._mmaps.get(record.file)
                if pair is None:
                    try:
                        mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
                        arr = np.frombuffer(mm, dtype=np.uint8)
                        arr.setflags(write=False)
                        pair = (mm, arr)
                        self._mmaps[record.file] = pair
                    except (OSError, ValueError):
                        return None
        end = record.offset + record.size
        if end > int(pair[1].shape[0]):
            return None
        return pair[1][record.offset:end]

    def read(self, layer: int, expert: int) -> bytes:
        """(層, expert) の連続 byte 列を返す（`read_into` と同じ fd・同じ検査）。file が短い・読めない場合は BLOCK。"""
        record = self.record(layer, expert)
        out = np.empty(record.size, dtype=np.uint8)
        self.read_into(layer, expert, out)
        return out.tobytes()

    def close(self) -> None:
        """開いた mmap・fd を閉じる（以後の読みは再び検査して開く）。"""
        with self._lock:
            mmaps, self._mmaps = self._mmaps, {}
            fds, self._fds = self._fds, {}
        for mm, _arr in mmaps.values():
            with contextlib.suppress(BufferError, OSError):
                mm.close()
        for fd in fds.values():
            os.close(fd)

    def __del__(self) -> None:
        """回収時に fd を閉じる（interpreter の終了時などで閉じられなくても例外は投げない）。"""
        with contextlib.suppress(Exception):
            self.close()


def read_expert_array(source: ExpertSource, layer: int, expert: int) -> np.ndarray:
    """expert の bytes を新しい書込み可能な uint8 配列に 1 回で読む（`read_into`。bytes→bytearray の二重 copy をしない）。"""
    out = np.empty(source.record(layer, expert).size, dtype=np.uint8)
    source.read_into(layer, expert, out)
    return out
