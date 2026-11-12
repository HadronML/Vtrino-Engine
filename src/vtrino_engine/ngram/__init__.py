"""PLE の標準配置への橋渡しと、FP8 safetensors の上限付き mmap lookup。"""
from __future__ import annotations

import hashlib
import json
import math
import mmap
import struct
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from types import TracebackType
from typing import Any, Self

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from vtrino_engine.config import VtrinoSettings
from vtrino_engine.errors import BlockError

RawRows = npt.NDArray[np.uint8]


class TableManifest(BaseModel):
    """部品Fと共有する連続行 FP8 表の識別子。SHA はファイル全体に束縛する。"""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    schema_version: StrictInt
    file: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    weight_key: str = Field(pattern=r"^.+\.ngram_embedding\.weight$")
    rows: StrictInt = Field(gt=0)
    width: StrictInt = Field(gt=0)

    @property
    def scale_key(self) -> str:
        """vLLM と同じ global scale の名前。"""
        return self.weight_key.removesuffix("weight") + "weight_scale"


def manifest_path(settings: VtrinoSettings) -> Path:
    """NVMe の配布 manifest の場所を決める。"""
    if not settings.nvme_dir:
        raise BlockError("N-gram NVMe requires nvme_dir")
    return Path(settings.nvme_dir) / "ngram-manifest.json"


class MmapTable:
    """読み取り専用表。OS page cache と payload 上限付き LRU を別々に扱う。

    返却値は FP8 生バイトの所有配列。キャッシュ行を借用せず、mmap の view も外に渡さない。
    一度に投入できる非同期 job は1つ。ファイルは運用中に変更しないこと。
    """

    def __init__(self, manifest: Path, *, cache_bytes: int, max_lookup_rows: int) -> None:
        if type(cache_bytes) is not int or cache_bytes < 0 or type(max_lookup_rows) is not int or max_lookup_rows <= 0:
            raise BlockError("invalid N-gram cache/lookup limit")
        self.cache_bytes = cache_bytes
        self.max_lookup_rows = max_lookup_rows
        self.cache_used_bytes = 0
        self.read_runs = 0
        self._cache: OrderedDict[int, bytes] = OrderedDict()
        self._lock = Lock()
        self._submit_lock = Lock()
        self._closed = False
        self._pending: Future[RawRows] | None = None
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
            self.manifest = TableManifest.model_validate(data)
            spec = self.manifest
            if spec.schema_version != 1 or Path(spec.file).name != spec.file or not spec.file.endswith(".safetensors"):
                raise BlockError("invalid N-gram manifest version or relative file name")
            path = manifest.parent / spec.file
            if path.is_symlink():
                raise BlockError("N-gram table symlinks are not allowed")
            self._file = path.open("rb")
            try:
                self._identity = self._stat_identity()
                digest = hashlib.file_digest(self._file, "sha256").hexdigest()
                if digest != spec.sha256:
                    raise BlockError("N-gram table SHA mismatch")
                self._file.seek(0)
                prefix = self._file.read(8)
                if len(prefix) != 8:
                    raise BlockError("N-gram safetensors header is missing")
                length = struct.unpack("<Q", prefix)[0]
                if not 2 <= length <= 1024 * 1024:
                    raise BlockError("invalid N-gram safetensors header length")
                header = json.loads(self._file.read(length), object_pairs_hook=_unique_object)
                self._data_start = 8 + length
                self._parse_header(header)
                self._map = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
                self.scale = struct.unpack_from("<f", self._map, self._scale_offset)[0]
                if not math.isfinite(self.scale) or self.scale <= 0:
                    self._map.close()
                    raise BlockError("N-gram global scale must be a finite positive number")
            except BaseException:
                self._file.close()
                raise
        except (OSError, ValueError, TypeError, KeyError, struct.error) as exc:
            raise BlockError(f"cannot open N-gram table/manifest: {exc}") from exc
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ple-mmap")

    def _stat_identity(self) -> tuple[int, int, int]:
        """同じ fd のサイズと変更時刻を返す。変更は再 SHA せず拒否する。"""
        import os

        stat = os.fstat(self._file.fileno())
        return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

    def _parse_header(self, header: Any) -> None:
        """safetensors の shape/dtype/連続領域を厳密に検査する。"""
        spec = self.manifest
        if not isinstance(header, dict) or set(header) - {"__metadata__"} != {spec.weight_key, spec.scale_key}:
            raise BlockError("N-gram safetensors requires 2 tensors: the table and the global scale")
        intervals: list[tuple[int, int]] = []
        for key, dtype, shape, nbytes in ((spec.weight_key, "F8_E4M3", [spec.rows, spec.width], spec.rows * spec.width),
                                          (spec.scale_key, "F32", [1], 4)):
            entry = header[key]
            if not isinstance(entry, dict) or set(entry) != {"dtype", "shape", "data_offsets"}:
                raise BlockError("invalid N-gram tensor header")
            if entry["dtype"] != dtype or entry["shape"] != shape:
                raise BlockError("N-gram requires contiguous FP8 E4M3 rows and an F32 global scale (shape/dtype mismatch)")
            offsets = entry["data_offsets"]
            if (not isinstance(offsets, list) or len(offsets) != 2 or any(type(v) is not int for v in offsets)
                    or offsets[0] < 0 or offsets[1] - offsets[0] != nbytes):
                raise BlockError("invalid N-gram tensor byte range")
            intervals.append((offsets[0], offsets[1]))
            if key == spec.weight_key:
                self._offset = self._data_start + offsets[0]
            else:
                self._scale_offset = self._data_start + offsets[0]
        intervals.sort()
        if intervals[0][0] != 0 or intervals[0][1] != intervals[1][0] or self._data_start + intervals[-1][1] != self._identity[0]:
            raise BlockError("N-gram safetensors duplicate, gap, or file length mismatch")

    def _validate_ids(self, ids: npt.NDArray[Any]) -> npt.NDArray[np.int64]:
        """負数・浮動小数・上限外・過大 batch を拒否し、所有権を分ける。"""
        if (ids.dtype.kind not in "iu" or ids.size > self.max_lookup_rows
                or (ids.size and (np.any(ids < 0) or np.any(ids >= self.manifest.rows)))):
            raise BlockError("invalid N-gram row ID or chunk limit")
        return ids.astype(np.int64, copy=True)

    def lookup(self, ids: npt.NDArray[Any]) -> RawRows:
        """chunk の行を重複排除し、隣接 miss を連続読出しして元の順に戻す。"""
        checked = self._validate_ids(ids)
        with self._lock:
            if self._closed:
                raise BlockError("N-gram table is already closed")
            if self._stat_identity() != self._identity:
                raise BlockError("N-gram table changed during execution")
            width = self.manifest.width
            result = np.empty((checked.size, width), dtype=np.uint8)
            unique, inverse = np.unique(checked.reshape(-1), return_inverse=True)
            gathered = np.empty((unique.size, width), dtype=np.uint8)
            misses: list[tuple[int, int]] = []
            for index, row in enumerate(unique.tolist()):
                hit = self._cache.get(row)
                if hit is None:
                    misses.append((index, row))
                else:
                    gathered[index] = np.frombuffer(hit, dtype=np.uint8)
                    self._cache.move_to_end(row)
            cursor = 0
            while cursor < len(misses):
                end = cursor + 1
                while end < len(misses) and misses[end][1] == misses[end - 1][1] + 1:
                    end += 1
                first = misses[cursor][1]
                begin = self._offset + first * width
                raw = self._map[begin:begin + (end - cursor) * width]
                self.read_runs += 1
                block = np.frombuffer(raw, dtype=np.uint8).reshape(-1, width)
                for offset, (index, row) in enumerate(misses[cursor:end]):
                    gathered[index] = block[offset]
                    if self.cache_bytes >= width:
                        while self.cache_used_bytes + width > self.cache_bytes:
                            self._cache.popitem(last=False)
                            self.cache_used_bytes -= width
                        self._cache[row] = block[offset].tobytes()
                        self.cache_used_bytes += width
                cursor = end
            np.take(gathered, inverse, axis=0, out=result)
            return result.reshape((*checked.shape, width))

    def read_segment(self, start: int, stop: int) -> bytes:
        """起動時の checkpoint 照合専用。LRU を汚さず上限内の連続行を読む。"""
        if not 0 <= start < stop <= self.manifest.rows or stop - start > self.max_lookup_rows:
            raise BlockError("invalid N-gram lookup range")
        with self._lock:
            if self._closed or self._stat_identity() != self._identity:
                raise BlockError("N-gram table is closed or changed during execution")
            begin = self._offset + start * self.manifest.width
            end = self._offset + stop * self.manifest.width
            return self._map[begin:end]

    def prefetch(self, ids: npt.NDArray[Any]) -> Future[RawRows]:
        """後続の計算と重ねる1 chunk の読出し。無制限の job queue は作らない。"""
        checked = self._validate_ids(ids)
        with self._submit_lock:
            if self._closed:
                raise BlockError("N-gram table is already closed")
            if self._pending is not None and not self._pending.done():
                raise BlockError("N-gram prefetch allows only 1 chunk at a time")
            self._pending = self._executor.submit(self.lookup, checked)
            return self._pending

    def close(self) -> None:
        """先読み完了を待ち、mmap/fd/cache を解放する。"""
        with self._submit_lock:
            self._executor.shutdown(wait=True)
            with self._lock:
                if not self._closed:
                    self._closed = True
                    self._map.close()
                    self._file.close()
                    self._cache.clear()
                    self.cache_used_bytes = 0

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None) -> None:
        self.close()


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """重複 JSON key を拒否する。"""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise BlockError(f"duplicate N-gram JSON key: {key}")
        result[key] = value
    return result
