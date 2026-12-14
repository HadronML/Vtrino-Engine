"""巨大tensorを配列化しない、検証付きsafetensorsストリームI/O。"""
from __future__ import annotations

import bisect
import contextlib
import hashlib
import json
import math
import os
import stat
import struct
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from vtrino_engine.dist.contract import BYTES, TensorSpec
from vtrino_engine.errors import BlockError

MAX_JSON = 64 * 2**20
MAX_HEADER = 16 * 2**20
CHUNK = 2**20


def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """曖昧な重複keyを拒否する。"""
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise BlockError(f"duplicate JSON key: {k}")
        out[k] = v
    return out


def json_bytes(data: Any) -> bytes:
    """決定的なJSONを返す。"""
    return (json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode()


def parse_json(raw: bytes) -> dict[str, Any]:
    """公開JSON objectだけを有限値・重複検査付きで読む。"""
    def invalid(value: str) -> None:
        raise BlockError(f"non-finite JSON: {value}")
    def finite_float(value: str) -> float:
        result = float(value)
        if not math.isfinite(result):
            raise BlockError("non-finite JSON float")
        return result
    try:
        value = json.loads(raw, object_pairs_hook=unique_object, parse_constant=invalid, parse_float=finite_float)
    except (ValueError, UnicodeError) as exc:
        raise BlockError(f"invalid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise BlockError("JSON object required")
    return value


def safe_path(root: Path, name: str) -> Path:
    """正規の公開相対pathだけを許し、既存の全親symlinkも拒否する。"""
    parts = name.split("/")
    if not name or "\\" in name or any(not p or p.startswith(".") for p in parts) or Path(name).is_absolute():
        raise BlockError(f"invalid public relative path: {name}")
    path = root.absolute() / name
    for p in (path, *path.parents):
        if p.is_symlink():
            raise BlockError(f"symlinks are not allowed: {p}")
    return path


def _set_nocache_darwin(fd: int) -> None:
    """macOS は `os.posix_fadvise` を持たないため、`fcntl(F_NOCACHE, 1)` で UBC 汚染を防ぐ。"""
    if sys.platform != "darwin":
        return
    import fcntl

    nocache = getattr(fcntl, "F_NOCACHE", 48)
    with contextlib.suppress(OSError):
        fcntl.fcntl(fd, nocache, 1)


def _open(path: Path, *, nocache: bool = False) -> BinaryIO:
    """通常fileだけをnofollowで開く。`nocache=True` 時は macOS で `F_NOCACHE` を立てる。"""
    safe_path(path.parent, path.name)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            os.close(fd)
            raise BlockError("regular file required")
        if nocache:
            _set_nocache_darwin(fd)
        return os.fdopen(fd, "rb")
    except OSError as exc:
        raise BlockError(f"cannot open file: {path}: {exc}") from exc


def identity(handle: BinaryIO) -> tuple[int, int, int, int, int]:
    """SHA検査と部分読出しを同じinode/変更世代へ束縛する。"""
    s = os.fstat(handle.fileno())
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def file_pin(path: Path, *, drop_cache: bool = False) -> dict[str, Any]:
    """上限付きbufferで全byteをSHA検査する。"""
    with _open(path, nocache=drop_cache) as f:
        before = identity(f)
        fadvise = getattr(os, "posix_fadvise", None)
        fadv_seq = getattr(os, "POSIX_FADV_SEQUENTIAL", None)
        fadv_dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
        if callable(fadvise) and fadv_seq is not None and before[2] >= 4 * 2**20:
            try:
                fadvise(f.fileno(), 0, 0, fadv_seq)
            except OSError:
                pass
        digest = hashlib.file_digest(f, "sha256")  # type: ignore[arg-type]
        if identity(f) != before:
            raise BlockError("file changed during SHA check")
        if drop_cache and callable(fadvise) and fadv_dontneed is not None and before[2] >= 64 * 2**20:
            try:
                fadvise(f.fileno(), 0, 0, fadv_dontneed)
            except OSError:
                pass
    return {"size": before[2], "sha256": digest.hexdigest()}


def read_json(path: Path) -> dict[str, Any]:
    """JSONのbyte数に上限を課す。"""
    with _open(path) as f:
        raw = f.read(MAX_JSON + 1)
    if len(raw) > MAX_JSON:
        raise BlockError("JSON metadata size limit exceeded")
    return parse_json(raw)


@dataclass(frozen=True)
class Tensor:
    """payloadを持たず、検証済みsourceの範囲readerだけを保持する。"""

    spec: TensorSpec
    reader: Callable[[int, int], bytes]
    file_offset: int = 0

    def read(self, offset: int, size: int) -> bytes:
        """範囲と短いreadを検査する。"""
        if not 0 <= offset <= offset + size <= self.spec.size:
            raise BlockError("invalid tensor read range")
        raw = self.reader(offset, size)
        if len(raw) != size:
            raise BlockError("tensor payload is too short")
        return raw


def read_tensors(path: Path, *, expected_identity: tuple[int, int, int, int, int] | None = None) -> dict[str, Tensor]:
    """全headerの集合・shape/dtype・連続性・file長を検査する。"""
    with _open(path) as f:
        before = identity(f)
        if expected_identity is not None and before != expected_identity:
            raise BlockError("source file changed after SHA check")
        raw = f.read(8)
        if len(raw) != 8:
            raise BlockError("safetensors header missing")
        length = struct.unpack("<Q", raw)[0]
        if not 2 <= length <= MAX_HEADER:
            raise BlockError("safetensors header limit or length invalid")
        header = parse_json(f.read(length))
        if identity(f) != before:
            raise BlockError("file changed during header check")
    start = 8 + length
    out: dict[str, Tensor] = {}
    intervals: list[tuple[int, int]] = []
    for name, entry in header.items():
        if name == "__metadata__":
            if not isinstance(entry, dict) or any(not isinstance(v, str) for v in entry.values()):
                raise BlockError("invalid safetensors metadata")
            continue
        if not isinstance(entry, dict) or set(entry) != {"dtype", "shape", "data_offsets"}:
            raise BlockError("invalid tensor header key")
        dtype, shape, offsets = entry["dtype"], entry["shape"], entry["data_offsets"]
        if (not isinstance(dtype, str) or dtype not in BYTES or not isinstance(shape, list) or not shape
                or any(type(v) is not int or not 0 < v <= 2**40 for v in shape)):
            raise BlockError("invalid tensor dtype/shape")
        size = math.prod(shape) * BYTES[dtype]
        if (not isinstance(offsets, list) or len(offsets) != 2 or any(type(v) is not int for v in offsets)
                or offsets[0] < 0 or offsets[1] - offsets[0] != size):
            raise BlockError("invalid tensor offset/size")
        intervals.append((offsets[0], offsets[1]))

        def reader(offset: int, count: int, base: int = start+offsets[0]) -> bytes:
            # non-routed / drafter 重みは直後に RAM/Metal へ常駐するため macOS UBC への二重堆積を防ぐ
            with _open(path, nocache=True) as src:
                if identity(src) != before:
                    raise BlockError("source tensor file changed")
                src.seek(base+offset)
                value = src.read(count)
                if identity(src) != before:
                    raise BlockError("file changed during tensor read")
                return value

        out[name] = Tensor(TensorSpec(dtype, tuple(shape)), reader, start+offsets[0])
    cursor = 0
    for begin, end in sorted(intervals):
        if begin != cursor:
            raise BlockError("gaps or overlaps in tensor regions")
        cursor = end
    if not out or start + cursor != before[2]:
        raise BlockError("invalid safetensors file length or empty set")
    return out


def tensor_header(tensors: Mapping[str, TensorSpec]) -> bytes:
    """挿入順をpayload順にする（expert内連続性を保つ）。"""
    out: dict[str, Any] = {}
    cursor = 0
    for name, spec in tensors.items():
        out[name] = {"dtype": spec.dtype, "shape": spec.shape, "data_offsets": [cursor, cursor+spec.size]}
        cursor += spec.size
    raw = json.dumps(out, separators=(",", ":"), allow_nan=False).encode()
    raw += b" " * (-len(raw) % 8)
    if len(raw) > MAX_HEADER:
        raise BlockError("output safetensors header limit exceeded")
    return struct.pack("<Q", len(raw)) + raw


def write_tensors(path: Path, tensors: Mapping[str, Tensor], *, chunk_bytes: int) -> None:
    """headerの後をtensorごと・小bufferで書く。全体RAM化しない。"""
    if not 1 <= chunk_bytes <= CHUNK * 64:
        raise BlockError("copy buffer must be 1B to 64MiB")
    path.parent.mkdir(parents=True, exist_ok=True)
    safe_path(path.parent, path.name)
    with path.open("xb") as f:
        f.write(tensor_header({n: t.spec for n, t in tensors.items()}))
        for t in tensors.values():
            for start in range(0, t.spec.size, chunk_bytes):
                f.write(t.read(start, min(chunk_bytes, t.spec.size-start)))
        f.flush()
        os.fsync(f.fileno())


def concatenate(parts: list[Tensor], spec: TensorSpec) -> Tensor:
    """数値順に並んだ行shardを、境界を跨ぐ範囲readerへ束ねる。"""
    if not parts or sum(t.spec.size for t in parts) != spec.size or any(t.spec.dtype != spec.dtype for t in parts):
        raise BlockError("tensor concatenation dtype/size mismatch")
    ends = [0]
    for t in parts:
        ends.append(ends[-1]+t.spec.size)

    def reader(offset: int, count: int) -> bytes:
        chunks = []
        while count:
            part = bisect.bisect_right(ends, offset)-1
            n = min(count, ends[part+1]-offset)
            chunks.append(parts[part].read(offset-ends[part], n))
            offset += n
            count -= n
        return b"".join(chunks)

    return Tensor(spec, reader)


def widen_bf16(tensor: Tensor, shape: tuple[int, ...]) -> Tensor:
    """scaleをBF16 bitからF32へ厳密拡張する。再量子化しない。"""
    if tensor.spec.dtype != "BF16" or math.prod(shape) != math.prod(tensor.spec.shape):
        raise BlockError("BF16 scale shape/dtype mismatch")

    def reader(offset: int, count: int) -> bytes:
        first, stop = offset//4, (offset+count+3)//4
        raw = tensor.read(first*2, (stop-first)*2)
        value = (np.frombuffer(raw, dtype="<u2").astype("<u4") << 16).view("<f4")
        if not np.isfinite(value).all() or np.any(value <= 0):
            raise BlockError("scale must be a finite positive number")
        return value.tobytes()[offset-first*4:offset-first*4+count]

    return Tensor(TensorSpec("F32", shape), reader)
