"""host の RSS の内訳を数える診断（E-H16a）。Engine の挙動を変えない（読むだけ）。

E-H15-4（RTX 3060）で RssAnon が計上より 11〜14GiB 多かった原因を、実機 1 回で切り分けるための計測。
- process: `/proc/self/status`・`/proc/self/smaps_rollup`（Linux）。
- malloc: glibc の `mallinfo2()` と `malloc_info()`（arena ごとの size と保持している free）。
- pinned: torch の caching host allocator の統計（`torch.cuda.host_memory_stats`、ある版だけ）。
- residency: 動的 cache の host にある expert の数と bytes（`DynamicResident._values` の ndarray）。
- census: Engine の object graph をたどり、host 上の大きな buffer を data pointer で重複除去して、最初の属性名ごとに合計する。

読めない項目は `available: false` と理由を返す（0 で埋めない、黙って省かない）。
"""

from __future__ import annotations

import ctypes
import ctypes.util
import mmap
import os
import re
import sys
import tempfile
import time
import types
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = "vtrino.memory.v1"
_PROC = Path("/proc/self")
_KB_FIELDS = ("VmPeak", "VmSize", "VmHWM", "VmRSS", "RssAnon", "RssFile", "RssShmem", "VmData", "VmLck", "VmPin")
_COUNT_FIELDS = ("Threads",)
_CENSUS_MIN_BYTES = 1 << 20  # 1 MiB 未満の buffer は数えない（census の時間を抑える。合計は下限として読む）


def parse_proc_status(text: str) -> dict[str, int]:
    """`/proc/<pid>/status` の文字列から kB の項目（bytes へ）と Threads（個数）を読む。"""
    out: dict[str, int] = {}
    for line in text.splitlines():
        key, sep, rest = line.partition(":")
        if not sep:
            continue
        value = rest.split()
        if key in _KB_FIELDS and len(value) == 2 and value[1] == "kB":
            out[key] = int(value[0]) * 1024
        elif key in _COUNT_FIELDS and len(value) == 1:
            out[key] = int(value[0])
    return out


def parse_smaps_rollup(text: str) -> dict[str, int]:
    """`/proc/<pid>/smaps_rollup` の kB の項目を bytes で読む（先頭の範囲行は読まない）。"""
    out: dict[str, int] = {}
    for line in text.splitlines():
        m = re.match(r"^([A-Za-z_]+):\s+(\d+) kB$", line.strip())
        if m:
            out[m.group(1)] = int(m.group(2)) * 1024
    return out


def parse_malloc_info(xml: str) -> list[dict[str, int]]:
    """glibc の `malloc_info` の XML から、arena（heap）ごとの system current と free（fast＋rest の total）を読む。"""
    arenas: list[dict[str, int]] = []
    for m in re.finditer(r'<heap nr="(\d+)">(.*?)</heap>', xml, flags=re.DOTALL):
        body = m.group(2)
        current = re.search(r'<system type="current" size="(\d+)"/>', body)
        free = sum(int(s) for s in re.findall(r'<total type="(?:fast|rest)" count="\d+" size="(\d+)"/>', body))
        arenas.append({"nr": int(m.group(1)), "size": int(current.group(1)) if current else 0, "free": free})
    return arenas


def process_memory() -> dict[str, Any]:
    """process の RSS（Linux の /proc）。読めなければ available=false と理由。"""
    status_path = _PROC / "status"
    if not status_path.exists():
        return {"available": False, "reason": f"{status_path} not found (not Linux)"}
    out: dict[str, Any] = {"available": True, "status": parse_proc_status(status_path.read_text())}
    rollup = _PROC / "smaps_rollup"
    out["smaps_rollup"] = parse_smaps_rollup(rollup.read_text()) if rollup.exists() else {"available": False, "reason": "smaps_rollup not found"}
    return out


_MALLINFO2_FIELDS = ("arena", "ordblks", "smblks", "hblks", "hblkhd", "usmblks", "fsmblks", "uordblks", "fordblks", "keepcost")


class _MallInfo2(ctypes.Structure):
    """glibc ≥ 2.33 の `struct mallinfo2`（全て size_t）。"""

    _fields_ = [(name, ctypes.c_size_t) for name in _MALLINFO2_FIELDS]


def _libc() -> Any:
    """glibc（mallinfo2 を持つ libc）。無ければ None。"""
    if not sys.platform.startswith("linux"):
        return None
    name = ctypes.util.find_library("c")
    if name is None:
        return None
    try:
        lib = ctypes.CDLL(name)
    except OSError:
        return None
    return lib if hasattr(lib, "mallinfo2") and hasattr(lib, "malloc_info") else None


def malloc_stats() -> dict[str, Any]:
    """glibc の malloc の統計。glibc でなければ available=false と理由。"""
    lib = _libc()
    if lib is None:
        return {"available": False, "reason": "glibc mallinfo2/malloc_info not available on this platform"}
    lib.mallinfo2.restype = _MallInfo2
    info = lib.mallinfo2()
    out: dict[str, Any] = {"available": True, "mallinfo2": {name: int(getattr(info, name)) for name in _MALLINFO2_FIELDS}}
    lib.fopen.restype = ctypes.c_void_p
    lib.fopen.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.malloc_info.argtypes = [ctypes.c_int, ctypes.c_void_p]
    lib.fclose.argtypes = [ctypes.c_void_p]
    fd, path = tempfile.mkstemp(prefix="vtrino-malloc-info-", suffix=".xml")
    os.close(fd)
    try:
        handle = lib.fopen(path.encode(), b"w")
        if not handle:
            out["arenas"] = {"available": False, "reason": "fopen failed for malloc_info"}
            return out
        try:
            lib.malloc_info(0, handle)
        finally:
            lib.fclose(handle)
        arenas = parse_malloc_info(Path(path).read_text())
        out["arenas"] = arenas
        out["arena_count"] = len(arenas)
        out["arena_free_total"] = sum(a["free"] for a in arenas)
    finally:
        os.unlink(path)
    return out


def pinned_stats() -> dict[str, Any]:
    """torch の caching host allocator（pinned）の統計。torch・CUDA・統計の口が無ければ available=false と理由。"""
    try:
        import torch
    except ImportError:
        return {"available": False, "reason": "torch is not installed"}
    if not torch.cuda.is_available():
        return {"available": False, "reason": "CUDA is not available"}
    stats_fn = getattr(torch.cuda, "host_memory_stats", None)
    if not callable(stats_fn):
        return {"available": False, "reason": "torch.cuda.host_memory_stats is not in this torch version"}
    stats = stats_fn()
    return {"available": True, "stats": {str(k): (int(v) if isinstance(v, int | float) else str(v)) for k, v in dict(stats).items()}}


def residency_stats(engine: Any) -> dict[str, Any]:
    """動的 cache の host にある expert（ndarray）と device の印（OnDevice 等）の数。置き場が無ければ available=false。"""
    resident = getattr(engine, "residency", None)
    values = getattr(resident, "_values", None)
    expert_bytes = getattr(resident, "expert_bytes", None)
    if resident is None or not isinstance(values, list) or type(expert_bytes) is not int:
        return {"available": False, "reason": "engine has no dynamic residency with host values"}
    host = [v for v in values if isinstance(v, np.ndarray)]
    other = sum(1 for v in values if v is not None and not isinstance(v, np.ndarray))
    return {"available": True, "physical_slots": len(values), "host_experts": len(host),
            "host_expert_bytes": int(sum(v.nbytes for v in host)), "device_or_other_experts": other,
            "expert_bytes": expert_bytes}


def _buffer_span(obj: Any) -> tuple[int, int, bool] | None:
    """host 上の buffer の (開始 address, bytes, pinned)。数えない object は None。view は base の buffer にする。"""
    if isinstance(obj, np.ndarray):
        base = obj
        while isinstance(base.base, np.ndarray):
            base = base.base
        if isinstance(base.base, bytes | bytearray | memoryview | mmap.mmap):
            return None  # 元の bytes 側で数える（frombuffer の view）
        return (int(base.__array_interface__["data"][0]), int(base.nbytes), False)
    if isinstance(obj, bytes | bytearray):
        return (id(obj), len(obj), False)
    if isinstance(obj, memoryview):
        return None  # 元の object 側で数える
    if isinstance(obj, mmap.mmap):
        return (id(obj), len(obj), False)
    if _is_tensor(obj):
        if obj.device.type != "cpu" or obj.is_meta:
            return None
        storage = obj.untyped_storage()
        return (int(storage.data_ptr()), int(storage.nbytes()), bool(obj.is_pinned()))
    return None


_SKIP_TYPES = (types.ModuleType, type, types.FunctionType, types.BuiltinFunctionType, types.MethodType, types.CodeType,
               types.FrameType, str, int, float, complex, bool, type(None))


def _is_tensor(obj: Any) -> bool:
    """torch の Tensor か（torch が読み込まれていなければ False。診断のために torch を読まない）。"""
    torch_mod = sys.modules.get("torch")
    return torch_mod is not None and isinstance(obj, torch_mod.Tensor)


def _children(obj: Any) -> list[Any]:
    """辿る子（属性・要素・値）。buffer そのものと、module・class・関数・frame は辿らない。"""
    if isinstance(obj, dict):
        return [*obj.keys(), *obj.values()]
    # dict 以外の Mapping（例 loader の RoutedExperts）は値を作る・読む __getitem__ を持つことがあるので、要素を引かずに属性だけ辿る
    # （2026-11-29 実機: RoutedExperts の値を引いて OnDevice の expert を分割しようとして例外。計測が状態に触れないようにする）
    if isinstance(obj, list | tuple | set | frozenset):
        return list(obj)
    out: list[Any] = []
    d = getattr(obj, "__dict__", None)
    if isinstance(d, dict):
        out.extend(d.values())
    slots = getattr(type(obj), "__slots__", ())
    for slot in (slots,) if isinstance(slots, str) else tuple(slots):
        if hasattr(obj, slot):
            out.append(getattr(obj, slot))
    return out


def _file_ranges() -> list[tuple[int, int]]:
    """`/proc/self/maps` の file に結び付いた写像の (開始, 終了) の一覧（Linux 以外・読めない時は空）。"""
    maps = _PROC / "maps"
    if not maps.exists():
        return []
    out: list[tuple[int, int]] = []
    for line in maps.read_text().splitlines():
        parts = line.split(maxsplit=5)
        if len(parts) == 6 and parts[4] != "0" and parts[5].startswith("/"):
            lo, hi = (int(x, 16) for x in parts[0].split("-"))
            out.append((lo, hi))
    out.sort()
    return out


def _in_ranges(addr: int, ranges: list[tuple[int, int]]) -> bool:
    """addr が file の写像の中にあるか（二分探索）。"""
    import bisect

    i = bisect.bisect_right(ranges, (addr, float("inf"))) - 1
    return i >= 0 and ranges[i][0] <= addr < ranges[i][1]


def engine_census(root: Any, *, min_bytes: int = _CENSUS_MIN_BYTES, priority: tuple[str, ...] = ()) -> dict[str, Any]:
    """root の属性ごとに object graph を深さ優先でたどり、host 上の buffer を data pointer で重複除去して合計する。

    同じ buffer は最初に到達した root にだけ数える。root の順は priority（例 residency を backend より先）→ 属性の定義順。
    CUDA tensor・meta tensor は数えない。min_bytes 未満の buffer は数えない（合計は下限）。
    """
    start = time.perf_counter()
    seen_obj: set[int] = {id(root)}
    seen_buf: dict[int, int] = {}
    by_root: dict[str, int] = {}
    file_by_root: dict[str, int] = {}  # file に結び付いた写像（np.memmap 等。RssAnon ではなく RssFile・page cache に入る）
    ranges = _file_ranges()
    pinned = 0
    objects = 0
    skipped = 0
    attrs = dict(getattr(root, "__dict__", {}))
    order = [n for n in priority if n in attrs] + [n for n in attrs if n not in priority]
    for name, value in ((n, attrs[n]) for n in order):
        stack = [value]
        while stack:
            obj = stack.pop()
            if isinstance(obj, _SKIP_TYPES) or id(obj) in seen_obj:
                continue
            seen_obj.add(id(obj))
            objects += 1
            if isinstance(obj, np.memmap):
                # file の写像（mode r/c）。元の mmap object を辿らずに file 側として数える
                base: np.ndarray = obj
                while isinstance(base.base, np.ndarray):
                    base = base.base
                if base.base is not None:
                    seen_obj.add(id(base.base))
                key = int(base.__array_interface__["data"][0])
                if base.nbytes >= min_bytes and seen_buf.get(key, -1) < base.nbytes:
                    file_by_root[name] = file_by_root.get(name, 0) + base.nbytes - max(0, seen_buf.get(key, 0))
                    seen_buf[key] = base.nbytes
                continue
            span = _buffer_span(obj)
            if span is not None:
                addr, size, is_pinned = span
                if size >= min_bytes and seen_buf.get(addr, -1) < size:
                    extra = size - max(0, seen_buf.get(addr, 0))
                    seen_buf[addr] = size
                    if isinstance(obj, np.memmap) or _in_ranges(addr, ranges):
                        file_by_root[name] = file_by_root.get(name, 0) + extra
                    else:
                        by_root[name] = by_root.get(name, 0) + extra
                        if is_pinned:
                            pinned += extra
                continue  # buffer の中身は辿らない
            if isinstance(obj, np.ndarray):
                stack.append(obj.base)  # frombuffer の view は元の bytes・bytearray・mmap 側で数える
                continue
            if _is_tensor(obj):
                continue  # CUDA・meta の tensor は host の buffer ではない
            if isinstance(obj, memoryview):
                if obj.obj is not None:
                    stack.append(obj.obj)
                continue
            try:
                stack.extend(_children(obj))
            except RuntimeError:
                skipped += 1  # 生成中に変わった dict・list（別 thread）。数えずに件数だけ出す
    return {"total_host_bytes": int(sum(by_root.values())), "pinned_bytes": int(pinned), "by_root": dict(sorted(by_root.items())),
            "file_backed_bytes": int(sum(file_by_root.values())), "file_backed_by_root": dict(sorted(file_by_root.items())),
            "objects": objects, "skipped_changing": skipped, "min_bytes": min_bytes,
            "seconds": round(time.perf_counter() - start, 3)}


_ENGINE_ROOTS = ("residency", "weights", "params", "experts", "draft_source", "backend")


def cuda_stats(*, reset_peak: bool = False) -> dict[str, Any]:
    """CUDA の caching allocator の統計（E-H18: 実機の VRAM の不足の内訳を取るため。観測だけで値は不変）。

    peak は前回の reset からの最大（reset_peak=True で読んだ後に 0 に戻す。memory の endpoint は request ごとに呼ばれるので
    request ごとの peak になる）。CUDA が無ければ available=false と理由。
    """
    torch_mod = sys.modules.get("torch")
    if torch_mod is None or not torch_mod.cuda.is_available() or not torch_mod.cuda.is_initialized():
        return {"available": False, "reason": "CUDA is not initialized in this process"}
    cuda = torch_mod.cuda
    free, total = cuda.mem_get_info()
    stats = cuda.memory_stats()
    out = {"available": True, "allocated_bytes": int(cuda.memory_allocated()), "reserved_bytes": int(cuda.memory_reserved()),
           "peak_allocated_bytes": int(cuda.max_memory_allocated()), "peak_reserved_bytes": int(cuda.max_memory_reserved()),
           "device_free_bytes": int(free), "device_total_bytes": int(total),
           "non_torch_bytes": int(total - free - cuda.memory_reserved()),
           "num_alloc_retries": int(stats.get("num_alloc_retries", 0)), "num_ooms": int(stats.get("num_ooms", 0))}
    if reset_peak:
        cuda.reset_peak_memory_stats()
    return out


def cuda_census(root: Any, *, priority: tuple[str, ...] = ()) -> dict[str, Any]:
    """root の属性ごとに object graph をたどり、CUDA tensor の storage を data pointer で重複除去して合計する（E-H18）。

    `engine_census` と同じたどり方（同じ storage は最初に到達した root にだけ数える）。graph の pool・allocator の中間は
    object graph に現れないので、allocated との差（`unreached_bytes`）として出す。
    """
    torch_mod = sys.modules.get("torch")
    if torch_mod is None or not torch_mod.cuda.is_available() or not torch_mod.cuda.is_initialized():
        return {"available": False, "reason": "CUDA is not initialized in this process"}
    start = time.perf_counter()
    seen_obj: set[int] = {id(root)}
    seen_buf: set[int] = set()
    by_root: dict[str, int] = {}
    attrs = dict(getattr(root, "__dict__", {}))
    order = [n for n in priority if n in attrs] + [n for n in attrs if n not in priority]
    for name, value in ((n, attrs[n]) for n in order):
        stack = [value]
        while stack:
            obj = stack.pop()
            if isinstance(obj, _SKIP_TYPES) or id(obj) in seen_obj:
                continue
            seen_obj.add(id(obj))
            if isinstance(obj, torch_mod.Tensor):
                if obj.is_cuda:
                    storage = obj.untyped_storage()
                    ptr = int(storage.data_ptr())
                    if ptr not in seen_buf:
                        seen_buf.add(ptr)
                        by_root[name] = by_root.get(name, 0) + int(storage.nbytes())
                continue
            try:
                stack.extend(_children(obj))
            except RuntimeError:
                continue
    total = int(sum(by_root.values()))
    allocated = int(torch_mod.cuda.memory_allocated())
    return {"available": True, "reached_bytes": total, "by_root": dict(sorted(by_root.items())),
            "unreached_bytes": allocated - total, "seconds": round(time.perf_counter() - start, 3)}


def memory_report(engine: Any, *, census: bool, census_min_bytes: int = _CENSUS_MIN_BYTES) -> dict[str, Any]:
    """全項目の report（schema `vtrino.memory.v1`）。census は重いので明示した時だけ。"""
    process = process_memory()
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "platform": sys.platform,
        "process": process,
        "malloc": malloc_stats(),
        "pinned": pinned_stats(),
        "residency": residency_stats(engine),
        "census": engine_census(engine, min_bytes=census_min_bytes, priority=_ENGINE_ROOTS) if census else None,
        "unexplained_anon_bytes": None,
        # E-H18: GPU の内訳（census の時だけ object graph をたどる）。peak は前回の report から（読んだ後に戻す）
        "cuda_census": cuda_census(engine, priority=_ENGINE_ROOTS) if census else None,
        "cuda": cuda_stats(reset_peak=census),
    }
    if census and process.get("available"):
        anon = process["status"].get("RssAnon")
        if type(anon) is int:
            report["unexplained_anon_bytes"] = anon - report["census"]["total_host_bytes"]
    return report


__all__ = ["SCHEMA", "engine_census", "malloc_stats", "memory_report", "parse_malloc_info", "parse_proc_status",
           "parse_smaps_rollup", "pinned_stats", "process_memory", "residency_stats"]
