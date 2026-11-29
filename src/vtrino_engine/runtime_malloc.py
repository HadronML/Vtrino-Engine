"""glibc の malloc が解放済みの領域を arena に抱え続ける問題への対処（E-H16a、2026-11-29 の実機で特定）。

実機（RTX 3060、E-H16 s1）: flow と cmp の後、RssAnon 43.3GiB のうち malloc の arena の空き（malloc_info の free の合計）が 27.7GiB、
使用中は約 15GiB だった（arena 69 個）。expert の読込み・追い出し（1 個 2.76MB）と prefill の一時領域が、解放後も
OS に返されず残る。glibc の mmap 閾値は解放した mmap の大きさまで動的に上がる（最大 32MiB）ため、2.76MB の確保が
heap（arena）から取られ、解放しても返らない。

- `configure()`: 起動時に mmap 閾値を固定（`M_MMAP_THRESHOLD`）して動的な引上げを止める。閾値以上の確保は mmap に
  なり、解放で OS に返る。`M_TRIM_THRESHOLD` も合わせて下げる。
- `trim()`: request の終わりに `malloc_trim(0)`（全 arena の空き page を返す）。

glibc 以外（macOS 等）は何もせず、理由を返す（黙って成功扱いにしない）。
"""

from __future__ import annotations

import ctypes
import ctypes.util
import sys
import time
from typing import Any

M_TRIM_THRESHOLD = -1
M_MMAP_THRESHOLD = -3
DEFAULT_MMAP_THRESHOLD = 1 << 20  # 1MiB（expert 1 個 2.76MB は常に mmap になる）
DEFAULT_TRIM_THRESHOLD = 64 << 20


def _libc() -> Any:
    """glibc（mallopt・malloc_trim を持つ libc）。無ければ None。"""
    if not sys.platform.startswith("linux"):
        return None
    name = ctypes.util.find_library("c")
    if name is None:
        return None
    try:
        lib = ctypes.CDLL(name)
    except OSError:
        return None
    return lib if hasattr(lib, "mallopt") and hasattr(lib, "malloc_trim") else None


def configure(*, mmap_threshold: int = DEFAULT_MMAP_THRESHOLD, trim_threshold: int = DEFAULT_TRIM_THRESHOLD) -> dict[str, Any]:
    """mmap 閾値と trim 閾値を固定する。結果（適用の有無・値・理由）を返す。"""
    if type(mmap_threshold) is not int or mmap_threshold <= 0 or type(trim_threshold) is not int or trim_threshold <= 0:
        raise ValueError("malloc thresholds must be positive integers")
    lib = _libc()
    if lib is None:
        return {"applied": False, "reason": "glibc mallopt is not available on this platform"}
    lib.mallopt.argtypes = [ctypes.c_int, ctypes.c_int]
    ok_mmap = int(lib.mallopt(M_MMAP_THRESHOLD, mmap_threshold))
    ok_trim = int(lib.mallopt(M_TRIM_THRESHOLD, trim_threshold))
    return {"applied": ok_mmap == 1 and ok_trim == 1, "mmap_threshold": mmap_threshold, "trim_threshold": trim_threshold,
            "mallopt_rc": [ok_mmap, ok_trim]}


def trim() -> dict[str, Any]:
    """`malloc_trim(0)` で全 arena の空き page を OS に返す。返した有無（glibc の戻り値）と時間を返す。"""
    lib = _libc()
    if lib is None:
        return {"applied": False, "reason": "glibc malloc_trim is not available on this platform"}
    lib.malloc_trim.argtypes = [ctypes.c_size_t]
    t0 = time.perf_counter()
    released = int(lib.malloc_trim(0))
    return {"applied": True, "released": released == 1, "seconds": round(time.perf_counter() - t0, 4)}


__all__ = ["DEFAULT_MMAP_THRESHOLD", "DEFAULT_TRIM_THRESHOLD", "configure", "trim"]
