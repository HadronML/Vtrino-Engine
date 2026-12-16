"""Direct-UVA: 共有 pinned `/dev/shm` 表と GPU 直接計画・UVA ステージカーネルによるゼロワーカー MoE 経路。

従来の `RamHandshake`（`HS_FLAG_GPU_LOADS`）は以下 3 つの構造ボトルネックを持っていた:
1. 毎層 `k_hs_publish_sys` → C ワーカー `hs_loop` → `k_hs_wait_sys`（実測 21.55 ms/block）の往復待ち。
2. 毎回の miss で CPU が `mmap → HS.pool` へ memcpy してから GPU が読むため host DRAM 帯域を 3〜4.5 倍消費。
3. 59% が外れる先読み（`k_hs_hint_select_sys` 4.08 ms＋余分な gate GEMV×2＋無駄コピー）で DDR4 帯域を競合。

本モジュールは全 48 層 × 512 expert（約 68 GB）を `/dev/shm` の単一 16B 整列ファイルへ 1 度だけ配置し
（複数 GPU プロセスが `MAP_SHARED` で同一物理ページを共有）、`cudaHostRegister` で UVA ピン留めした上で、
GPU カーネル（`k_direct_uva_plan` + `k_direct_uva_copy`）が VRAM の `slots_l`・`row_table` から直接
非 GPU 常駐 expert を計画・コピーする。C ワーカー・CPU memcpy・先読みをすべて排除し、DRAM 帯域消費を 1 倍に抑える。
"""

from __future__ import annotations

import atexit
import contextlib
import fcntl
import hashlib
import mmap
import os
import sys
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from vtrino_engine.backends.torch_device.routed_fused import TOP_K, Layout
from vtrino_engine.backends.torch_device.uva_host import (
    HOST_REGISTER_MAPPED,
    HOST_REGISTER_PORTABLE,
    _code,
    _cudart_register,
)
from vtrino_engine.errors import BlockError

EXPERTS = 512
DEFAULT_SHM_DIR = Path("/dev/shm")


def default_shm_dir() -> Path:
    """Direct-UVA 共有表の配置先ディレクトリ（環境変数 `VTRINO_DIRECT_UVA_DIR` 優先、既定 `/dev/shm`）。"""
    override = os.environ.get("VTRINO_DIRECT_UVA_DIR", "").strip()
    return Path(override) if override else DEFAULT_SHM_DIR
HOST_REGISTER_DEFAULT = 0
HOST_REGISTER_READ_ONLY = 8
_SHM_FREE_MARGIN_BYTES = 2 << 30  # 大規模表（>=1GiB）構築時に /dev/shm へ残す安全マージン
_VRAM_CACHE_HEADROOM_BYTES = 1792 * 1024 * 1024  # 24GB 機で ~1GiB の空きを残すヘッドルーム
_VRAM_CACHE_MAX_SLOTS = 128


class DirectUvaUnavailable(RuntimeError):
    """Direct-UVA 経路が現在の環境で利用できない（`auto` モードでは `RamHandshake` へフォールバック）。"""


def align16(nbytes: int) -> int:
    """バイト数を 16 バイト境界へ切り上げる（GPU `uint4` 16B 整列コピー用）。"""
    return ((int(nbytes) + 15) // 16) * 16


def _source_signature(source: Any, *, layers: int, experts: int, expert_bytes: int, layout: Layout) -> str:
    """配布物の routed 重みとレイアウトを一意に識別する 16 桁 hex タグを返す。"""
    h = hashlib.sha256()
    root = getattr(source, "_root", None)
    if isinstance(root, Path):
        h.update(str(root.resolve()).encode("utf-8"))
        try:
            rec0 = source.record(0, 0)
            st = (root / rec0.file).stat()
            h.update(f"|{rec0.file}|{st.st_size}|{st.st_mtime_ns}".encode())
        except (OSError, BlockError, AttributeError):
            pass
    else:
        h.update(f"mem:{id(source)}".encode())
    h.update(
        f"|L={layers}|E={experts}|B={expert_bytes}"
        f"|G={layout.gate.glob},{layout.up.glob},{layout.down.glob}".encode()
    )
    return h.hexdigest()[:16]


def _read_expert_into(source: Any, layer: int, expert: int, dst: np.ndarray) -> None:
    """`source` から 1 expert を `dst` へ読み込む（`read_into` 優先、モック向け `read` フォールバック）。"""
    read_into = getattr(source, "read_into", None)
    if callable(read_into):
        read_into(layer, expert, dst)
        return
    raw = source.read(layer, expert)
    np.copyto(dst, raw)


def _drop_routed_page_cache(source: Any, layers: int) -> None:
    """`/dev/shm` 表へ配置済みの `routed/*.safetensors` および VRAM 常駐済みの `non-routed`/`drafter` の OS ページキャッシュを解放する。

    起動時の SHA-256 検証や `/dev/shm` 構築で 74 GB のファイルがページキャッシュに残り、
    47.7 GB の PLE N-gram 表を RAM から追い出すのを防ぐ（Linux のみ、失敗しても無視）。
    """
    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    root = getattr(source, "_root", None)
    if not callable(fadvise) or dontneed is None or not isinstance(root, Path):
        return
    targets: list[Path] = []
    seen: set[str] = set()
    for layer in range(layers):
        try:
            rel = source.record(layer, 0).file
        except (OSError, BlockError, AttributeError):
            continue
        if rel not in seen:
            seen.add(rel)
            targets.append(root / rel)
    for sub in ("non-routed", "drafter"):
        subdir = root / sub
        if subdir.is_dir():
            try:
                targets.extend(p for p in subdir.iterdir() if p.is_file() and p.suffix == ".safetensors")
            except OSError:
                pass
    for path in targets:
        fd = -1
        try:
            fd = os.open(path, os.O_RDONLY)
            fadvise(fd, 0, 0, dontneed)
        except OSError:
            pass
        finally:
            if fd >= 0:
                with contextlib.suppress(OSError):
                    os.close(fd)


def _close_weak(ref: weakref.ref[SharedPinnedExperts]) -> None:
    obj = ref()
    if obj is not None:
        obj.close()


class SharedPinnedExperts:
    """全 `(layer, expert)` の重みを `/dev/shm` 上の単一 16B 整列 `MAP_SHARED` 表へ配置し CUDA UVA ピン留めする。

    複数 GPU プロセスが同一モデルを起動する場合、`fcntl.flock` で排他初期化し、後続プロセスは
    既存の `.ready` 表を 0 コピーで共有マップする（4 プロセスでも host RAM 消費は 1 倍の ~68 GB のみ）。
    """

    def __init__(
        self,
        *,
        device: torch.device,
        layers: int,
        experts: int,
        expert_bytes: int,
        layout: Layout,
        source: Any,
        shm_dir: Path | None = None,
        pin_cuda: bool = True,
        workers: int = 16,
    ) -> None:
        if layers < 1 or experts < 1 or expert_bytes < 1:
            raise BlockError("BLOCK SharedPinnedExperts requires positive layers, experts and expert_bytes")
        shm_dir = default_shm_dir() if shm_dir is None else shm_dir
        if not shm_dir.is_dir():
            raise DirectUvaUnavailable(f"shared memory directory does not exist: {shm_dir}")

        self.device = device
        self.layers = int(layers)
        self.experts = int(experts)
        self.expert_bytes = int(expert_bytes)
        self.shm_stride = align16(self.expert_bytes)
        self.total_slots = self.layers * self.experts
        self.total_bytes = self.total_slots * self.shm_stride
        self.shm_dir = shm_dir
        self._fd: int = -1
        self._mm: mmap.mmap | None = None
        self._arr: np.ndarray | None = None
        self._registered_ptrs: list[int] = []
        self._unregister: Any = None
        self._closed = False

        tag = _source_signature(source, layers=self.layers, experts=self.experts, expert_bytes=self.expert_bytes, layout=layout)
        self.data_path = shm_dir / f"vtrino_direct_uva_{tag}.bin"
        self.ready_path = shm_dir / f"vtrino_direct_uva_{tag}.ready"
        self.lock_path = shm_dir / f"vtrino_direct_uva_{tag}.lock"

        t0 = time.perf_counter()
        self.reused = self._ensure_file(source, workers=workers)
        self._map_file()
        _drop_routed_page_cache(source, self.layers)
        self._extract_globals(layout)
        if pin_cuda and device.type == "cuda":
            try:
                self._pin_cuda_memory()
            except Exception:
                self.close()
                raise
        self.build_s = time.perf_counter() - t0
        atexit.register(_close_weak, weakref.ref(self))

    def _is_ready(self) -> bool:
        try:
            if not (self.ready_path.is_file() and self.data_path.is_file()):
                return False
            if self.data_path.stat().st_size != self.total_bytes:
                return False
            return self.ready_path.read_text(encoding="utf-8").strip() == str(self.total_bytes)
        except OSError:
            return False

    def _ensure_file(self, source: Any, *, workers: int) -> bool:
        """排他ロック下で `/dev/shm` 表を構築または再利用する。再利用したなら True。"""
        if self._is_ready():
            return True
        lock_fd = os.open(self.lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            if self._is_ready():
                return True
            try:
                st = os.statvfs(self.shm_dir)
                avail = int(st.f_bavail) * int(st.f_frsize)
            except OSError as exc:
                raise DirectUvaUnavailable(f"statvfs failed on {self.shm_dir}: {exc}") from exc
            margin = _SHM_FREE_MARGIN_BYTES if self.total_bytes >= (1 << 30) else 0
            need = self.total_bytes + margin
            if avail < need:
                raise DirectUvaUnavailable(
                    f"{self.shm_dir} free {avail / (1 << 30):.1f} GiB < required {need / (1 << 30):.1f} GiB"
                )
            for stale in (self.ready_path, self.data_path):
                try:
                    stale.unlink()
                except FileNotFoundError:
                    pass
            tmp_path = self.shm_dir / f"{self.data_path.name}.tmp.{os.getpid()}"
            tmp_fd = -1
            tmp_mm: mmap.mmap | None = None
            try:
                tmp_fd = os.open(tmp_path, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
                os.ftruncate(tmp_fd, self.total_bytes)
                tmp_mm = mmap.mmap(tmp_fd, self.total_bytes, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
                self._populate_mmap(tmp_mm, source, workers=workers)
                tmp_mm.close()
                tmp_mm = None
                os.close(tmp_fd)
                tmp_fd = -1
                os.replace(tmp_path, self.data_path)
                ready_tmp = self.shm_dir / f"{self.ready_path.name}.tmp.{os.getpid()}"
                ready_tmp.write_text(f"{self.total_bytes}\n", encoding="utf-8")
                os.replace(ready_tmp, self.ready_path)
            except Exception as exc:
                if tmp_mm is not None:
                    tmp_mm.close()
                if tmp_fd >= 0:
                    os.close(tmp_fd)
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
                if isinstance(exc, (DirectUvaUnavailable, BlockError)):
                    raise
                raise DirectUvaUnavailable(f"failed to populate {self.data_path}: {exc}") from exc
            return False
        finally:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            finally:
                os.close(lock_fd)

    def _populate_mmap(self, mm: mmap.mmap, source: Any, *, workers: int) -> None:
        """16B 整列の mmap バッファへ全層の expert を並列読み込みする（返却時に numpy view を完全解放）。"""
        dst = np.frombuffer(mm, dtype=np.uint8).reshape(self.total_slots, self.shm_stride)
        ebytes = self.expert_bytes
        experts = self.experts
        pad = self.shm_stride - ebytes

        def _fill_layer(layer: int) -> None:
            base = layer * experts
            for e in range(experts):
                row = dst[base + e]
                _read_expert_into(source, layer, e, row[:ebytes])
                if pad:
                    row[ebytes:] = 0

        n_workers = max(1, min(int(workers), self.layers))
        if n_workers == 1:
            for lay in range(self.layers):
                _fill_layer(lay)
        else:
            with ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="vt-duva-fill") as pool:
                list(pool.map(_fill_layer, range(self.layers)))

    def _map_file(self) -> None:
        """構築済み `/dev/shm` 表を `MAP_SHARED` で開き、Python 側 view は書込み禁止にして保持する。"""
        try:
            self._fd = os.open(self.data_path, os.O_RDWR)
            self._mm = mmap.mmap(self._fd, self.total_bytes, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
            arr = np.frombuffer(self._mm, dtype=np.uint8).reshape(self.total_slots, self.shm_stride)
            arr.setflags(write=False)
            self._arr = arr
            self.shm_ptr = int(arr.ctypes.data)
        except OSError as exc:
            self.close()
            raise DirectUvaUnavailable(f"failed to mmap {self.data_path}: {exc}") from exc

    def _extract_globals(self, layout: Layout) -> None:
        """全 expert の NVFP4 global scale `[layers * experts, 3]`（約 288 KiB）を抽出してデバイスへ常駐させる。"""
        assert self._arr is not None
        globs = np.empty((self.total_slots, 3), dtype=np.float32)
        for j, off in enumerate((layout.gate.glob, layout.up.glob, layout.down.glob)):
            globs[:, j] = np.ascontiguousarray(self._arr[:, off:off + 4]).view(np.float32).reshape(-1)
        self.all_globals_cpu = globs
        t = torch.from_numpy(globs)
        self.all_globals = t.to(device=self.device) if self.device.type == "cuda" else t

    def _pin_cuda_memory(self) -> None:
        """`/dev/shm` の `MAP_SHARED` 領域を `cudaHostRegister` で UVA ピン留めし、64B GPU 読み出し自己検査を通す。"""
        try:
            reg, unreg = _cudart_register()
        except BlockError as exc:
            raise DirectUvaUnavailable(str(exc)) from exc
        self._unregister = unreg

        pinned = False
        last_code = 0
        for flags in (HOST_REGISTER_DEFAULT, HOST_REGISTER_PORTABLE | HOST_REGISTER_MAPPED, HOST_REGISTER_READ_ONLY):
            code = _code(reg(self.shm_ptr, self.total_bytes, flags))
            if code == 0:
                self._registered_ptrs = [self.shm_ptr]
                pinned = True
                break
            last_code = code

        if not pinned:
            layer_bytes = self.experts * self.shm_stride
            if layer_bytes % mmap.PAGESIZE == 0:
                ptrs: list[int] = []
                ok_all = True
                for lay in range(self.layers):
                    ptr = self.shm_ptr + lay * layer_bytes
                    code = _code(reg(ptr, layer_bytes, HOST_REGISTER_DEFAULT))
                    if code != 0:
                        last_code = code
                        ok_all = False
                        break
                    ptrs.append(ptr)
                if ok_all:
                    self._registered_ptrs = ptrs
                    pinned = True
                else:
                    for ptr in ptrs:
                        unreg(ptr)

        if not pinned:
            raise DirectUvaUnavailable(f"cudaHostRegister failed (code {last_code}) for {self.total_bytes} bytes")

        # 64B の実 GPU 転送自己検査（登録アドレスから GPU が正しいバイト列を読めることを即座に確認）
        from vtrino_engine.backends.torch_device.fused_routed_int8 import h2d_copy_async_cuda

        assert self._arr is not None
        probe_n = min(64, self.expert_bytes)
        probe_dev = torch.empty((probe_n,), dtype=torch.uint8, device=self.device)
        stream = int(torch.cuda.current_stream(self.device).cuda_stream)
        ok = h2d_copy_async_cuda(int(probe_dev.data_ptr()), self.shm_ptr, probe_n, stream, self.device)
        if not ok:
            raise DirectUvaUnavailable("vt_h2d_copy_async unavailable for Direct-UVA self-test")
        torch.cuda.current_stream(self.device).synchronize()
        got = probe_dev.to("cpu").numpy()
        expect = self._arr[0, :probe_n]
        if not np.array_equal(got, expect):
            raise DirectUvaUnavailable("Direct-UVA 64B self-test mismatch")

    def view(self, layer: int, expert: int) -> np.ndarray:
        """`(layer, expert)` の 0 コピー read-only `uint8[expert_bytes]` view を返す。"""
        assert self._arr is not None
        return self._arr[layer * self.experts + expert, :self.expert_bytes]

    def host_ptr(self, layer: int, expert: int) -> int:
        """`(layer, expert)` の pinned host UVA 先頭アドレスを返す。"""
        return self.shm_ptr + (layer * self.experts + expert) * self.shm_stride

    def close(self) -> None:
        """CUDA ホストピン留め解除と mmap / fd の解放（共有 `/dev/shm` ファイル自体は再利用のため残す）。"""
        if self._closed:
            return
        self._closed = True
        if self._registered_ptrs and self._unregister is not None:
            for ptr in self._registered_ptrs:
                with contextlib.suppress(RuntimeError, OSError):
                    self._unregister(ptr)
            self._registered_ptrs.clear()
        self._arr = None
        if self._mm is not None:
            with contextlib.suppress(BufferError, OSError, ValueError):
                self._mm.close()
            self._mm = None
        if self._fd >= 0:
            with contextlib.suppress(OSError):
                os.close(self._fd)
            self._fd = -1


def direct_uva_plan_cpu(
    ids: np.ndarray,
    slots_l: np.ndarray,
    row_table: np.ndarray | None,
    all_globals: np.ndarray,
    *,
    layer: int,
    blocks: int,
    job_offset: int = 0,
    vram_cache_slots: int = 0,
    pool_size: int = 0,
    record_loads: bool = True,
    loaded_n: int = 0,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, list[tuple[int, int, int]], int]:
    """`k_direct_uva_plan` の CPU 参照実装（単体検査・CUDA パリティ照合用）。

    戻り値は `(nj, meta_keys, meta_dsts, stage_glob, stage_blk_row, stage_blk_tok, stage_blk_pair, new_loaded_n, new_meta, err)`。
    """
    rows = int(ids.shape[0])
    meta_keys = np.full((blocks,), -1, dtype=np.int32)
    meta_dsts = np.full((blocks,), -1, dtype=np.int32)
    stage_glob = np.zeros((vram_cache_slots + blocks, 3), dtype=np.float32)
    stage_blk_row = np.full((blocks,), -1, dtype=np.int64)
    stage_blk_tok = np.full((blocks, 16), -1, dtype=np.int32)
    stage_blk_pair = np.full((blocks * 16,), -1, dtype=np.int64)
    new_meta: list[tuple[int, int, int]] = []
    err = 0

    items: list[tuple[int, int, int, int]] = []  # (e, pair, tok, nonres)
    for t in range(rows):
        seen: set[int] = set()
        for lane in range(TOP_K):
            e = int(ids[t, lane])
            if e < 0 or e >= EXPERTS:
                return 0, meta_keys, meta_dsts, stage_glob, stage_blk_row, stage_blk_tok, stage_blk_pair, loaded_n, new_meta, 1
            if e in seen:
                continue
            seen.add(e)
            slot = int(slots_l[e])
            if slot >= 0 and (row_table is None or int(row_table[slot]) >= 0):
                continue
            items.append((e, t * TOP_K + lane, t, 1 if slot < 0 else 0))

    items.sort(key=lambda x: (x[0], x[1]))
    loaded_cur = int(loaded_n)
    j = 0
    a = 0
    na = len(items)
    while a < na:
        a1 = a + 1
        while a1 < na and items[a1][0] == items[a][0]:
            a1 += 1
        b = j - job_offset
        if 0 <= b < blocks:
            e = items[a][0]
            key = layer * EXPERTS + e
            dst_row = vram_cache_slots + b
            if items[a][3] and record_loads:
                if loaded_cur < pool_size:
                    c_slot = loaded_cur
                    loaded_cur += 1
                    new_meta.append((layer, e, 1))
                    if c_slot < vram_cache_slots:
                        dst_row = c_slot
                else:
                    err = 1
            meta_keys[b] = key
            meta_dsts[b] = dst_row
            stage_blk_row[b] = dst_row
            stage_glob[dst_row] = all_globals[key]
            cnt = a1 - a
            if cnt > 16:
                err = 1
                cnt = 16
            for m in range(cnt):
                stage_blk_tok[b, m] = items[a + m][2]
                stage_blk_pair[b * 16 + m] = items[a + m][1]
        j += 1
        a = a1

    return j, meta_keys, meta_dsts, stage_glob, stage_blk_row, stage_blk_tok, stage_blk_pair, loaded_cur, new_meta, err


class DirectUvaHandshake:
    """`RamHandshake` のゼロワーカー Direct-UVA 版（CUDA Graph / `verify_whole` 完全対応）。

    - C ワーカーを起動しない（`k_hs_publish_sys`・`k_hs_wait_sys`・`k_hs_hint_select_sys` ゼロ）。
    - `stage_async` が専用 stream 上で `k_direct_uva_plan` + `k_direct_uva_copy` を実行し、
      `main_stream` の GPU 常駐 `dp4a`・`shared_expert` と並列に VRAM ステージングを行う。
    - 動的ロード expert は 16B 整列の `_vram_stage_buf[:vram_cache_slots]` に保持し、
      `commit_block` の GPU 昇格を PCIe なしの VRAM→VRAM D2D コピーで完結させる。
    """

    direct_uva: bool = True

    def __init__(
        self,
        device: torch.device,
        *,
        shared: SharedPinnedExperts,
        pool_size: int,
        max_rows: int = 8,
    ) -> None:
        if device.type != "cuda":
            raise DirectUvaUnavailable("DirectUvaHandshake requires a CUDA device")
        if not 1 <= max_rows <= 12:
            raise BlockError("BLOCK DirectUvaHandshake max_rows must be 1..12")
        if pool_size < 1:
            raise BlockError("BLOCK DirectUvaHandshake requires pool_size >= 1")
        from vtrino_engine.backends.torch_device.fused_routed_int8 import has_direct_uva_stage_cuda

        if not has_direct_uva_stage_cuda(device):
            raise DirectUvaUnavailable("vt_direct_uva_stage_run kernel is unavailable")

        self.device = device
        self.shared = shared
        self.layers = shared.layers
        self.expert_bytes = shared.expert_bytes
        self.max_rows = int(max_rows)
        self.pool_size = int(pool_size)
        self.loads_enabled = True
        self.gpu_loads = True
        self.moe: Any = None
        self.calls = 0
        self.hints = 0
        self.loads_total = 0
        # `_ffn_parts` の graph key 互換属性（Direct-UVA は先読みを使わない）
        self.prefetch_rule = False
        self.prefetch_top_k = TOP_K
        self.prefetch_max_rows = 0
        self.prefetch_scale = 1.0

        self.d_loaded_n = torch.zeros(1, dtype=torch.int32, device=device)
        self.h_loaded_n = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        self.h_loaded_meta = torch.zeros(self.pool_size * 3, dtype=torch.int32, pin_memory=True)
        self.err_dev = torch.zeros(1, dtype=torch.int32, device=device)

        self._gpu_stage_cap = 48
        self._stage_stride = align16(self.expert_bytes)
        cap = self._gpu_stage_cap
        self._gpu_stage_meta = torch.zeros((1 + 2 * cap,), dtype=torch.int32, device=device)
        self._gpu_stage_glob = torch.zeros((cap, 3), dtype=torch.float32, device=device)
        self._gpu_stage_blk_row = torch.zeros((cap,), dtype=torch.int64, device=device)
        self._gpu_stage_blk_tok = torch.full((cap, 16), -1, dtype=torch.int32, device=device)
        self._gpu_stage_blk_pair = torch.full((cap * 16,), -1, dtype=torch.int64, device=device)
        self._gpu_dummy_i64 = torch.zeros((1,), dtype=torch.int64, device=device)
        self._vram_cache_slots = 0
        self._vram_stage_buf: Tensor | None = None

        try:
            torch.cuda.empty_cache()
            free_b, _tot_b = torch.cuda.mem_get_info(device)
            avail_slots = int((free_b - _VRAM_CACHE_HEADROOM_BYTES) // self._stage_stride) - cap
            cache_slots = min(self.pool_size, _VRAM_CACHE_MAX_SLOTS, max(0, avail_slots))
            if cache_slots >= 32:
                self._vram_stage_buf = torch.empty(
                    (cache_slots + cap, self._stage_stride), dtype=torch.uint8, device=device
                )
                self._gpu_stage_glob = torch.zeros((cache_slots + cap, 3), dtype=torch.float32, device=device)
                self._vram_cache_slots = cache_slots
        except (RuntimeError, ValueError):
            self._vram_stage_buf = None
            self._vram_cache_slots = 0

    @classmethod
    def open(
        cls,
        device: torch.device,
        *,
        layers: int,
        layout: Layout,
        source: Any,
        pool_size: int,
        expert_bytes: int,
        max_rows: int = 8,
        shm_dir: Path | None = None,
    ) -> DirectUvaHandshake:
        """共有 pinned `/dev/shm` 表を構築/再利用し、`DirectUvaHandshake` を開く。"""
        from vtrino_engine.backends.torch_device.fused_routed_int8 import has_direct_uva_stage_cuda

        if device.type != "cuda" or not has_direct_uva_stage_cuda(device):
            raise DirectUvaUnavailable("CUDA Direct-UVA stage kernel is unavailable")
        shared = SharedPinnedExperts(
            device=device,
            layers=layers,
            experts=EXPERTS,
            expert_bytes=expert_bytes,
            layout=layout,
            source=source,
            shm_dir=shm_dir,
            pin_cuda=True,
        )
        try:
            hs = cls(device, shared=shared, pool_size=pool_size, max_rows=max_rows)
        except Exception:
            shared.close()
            raise
        status = "reused" if shared.reused else "built"
        print(
            f"vtrino serve: direct_uva=on ({status} {shared.total_bytes / (1 << 30):.2f} GiB in "
            f"{shared.build_s:.2f}s at {shared.data_path}, vram_cache_slots={hs._vram_cache_slots}, "
            "0 CPU worker, 0 prefetch)",
            file=sys.stderr,
        )
        return hs

    def close(self) -> None:
        """共有 pinned `/dev/shm` マッピングを閉じる。"""
        self.shared.close()

    def begin_block(self) -> None:
        """検証 block 開始時に動的ロード件数カウンタとエラー印をゼロ初期化する。"""
        self.h_loaded_n[0] = 0
        self.d_loaded_n.zero_()
        self.err_dev.zero_()

    def has_loaded(self) -> bool:
        """この block で GPU が動的ロードした非 GPU 常駐 expert が 1 件以上あるか（GPU 同期不要）。"""
        return int(self.h_loaded_n[0].item()) > 0

    def pinned_ptrs(self) -> dict[tuple[int, int], int]:
        """この block の動的ロード key → 転送元アドレス（VRAM D2D 優先、溢れ分は `/dev/shm` pinned UVA）。"""
        n = int(self.h_loaded_n[0].item())
        if n <= 0:
            return {}
        meta = self.h_loaded_meta[:3 * n].numpy()
        vram_base = int(self._vram_stage_buf.data_ptr()) if self._vram_stage_buf is not None else 0
        vram_cap = self._vram_cache_slots
        stride = self._stage_stride
        out: dict[tuple[int, int], int] = {}
        for i in range(n):
            if meta[3 * i + 2]:
                lay = int(meta[3 * i])
                exp = int(meta[3 * i + 1])
                src = (vram_base + i * stride) if (vram_base and i < vram_cap) else self.shared.host_ptr(lay, exp)
                out[(lay, exp)] = src
        return out

    def take_loaded(self, spare: list[np.ndarray] | None = None) -> list[tuple[tuple[int, int], np.ndarray]]:
        """この block で動的ロードした `(layer, expert)` と `/dev/shm` 0 コピー view を返す。"""
        del spare
        n = int(self.h_loaded_n[0].item())
        out: list[tuple[tuple[int, int], np.ndarray]] = []
        if n > 0:
            meta = self.h_loaded_meta[:3 * n].numpy()
            for i in range(n):
                if meta[3 * i + 2]:
                    key = (int(meta[3 * i]), int(meta[3 * i + 1]))
                    out.append((key, self.shared.view(key[0], key[1])))
            self.loads_total += len(out)
        self.h_loaded_n[0] = 0
        return out

    def can_async_stage(self, n: int, stage_buf: Tensor | None) -> bool:
        """単一チャンク非同期ステージが可能か（`n <= cap`、B<=4 では常に True）。"""
        if self._vram_stage_buf is not None:
            return 0 < n <= self._gpu_stage_cap
        if stage_buf is None:
            return False
        cap = min(int(stage_buf.shape[0]), self._gpu_stage_cap)
        return 0 < n <= cap

    def stage_async(
        self,
        n: int,
        *,
        ids: Tensor,
        slots_l: Tensor,
        row_table: Tensor | None,
        layer: int,
        record_loads: bool,
        stage_buf: Tensor,
        stream: torch.cuda.Stream,
    ) -> None:
        """専用 CUDA stream 上で `k_direct_uva_plan` + `k_direct_uva_copy` を実行する（CUDA Graph 対応）。"""
        from vtrino_engine.backends.torch_device.fused_routed_int8 import direct_uva_stage_cuda

        rows = n // TOP_K
        buf = self._vram_stage_buf if self._vram_stage_buf is not None else stage_buf[:n]
        vcache = self._vram_cache_slots if self._vram_stage_buf is not None else 0
        gbuf = self._gpu_stage_glob if self._vram_stage_buf is not None else self._gpu_stage_glob[:n]
        with torch.cuda.stream(stream):
            ok = direct_uva_stage_cuda(
                ids,
                slots_l,
                row_table,
                self.shared.all_globals,
                self.shared.shm_ptr,
                self.d_loaded_n,
                self.h_loaded_n,
                self.h_loaded_meta,
                self.err_dev,
                self._gpu_stage_meta[:1 + 2 * n],
                buf,
                gbuf,
                self._gpu_stage_blk_row[:n],
                self._gpu_stage_blk_tok[:n],
                self._gpu_stage_blk_pair[:n * 16],
                layer=layer,
                rows=rows,
                blocks=n,
                job_offset=0,
                vram_cache_slots=vcache,
                pool_size=self.pool_size,
                record_loads=record_loads,
                shm_stride=self.shared.shm_stride,
                expert_bytes=self.expert_bytes,
                flush_host=(layer == self.layers - 1),
            )
        if not ok:
            raise BlockError("BLOCK vt_direct_uva_stage_run is unavailable")

    def compute_staged(
        self,
        pairs: Tensor,
        *,
        x: Tensor,
        layout: Any,
        stage_buf: Tensor,
        pairs_fn: Any,
        tiling: Any,
    ) -> None:
        """`stage_async` 完了後の VRAM ステージ行から `dp4a` を計算し `pairs` へ書き込む（main stream）。"""
        from vtrino_engine.backends.torch_device.fused_routed_triton import DeviceIndex

        n = int(pairs.shape[0])
        n_tok = n // TOP_K
        idx = DeviceIndex(
            blk_row=self._gpu_stage_blk_row[:n],
            blk_tok=self._gpu_stage_blk_tok[:n],
            blk_pair=self._gpu_stage_blk_pair[:n * 16],
            slot_index=self._gpu_dummy_i64,
            pair_tok=self._gpu_dummy_i64,
            pair_row=self._gpu_dummy_i64,
        )
        buf = self._vram_stage_buf if self._vram_stage_buf is not None else stage_buf[:n]
        gbuf = self._gpu_stage_glob if self._vram_stage_buf is not None else self._gpu_stage_glob[:n]
        pairs_fn(x, None, layout, buf, gbuf, idx, tiling, out=pairs, shape=(n, n_tok))

    def collect(
        self,
        pairs: Tensor,
        *,
        ids: Tensor,
        slots_l: Tensor,
        row_table: Tensor | None,
        layer: int,
        record_loads: bool,
        x: Tensor,
        layout: Any,
        stage_buf: Tensor,
        pairs_fn: Any,
        tiling: Any,
    ) -> None:
        """`n > cap`（例: rows=5..8）のチャンク分割フォールバック実行（main stream）。"""
        from vtrino_engine.backends.torch_device.fused_routed_int8 import direct_uva_stage_cuda
        from vtrino_engine.backends.torch_device.fused_routed_triton import DeviceIndex

        n = int(pairs.shape[0])
        if n % TOP_K or n > self.max_rows * TOP_K:
            raise BlockError("BLOCK DirectUvaHandshake pairs must be BF16 [rows*10, hidden]")
        n_tok = n // TOP_K
        cap = self._gpu_stage_cap if self._vram_stage_buf is not None else min(int(stage_buf.shape[0]), self._gpu_stage_cap)
        for off in range(0, n, cap):
            cnt = min(cap, n - off)
            buf = self._vram_stage_buf if self._vram_stage_buf is not None else stage_buf[:cnt]
            vcache = self._vram_cache_slots if self._vram_stage_buf is not None else 0
            gbuf = self._gpu_stage_glob if self._vram_stage_buf is not None else self._gpu_stage_glob[:cnt]
            ok = direct_uva_stage_cuda(
                ids,
                slots_l,
                row_table,
                self.shared.all_globals,
                self.shared.shm_ptr,
                self.d_loaded_n,
                self.h_loaded_n,
                self.h_loaded_meta,
                self.err_dev,
                self._gpu_stage_meta[:1 + 2 * cnt],
                buf,
                gbuf,
                self._gpu_stage_blk_row[:cnt],
                self._gpu_stage_blk_tok[:cnt],
                self._gpu_stage_blk_pair[:cnt * 16],
                layer=layer,
                rows=n_tok,
                blocks=cnt,
                job_offset=off,
                vram_cache_slots=vcache,
                pool_size=self.pool_size,
                record_loads=record_loads,
                shm_stride=self.shared.shm_stride,
                expert_bytes=self.expert_bytes,
                flush_host=(layer == self.layers - 1 and off + cnt >= n),
            )
            if not ok:
                raise BlockError("BLOCK vt_direct_uva_stage_run is unavailable")
            idx = DeviceIndex(
                blk_row=self._gpu_stage_blk_row[:cnt],
                blk_tok=self._gpu_stage_blk_tok[:cnt],
                blk_pair=self._gpu_stage_blk_pair[:cnt * 16],
                slot_index=self._gpu_dummy_i64,
                pair_tok=self._gpu_dummy_i64,
                pair_row=self._gpu_dummy_i64,
            )
            pairs_fn(x, None, layout, buf, gbuf, idx, tiling, out=pairs, shape=(cnt, n_tok))

    def error_flag(self) -> Tensor:
        """GPU 側エラー印（`FiniteGuard.check_flags` で forward 末に検査）。"""
        return self.err_dev

    def stats(self) -> dict[str, float]:
        """観測用カウンタ（`diag/profile.py` 互換）。"""
        return {
            "direct_uva": 1.0,
            "requests": float(self.calls),
            "loads_total": float(self.loads_total),
            "vram_cache_slots": float(self._vram_cache_slots),
            "shm_bytes": float(self.shared.total_bytes),
            "hints": 0.0,
        }


__all__ = [
    "DEFAULT_SHM_DIR",
    "DirectUvaHandshake",
    "DirectUvaUnavailable",
    "SharedPinnedExperts",
    "align16",
    "direct_uva_plan_cpu",
]
