"""CPU の NVFP4 W4A16 routed MoE（C kernel `csrc/vt_nvfp4_moe.c` を ctypes で読む）。

- 共有ライブラリは `python -m vtrino_engine.backends.cpu.native build` で作る（cc が必要。macOS で既定 SDK の
  linker が壊れている時は環境変数 SDKROOT で SDK を指定する）。無ければ BLOCK（numba や参照へ黙って落とさない）。
- 数値は参照 backend の `routed_moe` と同じ定義（C の冒頭の注記）。照合は `tests/test_cpu_native.py`。
- 入出力は参照と同じ torch BF16。重み（packed code・block scale・global）は常駐 pool の置き場を copy なしで渡す。
"""

from __future__ import annotations

import ctypes
import itertools
import os
import platform
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from vtrino_engine.errors import BlockError

ABI_VERSION = 9  # 4: vt_moe_raw_pairs、5: handshake、6: SSD 読込み、7: 先読み、8: IO thread・統計 12、9: INT8 経路・contiguous down・lock-free pool
PATHS = {"scalar": 0, "avx2": 1, "neon_bf16": 2, "avx512": 3, "scalar_int8": 4, "avx2_int8": 5, "neon_int8": 6}
CSRC = Path(__file__).with_name("csrc") / "vt_nvfp4_moe.c"
# Linux の名前を `_vt_nvfp4_moe.so` にすると、pkgutil・import 系が Python の拡張 module と見なして import しようとし
# （PyInit が無いので ImportError）、全 module を import する検査が Linux だけ落ちた。`.native.so` は module 名に
# ならない（ドットを含む）ので、ctypes の共有 library としてだけ扱われる。
LIB_NAME = "_vt_nvfp4_moe" + (".dylib" if sys.platform == "darwin" else ".native.so")


LAYOUT_KEYS = ("gate", "gate.scale", "gate.global", "up", "up.scale", "up.global", "down", "down.scale", "down.global")


class ExpertLayout:
    """1 expert の連続 byte 列の中の 9 tensor の位置（全 expert で共通）。寸法と並びの前提を作成時に検査する。"""

    def __init__(self, offsets: np.ndarray, hidden: int, inter: int, nbytes: int) -> None:
        self.offsets, self.hidden, self.inter, self.nbytes = offsets, hidden, inter, nbytes

    @classmethod
    def from_offsets(cls, offsets: Mapping[str, int], *, hidden: int, inter: int) -> ExpertLayout:
        """key → byte 位置から作る。各 tensor の大きさ（packed code・scale・global）が寸法と合い、重ならないこと。"""
        if set(offsets) != set(LAYOUT_KEYS) or hidden % 16 or inter % 16:
            raise ValueError("invalid expert layout key or dimensions")
        sizes = {}
        for proj, out_dim, in_dim in (("gate", inter, hidden), ("up", inter, hidden), ("down", hidden, inter)):
            sizes[proj], sizes[proj + ".scale"], sizes[proj + ".global"] = out_dim * in_dim // 2, out_dim * in_dim // 16, 4
        spans = sorted((int(offsets[k]), int(offsets[k]) + sizes[k]) for k in LAYOUT_KEYS)
        if spans[0][0] < 0 or any(a[1] > b[0] for a, b in itertools.pairwise(spans)):
            raise ValueError("expert layout tensors overlap")
        return cls(np.array([offsets[k] for k in LAYOUT_KEYS], np.int64), hidden, inter, spans[-1][1])


def _cpu_list(text: str) -> set[int]:
    """Linux の cpu list（例 "0-7,16-23"）を集合にする。"""
    out: set[int] = set()
    for part in text.strip().split(","):
        if not part:
            continue
        lo, _, hi = part.partition("-")
        out.update(range(int(lo), int(hi or lo) + 1))
    return out


def physical_cores(sysfs: Path = Path("/sys/devices/system/cpu"), *, pcore_list: Path = Path("/sys/devices/cpu_core/cpus")) -> int:
    """既定の thread 数＝この process が使える物理コア数（SMT を数えない。混在 CPU では性能コアだけ）。

    x86 実機（Ryzen 7945HX・i9-14900K）で、SMT を含む論理 CPU 数より物理コア数の方が速かった（帯域で決まる処理）。
    E-H18 P1（2026-12-02、Apple M2 の 4 性能コア＋4 高効率コア）: 8 thread（高効率コアを含む）は 4 thread より遅かった
    （1 token・9 expert で 8.0 GB/s 対 13.9 GB/s）。重い thread を高効率コアが引きずるため、性能コアだけを数える。
    Linux は topology（package・core）を affinity の範囲で数え、Intel の混在 CPU（/sys/devices/cpu_core/cpus がある時）は
    その一覧の CPU だけにする。macOS は hw.perflevel0.physicalcpu（無ければ hw.physicalcpu）。読めなければ論理 CPU 数。
    """
    if sys.platform == "darwin":
        for key in ("hw.perflevel0.physicalcpu", "hw.physicalcpu"):
            done = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, check=False)
            if done.returncode == 0 and done.stdout.strip().isdigit():
                return int(done.stdout)
        return os.cpu_count() or 1
    cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else list(range(os.cpu_count() or 1))
    if pcore_list.is_file():
        perf = _cpu_list(pcore_list.read_text())
        if perf & set(cpus):
            cpus = sorted(perf & set(cpus))
    cores = set()
    for cpu in cpus:
        topo = sysfs / f"cpu{cpu}" / "topology"
        try:
            cores.add(((topo / "physical_package_id").read_text().strip(), (topo / "core_id").read_text().strip()))
        except OSError:
            return len(cpus) or 1
    return len(cores) or 1


class _Expert(ctypes.Structure):
    _fields_ = [(name, ctypes.c_void_p) for name in ("gate", "gate_s", "up", "up_s", "down", "down_s")] + [
        (name, ctypes.c_float) for name in ("g_gate", "g_up", "g_down")]


class HandshakeConfig(ctypes.Structure):
    """E-H21: C の `vt_hs_cfg`（GPU との handshake の表の場所と寸法）。pointer は worker を止めるまで生きていること。"""

    _fields_ = [("req", ctypes.c_void_p), ("done", ctypes.c_void_p), ("ids", ctypes.c_void_p), ("xb", ctypes.c_void_p),
                ("resp", ctypes.c_void_p), ("ram_mask", ctypes.c_void_p), ("addr", ctypes.c_void_p), ("off", ctypes.c_void_p),
                ("layers", ctypes.c_int32), ("H", ctypes.c_int32), ("I", ctypes.c_int32), ("maxr", ctypes.c_int32),
                ("gpu_of", ctypes.c_void_p), ("fd_of", ctypes.c_void_p), ("foff", ctypes.c_void_p), ("pool", ctypes.c_void_p),
                ("loaded", ctypes.c_void_p), ("loaded_n", ctypes.c_void_p), ("expert_bytes", ctypes.c_int64),
                ("npool", ctypes.c_int32), ("flags", ctypes.c_int32), ("hint", ctypes.c_void_p), ("map_of", ctypes.c_void_p),
                ("gpu_job_n", ctypes.c_void_p), ("gpu_job_slot", ctypes.c_void_p), ("gpu_job_glob", ctypes.c_void_p),
                ("gpu_job_tok", ctypes.c_void_p), ("gpu_job_pair", ctypes.c_void_p)]


def build(out: Path | None = None, *, cc: str | None = None, arch: str | None = None) -> Path:
    """C kernel を共有ライブラリにする。失敗は compiler の出力つきで BLOCK。"""
    target = out or Path(__file__).with_name(LIB_NAME)
    compiler = cc or os.environ.get("CC", "cc")
    flags = ["-O3", "-std=c11", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off", "-fPIC", "-shared", "-pthread"]
    machine = arch or platform.machine()
    if machine in ("arm64", "aarch64"):
        flags.append("-march=armv8.2-a")  # BF16 は関数単位の target 属性と実行時検出で使う
    if sys.platform == "darwin" and arch:
        flags += ["-arch", arch]
    cmd = [compiler, *flags, "-o", str(target), str(CSRC), "-lm"]
    done = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise BlockError(f"BLOCK CPU kernel build failed: {' '.join(cmd)}\n{done.stdout}{done.stderr}")
    return target


class NativeMoE:
    """C kernel の routed MoE。thread pool は process で 1 つ（2 個目の直接生成は BLOCK）。

    process 内で共有する口は `NativeMoE.shared()`。初回だけ生成し、以降は同じ instance を返す（threads が違えば BLOCK）。
    """

    _created = False
    _shared: NativeMoE | None = None

    @classmethod
    def shared(cls, *, threads: int | None = None) -> NativeMoE:
        """process で共有する instance を返す。初回だけ作り、threads が初回と違えば BLOCK する（黙って作り直さない）。"""
        if cls._shared is None:
            cls._shared = cls(threads=threads)
            return cls._shared
        if threads is not None and threads != cls._shared.threads:
            raise BlockError(f"BLOCK shared NativeMoE already created with threads={cls._shared.threads} (requested {threads})")
        return cls._shared

    def __init__(self, *, threads: int | None = None, lib: Path | None = None) -> None:
        if NativeMoE._created:
            raise BlockError("BLOCK only one NativeMoE per process (use NativeMoE.shared())")
        path = lib or Path(__file__).with_name(LIB_NAME)
        if not path.is_file():
            raise BlockError(f"BLOCK CPU kernel is missing: {path} (python -m vtrino_engine.backends.cpu.native build)")
        self.lib = ctypes.CDLL(str(path))
        if self.lib.vt_abi_version() != ABI_VERSION:
            raise BlockError("BLOCK CPU kernel ABI version mismatch (rebuild)")
        self.lib.vt_moe.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 7
        self.lib.vt_moe.restype = ctypes.c_int
        self.lib.vt_moe_raw.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 8
        self.lib.vt_moe_raw.restype = ctypes.c_int
        self.lib.vt_moe_raw_pairs.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 10
        self.lib.vt_moe_raw_pairs.restype = ctypes.c_int
        self.lib.vt_hs_start.argtypes = [ctypes.POINTER(HandshakeConfig)]
        self.lib.vt_hs_start.restype = ctypes.c_int
        self.lib.vt_hs_stop.argtypes = []
        self.lib.vt_hs_stop.restype = ctypes.c_int
        self.lib.vt_hs_publish.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
        self.lib.vt_hs_publish.restype = ctypes.c_int
        self.lib.vt_hs_wait.argtypes = [ctypes.c_int, ctypes.c_long]
        self.lib.vt_hs_wait.restype = ctypes.c_int
        self.lib.vt_hs_stats.argtypes = [ctypes.c_void_p]
        self.lib.vt_hs_stats.restype = None
        self.lib.vt_hs_served.argtypes = []
        self.lib.vt_hs_served.restype = ctypes.c_long
        self.lib.vt_scratch_bytes.argtypes = [ctypes.c_int] * 5
        self.lib.vt_scratch_bytes.restype = ctypes.c_long
        self.lib.vt_dot_rows.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float,
                                         ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        env_threads = os.environ.get("VTRINO_CPU_THREADS", "").strip()
        if threads is None and env_threads.isdigit() and int(env_threads) >= 1:
            count = int(env_threads)
        else:
            count = threads or physical_cores()
        chosen = self.lib.vt_init(int(count))
        if chosen < 0:
            raise BlockError(f"BLOCK CPU kernel initialization failed ({chosen})")
        NativeMoE._created = True
        self.threads = count
        self.path = {v: k for k, v in PATHS.items()}[chosen]
        self.auto_path = self.path

    def set_path(self, name: str) -> None:
        """経路を固定する（照合用・INT8 切替用）。この CPU で使えない経路は BLOCK。"""
        if self.lib.vt_set_path(PATHS[name]) < 0:
            raise BlockError(f"BLOCK this CPU cannot use the {name} path")
        self.path = name

    def set_int8(self, enabled: bool) -> str:
        """CPU routed MoE の INT8（q8_16 × 2×E2M1）経路を有効/無効化する。選んだ経路名を返す。"""
        if not enabled:
            self.set_path(self.auto_path)
            return self.path
        candidates = ("avx2_int8", "neon_int8", "scalar_int8") if self.auto_path in ("avx2", "avx512") else (
            ("neon_int8", "scalar_int8") if self.auto_path == "neon_bf16" else ("scalar_int8",)
        )
        for cand in candidates:
            if self.lib.vt_set_path(PATHS[cand]) >= 0:
                self.path = cand
                return cand
        raise BlockError("BLOCK failed to enable CPU int8 path")

    def dot_rows(self, codes: np.ndarray, scales: np.ndarray, glob: float, xb: np.ndarray) -> np.ndarray:
        """照合用: 現在の経路で NVFP4 行列 [O,K] と x[nt,K]（BF16 の uint16）の内積 [O,nt] を返す。"""
        o, half = codes.shape
        nt, k = xb.shape
        if codes.dtype != np.uint8 or scales.dtype != np.uint8 or xb.dtype != np.uint16 or k != half * 2 or scales.shape != (o, k // 16):
            raise ValueError("invalid dot_rows dtype/shape")
        codes, scales, xb = (np.ascontiguousarray(a) for a in (codes, scales, xb))
        out = np.empty((o, nt), np.float32)
        scratch = np.empty(nt * k * 4 + 256 * 64, np.uint8)  # 表 1 個（256 通り × 64 byte、E-H19 の AVX-512 で 32 → 64）
        if self.lib.vt_dot_rows(codes.ctypes.data, scales.ctypes.data, o, k, glob, xb.ctypes.data, nt, out.ctypes.data,
                                scratch.ctypes.data) != 0:
            raise BlockError("BLOCK vt_dot_rows failed")
        return out

    def routed_moe_raw(self, x: Any, ids: np.ndarray, weights: np.ndarray, bases: np.ndarray, layout: ExpertLayout) -> Any:
        """常駐 pool の置き場から直接計算する（本番の経路）。bases[logical ID] は expert の連続 byte 列の先頭（無ければ 0）。

        routing の整理は numpy でまとめて行い、expert ごとの tensor を作らない（1 呼出しの固定費を小さくする）。
        結果は `routed_moe`（tensor の dict で渡す経路）とビット一致する。
        """
        import torch

        n, hidden = x.shape
        if x.dtype != torch.bfloat16 or hidden != layout.hidden or ids.shape != (n, 10) or weights.shape != (n, 10):
            raise ValueError("invalid routed input or route shape")
        if weights.dtype != np.float32 or bases.dtype != np.uint64 or bases.ndim != 1:
            raise ValueError("route weights must be FP32 and bases must be 1-D uint64")
        flat = ids.reshape(-1)
        if flat.size and (int(flat.min()) < 0 or int(flat.max()) >= bases.size):
            raise ValueError("route expert ID out of range")
        order = np.argsort(flat, kind="stable")
        uniq, first = np.unique(flat[order], return_index=True)
        base = np.ascontiguousarray(bases[uniq])
        if not base.all():
            raise ValueError("route expert is not in the store (outside the pool)")
        start = np.append(first, flat.size).astype(np.int32)
        tok = (order // 10).astype(np.int32)
        wgt = np.ascontiguousarray(weights.reshape(-1)[order])
        xb = x.contiguous().view(torch.int16).numpy()
        out = np.zeros((n, hidden), np.float32)
        scratch = np.empty(self.lib.vt_scratch_bytes(n, hidden, layout.inter, uniq.size, flat.size), np.uint8)
        rc = self.lib.vt_moe_raw(n, hidden, layout.inter, uniq.size, base.ctypes.data, layout.offsets.ctypes.data,
                                 start.ctypes.data, tok.ctypes.data, wgt.ctypes.data, xb.ctypes.data, out.ctypes.data,
                                 scratch.ctypes.data)
        if rc != 0:
            raise BlockError(f"BLOCK CPU kernel failed ({rc})")
        return torch.from_numpy(out).to(torch.bfloat16)

    def routed_pairs_raw(self, x: Any, bases: np.ndarray, start: np.ndarray, tok: np.ndarray, pair: np.ndarray,
                         layout: ExpertLayout, *, pairs: int) -> np.ndarray:
        """置き場から直接、割当てごとの down 出力（bf16 の値、FP32[pairs, hidden]）を返す（E-H10、2 段 cache の RAM 段）。

        割当ては expert（logical ID 昇順）ごとに連続: expert k の割当ては start[k]..start[k+1]、tok はその token 行、
        pair は書き先の行（割当てごとに相異なる）。bases[k] は expert k の連続 byte 列の先頭。
        重みは掛けず加算もしない（1 つの加算器は呼出側の combine）。書かない行は 0。値は `routed_moe_raw` の途中の値と同じ。
        形・範囲・重複の不正は BLOCK する。
        """
        import torch

        n, hidden = x.shape
        if x.dtype != torch.bfloat16 or hidden != layout.hidden:
            raise BlockError("BLOCK pair routed input must be BF16 [N, hidden] matching the layout")
        k = int(bases.size)
        if bases.dtype != np.uint64 or bases.ndim != 1:
            raise BlockError("BLOCK pair routed bases must be 1-D uint64")
        if start.dtype != np.int32 or start.shape != (k + 1,) or int(start[0]) != 0 or bool((np.diff(start) < 0).any()):
            raise BlockError("BLOCK pair routed start must be int32[experts+1], from 0 and non-decreasing")
        a = int(start[-1])
        if tok.dtype != np.int32 or pair.dtype != np.int32 or tok.shape != (a,) or pair.shape != (a,):
            raise BlockError("BLOCK pair routed token/pair arrays must be int32[assignments]")
        if type(pairs) is not int or pairs < 1:
            raise BlockError("BLOCK pair routed output rows must be a positive integer")
        if a and (int(tok.min()) < 0 or int(tok.max()) >= n):
            raise BlockError("BLOCK pair routed token row out of range")
        if a and (int(pair.min()) < 0 or int(pair.max()) >= pairs or np.unique(pair).size != a):
            raise BlockError("BLOCK pair routed pair rows must be distinct and within the output")
        if not bases.all():
            raise BlockError("BLOCK pair routed expert base is 0 (not in the store)")
        out = np.zeros((pairs, hidden), np.float32)
        if a == 0:
            return out
        bases, start, tok, pair = (np.ascontiguousarray(v) for v in (bases, start, tok, pair))
        xb = x.contiguous().view(torch.int16).numpy()
        scratch = np.empty(self.lib.vt_scratch_bytes(n, hidden, layout.inter, k, a), np.uint8)
        rc = self.lib.vt_moe_raw_pairs(n, hidden, layout.inter, k, bases.ctypes.data, layout.offsets.ctypes.data,
                                       start.ctypes.data, tok.ctypes.data, None, pair.ctypes.data, xb.ctypes.data, None,
                                       out.ctypes.data, scratch.ctypes.data)
        if rc != 0:
            raise BlockError(f"BLOCK CPU kernel failed ({rc})")
        return out

    def routed_moe(self, x: Any, route: Any, experts: Mapping[int, Mapping[str, Any]], expert_map: Mapping[int, int]) -> Any:
        """参照 `routed_moe` と同じ入出力（torch）。expert は logical ID 昇順に加算する。"""
        import torch

        if x.dtype != torch.bfloat16 or x.dim() != 2:
            raise ValueError("routed input must be BF16 [N,H]")
        ids = route.ids.numpy()
        rw = route.weights.numpy()
        n, hidden = x.shape
        if ids.shape != (n, 10) or rw.shape != ids.shape or rw.dtype != np.float32:
            raise ValueError("invalid route dtype/shape")
        chosen = sorted({int(v) for v in ids.reshape(-1)})
        table = (_Expert * len(chosen))()
        start = np.zeros(len(chosen) + 1, np.int32)
        toks, wgts = [], []
        keep: list[Any] = []  # ctypes に渡す間、連続化した tensor を生かしておく
        inter: int | None = None
        for k, e in enumerate(chosen):
            if e not in expert_map or expert_map[e] not in experts:
                raise ValueError("expert_map/slot missing")
            w = experts[expert_map[e]]
            inter = int(w["gate"].shape[0]) if inter is None else inter
            ptrs = []
            for name, out_dim, in_dim in (("gate", inter, hidden), ("up", inter, hidden), ("down", hidden, inter)):
                code, scale = w[name], w[name + ".scale"]
                if code.dtype != torch.uint8 or scale.dtype != torch.uint8 or not code.is_contiguous() or not scale.is_contiguous():
                    raise ValueError(f"expert {e} {name} must be contiguous uint8 (packed code, E4M3 scale)")
                if tuple(code.shape) != (out_dim, in_dim // 2) or tuple(scale.shape) != (out_dim, in_dim // 16):
                    raise ValueError(f"expert {e} {name} has invalid shape: {tuple(code.shape)} {tuple(scale.shape)}")
                keep += [code, scale]
                ptrs += [code.data_ptr(), scale.data_ptr()]
            table[k] = _Expert(*ptrs, *(float(w[name + ".global"].reshape(())) for name in ("gate", "up", "down")))
            row, col = np.nonzero(ids == e)
            toks.append(row.astype(np.int32))
            wgts.append(rw[row, col])
            start[k + 1] = start[k] + len(row)
        assert inter is not None
        tok = np.ascontiguousarray(np.concatenate(toks), np.int32)
        wgt = np.ascontiguousarray(np.concatenate(wgts), np.float32)
        xb = x.contiguous().view(torch.int16).numpy()
        assignments = int(start[-1])
        out = np.zeros((n, hidden), np.float32)
        scratch = np.empty(self.lib.vt_scratch_bytes(n, hidden, inter, len(chosen), assignments), np.uint8)
        rc = self.lib.vt_moe(n, hidden, inter, len(chosen), ctypes.addressof(table), start.ctypes.data, tok.ctypes.data,
                             wgt.ctypes.data, xb.ctypes.data, out.ctypes.data, scratch.ctypes.data)
        if rc != 0:
            raise BlockError(f"BLOCK CPU kernel failed ({rc})")
        del keep
        return torch.from_numpy(out).to(torch.bfloat16)


def main(argv: list[str] | None = None) -> int:
    """`build` だけを受け付ける。"""
    args = sys.argv[1:] if argv is None else argv
    if args != ["build"]:
        print("usage: python -m vtrino_engine.backends.cpu.native build", file=sys.stderr)
        return 2
    print(build())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
