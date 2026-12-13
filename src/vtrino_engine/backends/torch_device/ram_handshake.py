"""E-H21 段 1: 2 段 cache の RAM 段（CPU の expert）を、GPU と pinned の表で受け渡す C の worker で計算する。

今の経路（`TorchDeviceBackend._two_tier_routed`）は層ごとに ids・rw・x を host へ読み（同期）、Python で計画を作り、C kernel を
呼び、結果を device へ送る。この経路は:
- GPU（CUDA）: Triton の kernel が ids・x を pinned（UVA）の要求の表へ書き、seq を立てる（同期しない）。GPU 段の融合 routed を
  発行した後、別の kernel が worker の done を待ち（spin）、RAM 段の pair を pair 表へ写す。
- CPU の worker（`vt_hs_*`、C の thread）: 層の RAM 段の expert（`addr` が 0 でない）の pair を `vt_moe_raw_pairs` と同じ式で
  計算する。値は今の経路と bit 一致する（同じ C kernel・同じ入力。expert と token の組ごとの計算は他の組に依らない）。
- CPU（検査・Mac）: 要求は host から書き（`vt_hs_publish` が fence の後に seq を立てる）、done を C で待つ。

`addr[layer*512 + e]` は RAM 段で計算する expert の host の bytes の先頭（0 は計算しない＝GPU 段か非常駐）。呼出し側が層ごとに
要求の前に書き、計算が終わるまで bytes を生かしておく（検証 block の途中は常駐が変わらない）。
"""
from __future__ import annotations

try:
    import triton.language as tl  # type: ignore[import-not-found, unused-ignore]
except ImportError:
    tl = None  # type: ignore[assignment, unused-ignore]

from typing import Any

import numpy as np
import torch
from torch import Tensor

from vtrino_engine.backends.cpu.native import ExpertLayout, HandshakeConfig, NativeMoE
from vtrino_engine.errors import BlockError

TOP_K = 10
EXPERTS = 512
WAIT_TIMEOUT_US = 30_000_000  # CPU の経路の待ちの上限（30 秒。worker の異常で永久に待たない）
SPIN_LIMIT = 1 << 30  # GPU の spin の上限（超えたら error の印を立てて抜ける）

_KERNELS: dict[str, Any] = {}


def _cuda_kernels() -> tuple[Any, Any, Any]:
    """publish（ids・x を要求の表へ書いて seq を立てる）・wait（done を待つ）・copy（RAM 段の pair を pair 表へ写す）。"""
    got = _KERNELS.get("hs")
    if got is not None:
        return got  # type: ignore[no-any-return]
    import triton  # type: ignore[import-not-found, unused-ignore]
    import triton.language as tl  # type: ignore[import-not-found, unused-ignore]

    @triton.jit  # type: ignore[untyped-decorator, unused-ignore]
    def publish(ids_ptr, x_ptr, req_ids_ptr, req_x_ptr, req_ptr, seq_ptr, layer, rows,  # type: ignore[no-untyped-def, unused-ignore]
                H: tl.constexpr, BLOCK: tl.constexpr):
        # 1 program。ids（int64 [rows,10]）→ int32、x（BF16 [rows,H]）を写し、layer・rows を書いてから seq を release で立てる
        seq = tl.load(seq_ptr) + 1
        tl.store(seq_ptr, seq)
        o = tl.arange(0, 128)
        tl.store(req_ids_ptr + o, tl.load(ids_ptr + o, mask=o < rows * 10, other=0).to(tl.int32), mask=o < rows * 10)
        for b in range(0, rows * H, BLOCK):
            offs = b + tl.arange(0, BLOCK)
            m = offs < rows * H
            tl.store(req_x_ptr + offs, tl.load(x_ptr + offs, mask=m, other=0), mask=m)
        tl.store(req_ptr + 1, layer)
        tl.store(req_ptr + 2, rows)
        tl.debug_barrier()
        tl.atomic_xchg(req_ptr, seq, sem="release", scope="sys")

    @triton.jit  # type: ignore[untyped-decorator, unused-ignore]
    def wait(done_ptr, seq_ptr, err_ptr, LIMIT: tl.constexpr):  # type: ignore[no-untyped-def, unused-ignore]
        seq = tl.load(seq_ptr)
        d = tl.atomic_add(done_ptr, 0, sem="acquire", scope="sys")
        i = 0
        while (d != seq) & (d != -seq) & (i < LIMIT):
            d = tl.atomic_add(done_ptr, 0, sem="acquire", scope="sys")
            i += 1
        tl.store(err_ptr, tl.where(d == seq, 0, 1))

    @triton.jit  # type: ignore[untyped-decorator, unused-ignore]
    def copy(resp_ptr, mask_ptr, pairs_ptr, H: tl.constexpr, BLOCK: tl.constexpr):  # type: ignore[no-untyped-def, unused-ignore]
        p = tl.program_id(0).to(tl.int64)
        if tl.load(mask_ptr + p, volatile=True) != 0:
            for b in range(0, H, BLOCK):
                offs = b + tl.arange(0, BLOCK)
                m = offs < H  # H が BLOCK の倍数でない時の最後の塊（次の行へはみ出さない）
                tl.store(pairs_ptr + p * H + offs, tl.load(resp_ptr + p * H + offs, mask=m, other=0, volatile=True), mask=m)

    got = (publish, wait, copy)
    _KERNELS["hs"] = got
    return got


def _cuda_hint_kernel() -> Any:
    """予測の ids を hint の表へ書き、seq を release で立てる（1 program）。"""
    got = _KERNELS.get("hint")
    if got is not None:
        return got
    import triton  # type: ignore[import-not-found, unused-ignore]
    import triton.language as tl  # type: ignore[import-not-found, unused-ignore]

    @triton.jit  # type: ignore[untyped-decorator, unused-ignore]
    def hint(ids_ptr, hint_ptr, seq_ptr, layer, n):  # type: ignore[no-untyped-def, unused-ignore]
        seq = tl.load(seq_ptr) + 1
        tl.store(seq_ptr, seq)
        o = tl.arange(0, 128)
        tl.store(hint_ptr + 3 + o, tl.load(ids_ptr + o, mask=o < n, other=0).to(tl.int32), mask=o < n)
        tl.store(hint_ptr + 1, layer)
        tl.store(hint_ptr + 2, n)
        tl.debug_barrier()
        tl.atomic_xchg(hint_ptr, seq, sem="release", scope="sys")

    _KERNELS["hint"] = hint
    return hint


class RamHandshake:
    """GPU（または host）と C の worker の間の要求・応答の表。process に 1 つ（C の worker は 1 本）。"""

    direct_uva: bool = False

    def __init__(self, device: torch.device, *, layers: int, layout: ExpertLayout, max_rows: int = 8,
                 moe: NativeMoE | None = None, source: Any = None, pool_size: int = 0, expert_bytes: int = 0,
                 expert_mmap: bool = False, gpu_loads: bool = False) -> None:
        """pinned の表を確保し、worker を起動する。max_rows は 1 回の要求の token 数の上限（検証 block）。

        E-H21 段 2: source（`ExpertSource`）と pool_size・expert_bytes を与えると、addr が 0 で GPU 段でもない expert（非常駐）を
        worker が file から pool の buffer へ読んで計算する。読んだ buffer は block の終わりに `take_loaded` で受け取る。
        E-H22b: expert_mmap（source が要る）は、pool へ読まずに file の read-only の mmap から直接計算する（page cache を写さない）。
        `take_loaded` は mmap の view（uint8[expert_bytes]、写しなし・書込み不可）を返す。計算する bytes は同じ。
        """
        if not 1 <= max_rows <= 12:
            raise BlockError("BLOCK RAM handshake max_rows must be 1..12")
        self.device = device
        self.layers, self.hidden, self.inter, self.max_rows = layers, layout.hidden, layout.inter, max_rows
        self.moe = moe if moe is not None else NativeMoE.shared(threads=None)
        pin = device.type == "cuda"
        h = layout.hidden

        def buf(n: int, dtype: torch.dtype) -> Tensor:
            return torch.zeros(n, dtype=dtype, pin_memory=pin)

        self.req = buf(4, torch.int32)
        self.done = buf(1, torch.int32)
        self.ids = buf(max_rows * TOP_K, torch.int32)
        self.xb = buf(max_rows * h, torch.int16)  # BF16 の bit
        self.resp = buf(max_rows * TOP_K * h, torch.int16)
        self.ram_mask = buf(max_rows * TOP_K, torch.int32)
        self.addr = np.zeros(layers * EXPERTS, dtype=np.uint64)
        self.offsets = np.ascontiguousarray(layout.offsets, dtype=np.int64)
        self.loads_enabled = source is not None
        self.expert_bytes = int(expert_bytes)
        self.gpu_of = np.zeros(layers * EXPERTS, dtype=np.uint8)
        self.fd_of = np.full(layers * EXPERTS, -1, dtype=np.int32)
        self.foff = np.zeros(layers * EXPERTS, dtype=np.int64)
        self.pool: list[np.ndarray] = []
        self.pool_addr = np.zeros(max(pool_size, 1), dtype=np.uint64)
        self.loaded = np.zeros(max(pool_size, 1) * 3, dtype=np.int32)  # (layer, expert, used)
        # E-H21 段 3: 次の層の予測（[seq, layer, n, ids[128]]、GPU が書き、worker が答えた層の次の層なら先に読む）
        self.hint = torch.zeros(3 + 128, dtype=torch.int32, pin_memory=pin)
        self.hint_seq_dev = torch.zeros(1, dtype=torch.int32, device=device) if pin else None
        self.hints = 0
        self.prefetch_per_row = 4  # 予測の行ごとの上位の数（先読みの範囲。値は変えない）
        self.prefetch_rule = False  # E-H22（実験）: 先読みを読込みの規則と同じ形で選ぶ（`hint_next` の resident・threshold・cap）
        self.prefetch_scale = 1.0  # 規則の閾値に掛ける倍率（予測の確率のずれの分だけ緩める時は 1 未満）
        self.prefetch_top_k = TOP_K  # B6: 規則先読みで候補にする最大順位（1..10、既定 10＝従来。例: 2 で順位 0〜1 だけ）
        self.prefetch_max_rows = 0  # B6: 先読みを出す最大行数（0＝全行＝従来。例: 2 で投機 block の先頭 2 行だけ）
        self.loaded_n = np.zeros(1, dtype=np.int32)
        self.expert_mmap = bool(expert_mmap)
        if self.expert_mmap and source is None:
            raise BlockError("BLOCK expert_mmap needs worker loads (an expert source)")
        self.gpu_loads = bool(gpu_loads)
        if self.gpu_loads and (device.type != "cuda" or source is None or self.expert_mmap):
            raise BlockError("BLOCK gpu_loads needs CUDA, worker loads, and non-mmap pool")
        max_jobs = max_rows * TOP_K
        self._pool_tensor: Tensor | None = None
        self.gpu_job_n: Tensor | None = None
        self.gpu_job_slot: Tensor | None = None
        self.gpu_job_glob: Tensor | None = None
        self.gpu_job_tok: Tensor | None = None
        self.gpu_job_pair: Tensor | None = None
        self._gpu_stage_cap = 48
        self._vram_cache_slots = 0
        self._vram_stage_buf: Tensor | None = None
        self._gpu_stage_meta: Tensor | None = None
        self._gpu_stage_glob: Tensor | None = None
        self._gpu_stage_blk_row: Tensor | None = None
        self._gpu_stage_blk_tok: Tensor | None = None
        self._gpu_stage_blk_pair: Tensor | None = None
        self._gpu_dummy_i64: Tensor | None = None
        self.map_of = np.zeros(layers * EXPERTS, dtype=np.uint64)
        self._maps: dict[str, np.memmap[Any, Any]] = {}  # file 名 → read-only の mapping（worker を止めるまで生かす）
        self._map_key: dict[int, tuple[str, int]] = {}
        if source is not None:
            if pool_size < 1 or self.expert_bytes < 1:
                raise BlockError("BLOCK RAM handshake loads need pool_size >= 1 and expert_bytes")
            for layer in range(layers):
                for expert in range(EXPERTS):
                    record = source.record(layer, expert)
                    if int(record.size) != self.expert_bytes:
                        raise BlockError("BLOCK RAM handshake expert size differs from expert_bytes")
                    key = layer * EXPERTS + expert
                    self.fd_of[key] = source._fd(record.file)
                    self.foff[key] = int(record.offset)
            if self.expert_mmap:
                from vtrino_engine.dist.io import safe_path

                for layer in range(layers):
                    for expert in range(EXPERTS):
                        record = source.record(layer, expert)
                        mapped = self._maps.get(record.file)
                        if mapped is None:
                            mapped = np.memmap(safe_path(source._root, record.file), dtype=np.uint8, mode="r")
                            self._maps[record.file] = mapped
                        if int(record.offset) + self.expert_bytes > int(mapped.shape[0]):
                            raise BlockError(f"BLOCK routed file is too short for the table range: {record.file}")
                        key = layer * EXPERTS + expert
                        self.map_of[key] = int(mapped.ctypes.data) + int(record.offset)
                        self._map_key[key] = (record.file, int(record.offset))
            elif self.gpu_loads:
                # 16B 整列 stride の固定 pinned slab: [0..pool_size-1] は動的ロード用、[pool_size..+max_jobs-1] は RAM 段常駐用
                pool_stride = ((self.expert_bytes + 15) // 16) * 16
                total_slots = pool_size + max_jobs
                self._pool_tensor = torch.empty((total_slots, pool_stride), dtype=torch.uint8, pin_memory=True)
                pool_np = self._pool_tensor.numpy()
                self.pool = [pool_np[i, :self.expert_bytes] for i in range(pool_size)]
                base_ptr = int(self._pool_tensor.data_ptr())
                self.pool_addr = np.array([base_ptr + i * pool_stride for i in range(total_slots)], dtype=np.uint64)
                self.gpu_job_n = buf(1, torch.int32)
                self.gpu_job_slot = buf(max_jobs, torch.int32)
                self.gpu_job_glob = buf(max_jobs * 3, torch.float32)
                self.gpu_job_tok = buf(max_jobs * 16, torch.int32)
                self.gpu_job_pair = buf(max_jobs * 16, torch.int32)
                cap = self._gpu_stage_cap
                self._gpu_stage_meta = torch.zeros((1 + cap,), dtype=torch.int32, device=device)
                self._gpu_stage_glob = torch.zeros((cap, 3), dtype=torch.float32, device=device)
                self._gpu_stage_blk_row = torch.zeros((cap,), dtype=torch.int64, device=device)
                self._gpu_stage_blk_tok = torch.full((cap, 16), -1, dtype=torch.int32, device=device)
                self._gpu_stage_blk_pair = torch.full((cap * 16,), -1, dtype=torch.int64, device=device)
                self._gpu_dummy_i64 = torch.zeros((1,), dtype=torch.int64, device=device)
                # verify 中の PCIe 転送済み expert を block 末まで VRAM に保持し、commit_verify の 2 重 PCIe 転送を
                # D2D（VRAM→VRAM）へ置換する（VRAM 空きが十分な時のみ確保し、12GB/16GB での OOM を防ぐ）
                try:
                    torch.cuda.empty_cache()
                    free_b, _tot_b = torch.cuda.mem_get_info(device)
                    headroom = 1792 * 1024 * 1024
                    avail_slots = int((free_b - headroom) // self.expert_bytes) - cap
                    cache_slots = min(pool_size, 128, max(0, avail_slots))
                    if cache_slots >= 32:
                        self._vram_stage_buf = torch.empty((cache_slots + cap, self.expert_bytes), dtype=torch.uint8, device=device)
                        self._gpu_stage_glob = torch.zeros((cache_slots + cap, 3), dtype=torch.float32, device=device)
                        self._vram_cache_slots = cache_slots
                except (RuntimeError, ValueError):
                    self._vram_stage_buf = None
                    self._vram_cache_slots = 0
                # read-only mmap を張って pread のカーネルコピーを排除（Linux Page Cache 上で memcpy 3.4x 高速化＋take_loaded ゼロコピー）
                if getattr(source, "_root", None) is not None:
                    from vtrino_engine.dist.io import safe_path

                    for layer in range(layers):
                        for expert in range(EXPERTS):
                            record = source.record(layer, expert)
                            mapped = self._maps.get(record.file)
                            if mapped is None:
                                mapped = np.memmap(safe_path(source._root, record.file), dtype=np.uint8, mode="r")
                                self._maps[record.file] = mapped
                            if int(record.offset) + self.expert_bytes > int(mapped.shape[0]):
                                raise BlockError(f"BLOCK routed file is too short for the table range: {record.file}")
                            key = layer * EXPERTS + expert
                            self.map_of[key] = int(mapped.ctypes.data) + int(record.offset)
                            self._map_key[key] = (record.file, int(record.offset))
            else:
                self.pool = [np.empty(self.expert_bytes, dtype=np.uint8) for _ in range(pool_size)]
                self.pool_addr[:] = [a.ctypes.data for a in self.pool]
        ptr = (lambda a: a.ctypes.data) if source is not None else (lambda a: None)
        flags = (1 if self.expert_mmap else 0) | (2 if self.gpu_loads else 0)
        self._cfg = HandshakeConfig(self.req.data_ptr(), self.done.data_ptr(), self.ids.data_ptr(), self.xb.data_ptr(),
                                    self.resp.data_ptr(), self.ram_mask.data_ptr(), self.addr.ctypes.data,
                                    self.offsets.ctypes.data, layers, h, layout.inter, max_rows,
                                    ptr(self.gpu_of), ptr(self.fd_of), ptr(self.foff), ptr(self.pool_addr), ptr(self.loaded),
                                    ptr(self.loaded_n), self.expert_bytes, pool_size if source is not None else 0,
                                    flags, self.hint.data_ptr() if source is not None else None,
                                    self.map_of.ctypes.data if (self.expert_mmap or bool(self._maps)) else None,
                                    self.gpu_job_n.data_ptr() if self.gpu_job_n is not None else None,
                                    self.gpu_job_slot.data_ptr() if self.gpu_job_slot is not None else None,
                                    self.gpu_job_glob.data_ptr() if self.gpu_job_glob is not None else None,
                                    self.gpu_job_tok.data_ptr() if self.gpu_job_tok is not None else None,
                                    self.gpu_job_pair.data_ptr() if self.gpu_job_pair is not None else None)
        rc = self.moe.lib.vt_hs_start(self._cfg)
        if rc != 0:
            raise BlockError(f"BLOCK RAM handshake worker failed to start ({rc})")
        self.seq = 0
        self.seq_dev = torch.zeros(1, dtype=torch.int32, device=device) if pin else None
        self.err_dev = torch.zeros(1, dtype=torch.int32, device=device) if pin else None
        self.calls = 0

    def close(self) -> None:
        """worker を止める（表は以後使わない）。"""
        self.moe.lib.vt_hs_stop()

    def set_layer_addresses(self, layer: int, addresses: np.ndarray) -> None:
        """層の RAM 段の expert の host の先頭（uint64[512]、0 は計算しない）を書く。要求の前に呼ぶ。"""
        if addresses.shape != (EXPERTS,) or addresses.dtype != np.uint64:
            raise BlockError("BLOCK RAM handshake addresses must be uint64[512]")
        self.addr[layer * EXPERTS:(layer + 1) * EXPERTS] = addresses

    def set_layer_gpu(self, layer: int, gpu: np.ndarray) -> None:
        """層の GPU 段の印（uint8[512]、1 は GPU 段で worker は計算も読込みもしない）。読込みを使う時だけ意味がある。"""
        if gpu.shape != (EXPERTS,) or gpu.dtype != np.uint8:
            raise BlockError("BLOCK RAM handshake gpu marks must be uint8[512]")
        self.gpu_of[layer * EXPERTS:(layer + 1) * EXPERTS] = gpu

    def begin_block(self) -> None:
        """検証 block の始まり（worker が止まっている時だけ呼ぶ）。前の block の読込みの記録を消す。"""
        self.loaded_n[0] = 0

    def has_loaded(self) -> bool:
        """E-H41a: この block で実際に計算へ使われた worker 読込みが 1 件以上あるか（GPU 同期不要）。"""
        n = int(self.loaded_n[0])
        for i in range(n):
            if self.loaded[3 * i + 2]:
                return True
        return False

    def pinned_ptrs(self) -> dict[tuple[int, int], int]:
        """HS_FLAG_GPU_LOADS: この block で実際に使った worker 読込み key → 転送元アドレスの写像。

        VRAM ステージキャッシュに保持済み（`i < _vram_cache_slots`）の expert は VRAM ポインタを返し、
        `commit_block` の GPU 昇格を PCIe なしの D2D（VRAM→VRAM）コピーで行う。範囲外は従来どおり pinned RAM から H2D。"""
        if not self.gpu_loads or self._pool_tensor is None:
            return {}
        n = int(self.loaded_n[0])
        vram_base = int(self._vram_stage_buf.data_ptr()) if self._vram_stage_buf is not None else 0
        vram_cap = self._vram_cache_slots
        ebytes = self.expert_bytes
        out: dict[tuple[int, int], int] = {}
        for i in range(n):
            if self.loaded[3 * i + 2]:
                src = (vram_base + i * ebytes) if (vram_base and i < vram_cap) else int(self.pool_addr[i])
                out[(int(self.loaded[3 * i]), int(self.loaded[3 * i + 1]))] = src
        return out

    def take_loaded(self, spare: list[np.ndarray] | None = None) -> list[tuple[tuple[int, int], np.ndarray]]:
        """この block で worker が読んだ (層, expert) と bytes を受け取る（buffer の所有を移し、pool は新しい buffer に替える）。

        spare（使い回しの buffer の list）があればそこから補う。worker が止まっている時（block の終わり）だけ呼ぶ。
        """
        n = int(self.loaded_n[0])
        out: list[tuple[tuple[int, int], np.ndarray]] = []
        for i in range(n):
            if not self.loaded[3 * i + 2]:
                continue  # 先読みして使わなかった buffer は pool に残す（次の block で上書きして使う）
            key = (int(self.loaded[3 * i]), int(self.loaded[3 * i + 1]))
            if self.expert_mmap:
                # mmap の view を渡す（写さない。書込み不可で base を持つので、常駐の buffer の使い回しには入らない）
                name, offset = self._map_key[key[0] * EXPERTS + key[1]]
                out.append((key, self._maps[name][offset:offset + self.expert_bytes]))
                continue
            if self.gpu_loads:
                if self._maps:
                    name, offset = self._map_key[key[0] * EXPERTS + key[1]]
                    out.append((key, self._maps[name][offset:offset + self.expert_bytes]))
                    continue
                # mmap 非対応 source 向けフォールバック: 固定 pinned slab は保持し通常バッファへコピー
                dst = spare.pop() if spare else np.empty(self.expert_bytes, dtype=np.uint8)
                np.copyto(dst, self.pool[i])
                out.append((key, dst))
                continue
            out.append((key, self.pool[i]))
            fresh = spare.pop() if spare else np.empty(self.expert_bytes, dtype=np.uint8)
            self.pool[i] = fresh
            self.pool_addr[i] = fresh.ctypes.data
        self.loaded_n[0] = 0
        return out

    def _check(self, layer: int, ids: Tensor, x: Tensor) -> int:
        rows = int(x.shape[0])
        if not 0 <= layer < self.layers or not 1 <= rows <= self.max_rows:
            raise BlockError(f"BLOCK RAM handshake layer/rows out of range ({layer}, {rows})")
        if tuple(ids.shape) != (rows, TOP_K) or x.dtype != torch.bfloat16 or tuple(x.shape) != (rows, self.hidden):
            raise BlockError("BLOCK RAM handshake needs ids [rows,10] and BF16 x [rows,hidden]")
        return rows

    def publish(self, layer: int, ids: Tensor, x: Tensor) -> None:
        """要求を出す（CUDA は kernel で、host と同期しない）。"""
        rows = self._check(layer, ids, x)
        self.calls += 1
        if self.device.type == "cuda":
            assert self.seq_dev is not None
            from vtrino_engine.backends.torch_device.fused_routed_int8 import hs_cuda_ops

            ids64 = ids.to(torch.int64).contiguous()
            x16 = x.contiguous().view(torch.int16)
            ops = hs_cuda_ops(self.device)
            if ops is not None:
                stream = int(torch.cuda.current_stream(self.device).cuda_stream)
                # HS_FLAG_GPU_LOADS では CPU ワーカーが xb を一切読まないため、PCIe D2H の xb コピー（20KB/層）を省略する
                copy_h = 0 if self.gpu_loads else int(self.hidden)
                rc = int(ops[0](ids64.data_ptr(), x16.data_ptr(), self.ids.data_ptr(), self.xb.data_ptr(),
                                self.req.data_ptr(), self.seq_dev.data_ptr(), int(layer), int(rows), copy_h, stream))
                if rc != 0:
                    raise BlockError(f"BLOCK vt_hs_publish_sys_run failed (cudaError={rc})")
                return
            publish, _wait, _copy = _cuda_kernels()
            publish[(1,)](ids64, x16, self.ids, self.xb, self.req, self.seq_dev,
                          layer, rows, H=self.hidden, BLOCK=1024, num_warps=4)
            return
        self.seq += 1
        self.ids[: rows * TOP_K].copy_(ids.to(torch.int32).reshape(-1))
        self.xb[: rows * self.hidden].copy_(x.contiguous().view(torch.int16).reshape(-1))
        if self.moe.lib.vt_hs_publish(self.seq, layer, rows) != 0:
            raise BlockError("BLOCK RAM handshake worker is not running")

    def can_async_stage(self, n: int, stage_buf: Tensor | None) -> bool:
        """CUDA `gpu_loads` 経路で `n <= stage_buf.shape[0]` の単一チャンク非同期ステージが可能か。"""
        if not self.gpu_loads or self.device.type != "cuda" or stage_buf is None:
            return False
        cap = min(int(stage_buf.shape[0]), self._gpu_stage_cap)
        return 0 < n <= cap

    def stage_async(self, n: int, *, stage_buf: Tensor, stream: torch.cuda.Stream) -> None:
        """専用 CUDA stream 上で `vt_hs_wait_sys` + `hs_gpu_stage_cuda` のみを実行する（CUDA Graph fork/join 対応）。"""
        assert self.seq_dev is not None and self.err_dev is not None
        from vtrino_engine.backends.torch_device.fused_routed_int8 import hs_cuda_ops, hs_gpu_stage_cuda

        ops = hs_cuda_ops(self.device)
        if (ops is None or self._pool_tensor is None or self.gpu_job_n is None or self.gpu_job_slot is None
                or self.gpu_job_glob is None or self.gpu_job_tok is None or self.gpu_job_pair is None
                or self._gpu_stage_meta is None or self._gpu_stage_glob is None
                or self._gpu_stage_blk_row is None or self._gpu_stage_blk_tok is None
                or self._gpu_stage_blk_pair is None):
            raise BlockError("BLOCK hs gpu_loads async stage requires CUDA dp4a kernels and staging buffer")
        s_ptr = int(stream.cuda_stream)
        rc1 = int(ops[1](self.done.data_ptr(), self.seq_dev.data_ptr(), self.err_dev.data_ptr(), int(SPIN_LIMIT), s_ptr))
        if rc1 != 0:
            raise BlockError(f"BLOCK vt_hs_wait_sys_run failed (cudaError={rc1})")
        with torch.cuda.stream(stream):
            buf = self._vram_stage_buf if self._vram_stage_buf is not None else stage_buf[:n]
            vcache = self._vram_cache_slots if self._vram_stage_buf is not None else 0
            gbuf = self._gpu_stage_glob if self._vram_stage_buf is not None else self._gpu_stage_glob[:n]
            ok = hs_gpu_stage_cuda(
                self.gpu_job_n, self.gpu_job_slot, self.gpu_job_glob, self.gpu_job_tok, self.gpu_job_pair,
                self._pool_tensor, self._gpu_stage_meta[:1 + n],
                buf, gbuf,
                self._gpu_stage_blk_row[:n], self._gpu_stage_blk_tok[:n], self._gpu_stage_blk_pair[:n * 16],
                blocks=n, job_offset=0, expert_bytes=self.expert_bytes, vram_cache_slots=vcache,
            )
        if not ok:
            raise BlockError("BLOCK vt_hs_gpu_stage_sys_run is unavailable")

    def compute_staged(self, pairs: Tensor, *, x: Tensor, layout: Any, stage_buf: Tensor, pairs_fn: Any, tiling: Any) -> None:
        """`stage_async` 完了後の `stage_buf` から `dp4a` を計算し `pairs` へ加算書込みする（main stream）。"""
        from vtrino_engine.backends.torch_device.fused_routed_triton import DeviceIndex

        n = int(pairs.shape[0])
        n_tok = n // TOP_K
        assert (self._gpu_stage_glob is not None and self._gpu_stage_blk_row is not None
                and self._gpu_stage_blk_tok is not None and self._gpu_stage_blk_pair is not None
                and self._gpu_dummy_i64 is not None)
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

    def collect(self, pairs: Tensor, *, x: Tensor | None = None, layout: Any = None,
                stage_buf: Tensor | None = None, pairs_fn: Any = None, tiling: Any = None) -> None:
        """worker の応答を待ち、RAM 段・動的ロードの pair を pairs（BF16 [rows*10, hidden]）へ書く。CUDA は待ちも copy も kernel。"""
        n = int(pairs.shape[0])
        if pairs.dtype != torch.bfloat16 or pairs.shape[1] != self.hidden or n % TOP_K or n > self.max_rows * TOP_K:
            raise BlockError("BLOCK RAM handshake pairs must be BF16 [rows*10, hidden]")
        if self.device.type == "cuda":
            assert self.seq_dev is not None and self.err_dev is not None
            from vtrino_engine.backends.torch_device.fused_routed_int8 import hs_cuda_ops, hs_gpu_stage_cuda

            ops = hs_cuda_ops(self.device)
            if self.gpu_loads:
                if (ops is None or x is None or layout is None or stage_buf is None or pairs_fn is None
                        or self._pool_tensor is None or self.gpu_job_n is None or self.gpu_job_slot is None
                        or self.gpu_job_glob is None or self.gpu_job_tok is None or self.gpu_job_pair is None
                        or self._gpu_stage_meta is None or self._gpu_stage_glob is None
                        or self._gpu_stage_blk_row is None or self._gpu_stage_blk_tok is None
                        or self._gpu_stage_blk_pair is None or self._gpu_dummy_i64 is None):
                    raise BlockError("BLOCK hs gpu_loads requires CUDA dp4a kernels and staging buffer")
                from vtrino_engine.backends.torch_device.fused_routed_triton import DeviceIndex

                stream = int(torch.cuda.current_stream(self.device).cuda_stream)
                rc1 = int(ops[1](self.done.data_ptr(), self.seq_dev.data_ptr(), self.err_dev.data_ptr(), int(SPIN_LIMIT), stream))
                if rc1 != 0:
                    raise BlockError(f"BLOCK vt_hs_wait_sys_run failed (cudaError={rc1})")
                n_tok = n // TOP_K
                cap = min(int(stage_buf.shape[0]), self._gpu_stage_cap)
                for off in range(0, n, cap):
                    cnt = min(cap, n - off)
                    buf = self._vram_stage_buf if self._vram_stage_buf is not None else stage_buf[:cnt]
                    vcache = self._vram_cache_slots if self._vram_stage_buf is not None else 0
                    gbuf = self._gpu_stage_glob if self._vram_stage_buf is not None else self._gpu_stage_glob[:cnt]
                    ok = hs_gpu_stage_cuda(
                        self.gpu_job_n, self.gpu_job_slot, self.gpu_job_glob, self.gpu_job_tok, self.gpu_job_pair,
                        self._pool_tensor, self._gpu_stage_meta[:1 + cnt],
                        buf, gbuf,
                        self._gpu_stage_blk_row[:cnt], self._gpu_stage_blk_tok[:cnt], self._gpu_stage_blk_pair[:cnt * 16],
                        blocks=cnt, job_offset=off, expert_bytes=self.expert_bytes, vram_cache_slots=vcache,
                    )
                    if not ok:
                        raise BlockError("BLOCK vt_hs_gpu_stage_sys_run is unavailable")
                    idx = DeviceIndex(
                        blk_row=self._gpu_stage_blk_row[:cnt],
                        blk_tok=self._gpu_stage_blk_tok[:cnt],
                        blk_pair=self._gpu_stage_blk_pair[:cnt * 16],
                        slot_index=self._gpu_dummy_i64,
                        pair_tok=self._gpu_dummy_i64,
                        pair_row=self._gpu_dummy_i64,
                    )
                    pairs_fn(x, None, layout, buf, gbuf, idx, tiling, out=pairs, shape=(cnt, n_tok))
                return
            if ops is not None:
                stream = int(torch.cuda.current_stream(self.device).cuda_stream)
                rc1 = int(ops[1](self.done.data_ptr(), self.seq_dev.data_ptr(), self.err_dev.data_ptr(), int(SPIN_LIMIT), stream))
                rc2 = int(ops[2](self.resp.data_ptr(), self.ram_mask.data_ptr(), pairs.view(torch.int16).data_ptr(), int(n), int(self.hidden), stream))
                if rc1 != 0 or rc2 != 0:
                    raise BlockError(f"BLOCK vt_hs_wait/copy_sys_run failed (cudaError={rc1},{rc2})")
                return
            _publish, wait, copy = _cuda_kernels()
            wait[(1,)](self.done, self.seq_dev, self.err_dev, LIMIT=SPIN_LIMIT, num_warps=1)
            copy[(n,)](self.resp, self.ram_mask, pairs.view(torch.int16), H=self.hidden, BLOCK=1024, num_warps=4)
            return
        got = int(self.moe.lib.vt_hs_wait(self.seq, WAIT_TIMEOUT_US))
        if got != self.seq:
            raise BlockError(f"BLOCK RAM handshake worker failed or timed out (done={got}, seq={self.seq})")
        mask = self.ram_mask[:n].to(torch.bool)
        rows = self.resp[: n * self.hidden].reshape(n, self.hidden).view(torch.bfloat16)
        pairs[mask] = rows[mask].to(pairs.device)

    def stats(self) -> dict[str, float]:
        """worker の時間の内訳（観測だけ）: 要求の数・処理・読み・計算の合計秒・読んだ expert の数。"""
        out = np.zeros(12, dtype=np.int64)
        self.moe.lib.vt_hs_stats(out.ctypes.data)
        # E-H22: pairs_cpu・pairs_gpu は畳んだ後の (token, expert) の数（CPU 段で計算した分と、GPU 段にあって計算しなかった分）。
        # experts_cpu は CPU 段で 1 回ずつ読んだ expert の延べ数、prefetch_used は先読みのうち計算に使った数、
        # late_experts は要求の時点で読みが終わっておらず待った expert の延べ数
        return {"requests": float(out[0]), "total_s": out[1] / 1e9, "read_s": out[2] / 1e9, "compute_s": out[3] / 1e9,
                "reads": float(out[4]), "prefetch_s": out[5] / 1e9, "prefetched": float(out[6]), "hints": float(self.hints),
                "pairs_cpu": float(out[7]), "pairs_gpu": float(out[8]), "experts_cpu": float(out[9]),
                "prefetch_used": float(out[10]), "late_experts": float(out[11])}

    def _select_hint_ids(self, layer: int, logits: Tensor, per_row: int | None, *, resident: Tensor | None,
                         threshold: float, cap: int, encode_layer: bool) -> Tensor:
        """1 層分の先読み候補 ID（1D int64、非候補は -1）を選ぶ。`encode_layer=True` は `(layer << 9) | e` 形式。"""
        logits_in = logits[: self.prefetch_max_rows] if self.prefetch_max_rows > 0 else logits
        if self.prefetch_rule and resident is not None and cap > 0:
            x = logits_in.float()
            lanes = torch.topk(x, k=self.prefetch_top_k, dim=-1).indices
            probs = torch.softmax(x, dim=-1).gather(1, lanes)
            cand = (~resident[lanes]) & (probs >= threshold * self.prefetch_scale)
            take = cand & (torch.cumsum(cand.to(torch.int64), dim=1) <= cap)
            vals = lanes + (layer << 9) if encode_layer else lanes
            return torch.where(take, vals, torch.full_like(vals, -1)).reshape(-1)
        k = self.prefetch_per_row if per_row is None else per_row
        lanes = torch.topk(logits_in.float(), k=k, dim=-1).indices.reshape(-1)
        return (lanes + (layer << 9)) if encode_layer else lanes

    def hint_next(self, layer: int, logits: Tensor, per_row: int | None = None, *, resident: Tensor | None = None,
                  threshold: float = 0.0, cap: int = 0,
                  extra: list[tuple[int, Tensor, Tensor | None, float]] | None = None) -> None:
        """E-H21 段 3 / E-H35a: 次の層 layer（および任意の extra=(layer2, logits2, resident2, thr2)）の先読み候補を 1 回の
        原子的な hint 書込みで worker へ渡す。CUDA は kernel で書き host と同期しない。
        """
        if not self.loads_enabled or not 0 <= layer < self.layers:
            return
        if not 1 <= self.prefetch_top_k <= TOP_K:
            raise BlockError(f"BLOCK prefetch_top_k must be within [1, {TOP_K}] (got {self.prefetch_top_k})")
        if self.prefetch_max_rows < 0:
            raise BlockError(f"BLOCK prefetch_max_rows must be >= 0 (got {self.prefetch_max_rows})")
        if self.prefetch_scale <= 0.0:
            raise BlockError(f"BLOCK prefetch_scale must be > 0 (got {self.prefetch_scale})")
        # E-H35g: CUDA + prefetch_rule 有効時は L+1 / L+2 候補抽出＋hint 書込みを単一 warp 並列カーネルで完結
        if (self.device.type == "cuda" and self.prefetch_rule and resident is not None and cap > 0
                and self.hint_seq_dev is not None and (extra is None or len(extra) <= 1)):
            from vtrino_engine.backends.torch_device.fused_routed_int8 import hs_hint_select_cuda

            lg1 = logits[: self.prefetch_max_rows] if self.prefetch_max_rows > 0 else logits
            lg2, r2, l2, t2 = None, None, 0, 0.0
            ok_extra = True
            if extra:
                l2_i, lg2_i, r2_i, t2_i = extra[0]
                if 0 <= l2_i < self.layers:
                    if r2_i is None:
                        ok_extra = False
                    else:
                        lg2 = lg2_i[: self.prefetch_max_rows] if self.prefetch_max_rows > 0 else lg2_i
                        r2, l2, t2 = r2_i, int(l2_i), float(t2_i) * self.prefetch_scale
            if ok_extra and hs_hint_select_cuda(
                lg1, resident, self.hint, self.hint_seq_dev,
                layer1=int(layer), thr1=float(threshold) * self.prefetch_scale,
                top_k=int(self.prefetch_top_k), cap=int(cap),
                logits2=lg2, res2=r2, layer2=l2, thr2=t2,
            ):
                self.hints += 1
                return
        parts = [self._select_hint_ids(layer, logits, per_row, resident=resident, threshold=threshold, cap=cap, encode_layer=False)]
        if extra:
            for l2, lg2, res2, thr2 in extra:
                if 0 <= l2 < self.layers:
                    parts.append(self._select_hint_ids(l2, lg2, per_row, resident=res2, threshold=thr2, cap=cap, encode_layer=True))
        top = (parts[0] if len(parts) == 1 else torch.cat(parts))[:128]  # −1 は worker が読み飛ばす
        self.hints += 1
        if self.device.type == "cuda":
            assert self.hint_seq_dev is not None
            from vtrino_engine.backends.torch_device.fused_routed_int8 import hs_cuda_ops

            top64 = top.to(torch.int64).contiguous()
            ops = hs_cuda_ops(self.device)
            if ops is not None:
                stream = int(torch.cuda.current_stream(self.device).cuda_stream)
                rc = int(ops[3](top64.data_ptr(), self.hint.data_ptr(), self.hint_seq_dev.data_ptr(), int(layer), int(top64.numel()), stream))
                if rc != 0:
                    raise BlockError(f"BLOCK vt_hs_hint_sys_run failed (cudaError={rc})")
                return
            _cuda_hint_kernel()[(1,)](top64, self.hint, self.hint_seq_dev, layer, int(top64.numel()),
                                      num_warps=1)
            return
        n = int(top.numel())
        self.hint[3:3 + n].copy_(top.to(torch.int32))
        self.hint[1] = layer
        self.hint[2] = n
        self.hint[0] = int(self.hint[0]) + 1

    def error_flag(self) -> Tensor | None:
        """CUDA の待ちの失敗の印（int32[1]、0 以外が失敗）。forward 末の有限検査と一緒に読む（`FiniteGuard.check_flags`）。"""
        return self.err_dev


__all__ = ["RamHandshake"]
