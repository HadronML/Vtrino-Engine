"""動的 cache の device slot（E-A2）と、2 段 cache の GPU 段（E-H8・E-H10）。

- 読込みは `DeviceSlotMirror.issue` で発行する。host の bytes は既存の `StagingRing`（常駐 pinned 行）を経由し、
  lane の stream で device の row へ copy する。発行は `route_layer` の中で、`DynamicResident.admit_many` の直後に行う。
- 完了は `await_all` で待つ。`DynamicRouting` は sync では発行直後に、overlap では routed 計算の直前に待つ。
- 未完了の row は `read` で読めない（BLOCK）。読めるのは完了を待った後だけ（内容が化ける前の読みを防ぐ）。
- 再利用: row を空けて別の expert を入れる時は、その row を最後に読んだ計算の event（guard）の後に copy する。
  guard は `mark_guard`（計算 stream の現在位置）で記録し、次の発行が `after` として渡す。
- 置き場の hook は `DynamicResident` の `place`・`vacate` を使う（既存の口）。

段の決め方は 2 通り（どちらも動的 cache の状態機械＝LRU・対応表・追い出しは変えない。routing は配置に依らない）:
- 従来（segment なし）: 物理 slot の番号で決める（`DynamicResident.tier_of`、先頭 gpu_slots 個が GPU 段）。row = slot。
- 2 段 cache（segment あり、E-H10）: `GpuSegment`（turn の始まりに D1 上位を選び、turn 内は固定）の (層, expert) の集合で決める。
  device の row は GPU 段の容量だけ確保し（VRAM は GPU 段だけ）、GPU 段の expert を置いた時に空き row を割り当てる。
  release_host のとき、発行した GPU 段の expert の host の bytes は手放す（`OnDevice` の印。RAM は RAM 段だけを持つ）。
  turn の始まりの選び直しは `retier`（外れた expert は device から host へ読み戻し、入った常駐の expert は発行する）。

CPU の代用（`CpuLane`）と偽 lane（テスト）は同じ規則で動く。
"""

from __future__ import annotations

import heapq
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from vtrino_engine.backends.cuda.staging import Stage, open_stage
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.dynamic import DynamicResident, Key
from vtrino_engine.routed.gpu_segment import GpuSegment

# VRAM に載るのは device の row（expert bytes × row 数）だけ。staging の行は pinned RAM に載る（別計上）。


class OnDevice:
    """GPU 段の expert の host 側の印（bytes は device の row にだけある）。CPU 経路は読まない（BLOCK）。"""

    __slots__ = ("row",)

    def __init__(self, row: int) -> None:
        """row は device の row の番号（観測用）。"""
        self.row = row

    def __repr__(self) -> str:
        return f"OnDevice(row={self.row})"


def vram_need_bytes(capacity: int, expert_bytes: int) -> int:
    """device slot が VRAM に要る bytes（容量 × 1 expert）。staging の行は pinned RAM で別計上する。"""
    if type(capacity) is not int or capacity <= 0 or type(expert_bytes) is not int or expert_bytes <= 0:
        raise BlockError("BLOCK capacity and expert_bytes must be positive integers")
    return capacity * expert_bytes


def resolve_device_slots(*, cuda: bool, explicit: bool | None) -> bool:
    """device slot を使うか。既定は CUDA の時だけ on（CPU の代用は off）。明示の指定は既定に優先する。

    型が bool でない指定は BLOCK する（黙って既定へ戻さない）。
    """
    if explicit is None:
        return cuda
    if type(explicit) is not bool:
        raise BlockError("BLOCK device_slots must be a bool or None")
    return explicit


def open_device_slots(device: torch.device, resident: DynamicResident, *, rows: int | None = None) -> Stage:
    """device の row（rows × expert bytes）と常駐 staging を確保する。VRAM が足りなければ確保より前に BLOCK する。

    rows は既定で GPU 段の slot 数（`resident.gpu_slots`。未指定の cache は物理 slot の全部＝従来の構成）。2 段 cache
    （E-H10）は GPU 段の容量を渡す。0 の段も row 1 個は確保する（staging の lane が要る。値は使わない）。
    CUDA の空きは `torch.cuda.mem_get_info` で見る（CPU の代用は検査しない）。
    """
    count = resident.gpu_slots if rows is None else rows
    if type(count) is not int or count < 0:
        raise BlockError("BLOCK device rows must be a non-negative integer")
    count = max(1, count)
    need = vram_need_bytes(count, resident.expert_bytes)
    if device.type == "cuda" and torch.cuda.is_available():
        free, _total = torch.cuda.mem_get_info(device.index or 0)
        if need > int(free):
            raise BlockError(f"BLOCK VRAM is short for the device slots: need {need} bytes, free {int(free)} bytes")
    return open_stage(device, slots=count, payload_bytes=resident.expert_bytes)


class DeviceSlotMirror:
    """動的 cache の slot と device の row の対応。発行・完了待ち・読み（完了後だけ）・段の選び直しを持つ。

    `DynamicResident` の place・vacate の hook に繋ぐ。hook は空の cache に付けた時だけ正しい（読込み後に付けると漏れる）。
    """

    def __init__(self, resident: DynamicResident, stage: Stage, *, segment: GpuSegment | None = None,
                 release_host: bool = False) -> None:
        """置き場と staging を受ける。cache に読込みが既にあれば BLOCK（hook は空の cache に付ける）。

        segment を与えると 2 段 cache（段は GpuSegment の集合、row は空きから割り当てる）。release_host は段の構成だけ。
        """
        if resident.loads != 0 or resident.snapshot():
            raise BlockError("BLOCK device slot mirror must be attached before the first load")
        rows = int(stage.buffer.shape[0])
        if segment is None:
            if release_host:
                raise BlockError("BLOCK release_host is for the GPU segment (two-tier cache) only")
            if rows < resident.gpu_slots:
                raise BlockError("BLOCK staging rows are fewer than the GPU-tier slots")
        elif rows < max(1, segment.capacity):
            raise BlockError(f"BLOCK staging rows ({rows}) are fewer than the GPU segment capacity ({segment.capacity})")
        if stage.buffer.shape[1] != resident.expert_bytes:
            raise BlockError("BLOCK staging payload bytes do not match the expert bytes")
        self.resident = resident
        self.stage = stage
        self.segment = segment
        self.release_host = release_host
        self.buffer: torch.Tensor = stage.buffer
        self._buf_base_ptr = int(self.buffer.data_ptr())
        self._buf_row_stride = int(self.buffer.stride(0)) * self.buffer.element_size()
        self._expert_bytes = int(resident.expert_bytes)
        self._direct_ptr_fn: Callable[[int, int], int] | None = None  # Direct-UVA: `/dev/shm` pinned UVA アドレス直接参照（pool_loader/retier 高速化）
        self.rows = rows
        self._row_of: dict[int, int] = {}  # GPU 段の slot → device の row
        self._key_of: dict[int, Key] = {}  # 置いた slot → (層, expert)
        self._evicted_gpu_keys: set[Key] = set()  # GPU 段から追い出された非常駐 key（gpu_slots > budget 時の空き再利用用）
        self._adopt_promote_keys: set[Key] | None = None  # commit_block 中の即時 GPU 昇格対象（採用 token 分のみ）
        self._adopt_pinned_ptrs: dict[Key, int] | None = None  # HS_FLAG_GPU_LOADS の固定 pinned pool アドレス（ゼロコピー H2D DMA 用）
        self._free_rows: list[int] = list(range(rows)) if segment is not None else []
        self._pending: dict[int, Any] = {}  # row → 完了 event（未完了の発行）
        self._issued: set[int] = set()  # 発行済みの row（未発行の row の読みを BLOCK するため）
        self._guards: dict[int, Any] = {}  # row → 直前の計算の完了 event（次の copy の guard）
        # E-H12: device の計画（slot 番号を host が知らない）で読んだ計算の後の印。全 row の guard を兼ねる（最新の計算の位置）。
        self._global_guard: Any = None
        self.issued = 0
        self.issued_async = 0
        self.promoted = 0  # 選び直しで GPU 段へ入れた件数（累計）
        self.demoted = 0  # 選び直しで RAM 段へ戻した件数（累計、device から host へ読み戻した bytes）
        # E-H13 (2): 2 段 cache の slot → row の device の表（GPU 段の外は −1）。層の routing の graph が計画の行を引く
        # （`device_plan.tier_rows`）ので、アドレスは固定（作り直さない）。更新は計算と同じ stream に積む（host 同期なし）。
        self.row_table: torch.Tensor | None = None
        self._row_table_host: torch.Tensor | None = None
        self._row_table_np: np.ndarray | None = None
        self._row_table_ev: Any = None
        self._row_table_inflight = False
        if segment is not None:
            self.row_table = torch.full((resident.physical_slots,), -1, dtype=torch.int64, device=stage.buffer.device)
            use_pin = stage.buffer.device.type == "cuda"
            self._row_table_host = torch.full((resident.physical_slots,), -1, dtype=torch.int64, pin_memory=use_pin)
            self._row_table_np = self._row_table_host.numpy()
            if use_pin:
                self._row_table_ev = torch.cuda.Event()  # type: ignore[no-untyped-call]
        self._table_batch = False  # retier / pool_loader / commit_block の最中は 1 件ずつ書かず、最後に一括で書く
        self._table_dirty = False
        self._batch_h2d_rows: list[int] = []
        self._batch_copy_pairs: list[tuple[int, int]] = []
        self._batch_copy_pin: tuple[torch.Tensor, torch.Tensor] | None = None
        self._batch_copy_dev: tuple[torch.Tensor, torch.Tensor] | None = None
        self._batch_copy_ev: Any = None
        self._batch_copy_inflight = False
        self._last_wait_guard: Any = None
        self._bulk_queue: list[tuple[int, np.ndarray, Any]] | None = None  # pool_loader の並列 memcpy+DMA 一括キュー
        # E-H24 A: 非同期の入替え（`retier(uva=...)`）の完了 event と、copy が読み終わるまで生かす host の buffer
        self._retier_wait: tuple[Any, list[np.ndarray]] | None = None
        resident._place = self._place  # 既存の口（DynamicResident の hook）
        resident._vacate = self._vacate
        resident._settle = self.settle  # 入替えの終わりに、置き場の copy を host で完了させる
        resident._batch_table = self.set_table_batch  # pool_loader の一括更新で row_table への単発 H2D を抑止する

    @property
    def has_pending(self) -> bool:
        """未完了の発行があるか。"""
        return bool(self._pending)

    def rows_in_use(self) -> int:
        """GPU 段の expert が使っている row の数。"""
        return len(self._row_of)

    def is_gpu(self, slot: int) -> bool:
        """slot が GPU 段か（device の row を持つか）。"""
        return slot in self._row_of

    def gpu_slots_host(self) -> np.ndarray:
        """GPU 段の slot の番号（host の int64 の配列。順は不定）。"""
        return np.fromiter(self._row_of.keys(), dtype=np.int64, count=len(self._row_of))

    def on_gpu_mask(self, size: int) -> np.ndarray:
        """物理 slot が GPU 段にあるかの bool マスク（`row_table` の host 控えから O(1) 生成）。"""
        if self._row_table_np is not None and len(self._row_table_np) >= size:
            return np.asarray(self._row_table_np[:size] >= 0, dtype=np.bool_)
        mask = np.zeros(size, dtype=np.bool_)
        rows_gpu = self.gpu_slots_host()
        if len(rows_gpu):
            mask[rows_gpu] = True
        return mask

    def _tier(self, slot: int, key: Key) -> str:
        """置く時の段（segment があれば (層, expert) の集合、無ければ slot の番号）。"""
        if self.segment is not None:
            return self.segment.tier_of(key)
        return self.resident.tier_of(slot)

    def _take_row(self, slot: int) -> int:
        """GPU 段の slot に row を割り当てる（従来は row = slot、2 段 cache は空きの最小）。空きが無ければ BLOCK。"""
        if self.segment is None:
            return slot
        if not self._free_rows:
            raise BlockError("BLOCK the GPU segment has no free device row (more GPU-tier experts than its capacity)")
        return heapq.heappop(self._free_rows)

    def _flush_bulk(self) -> None:
        """一括キューに溜めた H2D 転送を並列 memcpy＋二重バッファ DMA でまとめて発行する。"""
        q = self._bulk_queue
        self._bulk_queue = None
        if not q:
            return
        submit_bulk = getattr(self.stage.ring, "submit_bulk", None)
        if callable(submit_bulk):
            for row, event in submit_bulk(q):
                self._pending[row] = event
        else:
            for row, payload, after in q:
                self._pending[row] = self.stage.ring.submit(row, payload, after=after)

    def _flush_batch_h2d(self) -> None:
        if not self._batch_h2d_rows:
            return
        stream = getattr(self.stage.lane, "stream")  # noqa: B009
        pairs = self._batch_copy_pairs
        if pairs:
            n_p = len(pairs)
            used_kernel = False
            if 2 <= n_p <= 256 and self.buffer.device.type == "cuda":
                from vtrino_engine.backends.torch_device.fused_routed_int8 import batch_copy_ptrs_cuda

                if self._batch_copy_inflight and self._batch_copy_ev is not None:
                    self._batch_copy_ev.synchronize()
                    self._batch_copy_inflight = False
                if self._batch_copy_pin is None or int(self._batch_copy_pin[0].shape[0]) < n_p:
                    cap = max(n_p, 256)
                    self._batch_copy_pin = (
                        torch.empty((cap,), dtype=torch.int64, pin_memory=True),
                        torch.empty((cap,), dtype=torch.int64, pin_memory=True),
                    )
                    self._batch_copy_dev = (
                        torch.empty((cap,), dtype=torch.int64, device=self.buffer.device),
                        torch.empty((cap,), dtype=torch.int64, device=self.buffer.device),
                    )
                assert self._batch_copy_dev is not None
                p_dst, p_src = self._batch_copy_pin
                d_dst, d_src = self._batch_copy_dev
                p_dst_np = p_dst[:n_p].numpy()
                p_src_np = p_src[:n_p].numpy()
                for idx_p, (dp, sp) in enumerate(pairs):
                    p_dst_np[idx_p] = dp
                    p_src_np[idx_p] = sp
                with torch.cuda.stream(stream):
                    d_dst[:n_p].copy_(p_dst[:n_p], non_blocking=True)
                    d_src[:n_p].copy_(p_src[:n_p], non_blocking=True)
                if batch_copy_ptrs_cuda(d_dst, d_src, n_p, self._expert_bytes, int(stream.cuda_stream), self.buffer.device):
                    if self._batch_copy_ev is None:
                        self._batch_copy_ev = torch.cuda.Event()  # type: ignore[no-untyped-call]
                    self._batch_copy_ev.record(stream)
                    self._batch_copy_inflight = True
                    used_kernel = True
            if not used_kernel:
                from vtrino_engine.backends.torch_device.fused_routed_int8 import h2d_copy_async_cuda

                s_ptr = int(stream.cuda_stream)
                for dp, sp in pairs:
                    h2d_copy_async_cuda(dp, sp, self._expert_bytes, s_ptr, self.buffer.device)
            pairs.clear()
        ev = torch.cuda.Event()  # type: ignore[no-untyped-call]
        ev.record(stream)
        for r in self._batch_h2d_rows:
            self._pending[r] = ev
        self._batch_h2d_rows.clear()

    def set_table_batch(self, active: bool, *, bulk_copy: bool = True) -> None:
        """大量入替え中の `row_table` 単発更新と H2D 転送をまとめ、終了時に一括反映する。"""
        if active:
            self._table_batch = True
            if bulk_copy and getattr(self.stage.lane, "is_async", False) and hasattr(self.stage.ring, "submit_bulk"):
                self._bulk_queue = []
            return
        self._flush_bulk()
        self._flush_batch_h2d()
        self._table_batch = False
        if self._table_dirty:
            self._table_dirty = False
            self._write_table()

    def _sync_row_table_host(self) -> None:
        if self._row_table_inflight and self._row_table_ev is not None:
            self._row_table_ev.synchronize()
            self._row_table_inflight = False

    def _set_row(self, slot: int, row: int | None) -> None:
        """slot の row を host の対応（`_row_of`）と device の表（2 段 cache）の両方へ書く。None は外す。"""
        if row is None:
            self._row_of.pop(slot, None)
        else:
            self._row_of[slot] = row
        if self._row_table_np is not None:
            self._sync_row_table_host()
            self._row_table_np[slot] = -1 if row is None else row
        if self.row_table is not None:
            if self._table_batch:
                self._table_dirty = True
            else:
                self.row_table[slot] = -1 if row is None else row

    def _write_table(self) -> None:
        """device の row の表を常駐 pinned host 控えから 1 回の非同期 H2D で書く。"""
        if self.row_table is None:
            return
        if self._row_table_host is not None:
            self.row_table.copy_(self._row_table_host, non_blocking=True)
            if self._row_table_ev is not None:
                self._row_table_ev.record()
                self._row_table_inflight = True
            return
        table = torch.full((int(self.row_table.shape[0]),), -1, dtype=torch.int64)
        if self._row_of:
            slots = torch.tensor(list(self._row_of.keys()), dtype=torch.int64)
            table[slots] = torch.tensor(list(self._row_of.values()), dtype=torch.int64)
        self.row_table.copy_(table)

    def _release_row(self, slot: int) -> int | None:
        """slot の row を外す（未完了の copy は待つ）。row を空きへ戻す。row が無ければ None。"""
        row = self._row_of.get(slot)
        if row is None:
            return None
        if self._batch_h2d_rows:
            self._flush_batch_h2d()
        self._set_row(slot, None)
        event = self._pending.pop(row, None)
        if event is not None:
            self.stage.lane.wait(event)
        self._issued.discard(row)
        if self.segment is not None:
            heapq.heappush(self._free_rows, row)
        return row

    def _payload(self, slot: int) -> np.ndarray:
        """slot へ送る bytes（置き場に入った値＝配布の bytes）。値が無い・host に無いなら BLOCK（黙って 0 を送らない）。

        `place` の時点では対応表（_lru）に未登録だが、値（_values）は既に書かれている（DynamicResident._load の順序）。
        """
        value = self.resident._values[slot]
        if value is None or isinstance(value, OnDevice):
            raise BlockError(f"BLOCK device slot payload missing on the host for slot {slot}")
        return np.ascontiguousarray(np.asarray(value, dtype=np.uint8).reshape(-1))

    def issue(self, key: Key, slot: int) -> None:
        """key の bytes を staging の行へ詰め、lane で slot の row へ copy を発行する（完了は await_all で待つ）。

        `place` hook から呼ばれる（slot は置き場が決めた番号。対応表への登録はその後）。row の guard（直前の計算の完了）は
        発行時に渡す。release_host なら発行の後に host の bytes を手放す（staging の行へ写し終えているので copy は化けない）。
        """
        row = self._row_of[slot]
        after = self._global_guard if self._global_guard is not None else self._guards.get(row)
        src_ptr = self._adopt_pinned_ptrs.get(key) if self._adopt_pinned_ptrs is not None else None
        if src_ptr is None and self._direct_ptr_fn is not None:
            src_ptr = self._direct_ptr_fn(key[0], key[1])
        event: Any = None
        if src_ptr is not None and getattr(self.stage.lane, "is_async", False):
            stream = getattr(self.stage.lane, "stream")  # noqa: B009
            if after is not None and after is not self._last_wait_guard:
                stream.wait_event(after)
                self._last_wait_guard = after
            dst_ptr = self._buf_base_ptr + row * self._buf_row_stride
            if self._table_batch and self.buffer.device.type == "cuda":
                self._batch_copy_pairs.append((dst_ptr, src_ptr))
                self._batch_h2d_rows.append(row)
                self._issued.add(row)
                self.issued += 1
                self.issued_async += 1
                if self.release_host:
                    self.resident._values[slot] = OnDevice(row)
                return
            from vtrino_engine.backends.torch_device.fused_routed_int8 import h2d_copy_async_cuda

            if h2d_copy_async_cuda(dst_ptr, src_ptr, self._expert_bytes, int(stream.cuda_stream), self.buffer.device):
                ev = torch.cuda.Event()  # type: ignore[no-untyped-call]
                ev.record(stream)
                event = ev
        if event is None:
            if self._bulk_queue is not None:
                self._bulk_queue.append((row, self._payload(slot), after))
                self._issued.add(row)
                self.issued += 1
                self.issued_async += 1
                if self.release_host:
                    self.resident._values[slot] = OnDevice(row)
                return
            event = self.stage.ring.submit(row, self._payload(slot), after=after)
        self._pending[row] = event
        self._issued.add(row)
        self.issued += 1
        if getattr(self.stage.lane, "is_async", False):
            self.issued_async += 1
        if self.release_host:
            self.resident._values[slot] = OnDevice(row)

    def _pick_dead_gpu_key(self, target_layer: int) -> Key | None:
        """Pick an evicted (dead) key from `segment` that can be replaced by a key in `target_layer`.

        When `segment.min_per_layer > 0` (e.g. 10 for `--gpu-standin`), never steal a GPU slot from
        another layer whose count is at or below `min_per_layer` (preventing `s_gpu_cnt < 10` mid-turn).
        """
        seg = self.segment
        assert seg is not None
        seg_keys = seg._keys_set
        lru_map = self.resident._lru
        res_map = self.resident._reserve
        floor_k = seg.min_per_layer
        counts = seg._layer_counts

        def _is_dead(k: Key) -> bool:
            return k in seg_keys and k not in lru_map and k not in res_map

        def _can_take(k: Key) -> bool:
            return floor_k <= 0 or k[0] == target_layer or counts[k[0]] > floor_k

        # Prune stale entries and prefer same-layer dead keys first.
        same_layer: Key | None = None
        other_layer: Key | None = None
        stale: list[Key] = []
        for cand in self._evicted_gpu_keys:
            if not _is_dead(cand):
                stale.append(cand)
                continue
            if cand[0] == target_layer:
                same_layer = cand
                break
            if other_layer is None and _can_take(cand):
                other_layer = cand
        for s in stale:
            self._evicted_gpu_keys.discard(s)
        chosen = same_layer if same_layer is not None else other_layer
        if chosen is not None:
            self._evicted_gpu_keys.discard(chosen)
            return chosen
        for cand in seg_keys:
            if _is_dead(cand) and _can_take(cand):
                self._evicted_gpu_keys.discard(cand)
                return cand
        return None

    def _refill_under_floor_layers(self) -> int:
        """Refill any layer whose live GPU rows dropped below `segment.min_per_layer` from its own RAM-tier LRU experts."""
        seg = self.segment
        if seg is None or not seg.in_turn or seg.min_per_layer <= 0 or not self._free_rows:
            return 0
        seg_keys = seg._keys_set
        lru_map = self.resident._lru
        res_map = self.resident._reserve
        # Find dead keys still in `seg_keys` (each represents a freed GPU row owned by that layer).
        dead_by_layer: dict[int, list[Key]] = {}
        for k in list(self._evicted_gpu_keys):
            if k in seg_keys and k not in lru_map and k not in res_map:
                dead_by_layer.setdefault(k[0], []).append(k)
            else:
                self._evicted_gpu_keys.discard(k)
        if not dead_by_layer:
            return 0
        # Walk LRU from most-recently-used to oldest to pick live RAM-tier replacements in the same layer.
        need_layers = {layer for layer, dlist in dead_by_layer.items() if dlist}
        ram_cands: dict[int, list[tuple[Key, int]]] = {layer: [] for layer in need_layers}
        remaining_need = sum(len(dead_by_layer[l]) for l in need_layers)
        for key, slot in reversed(lru_map.items()):
            layer = key[0]
            if (
                layer in need_layers
                and slot not in self._row_of
                and key not in seg_keys
                and len(ram_cands[layer]) < len(dead_by_layer[layer])
            ):
                ram_cands[layer].append((key, slot))
                remaining_need -= 1
                if remaining_need <= 0:
                    break
        promoted = 0
        for layer, dlist in dead_by_layer.items():
            for dead_key, (live_key, slot) in zip(dlist, ram_cands[layer], strict=False):
                if not self._free_rows:
                    return promoted
                self._evicted_gpu_keys.discard(dead_key)
                seg.adjust(frozenset((live_key,)), frozenset((dead_key,)))
                self._set_row(slot, self._take_row(slot))
                self.issue(live_key, slot)
                promoted += 1
        return promoted

    def _place(self, slot: int, layer: int, expert: int) -> None:
        """置き場が expert を slot に入れた時の hook（発行のみ。完了は await_all）。RAM 段は発行しない（host の bytes を CPU が読む）。"""
        key = (layer, expert)
        self._key_of[slot] = key
        self._evicted_gpu_keys.discard(key)
        if self._tier(slot, key) != "gpu":
            # GPU 段に空き row がある時（常駐予算 > GPU 段容量で LRU 追い出しが起きた時、または
            # gpu_slots >= budget で空きがある時）は、turn 中に採用された新規常駐 expert を
            # 空き GPU row へ即時昇格させ、GPU スロットの空洞化と RAM 滞留を防ぐ
            # （不採用 token 分は直後に LRU 先頭から追い出されるため PCIe 転送を省略する）
            seg = self.segment
            want_promote = (
                (self._adopt_promote_keys is not None and key in self._adopt_promote_keys)
                or (self._adopt_promote_keys is None and seg is not None and seg.capacity >= self.resident.capacity)
            )
            if want_promote and seg is not None and seg.in_turn and self._free_rows:
                seg_keys = seg._keys_set
                if len(seg_keys) < seg.capacity:
                    seg.adjust(frozenset((key,)), frozenset())
                else:
                    dead = self._pick_dead_gpu_key(layer)
                    if dead is not None:
                        seg.adjust(frozenset((key,)), frozenset((dead,)))
        if self._tier(slot, key) != "gpu":
            return
        self._set_row(slot, self._take_row(slot))
        self.issue(key, slot)

    def _vacate(self, slot: int, layer: int, expert: int) -> None:
        """追い出しの hook。未完了の copy が残る row は先に完了を待ち、row を空きへ戻す。RAM 段の slot は何もしない。"""
        self._key_of.pop(slot, None)
        if self._release_row(slot) is not None and self.segment is not None:
            self._evicted_gpu_keys.add((layer, expert))

    def promote_free_rows(self, keys: list[Key], *, pinned_ptrs: dict[Key, int] | None = None) -> int:
        """commit_host_block の追い出しで空いた GPU row へ、RAM 段に仮置きされた新規常駐 key を即時非同期昇格する。

        reserve_keys 時点では旧 LRU の追い出し前で `_free_rows` が不足する（1 block で >50 expert 読込時）ため、
        commit 完了直後に空き row を埋め切ることで RAM 段滞留（単一スレッド memcpy + 再 UVA 転送）を 0 に保つ。
        """
        seg = self.segment
        if seg is None or not seg.in_turn or not self._free_rows or (not keys and seg.min_per_layer <= 0):
            return 0
        seg_keys = seg._keys_set
        lru_map = self.resident._lru
        prev_ptrs = self._adopt_pinned_ptrs
        if pinned_ptrs:
            self._adopt_pinned_ptrs = pinned_ptrs
        promoted = 0
        was_batch = self._table_batch
        if not was_batch:
            self.set_table_batch(True, bulk_copy=False)
        try:
            for key in keys:
                if not self._free_rows:
                    break
                slot = lru_map.get(key)
                if slot is None or slot in self._row_of:
                    continue
                if key not in seg_keys:
                    if len(seg_keys) < seg.capacity:
                        seg.adjust(frozenset((key,)), frozenset())
                    else:
                        dead = self._pick_dead_gpu_key(key[0])
                        if dead is None:
                            continue
                        seg.adjust(frozenset((key,)), frozenset((dead,)))
                self._set_row(slot, self._take_row(slot))
                self.issue(key, slot)
                promoted += 1
            if self._free_rows and seg.min_per_layer > 0:
                promoted += self._refill_under_floor_layers()
        finally:
            if not was_batch:
                self.set_table_batch(False)
            self._adopt_pinned_ptrs = prev_ptrs
        return promoted

    def mark_guard(self, slot: int) -> None:
        """slot の row を計算（読む側）の stream で読んだ後の印。次にこの row へ copy する時の guard にする。"""
        row = self._row_of.get(slot)
        if row is None:
            raise BlockError(f"BLOCK slot {slot} has no device row (RAM tier)")
        mark = self.stage.lane.mark_compute()
        self._guards[row] = mark
        if self._global_guard is not None:
            self._global_guard = mark  # 全 row の guard を使う構成では、最新の計算の位置へ進める

    def mark_guard_all(self) -> None:
        """device の計画（E-H12）で slot を読んだ計算の後の印。どの row を読んだかを host が知らないので、以後の copy は全て
        この印（計算 stream の最新の位置）の後に走る（row ごとの guard より粗いが、読み終わる前の上書きは起きない）。"""
        self._global_guard = self.stage.lane.mark_compute()

    def await_all(self, *, host: bool) -> None:
        """未完了の copy を全て待つ。host=True は host が止まる（sync の経路）、False は計算 stream だけが待つ（overlap）。"""
        self._flush_batch_h2d()
        seen: set[int] = set()
        for row, event in list(self._pending.items()):
            eid = id(event)
            if eid not in seen:
                seen.add(eid)
                if host:
                    self.stage.lane.wait(event)
                else:
                    self.stage.lane.wait_for_copy(event)
            del self._pending[row]

    def settle_retier(self) -> None:
        """E-H24 A: 非同期の入替えの copy を host で待つ（外した expert の host の bytes を読む前、次の検証 block の前）。

        入れた expert の元の host の buffer（copy が読み終わった）は、置き場の使い回し（`_spare`）へ戻す（登録済みのまま再利用）。
        """
        pending = self._retier_wait
        if pending is None:
            return
        self._retier_wait = None
        event, keep = pending
        self.stage.lane.wait(event)
        for row, ev in list(self._pending.items()):
            if ev is event:
                del self._pending[row]
        spare = getattr(self.resident, "_spare", None)
        limit = int(getattr(self.resident, "SPARE_MAX", 0))
        while keep:
            buf = keep.pop()
            if spare is not None and len(spare) < limit and buf.base is None and buf.flags.writeable:
                spare.append(buf)

    def settle(self) -> None:
        """置き場の入替え（初期配置・pool 切替え・checkpoint 復元）の後に呼ぶ。未完了の copy を host で全て待つ。

        入替えは計算より前に確定させる（入替え途中の row を計算に使わない）。route 中の読込みは await_loads が待つ。
        """
        self._flush_bulk()
        self._flush_batch_h2d()
        self.settle_retier()
        for row, event in list(self._pending.items()):
            self.stage.lane.wait(event)
            del self._pending[row]

    def read_row_index(self, slot: int) -> int:
        """完了した GPU 段の slot の物理 row 番号を返す（`read` と同じ完了・発行検査を行い、`torch.stack` 複製を省く）。"""
        if self.segment is None:
            row: int | None = slot if self.resident.tier_of(slot) == "gpu" else None
        else:
            row = self._row_of.get(slot)
        if row is None:
            raise BlockError(f"BLOCK slot {slot} is in the RAM tier (not on the device); the device path must not read it")
        if row not in self._issued:
            raise BlockError(f"BLOCK slot {slot} was never issued (its value would be the uninitialized zero)")
        if row in self._pending:
            if not self.stage.lane.is_done(self._pending[row]):
                raise BlockError(f"BLOCK slot {slot} is not awaited (its copy may still be running)")
            del self._pending[row]
        return row

    def read(self, slot: int) -> torch.Tensor:
        """完了した GPU 段の slot の bytes（device の row）を返す。黙ってゼロを返さない（E-H8 の不具合の再発防止）。

        - RAM 段の slot は device に載らないので BLOCK（host の bytes を CPU 経路が読む）。
        - 発行されていない row（初期値のゼロ）は BLOCK。
        - 発行済みで未完了（待ちの前）の row は BLOCK。完了の後だけ、_pending を外して読む。
        """
        return self.buffer[self.read_row_index(slot)]

    def _read_back(self, row: int) -> np.ndarray:
        """row の bytes を host へ読み戻す（同期。RAM 段へ戻す expert の bytes。値は発行した bytes と同じ）。"""
        return np.array(self.buffer[row].to("cpu").numpy(), dtype=np.uint8, copy=True)

    def retier(self, *, uva: Any = None) -> dict[str, int]:
        """turn の始まりの段の選び直し（`GpuSegment.begin_turn` の後に呼ぶ）。動的 cache の状態機械は変えない。

        GPU 段から外れた常駐の expert は、row から host へ bytes を読み戻して RAM 段へ（row は空きへ）。
        新たに GPU 段に入った常駐の expert は、空き row へ発行して host の bytes を手放す（release_host の時）。
        外す方を先に行う（入れる方の row を空ける）。最後に copy を host で全て待つ。戻りは件数。検証 block の最中は BLOCK。

        uva（E-H24 A、`registry`・`base` を持つ）を与えると、読み戻しと発行を専用 stream の UVA の copy kernel で行い、host は待たない
        （外した expert の host の bytes は、次の `settle_retier` の後に読める。入れた row は `_pending` の event で守る）。
        """
        segment = self.segment
        if segment is None:
            raise BlockError("BLOCK retier needs the GPU segment (two-tier cache)")
        if self.resident.reserve_open():
            raise BlockError("BLOCK the GPU segment cannot be re-chosen while a verify block is open")
        self.settle_retier()
        if self._pending:
            self.await_all(host=True)
        self._evicted_gpu_keys.clear()
        occupied = sorted(self.resident.occupied_slots())
        if segment.capacity >= self.resident.capacity:
            # 全常駐 expert が GPU 段に収まる構成（gpu_slots >= budget）では、turn 切替え時に
            # 既に常駐している expert を RAM 段へ降格させない（2ターン目以降の RAM 滞留と速度劣化を防止）
            seg_keys = segment._keys_set
            keep_keys = [self._key_of[s] for s in occupied if self._key_of[s] not in seg_keys]
            if keep_keys:
                lru_map = self.resident._lru
                res_map = self.resident._reserve
                dead_cands = [k for k in seg_keys if k not in lru_map and k not in res_map]
                need = min(len(keep_keys), len(dead_cands))
                if need > 0:
                    segment.adjust(frozenset(keep_keys[:need]), frozenset(dead_cands[:need]))
        demote = [s for s in occupied if s in self._row_of and segment.tier_of(self._key_of[s]) != "gpu"]
        promote = [s for s in occupied if s not in self._row_of and segment.tier_of(self._key_of[s]) == "gpu"]
        if uva is not None and getattr(self.stage.lane, "is_async", False):
            return self._retier_uva(demote, promote, uva)
        self._table_batch = True
        direct_view_fn = getattr(self.resident, "_direct_view_fn", None)
        src_obj = getattr(self.resident, "source", None)
        mmap_view_fn = direct_view_fn if callable(direct_view_fn) else getattr(src_obj, "mmap_view", None)
        try:
            for slot in demote:
                row = self._row_of[slot]
                event = self._pending.pop(row, None)
                if event is not None:
                    self.stage.lane.wait(event)
                if isinstance(self.resident._values[slot], OnDevice):
                    view = mmap_view_fn(*self._key_of[slot]) if callable(mmap_view_fn) else None
                    self.resident._values[slot] = view if view is not None else self._read_back(row)
                self._release_row(slot)
            for slot in promote:
                self._set_row(slot, self._take_row(slot))
                self.issue(self._key_of[slot], slot)
        finally:
            self._table_batch = False
            self._table_dirty = False
            self._write_table()  # E-H13 (2): device の row の表を 1 回で書く
        self.settle()
        self.promoted += len(promote)
        self.demoted += len(demote)
        return {"promoted": len(promote), "demoted": len(demote)}

    def _retier_uva(self, demote: list[int], promote: list[int], uva: Any) -> dict[str, int]:
        """E-H24 A: `retier` の非同期の版（pinned 登録済みの host buffer との D2H/H2D を専用 stream の非同期 DMA で行う）。

        RTX 3060 実測で Triton の `copy_rows_uva`（6.7 GB/s・8 byte 整列必須）より `cudaMemcpyAsync` DMA（10.8 GB/s・1.61 倍速、
        実配布の 2,764,812 byte〈%8==4〉にも対応）が速く安全なため、DMA を用いる。
        順序: 専用 stream は直前の計算（row を読んだ forward）の後に始め、外す row の device → host を先に、入れる row の host → device を
        後に積む（外した row へ入れる copy は読み戻しの後）。外した expert の host の buffer は、使い回し（`_spare`）か新しい確保で、
        pinned に登録してから書く。入れた expert の元の host の buffer は copy が読み終わるまで生かす（`settle_retier` で使い回しへ）。
        """
        resident = self.resident
        lane = self.stage.lane
        registry = uva.registry
        nbytes = int(resident.expert_bytes)
        spare = getattr(resident, "_spare", [])
        d_rows: list[int] = []
        d_bufs: list[np.ndarray] = []
        p_rows: list[int] = []
        p_bufs: list[np.ndarray] = []
        keep: list[np.ndarray] = []
        self._table_batch = True
        try:
            for slot in demote:
                row = self._row_of[slot]
                event = self._pending.pop(row, None)
                if event is not None:
                    lane.wait(event)
                if isinstance(resident._values[slot], OnDevice):
                    buf = spare.pop() if spare else np.empty(nbytes, dtype=np.uint8)
                    registry.ensure([buf])
                    d_rows.append(row)
                    d_bufs.append(buf)
                    resident._values[slot] = buf  # 中身は copy の後（settle_retier の後に読む）
                self._release_row(slot)
            for slot in promote:
                row = self._take_row(slot)
                self._set_row(slot, row)
                value = resident._values[slot]
                if not isinstance(value, np.ndarray):
                    raise BlockError(f"BLOCK device slot payload missing on the host for slot {slot}")
                # 1 次元連続かつ書込み可能ならそのまま使う（read-only mmap view は cudaHostRegister が失敗するため写す）
                if value.ndim == 1 and value.flags.c_contiguous and value.flags.writeable:
                    arr = value
                else:
                    arr = np.array(value.reshape(-1), dtype=np.uint8, copy=True, order="C")
                registry.ensure([arr])
                p_rows.append(row)
                p_bufs.append(arr)
                keep.append(arr)
                self._issued.add(row)
                if self.release_host:
                    resident._values[slot] = OnDevice(row)
        finally:
            self._table_batch = False
            self._write_table()
        stream = getattr(lane, "stream")  # noqa: B009  （CudaLane だけ。is_async の lane で呼ばれる）
        stream.wait_event(lane.mark_compute())
        with torch.cuda.stream(stream):
            for row, buf in zip(d_rows, d_bufs, strict=True):
                torch.from_numpy(buf).copy_(self.buffer[row], non_blocking=True)
            for row, arr in zip(p_rows, p_bufs, strict=True):
                self.buffer[row].copy_(torch.from_numpy(arr), non_blocking=True)
        event = lane.mark()
        for row in p_rows:
            self._pending[row] = event
        self._retier_wait = (event, keep)
        self.issued += len(p_rows)
        self.issued_async += len(p_rows)
        self.promoted += len(promote)
        self.demoted += len(demote)
        return {"promoted": len(promote), "demoted": len(demote)}


__all__ = ["DeviceSlotMirror", "OnDevice", "open_device_slots", "resolve_device_slots", "vram_need_bytes"]
