"""E-H12 段 1: 動的 cache の検証 block（decode の B=1 を含む）の routing を device で行う口（`DeviceDynamicRouting`）。

core の `DynamicRouting`（host の正本）を継承し、検証 block の口だけを device の実装に替える。prefill（即時の口）は
従来どおり host の正本を使う。置き場（bytes・追い出し・予備の slot）は host の `DynamicResident` が正本のまま。

- routing: 層ごとに `device_block_route`（固定 shape・host への読出しなし）。常駐の印は device の写し（`DeviceLRU`）。
- 読込み（cache 外の expert の bytes の転送）が要る時だけ host が関わる。2 つの方式（miss_mode）:
  - "optimistic"（既定）: forward の途中では host へ読み出さない。読込みが要る層があれば device の印（最初の層の番号）を立て、
    以降の層は計算を捨てる前提で走る（routed は常駐の expert で代用）。forward の終わりの 1 回の読出し（有限検査の flush と
    同じ読出し）で印を見て、立っていれば executor が token の前へ戻し、"check" の方式で token をやり直す。
  - "check": 層ごとに読込みの数を 1 回読み、要る層だけ鍵を読んで host の `reserve_keys`（置き場が bytes を発行）を行う。
- block 末の反映: 読込みの無い block は device の touch だけ（`DeviceLRU.touch_commit`、host への読出しなし）。host の並びは
  古くなるので、並びに依る host の操作の前に device から戻す（`DynamicResident._order_sync`）。読込みのある block は
  host の正本（core の `commit_block`）で反映し、device へ写す。
- 観測（request の dynamic_cache）: 層ごとの値は device の tensor のまま記録し、`document`（request の終わり）で 1 回だけ
  host へ読み出して、core と同じ順・同じ式（`DynamicStats.add`）で集計する。

host への読出しの回数は `host_reads` に理由別で数える（報告・検査用）。

E-H12c: 層ごとの routing（＋optimistic の代用の ids、＋backend が渡す融合 routed の計画）を 1 つの関数（`_step`）にし、
backend の `OpGraphs` が渡されていれば token 数ごとに 1 つの CUDA graph で再生する（層の番号は device の入力）。
- 出力（`DeviceBlockRoute` の全項目と、観測の記録の詰めた行）は、graph の中で B ごとの層の積み場（`_Stacks`、[層, …]）の
  その層の行へ写す。積み場・既使用数・印は graph の pool の外（通常の allocator）に 1 回だけ確保し、block の間で使い回す。
- 記録（`_records`）は block の終わりに詰めた行の積み場を 1 回だけ複製して持つ（次の block の再生で上書きされない）。
  commit・touch・block_layers は block の中で積み場を読む（block の間は上書きされない）。
- graph が無い時（CPU・cuda_graphs off）は同じ `_step` を eager で呼ぶ（値と記録の形は同じ）。
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from vtrino_engine.backends.base import Route
from vtrino_engine.backends.reference.dynamic_block_route import block_route as _torch_block_route
from vtrino_engine.backends.reference.dynamic_route import dynamic_route as _torch_route
from vtrino_engine.backends.torch_device.device_routing import (
    EXPERTS,
    DeviceBlockRoute,
    DeviceLRU,
    device_block_route,
    raise_errors,
)
from vtrino_engine.errors import BlockError
from vtrino_engine.routed import dynamic_runtime as _core
from vtrino_engine.routed.dynamic import DynamicResident, Key
from vtrino_engine.routed.dynamic_types import BlockRoute, DynamicPolicy, Phase

LAYERS = _core.LAYERS
TOP = _core.TOP
MISS_MODES = ("optimistic", "check")
READ_REASONS = ("end_of_forward", "layer_checks", "load_keys", "commit_routes", "order_pulls", "block_layers", "document")
ROUTE_FIELDS: tuple[str, ...] = tuple(f.name for f in dataclasses.fields(DeviceBlockRoute))
PlanFn = Callable[[Tensor, Tensor, Tensor], tuple[Tensor, ...]]  # (compute ids, weights, 層の slot の表) → 融合 routed の計画


class _Recorder:
    """観測の記録（core の `DynamicStats` の代わりに self.stats へ置く）。add は記録を積むだけで、集計は document で行う。

    core のコードが触る属性（tokens・per_token_loads・forwards）は受けるが、値は document の再生で作り直す。
    """

    def __init__(self, records: list[tuple[Any, ...]]) -> None:
        self._records = records
        self.tokens = 0
        self.per_token_loads: list[int] = []
        self.forwards: list[dict[str, Any]] = []

    def add(self, layer: int, out: Any, *, loaded_bytes: int) -> None:
        """host の routing の結果（prefill の即時の口）を記録する。"""
        self._records.append(("add", layer, out, loaded_bytes))


class _Sink:
    """core の `_forward`（forward ごとの集計）の受け口。集計は document の再生で行うので、ここでは何もしない。"""

    evictions = 0

    def add(self, layer: int, out: Any, *, loaded_bytes: int) -> None:
        del layer, out, loaded_bytes


_MATERIALIZE_CHUNK_ELEMS = 262_144  # 終了時 D2H の 1 チャンク上限（int32 × 262,144 = 1 MiB）


@dataclass(frozen=True)
class _HostBlock:
    """document の再生で 1 検証 block を `DynamicStats` へ反映する host 値（`DynamicStats.add` の 48 層分と bit 一致）。"""

    layers: int
    size: int
    layer_loads: tuple[int, ...]
    forced: int
    hits: int
    misses: int
    refilled: int
    added: tuple[int, ...]
    dropped_rows: tuple[tuple[float, ...], ...]


def _pack_record(route: DeviceBlockRoute) -> Tensor:
    """観測の記録に要る 1 層の値を 1 本の int64 に詰める（loads[512]・forced・hits・misses・refilled・added・dropped の bit）。"""
    return torch.cat([route.loads.to(torch.int64), route.forced.to(torch.int64), route.hits, route.misses,
                      route.refilled.to(torch.int64), route.added, route.dropped.view(torch.int32).to(torch.int64)])


@dataclass
class _Stacks:
    """token 数 B ごとの層の積み場（E-H12c）。graph の pool の外（通常の allocator）に 1 回だけ確保し、block の間で使い回す。

    - fields: `DeviceBlockRoute` の項目ごとの [層, …]。層の routing の出力を graph の中でその層の行へ写す。
    - used: token ごとの既使用数 [B]（層をまたいで graph の中で更新、block の始まりで 0）。
    - poison: optimistic の印 [1]（読込みの要る最初の層、無ければ −1。block の始まりで −1）。
    - record: 観測の記録の詰めた行 [層, 512＋6B]（`_pack_record`）。
    アドレスは固定（graph が読む・書く）。中身は次の block の再生で上書きされるので、block の後へ持ち越す値は複製する。
    """

    size: int
    fields: dict[str, Tensor]
    used: Tensor
    poison: Tensor
    record: Tensor

    def view(self, layer: int) -> DeviceBlockRoute:
        """層の行の view（block の中だけ有効。次の block の再生で上書きされる）。"""
        return DeviceBlockRoute(**{name: t[layer] for name, t in self.fields.items()})


@dataclass(frozen=True)
class _CompactBlock:
    """1 検証 block のコンパクト統計（device の int32 1D: 48 層×B=4 で 976 B。旧 205.8 KiB/block の 1/211）。"""

    data: Tensor
    layers: int
    size: int


@dataclass
class _DeviceBlock:
    """開いている検証 block の device 側の状態（層の値は B ごとの積み場 `stacks` にある）。"""

    size: int
    semantics: str
    count_forced_in_used: bool
    stacks: _Stacks
    host_loads: bool = False  # check の方式で読込みのあった層があったか（host が予備を置いた）
    resolved: bool = False  # optimistic の方式で forward 末の印を読んだか
    commit_host: tuple[Any, Any] | None = None  # E-H41c: rejected_loads と commit_block で D2H を 1 回に共有


class DeviceDynamicRouting(_core.DynamicRouting):
    """検証 block の routing を device で行う動的 cache の口（E-H12）。prefill は host の正本。"""

    def __init__(self, resident: DynamicResident, policy: DynamicPolicy, *, device: torch.device | str,
                 expert_bytes: int = 0, overlap: str = "sync", transfers: Any = None,
                 reads: Callable[[], dict[str, int]] | None = None, miss_mode: str = "optimistic") -> None:
        """core と同じ引数に、device と miss_mode（"optimistic" か "check"）を足す。

        optimistic は捨てる計算の routed を常駐の expert で代用するため、層あたり 1 個以上の常駐を前提にする（容量 ≥ 48×10。
        小さい容量は BLOCK）。
        """
        if miss_mode not in MISS_MODES:
            raise BlockError(f"BLOCK device routing miss_mode must be one of {MISS_MODES}: {miss_mode!r}")
        if miss_mode == "optimistic" and resident.capacity < LAYERS * TOP:
            raise BlockError(f"BLOCK optimistic device routing needs a cache of at least {LAYERS * TOP} slots (one resident per layer)")
        super().__init__(resident, policy, route_fn=_torch_route, expert_bytes=expert_bytes, overlap=overlap,
                         transfers=transfers, reads=reads, block_route_fn=_torch_block_route)
        self.device = torch.device(device)
        self.miss_mode = miss_mode
        self.lru = DeviceLRU(self.device, layers=resident.layers, experts=resident.experts)
        self.errors = torch.zeros((), dtype=torch.int64, device=self.device)
        self.host_reads: dict[str, int] = dict.fromkeys(READ_REASONS, 0)
        self.redos = 0  # optimistic で token をやり直した回数
        self.device_commits = 0  # 読込みの無い block を device の touch で反映した回数
        self.host_commits = 0  # 読込みのある block を host の正本で反映した回数
        self._synced: int | None = None  # device の写しが host の mutations のどの値に一致しているか
        self._stepwise = False
        self._dblock: _DeviceBlock | None = None
        self._records: list[tuple[Any, ...]] = []
        # E-H12c: 層ごとの routing の graph（backend の OpGraphs）、融合 routed の計画の口、B ごとの積み場、層の番号の表
        self._graphs: Any = None
        self._plan_fn: PlanFn | None = None
        self._stacks: dict[int, _Stacks] = {}
        self._layer_ids = torch.arange(resident.layers, dtype=torch.int64, device=self.device)
        # E-H34: 層ごとの閾値テーブル（device 常駐 float32[layers]、CUDA Graph から直接参照）
        self._layer_thresholds = torch.tensor(
            [policy.threshold_for(layer) for layer in range(resident.layers)],
            dtype=torch.float32, device=self.device,
        )
        self._plan: tuple[int, Tensor, tuple[Tensor, ...] | None] | None = None  # 直前の層の (層, compute ids, 計画)
        self.route_steps: dict[str, int] = {"graph": 0, "eager": 0}  # 層の routing を graph の口・eager で走らせた回数
        # E-H13 (2): 2 段 cache の段の数（plan_fn の戻りの末尾）を check の読出しに載せるか、直前の層の (層, n_ram, n_gpu)
        self._tiers = False
        # E-H32 (Strata-HotRod GPU stand-in, 既定 0=off): 上位 K 順位のみ RAM/SSD を許可し下位を GPU 常駐で代用する
        self._gpu_standin_rank: int = 0
        self._gpu_standin_layers: Tensor | None = None
        self._gpu_row_table: Tensor | None = None
        # E-H21 段 2（実験・既定 None）: 読込みを C の worker に任せる handshake（`RamHandshake`、読込みあり）。設定されていれば
        # route_block_layer は層ごとの読出し（読込みの数・段の数）をせず、読込みの記録は block の終わりに worker から受け取る
        self.defer_loads: Any = None
        self.layer_tiers: tuple[int, int, int] | None = None
        self.stats = _Recorder(self._records)  # type: ignore[assignment]
        self._forward = _Sink()  # type: ignore[assignment]

    def attach(self, *, graphs: Any = None, plan_fn: PlanFn | None = None, tiers: bool = False) -> None:
        """E-H12c: 層の routing を再生する graph の表（`OpGraphs`、None は eager）と、融合 routed の計画を同じ graph の中で作る口
        （backend の `_graph_plan`、None は計画を作らない）を結ぶ。block が開いている間は BLOCK。

        E-H13 (2): tiers=True（2 段 cache）は、plan_fn の戻りの末尾を段の数（int64[2]＝[n_ram, n_gpu]）として扱う。check の層ごとの
        読出し（1 回）に載せ、RAM 段のある層は計画を返さない（backend は E-H10 の host の計画へ）。optimistic は BLOCK
        （RAM 段の計算は層ごとに host が要り、forward の途中で読み出さない前提と両立しない）。
        """
        if self._dblock is not None:
            raise BlockError("BLOCK device routing graphs cannot be attached while a verify block is open")
        if tiers and (plan_fn is None or self.miss_mode != "check"):
            raise BlockError("BLOCK the two-tier cache needs check device routing with a plan (optimistic is not wired)")
        self._graphs = graphs
        self._plan_fn = plan_fn
        self._tiers = tiers

    def planned_for(self, layer: int, ids: Tensor) -> tuple[Tensor, ...] | None:
        """直前の層の routing の graph が作った融合 routed の計画（backend が使う）。層と compute ids の tensor が同じ時だけ返す。

        check の方式で読込みのあった層は、graph の後で予備の slot を書くので計画は古い（None。backend が作り直す）。
        """
        got = self._plan
        if got is None or got[0] != layer or got[1] is not ids:
            return None
        return got[2]

    # --- 観測（request の単位）---------------------------------------------------------------

    def start_request(self) -> None:
        """request の開始（core と同じ）。記録を空にする。"""
        super().start_request()
        self._records.clear()
        self.stats = _Recorder(self._records)  # type: ignore[assignment]
        self._forward = _Sink()  # type: ignore[assignment]

    def begin_token(self, n: int) -> None:
        """prefill（即時の口）の forward の開始。core の処理に加えて記録へ印を積む。"""
        super().begin_token(n)
        self._forward = _Sink()  # type: ignore[assignment]
        self._records.append(("begin", n))

    def end_forward(self, phase: Phase) -> None:
        """forward の終わり。追い出し数は host の値（追い出しは host の操作だけで起きる）。"""
        self._records.append(("end", phase, self.resident.evictions - self._forward_evictions))

    def document(self) -> dict[str, Any]:
        """記録を、core と同じ順・同じ式で集計し直して返す（device の値は 1 回の読出しで取る）。"""
        stats = self._replay()
        recorder = self.stats
        self.stats = stats
        try:
            return super().document()
        finally:
            self.stats = recorder

    def _replay(self) -> _core.DynamicStats:
        """記録の再生（core の begin_token/begin_block・stats.add・end_forward と同じ手順）。"""
        blocks = self._materialize_blocks()
        stats = _core.DynamicStats()
        forward = _core.DynamicStats()
        for rec in self._records:
            kind = rec[0]
            if kind == "begin":
                stats.per_token_loads = []
                forward = _core.DynamicStats(tokens=rec[1])
                stats.tokens += rec[1]
            elif kind == "block":
                _, size, compact = rec
                stats.per_token_loads = []
                forward = _core.DynamicStats(tokens=size)
                stats.tokens += size
                hb = blocks[id(compact)]
                self._apply_host_block(stats, forward, hb)
            elif kind == "add":
                _, layer, out, loaded = rec
                stats.add(layer, out, loaded_bytes=loaded)
                forward.add(layer, out, loaded_bytes=loaded)
            else:
                _, phase, evictions = rec
                forward.evictions = evictions
                doc = forward.document()
                doc.pop("forwards")
                doc.pop("by_phase")
                doc.update(phase=phase, per_token_loads=list(forward.per_token_loads), per_layer_loads=list(forward.per_layer_loads))
                stats.forwards.append(doc)
        return stats

    def _apply_host_block(self, stats: _core.DynamicStats, forward: _core.DynamicStats, hb: _HostBlock) -> None:
        """`_HostBlock` を `stats`・`forward` へ反映する（48 層ぶんの `DynamicStats.add` と bit 一致）。"""
        if hb.layers <= 0:
            return
        total_loads = 0
        for layer, nl in enumerate(hb.layer_loads):
            total_loads += nl
            stats.per_layer_loads[layer] += nl
            forward.per_layer_loads[layer] += nl
        loaded_bytes = total_loads * self.expert_bytes
        stats.loads += total_loads
        forward.loads += total_loads
        stats.load_bytes += loaded_bytes
        forward.load_bytes += loaded_bytes
        stats.forced += hb.forced
        forward.forced += hb.forced
        stats.hits += hb.hits
        forward.hits += hb.hits
        stats.misses += hb.misses
        forward.misses += hb.misses
        stats.refilled += hb.refilled
        forward.refilled += hb.refilled
        for row in hb.dropped_rows:
            s = sum(row)
            stats.dropped_mass += s
            forward.dropped_mass += s
        added_list = list(hb.added)
        stats.per_token_loads = added_list
        forward.per_token_loads = list(added_list)

    def _materialize_blocks(self) -> dict[int, _HostBlock]:
        """コンパクト統計を 1 MiB 以下の小チャンクで host へ読み出し、`_HostBlock` に展開する。"""
        blocks_in: list[_CompactBlock] = [
            rec[2] for rec in self._records if rec[0] == "block" and isinstance(rec[2], _CompactBlock)
        ]
        if not blocks_in:
            return {}
        out: dict[int, _HostBlock] = {}
        batch: list[_CompactBlock] = []
        batch_elems = 0

        def _flush(items: list[_CompactBlock]) -> None:
            flat = torch.cat([b.data for b in items]).to("cpu")
            at = 0
            for b in items:
                layers, n = b.layers, b.size
                width = layers + 4 + n + layers * n
                seg = flat[at:at + width]
                at += width
                header = seg[:layers + 4 + n].tolist()
                layer_loads = tuple(int(v) for v in header[:layers])
                forced = int(header[layers])
                hits = int(header[layers + 1])
                misses = int(header[layers + 2])
                refilled = int(header[layers + 3])
                added = tuple(int(v) for v in header[layers + 4:layers + 4 + n])
                if layers > 0:
                    dropped_raw = seg[layers + 4 + n:].view(torch.float32).reshape(layers, n).tolist()
                    dropped_rows = tuple(tuple(float(x) for x in row) for row in dropped_raw)
                else:
                    dropped_rows = ()
                out[id(b)] = _HostBlock(
                    layers=layers, size=n, layer_loads=layer_loads, forced=forced,
                    hits=hits, misses=misses, refilled=refilled, added=added, dropped_rows=dropped_rows,
                )

        for b in blocks_in:
            elems = int(b.data.numel())
            if batch and batch_elems + elems > _MATERIALIZE_CHUNK_ELEMS:
                _flush(batch)
                batch = []
                batch_elems = 0
            batch.append(b)
            batch_elems += elems
        if batch:
            _flush(batch)
        self.host_reads["document"] += 1
        return out

    # --- device の写しの同期 ------------------------------------------------------------------

    def _read(self, reason: str) -> None:
        """host への読出しを理由別に数える。"""
        self.host_reads[reason] += 1

    def _pull(self) -> None:
        """device の並び（全 hit の block の touch を積んだもの）を host へ戻す（host への読出し 1 回）。"""
        keys, touches = self.lru.order()
        self._read("order_pulls")
        self.resident._reorder(keys)
        self.resident.hits += touches
        self.lru.touches.zero_()
        self._synced = self.resident.mutations

    def _push_if_changed(self) -> None:
        """host が置き場を変えていれば（prefill・host の commit・pool の切替え・復元）、device の写しを作り直す。"""
        if self.resident._order_sync is not None:
            return  # device が先に進んでいる（host は変えていない。host の操作は先に _fresh で戻すため）
        if self._synced != self.resident.mutations:
            self.lru.push(self.resident)
            self._synced = self.resident.mutations

    # --- 検証 block -----------------------------------------------------------------------

    def begin_block(self, size: int, *, semantics: str, count_forced_in_used: bool = True) -> None:
        """検証 block を開く（core と同じ検査・予備の確保）。device の写しを最新にし、device の block 状態を作る。"""
        if self._block is not None:
            raise BlockError("BLOCK a verify block is already open (commit or discard it first)")
        if self._pending:
            raise BlockError("BLOCK previous layer loads are not awaited (a verify block must not start mid-layer)")
        if type(size) is not int or size < 1:
            raise BlockError("BLOCK verify block size must be a positive integer")
        if semantics not in ("union", "causal"):
            raise BlockError("BLOCK verify semantics must be union or causal")
        self._push_if_changed()
        self.resident.begin_reserve((self.policy.token_cap + LAYERS) * size)
        if self.transfers is not None and self.transfers.has_pending:
            self.transfers.await_all(host=True)  # 前 block の非同期 H2D DMA 完了を保証してから pinned pool を解放する
        if self.defer_loads is not None:
            self.defer_loads.begin_block()  # worker の読込みの記録を消す（前の block の受取りは commit・discard で済んでいる）
        self._block = _core._OpenBlock(size=size, semantics=semantics, used=(0,) * size, count_forced_in_used=count_forced_in_used)
        self._forward_evictions = self.resident.evictions
        stacks = self._stacks_for(size)
        stacks.used.zero_()
        stacks.poison.fill_(-1)
        self._plan = None
        self._dblock = _DeviceBlock(size=size, semantics=semantics, count_forced_in_used=count_forced_in_used, stacks=stacks)

    def _stacks_for(self, size: int) -> _Stacks:
        """B ごとの積み場（初回だけ確保。形・型は同じ B の routing の出力から決める）。"""
        got = self._stacks.get(size)
        if got is not None:
            return got
        dev = self.device
        probe = device_block_route(torch.zeros((size, EXPERTS), dtype=torch.float32, device=dev),
                                   resident_row=torch.zeros(EXPERTS, dtype=torch.bool, device=dev),
                                   used=torch.zeros(size, dtype=torch.int64, device=dev), policy=self.policy,
                                   semantics="union", count_forced_in_used=True)
        layers = self.lru.layers
        shapes = {name: getattr(probe, name) for name in ROUTE_FIELDS}
        fields = {name: torch.zeros((layers, *t.shape), dtype=t.dtype, device=dev) for name, t in shapes.items()}
        got = _Stacks(size=size, fields=fields, used=torch.zeros(size, dtype=torch.int64, device=dev),
                      poison=torch.full((1,), -1, dtype=torch.int64, device=dev),
                      record=torch.zeros((layers, EXPERTS + 6 * size), dtype=torch.int64, device=dev))
        self._stacks[size] = got
        return got

    def _open(self) -> tuple[_core._OpenBlock, _DeviceBlock]:
        if self._block is None or self._dblock is None:
            raise BlockError("BLOCK no verify block is open")
        return self._block, self._dblock

    @property
    def optimistic_now(self) -> bool:
        """今の block を optimistic の方式で走らせているか（やり直しの最中は check）。"""
        return self.miss_mode == "optimistic" and not self._stepwise

    @property
    def block_open(self) -> bool:
        """device の検証 block が開いているか。device の slot の表（`DeviceLRU.slot`）が最新なのは block の中だけ
        （begin_block で host の変更を写し、block 中の読込みは set_slots で書く）。prefill・再 forward 等の host の
        routing の forward では表が古いことがあるので、backend は block の中だけ device の計画を使う（E-H12b）。"""
        return self._dblock is not None

    def set_gpu_standin(self, *, rank: int = 0, row_table: Tensor | None, layers: tuple[int, ...] | None = None) -> None:
        """E-H32/E-H37: Strata-HotRod 型 GPU stand-in を設定する（rank=0 は off、layers 指定時は 48 層別の K を適用）。"""
        self._gpu_standin_rank = int(rank)
        self._gpu_row_table = row_table
        if layers is not None:
            if len(layers) != self.lru.layers or any(not (0 <= int(k) <= 9) for k in layers):
                raise BlockError(f"BLOCK gpu_standin_layers must have {self.lru.layers} ints in [0, 9]")
            vals = torch.tensor(layers, dtype=torch.int32, device=self.device)
            if self._gpu_standin_layers is not None and self._gpu_standin_layers.shape == vals.shape:
                self._gpu_standin_layers.copy_(vals)  # CUDA Graph のポインタを維持したまま in-place 更新
            else:
                self._gpu_standin_layers = vals
        else:
            self._gpu_standin_layers = None

    def _step(self, stacks: _Stacks, *, semantics: str, count_forced_in_used: bool, optimistic: bool,
              plan_fn: PlanFn | None, static_layer: int | None = None) -> Callable[[Tensor, Tensor], tuple[Tensor, ...]]:
        """層の routing の 1 段（graph に capture する関数）。入力は router の logits [B,512] と層の番号 [1]（device）。

        読む・書く外の tensor（常駐の印・slot の表・積み場・既使用数・印・error）は全てアドレスが固定。戻りは
        (routed へ渡す compute ids, weights, [融合 routed の計画…])。compute ids は optimistic で印の後の層を常駐の
        expert（層の最小 ID）で代用したもの（計算は捨てる前提）、それ以外は routing の ids と同じ値。
        """
        lru, policy, errors = self.lru, self.policy, self.errors
        standin_rank = self._gpu_standin_rank
        standin_layers = self._gpu_standin_layers
        row_table = self._gpu_row_table
        layer_thrs = self._layer_thresholds if policy.layer_thresholds is not None else None
        slots_2d = lru.slot[: lru.keys].view(lru.layers, lru.experts)
        lmax = int(stacks.fields["token_loads"].shape[2])
        use_fused = (not optimistic and policy.selection == "refill" and lru.resident.device.type == "cuda"
                     and 1 <= stacks.size <= 8 and 1 <= lmax <= 12)

        def fn(raw: Tensor, layer_t: Tensor) -> tuple[Tensor, ...]:
            if use_fused:
                from vtrino_engine.backends.torch_device.fused_routed_int8 import device_block_route_fused_cuda

                if device_block_route_fused_cuda(
                    raw, lru.resident, stacks.used, slots_2d, row_table, layer_t, errors,
                    stacks.fields, stacks.record,
                    lmax=lmax, thr=float(policy.threshold), token_cap=int(policy.token_cap),
                    layer_cap=int(policy.layer_cap), semantics_union=(semantics == "union"),
                    count_forced_in_used=count_forced_in_used, standin_rank=standin_rank,
                    layer_thr=layer_thrs, layer_standin=standin_layers,
                ):
                    if static_layer is not None:
                        ids = stacks.fields["ids"][static_layer]
                        weights = stacks.fields["weights"][static_layer]
                        slots = slots_2d[static_layer]
                    else:
                        ids = stacks.fields["ids"].index_select(0, layer_t).squeeze(0)
                        weights = stacks.fields["weights"].index_select(0, layer_t).squeeze(0)
                        slots = slots_2d.index_select(0, layer_t).reshape(-1)
                    if plan_fn is None:
                        return ids, weights
                    return (ids, weights, *plan_fn(ids, weights, slots))
            row = lru.resident.index_select(0, layer_t).reshape(-1)
            slots = slots_2d.index_select(0, layer_t).reshape(-1)
            gpu_row: Tensor | None = None
            eff_standin = int(standin_layers.index_select(0, layer_t).item()) if standin_layers is not None else standin_rank
            if eff_standin > 0 and row_table is not None:
                gpu_row = torch.where(slots >= 0, row_table[slots.clamp(min=0)], -1) >= 0
            thr_arg = layer_thrs.index_select(0, layer_t) if layer_thrs is not None else None
            route = device_block_route(raw, resident_row=row, used=stacks.used, policy=policy, semantics=semantics,
                                       count_forced_in_used=count_forced_in_used, errors=errors,
                                       gpu_row=gpu_row, gpu_standin_rank=eff_standin, threshold=thr_arg)
            stacks.used.copy_(route.used_out)
            for name in ROUTE_FIELDS:
                stacks.fields[name].index_copy_(0, layer_t, getattr(route, name).unsqueeze(0))
            stacks.record.index_copy_(0, layer_t, _pack_record(route).unsqueeze(0))
            ids = route.ids
            if optimistic:
                # 読込みの要る最初の層を印にする。印の後の層の計算は捨てるので、routed は常駐の expert（層の最小 ID）で代用する。
                stacks.poison.copy_(torch.where((stacks.poison < 0) & (route.n_loads > 0), layer_t, stacks.poison))
                anchor = row.to(torch.int32).argmax().to(torch.int64)
                ids = torch.where(stacks.poison >= 0, anchor, route.ids)
            if plan_fn is None:
                return ids, route.weights
            return (ids, route.weights, *plan_fn(ids, route.weights, slots))

        return fn

    def route_block_layer(self, layer: int, inputs: Any, *, defer_reserve: bool = False) -> Any:
        """検証 block の 1 層（device の routing）。戻りは routed_moe へ渡す ids・weights を持つ route。

        optimistic は compute ids・weights だけ（`_ComputeRoute`）、check は積み場のその層の view（ids・weights は `_step` の出力）。
        graph の表が結ばれていれば `_step` を token 数ごとの graph で再生する（層の番号は device の入力）。
        """
        block, db = self._open()
        if layer != block.layers_done:
            raise BlockError(f"BLOCK verify layers must run in order: expected {block.layers_done}, got {layer}")
        if not isinstance(inputs, Tensor):
            raise BlockError("BLOCK device routing takes raw router logits (the (lanes, probs) replay is host-only)")
        optimistic = self.optimistic_now
        plan_fn = self._plan_fn
        fn = self._step(db.stacks, semantics=db.semantics, count_forced_in_used=db.count_forced_in_used,
                        optimistic=optimistic, plan_fn=plan_fn)
        layer_t = self._layer_ids[layer:layer + 1]
        graphs = self._graphs
        tiered = self._tiers and plan_fn is not None
        if graphs is not None:
            key = ("p2t_route", db.size, db.semantics, db.count_forced_in_used, optimistic, plan_fn is not None, tiered)
            out = graphs.run(key, fn, (inputs, layer_t))
            self.route_steps["graph"] += 1
        else:
            out = fn(inputs, layer_t)
            self.route_steps["eager"] += 1
        ids, weights = out[0], out[1]
        plan = tuple(out[2:]) if plan_fn is not None else None
        tiers_t: Tensor | None = None
        if tiered and plan is not None:
            plan, tiers_t = plan[:-1], plan[-1]
        block.layers_done += 1
        self._plan = (layer, ids, plan)
        self.layer_tiers = None
        if optimistic:
            return _ComputeRoute(ids=ids, weights=weights)
        if self.defer_loads is not None:
            # E-H21 段 2: 読込みは worker が層の計算の中で行う。host は読まない（同期しない）。block 末は host の commit の経路。
            # graph の計画（block の始まりの slot の表、block の途中は変わらない）はそのまま使える（backend の handshake が使う）
            db.host_loads = True
            return dataclasses.replace(db.stacks.view(layer), ids=ids, weights=weights)
        stacks = db.stacks
        if tiers_t is None:
            n = int(stacks.fields["n_loads"][layer].to("cpu"))
        else:
            # E-H13 (2): 読込みの数と段の数を 1 回で読む（読出しの回数は 1 段 cache と同じ）
            vals = torch.cat([stacks.fields["n_loads"][layer].reshape(1).to(torch.int64), tiers_t]).to("cpu").tolist()
            n = int(vals[0])
            self.layer_tiers = (layer, int(vals[1]), int(vals[2]))
            if vals[1]:
                self._plan = (layer, ids, None)  # RAM 段のある層は host の計画（E-H10 の 2 段 cache の経路）
        self._read("layer_checks")
        if n:
            keys: list[Key] = [(layer, int(e)) for e in torch.nonzero(stacks.fields["loads"][layer]).flatten().to("cpu").tolist()]
            self._read("load_keys")
            self.resident.reserve_keys(keys)  # 置き場の hook が bytes を予備の slot へ発行する（device slot なら copy）
            self.lru.set_slots([(k, self.resident.slot_of(k)) for k in keys])
            self._pending = list(keys)
            db.host_loads = True
            self._plan = (layer, ids, None)  # graph の計画は予備の slot を書く前の表で作った（backend が作り直す）
        return dataclasses.replace(stacks.view(layer), ids=ids, weights=weights)

    def region_step(self, layer: int, *, ahead: bool = False) -> tuple[Callable[[Tensor, Tensor], tuple[Tensor, ...]], Tensor, tuple[Any, ...]] | None:
        """E-H22: 層の routing の 1 段を、backend の区間の graph の中で呼ぶための口（device の関数・層の番号の tensor・graph の key）。

        使えるのは、検証 block が開いていて、読込みを worker に任せる check の方式（`defer_loads`）で、融合 routed の計画を graph の中で
        作る構成だけ（それ以外は None。backend は今の経路を使う）。host の記帳は `region_done` が行う（この関数は状態を変えない）。
        ahead（E-H23）: 検証 forward 全体を 1 つの graph にする時は、全層の準備を先に行う（層の順は `region_done` が検査する）。
        """
        if self._block is None or self._dblock is None or self.defer_loads is None or self._plan_fn is None:
            return None
        if self.optimistic_now or self._pending:
            return None
        block, db = self._block, self._dblock
        if (layer < block.layers_done) if ahead else (layer != block.layers_done):
            raise BlockError(f"BLOCK verify layers must run in order: expected {block.layers_done}, got {layer}")
        fn = self._step(db.stacks, semantics=db.semantics, count_forced_in_used=db.count_forced_in_used, optimistic=False,
                        plan_fn=self._plan_fn, static_layer=layer if ahead else None)
        key = (
            db.size, db.semantics, db.count_forced_in_used, self._tiers,
            self._gpu_standin_rank,
            int(self._gpu_standin_layers.data_ptr()) if self._gpu_standin_layers is not None else 0,
        )
        return fn, self._layer_ids[layer:layer + 1], key

    def region_done(self, layer: int) -> None:
        """E-H22: 区間の graph で層の routing を済ませた後の host の記帳（`route_block_layer` の `defer_loads` の枝と同じ）。

        計画は区間の中で使い終わっているので控えない（`planned_for` は None を返す）。
        """
        block, db = self._open()
        if layer != block.layers_done:
            raise BlockError(f"BLOCK verify layers must run in order: expected {block.layers_done}, got {layer}")
        block.layers_done += 1
        self._plan = None
        self.layer_tiers = None
        self.route_steps["graph"] += 1
        db.host_loads = True

    def forward_flags(self) -> Tensor | None:
        """forward の終わりに 1 回だけ読む device の値（[poison, errors]）。block が開いていなければ None。"""
        if self._dblock is None:
            return None
        return torch.cat([self._dblock.stacks.poison.reshape(1), self.errors.reshape(1)])

    def resolve_forward(self, values: list[int] | None) -> bool:
        """forward 末に読んだ値（`forward_flags` の順）を判定する。error は BLOCK。やり直しが要れば True。

        values が None なら（backend が有限検査と同じ読出しに印を載せられない時）、ここで印を 1 回読む。
        """
        _block, db = self._open()
        self._read("end_of_forward")
        if values is None:
            flags = self.forward_flags()
            assert flags is not None
            values = [int(v) for v in flags.to("cpu").tolist()]
        poison, errors = int(values[0]), int(values[1])
        if errors:
            self.errors.zero_()
            raise_errors(errors)
        db.resolved = True
        return self.optimistic_now and poison >= 0

    def abort_block(self) -> None:
        """optimistic の forward を捨てる（記録は残さない。予備は開けていないので閉じるだけ）。"""
        self._open()
        self.resident.end_reserve()
        self._block = None
        self._dblock = None
        self._plan = None
        self._pending = []
        self.redos += 1

    @contextmanager
    def stepwise(self) -> Iterator[None]:
        """やり直しの forward を check の方式で走らせる（層ごとに読込みを確かめる）。"""
        self._stepwise = True
        try:
            yield
        finally:
            self._stepwise = False

    def await_block_loads(self) -> None:
        """予備の発行の完了を待つ（core と同じ）。"""
        if self._block is None:
            raise BlockError("BLOCK no verify block is open")
        if self.transfers is not None and self._pending:
            self.transfers.await_all(host=self.overlap_mode == "sync")
        self._pending = []

    def _record_block(self, db: _DeviceBlock, layers: int) -> None:
        """block の観測をコンパクト統計（int32 1D、B=4 で 976 B）へ圧縮して記録へ積む。

        旧実装は `stacks.record.clone()`（[48, 512+6B] int64 = 205.8 KiB/block）を全 block VRAM に保持し、
        長文 reasoning 出力（約 8,000〜10,000 block）で 1.5〜2.0 GiB を占有した上で `document()` の
        `torch.cat` が同量を二重確保して CUDA OOM を起こしていた。`DynamicStats` が実際に使う層別 load 件数・
        4 合計カウンタ・token 別 added 合計・dropped の FP32 bit 列だけへ 1/211 に圧縮して保持する。
        """
        n = db.size
        n_loads = db.stacks.fields["n_loads"][:layers].to(torch.int32)
        tail = db.stacks.record[:layers, EXPERTS:]
        forced_sum = tail[:, :n].ne(0).sum(dtype=torch.int32).reshape(1)
        counts_sum = tail[:, n:4 * n].reshape(layers, 3, n).sum(dim=(0, 2), dtype=torch.int32)
        added_sum = tail[:, 4 * n:5 * n].sum(dim=0, dtype=torch.int32)
        dropped_bits = tail[:, 5 * n:6 * n].to(torch.int32).reshape(-1)
        compact = torch.cat((n_loads, forced_sum, counts_sum, added_sum, dropped_bits))
        self._records.append(("block", n, _CompactBlock(compact, layers, n)))

    def _fetch_commit_host(self, block: Any, db: _DeviceBlock) -> tuple[Any, Any]:
        """E-H41c: `used_ids` と `token_loads` を 1 回の pinned D2H で読み、`rejected_loads` と `commit_block` で共有する。"""
        if db.commit_host is not None:
            return db.commit_host
        fields = db.stacks.fields
        n = block.size
        lmax = int(fields["token_loads"].shape[2])
        stacked_dev = torch.cat([fields["used_ids"].reshape(-1), fields["token_loads"].reshape(-1)])
        if stacked_dev.device.type == "cuda":
            pin = getattr(self, "_commit_pin", None)
            need_n = int(stacked_dev.numel())
            if pin is None or int(pin.numel()) < need_n:
                pin = torch.empty((max(need_n, 8192),), dtype=stacked_dev.dtype, pin_memory=True)
                self._commit_pin = pin
            pin_v = pin[:need_n]
            pin_v.copy_(stacked_dev)
            stacked_np = pin_v.numpy()
        else:
            stacked_np = stacked_dev.to("cpu").numpy()
        split_at = LAYERS * n * TOP
        used_np = stacked_np[:split_at].reshape(LAYERS, n, TOP)
        loads_np = stacked_np[split_at:].reshape(LAYERS, n, lmax)
        db.commit_host = (used_np, loads_np)
        return used_np, loads_np

    def prefetch_commit_host(self) -> None:
        """`begin_draft_async` が main_stream へ drafter を積む前に 24 KB の `commit_host` D2H を済ませて並列化する。"""
        if self._block is None or self._dblock is None or not self._dblock.host_loads:
            return
        has_fn = getattr(self.defer_loads, "has_loaded", None) if self.defer_loads is not None else None
        if self.defer_loads is not None and callable(has_fn) and not has_fn():
            return
        if self._dblock.commit_host is None:
            self._fetch_commit_host(self._block, self._dblock)
            self._read("commit_routes")

    def commit_block(self, accepted: int, *, touch_order: str = "lane", load_order: str = "lane") -> int:
        """block 末の反映。読込みの無い block は device の touch、読込みのある block は host の正本（core）で反映する。"""
        block, db = self._open()
        if type(accepted) is not int or not 0 <= accepted <= block.size:
            raise BlockError("BLOCK accepted tokens must be between 0 and the block size")
        if block.layers_done != LAYERS:
            raise BlockError(f"BLOCK verify block is incomplete ({block.layers_done} of {LAYERS} layers)")
        if touch_order != "lane" or load_order != "lane":
            raise BlockError("BLOCK verify commit orders are fixed to the learning side (lane order)")
        if self.miss_mode == "optimistic" and not db.resolved:
            raise BlockError("BLOCK the optimistic verify forward was not resolved (read the forward flags first)")
        self._record_block(db, block.layers_done)
        self.stats.tokens += block.size
        fields = db.stacks.fields
        if db.host_loads:
            # E-H41a: worker 読込みが 0 件の block は D2H・host commit・lru.push を一切行わず GPU 完結の device_commits へ
            has_fn = getattr(self.defer_loads, "has_loaded", None) if self.defer_loads is not None else None
            if self.defer_loads is not None and callable(has_fn) and not has_fn():
                self.defer_loads.take_loaded(spare=getattr(self.resident, "_spare", None))
                if accepted > 0:
                    self.lru.touch_commit(fields["used_ids"].permute(1, 0, 2), accepted)
                    self.resident._order_sync = self._pull
                self.resident.end_reserve()
                self._block = None
                installed = 0
                self.device_commits += 1
            else:
                fresh = db.commit_host is None
                used_np, loads_np = self._fetch_commit_host(block, db)
                if fresh:
                    self._read("commit_routes")
                used_acc = used_np[:, :accepted, :].tolist() if accepted > 0 else []
                nz_l, nz_j, nz_k = (loads_np >= 0).nonzero()
                loads_sparse: dict[tuple[int, int], list[int]] = {}
                if len(nz_l):
                    nz_e = loads_np[nz_l, nz_j, nz_k].tolist()
                    for lv, jv, ev in zip(nz_l.tolist(), nz_j.tolist(), nz_e, strict=True):
                        loads_sparse.setdefault((jv, lv), []).append(ev)
                deferred_dma = False
                adopted_keys: list[Key] = []
                adopted_pinned: dict[Key, int] | None = None
                promote_all = False
                promote_keys: set[Key] | None = None
                set_batch = getattr(self.transfers, "set_table_batch", None) if self.transfers is not None else None
                if callable(set_batch):
                    set_batch(True, bulk_copy=False)
                try:
                    if self.defer_loads is not None:
                        # gpu_slots >= budget かつ固定 pinned pool 非同期 DMA 経路時は、不採用分の常駐 key も
                        # ドラフター裏の非同期 DMA で GPU へ昇格させ、RAM 段滞留（単一スレッド memcpy + 再 UVA 転送）を 0 にする
                        seg = getattr(self.transfers, "segment", None) if self.transfers is not None else None
                        promote_all = bool(seg is not None and seg.capacity >= self.resident.capacity)
                        if not promote_all:
                            accepted_keys: set[Key] = set()
                            if accepted > 0 and loads_sparse:
                                for (jv, lv), es in loads_sparse.items():
                                    if jv < accepted:
                                        for ev in es:
                                            accepted_keys.add((lv, ev))
                            promote_keys = accepted_keys
                        deferred_dma, adopted_keys, adopted_pinned = self._adopt_worker_loads(
                            update_lru=False, promote_keys=promote_keys, defer_await=True,
                        )
                    if self.transfers is not None and not deferred_dma:
                        self.transfers.await_all(host=True)
                    self._pending = []
                    installed = self.resident.commit_host_block_sparse(used_acc, loads_sparse, block.size, accepted)
                    if self.transfers is not None and adopted_keys and hasattr(self.transfers, "promote_free_rows"):
                        cand_keys = adopted_keys if promote_all else [k for k in adopted_keys if promote_keys is None or k in promote_keys]
                        has_floor = getattr(getattr(self.transfers, "segment", None), "min_per_layer", 0) > 0
                        if cand_keys or has_floor:
                            self.transfers.promote_free_rows(cand_keys, pinned_ptrs=adopted_pinned)
                            if not deferred_dma:
                                self.transfers.await_all(host=True)
                    self.resident.end_reserve()
                finally:
                    if callable(set_batch):
                        set_batch(False)
                self._block = None
                self.lru.push(self.resident)
                self._synced = self.resident.mutations
                self.host_commits += 1
        else:
            if accepted > 0:
                self.lru.touch_commit(fields["used_ids"].permute(1, 0, 2), accepted)
                self.resident._order_sync = self._pull  # host の並びは古い（並びに依る操作の前に device から戻す）
            self.resident.end_reserve()
            self._block = None
            installed = 0
            self.device_commits += 1
        self._dblock = None
        self._plan = None
        self._pending = []
        return installed

    def _adopt_worker_loads(self, *, update_lru: bool = True, promote_keys: set[Key] | None = None,
                            defer_await: bool = False) -> tuple[bool, list[Key], dict[Key, int] | None]:
        """E-H21 段 2 / E-H41a: worker がこの block で読んだ expert を、常駐の予備へ入れる（file を読み直さない。値は同じ bytes）。

        commit_block 直前は直後に `self.lru.push(self.resident)` で全 slot 表を上書きするため、`update_lru=False` で余分な `set_slots` を省く。
        `defer_await=True` かつ固定 pinned pool からの非同期 DMA 経路時は `await_all` を次 block 開始（drafter 完了後）まで遅延して並列化する。
        戻り値は (非同期 DMA 待ちを遅延したか, 取り込んだ key 列, pinned アドレス辞書)。
        """
        pinned_fn = getattr(self.defer_loads, "pinned_ptrs", None)
        pinned = pinned_fn() if callable(pinned_fn) else None
        loaded = self.defer_loads.take_loaded(spare=getattr(self.resident, "_spare", None))
        if not loaded:
            return False, [], None
        keys = [k for k, _ in loaded]
        inject = getattr(self.resident, "inject_values", None)
        if not callable(inject):
            raise BlockError("BLOCK worker loads need the file-backed dynamic cache (SourceDynamicResident)")
        inject(dict(loaded))
        transfers = self.transfers
        can_defer = bool(
            defer_await and pinned and transfers is not None and getattr(transfers.stage.lane, "is_async", False)
        )
        if transfers is not None and hasattr(transfers, "_adopt_promote_keys"):
            transfers._adopt_promote_keys = promote_keys
            transfers._adopt_pinned_ptrs = pinned if pinned else None
        try:
            self.resident.reserve_keys(keys)
            if update_lru:
                self.lru.set_slots([(k, self.resident.slot_of(k)) for k in keys])
            self._pending = list(keys)
            if transfers is not None and not can_defer:
                transfers.await_all(host=True)  # GPU 段へ置く予備の copy を commit の前に終える
        finally:
            if transfers is not None and hasattr(transfers, "_adopt_promote_keys"):
                transfers._adopt_promote_keys = None
                transfers._adopt_pinned_ptrs = None
        self._pending = []
        return can_defer, keys, pinned if pinned else None

    def discard_block(self) -> None:
        """block を捨てる（cache は変えない。観測は core と同じく残す）。"""
        block, db = self._open()
        if self.transfers is not None and self.transfers.has_pending:
            self.transfers.await_all(host=True)
        if self.defer_loads is not None:
            spare = getattr(self.resident, "_spare", None)
            for _key, data in self.defer_loads.take_loaded(spare=spare):  # 読んだ bytes は使わない（使い回しへ戻す）
                if spare is not None and len(spare) < 64 and data.base is None and data.flags.writeable:  # mmap の view は入れない
                    spare.append(data)
        self._record_block(db, block.layers_done)
        self.stats.tokens += db.size
        self.resident.end_reserve()
        self._block = None
        self._dblock = None
        self._plan = None
        self._pending = []

    def rejected_loads(self, k: int) -> tuple[Key, ...]:
        """E-H33 / E-H41a / E-H41c: 不採用 token（位置 k 以降）の読込み key を返す。`commit_block` と 1 回の D2H を共有する。"""
        block, db = self._open()
        if k >= block.size or not db.host_loads:
            return ()
        has_fn = getattr(self.defer_loads, "has_loaded", None) if self.defer_loads is not None else None
        if self.defer_loads is not None and callable(has_fn) and not has_fn():
            return ()
        self._read("commit_routes")
        _used_np, loads_np = self._fetch_commit_host(block, db)
        sub = loads_np[:block.layers_done, k:]
        if not (sub >= 0).any():
            return ()
        acc_sub = loads_np[:block.layers_done, :k]
        acc = {(layer, int(e)) for layer, layer_rows in enumerate(acc_sub.tolist()) for row in layer_rows for e in row if e >= 0}
        rej = {(layer, int(e)) for layer, layer_rows in enumerate(sub.tolist()) for row in layer_rows for e in row if e >= 0}
        return tuple(sorted(rej - acc))

    def block_layers(self) -> list[tuple[int, Any]]:
        """開いている block の層ごとの routing（host の `BlockRoute`）。投機の再 forward・観測に使う。

        積み場をまとめて host へ読み（項目ごとに 1 回）、host の tuple を作る。ids・weights は device の複製（次の block の
        再生で上書きされない）。
        """
        block, db = self._open()
        self._read("block_layers")
        fields = db.stacks.fields
        host = {name: t.to("cpu") for name, t in fields.items()}
        ids, weights = fields["ids"].clone(), fields["weights"].clone()
        out: list[tuple[int, Any]] = []
        for layer in range(block.layers_done):
            view = DeviceBlockRoute(**{name: t[layer] for name, t in host.items()})
            out.append((layer, dataclasses.replace(to_block_route(view), ids=ids[layer], weights=weights[layer])))
        return out


@dataclass(frozen=True)
class _ComputeRoute:
    """optimistic の方式で routed_moe へ渡す ids・weights（印の後の層は常駐の expert で代用した ids）。"""

    ids: Tensor
    weights: Tensor


def to_block_route(route: DeviceBlockRoute) -> BlockRoute:
    """device の 1 層の routing を host の `BlockRoute`（reference と同じ型・値）にする（host への読出しを含む）。"""
    n = int(route.ids.shape[0])
    rows = tuple(tuple(int(e) for e in row if e >= 0) for row in route.used_ids.tolist())
    return BlockRoute(
        ids=route.ids, weights=route.weights,
        added=tuple(int(v) for v in route.added.tolist()), dropped=tuple(float(v) for v in route.dropped.tolist()),
        forced=tuple(bool(v) for v in route.forced.tolist()), hits=tuple(int(v) for v in route.hits.tolist()),
        misses=tuple(int(v) for v in route.misses.tolist()),
        loads=tuple(int(e) for e in torch.nonzero(route.loads).flatten().tolist()),
        kept=tuple(sorted({e for row in rows for e in row})), used_out=tuple(int(v) for v in route.used_out.tolist()),
        refilled=tuple(int(v) for v in route.refilled.tolist()),
        token_loads=tuple(tuple(int(e) for e in row if e >= 0) for row in route.token_loads.tolist()),
        lanes=tuple(tuple(int(e) for e in row) for row in route.lanes.tolist()),
        lane_probs=tuple(tuple(float(p) for p in row) for row in route.lane_probs.double().tolist()),
        keep=tuple(tuple(bool(v) for v in row) for row in route.keep.tolist()),
        retention=tuple(float(v) for v in route.retention.tolist()), used=rows,
    ) if n else _empty_route()


def _empty_route() -> BlockRoute:
    raise BlockError("BLOCK a verify route has no tokens")


__all__ = ["MISS_MODES", "DeviceDynamicRouting", "Route", "to_block_route"]
