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
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from vtrino_engine.backends.base import Route
from vtrino_engine.backends.reference.dynamic_block_route import block_route as _torch_block_route
from vtrino_engine.backends.reference.dynamic_route import dynamic_route as _torch_route
from vtrino_engine.backends.torch_device.device_routing import (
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


@dataclass(frozen=True)
class _HostRow:
    """document の再生で `DynamicStats.add` に渡す 1 層の値（host の tuple）。"""

    loads: tuple[int, ...]
    forced: tuple[bool, ...]
    hits: tuple[int, ...]
    misses: tuple[int, ...]
    dropped: tuple[float, ...]
    refilled: tuple[int, ...]
    added: tuple[int, ...]


@dataclass(frozen=True)
class _CommitRoute:
    """host の commit（core の `commit_block`）が読む 1 層の値（token ごとの使用と読込み）。"""

    used: tuple[tuple[int, ...], ...]
    token_loads: tuple[tuple[int, ...], ...]


@dataclass
class _DeviceBlock:
    """開いている検証 block の device 側の状態。"""

    size: int
    semantics: str
    count_forced_in_used: bool
    used: Tensor
    poison: Tensor
    routes: list[DeviceBlockRoute] = field(default_factory=list)
    host_loads: bool = False  # check の方式で読込みのあった層があったか（host が予備を置いた）
    resolved: bool = False  # optimistic の方式で forward 末の印を読んだか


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
        self.stats = _Recorder(self._records)  # type: ignore[assignment]
        self._forward = _Sink()  # type: ignore[assignment]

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
        rows = self._materialize_rows()
        stats = _core.DynamicStats()
        forward = _core.DynamicStats()
        for rec in self._records:
            if rec[0] == "begin":
                stats.per_token_loads = []
                forward = _core.DynamicStats(tokens=rec[1])
                stats.tokens += rec[1]
            elif rec[0] == "add":
                _, layer, out, loaded = rec
                if isinstance(out, DeviceBlockRoute):
                    out = rows[id(out)]
                    loaded = len(out.loads) * self.expert_bytes
                stats.add(layer, out, loaded_bytes=loaded)
                forward.add(layer, out, loaded_bytes=loaded)
            else:
                _, phase, evictions = rec
                forward.evictions = evictions
                doc = forward.document()
                doc.pop("forwards")
                doc.update(phase=phase, per_token_loads=list(forward.per_token_loads), per_layer_loads=list(forward.per_layer_loads))
                stats.forwards.append(doc)
        return stats

    def _materialize_rows(self) -> dict[int, _HostRow]:
        """記録の device の値を 1 回の読出しで host の tuple にする（層ごとの値を 1 本の int64 に詰める）。"""
        routes = [rec[2] for rec in self._records if rec[0] == "add" and isinstance(rec[2], DeviceBlockRoute)]
        if not routes:
            return {}
        parts = []
        for r in routes:
            parts.append(torch.cat([r.loads.to(torch.int64), r.forced.to(torch.int64), r.hits, r.misses, r.refilled, r.added,
                                    r.dropped.view(torch.int32).to(torch.int64)]))
        flat = torch.cat(parts).to("cpu")
        self.host_reads["document"] += 1
        out: dict[int, _HostRow] = {}
        at = 0
        for r in routes:
            n = int(r.ids.shape[0])
            width = 512 + 6 * n
            v = flat[at:at + width]
            at += width
            seg = [v[512 + i * n: 512 + (i + 1) * n] for i in range(6)]
            dropped = seg[5].to(torch.int32).view(torch.float32)
            out[id(r)] = _HostRow(
                loads=tuple(int(e) for e in torch.nonzero(v[:512]).flatten().tolist()),
                forced=tuple(bool(x) for x in seg[0].tolist()), hits=tuple(int(x) for x in seg[1].tolist()),
                misses=tuple(int(x) for x in seg[2].tolist()), refilled=tuple(int(x) for x in seg[3].tolist()),
                added=tuple(int(x) for x in seg[4].tolist()), dropped=tuple(float(x) for x in dropped.tolist()),
            )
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
        self._block = _core._OpenBlock(size=size, semantics=semantics, used=(0,) * size, count_forced_in_used=count_forced_in_used)
        self._forward_evictions = self.resident.evictions
        self._dblock = _DeviceBlock(size=size, semantics=semantics, count_forced_in_used=count_forced_in_used,
                                    used=torch.zeros(size, dtype=torch.int64, device=self.device),
                                    poison=torch.full((), -1, dtype=torch.int64, device=self.device))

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

    def route_block_layer(self, layer: int, inputs: Any) -> Any:
        """検証 block の 1 層（device の routing）。戻りは routed_moe へ渡す ids・weights を持つ `DeviceBlockRoute`。"""
        block, db = self._open()
        if layer != block.layers_done:
            raise BlockError(f"BLOCK verify layers must run in order: expected {block.layers_done}, got {layer}")
        if not isinstance(inputs, Tensor):
            raise BlockError("BLOCK device routing takes raw router logits (the (lanes, probs) replay is host-only)")
        route = device_block_route(inputs, resident_row=self.lru.resident[layer], used=db.used, policy=self.policy,
                                   semantics=db.semantics, count_forced_in_used=db.count_forced_in_used, errors=self.errors)
        db.used = route.used_out
        db.routes.append(route)
        block.layers_done += 1
        if self.optimistic_now:
            # 読込みの要る最初の層を印にする。印の後の層の計算は捨てるので、routed は常駐の expert（層の最小 ID）で代用する。
            db.poison = torch.where((db.poison < 0) & (route.n_loads > 0), layer, db.poison)
            anchor = self.lru.resident[layer].to(torch.int32).argmax().to(torch.int64)
            ids = torch.where(db.poison >= 0, anchor, route.ids)
            return _ComputeRoute(ids=ids, weights=route.weights)
        n = int(route.n_loads.to("cpu"))
        self._read("layer_checks")
        if n:
            keys: list[Key] = [(layer, int(e)) for e in torch.nonzero(route.loads).flatten().to("cpu").tolist()]
            self._read("load_keys")
            self.resident.reserve_keys(keys)  # 置き場の hook が bytes を予備の slot へ発行する（device slot なら copy）
            self.lru.set_slots([(k, self.resident.slot_of(k)) for k in keys])
            self._pending = list(keys)
            db.host_loads = True
        return route

    def forward_flags(self) -> Tensor | None:
        """forward の終わりに 1 回だけ読む device の値（[poison, errors]）。block が開いていなければ None。"""
        if self._dblock is None:
            return None
        return torch.stack([self._dblock.poison, self.errors])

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

    def _record_block(self, db: _DeviceBlock) -> None:
        """block の観測を記録へ積む（core では route_block_layer の時点で積む。block の中に host の記録は挟まらない）。"""
        self._records.append(("begin", db.size))
        for layer, route in enumerate(db.routes):
            self._records.append(("add", layer, route, 0))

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
        self._record_block(db)
        self.stats.tokens += block.size
        if db.host_loads:
            stacked = torch.cat([torch.stack([r.used_ids for r in db.routes]).reshape(-1),
                                 torch.stack([r.token_loads for r in db.routes]).reshape(-1)]).to("cpu")
            self._read("commit_routes")
            lmax = int(db.routes[0].token_loads.shape[1])
            n = block.size
            used_part = stacked[: LAYERS * n * TOP].reshape(LAYERS, n, TOP).tolist()
            loads_part = stacked[LAYERS * n * TOP:].reshape(LAYERS, n, lmax).tolist()
            block.routes = [
                _CommitRoute(used=tuple(tuple(e for e in row if e >= 0) for row in used_part[layer]),
                             token_loads=tuple(tuple(e for e in row if e >= 0) for row in loads_part[layer]))
                for layer in range(LAYERS)
            ]
            installed = super().commit_block(accepted)
            self.lru.push(self.resident)
            self._synced = self.resident.mutations
            self.host_commits += 1
        else:
            if accepted > 0:
                self.lru.touch_commit(torch.stack([r.used_ids for r in db.routes], dim=1), accepted)
                self.resident._order_sync = self._pull  # host の並びは古い（並びに依る操作の前に device から戻す）
            self.resident.end_reserve()
            self._block = None
            installed = 0
            self.device_commits += 1
        self._dblock = None
        self._pending = []
        return installed

    def discard_block(self) -> None:
        """block を捨てる（cache は変えない。観測は core と同じく残す）。"""
        _block, db = self._open()
        self._record_block(db)
        self.stats.tokens += db.size
        self.resident.end_reserve()
        self._block = None
        self._dblock = None
        self._pending = []

    def block_layers(self) -> list[tuple[int, Any]]:
        """開いている block の層ごとの routing（host の `BlockRoute`、1 回の読出し）。投機の再 forward・観測に使う。"""
        _block, db = self._open()
        self._read("block_layers")
        return [(layer, to_block_route(route)) for layer, route in enumerate(db.routes)]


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
