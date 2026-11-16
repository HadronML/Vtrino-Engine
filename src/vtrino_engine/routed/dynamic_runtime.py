"""動的 cache の実行時の口（Executor から呼ぶ）。torch 非依存。1 forward の層ごとの routing・読込み・観測を束ねる。

- 置き場は全層で共有する `DynamicResident`（容量 = P2T の slot 数、既定 5,500、LRU）。初期化は D1 の utility の順。
- 1 層の routing は注入された `route_fn`（reference は torch の `dynamic_route`、MLX は numpy の `dynamic_route`。
  式は同じ正本で、fixture で一致を検査する）で決め、読込みは `DynamicResident.admit_many` で行う。
- 観測（読込み数・byte・捨てた mass・救済・hit・miss）は token ごとに集計し、request の結果へ渡す。
- Backend の Protocol は変えない。`Route`（ids・weights）を作り、既存の `routed_moe` へそのまま渡す。

reference の `backends/reference/dynamic_runtime.py` は、この class に torch の routing 関数を渡すだけの薄い層になる。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from vtrino_engine.backends.base import Route
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.dynamic import DynamicResident, Key
from vtrino_engine.routed.dynamic_types import DynamicPolicy, Phase

LAYERS = 48
EXPERTS = 512

# routing 関数の形: (logits, 常駐の expert ID, 既使用数, 方針, phase=) → DynamicRoute（ids・weights の型は関数が決める）。
RouteFn = Callable[..., Any]


@dataclass
class DynamicStats:
    """1 request の動的 cache の観測（token・層で加算する）。byte は expert 1 個の bytes × 読込み数。"""

    loads: int = 0
    load_bytes: int = 0
    forced: int = 0
    hits: int = 0
    misses: int = 0
    dropped_mass: float = 0.0
    tokens: int = 0
    per_token_loads: list[int] = field(default_factory=list)
    per_layer_loads: list[int] = field(default_factory=lambda: [0] * LAYERS)
    evictions: int = 0
    forwards: list[dict[str, Any]] = field(default_factory=list)

    def add(self, layer: int, out: Any, *, loaded_bytes: int) -> None:
        """1 層ぶんの結果を加える（token ごとの値は tuple で届く）。"""
        self.loads += len(out.loads)
        self.load_bytes += loaded_bytes
        self.forced += sum(1 for f in out.forced if f)
        self.hits += sum(out.hits)
        self.misses += sum(out.misses)
        self.dropped_mass += sum(out.dropped)
        self.per_layer_loads[layer] += len(out.loads)
        if not self.per_token_loads:
            self.per_token_loads = [0] * len(out.added)
        self.per_token_loads = [a + b for a, b in zip(self.per_token_loads, out.added, strict=True)]

    def document(self) -> dict[str, Any]:
        """request の結果（x_vtrino）と log に出す数値（英語 log の元）。"""
        total = self.hits + self.misses
        return {
            "loaded_experts": self.loads,
            "loaded_bytes": self.load_bytes,
            "forced_top1": self.forced,
            "hit_rate": (self.hits / total) if total else 0.0,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "dropped_mass": self.dropped_mass,
            "tokens": self.tokens,
            "forwards": list(self.forwards),
        }


class DynamicRouting:
    """全層で共有する動的 cache の routing 口。Executor が層ごとに呼ぶ。

    読込みと計算の重なり（E-C2 の未実装項目）: `route_layer` は読込みを発行するだけで、完了は `await_loads` で待つ。
    `sync` は発行の直後に待つ（従来と同じ順序）。`overlap` は routed 計算の直前まで待たずに、その間の計算（shared
    expert）と読込みを重ねる。どちらも結果は同じ（読込みの値は同期でも非同期でも同じ bytes）。
    """

    def __init__(self, resident: DynamicResident, policy: DynamicPolicy, *, route_fn: RouteFn, expert_bytes: int = 0,
                 overlap: str = "sync", transfers: Any = None, reads: Callable[[], dict[str, int]] | None = None) -> None:
        """置き場と方針と routing 関数を受ける。expert 1 個の bytes は観測の byte 計算に使う（0 は観測のみ）。

        overlap は sync か overlap。transfers（`DeviceSlotMirror`）を与えると、読込みは device slot へ実際に発行される。
        None は CPU の bytes 置き場だけ（発行は無く、観測の async_copies は 0）。
        reads は backend の expert 単位の読みの累計（device_slot_reads・host_staged_reads・cpu_host_reads）。None なら観測に出さない。
        """
        if resident.layers != LAYERS or resident.experts != EXPERTS:
            raise BlockError("BLOCK dynamic routing requires 48 layers × 512 experts")
        if overlap not in ("sync", "overlap"):
            raise BlockError("BLOCK overlap mode must be sync or overlap")
        if not callable(route_fn):
            raise BlockError("BLOCK dynamic routing requires a route function")
        self.resident = resident
        self.policy = policy
        self._route_fn = route_fn
        self.expert_bytes = expert_bytes
        self.overlap_mode = overlap
        self.transfers = transfers
        self._reads = reads
        self._reads_base: dict[str, int] = {}
        # 観測: overlap_window_layers＝読込みの完了を routed 計算の直前まで遅らせた層の数（重なりの余地）。
        # async_copies＝実際に計算と並行して転送した件数（非同期 lane の発行数。CPU の代用では 0）。
        self.overlap_window_layers = 0
        self.async_copies = 0
        self._pending: list[Key] = []  # 発行済みで未完了の読込み（await_loads が完了させる）
        self.stats = DynamicStats()
        self._used: tuple[int, ...] = ()
        self._forward = DynamicStats()
        self._baseline = (resident.loads, resident.load_bytes, resident.evictions)
        self._forward_evictions = resident.evictions

    def start_request(self) -> None:
        """request の開始。checkpoint の再読込み・初期 pool も含めるため、prepare より前に呼ぶ。

        request 単位の観測（重なりの window・非同期発行の件数・expert 単位の読みの差分）もここで 0 に戻す。
        """
        self.stats = DynamicStats()
        self._baseline = (self.resident.loads, self.resident.load_bytes, self.resident.evictions)
        self.overlap_window_layers = 0
        self.async_copies = 0
        self._reads_base = self._reads() if self._reads is not None else {}

    def document(self) -> dict[str, Any]:
        """読込みは置き場の実 counter の request 差分、routing 値は本物の選択の集計を返す。

        overlap は読込みと計算の重なりの口の観測（mode は sync／overlap、overlapped は重ねた呼出し数）。
        reads（backend を与えた時だけ）は expert 単位の読みの request 差分: device slot を直接読んだ件数
        （device_slot_reads）と、host から staging し直した件数（host_staged_reads）、CPU 経路が host を読んだ件数（cpu_host_reads）。
        """
        doc = self.stats.document()
        loads, size, evictions = self._baseline
        doc.update(loaded_experts=self.resident.loads - loads, loaded_bytes=self.resident.load_bytes - size,
                   evictions=self.resident.evictions - evictions, routing_loaded_experts=self.stats.loads,
                   overlap=self.overlap_mode, overlap_window_layers=self.overlap_window_layers,
                   async_copies=self.async_copies)
        if self._reads is not None:
            now = self._reads()
            doc.update({k: now.get(k, 0) - self._reads_base.get(k, 0) for k in ("device_slot_reads", "host_staged_reads", "cpu_host_reads")})
        return doc

    def end_forward(self, phase: Phase) -> None:
        """token 列の routing 統計を確定する。prefill の読込み単位は chunk、decode は token。"""
        self._forward.evictions = self.resident.evictions - self._forward_evictions
        doc = self._forward.document()
        doc.pop("forwards")
        doc.update(phase=phase, per_token_loads=list(self._forward.per_token_loads),
                   per_layer_loads=list(self._forward.per_layer_loads))
        self.stats.forwards.append(doc)

    def resident_ids(self, layer: int) -> tuple[int, ...]:
        """層の常駐 expert（昇順）。"""
        return self.resident.resident_ids(layer)

    def begin_token(self, n: int) -> None:
        """1 forward の token 数（decode は 1）。token 上限の既使用数は層を跨いで保つため、ここで 0 に戻す。"""
        self._used = (0,) * n
        self.stats.per_token_loads = []
        self._forward = DynamicStats(tokens=n)
        self._forward_evictions = self.resident.evictions
        self.stats.tokens += n

    def route_layer(self, layer: int, logits: Any, phase: Phase) -> Route:
        """1 層の routing と読込み。戻りは既存の routed_moe に渡す Route（ids・weights）。

        順序: 前の層の読込みが残っていれば BLOCK（待たずに次の層へ進まない）→ 使う常駐を LRU の末尾へ（touch）
        → 不足分を読む（使う常駐は追い出さない）。読込みは置き場の hook（transfers があれば device slot への発行）で行う。
        sync は発行の直後に host が待つ。overlap は await_loads まで待たない（routed 計算の直前に待つ）。
        decode は token 上限を層を跨いで使う（_used を更新）。prefill は chunk 単位（token 上限は使わない）。
        """
        if self._pending:
            raise BlockError("BLOCK previous layer loads are not awaited (the next layer must not start before the wait)")
        resident = tuple(self.resident.resident_ids(layer))
        if phase == "decode":
            out = self._route_fn(logits, resident, self._used, self.policy, phase="decode")
            self._used = out.used_out
        else:
            out = self._route_fn(logits, resident, (0,) * logits.shape[0], self.policy, phase="prefill")
        kept_resident: list[Key] = [(layer, e) for e in out.kept if self.resident.contains((layer, e))]
        self.resident.touch(kept_resident)
        keys: list[Key] = [(layer, e) for e in out.loads]
        if keys:
            self.resident.admit_many(keys, protect=kept_resident)  # 発行は置き場の hook（device slot があれば copy を積む）
        self._pending = keys
        if self.overlap_mode == "sync":
            self.await_loads()
        self.stats.add(layer, out, loaded_bytes=len(out.loads) * self.expert_bytes)
        self._forward.add(layer, out, loaded_bytes=len(out.loads) * self.expert_bytes)
        return Route(ids=out.ids, weights=out.weights)

    def settle_placement(self) -> None:
        """置き場の入替え（初期配置・pool 切替え・checkpoint 復元）の後に呼ぶ。device slot の copy を host で全て完了させる。"""
        if self.transfers is not None:
            self.transfers.settle()
            self.async_copies = self.transfers.issued_async

    def await_loads(self, *, host: bool | None = None) -> None:
        """発行済みの読込みの完了を待つ。overlap の層は routed 計算の直前まで遅らせた分を window として数える。

        sync は route_layer の直後に host が待つ（host=True）。overlap は routed 計算の直前に計算 stream だけが待つ
        （host=False）。host を省略すると overlap_mode から決める。待った後は未完了が残らない。
        """
        wait_host = (self.overlap_mode == "sync") if host is None else host
        if self._pending and self.overlap_mode == "overlap":
            self.overlap_window_layers += 1
            if self.transfers is not None and getattr(self.transfers.stage.lane, "is_async", False):
                self.async_copies += len(self._pending)  # 非同期 lane で計算と並行させて発行した件数（CPU の代用は 0）
        if self.transfers is not None:
            self.transfers.await_all(host=wait_host)
        self._pending = []
