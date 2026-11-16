"""動的 cache の実行時の口（Executor から呼ぶ）。1 forward の層ごとの routing・読込み・観測を束ねる。

- 置き場は全層で共有する `DynamicResident`（容量 = P2T の slot 数、既定 5,500、LRU）。初期化は D1 の utility の順。
- 1 層の routing は `dynamic_route`（学習側 route_threshold と同じ式）で決め、読込みは `DynamicResident.admit_many` で行う。
- 観測（読込み数・byte・捨てた mass・救済・hit・miss）は token ごとに集計し、request の結果へ渡す。
- Backend の Protocol は変えない。`Route`（ids・weights）を作り、既存の `routed_moe` へそのまま渡す。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from vtrino_engine.backends.base import Route
from vtrino_engine.backends.reference.dynamic_route import dynamic_route
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.dynamic import DynamicResident, Key
from vtrino_engine.routed.dynamic_types import DynamicPolicy, Phase

LAYERS = 48
EXPERTS = 512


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
    """全層で共有する動的 cache の routing 口。Executor が層ごとに呼ぶ。"""

    def __init__(self, resident: DynamicResident, policy: DynamicPolicy, *, expert_bytes: int = 0) -> None:
        """置き場と方針を受ける。expert 1 個の bytes は観測の byte 計算に使う（0 は観測のみ）。"""
        if resident.layers != LAYERS or resident.experts != EXPERTS:
            raise BlockError("BLOCK dynamic routing requires 48 layers × 512 experts")
        self.resident = resident
        self.policy = policy
        self.expert_bytes = expert_bytes
        self.stats = DynamicStats()
        self._used: tuple[int, ...] = ()
        self._forward = DynamicStats()
        self._baseline = (resident.loads, resident.load_bytes, resident.evictions)
        self._forward_evictions = resident.evictions

    def start_request(self) -> None:
        """request の開始。checkpoint の再読込み・初期 pool も含めるため、prepare より前に呼ぶ。"""
        self.stats = DynamicStats()
        self._baseline = (self.resident.loads, self.resident.load_bytes, self.resident.evictions)

    def document(self) -> dict[str, Any]:
        """読込みは置き場の実 counter の request 差分、routing 値は本物の選択の集計を返す。"""
        doc = self.stats.document()
        loads, size, evictions = self._baseline
        doc.update(loaded_experts=self.resident.loads - loads, loaded_bytes=self.resident.load_bytes - size,
                   evictions=self.resident.evictions - evictions, routing_loaded_experts=self.stats.loads)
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

    def route_layer(self, layer: int, logits: torch.Tensor, phase: Phase) -> Route:
        """1 層の routing と読込み。戻りは既存の routed_moe に渡す Route（ids・weights）。

        順序: 使う常駐を LRU の末尾へ（touch）→ 不足分を読む（使う常駐は追い出さない）。
        decode は token 上限を層を跨いで使う（_used を更新）。prefill は chunk 単位（token 上限は使わない）。
        """
        resident = tuple(self.resident.resident_ids(layer))
        if phase == "decode":
            out = dynamic_route(logits, resident, self._used, self.policy, phase="decode")
            self._used = out.used_out
        else:
            out = dynamic_route(logits, resident, (0,) * logits.shape[0], self.policy, phase="prefill")
        kept_resident: list[Key] = [(layer, e) for e in out.kept if self.resident.contains((layer, e))]
        self.resident.touch(kept_resident)
        keys: list[Key] = [(layer, e) for e in out.loads]
        if keys:
            self.resident.admit_many(keys, protect=kept_resident)
        self.stats.add(layer, out, loaded_bytes=len(out.loads) * self.expert_bytes)
        self._forward.add(layer, out, loaded_bytes=len(out.loads) * self.expert_bytes)
        return Route(ids=out.ids, weights=out.weights)
