"""動的 cache の実行時の口（Executor から呼ぶ）。torch 非依存。1 forward の層ごとの routing・読込み・観測を束ねる。

- 置き場は全層で共有する `DynamicResident`（容量 = P2T の slot 数、既定 5,500、LRU）。初期化は D1 の utility の順。
- 1 層の routing は注入された `route_fn`（reference は torch の `dynamic_route`、MLX は numpy の `dynamic_route`。
  式は同じ正本で、fixture で一致を検査する）で決め、読込みは `DynamicResident.admit_many` で行う。
- 観測（読込み数・byte・捨てた mass・救済・hit・miss）は token ごとに集計し、request の結果へ渡す。
- Backend の Protocol は変えない。`Route`（ids・weights）を作り、既存の `routed_moe` へそのまま渡す。

reference の `backends/reference/dynamic_runtime.py` は、この class に torch の routing 関数を渡すだけの薄い層になる。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from vtrino_engine.backends.base import Route
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.dynamic import DynamicResident, Key
from vtrino_engine.routed.dynamic_types import DynamicPolicy, Phase

LAYERS = 48
EXPERTS = 512
TOP = 10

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
    refilled: int = 0
    tokens: int = 0
    per_token_loads: list[int] = field(default_factory=list)
    per_layer_loads: list[int] = field(default_factory=lambda: [0] * LAYERS)
    evictions: int = 0
    forwards: list[dict[str, Any]] = field(default_factory=list)

    def add(self, layer: int, out: Any, *, loaded_bytes: int) -> None:
        """1 層ぶんの結果を加える（token ごとの値は tuple、または GPU prefill 集計サマリで届く）。"""
        n_loads = len(out.loads)
        self.loads += n_loads
        self.load_bytes += loaded_bytes
        if getattr(out, "is_summary", False):
            self.forced += out.forced_sum
            self.hits += out.hits_sum
            self.misses += out.misses_sum
            self.dropped_mass += out.dropped_sum
            self.refilled += out.refilled_sum
            self.per_layer_loads[layer] += n_loads
            if not self.per_token_loads:
                self.per_token_loads = [0] * out.n_tokens
            elif len(self.per_token_loads) != out.n_tokens:
                raise ValueError("per_token_loads length mismatch")
            return
        self.forced += sum(out.forced)
        self.hits += sum(out.hits)
        self.misses += sum(out.misses)
        self.dropped_mass += sum(out.dropped)
        self.refilled += sum(out.refilled)
        self.per_layer_loads[layer] += n_loads
        added = out.added
        ptl = self.per_token_loads
        if not ptl:
            self.per_token_loads = list(added)
        else:
            if len(ptl) != len(added):
                raise ValueError("per_token_loads length mismatch")
            for idx, val in enumerate(added):
                ptl[idx] += val

    def document(self) -> dict[str, Any]:
        """request の結果（x_vtrino）と log に出す数値（英語 log の元）。

        refilled_lanes は refill で元の top-10 の外から選び直して計算に使った lane の数（drop は 0）。
        dropped_mass は元の top-10 の正規化 mass のうち使えなかった（refill では置き換えた）分の合計。
        """
        total = self.hits + self.misses
        by_phase: dict[str, dict[str, Any]] = {}
        for f in self.forwards:  # A29 後の速さの測定: 読込みを prefill と decode（検証 block を含む）に分けて見る
            row = by_phase.setdefault(str(f["phase"]), {"forwards": 0, "tokens": 0, "loaded_experts": 0, "loaded_bytes": 0,
                                                        "hits": 0, "misses": 0, "dropped_mass": 0.0})
            row["forwards"] += 1
            for key in ("tokens", "loaded_experts", "loaded_bytes", "hits", "misses", "dropped_mass"):
                row[key] += f[key]
        return {
            "by_phase": by_phase,
            "loaded_experts": self.loads,
            "loaded_bytes": self.load_bytes,
            "forced_top1": self.forced,
            "hit_rate": (self.hits / total) if total else 0.0,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "dropped_mass": self.dropped_mass,
            "refilled_lanes": self.refilled,
            "tokens": self.tokens,
            "forwards": list(self.forwards),
        }


@dataclass
class _OpenBlock:
    """開いている検証 block の状態（層の進み・token の既使用数・採用の検査用の結果）。"""

    size: int
    semantics: str
    used: tuple[int, ...]
    count_forced_in_used: bool = True
    layers_done: int = 0
    routes: list[Any] = field(default_factory=list)  # 層ごとの BlockRoute（block 末の反映に使う）


class DynamicRouting:
    """全層で共有する動的 cache の routing 口。Executor が層ごとに呼ぶ。

    読込みと計算の重なり（E-C2 の未実装項目）: `route_layer` は読込みを発行するだけで、完了は `await_loads` で待つ。
    `sync` は発行の直後に待つ（従来と同じ順序）。`overlap` は routed 計算の直前まで待たずに、その間の計算（shared
    expert）と読込みを重ねる。どちらも結果は同じ（読込みの値は同期でも非同期でも同じ bytes）。
    """

    def __init__(self, resident: DynamicResident, policy: DynamicPolicy, *, route_fn: RouteFn, expert_bytes: int = 0,
                 overlap: str = "sync", transfers: Any = None, reads: Callable[[], dict[str, int]] | None = None,
                 block_route_fn: RouteFn | None = None) -> None:
        """置き場と方針と routing 関数を受ける。expert 1 個の bytes は観測の byte 計算に使う（0 は観測のみ）。

        overlap は sync か overlap。transfers（`DeviceSlotMirror`）を与えると、読込みは device slot へ実際に発行される。
        None は CPU の bytes 置き場だけ（発行は無く、観測の async_copies は 0）。
        reads は backend の expert 単位の読みの累計（device_slot_reads・host_staged_reads・cpu_host_reads）。None なら観測に出さない。
        block_route_fn は検証 block（多 token）の routing 関数（plan を作る式の正本）。None なら検証 block は BLOCK。
        """
        if resident.layers != LAYERS or resident.experts != EXPERTS:
            raise BlockError("BLOCK dynamic routing requires 48 layers × 512 experts")
        if overlap not in ("sync", "overlap"):
            raise BlockError("BLOCK overlap mode must be sync or overlap")
        if not callable(route_fn):
            raise BlockError("BLOCK dynamic routing requires a route function")
        if block_route_fn is not None and not callable(block_route_fn):
            raise BlockError("BLOCK verify routing function must be callable")
        self.resident = resident
        self.policy = policy
        self._cached_policy: DynamicPolicy | None = policy
        self._layer_policies: tuple[DynamicPolicy, ...] = tuple(policy.for_layer(l_idx) for l_idx in range(LAYERS))
        self._route_fn = route_fn
        self._block_route_fn = block_route_fn
        self._block: _OpenBlock | None = None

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
        self._deferred_admit: tuple[int, frozenset[int], Any, Any] | None = None  # E-H42b: (layer, loads, finish_fn, cancel_fn)
        self._deferred_reserve: tuple[int, frozenset[int], Any, Any] | None = None  # MLX verify 分割 overlap 用
        self.stats = DynamicStats()
        self._used: tuple[int, ...] = ()
        self._forward = DynamicStats()
        self._baseline = (resident.loads, resident.load_bytes, resident.evictions)
        self._forward_evictions = resident.evictions
        self._prefetch_last = LAYERS  # 先読みを出した最後の層（層が戻れば新しい forward）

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
        policy_doc: dict[str, Any] = {"threshold": self.policy.threshold, "token_cap": self.policy.token_cap,
                                      "layer_cap": self.policy.layer_cap, "prefill_cap": self.policy.prefill_cap}
        if self.policy.layer_thresholds is not None:
            policy_doc["layer_thresholds"] = list(self.policy.layer_thresholds)
        doc.update(loaded_experts=self.resident.loads - loads, loaded_bytes=self.resident.load_bytes - size,
                   evictions=self.resident.evictions - evictions, routing_loaded_experts=self.stats.loads,
                   overlap=self.overlap_mode, overlap_window_layers=self.overlap_window_layers,
                   async_copies=self.async_copies, selection=self.policy.selection, policy=policy_doc)
        if self._reads is not None:
            now = self._reads()
            doc.update({k: now.get(k, 0) - self._reads_base.get(k, 0) for k in ("device_slot_reads", "host_staged_reads", "cpu_host_reads")})
        prefetcher = getattr(self.resident, "prefetcher", None)
        if prefetcher is not None:  # E-H18 D2（on の時だけ。process の累計: 出した・使われた・捨てた件数）
            doc["prefetch_process_total"] = dict(prefetcher.stats)
        return doc

    def end_forward(self, phase: Phase) -> None:
        """token 列の routing 統計を確定する。prefill の読込み単位は chunk、decode は token。"""
        self._forward.evictions = self.resident.evictions - self._forward_evictions
        doc = self._forward.document()
        doc.pop("forwards")
        doc.pop("by_phase")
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

    def prefetch_candidates(self, layer: int, candidates: Sequence[int]) -> int:
        """GPU 側で抽出済みの次層先読み候補 ID 列をそのまま先読みキューへ発行する（CPU softmax/sort ゼロ）。"""
        prefetcher = getattr(self.resident, "prefetcher", None)
        if prefetcher is None:
            return 0
        if layer <= self._prefetch_last:
            prefetcher.clear()
        self._prefetch_last = layer
        prefetcher.drop_below(layer)
        if not candidates:
            return 0
        res_mask = self.resident.resident_mask(layer)
        keys = [(layer, int(e)) for e in candidates if 0 <= int(e) < EXPERTS and not res_mask[int(e)]]
        if not keys:
            return 0
        return int(prefetcher.hint(keys))

    def prefetch_hint(self, layer: int, logits: Any, *, per_row: int = 4, threshold_scale: float = 1.0) -> int:
        """層 layer の読込みを予測して先読みを出す（E-H18 D2）。logits は予測の router の出力（FP64 の numpy [token, 512]）。

        各 token の上位 10 のうち、full-512 softmax の確率が閾値以上で、常駐にも予備にも無いものを、確率の高い順に per_row 個まで。
        cache の状態と routing の結果は変えない（先読みは読む順番のヒントだけ。外れは捨てる）。発行した件数を返す。
        置き場が先読みを持たない時は何もしない。layer より前の層の先読みは捨てる。
        """
        prefetcher = getattr(self.resident, "prefetcher", None)
        if prefetcher is None:
            return 0
        if layer <= self._prefetch_last:
            prefetcher.clear()  # 新しい forward（層が戻った）: 前の forward の使われなかった先読みを捨てる
        self._prefetch_last = layer
        prefetcher.drop_below(layer)
        rows = np.asarray(logits, dtype=np.float32)
        if rows.ndim != 2 or rows.shape[1] != EXPERTS:
            raise BlockError("BLOCK prefetch logits must be [tokens, 512]")
        r_idx = np.arange(rows.shape[0], dtype=np.intp)[:, None]
        part = np.argpartition(rows, -TOP, axis=1)[:, -TOP:]
        part_vals = rows[r_idx, part]
        row_max = part_vals.max(axis=1, keepdims=True)
        exp_sum = np.exp(rows - row_max).sum(axis=1, keepdims=True)
        part_probs = np.exp(part_vals - row_max) / exp_sum
        ord_desc = np.argsort(-part_vals, axis=1)
        top = part[r_idx, ord_desc]
        top_probs = part_probs[r_idx, ord_desc]
        keys: list[Key] = []
        seen: set[Key] = set()
        layer_thr = self.policy.threshold_for(layer) * threshold_scale
        flat_res = getattr(self.resident, "_flat_res", None)
        reserve = getattr(self.resident, "_reserve", None)
        base = layer * EXPERTS
        top_list = top.tolist()
        prob_list = top_probs.tolist()
        for r in range(rows.shape[0]):
            taken = 0
            for e_raw, prob_v in zip(top_list[r], prob_list[r], strict=True):
                if taken >= per_row or prob_v < layer_thr:
                    break
                e = int(e_raw)
                key = (layer, e)
                if flat_res is not None and reserve is not None:
                    if flat_res[base + e] or key in reserve:
                        continue
                elif self.resident.present(key):
                    continue
                taken += 1
                if key not in seen:
                    seen.add(key)
                    keys.append(key)
        return int(prefetcher.hint(keys))

    def policy_for(self, layer: int) -> DynamicPolicy:
        """層 layer に適用される実効 `DynamicPolicy` を返す（層ごとキャッシュ）。"""
        return self._policy_for(layer)

    def _policy_for(self, layer: int) -> DynamicPolicy:
        if self._cached_policy is not self.policy:
            self._cached_policy = self.policy
            self._layer_policies = tuple(self.policy.for_layer(l_idx) for l_idx in range(LAYERS))
        return self._layer_policies[layer]

    def route_layer(self, layer: int, logits: Any, phase: Phase, *, defer_admit: bool = False) -> Route:
        """1 層の routing と読込み。戻りは既存の routed_moe に渡す Route（ids・weights）。

        順序: 前の層の読込みが残っていれば BLOCK（待たずに次の層へ進まない）→ 使う常駐を LRU の末尾へ（touch）
        → 不足分を読む（使う常駐は追い出さない）。読込みは置き場の hook（transfers があれば device slot への発行）で行う。
        sync は発行の直後に host が待つ。overlap は await_loads まで待たない（routed 計算の直前に待つ）。
        decode は token 上限を層を跨いで使う（_used を更新）。prefill は chunk 単位（token 上限は使わない）。
        検証 block の最中は即時反映の口を使わない（block 末の commit_block で反映する）。
        """
        if self._block is not None:
            raise BlockError("BLOCK a verify block is open (use route_block_layer; the immediate route is not allowed)")
        if self._pending or self._deferred_admit is not None:
            raise BlockError("BLOCK previous layer loads are not awaited (the next layer must not start before the wait)")
        resident = tuple(self.resident.resident_ids(layer))
        layer_policy = self._policy_for(layer)
        if phase == "decode":
            out = self._route_fn(logits, resident, self._used, layer_policy, phase="decode")
            self._used = out.used_out
        else:
            out = self._route_fn(logits, resident, (0,) * logits.shape[0], layer_policy, phase="prefill")
        kept_resident: list[Key] = [(layer, e) for e in out.kept if self.resident.contains((layer, e))]
        self.resident.touch(kept_resident)
        keys: list[Key] = [(layer, e) for e in out.loads]
        if keys:
            begin_async = getattr(self.resident, "begin_admit_async", None)
            if (defer_admit and phase == "prefill" and callable(begin_async)
                    and getattr(self.resident, "_read_pool", None) is not None):
                # E-H42b / MLX prefill: NVMe 読込を背景 thread で先行開始し、shared_expert＋常駐 routed_moe 計算と重ねる
                finish_fn, cancel_fn = begin_async(keys, protect=kept_resident)
                self._deferred_admit = (layer, frozenset(out.loads), finish_fn, cancel_fn)
            else:
                self.resident.admit_many(keys, protect=kept_resident)  # 発行は置き場の hook（device slot があれば copy を積む）
        self._pending = keys
        if self.overlap_mode == "sync" and self._deferred_admit is None:
            self.await_loads()
        self.stats.add(layer, out, loaded_bytes=len(out.loads) * self.expert_bytes)
        self._forward.add(layer, out, loaded_bytes=len(out.loads) * self.expert_bytes)
        return Route(ids=out.ids, weights=out.weights)

    def route_prefill_layer_precomputed(self, layer: int, out: Any, *, defer_admit: bool = False) -> Route:
        """GPU 等で厳密計算済みの prefill routing 結果を 1 層として登録し、欠損読込を発行する。"""
        if self._block is not None:
            raise BlockError("BLOCK a verify block is open (use route_block_layer; the immediate route is not allowed)")
        if self._pending or self._deferred_admit is not None:
            raise BlockError("BLOCK previous layer loads are not awaited (the next layer must not start before the wait)")
        mask_fn = getattr(self.resident, "resident_mask", None)
        if callable(mask_fn):
            res_mask = mask_fn(layer)
            kept_resident: list[Key] = [(layer, e) for e in out.kept if res_mask[e]]
        else:
            kept_resident = [(layer, e) for e in out.kept if self.resident.contains((layer, e))]
        self.resident.touch(kept_resident)
        keys: list[Key] = [(layer, e) for e in out.loads]
        if keys:
            begin_async = getattr(self.resident, "begin_admit_async", None)
            if (defer_admit and callable(begin_async)
                    and getattr(self.resident, "_read_pool", None) is not None):
                finish_fn, cancel_fn = begin_async(keys, protect=kept_resident)
                self._deferred_admit = (layer, frozenset(out.loads), finish_fn, cancel_fn)
            else:
                self.resident.admit_many(keys, protect=kept_resident)
        self._pending = keys
        if self.overlap_mode == "sync" and self._deferred_admit is None:
            self.await_loads()
        self.stats.add(layer, out, loaded_bytes=len(out.loads) * self.expert_bytes)
        self._forward.add(layer, out, loaded_bytes=len(out.loads) * self.expert_bytes)
        return Route(ids=out.ids, weights=out.weights)

    def pending_prefill_loads(self, layer: int) -> frozenset[int]:
        """E-H42b: 層 layer で背景 NVMe 読込中の expert ID 集合を返す（無ければ空集合）。"""
        da = self._deferred_admit
        if da is not None and da[0] == layer:
            return da[1]
        return frozenset()

    def finish_deferred_admit(self) -> None:
        """E-H42b: 背景 NVMe 読込を完了してキャッシュへ登録し、必要な GPU 転送待ちまで終わらせる。"""
        da = self._deferred_admit
        if da is None:
            return
        self._deferred_admit = None
        _layer, _loads, finish_fn, _cancel_fn = da
        finish_fn()
        self.await_loads()

    def cancel_deferred_admit(self) -> None:
        """E-H42b: 例外発生時に背景 NVMe 読込を安全にキャンセルし、未完了状態を片付ける。"""
        da = self._deferred_admit
        if da is not None:
            self._deferred_admit = None
            da[3]()
            self._pending = []

    # --- 検証 block（多 token の検証 forward）-----------------------------------------------------

    def begin_block(self, size: int, *, semantics: str, count_forced_in_used: bool = True) -> None:
        """検証 block を開く。size は block の token 数（予備 slot の上限は (token_cap + 48) × size）。

        count_forced_in_used は、全廃棄の救済 top-1 を token の既使用数（token 上限）に数えるか。
        既定 True は decode（`decode_route`）と同じ Engine の規則。False は学習側 `block_replay` と同じ規則
        （救済は上限に数えない）で、学習側との比較の検査にだけ使う。

        block 中は cache を変えず、読込みは予備 slot へ置く（`route_block_layer`）。block 末の反映は `commit_block`。
        開いたまま次の block は BLOCK。device slot の発行（transfers）を持つ置き場では未対応（BLOCK）。
        """
        if self._block_route_fn is None:
            raise BlockError("BLOCK verify routing is not configured for this dynamic routing")
        if self._block is not None:
            raise BlockError("BLOCK a verify block is already open (commit or discard it first)")
        if self._pending or self._deferred_reserve is not None:
            raise BlockError("BLOCK previous layer loads are not awaited (a verify block must not start mid-layer)")
        if type(size) is not int or size < 1:
            raise BlockError("BLOCK verify block size must be a positive integer")
        if semantics not in ("union", "causal"):
            raise BlockError("BLOCK verify semantics must be union or causal")
        limit = (self.policy.token_cap + LAYERS) * size
        self.resident.begin_reserve(limit)
        self._block = _OpenBlock(size=size, semantics=semantics, used=(0,) * size,
                                 count_forced_in_used=count_forced_in_used)
        self._forward = DynamicStats(tokens=size)
        self._forward_evictions = self.resident.evictions
        self.stats.per_token_loads = []  # begin_token と同じ: 前の forward の token 長を持ち越さない
        self.stats.tokens += size

    def block_size(self) -> int:
        """開いている block の token 数。開いていなければ BLOCK。"""
        if self._block is None:
            raise BlockError("BLOCK no verify block is open")
        return self._block.size

    def block_used(self) -> tuple[int, ...]:
        """開いている block の各 token の既使用読込数を返す。"""
        if self._block is None:
            raise BlockError("BLOCK no verify block is open")
        return self._block.used

    def block_semantics(self) -> str:
        """開いている block の semantics（union / causal）を返す。"""
        if self._block is None:
            raise BlockError("BLOCK no verify block is open")
        return self._block.semantics

    def block_count_forced(self) -> bool:
        """開いている block の `count_forced_in_used` を返す。"""
        if self._block is None:
            raise BlockError("BLOCK no verify block is open")
        return self._block.count_forced_in_used

    def _finish_block_layer(
        self,
        block: _OpenBlock,
        layer: int,
        plan_out: Any,
        loads: list[Key],
        *,
        defer_reserve: bool,
    ) -> Any:
        if loads:
            begin_async = getattr(self.resident, "begin_reserve_async", None)
            if defer_reserve and callable(begin_async) and getattr(self.resident, "_read_pool", None) is not None:
                finish_fn, cancel_fn = begin_async(loads)
                self._deferred_reserve = (layer, frozenset(e for _l, e in loads), finish_fn, cancel_fn)
            else:
                self.resident.reserve_keys(loads)
        self._pending = list(loads)  # 予備の発行（device slot の copy）。await_block_loads が完了させる
        block.used = plan_out.used_out
        block.routes.append(plan_out)
        block.layers_done += 1
        self.stats.add(layer, plan_out, loaded_bytes=len(loads) * self.expert_bytes)
        self._forward.add(layer, plan_out, loaded_bytes=len(loads) * self.expert_bytes)
        return plan_out

    def route_block_layer_precomputed(self, layer: int, plan_out: Any, *, defer_reserve: bool = False) -> Any:
        """GPU 等で厳密計算済みの `BlockRoute`（`plan_out`）を検証 block の 1 層として登録し、欠損読込を発行する。"""
        block = self._block
        if block is None:
            raise BlockError("BLOCK no verify block is open")
        if self._deferred_reserve is not None:
            raise BlockError("BLOCK previous layer deferred reserve is not finished")
        if layer != block.layers_done:
            raise BlockError(f"BLOCK verify layers must run in order: expected {block.layers_done}, got {layer}")
        mask_fn = getattr(self.resident, "resident_mask", None)
        if callable(mask_fn):
            res_mask = mask_fn(layer)
            loads = [(layer, e) for e in plan_out.loads if not res_mask[e]]
        else:
            loads = [(layer, e) for e in plan_out.loads if not self.resident.contains((layer, e))]
        return self._finish_block_layer(block, layer, plan_out, loads, defer_reserve=defer_reserve)

    def route_block_layer(self, layer: int, inputs: Any, *, defer_reserve: bool = False) -> Any:
        """検証 block の 1 層ぶん。inputs は raw logits（token×512、mask 前）か、(lanes, probs) の組（token×10）。

        logits の時は routing 関数（torch の `block_route`）が lane と確率を作る。組の時はそのまま使う（検査用）。
        順序: 層は 0 から昇順に 1 回ずつ（飛び・重複は BLOCK）。使う常駐は cache に既にある lane の判定だけ行い、
        cache は変えない（LRU は block 末）。戻りは `BlockRoute`（routed_moe へ渡す ids・weights を含む）。
        """
        block = self._block
        if block is None:
            raise BlockError("BLOCK no verify block is open")
        if self._deferred_reserve is not None:
            raise BlockError("BLOCK previous layer deferred reserve is not finished")
        if layer != block.layers_done:
            raise BlockError(f"BLOCK verify layers must run in order: expected {block.layers_done}, got {layer}")
        route_fn = self._block_route_fn
        if route_fn is None:
            raise BlockError("BLOCK verify routing is not configured for this dynamic routing")
        layer_policy = self._policy_for(layer)
        mask_fn = getattr(self.resident, "resident_mask", None)
        if getattr(route_fn, "_accepts_resident_mask", False) and callable(mask_fn):
            res_mask = mask_fn(layer)
            plan_out = route_fn(
                inputs, (), block.used, layer_policy,
                semantics=block.semantics, count_forced_in_used=block.count_forced_in_used,
                resident_mask=res_mask,
            )
            loads = [(layer, e) for e in plan_out.loads if not res_mask[e]]
        else:
            resident = tuple(self.resident.resident_ids(layer))
            plan_out = route_fn(inputs, resident, block.used, layer_policy, semantics=block.semantics,
                                count_forced_in_used=block.count_forced_in_used)
            loads = [(layer, e) for e in plan_out.loads if not self.resident.contains((layer, e))]
        return self._finish_block_layer(block, layer, plan_out, loads, defer_reserve=defer_reserve)

    def pending_block_loads(self, layer: int) -> frozenset[int]:
        """層 layer で背景読込中の verify block 欠損 expert ID 集合を返す（無ければ空集合）。"""
        dr = self._deferred_reserve
        if dr is not None and dr[0] == layer:
            return dr[1]
        return frozenset()

    def finish_deferred_reserve(self) -> None:
        """背景読込中の verify block 欠損 expert を完了して予備 slot へ登録する。"""
        dr = self._deferred_reserve
        if dr is None:
            return
        self._deferred_reserve = None
        dr[2]()

    def cancel_deferred_reserve(self) -> None:
        """例外・破棄時に背景読込中の verify block 欠損 expert を安全にキャンセルする。"""
        dr = self._deferred_reserve
        if dr is not None:
            self._deferred_reserve = None
            dr[3]()
            self._pending = []

    def block_layers(self) -> list[tuple[int, Any]]:
        """開いている block の層ごとの routing（層順）。検査・再生の観測に使う。"""
        if self._block is None:
            raise BlockError("BLOCK no verify block is open")
        return list(enumerate(self._block.routes))

    def commit_block(self, accepted: int, *, touch_order: str = "lane", load_order: str = "lane") -> int:
        """block 末の反映。先頭 accepted 個の token の使用と読込みを、学習側 `block_replay` と同じ順で LRU へ反映する。

        順序（token 順 → 層順）: その token が計算に使った expert（`BlockRoute.used`）のうち cache に居るものを使用（LRU の末尾へ）
        → その token の読込みを cache へ入れる（予備から、空きが無ければ LRU の先頭を追い出す）。
        使用の並び: refill（既定）は選び直した順（logit の降順。元の top-10 の外から選び直した常駐も使用に数える）、drop は
        lane の順（残した lane だけ。cache に居る lane は常に残した lane なので、E-H11 より前の「lanes で touch」と同じ結果）。
        不採用 token（accepted より後）の読込みは、読込み自体は予備にあるので、採用の後に先頭（最も古い）へ入れる。
        戻りは反映した読込みの件数（不採用分を含む）。使用は採用 token の分だけ。
        """
        block = self._block
        if block is None:
            raise BlockError("BLOCK no verify block is open")
        if type(accepted) is not int or not 0 <= accepted <= block.size:
            raise BlockError("BLOCK accepted tokens must be between 0 and the block size")
        if block.layers_done != LAYERS:
            raise BlockError(f"BLOCK verify block is incomplete ({block.layers_done} of {LAYERS} layers)")
        if touch_order != "lane" or load_order != "lane":
            raise BlockError("BLOCK verify commit orders are fixed to the learning side (lane order)")
        if self.transfers is not None:
            self.transfers.await_all(host=True)  # 反映の前に、予備の発行（copy）を全て完了させる（反映は host の bytes の対応表だけ）
        self._pending = []
        prefetcher = getattr(self.resident, "prefetcher", None)
        if prefetcher is not None:
            prefetcher.clear()
        installed = 0
        res = self.resident
        use_many = getattr(res, "use_cached_many", None)
        begin_rec = getattr(res, "begin_safe_recycle", None)
        finish_rec = getattr(res, "finish_safe_recycle", None)
        if callable(begin_rec):
            begin_rec()
        try:
            for j in range(block.size):
                for layer, route in enumerate(block.routes):
                    if j < accepted:
                        used_j = route.used[j]
                        if used_j:
                            if use_many is not None:
                                use_many(layer, used_j)
                            else:
                                for expert in used_j:
                                    res.use_cached((layer, int(expert)))
                    for expert in route.token_loads[j]:
                        key = (layer, expert)
                        if res.contains(key):
                            continue
                        if j < accepted:
                            res.install_reserved(key, at_head=False)
                        else:
                            res.install_reserved(key, at_head=True)
                        installed += 1
            self.resident.end_reserve()
        finally:
            if callable(finish_rec):
                finish_rec()
        self._block = None
        return installed

    def await_block_loads(self) -> None:
        """検証 block の予備の発行の完了を待つ（置き場の `await_all`）。次の層の routed 計算の前に必ず呼ぶ。

        予備は host の bytes を置き場へ発行したもの（device slot なら copy）。待たずに計算へ読むと内容が化ける。
        """
        if self._block is None:
            raise BlockError("BLOCK no verify block is open")
        self.finish_deferred_reserve()
        if self.transfers is not None:
            self.transfers.await_all(host=self.overlap_mode == "sync")
        self._pending = []

    def discard_block(self) -> None:
        """開いている block を捨てる（予備は破棄し、cache は変えない）。"""
        if self._block is None:
            raise BlockError("BLOCK no verify block is open")
        self.cancel_deferred_reserve()
        prefetcher = getattr(self.resident, "prefetcher", None)
        if prefetcher is not None:
            prefetcher.clear()
        begin_rec = getattr(self.resident, "begin_safe_recycle", None)
        finish_rec = getattr(self.resident, "finish_safe_recycle", None)
        if callable(begin_rec):
            begin_rec()
        try:
            self.resident.end_reserve()
        finally:
            if callable(finish_rec):
                finish_rec()
        self._block = None

    @property
    def block_open(self) -> bool:
        """検証 block が開いているか。"""
        return self._block is not None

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
        if self._deferred_admit is not None:
            da = self._deferred_admit
            self._deferred_admit = None
            da[2]()
        wait_host = (self.overlap_mode == "sync") if host is None else host
        if self._pending and self.overlap_mode == "overlap":
            self.overlap_window_layers += 1
            if self.transfers is not None and getattr(self.transfers.stage.lane, "is_async", False):
                self.async_copies += len(self._pending)  # 非同期 lane で計算と並行させて発行した件数（CPU の代用は 0）
        if self.transfers is not None:
            self.transfers.await_all(host=wait_host)
        self._pending = []
