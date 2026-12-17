"""1 request の生成経路: template → 正規化 → P2T 文脈 → prefill（KV 再利用）→ decode → 停止判定。

- 会話の prefix（token 列・実行器の状態）は直前の会話 1 本ぶんだけ保持する（同時実行 1 のため）。
- 次 turn の直前の assistant 発話（本文・reasoning・tool_calls）と template の設定が engine の生成と完全一致し、
  前 turn が `<|im_end|>` で終わっていれば、その発話部分は再描画せず生成 token 列のまま使う（決定 2026-11-11「C」、
  経路 `splice`）。KV は生成の終わりまで再利用し、P2T の記録 prefix（prompt＋生成）とも一致して前 turn を引く。
- 一致しなければ template の再描画を使う。その prompt が前 turn の prompt で始まれば prompt 境界まで再利用し
  （経路 `prompt-prefix`）、それも無ければ保持を捨てて全体を新しい pool で prefill する（経路 `new`）。
- P2T の観測は実行器の observer から、forward ごとに RequestFlow へ渡す（mask 前の定義は routing_observe と同じ）。
  完了時だけ TurnRecord を登録する（RequestFlow.complete）。
- 停止: EOS（248044・248046）・stop 文字列・max_tokens・合計長上限。cancel・timeout は scheduler の check が例外で伝える。
"""

from __future__ import annotations

import itertools
import json
import logging
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from vtrino_engine.backends.base import Backend, Geometry, Sampling
from vtrino_engine.chat.parse import Delta, StreamParser, ToolCall, stop_cut, stop_holdback
from vtrino_engine.chat.template import ChatTemplate, ChatTokenizer, IncrementalDecoder
from vtrino_engine.config.resolved import ResolvedExecutionPlan
from vtrino_engine.errors import BlockError, RequestLimitError
from vtrino_engine.model.executor import SPEC_TAP_LAYERS, Executor
from vtrino_engine.model.pool import TwoPhasePool
from vtrino_engine.p2t import (
    EFFORTS,
    EXPERTS,
    LAYERS,
    P2TParams,
    d1_utility,
    decode_pool_d1,
    p1s_utility,
    prefill_pool,
    toy_params,
)
from vtrino_engine.p2t.request_flow import BoundaryObservation, RequestFlow
from vtrino_engine.p2t.turn_store import TurnStore
from vtrino_engine.routed.dynamic import DynamicLayer, DynamicResident
from vtrino_engine.routed.dynamic_types import DynamicPolicy
from vtrino_engine.speculative import SpecStats, SpeculativeConfig, stop_index

EOS_TOKENS: tuple[int, ...] = (248044, 248046)
IM_END = 248046
GENERATION_HEADING = "<|im_start|>assistant\n"  # 次の request が過去の assistant を始める見出し（E-H16b の会話の境界 B）
SPECULATIVE_AUTO = "auto"  # 既定の投機: 配布の drafter の block（manifest）で解決する。drafter が無ければ BLOCK（`--speculative off` の明示だけ投機なし）
DEFAULT_MAX_TOTAL_TOKENS = 262_144
DEFAULT_MAX_OUTPUT_TOKENS = 65_536
DEFAULT_EFFORT = "xhigh"
# prefill の区切り: RTX 3060 12GB 実測（E-H42）で 2,560 token へ引き上げ（617–679 tok/s、ピーク VRAM 11.18 GiB）。
# 8GB VRAM 環境では `--prefill-chunk-tokens 1680` で明示縮小可能。
DEFAULT_PREFILL_CHUNK_TOKENS = 2560


@dataclass(frozen=True)
class EngineConfig:
    """engine の設定。動的 cache が既定、fixed は比較用。読込みの既定は GPU token 記録で再調整する仮置き。"""

    p2t_mode: str = "dynamic"
    dynamic_policy: DynamicPolicy = field(default_factory=DynamicPolicy)  # 最終policy .01/96/2/8/refill。
    dynamic_overlap: str = "sync"  # 読込みと計算の重なり（sync 既定。overlap は shared expert と読込みを重ねる口）。
    expert_prefetch: bool = False  # E-H18 D2: 次の層の expert の先読み（値は不変。既定 off、実機で効果を測ってから既定を決める）
    drafter_shared_head: bool = False  # E-H21: drafter が target の lm_head の線形を使う（BF16 の複製 約 1.27GB を持たない。草案は変わり得る、既定 off）
    spec_state_capture: bool = False  # E-H21: 投機の採用 k<B で再 forward をせず、検証 forward の位置ごとの状態へ切り替える（値が変わりうる、既定 off）
    p2t_budget_slots: int = 5500  # 合計 5,500 slot の全部動的 cache（決定 2026-11-16）
    max_verify_block: int = 1  # 検証 block の最大 token 数（予備の物理 slot を決める。decode は 1）
    turn_store_max_records: int = 64
    max_total_tokens: int = DEFAULT_MAX_TOTAL_TOKENS
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
    history_pool: str = "c"  # KV の無い会話の prefill の pool（決定 2026-11-11、既定 c）
    prefill_chunk_tokens: int = DEFAULT_PREFILL_CHUNK_TOKENS  # prefill の 1 forward の最大 token 数（区切りの大きさ）
    # 投機的デコード（E-F4 で既定化）。"auto" は配布の drafter の block（manifest の必須項目）で解決する（from_distribution だけ）。
    # SpeculativeConfig は明示の block、None は投機なし（比較用・`--speculative off`）。
    speculative: SpeculativeConfig | None | str = SPECULATIVE_AUTO
    allow_legacy_policy: bool = False
    # E-H18（実験、既定 off）: 配布の routing_policy と違う policy（CLI の明示値）で動かすことを許す。速さ・読込みの比較用。
    # 配布の品質の保証は配布の policy だけ。結果の dynamic_cache.policy に実際の値が出る。budget の一致は外さない。
    policy_experiment: bool = False
    non_routed_nvfp4: bool = False
    execution_plan: ResolvedExecutionPlan | None = None

    @classmethod
    def from_execution_plan(cls, plan: ResolvedExecutionPlan, **kwargs: Any) -> EngineConfig:
        """共通の解決結果をEngineの設定へ写す。B2実利用はSpeculativeConfigが拒否する。"""
        return cls(dynamic_policy=plan.policy, p2t_budget_slots=plan.budget,
                   speculative=None if plan.speculative_block in (0, 1) else SpeculativeConfig(block=plan.speculative_block),
                   max_total_tokens=plan.max_total_tokens, max_output_tokens=plan.max_output_tokens,
                   prefill_chunk_tokens=plan.prefill_chunk_tokens, execution_plan=plan, **kwargs)

    def resolved_execution(self) -> ResolvedExecutionPlan:
        """直接構築した設定にも同じ実効planを作る。autoは配布で先に解決する。"""
        block = 0 if self.speculative is None else self.speculation_block
        if block is None:
            block = self.max_verify_block
        plan = ResolvedExecutionPlan(policy=self.dynamic_policy, budget=self.p2t_budget_slots,
                                     speculative_block=block, max_total_tokens=self.max_total_tokens,
                                     max_output_tokens=self.max_output_tokens, prefill_chunk_tokens=self.prefill_chunk_tokens,
                                     d1_identity=() if self.execution_plan is None else self.execution_plan.d1_identity)
        if self.execution_plan is not None and plan != self.execution_plan:
            raise BlockError("BLOCK Engine config and resolved execution plan mismatch")
        return plan

    @property
    def reserve_slots(self) -> int:
        """実効blockの予備物理slotを返す。offも検証B1を通る。"""
        return self.resolved_execution().reserve_slots

    @property
    def speculation_block(self) -> int | None:
        """明示の投機の block（auto・None は None）。"""
        return self.speculative.block if isinstance(self.speculative, SpeculativeConfig) else None

    def __post_init__(self) -> None:
        """上限と方式を検査する（正の整数・出力 ≤ 合計・方式の語彙）。黙って縮めない。

        投機は動的 cache の検証 block を使う。投機の block 長で予備の物理 slot を決める（max_verify_block を上書きする）。
        auto はここでは解決しない（配布の manifest の block が要るため from_distribution が解決する）。
        """
        _check_history_pool(self.history_pool)
        if type(self.non_routed_nvfp4) is not bool:
            raise BlockError("BLOCK non_routed_nvfp4 must be a bool")
        if self.p2t_mode not in ("dynamic", "fixed"):
            raise BlockError("BLOCK p2t_mode must be dynamic or fixed")
        if not isinstance(self.dynamic_policy, DynamicPolicy):
            raise BlockError("BLOCK dynamic_policy must be a DynamicPolicy")
        if self.dynamic_overlap not in ("sync", "overlap"):
            raise BlockError("BLOCK dynamic_overlap must be sync or overlap")
        for name in ("p2t_budget_slots", "max_verify_block", "turn_store_max_records", "max_total_tokens", "max_output_tokens",
                     "prefill_chunk_tokens"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise BlockError(f"BLOCK {name} must be a positive integer")
        if self.max_output_tokens > self.max_total_tokens:
            raise BlockError("BLOCK max_output_tokens must be ≤ max_total_tokens")
        if isinstance(self.speculative, str):
            if self.speculative != SPECULATIVE_AUTO:
                raise BlockError("BLOCK speculative must be a SpeculativeConfig, None (off), or \"auto\"")
            if self.p2t_mode != "dynamic":
                raise BlockError("BLOCK speculative=auto needs p2t_mode=dynamic; use --speculative off (comparison) for fixed mode")
            return
        if self.speculative is not None:
            if not isinstance(self.speculative, SpeculativeConfig):
                raise BlockError("BLOCK speculative must be a SpeculativeConfig, None (off), or \"auto\"")
            if self.p2t_mode != "dynamic":
                raise BlockError("BLOCK speculative decoding needs p2t_mode=dynamic (the verify block is a dynamic-cache block)")
            if self.speculative.block > 1 and self.max_verify_block < self.speculative.block:
                # 投機の block 長に予備の物理 slot を合わせる（黙って小さくしない: 明示の max_verify_block と矛盾するなら BLOCK）。
                if self.max_verify_block != 1:
                    raise BlockError("BLOCK max_verify_block must equal the speculative block size when both are set")
                object.__setattr__(self, "max_verify_block", self.speculative.block)


@dataclass(frozen=True)
class Usage:
    """OpenAI の usage 相当。"""

    prompt_tokens: int
    completion_tokens: int

    @property
    def total_tokens(self) -> int:
        """入力と出力の合計。"""
        return self.prompt_tokens + self.completion_tokens


@dataclass(frozen=True)
class CacheReport:
    """KV 再利用の報告（観測・検査用）。

    boundary は再利用の境界の種類（E-H16b）: "generation-heading"（生成の見出しの直後）・"prompt-end"（見出しが無い時の従来の位置）・
    "none"（境界を使わない経路）。boundary_position はその位置（token 数）。
    """

    reused_tokens: int
    forwarded_tokens: int
    discarded: bool
    path: str = "new"  # "splice"（生成 token 列をそのまま使う）・"prompt-prefix"・"new"
    boundary: str = "none"
    boundary_position: int = 0


@dataclass(frozen=True)
class Segment:
    """prefill の1区間 [start, end) と、その区間の計算に使った pool（層ごとの許可 expert ID）。"""

    start: int
    end: int
    pool: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class P2TReport:
    """P2T 文脈の報告（観測・検査用）。pool は層ごとの許可 expert ID（実行器が実際に使ったもの）。"""

    has: bool
    matched_turn_id: str | None
    prefill_forward_tokens: int
    prefill_observed_tokens: int
    prefill_pool: tuple[tuple[int, ...], ...] = ()
    decode_pool: tuple[tuple[int, ...], ...] | None = None
    flow_decode_pool: tuple[tuple[int, ...], ...] | None = None
    loaded_experts: int = 0
    segments: tuple[Segment, ...] = ()
    # prefill の forward の列 [start, end)（区切りの receipt。方式 a の過去 turn の prompt 区間を含め、実行順）
    prefill_chunks: tuple[tuple[int, int], ...] = ()
    p1s_source: str = "full"  # "full"（prompt 全体）または "segment"（一致した前 turn の後の区間の token だけ）
    p1s_input_tokens: int = 0
    # 動的 cache の観測（request 単位）。動的 cache を使わない経路では None。
    dynamic: dict[str, Any] | None = None
    # 検証 block（decode を含む）の routing の経路名（E-H12d、`Engine.routing_receipt` の routing。"host"・"device_check" 等）
    routing: str | None = None
    # E-H16b: 観測の出所（"boundary"＝会話の境界の保存値から始めた・"record"＝過去 turn の記録・"none"＝無し）
    observation_source: str = "none"


@dataclass(frozen=True)
class GenerationResult:
    """1 request の結果。非 stream と SSE の組立ての両方の元になる。

    speculative は投機の要約（SpecStats.document）。投機なしの request は None（x_vtrino に出さない）。
    """

    request_id: str
    prompt_ids: tuple[int, ...]
    generated: tuple[int, ...]
    finish_reason: str
    reasoning: str
    content: str
    calls: tuple[ToolCall, ...]
    usage: Usage
    cache: CacheReport
    p2t: P2TReport
    history_pool: str = "c"
    speculative: dict[str, Any] | None = None
    # E-H13: 崩れた tool call の理由（その request だけの扱いで本文を content に返した時）。崩れ無しは None
    tool_call_malformed: str | None = None
    # prefill 区間の実測所要時間（秒、観測専用・生成に影響しない）
    prefill_seconds: float | None = None


@dataclass
class _Conversation:
    """直前の会話 1 本の状態。

    - prefix: 前 turn の prompt（境界 checkpoint `boundary` の位置）。
    - generated: 前 turn で forward 済みの生成 token（実行器は生成の終わりの状態にある）。
    - stop_token: 前 turn の終端 token（`<|im_end|>` の時だけ splice できる）。
    - messages・tools・kwargs・reasoning・content・calls: 次 turn の発話と照合するための前 turn の入力と出力。
    """

    prefix: tuple[int, ...]
    executor: Executor
    boundary: Any = None
    terminal: Any = None
    generated: tuple[int, ...] = ()
    stop_token: int | None = None
    # 投機の drafter の tap 保持（境界 checkpoint と同じ位置。投機なしの会話は None）。E-F4。
    draft_boundary: Any = None
    draft_terminal: Any = None  # 互換の項目。長期保存では常にNone（terminalのtapもlive）。
    draft_revision: tuple[int, int, int] | None = None
    # E-H16b: 境界（boundary_position）までの prefill の P2T 観測。prompt-prefix の再利用で観測の基点にする。
    boundary_position: int = 0
    boundary_p2t: Any = None
    messages: list[dict[str, Any]] | None = None
    tools: list[dict[str, Any]] | None = None
    kwargs: dict[str, Any] | None = None
    reasoning: str = ""
    content: str = ""
    calls: tuple[tuple[str, Any], ...] = ()


class _Stop(Exception):
    """stop 文字列の一致。生成を止め、一致の手前までを本文にする。"""


class Engine:
    """1 request を実行する。同時実行は scheduler が 1 に制限する前提（この層は再入不可）。"""

    def __init__(
        self,
        *,
        backend: Backend,
        cfg: Geometry,
        weights: dict[str, Any],
        experts: Mapping[int, Mapping[int, Mapping[str, Any]]],
        kv_scale: dict[int, float],
        params: P2TParams,
        tokenizer: ChatTokenizer,
        template: ChatTemplate,
        config: EngineConfig,
        chooser: Callable[[int, tuple[int, ...]], int] | None = None,
        residency: Any = None,
        draft_source: Any = None,
    ) -> None:
        """依存を受け取る。chooser は検査用の注入点（None なら backend の sample を使う）。

        residency は pool を RAM に常駐させる置き場（`routed.resident.ResidentPool`）。与えると pool の切替えの
        たびに差分の expert を読み込む（None は toy・検証用で、pool の切替えは件数だけ数える）。
        draft_source は投機の草案の出し手（`speculative.DraftSource`）。config.speculative を明示した時だけ必須。
        """
        _require_p2t_backend(backend, config)
        if isinstance(config.speculative, str):
            raise BlockError("BLOCK speculative=auto must be resolved from the distribution drafter (Engine.from_distribution); "
                             "pass a SpeculativeConfig, or None with --speculative off for the comparison run")
        if config.speculative is not None and draft_source is None:
            raise BlockError("BLOCK speculative decoding needs a draft source (DraftSource)")
        self.draft_source = draft_source
        self.drafter_revision: str | None = None  # 配布の drafter の revision（観測 x_vtrino.speculative に出す。from_distribution が入れる）
        self._spec_stats: SpecStats | None = None

        self.backend = backend
        self.cfg = cfg
        self.weights = weights
        self._source_experts = experts
        self.experts = experts
        self.dynamic: Any = None
        if config.p2t_mode == "dynamic":
            from vtrino_engine.routed.dynamic_runtime import DynamicRouting as CoreDynamicRouting

            if residency is not None and not isinstance(residency, DynamicResident):
                raise BlockError("BLOCK dynamic mode requires DynamicResident, not a fixed resident pool")
            if residency is None:
                # toy の packed tensor を置き場からだけ読む。実配布は loader が bytes 置き場を作る。
                item = experts[0][0]
                expert_bytes = sum(int(v.numel()) * int(v.element_size()) for v in item.values())
                residency = DynamicResident(config.p2t_budget_slots, cfg.layers, cfg.experts,
                                            loader=lambda layer, expert: experts[layer][expert], expert_bytes=expert_bytes,
                                            reserve_slots=config.reserve_slots)
                self.experts = {layer: DynamicLayer(residency, layer) for layer in range(cfg.layers)}
            if residency.capacity != config.p2t_budget_slots:
                raise BlockError("BLOCK dynamic cache capacity does not match p2t_budget_slots")
            transfers = getattr(backend, "dynamic_transfers", None)
            reads = getattr(backend, "dynamic_read_counts", None)
            read_counts: Callable[[], dict[str, int]] | None = None
            if callable(reads):
                read_counts = _read_counts_of(reads)
            route_fn = getattr(backend, "dynamic_route_fn", None)
            device_routing = getattr(backend, "device_routing", None)
            if device_routing is not None:
                # E-H12: 検証 block（decode を含む）の routing と LRU の touch を device で行う（torch_device の明示時だけ）。
                from vtrino_engine.backends.torch_device.device_dynamic import DeviceDynamicRouting

                self.dynamic = DeviceDynamicRouting(residency, config.dynamic_policy, device=getattr(backend, "device"),  # noqa: B009
                                                    expert_bytes=residency.expert_bytes, overlap=config.dynamic_overlap,
                                                    transfers=transfers() if callable(transfers) else None,
                                                    reads=read_counts, miss_mode=device_routing)
                bind = getattr(backend, "bind_device_routing", None)
                if callable(bind):
                    bind(self.dynamic)  # 融合 routed の計画を device で作る（slot の表は routing の device の写し）
            elif callable(route_fn):
                # backend が routing を持つ（MLX は numpy の式）。torch を MLX 経路へ持ち込まない。
                made: Any = route_fn()
                block_fn = getattr(backend, "dynamic_block_route_fn", None)
                made_block: Any = block_fn() if callable(block_fn) else None
                self.dynamic = CoreDynamicRouting(residency, config.dynamic_policy, route_fn=made,
                                                  expert_bytes=residency.expert_bytes, overlap=config.dynamic_overlap,
                                                  transfers=transfers() if callable(transfers) else None, reads=read_counts,
                                                  block_route_fn=made_block)
            else:
                from vtrino_engine.backends.reference.dynamic_runtime import DynamicRouting

                self.dynamic = DynamicRouting(residency, config.dynamic_policy, expert_bytes=residency.expert_bytes,
                                              overlap=config.dynamic_overlap,
                                              transfers=transfers() if callable(transfers) else None,
                                              reads=read_counts)
        elif isinstance(residency, DynamicResident):
            raise BlockError("BLOCK fixed mode cannot use DynamicResident")
        if config.expert_prefetch:
            enable = getattr(residency, "enable_prefetch", None)
            if self.dynamic is None or not callable(enable):
                raise BlockError("BLOCK expert_prefetch needs the dynamic cache with file-backed experts (SourceDynamicResident)")
            enable()
        self.execution_plan = config.resolved_execution()
        self.routing_receipt = {**_routing_receipt(backend, config, self.dynamic), "execution": self.execution_plan.document()}
        self.tool_call_malformed_total = 0  # E-H13: 崩れた tool call を本文で返した回数（process の累計）
        self.kv_scale = kv_scale
        self.params = params
        self.tokenizer = tokenizer
        self.template = template
        self.config = config
        self.chooser = chooser
        self.residency = residency
        self._initial_loaded = 0
        self.store = TurnStore(max_records=config.turn_store_max_records)
        self._conversation: _Conversation | None = None
        self._active_executor: Executor | None = None
        self._draft_reused_position: int | None = None
        self._prefill_t0: float | None = None
        self._prefill_extra: float = 0.0
        self._prefill_seconds: float | None = None

    @classmethod
    def toy(cls, *, tokenizer: ChatTokenizer, template: ChatTemplate, config: EngineConfig,
            chooser: Callable[[int, tuple[int, ...]], int] | None = None, draft_source: Any = None) -> Engine:
        """CPU 参照 backend と合成 toy 重み（48 層・512 expert、幅だけ縮小）で作る。検査専用。"""
        from vtrino_engine.backends.reference.ops import ReferenceBackend

        model = _toy_model()
        return cls(backend=ReferenceBackend(), cfg=model.cfg, weights=model.weights, experts=model.experts,
                   kv_scale=model.kv_scale, params=toy_params(), tokenizer=tokenizer, template=template,
                   config=config, chooser=chooser, draft_source=draft_source)

    @classmethod
    def from_distribution(cls, root: Path, *, manifest_sha256: str, config: EngineConfig,
                          expert_cache_bytes: int = 2**30, backend: Backend | None = None,
                          procedural_routed: bool = False, verified: Any = None) -> Engine:
        """配布物から engine を作る。manifest の SHA は外部 pin で照合する。

        backend を省略すると CPU 参照（従来どおり）。TorchDeviceBackend を渡すと、その backend に常駐 pool を結び付ける
        （decode の CPU 経路が読む）。chat template が同梱版と byte 一致することを、重みを読む前に検査する（ずれは BLOCK）。
        P2T は 48 層×512 expert 固定なので、それ以外の配布は BLOCK（黙って縮めない）。tokenizer は配布の tokenizer.json。
        procedural_routed=True は手続き生成の routed（合成）を検査で読む明示指定。本番の配布には使わない（loader が BLOCK する）。
        """
        from vtrino_engine.backends.reference.loader import load_distribution
        from vtrino_engine.backends.reference.ops import ReferenceBackend
        from vtrino_engine.dist.assets import check_chat_template

        chosen: Backend = ReferenceBackend() if backend is None else backend
        root = Path(root)
        from vtrino_engine.config.resolved import distribution_policy
        from vtrino_engine.dist.preflight import preflight

        verified = preflight(root, manifest_sha256=manifest_sha256) if verified is None else verified
        if verified.root != root or verified.manifest_sha256 != manifest_sha256:
            raise BlockError("BLOCK verified distribution root/pin mismatch")
        _require_p2t_backend(chosen, config)
        declared_policy = distribution_policy(verified.manifest, allow_legacy=config.allow_legacy_policy)
        if verified.manifest["budget"] != config.p2t_budget_slots or (
                declared_policy != config.dynamic_policy and not config.policy_experiment):
            raise BlockError("BLOCK distribution policy/budget does not match the explicit Engine config")
        check_chat_template(root / "chat_template.jinja")
        tokenizer = ChatTokenizer(root / "tokenizer.json")
        template = ChatTemplate((root / "chat_template.jinja").read_text(encoding="utf-8"))
        # auto の投機は配布の drafter の block で決まり、その block で予備の物理 slot を作る（先に解決しないと予備が 1 block 分になる）。
        config = _with_resolved_block(config, root, manifest_sha256)
        d1_material = verified.manifest.get("materials", {}).get("decode_router", {})
        d1_pin = verified.manifest["files"].get("prouter/D1/model.safetensors", {})
        d1_identity = tuple(sorted({"repo_id": d1_material.get("repo_id", "toy/D1"),
                                    "revision": d1_material.get("revision", "toy"), "sha256": d1_pin.get("sha256", "")}.items()))
        effective = replace(config.resolved_execution(), d1_identity=d1_identity)
        config = replace(config, execution_plan=effective)
        # backend が常駐の置き場を持つ（MLX）なら、RAM の numpy 置き場（ResidentPool）を作らず backend の置き場だけを持つ。
        # 動的 cache は dynamic_factory（MLX の動的置き場）、固定 pool は resident_factory を使う。
        factory = getattr(chosen, "make_resident_pool", None)
        dyn_factory = getattr(chosen, "make_dynamic_store", None)
        dynamic = config.p2t_mode == "dynamic"
        loaded = load_distribution(root, manifest_sha256=manifest_sha256, expert_cache_bytes=expert_cache_bytes,
                                   resident_slots=config.p2t_budget_slots,
                                   resident_factory=None if dynamic or not callable(factory) else factory,
                                   dynamic=dynamic,
                                   dynamic_factory=dyn_factory if dynamic and callable(dyn_factory) else None,
                                   reserve_slots=config.reserve_slots,
                                   procedural_routed=procedural_routed, allow_legacy_policy=config.allow_legacy_policy,
                                   verified=verified, load_drafter=not is_mlx_backend(chosen),
                                   non_routed_nvfp4=config.non_routed_nvfp4)
        if (loaded.cfg.layers, loaded.cfg.experts) != (LAYERS, EXPERTS):
            raise BlockError(f"BLOCK P2T requires {LAYERS} layers ×{EXPERTS} experts fixed (distribution uses {loaded.cfg.layers}×{loaded.cfg.experts})")
        attach = getattr(chosen, "attach_residency", None)
        if callable(attach):
            if loaded.resident is None:
                raise BlockError("BLOCK hybrid backend requires a resident pool (resident_slots)")
            attach(loaded.resident)
        weights = loaded.weights
        place = getattr(chosen, "place_weights", None)
        if callable(place):
            # device 実行の backend: loader が CPU に読んだ non-routed を device へ（host 常駐の表は除く）。
            # MLX 統一メモリでは変換済み CPU 重みを順次解放し起動時の二重保持スパイク（+5.2 GiB）を防ぐ。
            if is_mlx_backend(chosen):
                import gc

                weights, _kept = place(loaded.weights, release_source=True)
                gc.collect()
            else:
                weights, _kept = place(loaded.weights)
        if is_mlx_backend(chosen) and config.speculative is not None:
            speculative, draft_source = _resolve_mlx_speculation(config, root, manifest_sha256, loaded, weights, chosen)
        else:
            speculative, draft_source = _resolve_speculation(config, loaded, weights, backend=chosen)
        engine = cls(backend=chosen, cfg=loaded.cfg, weights=weights, experts=loaded.experts,
                     kv_scale=loaded.kv_scale, params=loaded.params, tokenizer=tokenizer, template=template,
                     config=replace(config, speculative=speculative), residency=loaded.resident, draft_source=draft_source)
        engine.drafter_revision = _drafter_revision(loaded, speculative, root, is_mlx_backend(chosen))
        return engine

    def cache_conversations(self) -> int:
        """保持している会話数（同時実行 1 のため 0 か 1）。"""
        return 0 if self._conversation is None else 1

    def _begin_gpu_turn(self, utility: np.ndarray) -> None:
        """2 段 cache の GPU 段を turn の始まり（D1 で decode pool を決めた時）に選ぶ（E-H10）。口の無い backend は何もしない。"""
        hook = getattr(self.backend, "begin_gpu_turn", None)
        if callable(hook):
            hook(utility)

    def _end_gpu_turn(self) -> None:
        """次の turn を始める前に、前の turn の GPU 段の固定を解く（E-H10）。口の無い backend は何もしない。"""
        hook = getattr(self.backend, "end_gpu_turn", None)
        if callable(hook):
            hook()

    def generate(
        self, messages: list[dict[str, Any]], *, sampling: Sampling | None, max_tokens: int | None,
        stop: tuple[str, ...], request_id: str, tools: list[dict[str, Any]] | None = None,
        template_kwargs: dict[str, Any] | None = None, seed: int | None = None,
        check: Callable[[], None] | None = None, on_delta: Callable[[Delta], None] | None = None,
        history_pool: str | None = None,
    ) -> GenerationResult:
        """全経路の失敗/cancelでlive会話を失効し、次requestへ壊れた印を渡さない。"""
        try:
            return self._generate(messages, sampling=sampling, max_tokens=max_tokens, stop=stop, request_id=request_id,
                                  tools=tools, template_kwargs=template_kwargs, seed=seed, check=check,
                                  on_delta=on_delta, history_pool=history_pool)
        except BaseException:
            self._discard_conversation()
            if self._active_executor is not None:
                self._active_executor.discard_conversation()
            reset = getattr(self.draft_source, "reset", None)
            if callable(reset):
                reset()
            raise
        finally:
            self._active_executor = None
            self._draft_reused_position = None

    def _discard_conversation(self) -> None:
        """旧holderをKVの退避なしで手放す（backend固有の解放は段b/cで接続）。"""
        if self._conversation is not None:
            self._conversation.executor.discard_conversation()
            self._conversation = None

    def _generate(
        self,
        messages: list[dict[str, Any]],
        *,
        sampling: Sampling | None,
        max_tokens: int | None,
        stop: tuple[str, ...],
        request_id: str,
        tools: list[dict[str, Any]] | None = None,
        template_kwargs: dict[str, Any] | None = None,
        seed: int | None = None,
        check: Callable[[], None] | None = None,
        on_delta: Callable[[Delta], None] | None = None,
        history_pool: str | None = None,
    ) -> GenerationResult:
        """messages から 1 request を生成する。on_delta は SSE 用の確定差分（非 stream では None）。

        history_pool は KV の無い会話の prefill の pool の方式（None は設定の既定）。
        """
        method = self.config.history_pool if history_pool is None else _check_history_pool(history_pool)
        kwargs = template_kwargs if template_kwargs is not None else {"enable_thinking": True, "reasoning_effort": DEFAULT_EFFORT}
        rendered = self.tokenizer.encode(self.template.render(messages, tools, kwargs))
        spliced = self._splice(messages, tools, kwargs, rendered)
        prompt = rendered if spliced is None else spliced
        if not prompt:
            raise BlockError("BLOCK empty prompt")
        limit = output_limit(len(prompt), max_tokens, max_total_tokens=self.config.max_total_tokens,
                             max_output_tokens=self.config.max_output_tokens, verify_block=self.config.speculation_block or 1)
        if self.dynamic is not None:
            self.dynamic.start_request()
        saved_p2t = self._conversation.boundary_p2t if self._conversation is not None and spliced is None else None
        executor, cache = self._prepare(prompt, spliced=spliced is not None, effort=_p2t_effort(kwargs))
        # 生成の見出し B（E-H16b）: 全 turn の prefill は、新しい区間が見出しを含む時は経路（new・splice・prompt-prefix・方式 a の replay）に依らず B で区切る。
        found = generation_boundary(self.tokenizer, self.template, messages, tools, kwargs, prompt)
        if cache.path != "prompt-prefix":
            # receipt: この turn の境界（見出しの直後）。見つからなければ prompt-end（従来の位置）。
            cache = replace(cache, boundary="generation-heading" if found is not None else "prompt-end",
                            boundary_position=found if found is not None else len(prompt))
        bounds = self._history_bounds(messages, tools, kwargs, prompt, strict=method == "a") if cache.path == "new" else []
        flow_cached = cache.reused_tokens
        prefill_chunks: list[tuple[int, int]] = []  # prefill の forward の receipt（実行順）
        replay_seconds = 0.0
        if method == "a" and bounds:
            # 方式 a: 過去 turn を自前会話と同じ手順でたどり、KV・P2T 記録を作ってから最後の turn を始める。
            # 過去 turn の区切りは自前会話の見出しの位置（native の各 turn と同じ位置）。
            headings = self._history_headings(messages, tools, kwargs, prompt, bounds)
            replay_t0 = time.perf_counter()
            try:
                flow_cached = self._replay_history(prompt, bounds, executor, kwargs, request_id, prefill_chunks, headings=headings)
            except BaseException:
                self._conversation = None
                raise
            replay_seconds = time.perf_counter() - replay_t0
        p2t = self._begin_p2t(request_id, prompt, flow_cached, kwargs,
                              boundary=saved_p2t if cache.path == "prompt-prefix" else None)
        flow = p2t.flow

        def decide(_mass: np.ndarray) -> tuple[tuple[int, ...], ...]:
            # RequestFlow が prefill の観測から PromptRouter-D1 で決めた pool をそのまま使う。
            if flow.decode_pool is None:
                raise BlockError("BLOCK RequestFlow's decode pool is not decided before decode")
            allowed_pool = _allowed(flow.decode_pool)
            if self.dynamic is not None:
                utility = d1_utility(flow.prefill_mass, flow.effort, self.params)
                self.residency.set_order(utility)
                self._begin_gpu_turn(_mask_utility_to_pool(utility, allowed_pool))
            return allowed_pool

        if self.dynamic is not None:
            self.residency.set_order(p1s_utility(prompt[-flow.p1s_input_tokens:], flow.effort, self.params))
        loaded_before = executor.pool.loaded
        initial, self._initial_loaded = self._initial_loaded, 0  # 新しい会話の最初の pool（_new_pool で読んだ分）
        self._end_gpu_turn()
        loaded = initial + executor.pool.start_turn(_allowed(flow.prefill_pool), decide)
        loaded_before += loaded - initial
        forward_flow = _Observed(self, p2t.flow)
        executor.observer = forward_flow.observe
        sampling = sampling or Sampling()
        rng = np.random.default_rng(seed)
        parser = StreamParser(thinking=bool(kwargs.get("enable_thinking", True)), tools=_tool_schemas(tools))
        decoder = IncrementalDecoder(self.tokenizer)
        acc = _Accumulator(on_delta)
        generated: list[int] = []
        held = ""
        finish = "length"
        stop_token: int | None = None
        boundary: Any = None
        draft_boundary: Any = None
        # 会話の境界 B（E-H16b）: 生成の見出しの直後。新しい区間が B を含む時だけ区切り・観測を取る（経路に依らず同じ規則）。
        # B が再利用の範囲内・末尾の外（無い）なら区切らない。B が無い prompt は prompt-end（従来の位置）。
        boundary_pos = (found if found is not None and flow_cached < found < len(prompt)
                        and flow.can_save_boundary(found) else None)
        boundary_p2t: BoundaryObservation | None = None
        boundary_taps: tuple[list[dict[int, Any]], int] | None = None  # B までの drafter の tap（窓）と観測数
        if found is not None and found == flow_cached and saved_p2t is not None and saved_p2t.position == found:
            # B が再利用の範囲の末尾（KV に既にある・保存済みの観測の位置と一致）なら、保存済みの観測をそのまま次の境界へ持ち越す。
            boundary_p2t = saved_p2t
        self._prefill_extra = replay_seconds
        self._prefill_seconds = None
        self._prefill_t0 = time.perf_counter()
        try:
            # 再利用した分を除く新しい区間だけを prefill。最後の位置の logits で最初の token を決める。
            # 新しい区間は先頭（flow_cached）から prefill_chunk_tokens ずつ区切り、各区切りを 1 forward（E-H12b、配布の設計）。
            # 方式 c の区間（pool の切替え）の境界でも切る（格子は新しい区間の先頭から）。区切りの routing は従来の 1 forward の規則。
            segments: list[Segment] = []
            prefill_taps: list[dict[int, Any]] = []  # 投機の drafter 用。drafter の窓（直近 window 行）だけを保持する（A10）
            prefill_tap_count = 0  # 投機の drafter 用の全位置の数（観測の総数の検査に使う。区間は先頭から連続していること）
            for start, end, seg_pool in self._prefill_plan(prompt, cache, method, flow, _p2t_effort(kwargs), bounds, flow_cached):
                if self.dynamic is not None:
                    p1s_input = prompt[-flow.p1s_input_tokens:] if end == len(prompt) else prompt[:end]
                    self.residency.set_order(p1s_utility(p1s_input, flow.effort, self.params))
                executor.pool.swap_prefill(seg_pool)
                for lo, hi in prefill_chunks_of(flow_cached, start, end, self.config.prefill_chunk_tokens, cut=boundary_pos):
                    chunk = prompt[lo:hi]
                    forward_flow.begin(chunk, phase_prefill=True)
                    prefill_step = executor.forward(chunk, phase="prefill", last_only=True)
                    logits = prefill_step.logits
                    forward_flow.end()
                    prefill_chunks.append((lo, hi))
                    if self.config.speculative is not None:
                        prefill_tap_count += hi - lo
                        prefill_taps = _tap_window(prefill_taps + _tap_rows(prefill_step.taps, hi - lo),
                                                   window=_drafter_window(self.draft_source))
                    if boundary_pos is not None and hi == boundary_pos:
                        # 会話の境界（生成の見出しの直後）: KV・P2T 観測・drafter の tap を B で保存する（E-H16b・設計 §1.2）。
                        boundary_p2t = flow.boundary_observation(boundary_pos)
                        boundary = executor.snapshot_conversation()
                        boundary_taps = (prefill_taps, prefill_tap_count)
                        # B 以降の tap は別に積む（B 以前の行を二重に観測しない）。
                        prefill_taps = []
                segments.append(Segment(start, end, seg_pool))
            if boundary is None:
                boundary = executor.snapshot_conversation()
            if self.config.speculative is not None:
                if self.draft_source is None:
                    raise BlockError("BLOCK speculative decoding needs a draft source (DraftSource)")
                # KV を再利用した区間の tap は会話の保持（直近 window 行）から、新しい区間は prefill の tap から渡す。
                reused = cache.reused_tokens
                if prefill_tap_count != len(prompt) - reused:
                    raise BlockError("BLOCK speculative decoding needs the prefill taps of every newly forwarded prompt position")
                if reused > 0:
                    self._restore_draft_for_reuse(cache)
                if boundary_taps is not None:
                    # 会話の境界 B の tap は B で観測して drafter の状態を B で保存し、残りの行だけを後で観測する（E-H16b・設計 §1.2）。
                    # 窓の末尾（最後の窓行）が B 以降の行。B 以降の行数だけを末尾から取る（窓より前の行は観測数だけ進める）。
                    b_rows, b_count = boundary_taps
                    _observe_prefill(self.draft_source, b_rows, b_count)
                    draft_boundary = self._draft_snapshot(boundary)
                    # 残り（B 以降）の窓は prefill_taps（末尾の窓）。窓より前の行は _observe_prefill が観測数だけ進める。
                    _observe_prefill(self.draft_source, prefill_taps, prefill_tap_count - b_count)
                else:
                    _observe_prefill(self.draft_source, prefill_taps, prefill_tap_count)
                    draft_boundary = self._draft_snapshot(boundary)
                finish, stop_token = self._speculative_decode(
                    logits=logits, limit=limit, executor=executor, forward_flow=forward_flow, sampling=sampling,
                    rng=rng, generated=generated, decoder=decoder, parser=parser, acc=acc, stop=stop,
                    check=check, prompt_len=len(prompt),
                )
                held = ""
            else:
                for step in range(limit):
                    if check is not None:
                        check()
                    token = self._choose(step, logits, tuple(generated), sampling, rng)
                    if token in EOS_TOKENS:
                        finish = "stop"
                        stop_token = token
                        break
                    generated.append(token)
                    piece = decoder.push(token)
                    held += piece
                    try:
                        held = self._emit(held, stop, parser, acc, final=False)
                    except _Stop:
                        finish = "stop"
                        break
                    if step + 1 >= limit:
                        break
                    forward_flow.begin((token,), phase_prefill=False)
                    logits = executor.forward((token,), phase="decode", last_only=True).logits
                    forward_flow.end()
            if self._prefill_seconds is None and self._prefill_t0 is not None:
                self._prefill_seconds = self._prefill_extra + (time.perf_counter() - self._prefill_t0)
            if finish != "stop" or stop_token is not None:
                # 長さ・EOS の終わり: decoder と stop の保留を確定する（E-H13: EOS でも保留を捨てない）。
                held += decoder.flush()
                held = self._emit(held, stop, parser, acc, final=True)
            # E-H13: tool call は finish まで保留する（parse.py）ので、EOS・stop の一致でも finish を必ず 1 回呼ぶ。
            acc.add(parser.finish())

        except _Stop:
            finish = "stop"
            acc.add(parser.finish())  # final の _emit の stop の一致（finish の前に投げる）。finish は 1 回だけ
        except BaseException:
            self._conversation = None
            raise
        calls = acc.calls
        if finish == "stop" and calls:
            finish = "tool_calls"
        if parser.malformed is not None:
            # E-H13（ユーザー決定 2026-11-21）: 崩れた tool call はこの request だけの扱い（本文を content、tool_calls なし）。
            # engine は止めない。回数と理由を記録する（log に本文は出さない。本文は応答の content にある）。
            self.tool_call_malformed_total += 1
            logging.getLogger(__name__).warning("tool_call_malformed: request=%s reason=%r chars=%d total=%d", request_id,
                                                parser.malformed, len(acc.content), self.tool_call_malformed_total)
        # 保存する境界の位置は、実際に保存した KV の印の位置（B で区切った時は B、区切らなかった時は prompt の末尾）と一致させる。
        saved_at = boundary_pos if boundary_pos is not None else len(prompt)
        if boundary_p2t is not None and boundary_p2t.position != saved_at:
            # 観測の位置が保存する境界と一致しない時は持ち越さない（位置の食い違いを次 turn の BLOCK にしない）。
            boundary_p2t = None
        self._commit(prompt, generated, executor, p2t, finish, request_id, stop_token, boundary, draft_boundary,
                     boundary_position=saved_at, boundary_p2t=boundary_p2t)
        if self._conversation is not None:
            conv = self._conversation
            conv.messages = [dict(m) for m in messages]
            conv.tools = tools
            conv.kwargs = dict(kwargs)
            conv.reasoning, conv.content = acc.reasoning, acc.content
            conv.calls = tuple((c.name, json.loads(c.arguments)) for c in calls)
        dynamic_doc = None if self.dynamic is None else self.dynamic.document()
        if dynamic_doc is not None:
            logging.getLogger(__name__).info("Dynamic cache request=%s stats=%s", request_id, json.dumps(dynamic_doc))
        spec_doc = self._spec_stats.document() if self.config.speculative is not None and self._spec_stats is not None else None
        if spec_doc is not None:
            spec_doc["drafter_revision"] = self.drafter_revision
        return GenerationResult(
            request_id=request_id,
            prompt_ids=prompt,
            generated=tuple(generated),
            finish_reason=finish,
            reasoning=acc.reasoning,
            content=acc.content,
            calls=tuple(calls),
            usage=Usage(len(prompt), len(generated)),
            cache=cache,
            p2t=replace(p2t.report, prefill_pool=executor.pool.prefill, decode_pool=executor.pool.decode,
                        flow_decode_pool=None if flow.decode_pool is None else _allowed(flow.decode_pool),
                        loaded_experts=loaded + (executor.pool.loaded - loaded_before), segments=tuple(segments), dynamic=dynamic_doc,
                        prefill_chunks=tuple(prefill_chunks), routing=str(self.routing_receipt["routing"])),
            history_pool=method,
            speculative=spec_doc,
            tool_call_malformed=parser.malformed,
            prefill_seconds=self._prefill_seconds,
        )

    # --- 内部 -----------------------------------------------------------------------------------

    def _restore_draft_for_reuse(self, cache: CacheReport) -> None:
        """_prepareで先に復元済みのlive tapを確認する。旧会話をprefill後まで保持しない。"""
        if self._draft_reused_position != cache.reused_tokens:
            raise BlockError("BLOCK speculative reuse needs the drafter tap state at the reuse position")

    def _draft_snapshot(self, boundary: Any) -> Any:
        """boundaryだけをcompact保存し、その印と束縛する。terminalはliveで保存しない。"""
        if self.config.speculative is None:
            return None
        hook = getattr(self.backend, "snapshot_draft_conversation", None)
        if not callable(hook):
            raise BlockError("BLOCK backend cannot save conversation drafter taps")
        saved = hook(self.draft_source, boundary.position, SPEC_TAP_LAYERS, self.cfg.hidden)
        return None if saved is None else (boundary, saved)

    def _speculative_decode(self, *, logits: Any, limit: int, executor: Executor, forward_flow: _Observed,
                            sampling: Sampling, rng: np.random.Generator, generated: list[int],
                            decoder: IncrementalDecoder, parser: StreamParser, acc: _Accumulator,
                            stop: tuple[str, ...], check: Callable[[], None] | None, prompt_len: int) -> tuple[str, int | None]:
        """投機の decode 区間（config.speculative 明示時）。戻りは (finish, stop_token)。

        round（草案 B-1 個 → 検証 → 採否 → 巻戻し → commit）を回す。確定列は逐次 decode と同じ規則で 1 つずつ流す:
        EOS は確定せず止まる、token は generated に入れて decoder と _emit に通す、stop 文字列・limit で止まる。
        停止が決まった round は、停止位置までの入力だけを KV に入れる（speculative.stop_index で commit 前に決める）。
        """
        if self.draft_source is None:
            raise BlockError("BLOCK speculative decoding needs a draft source (DraftSource)")
        spec = self.config.speculative
        if spec is None:
            raise BlockError("BLOCK speculative decode needs config.speculative")
        if not isinstance(spec, SpeculativeConfig):
            raise BlockError("BLOCK speculative=auto must be resolved before the decode (the distribution drafter block)")
        if limit < 1:
            return "length", None
        self._spec_stats = SpecStats(block=spec.block)
        anchor = self._choose(0, logits, tuple(generated), sampling, rng)
        if anchor in EOS_TOKENS:
            return "stop", anchor
        held = ""
        # 最初の anchor は逐次の step 0 と同じ規則で確定する（EOS は止まる・生成に入れて decoder と _emit に通す）。
        generated.append(anchor)
        held = self._emit(held + decoder.push(anchor), stop, parser, acc, final=False)
        if len(generated) >= limit:
            return "length", None
        begin_async = getattr(self.draft_source, "begin_draft_async", None) if spec.block > 1 else None
        draft_sample_fn = getattr(self.draft_source, "draft_sample", None)
        while True:
            if check is not None:
                check()
            # anchor は確定済み（生成に入れ済み・KV には未入力）。草案は drafter が確定済みの文脈から作る。
            # 草案の位置は anchor の絶対位置（prompt 長＋生成上の index）。上流の推論の block の RoPE の起点（E-F3d）。
            anchor_pos = prompt_len + len(generated) - 1
            # B4: B=1 のときのみ anchor の PLE 先読みを行う（B>1 では verify_whole が block 全体を要求するため無駄）
            if spec.block <= 1:
                executor.prefetch_ple((anchor,))
            draft_q: list[Any] | None = None
            if spec.block > 1 and sampling.temperature > 0 and callable(draft_sample_fn):
                drafts, draft_q = draft_sample_fn(
                    anchor, spec.block, anchor_pos, policy=sampling, history=tuple(generated), rng=rng,
                )
            else:
                drafts = self.draft_source.draft(anchor, spec.block, anchor_pos) if spec.block > 1 else ()
            if len(drafts) != spec.block - 1:
                raise BlockError("BLOCK draft source must return block-1 tokens")
            if drafts and not getattr(getattr(self.backend, "_handshake", None), "direct_uva", False):
                # B4: SSD memmap 環境では草案確定直後に block 全体の PLE 行を背景先読みする
                executor.prefetch_ple((anchor, *drafts))
            base = len(generated)  # anchor は既に generated に入っている（確定列の i 番目の生成長は base+i+1）
            histories = [tuple(generated) + tuple(drafts[:i]) for i in range(len(drafts) + 1)]

            def stop_at(confirmed: tuple[int, ...], base: int = base) -> int | None:
                """停止位置（副作用なし）。stop 文字列の判定は確定列を足した全文で行う（decoder の複製で文字を作る）。"""
                return stop_index(confirmed, base=base, limit=limit, eos=frozenset(EOS_TOKENS),
                                  text_of=lambda ids: self.tokenizer.decode([*generated, *ids]), stops=stop)

            observed_early = False

            def before_commit(confirmed: tuple[int, ...], accepted_taps: tuple[dict[int, Any], ...]) -> None:
                nonlocal observed_early
                if (not callable(begin_async) or not confirmed
                        or len(generated) + len(confirmed) >= limit
                        or any(t in EOS_TOKENS for t in confirmed)):
                    return
                self.draft_source.observe_inputs(tuple(accepted_taps))
                observed_early = True
                next_anchor = confirmed[-1]
                next_pos = prompt_len + len(generated) + len(confirmed) - 1
                begin_async(next_anchor, spec.block, next_pos)

            out = executor.speculate_round(
                anchor, drafts=drafts, policy=sampling, histories=histories, rng=rng,
                draft_q=draft_q,
                stop_after=stop_at,
                on_verify_begin=lambda block: forward_flow.begin_verify(block),
                on_verify_end=lambda: forward_flow.end(),
                on_accept=lambda k: forward_flow.accept(k),
                on_before_commit=before_commit if callable(begin_async) else None,
            )
            self._spec_stats.record_round(emitted=len(out.tokens), accepted_drafts=out.accepted, replayed=out.replayed,
                                          installed=out.installed, reserve_peak=out.inputs)
            # 採用された入力（anchor と採用草案）の tap を drafter へ。次の round の文脈は、この観測の末までの行。
            if not observed_early:
                self.draft_source.observe_inputs(tuple(out.taps))
            for index, token in enumerate(out.tokens):
                if token in EOS_TOKENS:
                    return "stop", token
                generated.append(token)
                held = self._emit(held + decoder.push(token), stop, parser, acc, final=False)
                if len(generated) >= limit:
                    return "length", None
                if index == len(out.tokens) - 1:
                    anchor = token

    def _emit(self, held: str, stop: tuple[str, ...], parser: StreamParser, acc: _Accumulator, *, final: bool) -> str:

        """stop を検査し、確定した文字列だけを parser へ渡す。stop 一致は _Stop を投げる。"""
        cut = stop_cut(held, stop) if stop else None
        if cut is not None:
            acc.add(parser.feed(held[:cut]))
            raise _Stop()
        keep = 0 if final else (stop_holdback(held, stop) if stop else 0)
        out = held[: len(held) - keep]
        if out:
            acc.add(parser.feed(out))
        return held[len(held) - keep :]

    def _choose(self, step: int, logits: Any, history: tuple[int, ...], sampling: Sampling, rng: np.random.Generator) -> int:
        """次の token。注入 chooser（検査用）が優先。無ければ backend の sample（注入 uniform は seed 由来）。

        実行器は最後の位置の logits を [1, V] で返す。sample は [V] の 1 次元だけを受けるため、ここで1行に絞る。
        形が合わなければ黙って直さず例外にする。
        """
        if self.chooser is not None:
            chosen = int(self.chooser(step, history))
        else:
            shape = tuple(getattr(logits, "shape", ()))
            if len(shape) != 2 or shape[0] != 1:
                raise BlockError(f"BLOCK logits at the last position must be [1, V]: {shape}")
            row = logits[0]
            uniform = float(rng.random())
            chosen = self.backend.sample(row, sampling, history, uniform=uniform)
        if step == 0 and self._prefill_t0 is not None and self._prefill_seconds is None:
            self._prefill_seconds = self._prefill_extra + (time.perf_counter() - self._prefill_t0)
        return chosen

    def _prepare(self, prompt: tuple[int, ...], *, spliced: bool = False, effort: str = DEFAULT_EFFORT) -> tuple[Executor, CacheReport]:
        """splice なら生成の終わりの状態をそのまま使う。prompt-prefix は前 turn の境界（生成の見出しの直後・E-H16b）まで一致で再利用。

        境界が無い会話（保存時に見出しを特定できなかった）は前 prompt 全体の一致で再利用し、receipt に prompt-end と出す。
        どちらでもなければ保持を捨てて新しい実行器を作る。
        """
        conv = self._conversation
        saved_head = 0
        kind = "none"
        if conv is not None:
            saved_head = conv.boundary_position or len(conv.prefix)
            kind = "generation-heading" if conv.boundary_position else "prompt-end"
        reuse = conv is not None and (spliced or (conv.prefix and 0 < saved_head < len(prompt)
                                                 and prompt[:saved_head] == conv.prefix[:saved_head]))
        if reuse:
            assert conv is not None
            mark = conv.terminal if spliced else conv.boundary
            executor = conv.executor
            self._active_executor = executor
            executor.validate_conversation(mark)
            head = mark.position
            if spliced and head != len(conv.prefix) + len(conv.generated):
                raise BlockError("BLOCK conversation terminal position differs from the forwarded splice prefix")
            saved_tap = None
            if self.config.speculative is not None:
                if spliced:
                    observed = executor._conversation_hook("draft_conversation_position")(self.draft_source)
                    if observed is None or observed[0] != head or observed != conv.draft_revision:
                        raise BlockError("BLOCK conversation terminal drafter no longer matches live")
                else:
                    if conv.draft_boundary is None or conv.draft_boundary[0] is not mark:
                        raise BlockError("BLOCK speculative reuse needs the drafter tap state saved at the boundary")
                    saved_tap = conv.draft_boundary[1]
                    executor._conversation_hook("validate_draft_conversation")(self.draft_source, saved_tap, head,
                                                                               SPEC_TAP_LAYERS, self.cfg.hidden)
            executor.restore_conversation(mark)
            if saved_tap is not None:
                executor._conversation_hook("restore_draft_conversation")(self.draft_source, saved_tap)
            if self.config.speculative is not None:
                self._draft_reused_position = head
            # 旧turnの印/tapを新しいprefill/boundaryまで生かさない。Tはliveなのでコピー無し。
            executor.discard_conversation(release=False)
            conv.boundary = conv.terminal = conv.draft_boundary = conv.draft_terminal = None
            self._conversation = None
            if spliced:
                return executor, CacheReport(head, len(prompt) - head, False, "splice")
            return executor, CacheReport(head, len(prompt) - head, False, "prompt-prefix", boundary=kind, boundary_position=head)
        discarded = conv is not None
        self._discard_conversation()
        reset = getattr(self.draft_source, "reset", None)
        if callable(reset):
            reset()
        pool = self._new_pool(prompt, effort)
        executor = Executor(self.backend, self.cfg, self.weights, self.experts, pool, self.kv_scale,
                            identity="conversation", dynamic=self.dynamic, prefetch=self.config.expert_prefetch,
                            spec_state_capture=self.config.spec_state_capture)
        self._active_executor = executor
        return executor, CacheReport(0, len(prompt), discarded)

    def _new_pool(self, prompt: tuple[int, ...], effort: str) -> TwoPhasePool:
        """P1s の prefill pool で新しい実行器の pool を作る（request の effort）。decode の決定則は start_turn で差し替える。"""
        budget = self.config.p2t_budget_slots
        prefill = prefill_pool(prompt, effort, self.params, budget=budget)
        allowed = tuple(tuple(int(e) for e in np.flatnonzero(row)) for row in prefill)

        def decide(mass: np.ndarray) -> tuple[tuple[int, ...], ...]:
            pool = decode_pool_d1(mass, effort, self.params, budget=budget)
            return tuple(tuple(int(e) for e in np.flatnonzero(row)) for row in pool)

        if self.dynamic is not None:
            self.residency.set_order(p1s_utility(prompt, effort, self.params))
        if self.residency is None:
            return TwoPhasePool(prefill=allowed, decide_decode=decide, layers=LAYERS, experts=EXPERTS)
        self._initial_loaded = self.residency.pool_loader((), allowed)  # 新しい会話の最初の pool を常駐させる（差分読込）
        return TwoPhasePool(prefill=allowed, decide_decode=decide, layers=LAYERS, experts=EXPERTS,
                            loader=self.residency.pool_loader)

    def _splice(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, kwargs: dict[str, Any],
                rendered: tuple[int, ...]) -> tuple[int, ...] | None:
        """直前の発話が engine の生成と完全一致する時だけ「前 prompt＋生成＋<|im_end|>＋描画の続き」を返す。

        一致の条件（曖昧なら不一致）: 前 turn が `<|im_end|>` で終わった・前 turn の messages が先頭に完全一致・
        次の message が assistant で本文・tool_calls（名前と JSON 引数）が生成と同じ・reasoning は生成と同じか欠落／空
        （client が思考を返さない場合も生成時の token 列＝思考込みを使う、決定 2026-11-11「後者」）・tools と template の
        設定が同じ・描画の続きの token 列が全体の描画の末尾と一致する。どれかが崩れれば None（再描画の経路）。
        """
        conv = self._conversation
        if conv is None or conv.stop_token != IM_END or conv.messages is None or not conv.generated:
            return None
        n = len(conv.messages)
        if len(messages) <= n + 1 or messages[:n] != conv.messages or tools != conv.tools or dict(kwargs) != conv.kwargs:
            return None
        echo = messages[n]
        if echo.get("role") != "assistant" or set(echo) - {"role", "content", "reasoning_content", "tool_calls"}:
            return None
        # reasoning は欠落・空を許す（直前の turn だけ、決定 2026-11-11「後者」）。別の reasoning を返したら不一致。
        echoed_reasoning = echo.get("reasoning_content", "")
        if echo.get("content", "") != conv.content or echoed_reasoning not in ("", conv.reasoning):
            return None
        calls = tuple((c["function"]["name"], c["function"]["arguments"]) for c in echo.get("tool_calls") or ())
        if calls != conv.calls:
            return None
        prefix_text = self.template.render(messages[: n + 1], tools, kwargs, add_generation_prompt=False)
        full_text = self.template.render(messages, tools, kwargs)
        if not prefix_text.endswith("<|im_end|>\n") or not full_text.startswith(prefix_text):
            return None
        tail = self.tokenizer.encode("\n" + full_text[len(prefix_text):])
        # 続きの tokenize が全体の描画と同じ境界になること（<|im_end|> の直後から）を確かめる。
        if len(rendered) <= len(tail) or rendered[len(rendered) - len(tail):] != tail or rendered[len(rendered) - len(tail) - 1] != IM_END:
            return None
        return (*conv.prefix, *conv.generated, IM_END, *tail)

    def _prefill_plan(self, prompt: tuple[int, ...], cache: CacheReport, method: str, flow: RequestFlow, effort: str,
                      bounds: list[tuple[int, int]], flow_cached: int) -> list[tuple[int, int, tuple[tuple[int, ...], ...]]]:
        """prefill の区間と pool。KV がある（splice・prompt-prefix）なら新区間を1つ、この turn の P1s pool で。

        KV が無い（new）会話: 方式 b は全体を1区間。c は turn の境界（各過去 assistant の直前までの自前会話の prompt の
        終わり）で区切り、区間 i はそこまでの prompt の P1s pool。a は過去 turn を `_replay_history` でたどり終えた後の
        新区間だけ。最後の区間はいつも RequestFlow の pool（prompt 全体の P1s）。
        """
        final = _allowed(flow.prefill_pool)
        if cache.path != "new" or method == "b" or not bounds:
            return [(flow_cached, len(prompt), final)]
        if method == "a":
            return [(flow_cached, len(prompt), final)]
        plan: list[tuple[int, int, tuple[tuple[int, ...], ...]]] = []
        start = 0
        for end, _resp_end in bounds:
            pool = _allowed(prefill_pool(prompt[:end], effort, self.params, budget=self.config.p2t_budget_slots))
            plan.append((start, end, pool))
            start = end
        plan.append((start, len(prompt), final))
        return plan

    def _history_bounds(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, kwargs: dict[str, Any],
                        prompt: tuple[int, ...], *, strict: bool) -> list[tuple[int, int]]:
        """過去の assistant 発話ごとの (自前会話の prompt の終わり, 応答の終わり＝次の <|im_end|> の位置)。

        自前会話の prompt は、その assistant の直前までを生成プロンプト付きで描画したもの。全体の prompt がそれで
        始まらない（preserve_thinking=false で過去の思考を描かない等）なら、方式 a（strict）は BLOCK、c は
        `<|im_start|>assistant\n` の直後を境界にする。
        """
        out: list[tuple[int, int]] = []
        marker = tuple(self.tokenizer.encode("<|im_start|>assistant\n"))
        search = 0
        for i, m in enumerate(messages):
            if m.get("role") != "assistant":
                continue
            native = self.tokenizer.encode(self.template.render(messages[:i], tools, kwargs))
            if prompt[: len(native)] == native and len(native) >= search:
                end = len(native)
            elif strict:
                raise BlockError("BLOCK history_pool a: rendered history does not match the prompt of the own conversation (e.g. preserve_thinking=false)")
            else:
                hits = [j + len(marker) for j in range(search, len(prompt) - len(marker) + 1) if prompt[j : j + len(marker)] == marker]
                if not hits:
                    raise BlockError("BLOCK assistant position in history not found in prompt")
                end = hits[0]
            try:
                resp_end = prompt.index(IM_END, end)
            except ValueError as exc:
                raise BlockError("BLOCK end of past assistant turn (<|im_end|>) not found") from exc
            out.append((end, resp_end))
            search = resp_end
        return out

    def _history_headings(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, kwargs: dict[str, Any],
                          prompt: tuple[int, ...], bounds: list[tuple[int, int]]) -> list[int | None]:
        """過去 assistant ごとの生成の見出しの直後の位置（E-H16b・方式 a の区切り）。

        各過去 turn の自前会話の prompt（その assistant の直前までを生成プロンプト付きで描画）の見出しの直後。
        見つからない時は None（区切らない）。bounds と同じ順・同じ個数。
        """
        out: list[int | None] = []
        assistants = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
        for (end, _resp_end), i in zip(bounds, assistants, strict=False):
            own = tuple(self.tokenizer.encode(self.template.render(messages[:i], tools, kwargs)))
            found = generation_boundary(self.tokenizer, self.template, messages[:i], tools, kwargs, own)
            out.append(found if found is not None and found <= end else None)
        return out

    def _replay_history(self, prompt: tuple[int, ...], bounds: list[tuple[int, int]], executor: Executor,
                        kwargs: dict[str, Any], request_id: str, chunks: list[tuple[int, int]],
                        headings: list[int | None] | None = None) -> int:
        """方式 a: 過去 turn ごとに RequestFlow を作り、prompt 区間を P1s pool で prefill、応答を D1 pool で1 token ずつ
        decode として forward し、完了時に記録を登録する（自前会話と同じ手順）。KV の長さ（最後の応答の終わり）を返す。

        prompt 区間は、その区間の先頭から `prefill_chunk_tokens` ずつ区切って forward する（E-H12b）。区切りは chunks へ積む。
        headings は過去 turn ごとの生成の見出しの直後の位置（E-H16b、None は区切らない）。ライブの会話の境界と同じ区切りにする。
        応答を1 token ずつ流すため、この経路の prefill は decode の速さになる（長い履歴では遅い）。
        """
        effort = _p2t_effort(kwargs)
        pos = 0
        heads: list[int | None] = list(headings) if headings is not None else []
        for i, (end, resp_end) in enumerate(bounds):
            flow = RequestFlow(f"{request_id}#history{i}", self.store, self.params, prompt=prompt[:end], effort=effort,
                               cached_tokens=pos, expects_past=i > 0, budget=self.config.p2t_budget_slots)

            def decide(_mass: np.ndarray, flow: RequestFlow = flow) -> tuple[tuple[int, ...], ...]:
                if flow.decode_pool is None:
                    raise BlockError("BLOCK history decode pool is not decided")
                allowed_pool = _allowed(flow.decode_pool)
                if self.dynamic is not None:
                    utility = d1_utility(flow.prefill_mass, flow.effort, self.params)
                    self.residency.set_order(utility)
                    self._begin_gpu_turn(_mask_utility_to_pool(utility, allowed_pool))
                return allowed_pool

            if self.dynamic is not None:
                self.residency.set_order(p1s_utility(prompt[:end][-flow.p1s_input_tokens:], effort, self.params))
            self._end_gpu_turn()
            executor.pool.start_turn(_allowed(flow.prefill_pool), decide)
            observed = _Observed(self, flow)
            executor.observer = observed.observe
            # 自前会話の見出しの直後（E-H16b）で区切る: 過去 turn の prefill も、ライブの会話の境界と同じ区切りで計算する。
            heading = heads[i] if i < len(heads) else None
            for lo, hi in prefill_chunks_of(pos, pos, end, self.config.prefill_chunk_tokens, cut=heading):
                chunk = prompt[lo:hi]
                observed.begin(chunk, phase_prefill=True)
                executor.forward(chunk, phase="prefill", last_only=True)
                observed.end()
                chunks.append((lo, hi))
            for token in prompt[end:resp_end]:
                observed.begin((token,), phase_prefill=False)
                executor.forward((token,), phase="decode", last_only=True)
                observed.end()
            flow.complete(generated=np.asarray([*prompt[end:resp_end], IM_END], dtype=np.int64))
            pos = resp_end
        return pos

    def _begin_p2t(self, request_id: str, prompt: tuple[int, ...], cached: int, kwargs: dict[str, Any],
                   *, boundary: BoundaryObservation | None = None) -> _P2T:
        """過去 turn の記録を引き、この request の RequestFlow を作る（記録が無ければ has=False）。

        boundary（E-H16b）を与えたら、会話の境界の保存値から観測を始める（記録の照合による累積は使わない）。
        """
        effort = _p2t_effort(kwargs)
        cached_for_flow = min(cached, len(prompt) - 1)
        flow = RequestFlow(
            request_id,
            self.store,
            self.params,
            prompt=prompt,
            effort=effort,
            cached_tokens=cached_for_flow,
            expects_past=cached > 0 and boundary is None,
            budget=self.config.p2t_budget_slots,
            boundary=boundary,
        )
        report = P2TReport(flow.has, flow.lookup.matched_turn_id, len(prompt) - cached_for_flow, flow._prefill_observed_tokens,
                           p1s_source=flow.p1s_source, p1s_input_tokens=flow.p1s_input_tokens,
                           observation_source=flow.observation_source)
        return _P2T(flow, report)

    def _commit(self, prompt: tuple[int, ...], generated: list[int], executor: Executor, p2t: _P2T, finish: str,
                request_id: str, stop_token: int | None, boundary: Any, draft_boundary: Any = None, *,
                boundary_position: int = 0, boundary_p2t: BoundaryObservation | None = None) -> None:
        """完了時に会話の prefix を保持し、P2T の記録を登録する。

        次 turn の template 描画は、この turn の assistant を再描画する（生成の `<think>` 形とは一致しない場合がある）。
        よって KV の再利用は prompt の verbatim 一致だけで行う。P2T の記録も同じ prompt を prefix として登録する。
        生成列（stop_token を含む）は RequestFlow.complete の契約に合わせて記録する。
        drafter の tap 状態は、prompt 境界（draft_boundary）と生成の終わり（drafter の現在の状態）で保存する（E-F4）。
        """
        del request_id, finish
        # 実行器は生成の終わりの状態のまま保持する（splice で再利用）。prompt 境界は boundary で戻せる。
        forwarded = tuple(generated) if stop_token is not None else ()
        draft_revision = (None if self.config.speculative is None else
                          executor._conversation_hook("draft_conversation_position")(self.draft_source))
        if draft_revision is not None and draft_revision[0] != executor.position:
            raise BlockError("BLOCK conversation terminal drafter observation differs from live position")
        self._conversation = _Conversation(prefix=tuple(prompt), executor=executor, boundary=boundary,
                                           terminal=executor.snapshot_conversation(terminal=True), generated=forwarded, stop_token=stop_token,
                                           draft_boundary=draft_boundary, draft_terminal=None, draft_revision=draft_revision,
                                           boundary_position=boundary_position, boundary_p2t=boundary_p2t)
        if not generated:
            p2t.flow.fail("empty generation")
            return
        recorded = list(generated) + ([stop_token] if stop_token is not None else [])
        p2t.flow.complete(generated=np.asarray(recorded, dtype=np.int64))


class _Observed:
    """実行器の observer を RequestFlow へ橋渡しする。forward の境界と層の順序を検査する。

    投機の検証 forward は `begin_verify`〜`end_verify` で観測を積み、`accept_verify(k)` で採用分（KV に入った
    入力 k 個）だけを decode の観測に数える。不採用の位置・再 forward（観測を通らない）は数えない。
    """

    def __init__(self, engine: Engine, flow: RequestFlow) -> None:
        """対象の flow を持つ。"""
        self._engine = engine
        self._flow = flow
        self._pending: tuple[tuple[int, ...] | None, bool] | None = None
        self._verify_open = False

    def begin(self, tokens: tuple[int, ...], *, phase_prefill: bool) -> None:
        """forward の前に RequestFlow へ forward の開始を伝える。"""
        n = len(tokens)
        if phase_prefill:
            start = self._flow._cached_tokens + self._flow._prefill_seen
            self._flow.begin_forward(n, token_positions=tuple(range(start, start + n)))
        else:
            self._flow.begin_forward(n, tokens)

    def begin_verify(self, tokens: tuple[int, ...]) -> None:
        """投機の検証 forward を始める（decode の中だけ）。tokens は検証 block の入力（anchor＋草案）。"""
        self._flow.begin_verify(len(tokens), tokens)
        self._verify_open = True

    def observe(self, layer: int, logits: Any) -> None:
        """実行器の mask 前 logits を RequestFlow へ渡す（層ごと）。検証中は位置ごとの観測へ回す。BF16 は FP32 へ戻す。"""
        value = _to_numpy_fp32(logits)
        if self._verify_open:
            self._flow.observe_verify_layer(layer, value)
        else:
            self._flow.observe_layer(layer, value)

    def observe_verify_mass_all(self, mass_lne: Any) -> bool:
        """E-H36b / E-H38c: 検証 forward（`[L, N, E]`）または prefill（`observe_mass_sum` の `[L, 1, E]`）を一括受領する。"""
        if self._verify_open:
            self._flow.observe_verify_mass_all(mass_lne)
            return True
        return self._flow.observe_prefill_mass_all(mass_lne)

    def end(self) -> None:
        """forward の終わりに観測を閉じる（検証中は end_verify）。"""
        if self._verify_open:
            self._flow.end_verify()
            self._verify_open = False
        else:
            self._flow.end_forward()

    def accept(self, accepted: int) -> None:
        """検証 block のうち先頭 accepted 個（KV に入った入力）を decode の観測に数える。"""
        self._flow.accept_verify(accepted)



@dataclass
class _P2T:
    """1 request の P2T 状態（flow と報告）。"""

    flow: RequestFlow
    report: P2TReport


class _Accumulator:
    """確定差分（reasoning・content・calls）を積み、必要なら SSE 用に通知する。"""

    def __init__(self, on_delta: Callable[[Delta], None] | None) -> None:
        """空から始める。"""
        self._on_delta = on_delta
        self.reasoning = ""
        self.content = ""
        self.calls: list[ToolCall] = []

    def add(self, delta: Delta) -> None:
        """差分を加え、通知する。"""
        if not (delta.reasoning or delta.content or delta.calls):
            return
        self.reasoning += delta.reasoning
        self.content += delta.content
        self.calls.extend(delta.calls)
        if self._on_delta is not None:
            self._on_delta(delta)


def _require_p2t_backend(backend: Backend, config: EngineConfig) -> None:
    """動的 cache を実装していない MLX backend は、重みや置き場の構築前に拒否する（黙って固定 pool へ落とさない）。

    MLX の動的 cache は `dynamic_route_fn`（numpy の routing）を持つ backend だけが使える。
    MLX の投機（DFlash2）は、検証 block の routing（`dynamic_block_route_fn`）と置き場を持つ MLX backend だけが使える（E-G）。
    """
    is_mlx = backend.capabilities().device.startswith("mlx")
    if (config.p2t_mode == "dynamic" and is_mlx
            and not (callable(getattr(backend, "dynamic_route_fn", None)) and callable(getattr(backend, "make_dynamic_store", None)))):
        raise BlockError("BLOCK dynamic P2T routing is not supported by this MLX backend; use p2t_mode=fixed explicitly for comparison")
    if config.speculative is not None and is_mlx and not callable(getattr(backend, "dynamic_block_route_fn", None)):
        raise BlockError("BLOCK speculative decoding on MLX needs the MLX verify routing (dynamic_block_route_fn); "
                         "use --speculative off explicitly")


HISTORY_POOLS: tuple[str, ...] = ("a", "b", "c")


def _read_counts_of(fn: Callable[..., object]) -> Callable[[], dict[str, int]]:
    """backend の読み取り関数（dynamic_read_counts）を型付きで返す。戻りは expert 単位の読みの dict（int の値）。"""

    def read() -> dict[str, int]:
        value = fn()
        if not isinstance(value, dict):
            raise BlockError("BLOCK dynamic_read_counts must return a dict")
        return {str(k): int(v) for k, v in value.items()}

    return read


def _routing_receipt(backend: Backend, config: EngineConfig, dynamic: Any) -> dict[str, Any]:
    """起動の receipt（E-H12d）: 検証 block（decode を含む）の routing の経路名・明示か既定か・graph・理由。

    動的 P2T は backend の `routing_choice`（torch_device の `resolve_routing`）を使う。持たない backend（CPU 参照・MLX）は
    host routing。固定 pool（p2t_mode=fixed）は token ごとの動的 routing が無い。経路名と実際に作った routing の型
    （`DeviceDynamicRouting` か）・方式が食い違えば BLOCK する（receipt が実際の経路と違うことを許さない）。
    """
    if config.p2t_mode != "dynamic":
        return {"p2t_mode": config.p2t_mode, "routing": "fixed", "source": "default", "graphs": False,
                "reason": "p2t_mode=fixed has no per-token dynamic routing"}
    choice = getattr(backend, "routing_choice", None)
    if choice is None:
        doc: dict[str, Any] = {"routing": "host", "source": "default", "graphs": False,
                               "reason": "the backend has no device routing: host routing"}
    else:
        doc = dict(choice.document())
    # torch を使わない backend（MLX）へ torch を持ち込まない: module が未 import なら DeviceDynamicRouting は作られていない
    dd_mod = sys.modules.get("vtrino_engine.backends.torch_device.device_dynamic")
    built = dynamic.miss_mode if dd_mod is not None and isinstance(dynamic, dd_mod.DeviceDynamicRouting) else None
    expected = None if doc["routing"] == "host" else str(doc["routing"]).removeprefix("device_")
    if built != expected:
        raise BlockError(f"BLOCK routing receipt says {doc['routing']!r} but the engine built "
                         f"{'host routing' if built is None else 'device routing ' + repr(built)}")
    return {"p2t_mode": config.p2t_mode, **doc}


def routing_log_line(receipt: Mapping[str, Any]) -> str:
    """起動の log の 1 行（英語、利用者向け）。例: ``routing=device_check (default, CUDA graphs: on): <reason>``。"""
    graphs = "on" if receipt["graphs"] else "off"
    execution = receipt.get("execution", {})
    return (f"routing={receipt['routing']} ({receipt['source']}, CUDA graphs: {graphs}): {receipt['reason']}"
            f"; execution={execution}")


def _check_history_pool(value: object) -> str:
    """KV の無い会話の pool の方式（a・b・c）。語彙外は BLOCK。"""
    if value not in HISTORY_POOLS:
        raise BlockError(f"BLOCK history_pool must be {HISTORY_POOLS} one of: {value!r}")
    return str(value)


def _with_resolved_block(config: EngineConfig, root: Path, manifest_sha256: str) -> EngineConfig:
    """auto の投機を、配布 manifest の drafter block で解決した config を返す（予備の物理 slot を合わせるため、配布を読む前に行う）。

    pin（manifest の SHA）を先に照合する。drafter 項目が無い・block が不正なら、ここでは解決せず（auto のまま）後段の検査が理由付きで BLOCK する。
    明示の投機・None（off）は変えない。
    """
    from vtrino_engine.dist.io import file_pin, read_json, safe_path

    if not (isinstance(config.speculative, str) and config.speculative == SPECULATIVE_AUTO):
        return config
    if file_pin(safe_path(root, "vtrino-manifest.json"))["sha256"] != manifest_sha256:
        raise BlockError("BLOCK distribution manifest SHA does not match external pin")
    item = read_json(safe_path(root, "vtrino-manifest.json")).get("drafter")
    from vtrino_engine.dist.drafter_manifest import normalize_drafter_item

    if item is None:
        return config  # 後段がdrafter欠損を明示BLOCKする
    checked = normalize_drafter_item(item)
    return replace(config, speculative=None if checked["block"] == 1 else SpeculativeConfig(block=checked["block"]))


def is_mlx_backend(backend: Any) -> bool:
    """MLX の backend か（capabilities の device が mlx で始まる）。"""
    return bool(backend.capabilities().device.startswith("mlx"))


def _drafter_revision(loaded: Any, speculative: SpeculativeConfig | None, root: Path, mlx: bool) -> str | None:
    """観測に出す drafter の revision。投機なしは None。MLX は配布の manifest 項目から読む（reference は読込み済みの値）。"""
    if speculative is None:
        return None
    if not mlx:
        return loaded.drafter.revision if loaded.drafter is not None else None
    from vtrino_engine.dist.io import read_json, safe_path

    return str(read_json(safe_path(root, "vtrino-manifest.json"))["drafter"]["revision"])


def _resolve_mlx_speculation(config: EngineConfig, root: Path, manifest_sha256: str, loaded: Any,
                             weights: dict[str, Any], backend: Any) -> tuple[SpeculativeConfig | None, Any]:
    """MLX の投機の設定と草案の出し手（E-G）。drafter は配布の MLX 版（torch を読まない）から作る。

    規則は `_resolve_speculation` と同じ（auto は manifest の block・明示は一致・drafter 無しは BLOCK）。
    embed・lm_head は target と同じ MLX の復元（`_dense_bf16`: BF16 はそのまま、E4M3 は厳密 BF16 へ復元できる時だけ）。
    """
    from vtrino_engine.backends.mlx.drafter_loader import load_mlx_drafter
    from vtrino_engine.dist.io import read_json, safe_path

    spec = config.speculative
    manifest = read_json(safe_path(root, "vtrino-manifest.json"))
    files = manifest.get("files", {})
    # E-H19: drafter は target の embed（host の表から行だけ）と lm_head（target の線形、FP8）を共有し、丸ごとの BF16 の
    # 複製（各 約 1.27GB）を持たない。embed の行は従来の `dense_matrix_bf16` の行と bit 一致。lm_head は target の
    # `linear`（tile・既定 on の FP8 kernel）で、草案の logits は従来の丸ごとの BF16 の積と僅かに違いうる（草案だけ。出力は検証で決まる）。
    embed_table = weights["embed.weight"]
    lm_head_weights = {k: weights[k] for k in ("lm_head.weight", "lm_head.weight.scale") if k in weights}

    def embed_rows(ids: Any) -> Any:
        return backend.embedding(tuple(int(i) for i in ids), embed_table)

    def lm_head_fn(x: Any) -> Any:
        return backend.linear(x, lm_head_weights, "lm_head.weight")

    got = load_mlx_drafter(root, manifest, files, hidden=loaded.cfg.hidden, embed=embed_rows, lm_head=lm_head_fn)
    if got is None:
        raise BlockError("BLOCK the distribution has no DFlash2 drafter (drafter/ and manifest drafter item); "
                         "use --speculative off explicitly for a comparison run without speculation")
    checked, source = got
    block = checked["block"]
    if isinstance(spec, SpeculativeConfig):
        if spec.block not in (4, 8):
            raise BlockError(f"BLOCK speculative block {spec.block} does not match the distribution drafter block {block}")
        block = spec.block
    return SpeculativeConfig(block=block), source


def _resolve_speculation(config: EngineConfig, loaded: Any, weights: dict[str, Any],
                         backend: Any = None) -> tuple[SpeculativeConfig | None, Any]:
    """配布の drafter から投機の設定と草案の出し手を決める（E-F4）。

    - auto（既定）: drafter が無い配布は理由付き BLOCK（黙って投機なしにしない）。block は manifest の値を使う。
    - 明示の SpeculativeConfig: drafter の block と一致しなければ BLOCK（黙って直さない）。drafter が無ければ BLOCK。
    - None（off・比較用）: 投機なし。drafter の有無は問わない。
    weights は実行器が使う重み（device へ置いた後の値）。drafter の embed・lm_head は同じ値を使う。
    MLX の投機は E-G 以降（`_require_p2t_backend` で別途 BLOCK）。
    """
    spec = config.speculative
    if spec is None:
        return None, None
    drafter = getattr(loaded, "drafter", None)
    if drafter is None:
        raise BlockError("BLOCK the distribution has no DFlash2 drafter (drafter/ and manifest drafter item); "
                         "use --speculative off explicitly for a comparison run without speculation")
    chosen_block = drafter.block
    if isinstance(spec, SpeculativeConfig):
        if spec.block not in (4, 8):
            raise BlockError(f"BLOCK speculative block {spec.block} does not match the distribution drafter block {drafter.block}")
        chosen_block = spec.block
    from vtrino_engine.backends.reference.distribution_drafter import distribution_drafter

    head_fn = None
    if config.drafter_shared_head:
        linear = getattr(backend, "linear", None)
        if not callable(linear):
            raise BlockError("BLOCK drafter_shared_head needs a backend with the target linear")
        head_weights = {k: weights[k] for k in ("lm_head.weight", "lm_head.weight.scale") if k in weights}

        def head_fn(x: Any) -> Any:
            return linear(x, head_weights, "lm_head.weight")

    source = distribution_drafter(weights=drafter.weights, shape=drafter.shape, target_weights=weights, head_fn=head_fn)
    if getattr(backend, "drafter_graph", False):
        # E-H22c（既定 off）: 草案の device の計算を backend の CUDA graph（OpGraphs）で再生する（草案は eager と同じ）
        source.graphs_of = lambda: getattr(backend, "_graphs", None)
    return SpeculativeConfig(block=chosen_block), source


def _p2t_effort(kwargs: dict[str, Any]) -> str:
    """P2T の effort: 思考ありは request の reasoning_effort（既定 xhigh）、思考なしは non-thinking。語彙外は BLOCK。"""
    effort = str(kwargs.get("reasoning_effort", DEFAULT_EFFORT)) if kwargs.get("enable_thinking", True) else "non-thinking"
    if effort not in EFFORTS:
        raise BlockError(f"BLOCK P2T effort is outside the vocabulary: {effort!r}")
    return effort


def _allowed(rows: np.ndarray) -> tuple[tuple[int, ...], ...]:
    """P2T の層×expert の pool（bool）を、層ごとの許可 expert ID の tuple にする。"""
    return tuple(tuple(int(e) for e in np.flatnonzero(row)) for row in rows)


def _mask_utility_to_pool(utility: np.ndarray, allowed: tuple[tuple[int, ...], ...]) -> np.ndarray:
    """decode_pool に実際に含まれる expert を必ず GPU 段へ優先配置するための utility 変換。
    pool 外 key で GPU slot を空費し、常駐 pool 内 key が RAM 段へ押し出される現象を防ぐ。"""
    u = np.asarray(utility, dtype=np.float64)
    in_pool = np.zeros(u.shape, dtype=np.bool_)
    for layer_i, exps in enumerate(allowed):
        if exps:
            in_pool[layer_i, list(exps)] = True
    u_min = float(np.min(u))
    span = float(np.max(u)) - u_min
    scale = 1.0 / (span + 1.0)
    return np.where(in_pool, u, (u_min - 2.0) + (u - u_min) * scale)


def output_limit(prompt_len: int, max_tokens: int | None, *, max_total_tokens: int, max_output_tokens: int, verify_block: int) -> int:
    """出力の上限（文脈の末尾の規則、A31 の案 C と同じ）。上限に届く・余地が無い・明示の max_tokens が余地を超える時は RequestLimitError。

    検証 block（投機の長さ B）の書込みが文脈の上限を超えないよう、末尾に B−1 token を残す: 余地 = max_total − prompt − (B−1)。
    学生 engine の serve（V1-Flash の A31）も同じ規則にして、配布と評価の末尾の挙動を揃える（評価は配布の設計で測る）。
    明示の max_tokens は黙って縮めない（学生側 `gb2_sampling.resolve_max_tokens` と同じ）。省略時は余地まで。
    """
    if prompt_len >= max_total_tokens:
        raise RequestLimitError(f"BLOCK prompt ({prompt_len} tokens) reaches the total limit {max_total_tokens}")
    room = max_total_tokens - prompt_len - (verify_block - 1)
    if room < 1:
        raise RequestLimitError(f"BLOCK prompt leaves no output room (context limit {max_total_tokens}, "
                                f"{verify_block - 1} tokens reserved for the verify block)")
    if max_tokens is not None and max_tokens > room:
        raise RequestLimitError(f"BLOCK max_tokens {max_tokens} exceeds the output room {room} "
                                f"(context limit {max_total_tokens} − prompt {prompt_len} − verify reserve {verify_block - 1})")
    return min(max_output_tokens, room) if max_tokens is None else min(max_output_tokens, max_tokens)


def generation_boundary(tokenizer: ChatTokenizer, template: ChatTemplate, messages: list[dict[str, Any]],
                        tools: list[dict[str, Any]] | None, kwargs: Mapping[str, Any], prompt: tuple[int, ...]) -> int | None:
    """会話の境界 B（E-H16b）: 生成の見出し `<|im_start|>assistant\\n` の直後の token 位置。見つからなければ None。

    次の request は過去の assistant を見出しで始め、その後は思考・本文で変わる。この位置までは token 列が一致する（07 で確認）。
    B は prompt の末尾から決める: 生成の見出しの残り（`render(gen=True)` と `render(gen=False)` の差から見出しを除いた文字列、
    思考ありは `<think>\\n`）を k token として B = len(prompt) − k。検査: prompt[B:] がその k token、prompt[B-3:B] が見出し。
    描画の長さからは決めない（splice の prompt は思考込みの生成列で、描画と token 列が違うため。H16b のレビューで修正）。
    どちらかを満たさなければ None（呼出側が prompt-end と出す）。
    """
    heading = tuple(tokenizer.encode(GENERATION_HEADING))
    if not heading or len(prompt) < len(heading):
        return None
    base_text = template.render(messages, tools, kwargs, add_generation_prompt=False)
    full_text = template.render(messages, tools, kwargs)
    if not full_text.startswith(base_text) or not full_text[len(base_text):].startswith(GENERATION_HEADING):
        return None
    rest = tuple(tokenizer.encode(full_text[len(base_text) + len(GENERATION_HEADING):]))
    boundary = len(prompt) - len(rest)
    if boundary < len(heading) or tuple(prompt[boundary:]) != rest:
        return None
    if tuple(prompt[boundary - len(heading):boundary]) != heading:
        return None
    return boundary


def prefill_chunks_of(head: int, start: int, end: int, size: int, *, cut: int | None = None) -> list[tuple[int, int]]:
    """prefill の区間 [start, end) を、新しい区間の先頭 head から size ずつの格子で区切った forward の列（E-H12b）。

    格子は head＋k×size（区間の内側の点だけ）。最後の区切りは残りの token。方式 c の区間（pool の切替え）は呼出側が
    区間ごとに呼ぶので、区間の境界でも切れる。cut（E-H16b の会話の境界 B）は区間の内側にあれば区切りに足す（外・端は足さない）。
    空の区間・head が区間より後・size が正の整数でないものは BLOCK。
    """
    if type(size) is not int or size < 1:
        raise BlockError("BLOCK prefill_chunk_tokens must be a positive integer")
    if not 0 <= head <= start < end:
        raise BlockError(f"BLOCK prefill interval must be non-empty and start at or after the new-interval head: "
                         f"head={head} start={start} end={end}")
    first = start + (-(start - head)) % size  # start より後（または同じ）の最初の格子点
    grid = [start, *range(first if first > start else first + size, end, size), end]
    if cut is not None and start < cut < end:
        grid = sorted({*grid, cut})
    return list(itertools.pairwise(grid))


def _tap_rows(taps: dict[int, Any], count: int) -> list[dict[int, Any]]:
    """forward の tap（層 → [count, H] の handle）を、位置ごとの dict の列（入力順）にする。

    行の取り出しは torch の tensor の行の添字だけ（読取り。状態を変えない）。形が合わなければ BLOCK。
    """
    rows: list[dict[int, Any]] = [{} for _ in range(count)]
    for layer, value in taps.items():
        shape = tuple(getattr(value, "shape", ()))
        if len(shape) != 2 or shape[0] != count:
            raise BlockError(f"BLOCK prefill tap must be [positions, H]: layer {layer} {shape}")
        for j in range(count):
            rows[j][layer] = value[j]
    return rows


def _tap_window(rows: list[dict[int, Any]], *, window: int | None) -> list[dict[int, Any]]:
    """prefill の tap のうち、drafter の文脈に要る直近 window 行だけを残す（A10）。

    drafter（DFlashDraftSource）は直近 window 行しか保持しないため、全 prompt 分の tap を list で持つ必要はない。
    window が None（窓を持たない draft source）は切らない（従来どおり全量）。観測の総数は呼出し側が別に数える。
    """
    if window is None:
        return rows
    if type(window) is not int or window < 1:
        raise BlockError("BLOCK drafter window must be a positive integer")
    return rows[-window:] if len(rows) > window else rows


def _drafter_window(source: Any) -> int | None:
    """draft source の文脈の窓（直近の行数）。shape を持たない source は None（窓で切らない）。"""
    shape = getattr(source, "shape", None)
    window = getattr(shape, "window", None)
    return window if type(window) is int else None


def _observe_prefill(source: Any, taps: list[dict[int, Any]], total: int) -> None:
    """prefill の tap を draft source へ渡す。total は全位置の数、taps は末尾の窓（A10）。

    窓で切った観測は observe_skipped（観測数だけ進める）と窓内の行の observe_inputs で渡し、観測の総数を保つ。
    窓を持たない source は taps が全量（len(taps) == total）なので、従来の observe_inputs だけで渡す。
    """
    if total < len(taps):
        raise BlockError("BLOCK prefill taps kept more rows than the observed positions")
    if total > len(taps):
        skip = getattr(source, "observe_skipped", None)
        if not callable(skip):
            raise BlockError("BLOCK the draft source must observe the full prefill (no window support)")
        skip(total - len(taps))
    source.observe_inputs(tuple(taps))


def _to_numpy_fp32(value: Any) -> np.ndarray:
    """tensor（BF16 を含む、device 上も可）を host の FP32 numpy にする。P2T の観測はこの精度で十分（mass は FP64 で集計）。

    torch は .float() と .cpu()、MLX の配列は astype(float32) で同じ値を得る（MLX の値は変えない）。
    """
    to_float = getattr(value, "float", None)
    if callable(to_float):
        return np.asarray(to_float().detach().cpu().numpy(), dtype=np.float32)
    if type(value).__module__.startswith("mlx."):
        import mlx.core as mx

        return np.asarray(mx.array(value).astype(mx.float32), dtype=np.float32)
    return np.asarray(value, dtype=np.float32)


def _tool_schemas(tools: list[dict[str, Any]] | None) -> dict[str, dict[str, Any]] | None:
    """提示された tool の schema（名前→parameters）。tool 無しは None（tool 解析を行わない）。"""
    if not tools:
        return None
    return {t["function"]["name"]: t["function"].get("parameters", {}) for t in tools}


@lru_cache(maxsize=1)
def _toy_model() -> Any:
    """合成重みは seed 固定で決定的・読取り専用。プロセス内で1回だけ作る（検査の時間を抑える）。"""
    from vtrino_engine.backends.reference.synthetic import synthetic_model

    return synthetic_model(toy_geometry())


def toy_geometry() -> Geometry:
    """48 層・512 expert（P2T の寸法と一致）。隠れ幅・語彙だけを縮める。検査専用。"""
    return Geometry(layers=48, hidden=16, lowrank=8, experts=512, top_k=10, intermediate=16, shared_intermediate=16,
                    vocab=248320, key_heads=1, value_heads=2, key_dim=8, value_dim=8, query_heads=2, kv_heads=1,
                    head_dim=16, rotary_dim=4, index_heads=2, index_dim=8, block_budget=2, ple_dim=16,
                    heads_per_ngram=1, ngram_base=13, vocab_divisor=8, eos=248044, max_tokens=262144)
