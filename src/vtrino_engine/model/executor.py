"""共通の実行手順。Vtrino-V1-Flash の 48 層 forward を、backend の操作の呼出し列としてだけ書く。

順序の正本:
- vLLM 0.31.0 qwen4_exp/nvidia/model.py:174-332（Qwen4ExpDecoderLayer.forward・Qwen4ExpModel.forward）
- 学習側の一層参照 Vtrino-V1-Flash/src/vtrino/train/ga2_group.py:623-643（layer_forward）

各層: PLE（該当層のみ）→ attention HC mix → GDN または QSA → HC combine（inject）
    → MoE HC mix → mask 前の観測 → 許可集合内 top-10 → routed MoE＋shared → HC combine（inject）。
最後の final HC で単一 stream を作り、lm_head の logits を返す（final norm は無い: model.py の LogitsProcessor 直結）。

prefill と decode は同じ手順（token 数だけが違う）。投機的デコードの口（実装はしない）:
- taps: 指定層（既定 5,15,25,35,45、0 始まり）の HC 4 stream 平均（読取りのみ）。
- block: 1 回の forward に複数 token を入れられる。state は snapshot/restore で戻す。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from vtrino_engine.backends.base import Backend, Geometry, Route, Sampling
from vtrino_engine.backends.handles import StateHandle, TensorHandle
from vtrino_engine.errors import BlockError
from vtrino_engine.model.pool import Phase, TwoPhasePool
from vtrino_engine.routed.dynamic import Key

SPEC_TAP_LAYERS: tuple[int, ...] = (5, 15, 25, 35, 45)


@dataclass(frozen=True)
class StepResult:
    """1 forward の結果。logits は last_only なら最後の位置だけ。taps は投機用の HC 平均。"""

    logits: TensorHandle
    taps: dict[int, TensorHandle]
    positions: tuple[int, ...]


@dataclass(frozen=True)
class ExecSnapshot:
    """forward 境界の完全な checkpoint（backend 状態・位置・観測数・pool 状態）。"""

    state: StateHandle
    position: int
    observed: int
    pool: Any
    dynamic: tuple[Key, ...] | None = None


@dataclass
class Executor:
    """単一 sequence の実行器。全層の手順だけを持ち、tensor は backend の handle としてだけ扱う。"""

    backend: Backend
    cfg: Geometry
    weights: Mapping[str, TensorHandle]
    experts: Mapping[int, Mapping[int, Mapping[str, TensorHandle]]]
    pool: TwoPhasePool
    kv_scale: Mapping[int, float]
    identity: str
    spec_taps: tuple[int, ...] = SPEC_TAP_LAYERS
    observer: Callable[[int, Any], None] | None = None
    dynamic: Any = None  # routed.dynamic_runtime.DynamicRouting（全部動的 cache の routing。None なら従来の pool）
    verify_semantics: str = "union"  # 検証 block の規則（既定は union。causal は比較用の明示指定）
    state: StateHandle = field(init=False)
    position: int = field(default=0, init=False)
    observed_tokens: int = field(default=0, init=False)
    _phase: str = field(default="prefill", init=False)
    _verify_tokens: int = field(default=0, init=False)
    _verify_positions: tuple[int, ...] = field(default=(), init=False)

    def __post_init__(self) -> None:
        """設定の整合（層数・QSA の K scale・expert の所在）を先に検査する。"""
        if self.pool.layers != self.cfg.layers or self.pool.experts != self.cfg.experts:
            raise ValueError("pool layer count and expert count do not match geometry")
        for layer in range(self.cfg.layers):
            if self.cfg.is_qsa(layer) and layer not in self.kv_scale:
                raise ValueError(f"QSA layer {layer} has no K scale")
            if len(self.experts.get(layer, {})) != self.cfg.experts:
                raise ValueError(f"layer {layer} routed expert count mismatch")
        self.state = self.backend.new_state(self.cfg, self.identity)

    def _dynamic_logits(self, logits: Any) -> Any:
        """動的 cache の routing 用に logits を FP32 の torch tensor として渡す（backend の handle をそのまま使う）。"""
        return logits

    def forward(self, tokens: tuple[int, ...], *, phase: Phase, last_only: bool = False) -> StepResult:
        """token 列を 1 forward する。phase は pool の選択だけに使い、計算手順は同一。

        動的 cache の decode（phase=decode）は P2T v2 の block 規則（1 token の検証 block）で行う:
        forward の途中では cache を変えず、読込みは予備 slot へ置き、forward の終わりに使用と読込みを反映する。
        これは検証 forward（`forward_verify`）の B=1 と bit 一致する（同じ式・同じ規則）。prefill は従来どおり chunk 単位。
        """
        if not tokens:
            raise ValueError("empty token sequence is not executed")
        if phase == "decode" and self.dynamic is not None and len(tokens) == 1 and hasattr(self.dynamic, "begin_block"):
            return self._decode_block_one(tokens, last_only=last_only)
        b, cfg = self.backend, self.cfg
        positions = tuple(range(self.position, self.position + len(tokens)))
        self.pool.begin(phase)
        self._phase = phase
        if self.dynamic is not None:
            self.dynamic.begin_token(len(tokens))
        h = b.hc_expand(b.embedding(tokens, self.weights["embed.weight"]), cfg)
        taps: dict[int, TensorHandle] = {}
        for layer in range(cfg.layers):
            h = self._layer(layer, h, tokens, positions)
            if layer in self.spec_taps:
                taps[layer] = b.hc_mean(h, cfg)
        final, _ = b.hc_mix(h, self.weights, cfg, "final_hc.", final=True)
        if last_only:
            final = b.rows(final, (len(tokens) - 1,))
        logits = b.linear(final, self.weights, "lm_head.weight")
        self.position += len(tokens)
        self.observed_tokens += len(tokens)
        if self.dynamic is not None:
            self.dynamic.end_forward(phase)
        return StepResult(logits, taps, positions)

    def _decode_block_one(self, tokens: tuple[int, ...], *, last_only: bool) -> StepResult:
        """decode 1 token を検証 block（B=1）の規則で実行し、forward の終わりに反映する（P2T v2 の decode 規則）。

        検証 forward と同じ経路（`forward_verify` → `commit_verify(1)`）を使う。`dynamic` は検証 block の口を持つ必要がある。
        """
        if not hasattr(self.dynamic, "begin_block"):
            raise BlockError("BLOCK decode needs the block-capable dynamic cache (p2t_mode=dynamic)")
        result = self.forward_verify(tokens, last_only=last_only)
        self.commit_verify(1)
        return result

    def _layer(self, layer: int, h: TensorHandle, tokens: tuple[int, ...], positions: tuple[int, ...]) -> TensorHandle:
        """1 層の共通手順。順序を変えると数値が変わるので、この関数だけが正本。"""
        b, cfg, w = self.backend, self.cfg, self.weights
        p = f"layers.{layer}."
        if layer in cfg.ple_layers:
            h = b.ple(h, tokens, w, self.state, layer, cfg)
        mixed_a, inj_a = b.hc_mix(h, w, cfg, p + "attn_hc.")
        if cfg.is_qsa(layer):
            q, k, v, gate = b.qsa_project(mixed_a, w, layer, positions, cfg)
            b.kv_append(self.state, layer, k, v, k_scale=self.kv_scale[layer])
            selection = b.qsa_index(mixed_a, w, self.state, layer, positions, cfg)
            core = b.qsa_attention(q, gate, selection, self.state, layer, positions, cfg)
            attn = b.linear(core, w, p + "self_attn.o_proj.weight")
        else:
            attn = b.gdn(mixed_a, w, self.state, layer, cfg)
        h = b.hc_combine(h, attn, inj_a, cfg)
        mixed_m, inj_m = b.hc_mix(h, w, cfg, p + "mlp_hc.")
        logits = b.linear(mixed_m, w, p + "mlp.gate.weight")
        self.pool.observe(layer, b.observe(logits))  # mask 前の観測（許可集合の選択より前）
        if self.observer is not None:
            self.observer(layer, logits)  # P2T 記録用の mask 前 logits（同じ点・読取りのみ）
        if self.dynamic is not None:
            # 動的 cache（全部動的・LRU・閾値＋上限）。読込みは置き場が行い、Route を既存の routed_moe へ渡す。
            # overlap 方針では、読込みの完了を routed 計算の直前まで遅らせ、その間に shared expert の計算を重ねる。
            route: Route = self.dynamic.route_layer(layer, self._dynamic_logits(logits), self._phase)
            if self.dynamic.overlap_mode == "overlap":
                shared = b.shared_expert(mixed_m, w, p + "mlp.")
                self.dynamic.await_loads()
                routed = b.routed_moe(mixed_m, route, self.experts[layer], {e: e for e in self.experts[layer]})
                moe = b.add(routed, shared)
                return b.hc_combine(h, moe, inj_m, cfg)
        else:
            route = b.route(logits, self.pool.allowed(layer))
        routed = b.routed_moe(mixed_m, route, self.experts[layer], {e: e for e in self.experts[layer]})
        shared = b.shared_expert(mixed_m, w, p + "mlp.")
        moe = b.add(routed, shared)
        return b.hc_combine(h, moe, inj_m, cfg)

    def forward_verify(self, tokens: tuple[int, ...], *, last_only: bool = False) -> StepResult:
        """検証 forward: 多 token（B 位置）を 1 回の forward で通す。cache の反映は `commit_verify` で block 末に行う。

        動的 cache（`dynamic` の検証 block）が必要。層の手順は `forward` と同じで、routing だけが block 規則
        （`route_block_layer`: 予備 slot・union/causal）になる。last_only は forward と同じ意味。
        戻りの logits は各位置（last_only なら最後）の値。state・position は進むが、cache は commit まで変わらない。
        """
        if not tokens:
            raise ValueError("empty token sequence is not executed")
        if self.dynamic is None or not hasattr(self.dynamic, "begin_block"):
            raise BlockError("BLOCK verify forward needs the dynamic cache (p2t_mode=dynamic)")
        b, cfg = self.backend, self.cfg
        positions = tuple(range(self.position, self.position + len(tokens)))
        self.pool.begin("decode")
        self._phase = "decode"
        self.dynamic.begin_block(len(tokens), semantics=self.verify_semantics)
        h = b.hc_expand(b.embedding(tokens, self.weights["embed.weight"]), cfg)
        taps: dict[int, TensorHandle] = {}
        for layer in range(cfg.layers):
            h = self._verify_layer(layer, h, tokens, positions)
            if layer in self.spec_taps:
                taps[layer] = b.hc_mean(h, cfg)
        final, _ = b.hc_mix(h, self.weights, cfg, "final_hc.", final=True)
        if last_only:
            final = b.rows(final, (len(tokens) - 1,))
        logits = b.linear(final, self.weights, "lm_head.weight")
        self._verify_tokens = len(tokens)
        self._verify_positions = positions
        return StepResult(logits, taps, positions)

    def commit_verify(self, accepted: int) -> int:
        """検証 block の反映（先頭 accepted 個の token を採用）。採用分だけ位置・観測を進め、LRU を block 末に反映する。

        戻りは反映した読込みの件数。採用 0 の場合は位置を進めず、block を捨てる（cache は変えない）。
        """
        n = self._verify_tokens
        if type(accepted) is not int or not 0 <= accepted <= n:
            raise BlockError("BLOCK accepted tokens must be between 0 and the verify block size")
        if accepted == 0:
            self.dynamic.discard_block()
            return 0
        installed = int(self.dynamic.commit_block(accepted))
        self.position += accepted
        self.observed_tokens += accepted
        if self.dynamic is not None:
            self.dynamic.end_forward("decode")
        return installed

    def _verify_layer(self, layer: int, h: TensorHandle, tokens: tuple[int, ...], positions: tuple[int, ...]) -> TensorHandle:
        """検証 forward の 1 層。routing だけが block 規則になる（`_layer` と同じ手順）。"""
        b, cfg, w = self.backend, self.cfg, self.weights
        p = f"layers.{layer}."
        if layer in cfg.ple_layers:
            h = b.ple(h, tokens, w, self.state, layer, cfg)
        mixed_a, inj_a = b.hc_mix(h, w, cfg, p + "attn_hc.")
        if cfg.is_qsa(layer):
            q, k, v, gate = b.qsa_project(mixed_a, w, layer, positions, cfg)
            b.kv_append(self.state, layer, k, v, k_scale=self.kv_scale[layer])
            selection = b.qsa_index(mixed_a, w, self.state, layer, positions, cfg)
            core = b.qsa_attention(q, gate, selection, self.state, layer, positions, cfg)
            attn = b.linear(core, w, p + "self_attn.o_proj.weight")
        else:
            attn = b.gdn(mixed_a, w, self.state, layer, cfg)
        h = b.hc_combine(h, attn, inj_a, cfg)
        mixed_m, inj_m = b.hc_mix(h, w, cfg, p + "mlp_hc.")
        logits = b.linear(mixed_m, w, p + "mlp.gate.weight")
        self.pool.observe(layer, b.observe(logits))
        if self.observer is not None:
            self.observer(layer, logits)
        routed_block = self.dynamic.route_block_layer(layer, logits)
        self.dynamic.await_block_loads()  # 予備の発行を待つ（device slot の予備を計算に読む前に完了させる。decode の await と同じ順序）
        route = Route(ids=routed_block.ids, weights=routed_block.weights)
        routed = b.routed_moe(mixed_m, route, self.experts[layer], {e: e for e in self.experts[layer]})
        shared = b.shared_expert(mixed_m, w, p + "mlp.")
        moe = b.add(routed, shared)
        return b.hc_combine(h, moe, inj_m, cfg)

    def snapshot(self) -> ExecSnapshot:
        """forward 境界の checkpoint。block 検証の棄却後の復元に使う。"""
        dynamic = None if self.dynamic is None else self.dynamic.resident.snapshot()
        return ExecSnapshot(self.backend.snapshot(self.state), self.position, self.observed_tokens, self.pool.snapshot(), dynamic)

    def restore(self, snap: ExecSnapshot) -> None:
        """同じ実行器の checkpoint だけを戻し、常駐集合と LRU の並びを readback する。"""
        if (self.dynamic is None) != (snap.dynamic is None):
            raise BlockError("BLOCK dynamic cache snapshot mode mismatch")
        if self.dynamic is not None:
            self.dynamic.resident.restore(snap.dynamic)
            if self.dynamic.resident.snapshot() != snap.dynamic:
                raise BlockError("BLOCK dynamic cache snapshot restore mismatch (resident set or LRU order)")
        self.backend.restore(self.state, snap.state)
        self.position, self.observed_tokens = snap.position, snap.observed
        self.pool.restore(snap.pool)

    def sampling_default(self) -> Sampling:
        """配布の既定（Qwen 推奨の思考あり・presence 0、自動変更しない）。"""
        return Sampling()
