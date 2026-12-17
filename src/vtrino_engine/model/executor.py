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
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from vtrino_engine.backends.base import Backend, Geometry, Route, Sampling
from vtrino_engine.backends.handles import StateHandle, TensorHandle
from vtrino_engine.errors import BlockError
from vtrino_engine.model.pool import Phase, TwoPhasePool
from vtrino_engine.p2t import LAYERS
from vtrino_engine.routed.dynamic import Key
from vtrino_engine.speculative import (
    RoundDecision,
    decide_round,
    decide_round_greedy_ids,
)

SPEC_TAP_LAYERS: tuple[int, ...] = (5, 15, 25, 35, 45)


class _VerifyRedo(Exception):  # 内部の制御（executor の外へ出さない）
    """device routing の optimistic な検証 forward で読込みが要る層があった（forward 末の印）。token の前へ戻してやり直す。"""


@dataclass(frozen=True)
class SpecRound:
    """投機の 1 round の結果。tokens は確定した token 列（草案の採用分＋bonus）、accepted は採用した草案の数。

    logits は検証 forward の行（[B, V] の handle）、replayed は採用 k<B の再 forward の token 数（全採用・採用 0 は 0）、
    installed は block 末に LRU へ入った読込みの件数。
    inputs は KV に入った入力の数（anchor を含む。停止で打ち切った時は停止位置までに縮む）。
    taps は KV に入った入力ごとの tap（層 5/15/25/35/45 の HC 平均。入力順の dict の列。検証と再 forward で同じ式）。
    """

    tokens: tuple[int, ...]
    accepted: int
    logits: TensorHandle
    replayed: int
    installed: int
    rejected_loads: tuple[Key, ...] = ()  # 不採用 token（位置 k 以降）の読込み。commit で LRU 先頭へ入る（検査用の観測）
    inputs: int = 0
    taps: tuple[dict[int, Any], ...] = ()


@dataclass(frozen=True)
class _RoundCheckpoint:
    """投機 round の巻戻し用の checkpoint（backend 状態・位置・観測・pool）。動的 cache の並びは持たない（block 中は変わらない）。

    light（E-H12c）: backend 状態が軽い checkpoint（`snapshot_light`、値を複製しない）か。軽い checkpoint は次の 1 forward の
    前へ戻すためだけのもので、restore の後にもう 1 回戻せる（読む面は再 forward でも書かれない）。それ以上進んだ後の restore は
    backend が BLOCK する。
    """

    state: StateHandle
    position: int
    observed: int
    pool: Any
    light: bool = False


def _greedy_argmax_rows(logits: TensorHandle) -> tuple[int, list[int]] | None:
    """E-H33: penalty なし greedy 用の device 上 argmax（[B, V] の host 転送を B 個の整数に縮める）。非対応型は None。"""
    if type(logits).__module__.startswith("mlx."):
        import mlx.core as mx

        t_mx: Any = logits
        if t_mx.ndim == 3:
            t_mx = t_mx[0]
        if t_mx.ndim != 2:
            raise BlockError("BLOCK verify logits must be [positions, vocab]")
        vocab = int(t_mx.shape[1])
        if vocab < 1:
            raise BlockError("BLOCK distribution needs a 1-D logits row")
        top_ids = mx.argmax(t_mx, axis=-1)
        has_nan = mx.any(mx.isnan(t_mx))
        mx.eval(top_ids, has_nan)
        if bool(has_nan.item()):
            return None  # NaN は CPU 参照経路の検査へ委ねる
        ids_raw: Any = top_ids.tolist()
        return vocab, [int(v) for v in ids_raw]
    argmax = getattr(logits, "argmax", None)
    detach = getattr(logits, "detach", None)
    shape = getattr(logits, "shape", None)
    if not (callable(argmax) and callable(detach) and isinstance(shape, tuple)):
        return None
    t: Any = logits
    if len(shape) == 3:
        t = t[0]
        shape = tuple(t.shape)
    if len(shape) != 2:
        raise BlockError("BLOCK verify logits must be [positions, vocab]")
    vocab = int(shape[1])
    if vocab < 1:
        raise BlockError("BLOCK distribution needs a 1-D logits row")
    ids = [int(v) for v in t.argmax(dim=-1).detach().cpu().tolist()]
    return vocab, ids


def _host_rows(logits: TensorHandle) -> Any:
    """検証 forward の logits を FP64 の numpy [B, V] にする（採否の入力）。CPU 参照（torch）と MLX（mx 配列）の両方。

    torch の tensor は .double().cpu()、mx 配列は float32 へ広げてから numpy（値は変えない）。それ以外は BLOCK。
    """
    if type(logits).__module__.startswith("mlx."):
        mlx_logits: Any = logits
        arr = np.asarray(np.array(mlx_logits.astype(mx_float32())), dtype=np.float64)
    else:
        to_float = getattr(logits, "double", None)
        if not callable(to_float):
            raise BlockError("BLOCK speculative decoding needs reference (torch) or MLX logits")
        arr = np.asarray(to_float().detach().cpu().numpy(), dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        raise BlockError("BLOCK verify logits must be [positions, vocab]")
    return arr


def mx_float32() -> Any:
    """MLX の float32 dtype（mlx は MLX backend の経路だけで import する。torch を読まない）。"""
    import mlx.core as mx

    return mx.float32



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


@dataclass(frozen=True, eq=False)
class ConversationSnapshot:
    """会話の不透明印。boundaryだけが小状態/pool/LRUを持ち、terminalはliveの照合だけ。"""

    owner: object
    state_owner: int
    cfg: Geometry
    identity: str
    position: int
    observed: int
    revision: tuple[object, ...]
    terminal: bool
    state: Any = None
    pool: Any = None
    dynamic: tuple[Key, ...] | None = None
    dynamic_revision: int | None = None
    pool_revision: tuple[int, int] | None = None
    kind: str = "conversation"
    version: int = 1


class IdentityMap(dict[int, int]):
    """executor が作る expert の恒等写像の印（E-H19）。backend はこの型なら要素ごとの恒等の検査を省いてよい（作った側が恒等を保証）。"""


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
    prefetch: bool = False  # E-H18 D2: 次の層の router を今の層の入力に当てて expert を先読みする（値は不変、既定 off）
    # E-H21: 検証 forward の中で GDN・PLE を 1 位置ずつ回して位置ごとの状態を取り、採用 k<B の時は再 forward（replay）の代わりに
    # その位置の状態へ切り替える（QSA は長さを縮める）。値が変わりうる（採用位置の値が検証 forward の k 行の計算になる）ので既定 off。
    spec_state_capture: bool = False
    _capture: dict[tuple[str, int], list[dict[str, object]]] | None = field(default=None, init=False, repr=False)
    _identity_maps: dict[int, tuple[Any, Any]] = field(default_factory=dict, init=False, repr=False)
    state: StateHandle = field(init=False)
    position: int = field(default=0, init=False)
    observed_tokens: int = field(default=0, init=False)
    _phase: str = field(default="prefill", init=False)
    _verify_tokens: int = field(default=0, init=False)
    _verify_positions: tuple[int, ...] = field(default=(), init=False)
    _pending_observe: list[tuple[int, Any, Any]] = field(default_factory=list, init=False)  # forward 中の mask 前観測（層順）
    _conv_owner: object = field(default_factory=object, init=False, repr=False)
    _conv_marks: dict[str, ConversationSnapshot] = field(default_factory=dict, init=False, repr=False)
    _executing: bool = field(default=False, init=False)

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

    def _prefetch_next(self, layer: int, mixed_m: TensorHandle) -> None:
        """E-H18 D2: 層 layer+1 の router（gate の線形）を、今の層の MoE 入力 mixed_m に当てて、次の層で読みそうな expert を先読みする。

        予測の logits は先読みの判断にだけ使い、routing・観測・出力には使わない（値は不変）。最後の層・無効時は何もしない。
        """
        if not self.prefetch or self.dynamic is None or layer + 1 >= self.cfg.layers:
            return
        handshake = getattr(self.dynamic, "defer_loads", None)
        if getattr(handshake, "direct_uva", False):
            return  # Direct-UVA は共有 pinned /dev/shm から GPU 直接読みするため先読み（gate GEMV・CPU 読込）不要
        predicted = self.backend.linear(mixed_m, self.weights, f"layers.{layer + 1}.mlp.gate.weight")
        if handshake is not None and callable(getattr(handshake, "hint_next", None)):
            # E-H21 段 3 / B6: 読込みを worker に任せる構成では、予測を device のまま worker の先読みへ渡す（host へ読まない）
            lru = getattr(self.dynamic, "lru", None)
            policy = getattr(self.dynamic, "policy", None)
            if lru is not None and policy is not None and hasattr(lru, "resident"):
                handshake.hint_next(layer + 1, predicted, resident=lru.resident[layer + 1],
                                    threshold=float(policy.threshold_for(layer + 1)), cap=int(policy.layer_cap))
            else:
                handshake.hint_next(layer + 1, predicted)
            return
        self.dynamic.prefetch_hint(layer + 1, _host_rows(predicted))

    def _defer_observe(self, layer: int, logits: TensorHandle) -> None:
        """mask 前の logits を層順に溜める（forward の終わりに `_flush_observe` で 1 回だけ取り出す）。

        observe の値（上位 10 の FP64 mass）と RequestFlow へ渡す順序（層順）は変えない。取り出しを forward の末尾へ移すだけ。
        mass を読む処理は forward の途中に無い（pool.allowed は mass を読まず、decode の決定は forward 開始時）ため、
        末尾の取り出しで routing は変わらない。backend が遅延 observe を持たない時は即時のまま。
        """
        b = self.backend
        observe_mass = getattr(b, "observe_mass", None)
        observe_defer = getattr(b, "observe_logits_defer", None)
        if observe_mass is None and observe_defer is None:
            self.pool.observe(layer, b.observe(logits))  # 即時（tuple を返す backend）。値と順序は従来どおり
            if self.observer is not None:
                self.observer(layer, logits)
            return
        observe_sum = getattr(b, "observe_mass_sum", None)
        if getattr(b, "prefill_observe_gpu", False) and callable(observe_sum) and getattr(logits, "shape", (0,))[0] > 8:
            self._pending_observe.append((layer, observe_sum(logits), logits))
            return
        if callable(observe_mass):
            deferred: Any = observe_mass(logits)
        else:
            assert callable(observe_defer)
            deferred = observe_defer(logits)
        self._pending_observe.append((layer, deferred, logits))

    def _flush_finite(self) -> None:
        """backend が遅延した有限検査を持つ時だけ、forward の終わりに 1 回で判定する（CPU 参照は no-op）。"""
        flush = getattr(self.backend, "finite_flush", None)
        if flush is not None:
            flush()

    def _flush_observe(self) -> None:
        """溜めた観測を、forward の終わりに 1 回の取り出しで host へ移し、層順に pool と observer へ渡す。層の欠落・重複は BLOCK。

        層ごとの mass をまとめて host へ移すのは backend（`observe_stack_host`）の仕事（executor は torch を読まない）。
        """
        pending, self._pending_observe = self._pending_observe, []
        if not pending:
            return
        clear_obs = getattr(self.backend, "clear_observed_logits", None)
        try:
            layers = [layer for layer, _, _ in pending]
            if layers != sorted(layers) or len(set(layers)) != len(layers):
                raise BlockError("BLOCK deferred observations must be unique and in layer order")
            # E-H36b: 検証 forward で全 48 層の mass が揃っている場合は、GPU 計算済み mass の一括 D2H だけで
            # pool と RequestFlow の両方を更新し、logits 重複 D2H ＋ 48 層 CPU argsort（~5.0 ms/step）を丸ごと省く。
            obs_owner = getattr(self.observer, "__self__", None)
            batch_obs = getattr(obs_owner, "observe_verify_mass_all", None) if obs_owner is not None else None
            stack_arr = getattr(self.backend, "observe_stack_host_array", None)
            if (callable(batch_obs) and callable(stack_arr) and len(pending) == self.cfg.layers
                    and layers == list(range(self.cfg.layers))):
                mass_arr = stack_arr([mass for _, mass, _ in pending])
                if batch_obs(mass_arr):
                    self.pool.observe_all(mass_arr, checked_finite=True)
                    return
                for layer, rows in enumerate(mass_arr):
                    self.pool.observe(layer, rows)
                to_host = getattr(self.backend, "logits_stack_host", None)
                logits_host = (to_host([lg for _, _, lg in pending]) if self.observer is not None and callable(to_host)
                               else [lg for _, _, lg in pending])
                if self.observer is not None:
                    for (layer, _, _), logits in zip(pending, logits_host, strict=True):
                        self.observer(layer, logits)
                return
            stack = getattr(self.backend, "observe_stack_host")  # noqa: B009  # deferred を作った backend（observe_mass を持つ）だけが通る
            host = stack([mass for _, mass, _ in pending])  # forward の終わりの 1 回だけの取り出し
            # E-H20: observer（P2T の観測）へ渡す logits も 1 回で host へ移す（層ごとの .cpu() は層ごとに同期していた。値は同じ FP32）
            to_host = getattr(self.backend, "logits_stack_host", None)
            logits_host = (to_host([lg for _, _, lg in pending]) if self.observer is not None and callable(to_host)
                           else [lg for _, _, lg in pending])
            for (layer, _, _logits), rows, logits in zip(pending, host, logits_host, strict=True):
                self.pool.observe(layer, rows)
                if self.observer is not None:
                    self.observer(layer, logits)
        finally:
            if callable(clear_obs):
                clear_obs()

    def forward(self, tokens: tuple[int, ...], *, phase: Phase, last_only: bool = False) -> StepResult:
        """forwardの実行中は長期印を操作できず、失敗した会話の印は全失効する。"""
        was_executing = self._executing
        self._executing = True
        try:
            return self._forward(tokens, phase=phase, last_only=last_only)
        except BaseException:
            self.discard_conversation()
            raise
        finally:
            self._executing = was_executing

    def _forward(self, tokens: tuple[int, ...], *, phase: Phase, last_only: bool = False) -> StepResult:
        """token 列を 1 forward する。phase は pool の選択だけに使い、計算手順は同一。

        動的 cache の decode（phase=decode）は P2T v2 の block 規則（1 token の検証 block）で行う:
        forward の途中では cache を変えず、読込みは予備 slot へ置き、forward の終わりに使用と読込みを反映する。
        これは検証 forward（`forward_verify`）の B=1 と bit 一致する（同じ式・同じ規則）。prefill は従来どおり chunk 単位。
        """
        if not tokens:
            raise ValueError("empty token sequence is not executed")
        self._pending_observe = []  # 前の forward が途中で抜けた時の観測を混ぜない
        if phase == "decode" and self.dynamic is not None and len(tokens) == 1 and hasattr(self.dynamic, "begin_block"):
            return self._decode_block_one(tokens, last_only=last_only)
        b, cfg = self.backend, self.cfg
        positions = tuple(range(self.position, self.position + len(tokens)))
        self.pool.begin(phase)
        self._phase = phase
        if self.dynamic is not None:
            self.dynamic.begin_token(len(tokens))
        suspend = getattr(b, "suspend_graphs", None)
        with suspend() if (phase == "prefill" and callable(suspend)) else nullcontext():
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
            self._flush_observe()  # forward の終わりに、溜めた mask 前観測を層順で 1 回取り出す（P2T の観測の順）
            self._flush_finite()  # device 経路の有限検査を 1 回で判定する（CPU は no-op。非有限なら BLOCK）
        self.position += len(tokens)
        self.observed_tokens += len(tokens)
        if self.dynamic is not None:
            self.dynamic.end_forward(phase)
        return StepResult(logits, taps, positions)

    def _decode_block_one(self, tokens: tuple[int, ...], *, last_only: bool) -> StepResult:
        """decode 1 token を検証 block（B=1）の規則で実行し、forward の終わりに反映する（P2T v2 の decode 規則）。

        検証 forward と同じ経路（`forward_verify` → `commit_verify(1)`）を使う。`dynamic` は検証 block の口を持つ必要がある。
        device routing の optimistic（E-H12）は `_verify_redoable` で包む（読込みが要れば token の前へ戻して check で再実行）。
        """
        if not hasattr(self.dynamic, "begin_block"):
            raise BlockError("BLOCK decode needs the block-capable dynamic cache (p2t_mode=dynamic)")
        result = self._verify_redoable(tokens, last_only=last_only, snap=None)
        self.commit_verify(1)
        return result

    def _verify_redoable(self, tokens: tuple[int, ...], *, last_only: bool, snap: _RoundCheckpoint | None) -> StepResult:
        """検証 forward。device routing の optimistic（E-H12）で読込みの要る層があれば、token の前の checkpoint へ戻し、
        層ごとに読込みを確かめる方式（stepwise）でやり直す。戻すのは backend 状態・位置・観測・pool の mass（投機の巻戻しと同じ口）。

        optimistic でない動的 cache（reference・check）は検証 forward をそのまま 1 回行う。
        """
        if not getattr(self.dynamic, "optimistic_now", False):
            return self.forward_verify(tokens, last_only=last_only)
        checkpoint = self._round_checkpoint() if snap is None else snap
        try:
            return self.forward_verify(tokens, last_only=last_only)
        except _VerifyRedo:
            self.dynamic.abort_block()
            self._restore_round(checkpoint)
            with self.dynamic.stepwise():
                return self.forward_verify(tokens, last_only=last_only)

    def _end_verify_reads(self) -> bool:
        """検証 forward の終わりの読出し: 有限検査の flush と、device routing の印（[poison, errors]）を 1 回で読む。

        backend が `finite_flush_with`（印を同じ読出しに載せる口）を持てばそれを使い、無ければ有限検査の flush と印の読出しを
        別に行う（CPU は同期ではない）。戻りは optimistic のやり直しが要るか。device routing でなければ有限検査の flush だけ。
        """
        flags = getattr(self.dynamic, "forward_flags", None)
        extra: Any = flags() if callable(flags) else None
        if extra is None:
            self._flush_finite()
            return False
        flush_with = getattr(self.backend, "finite_flush_with", None)
        values: Any = None  # None は印を dynamic が自分で読む（executor は torch を読まない）
        if callable(flush_with):
            values = list(flush_with(extra))
        else:
            self._flush_finite()
        return bool(self.dynamic.resolve_forward(values))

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
        hc_comb_mix = getattr(b, "hc_combine_and_mix", None)
        if callable(hc_comb_mix):
            h, mixed_m, inj_m = hc_comb_mix(h, attn, inj_a, w, cfg, p + "mlp_hc.")
        else:
            h = b.hc_combine(h, attn, inj_a, cfg)
            mixed_m, inj_m = b.hc_mix(h, w, cfg, p + "mlp_hc.")
        logits = b.linear(mixed_m, w, p + "mlp.gate.weight")
        self._defer_observe(layer, logits)  # mask 前の観測は forward の終わりに層順で 1 回だけ取り出す（P2T の意味は同じ）
        if self.dynamic is not None:
            # 動的 cache（全部動的・LRU・閾値＋上限）。読込みは置き場が行い、Route を既存の routed_moe へ渡す。
            # overlap 方針では、読込みの完了を routed 計算の直前まで遅らせ、その間に shared expert の計算を重ねる。
            defer_check = getattr(b, "supports_deferred_prefill_admit", None)
            can_defer = (self.dynamic.overlap_mode == "overlap" and self._phase == "prefill"
                         and callable(defer_check) and bool(defer_check(mixed_m)))
            routed_split = getattr(b, "routed_moe_split", None)
            async_submit = getattr(b, "async_submit", None)
            eval_router = getattr(b, "eval_router_logits", None)
            if self.dynamic.overlap_mode != "overlap" and callable(routed_split):
                # MLX 経路: 1 回の mx.eval で logits を確定後、直ちに shared_expert を GPU 投入しつつ背景 SSD 読込＋常駐 routed_moe を重ねる
                can_mlx_defer = self._phase == "prefill" and callable(getattr(self.dynamic, "pending_prefill_loads", None))
                pred_mx: TensorHandle | None = None
                pred_np: Any = None
                eval_prefill = getattr(b, "eval_prefill_route", None) if self._phase == "prefill" else None
                res_mask_fn = getattr(self.dynamic.resident, "resident_mask", None)
                route_precomp = getattr(self.dynamic, "route_prefill_layer_precomputed", None)
                gpu_pf_summary: Any = None
                if callable(eval_prefill) and callable(res_mask_fn) and callable(route_precomp):
                    l_pol = self.dynamic.policy_for(layer)
                    gpu_pf_summary = eval_prefill(
                        logits,
                        res_mask_fn(layer),
                        prefill_cap=l_pol.prefill_cap,
                        selection=l_pol.selection,
                    )
                if gpu_pf_summary is not None and callable(route_precomp):
                    route = route_precomp(layer, gpu_pf_summary, defer_admit=can_mlx_defer)
                else:
                    if (self.prefetch and self._phase == "decode" and layer + 1 < cfg.layers
                            and getattr(self.dynamic.resident, "prefetcher", None) is not None):
                        pred_mx = b.linear(mixed_m, w, f"layers.{layer + 1}.mlp.gate.weight")
                    if callable(eval_router):
                        dyn_logits, pred_np = eval_router(logits, pred_mx)
                    else:
                        dyn_logits = self._dynamic_logits(logits)
                        pred_np = None
                    route = (self.dynamic.route_layer(layer, dyn_logits, self._phase, defer_admit=True)
                             if can_mlx_defer else self.dynamic.route_layer(layer, dyn_logits, self._phase))
                shared = b.shared_expert(mixed_m, w, p + "mlp.")
                if callable(async_submit) and not (can_mlx_defer and self.dynamic.pending_prefill_loads(layer)):
                    async_submit(shared)
                do_pref: Callable[[], None] | None = None
                if pred_np is not None:
                    _dyn_ref = self.dynamic
                    _pred_np_ref = pred_np

                    def _do_pref() -> None:
                        _dyn_ref.prefetch_hint(layer + 1, _pred_np_ref, per_row=3)

                    do_pref = _do_pref
                elif self.prefetch and self._phase == "decode":
                    def _do_pref_fb() -> None:
                        self._prefetch_next(layer, mixed_m)

                    do_pref = _do_pref_fb
                do_pref_ran = False
                routed_split_combine = getattr(b, "routed_moe_split_combine", None)
                try:
                    pending = self.dynamic.pending_prefill_loads(layer) if can_mlx_defer else frozenset()
                    h_out: TensorHandle
                    if callable(routed_split_combine):
                        h_out = routed_split_combine(
                            mixed_m, route, self.experts[layer], self._identity(layer),
                            shared=shared, stream=h, injection=inj_m, cfg=cfg,
                            pending_experts=pending,
                            finish_pending=(self.dynamic.finish_deferred_admit if pending else None),
                            extra_async=((shared,) if pending else ()),
                            on_after_resident_submit=(do_pref if pending else None),
                            trusted=(gpu_pf_summary is not None),
                        )
                        if pending:
                            do_pref_ran = True
                    elif pending:
                        routed = routed_split(
                            mixed_m, route, self.experts[layer], self._identity(layer),
                            pending_experts=pending,
                            finish_pending=self.dynamic.finish_deferred_admit,
                            extra_async=(shared,),
                            on_after_resident_submit=do_pref,
                        )
                        do_pref_ran = True
                        moe = b.add(routed, shared)
                        h_out = b.hc_combine(h, moe, inj_m, cfg)
                    else:
                        routed = b.routed_moe(mixed_m, route, self.experts[layer], self._identity(layer))
                        moe = b.add(routed, shared)
                        h_out = b.hc_combine(h, moe, inj_m, cfg)
                    if can_mlx_defer:
                        self.dynamic.await_loads()
                except BaseException:
                    cancel = getattr(self.dynamic, "cancel_deferred_admit", None)
                    if callable(cancel):
                        cancel()
                    raise
                if callable(async_submit):
                    async_submit(h_out)
                if not do_pref_ran and do_pref is not None:
                    do_pref()
                return h_out
            dyn_logits = self._dynamic_logits(logits)
            if self.dynamic.overlap_mode != "overlap" and callable(async_submit):
                # MLX 経路（分割未対応バックエンド向け）: logits 確定直後に shared_expert を GPU へ非同期投入
                shared = b.shared_expert(mixed_m, w, p + "mlp.")
                async_submit(shared)
                route = self.dynamic.route_layer(layer, dyn_logits, self._phase)
                self._prefetch_next(layer, mixed_m)
                routed = b.routed_moe(mixed_m, route, self.experts[layer], self._identity(layer))
                moe = b.add(routed, shared)
                return b.hc_combine(h, moe, inj_m, cfg)
            route = (self.dynamic.route_layer(layer, dyn_logits, self._phase, defer_admit=True)
                     if can_defer else self.dynamic.route_layer(layer, dyn_logits, self._phase))
            self._prefetch_next(layer, mixed_m)
            if self.dynamic.overlap_mode == "overlap":
                try:
                    shared = b.shared_expert(mixed_m, w, p + "mlp.")
                    if not can_defer:
                        self.dynamic.await_loads()
                    routed = b.routed_moe(mixed_m, route, self.experts[layer], self._identity(layer))
                    if can_defer:
                        self.dynamic.await_loads()
                except BaseException:
                    cancel = getattr(self.dynamic, "cancel_deferred_admit", None)
                    if callable(cancel):
                        cancel()
                    raise
                moe = b.add(routed, shared)
                return b.hc_combine(h, moe, inj_m, cfg)
        else:
            route = b.route(logits, self.pool.allowed(layer))
        routed = b.routed_moe(mixed_m, route, self.experts[layer], self._identity(layer))
        shared = b.shared_expert(mixed_m, w, p + "mlp.")
        moe = b.add(routed, shared)
        return b.hc_combine(h, moe, inj_m, cfg)

    def forward_verify(self, tokens: tuple[int, ...], *, last_only: bool = False) -> StepResult:
        """検証中の再入を拒否する。optimisticの内部やり直しは長期印を消費しない。"""
        was_executing = self._executing
        self._executing = True
        try:
            return self._forward_verify(tokens, last_only=last_only)
        except _VerifyRedo:
            raise
        except BaseException:
            self.discard_conversation()
            raise
        finally:
            self._executing = was_executing

    def _forward_verify(self, tokens: tuple[int, ...], *, last_only: bool = False) -> StepResult:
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
        self._capture = {} if self.spec_state_capture else None  # E-H21: やり直しの forward でも最初から取り直す
        self.pool.begin("decode")
        self._phase = "decode"
        self.dynamic.begin_block(len(tokens), semantics=self.verify_semantics)
        h = b.hc_expand(b.embedding(tokens, self.weights["embed.weight"]), cfg)
        taps: dict[int, TensorHandle] = {}
        whole_fn = getattr(b, "verify_whole", None)
        whole = None
        if callable(whole_fn) and self._capture is not None and len(tokens) > 1:
            # E-H23（既定 off）: 検証 forward 全体を 1 つの graph で（条件が合わなければ None で、層ごとの今の経路）
            whole = whole_fn(h, tokens, positions, self.weights, self.state, cfg, prefetch=bool(self.prefetch),
                             taps=tuple(self.spec_taps), last_only=last_only, k_scales=self.kv_scale)
        if whole is not None:
            assert self._capture is not None
            self._pending_observe.extend(whole.observe)
            self._capture.update(whole.captures)
            taps = dict(whole.taps)
            logits = whole.logits
        else:
            for layer in range(cfg.layers):
                h = self._verify_layer(layer, h, tokens, positions)
                if layer in self.spec_taps:
                    taps[layer] = b.hc_mean(h, cfg)
            final, _ = b.hc_mix(h, self.weights, cfg, "final_hc.", final=True)
            if last_only:
                final = b.rows(final, (len(tokens) - 1,))
            logits = b.linear(final, self.weights, "lm_head.weight")
        # 有限検査と device routing の印を 1 回で読む（E-H12）。optimistic で読込みが要った forward は観測を捨ててやり直す。
        if self._end_verify_reads():
            self._pending_observe = []
            raise _VerifyRedo
        # MLX 経路: lm_head（~6 ms）と taps を直ちに GPU へ非同期投入し、CPU 側の _flush_observe（~4.3 ms）と並列実行する
        async_submit_v = getattr(b, "async_submit", None)
        if callable(async_submit_v) and self._pending_observe:
            async_submit_v(logits, *taps.values())
        self._flush_observe()  # 検証 forward の観測も forward の終わりに層順で取り出す（採用分の数え方は decode 側の accept_verify）
        self._verify_tokens = len(tokens)
        self._verify_positions = positions
        return StepResult(logits, taps, positions)

    def speculate_round(self, anchor: int, *, drafts: tuple[int, ...], policy: Sampling, histories: list[tuple[int, ...]],
                        rng: Any, draft_q: list[Any] | None = None, stop_after: Callable[[tuple[int, ...]], int | None] | None = None,
                        on_verify_begin: Callable[[tuple[int, ...]], None] | None = None,
                        on_verify_end: Callable[[], None] | None = None,
                        on_accept: Callable[[int], None] | None = None,
                        on_before_commit: Callable[[tuple[int, ...], tuple[dict[int, Any], ...]], None] | None = None,
                        ) -> SpecRound:
        """投機の 1 round: 検証 forward（[anchor]＋草案）→ 採否 → 巻戻し（採用 k<B）→ commit_verify(k)。

        順序（依頼 E-F3）:
        1. forward 境界の checkpoint（backend 状態・位置・観測・pool）を取る。動的 cache の並びも控える。
        2. 検証 forward（`forward_verify`。読込みは予備へ、cache は変えない）。
        3. 採否（`decide_round`。greedy は argmax、sampling は標準の speculative sampling）。
        4. 採用 k<B: backend 状態・位置・観測・pool を checkpoint へ戻し、検証時の routing（BlockRoute）を固定して
           採用分 k token だけを再 forward する（routing は再計算しない: 再計算で routing が変わると出力が変わる）。
           全採用（k=B）なら再 forward は不要。
        5. commit_verify(k)（LRU は採用 token の使用と読込みだけで反映。不採用の読込みは LRU 先頭）。

        stop_after は確定 token 列を受け、停止する位置（その位置の token を最後に確定する index）を返す（停止しないなら None）。
        停止位置 s があれば、KV に入る入力は anchor と確定列の先頭 s 個（停止 token は forward しない）に縮める。
        戻り SpecRound の tokens は確定した token 列（停止の時は停止位置までの token 列）。logits は検証 forward の行。
        """
        if self.dynamic is None or not hasattr(self.dynamic, "begin_block"):
            raise BlockError("BLOCK speculative round needs the block-capable dynamic cache (p2t_mode=dynamic)")
        if len(drafts) + 1 > self.max_verify_block():
            raise BlockError("BLOCK speculative round is larger than the verify block the cache was built for")
        if self.spec_state_capture and not callable(getattr(self.backend, "qsa_truncate", None)):
            raise BlockError("BLOCK spec_state_capture needs a backend with qsa_truncate (resident QSA)")
        snap = self._round_checkpoint()
        block = (anchor,) + tuple(drafts)
        if on_verify_begin is not None:
            on_verify_begin(block)
        verify = self._verify_redoable(block, last_only=False, snap=snap)
        if on_verify_end is not None:
            on_verify_end()
        decision: RoundDecision | None = None
        if (policy.temperature == 0 and policy.repetition == 1.0 and policy.presence == 0.0
                and policy.frequency == 0.0 and 0 < policy.top_p <= 1 and 0 <= policy.min_p <= 1
                and type(policy.top_k) is int and policy.top_k >= 0):
            greedy_ids = _greedy_argmax_rows(verify.logits)
            if greedy_ids is not None:
                vocab, top_ids = greedy_ids
                decision = decide_round_greedy_ids(top_ids, vocab, drafts, policy=policy, histories=histories)
        if decision is None and policy.temperature > 0:
            decide_hook = getattr(self.backend, "decide_speculative_round", None)
            if callable(decide_hook):
                decision = decide_hook(verify.logits, drafts, policy=policy, histories=histories, rng=rng, draft_q=draft_q)
        if decision is None:
            rows = _host_rows(verify.logits)  # 採否の入力（FP64 の numpy、[B, V]）。CPU 参照（torch）と MLX の経路
            decision = decide_round(rows, drafts, policy=policy, histories=histories, rng=rng, draft_q=draft_q)
        tokens = decision.tokens
        k = decision.accepted + 1  # anchor は必ず採用（草案の採用 accepted 個と合わせて accepted+1 個の入力）
        # 停止: 確定列を 1 つずつ見て、停止位置 s（その token を確定した後に止まる）までの入力だけを KV に入れる。
        # 停止 token（EOS 等）は forward しない（decode と同じ）ので、入力は anchor と確定列の先頭 s 個になる。
        if stop_after is not None:
            s = stop_after(tokens)
            if s is not None:
                if not 0 <= s < len(tokens):
                    raise BlockError("BLOCK stop index is outside the confirmed tokens")
                tokens = tokens[: s + 1]
                k = min(k, s + 1)
        if on_accept is not None:
            on_accept(k)
        # 不採用 token（位置 k 以降）の読込み: commit で LRU の先頭へ入る（学習側と同じ規則）。検査・観測に返す。
        # E-H33: capture あり（再 forward 不要）または全採用（k==B）では 48 層の全 BlockRoute を host へ読まない。
        capture = self._capture if self.spec_state_capture else None
        routes: dict[int, Any] | None = None
        if k == len(block):
            rejected: tuple[Key, ...] = ()
        elif capture is not None and callable(getattr(self.dynamic, "rejected_loads", None)):
            rejected = self.dynamic.rejected_loads(k)
        else:
            routes = self._verify_routes()
            accepted_loads = {(layer, e) for layer, route in routes.items() for j in range(k) for e in route.token_loads[j]}
            rejected = tuple(sorted(
                {(layer, e) for layer, route in routes.items() for j in range(k, len(block)) for e in route.token_loads[j]}
                - accepted_loads
            ))
        replayed = 0
        taps = self._verify_taps_of(verify, k)
        if k < len(block):
            if capture is not None:
                self._accept_captured(snap, capture, k)  # E-H21: 再 forward せず、採用 k の位置の状態へ切り替える
            else:
                if routes is None:
                    routes = self._verify_routes()
                self._restore_round(snap)
                if k > 0:
                    taps = self._replay_fixed(block[:k], routes)
                    replayed = k
        self._capture = None
        if on_before_commit is not None and k > 0:
            prefetch_ch = getattr(self.dynamic, "prefetch_commit_host", None)
            if callable(prefetch_ch):
                prefetch_ch()
            mark_synced = getattr(self.dynamic.resident, "mark_recycle_gpu_synced", None)
            if callable(mark_synced):
                mark_synced()
            on_before_commit(tokens, taps)
        installed = self.commit_verify(k)
        return SpecRound(tokens=tokens, accepted=min(decision.accepted, len(tokens) - 1), logits=verify.logits,
                         replayed=replayed, installed=installed, rejected_loads=rejected, inputs=k, taps=taps)

    def _accept_captured(self, snap: _RoundCheckpoint, capture: dict[tuple[str, int], list[dict[str, object]]], k: int) -> None:
        """E-H21: 検証 forward で取った位置ごとの状態から、採用 k の位置の状態にする（再 forward の代わり）。

        executor の位置・観測・pool の mass は検証の前へ戻し（`commit_verify(k)` が採用分だけ進める）、backend の状態は
        戻さずに GDN・PLE を位置 k−1 の後の写しへ、QSA の KV・indexer の長さを位置＋k へ縮める。
        """
        if k < 1:
            raise BlockError("BLOCK speculative accept must keep the anchor (k >= 1)")
        self.position, self.observed_tokens = snap.position, snap.observed
        _phase, _current, _decode, mass, _loaded = snap.pool
        self.pool.mass = {key: value.copy() for key, value in mass.items()}
        install = getattr(self.backend, "install_state")  # noqa: B009  # capture を作った backend だけが通る
        for (_kind, _layer), states in sorted(capture.items()):
            install(self.state, states[k - 1])
        truncate = getattr(self.backend, "qsa_truncate")  # noqa: B009
        for layer in range(self.cfg.layers):
            if self.cfg.is_qsa(layer):
                truncate(self.state, layer, snap.position + k)

    def _rowwise(self, kind: str, layer: int, x: TensorHandle, keys: tuple[str, ...],
                 fn: Callable[[TensorHandle, int], TensorHandle], n: int) -> TensorHandle:
        """E-H21: 状態を持つ演算を 1 位置ずつ回し、各位置の後の状態を写す（decode と同じ 1 行の計算）。"""
        assert self._capture is not None
        b = self.backend
        capture_state = getattr(b, "capture_state")  # noqa: B009
        outs: list[TensorHandle] = []
        states: list[dict[str, object]] = []
        for j in range(n):
            out = fn(b.rows(x, (j,)), j)
            # CUDA graph の出力は、次の同じ形の再生で同じ buffer に上書きされる（op_graphs の約束）。行ごとの出力をそのまま並べると
            # 全行が最後の行の値になる（h19・h20 実機で spec_state_capture の生成が崩れた）。並べる前に独立な写しにする
            outs.append(b.rows(out, (0,)))
            states.append(capture_state(self.state, keys))
        self._capture[(kind, layer)] = states
        joined: TensorHandle = getattr(b, "concat_rows")(outs)  # noqa: B009
        return joined

    def _identity(self, layer: int) -> Mapping[int, int]:
        """層の expert の恒等写像（E-H19: 層ごと・呼出しごとに 512 個の dict を作り直さず、1 回作って使い回す。値は同じ）。"""
        cached = self._identity_maps.get(layer)
        experts = self.experts[layer]
        if cached is None or cached[0] is not experts:
            cached = (experts, IdentityMap({e: e for e in experts}))
            self._identity_maps[layer] = cached
        return cached[1]

    def _verify_taps_of(self, verify: StepResult, k: int) -> tuple[dict[int, Any], ...]:
        """検証 forward の tap から、採用の先頭 k 位置の行を取る（入力順の dict の列）。全採用ならこれをそのまま使う。"""
        taps = verify.taps
        if not taps or k <= 0:
            return tuple({} for _ in range(k))
        # E-H41c: GPU/CPU Tensor はすでに独立 clone かつ有限検査済みなので直接 slice して 12 回の rows() カーネル起動を省く
        first_t = next(iter(taps.values()))
        if type(first_t).__module__ == "torch" and getattr(first_t, "ndim", 0) >= 2:
            taps_any: dict[int, Any] = taps
            return tuple({layer: t[j:j + 1] for layer, t in taps_any.items()} for j in range(k))
        rows: list[dict[int, Any]] = []
        for j in range(k):
            rows.append({layer: self.backend.rows(t, (j,)) for layer, t in taps.items()})
        return tuple(rows)



    def max_verify_block(self) -> int:
        """動的 cache が受けられる検証 block の最大 token 数（予備の物理 slot から決まる。(token_cap+48)×B の B）。"""
        reserve = int(getattr(self.dynamic.resident, "reserve_slots", 0))
        per_token = int(self.dynamic.policy.token_cap) + LAYERS
        return reserve // per_token if per_token > 0 else 0

    def _round_checkpoint(self) -> _RoundCheckpoint:
        """投機 round の巻戻し用 checkpoint（backend 状態・位置・観測・pool。動的 cache の並びは控えるだけ）。

        backend が軽い checkpoint（`snapshot_light`、E-H12c）を持てばそれを使う（KV・状態を複製しない）。持たない backend（MLX）は
        従来の snapshot（複製）。
        """
        light = getattr(self.backend, "snapshot_light", None)
        if callable(light):
            return _RoundCheckpoint(light(self.state), self.position, self.observed_tokens, self.pool.snapshot(), light=True)
        return _RoundCheckpoint(self.backend.snapshot(self.state), self.position, self.observed_tokens, self.pool.snapshot())

    def _restore_round(self, snap: _RoundCheckpoint) -> None:
        """backend 状態・位置・観測・pool の観測 mass だけを戻す。動的 cache（予備を含む）は触らない（検証 block は開いたまま）。

        pool の phase・decode pool の決定は戻さない。decode の決定は turn に 1 回（`TwoPhasePool.begin`）で、動的 cache では
        D1 の並び（`set_order`）を伴う。戻すと毎 round 決め直して LRU の使用順を D1 の並びで上書きし、投機なしの decode と
        block 規則の参照からずれる（E-F3c の index 9 の原因）。
        """
        if snap.light:
            getattr(self.backend, "restore_light")(self.state, snap.state)  # noqa: B009  # snapshot_light を持つ backend だけが通る
        else:
            self.backend.restore(self.state, snap.state)
        self.position, self.observed_tokens = snap.position, snap.observed
        _phase, _current, _decode, mass, _loaded = snap.pool
        self.pool.mass = {k: v.copy() for k, v in mass.items()}

    def _verify_routes(self) -> dict[int, Any]:
        """直前の検証 block の層ごとの routing（BlockRoute）。再 forward の固定 routing に使う。"""
        return dict(self.dynamic.block_layers())

    def _replay_fixed(self, tokens: tuple[int, ...], routes: dict[int, Any]) -> tuple[dict[int, Any], ...]:
        """採用分の token を、検証時の routing を固定して 1 位置ずつ再 forward する（cache は変えない・読込みはしない）。

        `forward` の decode 分岐（検証 block を開く）を通さない専用の経路。KV・GDN・QSA の状態は checkpoint から進め直す。
        戻りは入力順の tap（検証 forward と同じ層・同じ hc_mean の式）。P2T の観測は呼出側（request_flow）が採用分だけ数える。
        """
        out: list[dict[int, Any]] = []
        for j, token in enumerate(tokens):
            out.append(self._forward_fixed((token,), routes, j))
        return tuple(out)

    def _forward_fixed(self, tokens: tuple[int, ...], routes: dict[int, Any], j: int) -> dict[int, Any]:
        """固定 routing の 1 token 再 forward（検証 block の routing を層ごとに固定して流す。cache・読込みは変えない）。

        手順は `_layer`・`_verify_layer` と同じ。routing だけが検証時の `BlockRoute` の位置 j（ids・weights）になる。
        戻りは spec_taps の層の hc_mean（検証 forward の tap と同じ式）。logits は捨てる（投機の採否は検証 forward の行で決める）。
        位置・観測は `commit_verify` が採用分だけ進める。
        """
        b, cfg, w = self.backend, self.cfg, self.weights
        positions = (self.position + j,)
        h = b.hc_expand(b.embedding(tokens, w["embed.weight"]), cfg)
        taps: dict[int, Any] = {}
        for layer in range(cfg.layers):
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
            routed_block = routes[layer]
            route = Route(ids=routed_block.ids[j:j + 1], weights=routed_block.weights[j:j + 1])
            routed = b.routed_moe(mixed_m, route, self.experts[layer], self._identity(layer))
            shared = b.shared_expert(mixed_m, w, p + "mlp.")
            moe = b.add(routed, shared)
            h = b.hc_combine(h, moe, inj_m, cfg)
            if layer in self.spec_taps:
                taps[layer] = b.hc_mean(h, cfg)
        return taps


    def commit_verify(self, accepted: int) -> int:
        """検証 block の反映（先頭 accepted 個の token を採用）。採用分だけ位置・観測を進め、LRU を block 末に反映する。

        戻りは反映した読込みの件数。採用 0 の場合は位置を進めず、block を捨てる（cache は変えない）。
        """
        n = self._verify_tokens
        if type(accepted) is not int or not 0 <= accepted <= n:
            raise BlockError("BLOCK accepted tokens must be between 0 and the verify block size")
        if accepted == 0:
            self.dynamic.discard_block()
            self._verify_tokens, self._verify_positions = 0, ()
            self._tier_step()
            return 0
        installed = int(self.dynamic.commit_block(accepted))
        self._verify_tokens, self._verify_positions = 0, ()
        self.position += accepted
        self.observed_tokens += accepted
        if self.dynamic is not None:
            self.dynamic.end_forward("decode")
        self._tier_step()
        return installed

    def _tier_step(self) -> None:
        """E-H20: 検証 block を閉じた後に、backend の GPU 段の適応の入替え（tier_adaptive、既定 off）を 1 回進める。"""
        hook = getattr(self.backend, "tier_step", None)
        if callable(hook):
            hook()

    def prefetch_ple(self, tokens: tuple[int, ...]) -> int:
        """B4: 草案の生成中・直後に PLE N-gram の行を背景 thread で先読みする（値・state は不変）。"""
        hook = getattr(self.backend, "prefetch_ple_rows", None)
        if callable(hook):
            return int(hook(tokens, self.weights, self.state, self.cfg))
        return 0

    def _verify_layer(self, layer: int, h: TensorHandle, tokens: tuple[int, ...], positions: tuple[int, ...]) -> TensorHandle:
        """検証 forward の 1 層。routing だけが block 規則になる（`_layer` と同じ手順）。"""
        b, cfg, w = self.backend, self.cfg, self.weights
        p = f"layers.{layer}."
        rowwise = self._capture is not None and len(tokens) > 1
        if layer in cfg.ple_layers:
            if rowwise:
                warm = getattr(b, "warm_ple_rows", None)
                if callable(warm):  # E-H22c: 全 token の N-gram の行を先にまとめて読む（値・state は変えない）
                    warm(tokens, w, self.state, layer, cfg)
                ple_batched = getattr(b, "ple_rows_capture", None)
                ple_got = ple_batched(h, tokens, w, self.state, layer, cfg) if callable(ple_batched) else None
                if ple_got is not None:
                    assert self._capture is not None
                    h, self._capture[("ple", layer)] = ple_got
                else:
                    h = self._rowwise("ple", layer, h, (f"ple.{layer}.conv", f"ngram.{layer}.history"),
                                      lambda x, j: b.ple(x, (tokens[j],), w, self.state, layer, cfg), len(tokens))
            else:
                h = b.ple(h, tokens, w, self.state, layer, cfg)
        if rowwise and not cfg.is_qsa(layer):
            layer_region = getattr(b, "gdn_layer_region", None)
            if callable(layer_region):
                # E-H22（実験・既定 off）: GDN の層を丸ごと backend の区間の graph で（同じ演算・同じ順。条件が合わなければ None）
                whole = layer_region(h, w, self.state, cfg, layer, prefetch=bool(self.prefetch))
                if whole is not None:
                    assert self._capture is not None
                    h_out, logits, mass, self._capture[("gdn", layer)] = whole
                    self._pending_observe.append((layer, mass, logits))
                    return h_out  # type: ignore[no-any-return]
        if cfg.is_qsa(layer):
            qsa_region = getattr(b, "qsa_layer_region", None)
            if callable(qsa_region):
                # E-H22（実験・既定 off）: QSA の層を丸ごと backend の区間の graph で（条件が合わなければ None で今の経路）
                whole_q = qsa_region(h, w, self.state, cfg, layer, positions, k_scale=self.kv_scale[layer], prefetch=bool(self.prefetch))
                if whole_q is not None:
                    h_out, logits, mass = whole_q
                    self._pending_observe.append((layer, mass, logits))
                    return h_out  # type: ignore[no-any-return]
        mixed_a, inj_a = b.hc_mix(h, w, cfg, p + "attn_hc.")
        if cfg.is_qsa(layer):
            q, k, v, gate = b.qsa_project(mixed_a, w, layer, positions, cfg)
            b.kv_append(self.state, layer, k, v, k_scale=self.kv_scale[layer])
            selection = b.qsa_index(mixed_a, w, self.state, layer, positions, cfg)
            core = b.qsa_attention(q, gate, selection, self.state, layer, positions, cfg)
            attn = b.linear(core, w, p + "self_attn.o_proj.weight")
        elif rowwise:
            batched = getattr(b, "gdn_rows_capture_deferred", None) or getattr(b, "gdn_rows_capture", None)
            got = batched(mixed_a, w, self.state, layer, cfg) if callable(batched) else None
            if got is not None:  # E-H20: 射影は全行で 1 回、再帰だけ行ごと（backend が対応する時だけ）
                assert self._capture is not None
                attn, self._capture[("gdn", layer)] = got
            else:
                attn = self._rowwise("gdn", layer, mixed_a, (f"gdn.{layer}.ctx", f"gdn.{layer}.S"),
                                     lambda x, _j: b.gdn(x, w, self.state, layer, cfg), len(tokens))
        else:
            attn = b.gdn(mixed_a, w, self.state, layer, cfg)
        region = getattr(b, "ffn_region", None)
        if callable(region):
            h = b.hc_combine(h, attn, inj_a, cfg)
            # E-H22（実験・既定 off）: FFN 側を backend の区間の graph で（同じ演算・同じ順。条件が合わなければ None で今の経路）
            got = region(h, w, cfg, layer, prefetch=bool(self.prefetch))
            if got is not None:
                h_out, logits, mass = got
                self._pending_observe.append((layer, mass, logits))
                return h_out  # type: ignore[no-any-return]
            mixed_m, inj_m = b.hc_mix(h, w, cfg, p + "mlp_hc.")
        else:
            hc_comb_mix = getattr(b, "hc_combine_and_mix", None)
            if callable(hc_comb_mix):
                h, mixed_m, inj_m = hc_comb_mix(h, attn, inj_a, w, cfg, p + "mlp_hc.")
            else:
                h = b.hc_combine(h, attn, inj_a, cfg)
                mixed_m, inj_m = b.hc_mix(h, w, cfg, p + "mlp_hc.")
        logits = b.linear(mixed_m, w, p + "mlp.gate.weight")
        self._defer_observe(layer, logits)
        routed_split = getattr(b, "routed_moe_split", None)
        async_submit = getattr(b, "async_submit", None)
        eval_router = getattr(b, "eval_router_logits", None)
        eval_verify_route = getattr(b, "eval_verify_route", None)
        shared: TensorHandle | None = None
        if callable(routed_split) and callable(getattr(self.dynamic, "pending_block_loads", None)):
            # MLX 経路: Metal GPU 上で block_route＋次層先読み候補を 1 回の mx.eval で完結させ、
            # 欠損 SSD 読込・常駐 routed_moe・shared_expert を並列に重ねる（境界条件は CPU 厳密経路へ自動フォールバック）
            pred_mx_v: TensorHandle | None = None
            has_pref_v = (
                self.prefetch and layer + 1 < cfg.layers
                and getattr(self.dynamic.resident, "prefetcher", None) is not None
            )
            pred_next_fn = getattr(b, "predict_next_router_logits", None)
            if has_pref_v:
                if callable(pred_next_fn):
                    pred_mx_v = pred_next_fn(h, mixed_m, w, layer + 1, cfg)
                else:
                    pred_mx_v = b.linear(mixed_m, w, f"layers.{layer + 1}.mlp.gate.weight")
            gpu_routed: tuple[Any, list[int]] | None = None
            arena_ctx: Any = None
            layer_experts = self.experts[layer]
            layer_pool = getattr(layer_experts, "pool", None)
            mask_gpu_fn = getattr(layer_pool, "resident_mask_gpu", None)
            slot_tbl_fn = getattr(layer_pool, "slot_table_gpu", None)
            arena_info_fn = getattr(layer_pool, "arena_info", None)
            route_precomp_fn = getattr(self.dynamic, "route_block_layer_precomputed", None)
            eval_verify_arena = getattr(b, "eval_verify_route_arena", None)
            finish_arena_miss = getattr(b, "finish_arena_miss_combine", None)
            shared_pre: TensorHandle | None = None
            can_gpu_route = (
                callable(route_precomp_fn)
                and getattr(getattr(self.dynamic, "_block_route_fn", None), "_vtrino_mlx_default", False)
            )
            if can_gpu_route:
                pol_l = self.dynamic.policy_for(layer)
                thr_scale = 0.85 if callable(pred_next_fn) else 1.0
                thr_next = float(self.dynamic.policy_for(layer + 1).threshold) * thr_scale if has_pref_v else 0.0
                slot_tbl_mx = slot_tbl_fn() if callable(slot_tbl_fn) else None
                a_info = arena_info_fn() if (slot_tbl_mx is not None and callable(arena_info_fn)) else None
                if (
                    slot_tbl_mx is not None
                    and a_info is not None
                    and callable(eval_verify_arena)
                    and callable(finish_arena_miss)
                    and getattr(b, "routed_kernel", False)
                ):
                    # 統一 Metal アリーナ経路: block_route → shared → GPU 自律常駐 MoE → hit combine を 0 バブル投入
                    shared_pre = b.shared_expert(mixed_m, w, p + "mlp.")
                    arena_got = eval_verify_arena(
                        logits,
                        mixed_m,
                        slot_tbl_mx,
                        a_info,
                        layer,
                        self.dynamic.block_used(),
                        shared=shared_pre,
                        stream=h,
                        injection=inj_m,
                        cfg=cfg,
                        threshold=pol_l.threshold,
                        token_cap=pol_l.token_cap,
                        layer_cap=pol_l.layer_cap,
                        semantics=self.dynamic.block_semantics(),
                        count_forced_in_used=self.dynamic.block_count_forced(),
                        selection=pol_l.selection,
                        pred_next=pred_mx_v,
                        threshold_next=thr_next,
                    )
                    if arena_got is not None:
                        precomp_route, pred_cands_v, arena_ctx = arena_got
                        gpu_routed = (precomp_route, pred_cands_v)
                elif callable(eval_verify_route) and callable(mask_gpu_fn):
                    # 非アリーナ経路: shared_expert を block_route の直後へ非同期投入し、CPU 側準備の GPU 空白を埋める
                    shared_pre = b.shared_expert(mixed_m, w, p + "mlp.")
                    gpu_routed = eval_verify_route(
                        logits,
                        mask_gpu_fn(),
                        layer,
                        self.dynamic.block_used(),
                        threshold=pol_l.threshold,
                        token_cap=pol_l.token_cap,
                        layer_cap=pol_l.layer_cap,
                        semantics=self.dynamic.block_semantics(),
                        count_forced_in_used=self.dynamic.block_count_forced(),
                        selection=pol_l.selection,
                        pred_next=pred_mx_v,
                        threshold_next=thr_next,
                        extra_async=(shared_pre,),
                    )
            if arena_ctx is not None and gpu_routed is not None and callable(route_precomp_fn) and callable(finish_arena_miss):
                precomp_route, pred_cands_v = gpu_routed
                routed_block = route_precomp_fn(layer, precomp_route, defer_reserve=True)
                try:
                    if has_pref_v:
                        self.dynamic.prefetch_candidates(layer + 1, pred_cands_v)
                    if not routed_block.loads:
                        # HIT 層: GPU が既に shared + 常駐 MoE + hc_combine を完結済み（CPU MoE 準備 0・GPU バブル 0）
                        self.dynamic.await_block_loads()
                        rec_hit = getattr(b, "record_arena_hit", None)
                        if callable(rec_hit):
                            rec_hit()
                        h_arena_hit: TensorHandle = arena_ctx[2]
                        return h_arena_hit
                    # MISS 層: SSD pread が GPU の shared + 常駐 MoE と完全並列進行中
                    self.dynamic.finish_deferred_reserve()
                    self.dynamic.await_block_loads()
                    route = Route(ids=routed_block.ids, weights=routed_block.weights)
                    h_arena_miss: TensorHandle = finish_arena_miss(
                        mixed_m,
                        route,
                        frozenset(routed_block.loads),
                        layer_experts,
                        arena_ctx,
                        cfg=cfg,
                    )
                except BaseException:
                    cancel = getattr(self.dynamic, "cancel_deferred_reserve", None)
                    if callable(cancel):
                        cancel()
                    raise
                if callable(async_submit):
                    async_submit(h_arena_miss)
                return h_arena_miss
            do_pref_v: Callable[[], None] | None = None
            if gpu_routed is not None and callable(route_precomp_fn):
                precomp_route, pred_cands_v = gpu_routed
                routed_block = route_precomp_fn(layer, precomp_route, defer_reserve=True)
                shared = shared_pre if shared_pre is not None else b.shared_expert(mixed_m, w, p + "mlp.")
                if has_pref_v:
                    _dyn_ref_g = self.dynamic
                    _cands_ref_g = pred_cands_v

                    def _do_pref_gpu() -> None:
                        _dyn_ref_g.prefetch_candidates(layer + 1, _cands_ref_g)

                    do_pref_v = _do_pref_gpu
                extra_async_v: tuple[TensorHandle, ...] = () if shared_pre is not None else (shared,)
            else:
                if callable(eval_router):
                    dyn_logits, pred_np_v = eval_router(logits, pred_mx_v)
                else:
                    dyn_logits = self._dynamic_logits(logits)
                    pred_np_v = None
                shared = shared_pre if shared_pre is not None else b.shared_expert(mixed_m, w, p + "mlp.")
                if shared_pre is None and callable(async_submit):
                    async_submit(shared)
                routed_block = self.dynamic.route_block_layer(layer, dyn_logits, defer_reserve=True)
                if pred_np_v is not None:
                    _dyn_ref_v = self.dynamic
                    _pred_np_v_ref = pred_np_v

                    def _do_pref_v() -> None:
                        _dyn_ref_v.prefetch_hint(layer + 1, _pred_np_v_ref, per_row=3)

                    do_pref_v = _do_pref_v
                elif self.prefetch:
                    def _do_pref_v_fb() -> None:
                        self._prefetch_next(layer, mixed_m)

                    do_pref_v = _do_pref_v_fb
                extra_async_v = ()
            routed_split_combine = getattr(b, "routed_moe_split_combine", None)
            do_pref_v_ran = False
            h_fused: TensorHandle | None = None
            try:
                pending = self.dynamic.pending_block_loads(layer)
                route = Route(ids=routed_block.ids, weights=routed_block.weights)
                if callable(routed_split_combine):
                    route_trusted = gpu_routed is not None
                    if pending:
                        h_fused = routed_split_combine(
                            mixed_m, route, layer_experts, self._identity(layer),
                            shared=shared, stream=h, injection=inj_m, cfg=cfg,
                            pending_experts=pending,
                            finish_pending=self.dynamic.finish_deferred_reserve,
                            extra_async=extra_async_v,
                            on_after_resident_submit=do_pref_v,
                            trusted=route_trusted,
                        )
                        do_pref_v_ran = True
                    else:
                        self.dynamic.await_block_loads()
                        h_fused = routed_split_combine(
                            mixed_m, route, layer_experts, self._identity(layer),
                            shared=shared, stream=h, injection=inj_m, cfg=cfg,
                            trusted=route_trusted,
                        )
                elif pending:
                    routed = routed_split(
                        mixed_m, route, layer_experts, self._identity(layer),
                        pending_experts=pending,
                        finish_pending=self.dynamic.finish_deferred_reserve,
                        extra_async=extra_async_v,
                        on_after_resident_submit=do_pref_v,
                    )
                    do_pref_v_ran = True
                else:
                    self.dynamic.await_block_loads()
                    routed = b.routed_moe(mixed_m, route, layer_experts, self._identity(layer))
                self.dynamic.await_block_loads()
            except BaseException:
                cancel = getattr(self.dynamic, "cancel_deferred_reserve", None)
                if callable(cancel):
                    cancel()
                raise
            if h_fused is None:
                moe = b.add(routed, shared)
                h_fused = b.hc_combine(h, moe, inj_m, cfg)
            if callable(async_submit):
                async_submit(h_fused)
            if not do_pref_v_ran and do_pref_v is not None:
                do_pref_v()
            return h_fused
        if callable(async_submit):
            # MLX 経路（非分割）: logits を host へ確定させた直後に shared_expert を GPU へ非同期投入し、SSD 並列読込と重ねる
            dyn_logits = self._dynamic_logits(logits)
            shared = b.shared_expert(mixed_m, w, p + "mlp.")
            async_submit(shared)
            routed_block = self.dynamic.route_block_layer(layer, dyn_logits)
        else:
            routed_block = self.dynamic.route_block_layer(layer, logits)
        self._prefetch_next(layer, mixed_m)
        self.dynamic.await_block_loads()  # 予備の発行を待つ（device slot の予備を計算に読む前に完了させる。decode の await と同じ順序）
        route = Route(ids=routed_block.ids, weights=routed_block.weights)
        routed = b.routed_moe(mixed_m, route, self.experts[layer], self._identity(layer))
        if shared is None:
            shared = b.shared_expert(mixed_m, w, p + "mlp.")
        moe = b.add(routed, shared)
        return b.hc_combine(h, moe, inj_m, cfg)

    def _conversation_boundary(self) -> None:
        """計算・観測・読込み・検証blockが閉じた境界だけを受ける。"""
        if self._executing or self._verify_tokens or self._pending_observe or self.position != self.observed_tokens:
            raise BlockError("BLOCK conversation checkpoint outside a completed forward boundary")
        if self.dynamic is not None:
            if self.dynamic.block_open or self.dynamic._pending:
                raise BlockError("BLOCK conversation checkpoint while verify block or loads are pending")
            self.dynamic.resident._no_block_open("conversation checkpoint")
            transfers = self.dynamic.transfers
            if transfers is not None:
                settle = getattr(transfers, "settle_retier", None)
                if callable(settle):
                    settle()
                if transfers.has_pending:
                    raise BlockError("BLOCK conversation checkpoint while transfers are pending")

    def _conversation_hook(self, name: str) -> Any:
        """能力不足をfull保存へfallbackせず拒否する。"""
        hook = getattr(self.backend, name, None)
        if not callable(hook):
            raise BlockError(f"BLOCK backend has no conversation checkpoint capability: {name}")
        return hook

    def snapshot_conversation(self, *, terminal: bool = False) -> ConversationSnapshot:
        """boundary1個＋live terminal1個。terminalは位置/owner/revisionのみでpayloadは持たない。"""
        self._conversation_boundary()
        if type(terminal) is not bool:
            raise BlockError("BLOCK conversation terminal mode must be bool")
        revision = self._conversation_hook("conversation_revision")(self.state, self.position)
        state = pool = dynamic = dynamic_revision = None
        if terminal:
            if self.dynamic is not None:
                dynamic_revision = self.dynamic.resident.mutations
        else:
            state = self._conversation_hook("snapshot_conversation")(self.state, self.position)
            pool = self.pool.snapshot()
            dynamic = None if self.dynamic is None else self.dynamic.resident.snapshot()
            self._conv_marks.clear()
        mark = ConversationSnapshot(self._conv_owner, id(self.state), self.cfg, self.identity, self.position,
                                    self.observed_tokens, revision, terminal, state, pool, dynamic, dynamic_revision,
                                    (id(self.pool), self.pool.revision) if terminal else None)
        self._conv_marks["terminal" if terminal else "boundary"] = mark
        return mark

    def validate_conversation(self, mark: object) -> ConversationSnapshot:
        """backend/pool/LRUをすべて事前検査し、loaderを一度も呼ばずに不正な印を拒否する。"""
        self._conversation_boundary()
        if not isinstance(mark, ConversationSnapshot):
            raise BlockError("BLOCK conversation handle kind mismatch (not full/light)")
        role = "terminal" if mark.terminal else "boundary"
        if (self._conv_marks.get(role) is not mark or mark.owner is not self._conv_owner
                or mark.state_owner != id(self.state) or mark.cfg != self.cfg or mark.identity != self.identity
                or mark.kind != "conversation" or mark.version != 1):
            raise BlockError("BLOCK conversation mark retired/branch-consumed or binding mismatch")
        if type(mark.position) is not int or mark.position != mark.observed or not 0 <= mark.position <= self.position:
            raise BlockError("BLOCK conversation saved position/observation mismatch")
        revision = self._conversation_hook("conversation_revision")(self.state, self.position)
        if mark.terminal:
            if (mark.position != self.position or mark.observed != self.observed_tokens or mark.revision != revision
                    or mark.state is not None or mark.pool is not None or mark.dynamic is not None
                    or mark.pool_revision != (id(self.pool), self.pool.revision)
                    or mark.dynamic_revision != (None if self.dynamic is None else self.dynamic.resident.mutations)):
                raise BlockError("BLOCK conversation terminal no longer matches live (cannot restore a terminal copy)")
            return mark
        self._conversation_hook("validate_conversation")(self.state, mark.state, self.position)
        if mark.state.position != mark.position:
            raise BlockError("BLOCK conversation backend/Executor position mismatch")
        try:
            phase, current, decode, mass, loaded = mark.pool
            if phase not in ("prefill", "decode") or type(loaded) is not int or loaded < 0:
                raise ValueError("phase/loaded")
            self.pool._check(current)
            if decode is not None:
                self.pool._check(decode)
            if set(mass) != {"prefill", "decode"}:
                raise ValueError("mass keys")
            for arr in mass.values():
                if (not isinstance(arr, np.ndarray) or arr.dtype != np.float64
                        or arr.shape != (self.cfg.layers, self.cfg.experts) or not np.isfinite(arr).all()):
                    raise ValueError("mass shape/dtype")
            if (self.dynamic is None) != (mark.dynamic is None):
                raise ValueError("dynamic mode")
            if self.dynamic is not None:
                if (not isinstance(mark.dynamic, tuple) or len(set(mark.dynamic)) != len(mark.dynamic)
                        or len(mark.dynamic) > self.dynamic.resident.capacity):
                    raise ValueError("LRU keys")
                for key in mark.dynamic:
                    self.dynamic.resident._check_key(key)
        except (ValueError, TypeError, KeyError) as exc:
            raise BlockError("BLOCK conversation pool/LRU schema mismatch") from exc
        return mark

    def restore_conversation(self, mark: object) -> None:
        """Bのみを戻して旧Tを消費する。Tはliveの検査のみでstate/LRU/tapを戻さない。"""
        snap = self.validate_conversation(mark)
        if snap.terminal:
            return
        try:
            if self.dynamic is not None:
                self.dynamic.resident.restore(snap.dynamic)
                if self.dynamic.resident.snapshot() != snap.dynamic:
                    raise BlockError("BLOCK conversation LRU restore readback mismatch")
            self._conversation_hook("restore_conversation")(self.state, snap.state, self.position)
            self.pool.restore(snap.pool)
            self.position, self.observed_tokens = snap.position, snap.observed
            self._conv_marks.pop("terminal", None)
            self._conversation_hook("conversation_revision")(self.state, self.position)
        except BaseException as exc:
            self.discard_conversation()
            raise BlockError("BLOCK conversation restore I/O/state failure; all marks retired") from exc

    def discard_conversation(self, *, release: bool = True) -> None:
        """印を全失効する。turn再利用の印消費だけなら共有live holderは解放しない。"""
        self._conv_marks.clear()
        hook = getattr(self.backend, "discard_conversation", None)
        if callable(hook):
            hook(self.state, release=release)

    def snapshot(self) -> ExecSnapshot:
        """forward 境界の checkpoint。block 検証の棄却後の復元に使う。"""
        dynamic = None if self.dynamic is None else self.dynamic.resident.snapshot()
        return ExecSnapshot(self.backend.snapshot(self.state), self.position, self.observed_tokens, self.pool.snapshot(), dynamic)

    def restore(self, snap: ExecSnapshot) -> None:
        """同じ実行器の checkpoint だけを戻し、常駐集合と LRU の並びを readback する。"""
        if not isinstance(snap, ExecSnapshot):
            raise BlockError("BLOCK restore needs a full ExecSnapshot (not a conversation/light mark)")
        if (self.dynamic is None) != (snap.dynamic is None):
            raise BlockError("BLOCK dynamic cache snapshot mode mismatch")
        if self.dynamic is not None:
            self.dynamic.resident.restore(snap.dynamic)
            if self.dynamic.resident.snapshot() != snap.dynamic:
                raise BlockError("BLOCK dynamic cache snapshot restore mismatch (resident set or LRU order)")
        self.backend.restore(self.state, snap.state)
        self._conv_marks.clear()
        self.position, self.observed_tokens = snap.position, snap.observed
        self.pool.restore(snap.pool)

    def sampling_default(self) -> Sampling:
        """配布の既定（Qwen 推奨の思考あり・presence 0、自動変更しない）。"""
        return Sampling()
