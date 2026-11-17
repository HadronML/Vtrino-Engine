"""P2T の数値の正本（CPU・numpy のみ）: prompt router（P1s・D1H）の推論、allocator、EMA、logit mask。

vLLM に依存しない。Apple Silicon（MLX）側の一致検査にもこの式を使う（`tests/fixtures/p2t/`）。

出典（式の正本は Vtrino-V1-Flash、学習側のコードは持ち込まない）:
- P1s 推論: `src/vtrino/analysis/prouter_prefill_small.py`（PrefillRouter.features / predict_features）と
  HF 同梱 `PromptRouter-P1s/inference.py`（clip→層L1→float32 の後処理）。
- D1H 推論・EMA・混合: `src/vtrino/analysis/prouter_history_router.py`（HistoryRouter.utility、
  mixed_utility、EpisodeHistory.observe）と HF 同梱 `PromptRouter-D1H/inference.py`。
- allocator: `src/vtrino/analysis/prouter_ridge_v1.py` の allocate_pool（層K本→全層横断の大きい順、
  同値は層番号→expert番号の昇順）。
- 因果文脈: `src/vtrino/train/pool_builder.py` の causal_history（同 episode・同 split・当該より前だけ）。

流用してよい外部コードは MIT/Apache-2.0 のみ。本モジュールは正本の式を新しく書いた（学習用の作りは持ち込まない）。
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

LAYERS = 48
EXPERTS = 512
MIN_K = 10
TOP_K = 10
HASH_BUCKETS = 16384
HASH_MULTIPLIER = 2654435761
EFFORTS: tuple[str, ...] = ("low", "medium", "non-thinking", "xhigh")
D1H_BETA = 0.6
EMA_ALPHA = 0.5
LOOP_MIN_TOKENS = 2000
LOOP_BLOCK_TOKENS = 32
LOOP_REPEAT_THRESHOLD = 0.5
HISTORY_ROW_SUM_MAX = 1.00002
MASS_RTOL = 2e-5
MASS_ATOL = 2e-6


# --- 入力の正規化・検査 --------------------------------------------------------------------------


def _check_effort(effort: str) -> None:
    """語彙外の effort を拒否する（黙った既定値へ退避しない）。"""
    if effort not in EFFORTS:
        raise ValueError(f"BLOCK unknown effort: {effort!r} (vocabulary {EFFORTS})")


def effort_one_hot(effort: str) -> np.ndarray:
    """effort one-hot（語彙順）と末尾の bias=1 を float64 で返す。"""
    _check_effort(effort)
    out = np.zeros(len(EFFORTS) + 1, np.float64)
    out[EFFORTS.index(effort)] = 1.0
    out[-1] = 1.0
    return out


def token_tf(tokens: list[int] | np.ndarray) -> np.ndarray:
    """chat template 後の非負整数 token を、乗算ハッシュの下位14bitの TF（件数/長さ）へ変換する。

    出典: prouter_router_v2.token_tf と同じ式（uint64 乗算→下位14bit→bincount→float32 で割る）。
    """
    if isinstance(tokens, list):
        if len(tokens) == 0 or any(type(t) is not int for t in tokens):
            raise ValueError("BLOCK input_token_ids must be a non-empty integer sequence")
        a = np.asarray(tokens, dtype=np.int64)
    else:
        a = np.asarray(tokens)
        if a.ndim != 1 or a.size == 0 or not np.issubdtype(a.dtype, np.integer):
            raise ValueError("BLOCK input_token_ids must be a non-empty 1-D integer array")
    if np.any(a < 0):
        raise ValueError("BLOCK token ID must be non-negative")
    ids = ((a.astype(np.uint64) * np.uint64(HASH_MULTIPLIER)) & np.uint64(HASH_BUCKETS - 1)).astype(np.int64)
    return np.bincount(ids, minlength=HASH_BUCKETS).astype(np.float32) / np.float32(a.size)


def _layer_l1(matrix: np.ndarray) -> np.ndarray:
    """各層の和を1にする（和0の層は0のまま）。正本 layer_normalize と同じ。"""
    s = matrix.sum(axis=-1, keepdims=True)
    out: np.ndarray = np.divide(matrix, s, out=np.zeros_like(matrix), where=s > 0)
    return out


def normalize_mass(mass: np.ndarray) -> np.ndarray:
    """routing mass（48×512）を層L1にする。欠測・負・非有限・shape違いは拒否する。"""
    a = np.asarray(mass, np.float64)
    if a.shape != (LAYERS, EXPERTS) or not np.isfinite(a).all() or np.any(a < 0):
        raise ValueError("BLOCK invalid routing mass (must be 48×512, non-negative, finite)")
    return _layer_l1(a)


# --- allocator と mask --------------------------------------------------------------------------


def allocate_pool(utility: np.ndarray, budget: int, minimum_k: int = MIN_K) -> np.ndarray:
    """各層 minimum_k 本を確保し、残りを全層横断で utility の大きい順に配る（bool の 層×expert）。

    同値は層番号→expert番号の小さい順。出典: prouter_ridge_v1.allocate_pool（stable argsort）。
    """
    u = np.asarray(utility, dtype=np.float64)
    if u.ndim != 2 or not np.isfinite(u).all():
        raise ValueError("BLOCK utility must be a finite 2-D array")
    layers, experts = u.shape
    if type(budget) is not int or not layers * minimum_k <= budget <= layers * experts:
        raise ValueError("BLOCK budget out of range: must be at least layers×K and at most all experts")
    order = np.argsort(-u, axis=1, kind="stable")
    pool = np.zeros((layers, experts), dtype=bool)
    pool[np.arange(layers)[:, None], order[:, :minimum_k]] = True
    rest = np.where(pool, -np.inf, u).reshape(-1)
    flat = pool.reshape(-1)
    flat[np.argsort(-rest, kind="stable")[: budget - layers * minimum_k]] = True
    return pool


def mask_logits(logits: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """pool 外の logit を -inf にする（top-k の前に掛ける）。pool 内は元の値のまま。

    logits と allowed は同じ shape（トークン×層×expert でも 層×expert でも可）でなければ拒否する。
    """
    x = np.asarray(logits, np.float64)
    m = np.asarray(allowed, dtype=bool)
    if x.shape != m.shape:
        raise ValueError("BLOCK logits and pool shape mismatch")
    return np.where(m, x, -np.inf)


def top_k_after_mask(logits: np.ndarray, allowed: np.ndarray, k: int = TOP_K) -> np.ndarray:
    """mask 後の top-k の expert ID（層ごと、stable 降順）。pool 外を含めば BLOCK する。"""
    masked = mask_logits(logits, allowed)
    ids = np.argsort(-masked, axis=-1, kind="stable")[..., :k]
    if not np.all(np.take_along_axis(np.asarray(allowed, dtype=bool), ids, axis=-1)):
        raise ValueError("BLOCK mask violation: an expert outside the pool entered top-k")
    return ids


# --- 過去 turn（因果文脈）と EMA ----------------------------------------------------------------


def _validate_tokens(token_ids: tuple[int, ...], tokens: int) -> None:
    """正本 validate_tokens と同じ: 分母 decode_tokens ≤ 長さ ≤ decode_tokens+1（EOS 付きを許す）。"""
    if (type(tokens) is not int or tokens < 0
            or not all(type(t) is int and t >= 0 for t in token_ids)
            or not tokens <= len(token_ids) <= tokens + 1):
        raise ValueError("BLOCK complete token_ids required (decode_tokens ≤ length ≤ decode_tokens+1)")


def is_loop(token_ids: tuple[int, ...], tokens: int) -> bool:
    """正本 is_loop: 2000 decode token 以上かつ 32-token 非重複 block の重複率 0.5 以上で真。"""
    _validate_tokens(token_ids, tokens)
    blocks = Counter(tuple(token_ids[i:i + LOOP_BLOCK_TOKENS]) for i in range(0, len(token_ids) - LOOP_BLOCK_TOKENS + 1, LOOP_BLOCK_TOKENS))
    n = sum(blocks.values())
    fraction = (n - len(blocks)) / n if n else 0.0
    return tokens >= LOOP_MIN_TOKENS and fraction >= LOOP_REPEAT_THRESHOLD


class EpisodeHistory:
    """1 episode の EMA 状態。空 decode とループ区間は状態に入れない（正本 EpisodeHistory.observe）。"""

    def __init__(self) -> None:
        self.history = np.zeros((LAYERS, EXPERTS), np.float64)
        self.has = False

    def observe(self, *, tokens: int, mass: np.ndarray, token_ids: tuple[int, ...]) -> None:
        """mask 前の decode 集約を検査し、初回は代入、以後は新旧 0.5/0.5 で更新する。"""
        _validate_tokens(token_ids, tokens)
        a = np.asarray(mass, np.float64)
        normalize_mass(a)  # 形状・有限・非負の検査だけ。EMAにはraw massを使う。
        if not np.allclose(a.sum(axis=1), tokens, rtol=MASS_RTOL, atol=MASS_ATOL):
            raise ValueError("BLOCK decode mass and decode_tokens denominator mismatch")
        if tokens < 1 or is_loop(token_ids, tokens):
            return
        demand = a / tokens
        self.history = EMA_ALPHA * demand + (1 - EMA_ALPHA) * self.history if self.has else demand
        self.has = True


def causal_history(current_invocation_index: int, turns: tuple[HistoryTurn, ...]) -> tuple[np.ndarray, bool]:
    """当該 invocation より前の完了 turn だけを、時刻順に EMA へ畳み込む（未来 turn は拒否）。

    出典: pool_builder.causal_history（episode・split の一致は呼出側が保証する）。
    """
    if type(current_invocation_index) is not int or current_invocation_index < 0 or not isinstance(turns, tuple):
        raise ValueError("BLOCK invocation number and a tuple of turns required")
    state = EpisodeHistory()
    seen: set[int] = set()
    for turn in sorted(turns, key=lambda t: t.invocation_index):
        if turn.invocation_index >= current_invocation_index:
            raise ValueError("BLOCK turn at or after the current invocation put into history (future information)")
        if turn.invocation_index in seen:
            raise ValueError("BLOCK duplicate turn for the same invocation")
        seen.add(turn.invocation_index)
        state.observe(tokens=turn.decode_tokens, mass=turn.mass, token_ids=turn.token_ids)
    return state.history.copy(), state.has


@dataclass(frozen=True)
class HistoryTurn:
    """同 episode の完了 turn。mask 前の decode 集約（48×512）と、その token 列を持つ。"""

    invocation_index: int
    decode_tokens: int
    token_ids: tuple[int, ...]
    mass: np.ndarray = field(repr=False)

    def __post_init__(self) -> None:
        """時刻・分母・token 長・mass 契約を検査し、配列を独立コピーにする。"""
        if type(self.invocation_index) is not int or self.invocation_index < 0:
            raise ValueError("BLOCK turn timestamp must be a non-negative integer")
        _validate_tokens(self.token_ids, self.decode_tokens)
        m = np.array(self.mass, dtype=np.float64, copy=True)
        normalize_mass(m)
        object.__setattr__(self, "mass", m)


# --- 推論（P1s・D1H） ---------------------------------------------------------------------------


@dataclass(frozen=True)
class P1sParams:
    """P1s（prefill）の重み。trunk は (16384+4)×hidden、head は hidden×(48×512)、bias・base は 48×512。"""

    trunk: np.ndarray
    head: np.ndarray
    bias: np.ndarray
    base: np.ndarray
    tf_scale: float = 32.0
    head_divisor: float = 512.0


@dataclass(frozen=True)
class D1HParams:
    """D1H（decode）の重み。prior は 4×48×512（effort 別）、weights は 48×1030×512。"""

    prior: np.ndarray
    weights: np.ndarray


@dataclass(frozen=True)
class D1Params:
    """PromptRouter-D1（decode の初期 pool）の重み。prior は 5×48×512（効果 4 種＋全体平均、FP64）、weights は 48×517×512（FP32）。"""

    prior: np.ndarray
    weights: np.ndarray


@dataclass(frozen=True)
class P2TParams:
    """重み一式。d1 は decode の既定の router（配布の検査が要求する）、d1h は比較用の旧 router（配布には入れない・省略可）。"""

    p1s: P1sParams
    d1h: D1HParams | None = None
    d1: D1Params | None = None


def p1s_utility(prompt_tokens: tuple[int, ...], effort: str, params: P2TParams) -> np.ndarray:
    """P1s の予測 prefill mass（48×512）。clip→層L1→float32 の後処理後の値（HF 規則）。

    出典: HF PromptRouter-P1s/inference.py と prouter_prefill_small.PrefillRouter（MLP・bias/base の加算）。
    """
    if not prompt_tokens:
        raise ValueError("BLOCK prompt_tokens must be non-empty")
    p = params.p1s
    tf = token_tf(list(prompt_tokens)) * np.float32(p.tf_scale)
    meta = effort_one_hot(effort)[:-1].astype(np.float32)
    x = np.concatenate([tf, meta])
    hidden = np.maximum(x @ p.trunk, 0)
    out = (hidden @ p.head + p.bias) / np.float32(p.head_divisor) + p.base
    if not np.isfinite(out).all():
        raise ValueError("BLOCK P1s prediction is not finite")
    out = np.maximum(out.reshape(LAYERS, EXPERTS).astype(np.float64), 0)
    sums = out.sum(axis=1, keepdims=True)
    if np.any(sums <= 0):
        raise ValueError("BLOCK P1s prediction has an empty layer")
    return np.asarray((out / sums).astype(np.float32).astype(np.float64), dtype=np.float64)


def d1h_utility(mass: np.ndarray, effort: str, history: np.ndarray, has: bool, params: P2TParams) -> np.ndarray:
    """D1H の raw utility（clip なし・48×512）。history は既に EMA の値（和 ≤ 1.00002）。

    出典: HF PromptRouter-D1H/inference.py の utility（prior＋[√x, √EMA, has, effort, bias]·W）。
    """
    x = normalize_mass(mass)
    h = np.asarray(history, np.float64)
    if h.shape != (LAYERS, EXPERTS) or not np.isfinite(h).all() or np.any(h < 0) or (not has and np.any(h)) \
            or np.any(h.sum(axis=1) > HISTORY_ROW_SUM_MAX):
        raise ValueError("BLOCK invalid history (shape, non-negative, consistency with has, layer-sum limit)")
    meta = np.tile(effort_one_hot(effort), (LAYERS, 1))
    z = np.concatenate([np.sqrt(x), np.sqrt(h), np.full((LAYERS, 1), float(has)), meta], axis=1)
    if params.d1h is None:
        raise ValueError("BLOCK PromptRouter-D1H parameters are not loaded (comparison-only router)")
    prior = params.d1h.prior[EFFORTS.index(effort)]
    out: np.ndarray = prior + np.einsum("lp,lpe->le", z, params.d1h.weights.astype(np.float64))
    return out


def mixed_utility(mass: np.ndarray, effort: str, history: np.ndarray, has: bool, params: P2TParams,
                  *, beta: float = D1H_BETA) -> np.ndarray:
    """(1-β)·D1H＋β·EMA。配布の既定 β=0.6（自由な β は受理しない）。"""
    if type(beta) not in (float, int) or not np.isfinite(beta) or float(beta) != D1H_BETA:
        raise ValueError("BLOCK mixing coefficient β must be the distributed default 0.6 (arbitrary values rejected)")
    h = np.asarray(history, np.float64)
    return (1 - beta) * d1h_utility(mass, effort, h, has, params) + beta * h


def prefill_pool(prompt_tokens: tuple[int, ...], effort: str, params: P2TParams, *, budget: int) -> np.ndarray:
    """prefill の pool（bool 48×512）。P1s の予測を明示 budget で配分する。"""
    return allocate_pool(p1s_utility(prompt_tokens, effort, params), budget, MIN_K)


def decode_pool(mass: np.ndarray, effort: str, history: np.ndarray, has: bool, params: P2TParams, *, budget: int) -> np.ndarray:
    """decode の pool（bool 48×512）。旧 D1H と EMA の混合（比較の記録用、既定の経路では使わない）。"""
    return allocate_pool(mixed_utility(mass, effort, history, has, params), budget, MIN_K)


def d1_utility(mass: np.ndarray, effort: str, params: P2TParams) -> np.ndarray:
    """D1 の raw utility（48×512）。入力は prompt 全体の router mass と effort だけ（過去 turn・EMA は使わない）。

    出典: HF 配布 `PromptRouter-D1/inference.py` の `DecodeRouter.utility`（prior[effort] + 層ごとの einsum）。
    z = [sqrt(層 L1 の mass)（512）, effort one-hot（4）, bias 1]。配布の D1 の重みは全層で FP32。
    """
    if params.d1 is None:
        raise ValueError("BLOCK PromptRouter-D1 parameters are not loaded")
    x = normalize_mass(mass)
    meta = np.tile(effort_one_hot(effort), (LAYERS, 1))
    z = np.concatenate([np.sqrt(x), meta], axis=1)
    prior = params.d1.prior[EFFORTS.index(effort)]
    out: np.ndarray = prior + np.einsum("li,lie->le", z, params.d1.weights.astype(np.float64), optimize=False)
    return out


def decode_pool_d1(mass: np.ndarray, effort: str, params: P2TParams, *, budget: int) -> np.ndarray:
    """decode の初期 pool（bool 48×512）。PromptRouter-D1 の utility を明示 budget で配分する（既定の decode 経路）。"""
    return allocate_pool(d1_utility(mass, effort, params), budget, MIN_K)


# --- toy の重み（式で生成。fixture には重みを含めない） -----------------------------------------

TOY_HIDDEN = 8
TOY_SEED = 20261110


def hash_unit(seed: int, count: int) -> np.ndarray:
    """整数ハッシュで、C 順 index 0..count-1 の [-1, 1) の決定的な値を作る。

    式（MLX でも同じ式で再現する）: x = ((i·2654435761 + seed·40503) mod 2^32)、
    x ^= x>>13、x = (x·2246822519) mod 2^32、x ^= x>>16、値 = x/(2^32−1)·2−1。
    """
    i = np.arange(count, dtype=np.uint64)
    x = (i * np.uint64(2654435761) + np.uint64(seed) * np.uint64(40503)) & np.uint64(0xFFFFFFFF)
    x ^= x >> np.uint64(13)
    x = (x * np.uint64(2246822519)) & np.uint64(0xFFFFFFFF)
    x ^= x >> np.uint64(16)
    return (x.astype(np.float64) / 4294967295.0) * 2.0 - 1.0


def toy_params() -> P2TParams:
    """toy の P1s・D1H 重みを式で作る。寸法は 48×512（本番と同じ）、P1s の hidden だけ toy。"""
    efforts = len(EFFORTS)
    trunk = (hash_unit(TOY_SEED + 1, (HASH_BUCKETS + efforts) * TOY_HIDDEN) * 0.05).reshape(HASH_BUCKETS + efforts, TOY_HIDDEN)
    head = (hash_unit(TOY_SEED + 2, TOY_HIDDEN * LAYERS * EXPERTS) * 0.5).reshape(TOY_HIDDEN, LAYERS * EXPERTS)
    bias = hash_unit(TOY_SEED + 3, LAYERS * EXPERTS) * 0.1
    raw_base = np.abs(hash_unit(TOY_SEED + 4, LAYERS * EXPERTS)).reshape(LAYERS, EXPERTS) + 1e-3
    base = (raw_base / raw_base.sum(axis=1, keepdims=True)).reshape(-1)
    width = 2 * EXPERTS + 1 + efforts + 1  # [√x(512), √EMA(512), has(1), effort one-hot(4), bias(1)]
    prior = hash_unit(TOY_SEED + 5, efforts * LAYERS * EXPERTS).reshape(efforts, LAYERS, EXPERTS) * 0.01
    weights = (hash_unit(TOY_SEED + 6, LAYERS * width * EXPERTS) * 0.001).reshape(LAYERS, width, EXPERTS)
    # D1（入力幅 512＋effort 4＋bias 1）の toy 重み。式は別シードで決定的に作る。
    d1_width = EXPERTS + efforts + 1
    d1_prior = hash_unit(TOY_SEED + 7, (efforts + 1) * LAYERS * EXPERTS).reshape(efforts + 1, LAYERS, EXPERTS) * 0.01
    d1_weights = (hash_unit(TOY_SEED + 8, LAYERS * d1_width * EXPERTS) * 0.001).reshape(LAYERS, d1_width, EXPERTS)
    return P2TParams(
        p1s=P1sParams(trunk=trunk.astype(np.float32), head=head.astype(np.float32),
                      bias=bias.astype(np.float32), base=base.astype(np.float32)),
        d1h=D1HParams(prior=prior.astype(np.float64), weights=weights.astype(np.float32)),
        d1=D1Params(prior=d1_prior.astype(np.float64), weights=d1_weights.astype(np.float32)),
    )


# --- fixture の期待値の束縛 ---------------------------------------------------------------------


def sha256_of(array: np.ndarray) -> str:
    """C 順の float64 の SHA-256（小文字16進）。fixture の utility_sha256 と照合する。"""
    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.float64).tobytes()).hexdigest()


# --- HF 配布物の読込（P1s・D1H の config・safetensors） ----------------------------------------


def load_hf_p1s(root: Path, *, expected_layers: int = LAYERS, expected_experts: int = EXPERTS,
                expected_buckets: int = HASH_BUCKETS) -> P1sParams:
    """HF 配布の P1s（config.json＋model.safetensors）を読み、期待 router 名と tensor 形状を検査する。

    safetensors は遅延 import。toy の明示寸法は読込検査専用で、推論式の48×512は変更しない。
    """
    from safetensors.numpy import load_file

    config = _read_router_config(root, "P1s", expected_layers=expected_layers, expected_experts=expected_experts)
    tensors = load_file(str(root / "model.safetensors"))
    buckets, width, efforts = int(config["hash_buckets"]), int(config["hidden_size"]), len(config["effort_vocab"])
    if buckets != expected_buckets:
        # 推論の hash は HASH_BUCKETS 固定。違う config を読込で通すと推論時に形エラーか誤った値になる。
        raise ValueError(f"BLOCK P1s hash_buckets {buckets} differs from the fixed inference value {expected_buckets}")
    expected = {"trunk": (buckets + efforts, width), "head": (width, expected_layers * expected_experts),
                "bias": (expected_layers * expected_experts,), "base": (expected_layers * expected_experts,)}
    if set(tensors) != set(expected) or any(tensors[k].shape != s or tensors[k].dtype != np.float32 for k, s in expected.items()):
        raise ValueError("BLOCK P1s tensor set, shape, or dtype does not match the expectation")
    return P1sParams(trunk=tensors["trunk"], head=tensors["head"], bias=tensors["bias"], base=tensors["base"],
                     tf_scale=float(config["tf_scale"]), head_divisor=float(config["head_divisor"]))


def load_hf_d1h(root: Path, *, expected_layers: int = LAYERS, expected_experts: int = EXPERTS) -> D1HParams:
    """HF 配布の D1H を読み、期待 router 名と tensor 形状を検査する（β と EMA の規則は config で固定）。"""
    from safetensors.numpy import load_file

    config = _read_router_config(root, "D1H", expected_layers=expected_layers, expected_experts=expected_experts)
    tensors = load_file(str(root / "model.safetensors"))
    efforts, width = len(config["effort_vocab"]), int(config["feature_width"])
    if width != 2 * expected_experts + 6:
        raise ValueError("BLOCK D1H feature_width does not match the expert count")
    expected = {"prior": ((efforts, expected_layers, expected_experts), np.float64),
                "weights": ((expected_layers, width, expected_experts), np.float32)}
    if set(tensors) != set(expected) or any(tensors[k].shape != s or tensors[k].dtype != d for k, (s, d) in expected.items()):
        raise ValueError("BLOCK D1H tensor set, shape, or dtype does not match the expectation")
    if float(config["beta"]) != D1H_BETA:
        raise ValueError("BLOCK D1H beta does not match the distributed default 0.6")
    return D1HParams(prior=tensors["prior"], weights=tensors["weights"])


def load_hf_d1(root: Path, *, expected_layers: int = LAYERS, expected_experts: int = EXPERTS) -> D1Params:
    """HF 配布の D1（decode の初期 pool の router）を読み、router 名・tensor 形状を検査する。

    実 export の prior は (5, 48, 512): 効果 4 種（EFFORTS 順）＋全体平均の fallback 行。配布の D1 は入力が
    sqrt(層 L1 の mass)（512）＋effort（4）＋bias（1）の 517 幅。全層 FP32（weights）・FP64（prior）。
    """
    from safetensors.numpy import load_file

    config = _read_router_config(root, "D1", expected_layers=expected_layers, expected_experts=expected_experts)
    tensors = load_file(str(root / "model.safetensors"))
    efforts = len(config["effort_vocab"])
    width = expected_experts + efforts + 1
    expected = {"prior": ((efforts + 1, expected_layers, expected_experts), np.float64),
                "weights": ((expected_layers, width, expected_experts), np.float32)}
    if set(tensors) != set(expected) or any(tensors[k].shape != s or tensors[k].dtype != d for k, (s, d) in expected.items()):
        raise ValueError("BLOCK D1 tensor set, shape, or dtype does not match the expectation")
    return D1Params(prior=tensors["prior"], weights=tensors["weights"])


def _read_router_config(root: Path, family: str, *, expected_layers: int, expected_experts: int) -> dict[str, Any]:
    """config.json を読み、router 名・語彙・対象 model が family と一致することを要求する。"""
    config: dict[str, Any] = json.loads((root / "config.json").read_text(encoding="utf-8"))
    if config.get("router") != f"PromptRouter-{family}" or tuple(config.get("effort_vocab", ())) != EFFORTS:
        raise ValueError(f"BLOCK config for PromptRouter-{family} does not match the expected value")
    if (type(expected_layers) is not int or type(expected_experts) is not int or min(expected_layers, expected_experts) <= 0
            or config.get("layers") != expected_layers or config.get("experts") != expected_experts):
        raise ValueError("BLOCK config layers/experts do not match the explicit expected values (default 48×512)")
    return config
