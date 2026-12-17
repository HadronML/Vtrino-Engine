"""MLX backend（正しさの版、Apple Silicon の Metal）: CPU 参照 backend と同じ数式を MLX 配列で計算する。

数式・BF16 丸めの位置・FP32 積和・expert の logical ID 昇順加算は `backends/reference/ops.py` が正本。
ここではその定義を MLX の演算で書き直す（参照の関数は torch を使うため import しない）。共通部品は共有する:
- N-gram の式: `backends/ngram_math.py`（参照と同じ関数）。
- NVFP4 の復元: `mlx.core.dequantize(mode="nvfp4")` を使い、結果が参照の `nvfp4_decode`（BF16 丸め後）と bit 一致することを
  quant 検査で確かめる（`quant.py`）。global は参照の `global × 2688` を global_scale に渡す。
- dense FP8 block128: 計算直前に厳密 BF16 へ復元し（exact でなければ BLOCK）、bf16 の matmul（FP32 累積）で計算する。
  差し込み口 `linear_fp8_metal`（hooks）を持つ。未登録は参照の式を使う。
- silent fallback はしない。MLX が Metal GPU で動かない時は生成時に BLOCK する（CPU で通った結果を合格にしない）。

既知の制約（正しさの版）: routed の復元は expert ごとに呼出しのたびに行う（pool 全体を BF16 に展開しない）。
第2段（速度と作業領域の上限）: GDN の再帰は chunk 単位（参照と同じ式の再配列、FP32 の丸めのみ異なる）。
QSA の indexer・attention は query tile 単位で、score・gather の作業領域は文脈長に比例しない（選択 ID の列だけ host へ送る）。
行ごとの Python ループは無い（chunk・tile の逐次のみ）。
"""

from __future__ import annotations

import contextlib
import math
import os
import threading
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import numpy as np

from vtrino_engine.backends.base import Capabilities, Geometry, Route, Sampling
from vtrino_engine.backends.handles import StateHandle, TensorHandle
from vtrino_engine.backends.mlx import fp8_kernel as fk
from vtrino_engine.backends.mlx import gdn_kernel as gk
from vtrino_engine.backends.mlx import nvfp4_dense_kernel as nkd
from vtrino_engine.backends.mlx import nvfp4_moe_kernel as nk
from vtrino_engine.backends.mlx import qsa_kernel as qk
from vtrino_engine.backends.mlx import quant as q

_nvfp4_decode_trusted = q.nvfp4_decode_trusted
from vtrino_engine.backends.mlx.dynamic_store import MLXDynamicLayer
from vtrino_engine.backends.mlx.resident import MLXResidentPool, ResidentLayer
from vtrino_engine.backends.mlx.state import MLXState, check_state, clone_data, state_nbytes
from vtrino_engine.backends.ngram_math import ngram_row_ids
from vtrino_engine.backends.torch_device.hooks import KernelHooks
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.shared_slot import SharedStore

BF = mx.bfloat16
F32 = mx.float32
U8 = mx.uint8
I64 = mx.int64
I32 = mx.int32
U32 = mx.uint32
U64 = mx.uint64
_SHARED_PLE_POOL: ThreadPoolExecutor | None = None
_SHARED_PLE_LOCK = threading.Lock()


def _shared_ple_pool() -> ThreadPoolExecutor:
    global _SHARED_PLE_POOL
    pool = _SHARED_PLE_POOL
    if pool is None:
        with _SHARED_PLE_LOCK:
            pool = _SHARED_PLE_POOL
            if pool is None:
                pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="vtrino-mlx-ple")
                _SHARED_PLE_POOL = pool
    return pool


# MLX backend の差し込み口の語彙（Metal kernel 用）。未登録は参照の式を使う。
KNOWN_MLX_HOOKS: frozenset[str] = frozenset({"linear_fp8_metal"})
# 配布の host 常駐（行だけ引いて MLX へ送る）。N-gram 表（memmap）と embedding。
# 第2段の作業領域の上限（文脈長に依らない）: GDN は chunk 単位（2 の冪）、QSA の score は query tile × 圧縮 key ブロック、
# 選択 KV の gather は attention の query tile ごと。
GDN_CHUNK = 32
QSA_QUERY_TILE = 64
QSA_GROUP_BLOCK = 256
QSA_ATTN_TILE = 32
# 第3段: FP8 block128 の dense 重みは行 tile ごとに BF16 へ復元して matmul する（全体の復元を作らない）。
# 行数は block128 の倍数（scale の格子に揃える）。既定 256 行（2 格子）。
DENSE_TILE_ROWS = 12288  # block128 の倍数（非 lm_head 全射影を 1 タイル化し prefill の 17 GB mx.concatenate を排除；lm_head も 60 MiB/tile）
# routed の 1 回の gather_qmm に入れる (token, expert) 対の上限。MLX 0.32.4 の sorted_indices=True は、1 回の対が
# 128 以上だと結果を誤るため（最小再現: 昇順・乱順とも P>=128 で誤差。127 以下は正解と一致）。127 で分割する。
GATHER_PAIRS = 127
HOST_RESIDENT_SUFFIXES: tuple[str, ...] = ("embed.weight", ".ple.table")
_DTYPE_NAMES = {"bfloat16": "BF16", "float32": "F32", "uint8": "U8", "int64": "I64", "int32": "I32"}
_MATERIALIZE = {"BF16": (np.uint16, BF), "F32": (np.float32, F32), "U8": (np.uint8, U8), "I64": (np.int64, I64)}


@dataclass(slots=True)
class _LazyGDNCtx:
    """部分採用（k < N）時にのみ k ステップ後の GDN conv 文脈 ctx を切り出す遅延表現（全採用時は 0 コスト）。"""

    conv_ctx0: mx.array
    proj: mx.array
    step_end: int
    conv_width: int


@dataclass(slots=True)
class _LazyGDNState:
    """部分採用（k < N）時にのみ k ステップ後の GDN 状態 S を復元する遅延表現（全採用時は 0 コスト）。"""

    proj: mx.array
    conv_ctx: mx.array
    conv_w: mx.array
    a_proj: mx.array
    b_proj: mx.array
    a_log: mx.array
    dt_bias: mx.array
    s_in: mx.array
    key_heads: int
    eps: float


def _metal_or_block() -> None:
    """既定の device が Metal GPU であることを検査する。CPU へ黙って落ちない。"""
    device = mx.default_device()
    if device.type != mx.DeviceType.gpu:
        raise BlockError(f"BLOCK MLX default device is not the GPU ({device}). CPU results do not count as MLX passes")


def recommended_metal_wired_limit() -> int:
    """Apple Silicon 統一メモリ上で macOS メモリ圧縮・スワップを防ぐ安全な Metal wired 上限（bytes）を返す。

    環境変数 `VTRINO_MLX_WIRED_LIMIT_MB` が設定されていれば優先する（`0` で自動設定を無効化）。
    32 GiB 機（recommended ≈ 24.96 GiB）では約 22.96 GiB となり、OS・Python・PLE 用に ~9 GiB の余白を残しつつ
    モデル＋常駐 expert（~20.2 GiB）の全量を Metal wired として保持できる。
    """
    raw_env = os.environ.get("VTRINO_MLX_WIRED_LIMIT_MB")
    if raw_env is not None:
        raw_s = raw_env.strip()
        if raw_s.isdigit():
            return int(raw_s) * (2**20)
    try:
        info = mx.device_info()
    except (RuntimeError, ValueError, OSError, AttributeError):
        return 0
    max_rec = int(info.get("max_recommended_working_set_size", 0) or 0)
    mem_size = int(info.get("memory_size", 0) or 0)
    if max_rec <= 0:
        return 0
    if mem_size >= 24 * (2**30):
        return max(0, min(int(max_rec * 0.92), mem_size - 8 * (2**30)))
    return max(0, int(max_rec * 0.85))


def configure_metal_wired_limit(limit_bytes: int | None = None, *, force: bool = False) -> int:
    """MLX Metal の wired memory 上限を設定し、有効な上限（bytes）を返す。

    macOS 既定の wired_limit=0 のまま 19+ GiB の Metal バッファを確保すると、macOS VM が非ワイヤ重みを
    大量圧縮・スワップして 10 倍以上の速度低下とメモリ圧迫クラッシュを起こす。
    既に呼出側が非 0 の上限を設定済みなら（`force=False` かつ環境変数未指定時は）上書きしない。
    """
    set_wired = getattr(mx, "set_wired_limit", None)
    if not callable(set_wired) or mx.default_device().type != mx.DeviceType.gpu:
        return 0
    explicit_env = os.environ.get("VTRINO_MLX_WIRED_LIMIT_MB") is not None
    target = recommended_metal_wired_limit() if limit_bytes is None else max(0, int(limit_bytes))
    try:
        prev = int(set_wired(target))
    except (RuntimeError, ValueError, OSError, AttributeError):
        return 0
    if prev > 0 and limit_bytes is None and not force and not explicit_env:
        # 呼出側が先に設定した非 0 上限を尊重する
        with contextlib.suppress(RuntimeError, ValueError, OSError, AttributeError):
            set_wired(prev)
        return prev
    return target


def as_mx(value: Any) -> mx.array:
    """mx 配列はそのまま。torch CPU tensor（loader 出力）と numpy は mx へ写す（bf16 は bit を保つ）。"""
    if isinstance(value, mx.array):
        return value
    if isinstance(value, np.ndarray):
        return mx.array(value)
    if hasattr(value, "numpy") and hasattr(value, "dtype"):
        import torch

        t = value.detach().cpu().contiguous()
        if t.dtype == torch.bfloat16:
            return mx.array(t.view(torch.int16).numpy()).view(BF)
        return mx.array(t.numpy())
    raise TypeError(f"value cannot be mapped to MLX: {type(value).__name__}")


def as_np(value: Any) -> np.ndarray:
    """検査・host 側の計算用の numpy（bf16 は FP32 へ広げる。値は変えない）。"""
    if isinstance(value, mx.array):
        return np.array(value.astype(F32)) if value.dtype == BF else np.array(value)
    if isinstance(value, np.ndarray):
        return value
    if hasattr(value, "numpy"):
        import torch

        t: Any = value.detach().cpu()
        if t.dtype == torch.bfloat16:
            t = t.float()
        out: np.ndarray = t.numpy()
        return out
    raise TypeError(f"value cannot be mapped to numpy: {type(value).__name__}")


def _bf(x: mx.array) -> mx.array:
    """BF16 格納境界（RNE。参照の `bf` と同じ）。"""
    return x.astype(BF)


def _f(x: mx.array) -> mx.array:
    """FP32 へ広げる（値は変えない）。"""
    return x.astype(F32)


def _silu(x: mx.array) -> mx.array:
    """SiLU（FP32 の入力で使う）。torch の silu（x*sigmoid(x)）と同じ式。"""
    return x * mx.sigmoid(x)


def _softplus(x: mx.array) -> mx.array:
    """torch の softplus（beta=1・threshold=20）と同じ式。"""
    return mx.where(x > 20.0, x, mx.log1p(mx.exp(x)))


@mx.compile
def _group_rms_fast_c(x: mx.array, weight: mx.array, group: int, eps: float) -> mx.array:
    """group 単位の Gemma RMSNorm 融合版（`mx.fast.rms_norm` 使用、`_group_rms` と bit 一致）。"""
    n = x.shape[0]
    g = x.astype(F32).reshape(n, -1, group)
    return (mx.fast.rms_norm(g, None, eps).reshape(n, -1) * (1.0 + weight.astype(F32))).astype(BF)


def _group_rms(x: mx.array, weight: mx.array, group: int, eps: float) -> mx.array:
    """group 単位の Gemma RMSNorm（参照 group_rms）。x は BF16 [N, groups*group]。"""
    if (x.dtype == BF and x.ndim == 2 and group >= 64 and group % 4 == 0
            and int(x.shape[1]) % group == 0 and mx.default_device().type == mx.DeviceType.gpu):
        return fk.group_rms_bf16(x, weight, group=group, eps=eps)
    return _group_rms_fast_c(x, weight, group, eps)


@mx.compile
def _gemma_norm_c(x: mx.array, weight: mx.array, eps: float) -> mx.array:
    """Gemma RMSNorm（1+w）融合版（`mx.fast.rms_norm` 使用、参照 gemma_norm と bit 一致）。"""
    return (mx.fast.rms_norm(x.astype(F32), None, eps) * (1.0 + weight.astype(F32))).astype(BF)


def _gemma_norm(x: mx.array, weight: mx.array, eps: float) -> mx.array:
    """Gemma RMSNorm（1+w）。最後の軸で FP32 計算し BF16 へ丸める（参照 gemma_norm）。"""
    return _gemma_norm_c(x, weight, eps)


@mx.compile
def _cnm_predict_c(h: mx.array, norm_w: mx.array, streams: int, hidden: int, eps: float) -> mx.array:
    """次層先読み専用のゼロ FP8 コスト近似入力: `0.72 * mean_stream(group_rms(h, next_mlp_hc.norm))`（値・routing は一切変えない）。"""
    n = h.shape[0]
    g = h.astype(F32).reshape(n, streams, hidden)
    normed = mx.fast.rms_norm(g, None, eps).reshape(n, -1) * (1.0 + norm_w.astype(F32))
    return (mx.mean(normed.reshape(n, streams, hidden), axis=1) * 0.72).astype(BF)


@mx.compile
def _ple_gated_c(key: mx.array, query: mx.array, value: mx.array, norm_conv: mx.array,
                 streams: int, hidden: int, eps: float) -> tuple[mx.array, mx.array]:
    """PLE の key·query ゲート計算＋norm_conv を 1 融合グラフで実行する（`_ple_core` と bit 一致）。"""
    n = key.shape[0]
    key3 = key.astype(F32).reshape(n, streams, hidden)
    query3 = query.astype(F32).reshape(n, streams, hidden)
    gate_raw = (mx.sum(key3 * query3, axis=-1) * (hidden ** -0.5)).astype(BF).astype(F32)
    gate = (mx.sqrt(mx.maximum(mx.abs(gate_raw), 1e-6)) * mx.sign(gate_raw)).astype(BF).astype(F32)
    sg = mx.sigmoid(gate).astype(BF).astype(F32)
    gated = (sg[:, :, None] * value.astype(F32)[:, None, :]).astype(BF).reshape(n, streams * hidden)
    g = gated.astype(F32).reshape(n, streams, hidden)
    normed = (mx.fast.rms_norm(g, None, eps).reshape(n, -1) * (1.0 + norm_conv.astype(F32))).astype(BF)
    return gated, normed


@mx.compile
def _ple_conv_add_c(h: mx.array, gated: mx.array, padded: mx.array, conv_w: mx.array,
                    n: int, ple_conv: int, ngram_size: int) -> mx.array:
    """PLE の dilated conv1d＋SiLU＋残差加算を 1 融合グラフで実行する。"""
    raw = padded[0:n] * conv_w[:, 0]
    for j in range(1, ple_conv):
        raw = raw + padded[j * ngram_size:j * ngram_size + n] * conv_w[:, j]
    conv = raw.astype(BF).astype(F32)
    out = (gated.astype(F32) + conv * mx.sigmoid(conv)).astype(BF)
    return (h.astype(F32) + out.astype(F32)).astype(BF)


@mx.compile
def _gdn_pre_c(
    proj: mx.array,
    conv_ctx: mx.array,
    conv_w: mx.array,
    a_proj_raw: mx.array,
    b_proj_raw: mx.array,
    a_log: mx.array,
    dt_bias: mx.array,
    kh: int,
    kd: int,
    vh: int,
    vd: int,
    eps: float,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    """GDN prefill 用の conv4＋SiLU＋L2 正規化＋head 展開＋g/beta を 1 融合グラフで実行する（bit 一致）。"""
    n = proj.shape[0]
    hist = mx.concatenate([conv_ctx.astype(F32).T, proj.astype(F32)], axis=0)
    raw = (
        hist[0:n] * conv_w[:, 0]
        + hist[1:n + 1] * conv_w[:, 1]
        + hist[2:n + 2] * conv_w[:, 2]
        + hist[3:n + 3] * conv_w[:, 3]
    )
    conv = (raw * mx.sigmoid(raw)).astype(BF)
    new_ctx = hist[-3:].T.astype(BF)
    split = kh * kd
    qf0 = conv[:, :split].reshape(n, kh, kd).astype(F32)
    qv = (qf0 * mx.rsqrt(mx.sum(qf0 * qf0, axis=-1, keepdims=True) + eps)).astype(BF)
    kf0 = conv[:, split:2 * split].reshape(n, kh, kd).astype(F32)
    kv_ = (kf0 * mx.rsqrt(mx.sum(kf0 * kf0, axis=-1, keepdims=True) + eps)).astype(BF)
    vf = conv[:, 2 * split:].reshape(n, vh, vd).astype(F32)
    rep = vh // kh
    if rep > 1:
        qf = mx.broadcast_to(qv[:, :, None, :], (n, kh, rep, kd)).reshape(n, vh, kd).astype(F32) * (kd ** -0.5)
        kf = mx.broadcast_to(kv_[:, :, None, :], (n, kh, rep, kd)).reshape(n, vh, kd).astype(F32)
    else:
        qf = qv.astype(F32) * (kd ** -0.5)
        kf = kv_.astype(F32)
    ap = a_proj_raw.astype(F32) + dt_bias
    sp = mx.where(ap > 20.0, ap, mx.log1p(mx.exp(ap)))
    g = -mx.exp(a_log) * sp
    beta = mx.sigmoid(b_proj_raw.astype(F32))
    return qf, kf, vf, g, beta, new_ctx


@mx.compile
def _gdn_post_c(u_f: mx.array, z_raw: mx.array, norm_w: mx.array, eps: float) -> mx.array:
    """GDN prefill 用の BF16 丸め＋RMSNorm＋sigmoid(z) を 1 融合グラフで実行する（bit 一致）。"""
    n, vh, vd = u_f.shape
    uf = u_f.astype(BF).astype(F32)
    z = z_raw.astype(F32).reshape(n, vh, vd)
    return (mx.fast.rms_norm(uf, None, eps) * norm_w * mx.sigmoid(z)).astype(BF).reshape(n, vh * vd)


@mx.compile
def _combine_large_c(cat: mx.array, inv_idx: mx.array, n_tok: int) -> mx.array:
    """prefill 向け routed 寄与の並べ替え＋top-10 加算＋BF16 丸めを 1 融合グラフで行う（52 MB 中間確保を回避・bit 一致）。"""
    flat = mx.take(cat, inv_idx, axis=0).reshape(n_tok, 10, -1)
    return mx.sum(flat, axis=1).astype(BF)


@mx.compile
def _combine_large_hc_c(
    cat: mx.array, inv_idx: mx.array, shared: mx.array, stream: mx.array, coef: mx.array, n_tok: int
) -> mx.array:
    """prefill 向け routed 集約＋shared 加算＋HC combine を 1 融合グラフで行う（bit 一致）。"""
    flat = mx.take(cat, inv_idx, axis=0).reshape(n_tok, 10, -1)
    routed_bf = mx.sum(flat, axis=1).astype(BF)
    moe = (routed_bf.astype(F32) + shared.astype(F32)).astype(BF)
    c = coef.shape[1]
    out = stream.astype(F32).reshape(n_tok, c, -1) + moe.astype(F32)[:, None, :] * coef.astype(F32)[:, :, None]
    return out.reshape(n_tok, -1).astype(BF)


def _l2_rows(x: mx.array, eps: float) -> mx.array:
    """最後の軸の L2 正規化（FP32 計算、BF16 格納）。"""
    xf = _f(x)
    return _bf(xf * mx.rsqrt(mx.sum(xf * xf, axis=-1, keepdims=True) + eps))


_ROPE_INV_CACHE: dict[tuple[int, float], np.ndarray] = {}
_ROPE_CS_CACHE: dict[tuple[tuple[int, ...], int, float], tuple[mx.array, mx.array]] = {}
_TOK_ALL_CACHE: dict[int, np.ndarray] = {}
_ORIG_IDX_CACHE: dict[int, np.ndarray] = {}
_ROW_IDX_CACHE: dict[int, np.ndarray] = {}
_ARANGE_U32_CACHE: dict[int, np.ndarray] = {}
_ARANGE_PACKED_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _qsa_w_bucket(w: int, max_w: int) -> int:
    """QSA attention の `@mx.compile` 毎ステップ再コンパイルを防ぐため幅 w を段階バケットへ切り上げる。"""
    for cap in (64, 128, 256, 512, 1024, 2048):
        if w <= cap:
            return min(cap, max_w)
    return min(w, max_w)


def _rope_cos_sin(positions: tuple[int, ...], rotary: int, theta: float) -> tuple[mx.array, mx.array]:
    """`(positions, rotary, theta)` の `(cos, sin)` を共有キャッシュから返す（12 QSA 層×3 呼出で再計算ゼロ）。"""
    key = (positions, rotary, theta)
    hit = _ROPE_CS_CACHE.get(key)
    if hit is not None:
        return hit
    inv_np = _ROPE_INV_CACHE.get((rotary, theta))
    if inv_np is None:
        inv_np = np.power(np.float32(theta), -np.arange(0, rotary, 2, dtype=np.float32) / np.float32(rotary)).astype(np.float32)
        _ROPE_INV_CACHE[(rotary, theta)] = inv_np
    pos_np = np.array(positions, dtype=np.float32)
    angles = mx.array(pos_np[:, None] * inv_np[None, :])
    cos, sin = mx.cos(angles)[:, None, :], mx.sin(angles)[:, None, :]
    if len(_ROPE_CS_CACHE) >= 4:
        _ROPE_CS_CACHE.clear()
    _ROPE_CS_CACHE[key] = (cos, sin)
    return cos, sin


@mx.compile
def _neox_rope_apply_c(x: mx.array, cos: mx.array, sin: mx.array, rotary: int) -> mx.array:
    """NeoX partial RoPE の融合版（参照 neox_rope と bit 一致）。"""
    xf = x.astype(F32)
    half = rotary // 2
    first, second = xf[..., :half], xf[..., half:rotary]
    r0 = first * cos - second * sin
    r1 = second * cos + first * sin
    if xf.shape[-1] > rotary:
        return mx.concatenate([r0, r1, xf[..., rotary:]], axis=-1).astype(BF)
    return mx.concatenate([r0, r1], axis=-1).astype(BF)


@mx.compile
def _gemma_norm_neox_rope_c(
    x: mx.array, weight: mx.array, cos: mx.array, sin: mx.array, rotary: int, eps: float
) -> mx.array:
    """Gemma RMSNorm（BF16 境界保持）＋ NeoX partial RoPE を 1 融合グラフで実行する（bit 一致）。"""
    normed = (mx.fast.rms_norm(x.astype(F32), None, eps) * (1.0 + weight.astype(F32))).astype(BF)
    xf = normed.astype(F32)
    half = rotary // 2
    first, second = xf[..., :half], xf[..., half:rotary]
    r0 = first * cos - second * sin
    r1 = second * cos + first * sin
    if xf.shape[-1] > rotary:
        return mx.concatenate([r0, r1, xf[..., rotary:]], axis=-1).astype(BF)
    return mx.concatenate([r0, r1], axis=-1).astype(BF)


def _neox_rope(x: mx.array, positions: tuple[int, ...], rotary: int, theta: float) -> mx.array:
    """x[N,H,D] の先頭 rotary 幅に NeoX partial RoPE を掛け BF16 へ丸める（参照 neox_rope）。"""
    cos, sin = _rope_cos_sin(positions, rotary, theta)
    return _neox_rope_apply_c(x, cos, sin, rotary)


def _gemma_norm_neox_rope(x: mx.array, weight: mx.array, positions: tuple[int, ...], rotary: int, theta: float, eps: float) -> mx.array:
    """`_neox_rope(_gemma_norm(x, weight, eps), positions, rotary, theta)` の融合版（bit 一致）。"""
    cos, sin = _rope_cos_sin(positions, rotary, theta)
    return _gemma_norm_neox_rope_c(x, weight, cos, sin, rotary, eps)


@mx.compile
def _qsa_pack_selection_c(
    sel_mx: mx.array,
    c4: mx.array,
    avail4: mx.array,
    total_mx: mx.array,
    budget: int,
    width_tok: int,
) -> mx.array:
    """QSA indexer の packed int32[N, width] 組立を 1 融合グラフで実行する（bit 一致）。"""
    n = sel_mx.shape[0]
    tok = (sel_mx.astype(I32)[:, :, None] * 4 + mx.arange(4, dtype=I32)).reshape(n, budget * 4)
    if width_tok > budget * 4:
        tok = mx.concatenate([tok, mx.zeros((n, width_tok - budget * 4), dtype=I32)], axis=1)
    k_col = mx.arange(width_tok, dtype=I32)[None, :]
    val = mx.where(k_col < c4, tok, avail4 + (k_col - c4))
    body = mx.where(k_col < total_mx, val, mx.array(-1, dtype=I32))
    return mx.concatenate([body, total_mx], axis=1)


def _pack_blob_meta(offs_slice: list[int], base_off: int, tok_slice: np.ndarray, rw_slice: np.ndarray) -> tuple[mx.array, mx.array]:
    """`expert_ffn_weighted_blob_batch` 用の結合 meta バッファ（`[data_off, offs..., data...]`）を numpy で一括構築する。"""
    k_exp = len(offs_slice) - 1
    m_len = int(tok_slice.size)
    data_off = k_exp + 2
    meta_gu = np.empty(data_off + m_len, dtype=np.uint32)
    meta_gu[0] = data_off
    if base_off == 0:
        meta_gu[1:data_off] = offs_slice
    else:
        meta_gu[1:data_off] = np.asarray(offs_slice, dtype=np.uint32) - np.uint32(base_off)
    meta_gu[data_off:] = tok_slice
    meta_dn = meta_gu.copy()
    meta_dn[data_off:] = np.ascontiguousarray(rw_slice, dtype=np.float32).view(np.uint32)
    return mx.array(meta_gu), mx.array(meta_dn)


def _pack_blob_gemm_meta(offs_list: list[int], tok_slice: np.ndarray, rw_slice: np.ndarray) -> tuple[mx.array, mx.array, int]:
    """`expert_ffn_weighted_blob_gemm_batch` 用の結合 meta（`[tile_off, data_off, offs..., tile_map..., data...]`）を構築する。"""
    k_exp = len(offs_list) - 1
    tiles: list[int] = []
    for e in range(k_exp):
        m_e = offs_list[e + 1] - offs_list[e]
        nt = (m_e + 31) // 32
        base = e << 16
        for tm in range(nt):
            tiles.append(base | tm)
    n_tiles = len(tiles)
    m_len = int(tok_slice.size)
    tile_off = k_exp + 3
    data_off = tile_off + n_tiles
    meta_gu = np.empty(data_off + m_len, dtype=np.uint32)
    meta_gu[0] = tile_off
    meta_gu[1] = data_off
    meta_gu[2:tile_off] = offs_list
    meta_gu[tile_off:data_off] = tiles
    meta_gu[data_off:] = tok_slice
    meta_dn = meta_gu.copy()
    meta_dn[data_off:] = np.ascontiguousarray(rw_slice, dtype=np.float32).view(np.uint32)
    return mx.array(meta_gu), mx.array(meta_dn), n_tiles


def _pack_arena_var_meta(
    offs_slice: list[int],
    base_off: int,
    arena_idxs: list[int],
    tok_slice: np.ndarray,
    rw_slice: np.ndarray,
) -> tuple[mx.array, mx.array]:
    """`expert_ffn_weighted_arena_var_batch` 用 meta（`[arena_off, data_off, offs..., arena_idxs..., data...]`）。"""
    k_exp = len(offs_slice) - 1
    m_len = int(tok_slice.size)
    arena_off = k_exp + 3
    data_off = arena_off + k_exp
    meta_gu = np.empty(data_off + m_len, dtype=np.uint32)
    meta_gu[0] = arena_off
    meta_gu[1] = data_off
    if base_off == 0:
        meta_gu[2:arena_off] = offs_slice
    else:
        meta_gu[2:arena_off] = np.asarray(offs_slice, dtype=np.uint32) - np.uint32(base_off)
    meta_gu[arena_off:data_off] = arena_idxs
    meta_gu[data_off:] = tok_slice
    meta_dn = meta_gu.copy()
    meta_dn[data_off:] = np.ascontiguousarray(rw_slice, dtype=np.float32).view(np.uint32)
    return mx.array(meta_gu), mx.array(meta_dn)


def _pack_arena_gemm_meta(
    offs_list: list[int],
    arena_idxs: list[int],
    tok_slice: np.ndarray,
    rw_slice: np.ndarray,
) -> tuple[mx.array, mx.array, int]:
    """`expert_ffn_weighted_arena_gemm_batch` 用 meta（`[tile_off, data_off, arena_off, offs..., arena_idxs..., tiles..., data...]`）。"""
    k_exp = len(offs_list) - 1
    tiles: list[int] = []
    for e in range(k_exp):
        m_e = offs_list[e + 1] - offs_list[e]
        nt = (m_e + 31) // 32
        base = e << 16
        for tm in range(nt):
            tiles.append(base | tm)
    n_tiles = len(tiles)
    m_len = int(tok_slice.size)
    arena_off = k_exp + 4
    tile_off = arena_off + k_exp
    data_off = tile_off + n_tiles
    meta_gu = np.empty(data_off + m_len, dtype=np.uint32)
    meta_gu[0] = tile_off
    meta_gu[1] = data_off
    meta_gu[2] = arena_off
    meta_gu[3:arena_off] = offs_list
    meta_gu[arena_off:tile_off] = arena_idxs
    meta_gu[tile_off:data_off] = tiles
    meta_gu[data_off:] = tok_slice
    meta_dn = meta_gu.copy()
    meta_dn[data_off:] = np.ascontiguousarray(rw_slice, dtype=np.float32).view(np.uint32)
    return mx.array(meta_gu), mx.array(meta_dn), n_tiles


def _desc_key(values: mx.array) -> mx.array:
    """値の降順・同点は添字の昇順になる int64 の鍵（末尾軸）。-0.0 は +0.0 と同じ扱い（参照の比較と一致）。

    FP32 の bit を単調な uint32 に写し、降順にして添字（<1024）を下位に詰める。argsort の安定性に依存しない。
    """
    v = _f(values) + 0.0
    bits = v.view(mx.uint32)
    neg = (bits >> 31) != 0
    asc = mx.where(neg, mx.array(0xFFFFFFFF, dtype=mx.uint32) - bits, bits | mx.array(0x80000000, dtype=mx.uint32))
    desc = mx.array(0xFFFFFFFF, dtype=mx.uint32) - asc
    idx = mx.arange(values.shape[-1], dtype=I64)
    return desc.astype(I64) * 1024 + idx


def _asc_u32(values: mx.array) -> mx.array:
    """FP32 の値を単調な uint32 に写す（昇順）。-0.0 は +0.0 と同じ扱い。`_desc_key` と同じ写像。"""
    v = _f(values) + 0.0
    bits = v.view(mx.uint32)
    neg = (bits >> 31) != 0
    return mx.where(neg, mx.array(0xFFFFFFFF, dtype=U32) - bits, bits | mx.array(0x80000000, dtype=U32))


_GDN_MASK_CACHE: dict[int, tuple[mx.array, mx.array]] = {}


def _gdn_tril_masks(chunk: int) -> tuple[mx.array, mx.array]:
    hit = _GDN_MASK_CACHE.get(chunk)
    if hit is not None:
        return hit
    incl = mx.array(np.tril(np.ones((chunk, chunk), dtype=np.float32)))
    strict = mx.array(np.tril(np.ones((chunk, chunk), dtype=np.float32), k=-1))
    _GDN_MASK_CACHE[chunk] = (incl, strict)
    return incl, strict


def _gdn_scan(qf: mx.array, kf: mx.array, vf: mx.array, g: mx.array, beta: mx.array, s0: mx.array,
              chunk: int) -> tuple[mx.array, mx.array]:
    """gated delta rule の再帰を chunk 単位で計算する（FP32）。

    参照（1 トークンずつ）と同じ式の再配列:
      S_t = e^{g_t} S_{t-1} + k_t ⊗ δ_t,  δ_t = β_t (v_t − e^{g_t} k_t^T S_{t-1} の展開)
    chunk 内では δ = (I+L)^{-1} (β⊙V − β⊙γ⊙K S_0)（L は strictly lower の Gram 行列、γ は chunk 内の累積減衰）。
    (I+L)^{-1} は冪零 L の有限和（chunk=2^p なら (I−L)(I+L²)(I+L⁴)…）で求め、chunk 間だけ逐次にする。
    入力 qf/kf は [n, vh, kd]（scale 済み・head 展開済み）、vf は [n, vh, vd]、g/beta は [n, vh]、s0 は [vh, kd, vd]。
    戻り値は (out [n, vh, vd], S_end [vh, kd, vd])。
    """
    if chunk < 1 or chunk & (chunk - 1):
        raise ValueError("GDN chunk must be a power of two")
    n, vh = qf.shape[0], qf.shape[1]
    vd = vf.shape[-1]
    nc = -(-n // chunk)
    pad = nc * chunk - n

    def _pad(x: mx.array) -> mx.array:
        if pad == 0:
            return x
        return mx.concatenate([x, mx.zeros((pad,) + tuple(x.shape[1:]), dtype=x.dtype)], axis=0)

    def _chunks(x: mx.array) -> mx.array:
        """[n, vh, …] → [nc, vh, C, …]（padding は末尾。g=0・β=0・q/k/v=0 なので S には効かない）。"""
        x = _pad(x).reshape(nc, chunk, vh, *x.shape[2:])
        return mx.swapaxes(x, 1, 2)

    qc, kc, vc = _chunks(qf), _chunks(kf), _chunks(vf)
    gc = _chunks(g)
    bc = _chunks(beta)
    cum = mx.cumsum(gc, axis=-1)  # log γ（chunk 内の累積）
    gam = mx.exp(cum)
    diff = cum[..., :, None] - cum[..., None, :]  # [nc, vh, C(t), C(s)] = log(γ_t/γ_s)
    incl, strict = _gdn_tril_masks(chunk)
    dec = mx.exp(mx.where(incl > 0, diff, mx.array(-1e30, dtype=F32)))  # s ≤ t の γ_t/γ_s（上三角は 0）
    kk = mx.matmul(kc, mx.swapaxes(kc, -1, -2))
    qk = mx.matmul(qc, mx.swapaxes(kc, -1, -2))
    lmat = (bc[..., :, None] * dec * kk) * strict  # L[t,s] = β_t γ_t/γ_s (k_t·k_s), s < t
    # 前進代入 Metal カーネルで (I+L)^{-1} を厳密計算する（Neumann 倍増 (I-L)(I+L^2)... は C=32 で L^16 が桁落ち・発散し NaN を起こす）
    tinv = gk.gdn_solve_tril(lmat)
    mmat = (dec * qk) * incl  # out 用: (γ_t/γ_s)(q_t·k_s), s ≤ t
    a_term = mx.matmul(tinv, bc[..., None] * vc)  # 状態に依らない部分
    b_term = mx.matmul(tinv, (bc * gam)[..., None] * kc)  # δ = a_term − b_term S_c
    gam_last = gam[..., -1]
    w = mx.exp(cum[..., -1:] - cum)  # γ_C/γ_s
    kw = kc * w[..., None]  # [nc, vh, C, kd]
    if gk.supported_prefill_recurrence(chunk, int(qf.shape[-1]), int(vd), nc):
        out_pad, s_end = gk.gdn_prefill_recurrence(s0, a_term, b_term, qc, kw, mmat, gam, gam_last)
        out = out_pad[:n]
        if out.shape != (n, vh, vd):
            raise ValueError("GDN scan output shape mismatch")
        return out, s_end
    kw_t = mx.swapaxes(kw, -1, -2)  # [nc, vh, kd, C]
    s = s0
    outs: list[mx.array] = []
    for c in range(nc):
        sc = s
        delta = a_term[c] - mx.matmul(b_term[c], sc)
        qs = mx.matmul(qc[c], sc)
        outs.append(gam[c][..., None] * qs + mx.matmul(mmat[c], delta))
        s = gam_last[c][:, None, None] * sc + mx.matmul(kw_t[c], delta)
    out = mx.stack(outs)  # [nc, vh, C, vd]
    out = mx.swapaxes(out, 1, 2).reshape(nc * chunk, vh, vd)[:n]
    if out.shape != (n, vh, vd):
        raise ValueError("GDN scan output shape mismatch")
    return out, s


def _gdn_chunk_for(n: int) -> int:
    """GDN の再帰の chunk の幅。decode・検証 block の少ない行では小さい chunk にする（E-H18 B、値は不変）。

    padding の行（g=0・β=0）を減らすだけで、M2 で 1 層 1.70→0.97ms（n≤2）・1.27ms（n≤15）。chunk 32 との bit 一致は
    実寸（48 head・128×128）で n=1〜15 を確かめた（MLX 0.32.4。n=16 で chunk 16 は一致しないので 15 まで）。
    `tests/test_eh18_mlx_host.py` が同じ一致を検査する。GDN_CHUNK を小さくした検査（境界の跨ぎ）ではそちらを優先する。
    """
    if n <= 2:
        return min(GDN_CHUNK, 2)
    if n <= 15:
        return min(GDN_CHUNK, 16)
    return GDN_CHUNK


@mx.compile
def _hc_combine_c(s: mx.array, y: mx.array, coef: mx.array) -> mx.array:
    """HC combine の融合版（`hc_combine` と bit 一致）。"""
    n, c = coef.shape
    out = s.astype(F32).reshape(n, c, -1) + y.astype(F32)[:, None, :] * coef.astype(F32)[:, :, None]
    return out.reshape(n, -1).astype(BF)


@mx.compile
def _hc_mix_post_c(mix_pre_3d: mx.array, normed_3d: mx.array) -> mx.array:
    """HC mix の sigmoid → stream 平均の融合版（bit 一致）。"""
    mix = mx.sigmoid(mix_pre_3d.astype(F32)).astype(BF)
    return mx.mean(mix.astype(F32) * normed_3d.astype(F32), axis=1).astype(BF)


@mx.compile
def _hc_down_silu_c(z_f32: mx.array, streams: mx.array) -> mx.array:
    """HC の down 出力 / streams → BF16 → SiLU → BF16 の融合版（bit 一致）。"""
    z = (z_f32 / streams).astype(BF).astype(F32)
    return (z / (1.0 + mx.exp(-z))).astype(BF)


@mx.compile
def _hc_inject_c(normed: mx.array, inject_bf: mx.array, streams: mx.array) -> mx.array:
    """HC の injection 計算（matmul / streams → BF16 → 2*sigmoid → BF16）の融合版（bit 一致）。"""
    logits = (mx.matmul(normed.astype(F32), inject_bf.astype(F32).T) / streams).astype(BF).astype(F32)
    return (2.0 * mx.sigmoid(logits)).astype(BF)


@mx.compile
def _hc_inject_bf16_c(normed: mx.array, inject_bf: mx.array, streams: mx.array) -> mx.array:
    """2 の冪 stream の prefill 向け HC injection（BF16 GEMM → FP32 / streams → BF16 → 2*sigmoid、bit 完全一致）。"""
    logits = (mx.matmul(normed, inject_bf.T).astype(F32) / streams).astype(BF).astype(F32)
    return (2.0 * mx.sigmoid(logits)).astype(BF)


@mx.compile
def _shared_swiglu_c(gate: mx.array, up: mx.array) -> mx.array:
    """shared expert の SwiGLU 融合版（bit 一致）。"""
    gf = gate.astype(F32)
    s = (gf / (1.0 + mx.exp(-gf))).astype(BF)
    return (s.astype(F32) * up.astype(F32)).astype(BF)


@mx.compile
def _kv_encode_c(kt: mx.array, vt: mx.array, k_scale: mx.array) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """KV 格納の K(E4M3)・V(NVFP4) 量子化融合版（参照 kv_append と bit 一致）。"""
    k_code = q.e4m3_encode(kt.astype(F32) / k_scale)
    vf = vt.astype(F32)
    amax = mx.max(mx.abs(vf), axis=-1, keepdims=True)
    global_ = mx.where(amax > 0, amax / q.NVFP4_GLOBAL_DIVISOR, mx.ones_like(amax))
    v_data, v_block = q.nvfp4_encode_trusted(vf, global_)
    return k_code, v_data, v_block, global_.astype(F32)


@mx.compile
def _shared_scale_c(down: mx.array, scalar_gate: mx.array) -> mx.array:
    """shared expert の scalar sigmoid gate 乗算の融合版（bit 一致）。"""
    return (down.astype(F32) * mx.sigmoid(scalar_gate.astype(F32))).astype(BF)


@mx.compile
def _qsa_tile_attn_deq_c(
    qtile: mx.array,
    gtile: mx.array,
    k_g: mx.array,
    v_g: mx.array,
    valid_mx: mx.array,
    inv_sqrt_d: mx.array,
) -> mx.array:
    """prefill 向け事前復元済み BF16 KV からの QSA attention 1 tile 融合版（`_qsa_tile_attn_c` と bit 完全一致）。"""
    t_len, kvh, grp, d = qtile.shape
    k_t = mx.transpose(k_g.astype(F32), (0, 2, 3, 1))
    logits = mx.matmul(qtile.astype(F32), k_t) * inv_sqrt_d
    logits = mx.where(valid_mx[:, None, None, :], logits, mx.array(-np.inf, dtype=F32))
    prob = mx.softmax(logits, axis=-1, precise=True).astype(BF).astype(F32)
    u = mx.matmul(prob, mx.transpose(v_g.astype(F32), (0, 2, 1, 3)))
    gated = (u.astype(BF).reshape(t_len, kvh * grp, d).astype(F32) * mx.sigmoid(gtile.astype(F32))).astype(BF)
    return gated.reshape(t_len, kvh * grp * d)


@mx.compile
def _qsa_tile_attn_c(
    qtile: mx.array,
    gtile: mx.array,
    k_raw: mx.array,
    v_raw: mx.array,
    vs_raw: mx.array,
    vg_raw: mx.array,
    valid_mx: mx.array,
    scale_arr: mx.array,
    inv_sqrt_d: mx.array,
) -> mx.array:
    """QSA attention 1 tile の KV 復元＋softmax＋V 集約＋sigmoid gate の融合版（`qsa_attention` と bit 一致）。

    `mx.take(k_buf/v_buf, idx_mx)` を外へ出して `kv_len` 依存を断ち、バケット化した幅 `w` だけで
    コンパイルをキャッシュすることで decode 毎ステップの `@mx.compile` 再トレースを排除する。
    """
    t_len, kvh, grp, d = qtile.shape
    k = (mx.from_fp8(k_raw, dtype=F32) * scale_arr).astype(BF).astype(F32)
    v = q.nvfp4_decode_trusted(v_raw, vs_raw, vg_raw).astype(F32)
    k_t = mx.transpose(k, (0, 2, 3, 1))
    logits = mx.matmul(qtile.astype(F32), k_t) * inv_sqrt_d
    logits = mx.where(valid_mx[:, None, None, :], logits, mx.array(-np.inf, dtype=F32))
    prob = mx.softmax(logits, axis=-1, precise=True).astype(BF).astype(F32)
    u = mx.matmul(prob, mx.transpose(v, (0, 2, 1, 3)))
    gated = (u.astype(BF).reshape(t_len, kvh * grp, d).astype(F32) * mx.sigmoid(gtile.astype(F32))).astype(BF)
    return gated.reshape(t_len, kvh * grp * d)


class MLXBackend:
    """Metal 上の MLX 計算。Backend protocol の全操作を実装する（正しさの版）。"""

    conversation_supported = True  # 段c: 長期会話印（boundary は小状態＋長さ、terminal は live 照合）を宣言する

    def __init__(self, *, dynamic_block: int = 32, fp8_kernel: bool = True, gdn_kernel: bool = False,
                 routed_kernel: bool = False) -> None:
        """Metal GPU で動くことを確かめる（CPU へ黙って落ちない）。差し込み口は空（全て参照の式）。

        dynamic_block（E-H18、既定 32＝従来）: 動的 cache の置き場の 1 block の slot 数。1 にすると expert の読込みの書込みが
        約 6 倍速い（M2・実寸の合成重みで 1 個 3.9→0.73ms）が、1 回の gather_qmm に入る expert の数が変わり、MLX が選ぶ kernel が
        変わるため、多くの行が同じ expert を使う prefill の数値が変わりうる（decode の 1〜8 token は bit 一致を確認）。実験用（既定 off）。
        fp8_kernel（E-H18 B 段 3、既定 on＝ユーザー決定 2026-12-03、ずれは許容範囲）: 検査済みの dense FP8 の線形のうち 1〜8 行（decode・検証 block）を、FP8 を直接読む
        Metal kernel（`fp8_kernel.py`）で計算する。M2・実寸で 8192×2560 が 7.0→0.85ms だが、FP32 の加算の順が matmul と違い、
        出力が要素の 0.01〜0.12% で BF16 の 1 ulp ほど変わる（値が変わる）。prefill（9 行以上）は従来の経路。
        """
        _metal_or_block()
        self.wired_limit_bytes: int = configure_metal_wired_limit()
        if type(dynamic_block) is not int or dynamic_block < 1:
            raise BlockError("BLOCK MLX dynamic_block must be a positive int")
        self.dynamic_block = dynamic_block
        if type(fp8_kernel) is not bool:
            raise BlockError("BLOCK MLX fp8_kernel must be a bool")
        self.fp8_kernel = fp8_kernel
        if type(gdn_kernel) is not bool:
            raise BlockError("BLOCK MLX gdn_kernel must be a bool")
        # E-H18 B 段 4（実験、既定 off）: GDN の decode・検証 block（1〜15 行）を 1 kernel で（`gdn_kernel.py`。値は bit 一致しない）
        self.gdn_kernel = gdn_kernel
        if type(routed_kernel) is not bool:
            raise BlockError("BLOCK MLX routed_kernel must be a bool")
        # NVFP4 routed MoE（block=1・1〜8 行）を融合 Metal カーネル（gate+up+SiLU / down）で実行する
        self.routed_kernel = routed_kernel
        self.route_counts: dict[str, int] = {"mlx": 0}
        self.hooks = KernelHooks(known=KNOWN_MLX_HOOKS)
        # 名前 → (codes, scale, codes_u32) の同一 object で「厳密 BF16 に復元できる」と確かめた記録（同じ配列では再検査しない）。
        self._exact_fp8: dict[str, tuple[mx.array, mx.array, mx.array | None]] = {}
        # 名前 → (w_u8, scale_u8, global_f32, w_u32, global_1d) の検査済み NVFP4 dense 重み記録。
        self._exact_nvfp4: dict[str, tuple[mx.array, mx.array, mx.array, mx.array, mx.array]] = {}
        # spec_state_capture 用: 直近の qsa_index が処理した未圧縮 key 射影（qsa_truncate での tail 復元用、st.data には置かない）
        self._idx_recent: dict[tuple[int, int], tuple[mx.array, tuple[int, ...]]] = {}
        # qsa_index が返した selection の控え（同じ層・位置の qsa_attention で GPU→CPU 同期を省く）
        self._qsa_issued: dict[int, tuple[mx.array, tuple[int, ...], np.ndarray]] = {}
        # HC streams スカラー配列のキャッシュ（毎回の mx.array 確保を省く）
        self._streams_f_cache: dict[int, mx.array] = {}
        # PLE table.global スカラー（GPU→CPU 同期を省くキャッシュ）と背景 N-gram 先読み
        self._ple_global_cache: dict[str, tuple[Any, float]] = {}
        self._ple_prefetch: dict[tuple[int, tuple[int, ...]], tuple[list[Future[np.ndarray]], int, int, Any]] = {}
        self.ple_prefetch_submitted: int = 0
        self.ple_prefetch_hits: int = 0
        # router logits の 1 回評価キャッシュ（route_block_layer と遅延 observe で共有し重複 GPU 同期を省く）
        self._obs_logits_np: dict[int, tuple[mx.array, np.ndarray]] = {}
        self._obs_top10: dict[int, tuple[mx.array, np.ndarray, np.ndarray, int]] = {}
        # GDN の小さな定数重み（A_log / dt_bias / norm.weight）の FP32 キャッシュ（毎ステップ 108 回の astype を排除）
        self._f32_weight_cache: dict[str, tuple[mx.array, mx.array]] = {}
        # 小さな BF16 ペア重み（GDN in_proj_a + in_proj_b）の結合キャッシュ（毎ステップ 36 launch 削減）
        self._bf16_pair_cache: dict[tuple[str, str], tuple[mx.array, mx.array, mx.array, int]] = {}
        # prefill 中に更新された状態テンソル（GDN S/ctx・QSA idx・PLE conv）を同層の eval_router_logits と一括確定し、
        # 未評価グラフが 48 層分の中間テンソル（~6.5 GiB）を保持し続けるのを防ぐ。
        self._pending_state_eval: list[mx.array] = []
        self.prefill_observe_gpu: bool = True

    # --- 能力・配置 ---------------------------------------------------------------------

    def capabilities(self) -> Capabilities:
        """Metal の MLX であることを申告する。性能・実機資格ではない。"""
        return Capabilities("mlx-metal", ("bf16", "fp8-block128", "nvfp4-group16", "kv-k-fp8-v-nvfp4"),
                            "A16-fp32-accumulate-rne-bf16", 262144)

    def place_weights(self, weights: Mapping[str, Any], *, release_source: bool = False) -> tuple[dict[str, Any], list[str]]:
        """non-routed を MLX 配列へ写す。host 常駐の表（HOST_RESIDENT_SUFFIXES）は元の表のまま残し、行だけ引く。

        release_source=True（起動経路）では、変換済みテンソルを元の dict から順次取り除き評価することで、
        torch CPU 重み（~5.2 GiB）と MLX 重み（~5.2 GiB）の同時二重保持による起動時スパイクを防ぐ。
        戻り値は（置いた後の重み, host に残した名前）。
        """
        placed: dict[str, Any] = {}
        kept: list[str] = []
        mutable = weights if release_source and isinstance(weights, dict) else None
        for name in list(weights.keys()):
            value = mutable.pop(name) if mutable is not None else weights[name]
            if name.endswith(HOST_RESIDENT_SUFFIXES):
                placed[name] = value
                kept.append(name)
            else:
                arr = as_mx(value)
                mx.eval(arr)
                placed[name] = arr
            del value
        if mx.default_device().type == mx.DeviceType.gpu:
            # 起動時に全 FP8 行列の非 NaN・BF16 厳密表現可能性と uint32 ビューを 1 回の mx.eval で一括検証・登録する
            # （不合格の行列は未登録のまま残し、初回 linear/_dense_bf16 呼出時に従来通りの ValueError を送出する）。
            verify_items: list[tuple[str, mx.array, mx.array, mx.array, mx.array]] = []
            nv4_verify_items: list[tuple[str, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]] = []
            for name, arr in placed.items():
                if name.endswith((".scale", ".global")) or not isinstance(arr, mx.array) or arr.dtype != U8 or arr.ndim != 2:
                    continue
                sc = placed.get(name + ".scale")
                g_arr = placed.get(name + ".global")
                if (isinstance(sc, mx.array) and sc.dtype == U8 and sc.ndim == 2
                        and isinstance(g_arr, mx.array) and g_arr.dtype == F32 and g_arr.size == 1):
                    o_nv, k_half = int(arr.shape[0]), int(arr.shape[1])
                    k_nv = k_half * 2
                    if o_nv > 0 and k_nv > 0 and k_nv % 16 == 0 and tuple(sc.shape) == (o_nv, k_nv // 16):
                        wu32 = mx.contiguous(arr).view(mx.uint32)
                        g1 = mx.contiguous(g_arr).reshape(1)
                        nflag = nkd.nvfp4_verify_scales(sc, g1)
                        nv4_verify_items.append((name, arr, sc, g_arr, wu32, g1, nflag))
                    continue
                o_dim, k_dim = int(arr.shape[0]), int(arr.shape[1])
                if o_dim <= 0 or k_dim <= 0 or k_dim % 4 != 0:
                    continue
                if (not isinstance(sc, mx.array) or sc.dtype != BF or sc.ndim != 2
                        or tuple(sc.shape) != (-(-o_dim // q.BLOCK_FP8), -(-k_dim // q.BLOCK_FP8))):
                    continue
                cu32 = mx.contiguous(arr).view(mx.uint32)
                flag = fk.fp8_verify_exact_bf16(cu32, sc, o=o_dim, k=k_dim)
                verify_items.append((name, arr, sc, cu32, flag))
            eval_all: list[mx.array] = []
            for it in verify_items:
                eval_all.extend((it[3], it[4]))
            for nit in nv4_verify_items:
                eval_all.extend((nit[4], nit[5], nit[6]))
            if eval_all:
                mx.eval(*eval_all)
                for name, arr, sc, cu32, flag in verify_items:
                    if flag.item() == 0:
                        self._exact_fp8[name] = (arr, sc, cu32)
                for name, arr, sc, g_arr, wu32, g1, nflag in nv4_verify_items:
                    if nflag.item() == 0:
                        self._exact_nvfp4[name] = (arr, sc, g_arr, wu32, g1)
        if release_source:
            mx.clear_cache()
        return placed, kept

    def make_resident_pool(self, store: SharedStore, get_expert: Callable[[int, int], Mapping[str, Any]]) -> MLXResidentPool:
        """routed pool の常駐置き場を MLX 上に作る（loader の factory）。RAM の numpy 置き場は作らない（二重持ちを作らない）。"""
        return MLXResidentPool(store, get_expert)

    def make_dynamic_store(self, store: SharedStore, get_expert: Callable[[int, int], Mapping[str, Any]],
                           expert_bytes: int = 0) -> Any:
        """動的 cache の置き場を MLX 上に作る（loader の dynamic_factory）。LRU は DynamicResident が持つ（正本）。

        expert_bytes は 1 expert の bytes（loader が全 expert の同一寸法を検査して渡す）。読込みの計上に使う（A11）。
        """
        from vtrino_engine.backends.mlx.dynamic_store import MLXDynamicStore

        return MLXDynamicStore(capacity=store.slots, layers=store.layers, experts=store.experts, get_expert=get_expert,
                               reserve_slots=store.reserve, expert_bytes=expert_bytes, block=self.dynamic_block)

    def materialize(self, data: bytes, dtype: str, shape: tuple[int, ...]) -> mx.array:
        """検査済み範囲の生 bytes を元 dtype/shape の MLX 配列にする（byte 数の不一致は拒否）。"""
        if dtype not in _MATERIALIZE or any(type(d) is not int or d < 1 for d in shape):
            raise ValueError("unsupported materialize dtype/shape")
        np_dtype, _ = _MATERIALIZE[dtype]
        count = math.prod(shape)
        if len(data) != count * np.dtype(np_dtype).itemsize:
            raise ValueError("materialize byte count does not match shape")
        arr = np.frombuffer(bytes(data), dtype=np_dtype).reshape(shape).copy()
        return mx.array(arr).view(BF) if dtype == "BF16" else mx.array(arr)

    def describe(self, value: TensorHandle) -> tuple[str, tuple[int, ...]]:
        """dtype 名と shape だけを返す（metadata 操作）。"""
        arr = as_mx(value)
        name = str(arr.dtype).removeprefix("mlx.core.")
        if name not in _DTYPE_NAMES:
            raise ValueError("unsupported dtype")
        return _DTYPE_NAMES[name], tuple(arr.shape)

    def host_rows(self, table: TensorHandle, ids: np.ndarray, name: str) -> mx.array:
        """表から必要な行だけ引き、MLX へ送る。mx 配列は take、host（numpy・torch の memmap）は行だけ読む。"""
        if ids.ndim != 1 or ids.size == 0:
            raise ValueError(f"{name}: row ID must be a non-empty 1-D array")
        if isinstance(table, mx.array):
            if table.ndim != 2 or (ids.min() < 0) or (ids.max() >= table.shape[0]):
                raise ValueError(f"{name}: row ID out of range")
            return mx.take(table, mx.array(ids.astype(np.int64)), axis=0)
        view = as_np(table) if not _is_torch_bf16(table) else None
        if view is None:
            import torch

            raw: np.ndarray = table.detach().cpu().view(torch.int16).numpy()  # type: ignore[attr-defined]  # bf16 の bit をそのまま読む（memmap は行だけ page-in）
            if raw.ndim != 2 or ids.min() < 0 or ids.max() >= raw.shape[0]:
                raise ValueError(f"{name}: row ID out of range")
            return mx.array(np.ascontiguousarray(raw[ids])).view(BF)
        if view.ndim != 2 or ids.min() < 0 or ids.max() >= view.shape[0]:
            raise ValueError(f"{name}: row ID out of range")
        return mx.array(np.ascontiguousarray(view[ids]))

    # --- 線形・埋込み ------------------------------------------------------------------

    def embedding(self, tokens: tuple[int, ...], weight: TensorHandle) -> mx.array:
        """token ID[N] と BF16[V,H] → BF16[N,H]。範囲外 ID は拒否（host の表から行だけ引く）。"""
        if not tokens or any(type(t) is not int for t in tokens):
            raise ValueError("invalid embedding token")
        shape: tuple[int, ...] = tuple(weight.shape)  # type: ignore[attr-defined]  # torch と MLX の双方が shape を持つ（コピーしない）
        if len(shape) != 2 or any(not 0 <= t < shape[0] for t in tokens):
            raise ValueError("embedding token out of range")
        return self.host_rows(weight, np.array(tokens, dtype=np.int64), "embedding")

    def dense_matrix_bf16(self, weights: Mapping[str, TensorHandle], name: str) -> mx.array:
        """行列として読む重みの厳密 BF16（drafter の embed・lm_head が使う）。`_dense_bf16` の公開名。"""
        return self._dense_bf16(weights, name)

    def _cache_exact_fp8(self, name: str, w: mx.array, scale: mx.array) -> mx.array | None:
        """検査済み FP8 重みと事前 view 済み uint32（`fp8_kernel` 用・ゼロコピー view）を記録する。"""
        cu32: mx.array | None = None
        if w.ndim == 2 and int(w.shape[1]) % 4 == 0:
            cu32 = mx.contiguous(w).view(mx.uint32)
            mx.eval(cu32)
        self._exact_fp8[name] = (w, scale, cu32)
        return cu32

    def _cache_exact_nvfp4(
        self,
        name: str,
        w: mx.array,
        scale: mx.array,
        global_: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
        """Validate and cache a dense NVFP4 weight triplet `(w_u8, scale_u8, global_f32, w_u32, global_1d)`."""
        if w.ndim != 2 or scale.dtype != U8 or scale.ndim != 2 or global_.dtype != F32 or global_.size != 1:
            raise ValueError(f"{name}: invalid NVFP4 dense weight/scale/global")
        o_dim, k_half = int(w.shape[0]), int(w.shape[1])
        k_dim = k_half * 2
        if o_dim <= 0 or k_dim <= 0 or k_dim % 16 != 0 or tuple(scale.shape) != (o_dim, k_dim // 16):
            raise ValueError(f"{name}: invalid NVFP4 dense weight shape")
        wu32 = mx.contiguous(w).view(mx.uint32)
        g1 = mx.contiguous(global_).reshape(1)
        if mx.default_device().type == mx.DeviceType.gpu:
            flag = nkd.nvfp4_verify_scales(scale, g1)
            mx.eval(wu32, g1, flag)
            if flag.item() != 0:
                raise ValueError(f"{name}: NVFP4 block scale NaN or non-positive/non-finite global scale")
        else:
            q.e4m3_decode(scale)
            gv = float(np.asarray(g1).reshape(()).item())
            if not math.isfinite(gv) or gv <= 0.0:
                raise ValueError(f"{name}: non-finite or non-positive NVFP4 global scale")
            mx.eval(wu32, g1)
        entry = (w, scale, global_, wu32, g1)
        self._exact_nvfp4[name] = entry
        return entry

    def _verified_nvfp4(
        self,
        weights: Mapping[str, TensorHandle],
        name: str,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array] | None:
        """Return cached verified NVFP4 dense entry `(w, scale, global, w_u32, g1)` if exact objects match."""
        exact = self._exact_nvfp4.get(name)
        if exact is None:
            return None
        if (weights.get(name) is not exact[0]
                or weights.get(name + ".scale") is not exact[1]
                or weights.get(name + ".global") is not exact[2]):
            return None
        return exact

    def _dense_bf16(self, weights: Mapping[str, TensorHandle], name: str) -> mx.array:
        """行列として読む重みを BF16（厳密）で返す。BF16 はそのまま、E4M3 code は block128 scale で復元し、BF16 で厳密に表せる時だけ受理。"""
        w = as_mx(weights[name])
        if w.dtype == BF:
            if name + ".scale" in weights:
                raise ValueError(f"{name}: scale mixed into BF16 weight")
            return w
        if w.dtype == U8:
            if name + ".scale" not in weights:
                raise ValueError(f"{name}: FP8 code has no block scale")
            scale = as_mx(weights[name + ".scale"])
            if (name + ".global") in weights:
                global_ = as_mx(weights[name + ".global"])
                nv4 = self._verified_nvfp4(weights, name)
                if nv4 is None:
                    nv4 = self._cache_exact_nvfp4(name, w, scale, global_)
                if mx.default_device().type == mx.DeviceType.gpu:
                    return nkd.nvfp4_dequant_bf16(nv4[3], nv4[1], nv4[4], o=int(nv4[0].shape[0]), k=int(nv4[0].shape[1]) * 2)
                return q.nvfp4_decode(nv4[0], nv4[1], nv4[4])
            if scale.dtype != BF:
                raise ValueError(f"{name}: FP8 block scale must be BF16")
            exact = self._exact_fp8.get(name)
            verified = exact is not None and exact[0] is w and exact[1] is scale
            if verified:
                assert exact is not None
                if int(w.shape[1]) % 16 == 0:
                    return fk.fp8_dequant_bf16(w, scale, codes_u32=exact[2])
                return q.dequant_bf16_trusted(w, scale)
            wf = q.block_dequant(w, scale)
            out = _bf(wf)
            if not bool(mx.array_equal(_f(out), wf).item()):
                raise ValueError(f"{name}: FP8 restored value cannot be represented exactly in BF16 (rounding would be involved; BLOCK)")
            # E-H18 B: 同じ配列（同一 object）の NaN・BF16 厳密性の検査は 1 回だけ（毎回の同期と全要素の走査を省く。値は同じ）
            self._cache_exact_fp8(name, w, scale)
            return out
        raise ValueError(f"{name}: unsupported weight dtype {w.dtype}")

    def _verified_fp8(self, weights: Mapping[str, TensorHandle], name: str) -> tuple[mx.array, mx.array, mx.array | None] | None:
        """検査済み（`_exact_fp8` に同じ配列の記録がある）の FP8 の (codes, scale, codes_u32)。それ以外（BF16・未検査）は None。"""
        exact = self._exact_fp8.get(name)
        if exact is None:
            return None
        if weights.get(name) is not exact[0] or weights.get(name + ".scale") is not exact[1]:
            return None
        return exact

    def _matmul_f32(self, x: mx.array, weights: Mapping[str, TensorHandle], name: str, *, route: str) -> mx.array:
        """`matmul(FP32(x), _dense_f32(name).T)`（FP32 の和）。x は BF16[N,K]。

        既定 on の `fp8_kernel` で、検査済みの FP8 かつ 1〜8 行なら FP8 を直接読む kernel（FP32 の出力）で計算する
        （加算の順だけ違う。E-H18 B）。それ以外は従来の式（1 回目はここで検査が走る）。
        """
        if self.fp8_kernel and x.dtype == BF and x.ndim == 2:
            fp8 = self._verified_fp8(weights, name)
            if fp8 is not None and fk.supported(x.shape[0], x.shape[1]) and fp8[0].shape[1] == x.shape[1]:
                self.route_counts[route] = self.route_counts.get(route, 0) + 1
                return fk.fp8_linear(x, fp8[0], fp8[1], out_dtype=F32, codes_u32=fp8[2])
            if mx.default_device().type == mx.DeviceType.gpu and (name + ".global") in weights:
                nv4 = self._verified_nvfp4(weights, name)
                if nv4 is None:
                    nv4 = self._cache_exact_nvfp4(name, as_mx(weights[name]), as_mx(weights[name + ".scale"]), as_mx(weights[name + ".global"]))
                k_nv = int(nv4[0].shape[1]) * 2
                if nkd.supported(x.shape[0], x.shape[1]) and k_nv == int(x.shape[1]):
                    self.route_counts["nvfp4_dense_kernel"] = self.route_counts.get("nvfp4_dense_kernel", 0) + 1
                    return nkd.nvfp4_linear(x, nv4[3], nv4[1], nv4[4], o=int(nv4[0].shape[0]), k=k_nv, out_dtype=F32)
        return mx.matmul(_f(x), self._dense_f32(weights, name).T)

    def _dense_f32(self, weights: Mapping[str, TensorHandle], name: str) -> mx.array:
        """FP32 の行列（BF16 厳密値の広げ）。hc・indexer・PLE の射影が使う。"""
        return _f(self._dense_bf16(weights, name))

    def linear(self, x: TensorHandle, weights: Mapping[str, TensorHandle], name: str) -> mx.array:
        """BF16[N,I] × weights[name] → BF16[N,O]。FP8 は厳密 BF16 に復元してから bf16 matmul（FP32 累積）。

        復元は出力行の tile（DENSE_TILE_ROWS、block128 の倍数）ごとに行い、全体の BF16 重みを作らない。
        tile の結果は連結するだけなので、全体を一度に復元した値と同じ（行ごとの積は独立）。
        登録済みの `linear_fp8_metal` があればそれを使う（未登録は参照の式）。
        """
        a = as_mx(x)
        if a.dtype != BF or a.ndim != 2:
            raise ValueError("linear input must be BF16[N,I]")
        if self.hooks.resolve("linear_fp8_metal") == "registered":
            out: mx.array = self.hooks.call("linear_fp8_metal", a, weights, name)
            return out
        nv4 = self._verified_nvfp4(weights, name)
        if nv4 is not None or ((name + ".global") in weights and (name + ".scale") in weights):
            if nv4 is None:
                nv4 = self._cache_exact_nvfp4(name, as_mx(weights[name]), as_mx(weights[name + ".scale"]), as_mx(weights[name + ".global"]))
            w_nv, sc_nv, _g_nv, wu32_nv, g1_nv = nv4
            o_nv, k_nv = int(w_nv.shape[0]), int(w_nv.shape[1]) * 2
            if int(a.shape[1]) != k_nv:
                raise ValueError("linear inner dimensions do not match")
            if mx.default_device().type == mx.DeviceType.gpu:
                if self.fp8_kernel and nkd.supported(int(a.shape[0]), k_nv):
                    self.route_counts["nvfp4_dense_kernel"] = self.route_counts.get("nvfp4_dense_kernel", 0) + 1
                    return nkd.nvfp4_linear(a, wu32_nv, sc_nv, g1_nv, o=o_nv, k=k_nv)
                if o_nv <= DENSE_TILE_ROWS:
                    return mx.matmul(a, nkd.nvfp4_dequant_bf16(wu32_nv, sc_nv, g1_nv, o=o_nv, k=k_nv).T)
                nv_parts: list[mx.array] = []
                for r0 in range(0, o_nv, DENSE_TILE_ROWS):
                    r1 = min(o_nv, r0 + DENSE_TILE_ROWS)
                    wb_nv = nkd.nvfp4_dequant_bf16(wu32_nv[r0:r1], sc_nv[r0:r1], g1_nv, o=r1 - r0, k=k_nv)
                    nv_parts.append(mx.matmul(a, wb_nv.T))
                return mx.concatenate(nv_parts, axis=1)
            return mx.matmul(a, q.nvfp4_decode(w_nv, sc_nv, g1_nv).T)
        exact = self._exact_fp8.get(name)
        if exact is not None and weights.get(name) is exact[0] and weights.get(name + ".scale") is exact[1]:
            w, scale, cu32 = exact
            if a.shape[1] != w.shape[1]:
                raise ValueError("linear inner dimensions do not match")
            if DENSE_TILE_ROWS != 12288:
                check_dense_tile(DENSE_TILE_ROWS)
            if self.fp8_kernel and fk.supported(a.shape[0], a.shape[1]):
                self.route_counts["fp8_kernel"] = self.route_counts.get("fp8_kernel", 0) + 1
                return fk.fp8_linear(a, w, scale, codes_u32=cu32)  # 既定 on: FP8 を直接読む kernel
            verified = True
        else:
            w = as_mx(weights[name])
            if w.dtype != U8 or name + ".scale" not in weights:
                wb = self._dense_bf16(weights, name)
                if a.shape[1] != wb.shape[1]:
                    raise ValueError("linear inner dimensions do not match")
                return mx.matmul(a, wb.T)
            if a.shape[1] != w.shape[1]:
                raise ValueError("linear inner dimensions do not match")
            scale = as_mx(weights[name + ".scale"])
            if scale.dtype != BF:
                raise ValueError(f"{name}: FP8 block scale must be BF16")
            check_dense_tile(DENSE_TILE_ROWS)
            verified = False
            cu32 = None
        use_fast_deq = verified and int(w.shape[1]) % 16 == 0
        parts: list[mx.array] = []
        for r0 in range(0, w.shape[0], DENSE_TILE_ROWS):
            r1 = min(w.shape[0], r0 + DENSE_TILE_ROWS)
            ws, ss = w[r0:r1], scale[r0 // q.BLOCK_FP8:-(-r1 // q.BLOCK_FP8)]
            if verified:
                if use_fast_deq:
                    cu_tile = cu32 if (r0 == 0 and r1 == w.shape[0]) else (cu32[r0:r1] if cu32 is not None else None)
                    parts.append(mx.matmul(a, fk.fp8_dequant_bf16(ws, ss, codes_u32=cu_tile).T))
                else:
                    parts.append(mx.matmul(a, q.dequant_bf16_trusted(ws, ss).T))
                continue
            wf = q.block_dequant(ws, ss)
            tile = _bf(wf)
            if not bool(mx.array_equal(_f(tile), wf).item()):
                raise ValueError(f"{name}: FP8 restored value cannot be represented exactly in BF16 (rounding would be involved; BLOCK)")
            parts.append(mx.matmul(a, tile.T))
        if not verified:
            self._cache_exact_fp8(name, w, scale)  # 同じ配列（同一 object）の検査は1回だけ（毎回の host 同期を省く）
        return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)

    def rows(self, x: TensorHandle, indices: tuple[int, ...]) -> mx.array:
        """指定行の取り出し。範囲外は拒否する。"""
        a = as_mx(x)
        if not indices or any(type(i) is not int or not 0 <= i < a.shape[0] for i in indices):
            raise ValueError("rows index out of range")
        return mx.take(a, mx.array(np.array(indices, dtype=np.int64)), axis=0)

    # --- HC -----------------------------------------------------------------------------

    def hc_expand(self, x: TensorHandle, cfg: Geometry) -> mx.array:
        """embedding を C 本の stream に同値複製する（stream 主順）。"""
        a = as_mx(x)
        if a.ndim != 2 or a.shape[1] != cfg.hidden:
            raise ValueError("hc_expand width does not match hidden")
        return mx.tile(a, (1, cfg.streams))

    def _hc_mix_from_normed(
        self,
        normed: mx.array,
        n: int,
        weights: Mapping[str, TensorHandle],
        cfg: Geometry,
        prefix: str,
        *,
        final: bool = False,
    ) -> tuple[mx.array, mx.array | None]:
        """正規化済み `normed[N, C*H]` から HC mix（down/C → SiLU → up → sigmoid → stream 平均、非 final は inject）を実行する。"""
        width = cfg.streams * cfg.hidden
        streams_f = self._streams_f_cache.get(cfg.streams)
        if streams_f is None:
            streams_f = mx.array(float(cfg.streams), dtype=F32)
            self._streams_f_cache[cfg.streams] = streams_f
        pow2_streams = cfg.streams > 0 and (cfg.streams & (cfg.streams - 1)) == 0
        # 既定 on の fp8_kernel（E-H18 B）では、検査済みの FP8 down+SiLU（非 final は inject も 1 launch 融合）と up+sigmoid+stream平均 を実行
        use_fused = self.fp8_kernel and 1 <= n <= fk.MAX_TOKENS
        dn_fp8 = self._verified_fp8(weights, prefix + "down") if use_fused else None
        dn_nv4 = (self._verified_nvfp4(weights, prefix + "down")
                  if (use_fused and dn_fp8 is None and mx.default_device().type == mx.DeviceType.gpu) else None)
        injection: mx.array | None = None
        if dn_fp8 is not None and dn_fp8[2] is not None and width % 16 == 0 and int(dn_fp8[0].shape[1]) == width:
            self.route_counts["fp8_kernel_hc"] = self.route_counts.get("fp8_kernel_hc", 0) + 1
            inj_w = weights.get(prefix + "inject") if not final else None
            if (not final and isinstance(inj_w, mx.array) and inj_w.dtype == BF
                    and tuple(inj_w.shape) == (cfg.streams, width) and (prefix + "inject.scale") not in weights):
                s1, injection = fk.fp8_hc_down_silu_inject(
                    normed, dn_fp8[2], dn_fp8[1], inj_w,
                    o=int(dn_fp8[0].shape[0]), k=width, streams=cfg.streams,
                )
            else:
                s1 = fk.fp8_hc_down_silu(normed, dn_fp8[2], dn_fp8[1], o=int(dn_fp8[0].shape[0]), k=width, streams=cfg.streams)
        elif (dn_nv4 is not None and width % 16 == 0 and int(dn_nv4[0].shape[1]) * 2 == width
              and int(dn_nv4[0].shape[0]) % 2 == 0):
            self.route_counts["nvfp4_dense_hc"] = self.route_counts.get("nvfp4_dense_hc", 0) + 1
            inj_w = weights.get(prefix + "inject") if not final else None
            if (not final and isinstance(inj_w, mx.array) and inj_w.dtype == BF
                    and tuple(inj_w.shape) == (cfg.streams, width) and (prefix + "inject.scale") not in weights):
                s1, injection = nkd.nvfp4_hc_down_silu_inject(
                    normed, dn_nv4[3], dn_nv4[1], dn_nv4[4], inj_w,
                    o=int(dn_nv4[0].shape[0]), k=width, streams=cfg.streams,
                )
            else:
                s1 = nkd.nvfp4_hc_down_silu(
                    normed, dn_nv4[3], dn_nv4[1], dn_nv4[4],
                    o=int(dn_nv4[0].shape[0]), k=width, streams=cfg.streams,
                )
        elif n > fk.MAX_TOKENS and pow2_streams:
            # 2 の冪 stream の prefill: BF16 GEMM（FP32 累積・RNE-BF16）後に /streams しても仮数丸めは完全一致（1.60× 高速）
            s1 = _hc_down_silu_c(_f(self.linear(normed, weights, prefix + "down")), streams_f)
        else:
            s1 = _hc_down_silu_c(self._matmul_f32(normed, weights, prefix + "down", route="fp8_kernel_hc"), streams_f)
        up_fp8 = self._verified_fp8(weights, prefix + "up") if use_fused else None
        up_nv4 = (self._verified_nvfp4(weights, prefix + "up")
                  if (use_fused and up_fp8 is None and mx.default_device().type == mx.DeviceType.gpu) else None)
        s1_k = int(s1.shape[1])
        if (up_fp8 is not None and up_fp8[2] is not None and s1_k % 16 == 0
                and int(up_fp8[0].shape[0]) == width and int(up_fp8[0].shape[1]) == s1_k):
            self.route_counts["fp8_kernel_hc"] = self.route_counts.get("fp8_kernel_hc", 0) + 1
            mixed = fk.fp8_hc_up_mix(s1, up_fp8[2], up_fp8[1], normed, hidden=cfg.hidden, k=s1_k, streams=cfg.streams)
        elif (up_nv4 is not None and s1_k % 16 == 0 and s1_k <= 512 and cfg.hidden % 2 == 0
              and int(up_nv4[0].shape[0]) == width and int(up_nv4[0].shape[1]) * 2 == s1_k):
            self.route_counts["nvfp4_dense_hc"] = self.route_counts.get("nvfp4_dense_hc", 0) + 1
            mixed = nkd.nvfp4_hc_up_mix(s1, up_nv4[3], up_nv4[1], up_nv4[4], normed, hidden=cfg.hidden, k=s1_k, streams=cfg.streams)
        elif n > fk.MAX_TOKENS:
            mix_pre = self.linear(s1, weights, prefix + "up")
            if (mix_pre.dtype == BF and normed.dtype == BF and cfg.hidden % 4 == 0
                    and mx.default_device().type == mx.DeviceType.gpu):
                mixed = fk.hc_mix_post_bf16(mix_pre, normed, streams=cfg.streams, hidden=cfg.hidden)
            else:
                mixed = _hc_mix_post_c(mix_pre.reshape(n, cfg.streams, cfg.hidden), normed.reshape(n, cfg.streams, cfg.hidden))
        else:
            mix_pre = _bf(self._matmul_f32(s1, weights, prefix + "up", route="fp8_kernel_hc"))
            mixed = _hc_mix_post_c(mix_pre.reshape(n, cfg.streams, cfg.hidden), normed.reshape(n, cfg.streams, cfg.hidden))
        if final:
            return mixed, None
        if injection is None:
            inj_mat = self._dense_bf16(weights, prefix + "inject")
            injection = (
                _hc_inject_bf16_c(normed, inj_mat, streams_f)
                if (n > fk.MAX_TOKENS and pow2_streams)
                else _hc_inject_c(normed, inj_mat, streams_f)
            )
        return mixed, injection

    def hc_mix(self, x: TensorHandle, weights: Mapping[str, TensorHandle], cfg: Geometry, prefix: str,
               *, final: bool = False) -> tuple[mx.array, mx.array | None]:
        """HC の mix（参照 hc_mix と同じ順序: norm → down/C → SiLU → up → sigmoid → stream 平均）。"""
        s = as_mx(x)
        width = cfg.streams * cfg.hidden
        if s.dtype != BF or s.ndim != 2 or s.shape[1] != width:
            raise ValueError("hc_mix input must be BF16[N,C*H]")
        normed = _group_rms(s, as_mx(weights[prefix + "norm"]), cfg.hidden, cfg.eps)
        return self._hc_mix_from_normed(normed, int(s.shape[0]), weights, cfg, prefix, final=final)

    def hc_combine_and_mix(
        self,
        stream: TensorHandle,
        sub: TensorHandle,
        injection: TensorHandle | None,
        weights: Mapping[str, TensorHandle],
        cfg: Geometry,
        prefix: str,
    ) -> tuple[mx.array, mx.array, mx.array | None]:
        """`hc_combine(stream, sub, injection)` と直後の `hc_mix(h, ..., prefix)` の norm を 1-launch 融合し `(h, mixed, inj)` を返す。"""
        s, y = as_mx(stream), as_mx(sub)
        n = int(s.shape[0])
        width = cfg.streams * cfg.hidden
        if s.shape != (n, width) or y.shape != (n, cfg.hidden):
            raise ValueError("invalid hc_combine shape")
        coef = mx.ones((n, cfg.streams), dtype=F32) if injection is None else as_mx(injection)
        if coef.shape != (n, cfg.streams):
            raise ValueError("invalid injection shape")
        if (s.dtype == BF and y.dtype == BF and coef.dtype in (BF, F32)
                and 64 <= cfg.hidden <= 4096 and cfg.hidden % 8 == 0
                and mx.default_device().type == mx.DeviceType.gpu):
            h_out, normed = fk.hc_combine_group_rms_bf16(
                s, y, coef, as_mx(weights[prefix + "norm"]),
                streams=cfg.streams, hidden=cfg.hidden, eps=cfg.eps,
            )
            mixed, inj_next = self._hc_mix_from_normed(normed, n, weights, cfg, prefix)
            return h_out, mixed, inj_next
        h_out = _hc_combine_c(s, y, coef)
        mixed, inj_next = self.hc_mix(h_out, weights, cfg, prefix)
        return h_out, mixed, inj_next

    def hc_combine(self, stream: TensorHandle, sub: TensorHandle, injection: TensorHandle | None,
                   cfg: Geometry) -> mx.array:
        """stream + sub ⊗ injection（None は係数 1）。FP32 加算後 BF16。"""
        s, y = as_mx(stream), as_mx(sub)
        n = s.shape[0]
        if s.shape != (n, cfg.streams * cfg.hidden) or y.shape != (n, cfg.hidden):
            raise ValueError("invalid hc_combine shape")
        coef = mx.ones((n, cfg.streams), dtype=F32) if injection is None else as_mx(injection)
        if coef.shape != (n, cfg.streams):
            raise ValueError("invalid injection shape")
        return _hc_combine_c(s, y, coef)

    def hc_mean(self, stream: TensorHandle, cfg: Geometry) -> mx.array:
        """stream の平均（FP32）→ BF16。読取りのみ。"""
        s = as_mx(stream)
        return _bf(mx.mean(_f(s).reshape(s.shape[0], cfg.streams, cfg.hidden), axis=1))

    def add(self, x: TensorHandle, y: TensorHandle) -> mx.array:
        """同 shape BF16 の和（FP32 で計算し BF16）。"""
        a, b = as_mx(x), as_mx(y)
        if a.shape != b.shape or a.dtype != BF or b.dtype != BF:
            raise ValueError("add shape/dtype mismatch")
        return _bf(_f(a) + _f(b))

    # --- GDN ----------------------------------------------------------------------------

    def _state_tensor(self, st: MLXState, key: str, shape: tuple[int, ...], dtype: Any) -> mx.array:
        """未作成の recurrent/context だけを明示的にゼロ初期化する。作成済みは shape・dtype を検査。"""
        value = st.data.get(key)
        if value is None:
            return mx.zeros(shape, dtype=dtype)
        if not isinstance(value, mx.array):
            raise TypeError(f"{key}: state must be an array")
        if tuple(value.shape) != shape or value.dtype != dtype:
            raise ValueError(f"{key}: state shape/dtype mismatch")
        return value

    def _f32_weight(self, weights: Mapping[str, TensorHandle], name: str) -> mx.array:
        """小さな定数重みの FP32 キャッシュを返す（同一配列 object のときは astype を繰り返さない）。"""
        raw = as_mx(weights[name])
        if raw.dtype == F32:
            return raw
        hit = self._f32_weight_cache.get(name)
        if hit is not None and hit[0] is raw:
            return hit[1]
        val = _f(raw)
        mx.eval(val)
        self._f32_weight_cache[name] = (raw, val)
        return val

    def _linear_pair(
        self,
        a: mx.array,
        weights: Mapping[str, TensorHandle],
        n1: str,
        n2: str,
    ) -> tuple[mx.array, mx.array]:
        """同一入力 BF16[N,K] に対する 2 本の線形を、検査済み FP8（または小型 BF16 ペア）なら 1 launch で融合する。"""
        if (a.dtype == BF and a.ndim == 2
                and self.hooks.resolve("linear_fp8_metal") != "registered"):
            if (self.fp8_kernel and 1 <= int(a.shape[0]) <= fk.MAX_TOKENS and int(a.shape[1]) % 16 == 0):
                f1 = self._verified_fp8(weights, n1)
                f2 = self._verified_fp8(weights, n2)
                k = int(a.shape[1])
                if (f1 is not None and f2 is not None and f1[2] is not None and f2[2] is not None
                        and int(f1[0].shape[1]) == k and int(f2[0].shape[1]) == k):
                    self.route_counts["fp8_kernel"] = self.route_counts.get("fp8_kernel", 0) + 2
                    return fk.fp8_linear_pair(
                        a, f1[2], f1[1], f2[2], f2[1],
                        o1=int(f1[0].shape[0]), o2=int(f2[0].shape[0]), k=k,
                    )
                if mx.default_device().type == mx.DeviceType.gpu:
                    v1 = self._verified_nvfp4(weights, n1)
                    v2 = self._verified_nvfp4(weights, n2)
                    if (v1 is not None and v2 is not None
                            and int(v1[0].shape[1]) * 2 == k and int(v2[0].shape[1]) * 2 == k
                            and int(v1[0].shape[0]) % 2 == 0 and int(v2[0].shape[0]) % 2 == 0):
                        self.route_counts["nvfp4_dense_kernel"] = self.route_counts.get("nvfp4_dense_kernel", 0) + 2
                        return nkd.nvfp4_linear_pair(
                            a, v1[3], v1[1], v1[4], v2[3], v2[1], v2[4],
                            o1=int(v1[0].shape[0]), o2=int(v2[0].shape[0]), k=k,
                        )
            if (n1 + ".scale") not in weights and (n2 + ".scale") not in weights:
                w1, w2 = as_mx(weights[n1]), as_mx(weights[n2])
                if (w1.dtype == BF and w2.dtype == BF and w1.ndim == 2 and w2.ndim == 2
                        and w1.shape[1] == w2.shape[1] == a.shape[1]
                        and int(w1.shape[0]) + int(w2.shape[0]) <= 256):
                    pkey = (n1, n2)
                    hit = self._bf16_pair_cache.get(pkey)
                    if hit is not None and hit[0] is w1 and hit[1] is w2:
                        w12, o1 = hit[2], hit[3]
                    else:
                        o1 = int(w1.shape[0])
                        w12 = mx.concatenate([w1, w2], axis=0)
                        mx.eval(w12)
                        self._bf16_pair_cache[pkey] = (w1, w2, w12, o1)
                    y12 = mx.matmul(a, w12.T)
                    return y12[:, :o1], y12[:, o1:]
        return self.linear(a, weights, n1), self.linear(a, weights, n2)

    def _linear_triple(
        self,
        a: mx.array,
        weights: Mapping[str, TensorHandle],
        n1: str,
        n2: str,
        n3: str,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """同一入力 BF16[N,K] に対する 3 本の線形を、検査済み FP8 なら重みコピー無し 1 launch で融合する。"""
        if (self.fp8_kernel and a.dtype == BF and a.ndim == 2
                and 1 <= int(a.shape[0]) <= fk.MAX_TOKENS and int(a.shape[1]) % 16 == 0
                and self.hooks.resolve("linear_fp8_metal") != "registered"):
            f1 = self._verified_fp8(weights, n1)
            f2 = self._verified_fp8(weights, n2)
            f3 = self._verified_fp8(weights, n3)
            k = int(a.shape[1])
            if (f1 is not None and f2 is not None and f3 is not None
                    and f1[2] is not None and f2[2] is not None and f3[2] is not None
                    and int(f1[0].shape[1]) == k and int(f2[0].shape[1]) == k and int(f3[0].shape[1]) == k):
                self.route_counts["fp8_kernel"] = self.route_counts.get("fp8_kernel", 0) + 3
                return fk.fp8_linear_triple(
                    a, f1[2], f1[1], f2[2], f2[1], f3[2], f3[1],
                    o1=int(f1[0].shape[0]), o2=int(f2[0].shape[0]), o3=int(f3[0].shape[0]), k=k,
                )
            if mx.default_device().type == mx.DeviceType.gpu:
                v1 = self._verified_nvfp4(weights, n1)
                v2 = self._verified_nvfp4(weights, n2)
                v3 = self._verified_nvfp4(weights, n3)
                if (v1 is not None and v2 is not None and v3 is not None
                        and int(v1[0].shape[1]) * 2 == k and int(v2[0].shape[1]) * 2 == k and int(v3[0].shape[1]) * 2 == k
                        and int(v1[0].shape[0]) % 2 == 0 and int(v2[0].shape[0]) % 2 == 0 and int(v3[0].shape[0]) % 2 == 0):
                    self.route_counts["nvfp4_dense_kernel"] = self.route_counts.get("nvfp4_dense_kernel", 0) + 3
                    return nkd.nvfp4_linear_triple(
                        a, v1[3], v1[1], v1[4], v2[3], v2[1], v2[4], v3[3], v3[1], v3[4],
                        o1=int(v1[0].shape[0]), o2=int(v2[0].shape[0]), o3=int(v3[0].shape[0]), k=k,
                    )
        return self.linear(a, weights, n1), self.linear(a, weights, n2), self.linear(a, weights, n3)

    def gdn(self, x: TensorHandle, weights: Mapping[str, TensorHandle], state: StateHandle, layer: int,
            cfg: Geometry) -> mx.array:
        """GDN 層の forward（conv4・L2・gate/beta・FP32 再帰 S・RMS・sigmoid(z)）。参照 gdn と同じ数式。

        再帰は GDN_CHUNK ごとに行う（`_gdn_scan`）。値は参照の1トークン再帰と同じ式の再配列で、FP32 の丸めだけが違う。
        """
        st = check_state(state)
        a = as_mx(x)
        p = f"layers.{layer}.linear_attn."
        n, kh, kd, vh, vd = a.shape[0], cfg.key_heads, cfg.key_dim, cfg.value_heads, cfg.value_dim
        channels = 2 * kh * kd + vh * vd
        conv_ctx = self._state_tensor(st, f"gdn.{layer}.ctx", (channels, cfg.conv_width - 1), BF)
        recur = self._state_tensor(st, f"gdn.{layer}.S", (vh, kd, vd), F32)
        if self.gdn_kernel and gk.supported(n, kd, vd) and conv_ctx.shape[1] == 3 and cfg.conv_width == 4:
            # 実験（既定 off、E-H18 B 段 4）: conv〜再帰〜RMSNorm×sigmoid(z) を 1 kernel で（加算の順が違い値は bit 一致しない）
            proj, z_raw_g = self._linear_pair(a, weights, p + "in_proj_qkv.weight", p + "in_proj_z.weight")
            a_proj_g, b_proj_g = self._linear_pair(a, weights, p + "in_proj_a.weight", p + "in_proj_b.weight")
            self.route_counts["gdn_kernel"] = self.route_counts.get("gdn_kernel", 0) + 1
            new_ctx = (
                mx.contiguous(proj[n - (cfg.conv_width - 1):].T)
                if n >= cfg.conv_width - 1
                else mx.contiguous(mx.concatenate([conv_ctx, proj.T], axis=1)[:, -(cfg.conv_width - 1):])
            )
            y, state_s = gk.gdn_fused(
                proj, conv_ctx, as_mx(weights[p + "conv1d.weight"]), a_proj_g,
                b_proj_g, z_raw_g,
                self._f32_weight(weights, p + "A_log"), self._f32_weight(weights, p + "dt_bias"),
                self._f32_weight(weights, p + "norm.weight"),
                recur, key_heads=kh, eps=cfg.eps)
            st.data[f"gdn.{layer}.ctx"] = new_ctx
            st.data[f"gdn.{layer}.S"] = state_s
            st.conversation_writes += 1
            return self.linear(y, weights, p + "out_proj.weight")
        proj = self.linear(a, weights, p + "in_proj_qkv.weight")
        a_proj_raw = self.linear(a, weights, p + "in_proj_a.weight")
        b_proj_raw = self.linear(a, weights, p + "in_proj_b.weight")
        z_raw = self.linear(a, weights, p + "in_proj_z.weight")
        a_log = self._f32_weight(weights, p + "A_log")
        dt_bias = self._f32_weight(weights, p + "dt_bias")
        norm_w = self._f32_weight(weights, p + "norm.weight")
        conv_w = self._f32_weight(weights, p + "conv1d.weight")
        if cfg.conv_width == 4 and conv_ctx.shape[1] == 3:
            gdn_chunk = _gdn_chunk_for(n)
            if gk.supported_prefill_fused(n, gdn_chunk, kh, kd, vh, vd):
                y_flat, state_s, new_ctx = gk.gdn_prefill_fused(
                    proj, conv_ctx, conv_w, a_proj_raw, b_proj_raw, z_raw,
                    a_log, dt_bias, norm_w, recur, kh=kh, vh=vh, eps=cfg.eps,
                )
            else:
                qf, kf, vf, g, beta, new_ctx = _gdn_pre_c(
                    proj, conv_ctx, conv_w, a_proj_raw, b_proj_raw, a_log, dt_bias, kh, kd, vh, vd, cfg.eps,
                )
                u_f, state_s = _gdn_scan(qf, kf, vf, g, beta, recur, gdn_chunk)
                y_flat = _gdn_post_c(u_f, z_raw, norm_w, cfg.eps)
        else:
            hist = mx.concatenate([_f(conv_ctx).T, _f(proj)], axis=0)
            raw = mx.zeros((n, channels), dtype=F32)
            for j in range(cfg.conv_width):
                raw = raw + hist[j:j + n] * conv_w[:, j]
            conv = _bf(_silu(raw))
            new_ctx = _bf(hist[-(cfg.conv_width - 1):].T)
            split = kh * kd
            qv = _l2_rows(conv[:, :split].reshape(n, kh, kd), cfg.eps)
            kv_ = _l2_rows(conv[:, split:2 * split].reshape(n, kh, kd), cfg.eps)
            v = conv[:, 2 * split:].reshape(n, vh, vd)
            head_map = mx.arange(vh, dtype=I32) // (vh // kh)
            qf = _f(mx.take(qv, head_map, axis=1)) * (kd ** -0.5)
            kf = _f(mx.take(kv_, head_map, axis=1))
            g = -mx.exp(a_log) * _softplus(_f(a_proj_raw) + dt_bias)
            beta = mx.sigmoid(_f(b_proj_raw))
            u_f, state_s = _gdn_scan(qf, kf, _f(v), g, beta, recur, _gdn_chunk_for(n))
            uf = _f(_bf(u_f))
            z = _f(z_raw).reshape(n, vh, vd)
            y_flat = _bf(uf * mx.rsqrt(mx.mean(uf * uf, axis=-1, keepdims=True) + cfg.eps) * norm_w * mx.sigmoid(z)).reshape(n, vh * vd)
        st.data[f"gdn.{layer}.ctx"] = new_ctx
        st.data[f"gdn.{layer}.S"] = state_s
        if n > 8:
            self._pending_state_eval.extend((new_ctx, state_s))
        st.conversation_writes += 1
        return self.linear(y_flat, weights, p + "out_proj.weight")

    def gdn_rows_capture(self, x: TensorHandle, weights: Mapping[str, TensorHandle], state: StateHandle, layer: int,
                         cfg: Geometry) -> tuple[mx.array, list[dict[str, object]]]:
        """spec_state_capture 用の GDN 検証 block: 5 本の線形射影は全行一括で 1 回だけ実行し、再帰のみ 1 行ずつ進めて各位置の状態を採取する。"""
        st = check_state(state)
        a = as_mx(x)
        p = f"layers.{layer}.linear_attn."
        n, kh, kd, vh, vd = a.shape[0], cfg.key_heads, cfg.key_dim, cfg.value_heads, cfg.value_dim
        channels = 2 * kh * kd + vh * vd
        conv_ctx = self._state_tensor(st, f"gdn.{layer}.ctx", (channels, cfg.conv_width - 1), BF)
        recur = self._state_tensor(st, f"gdn.{layer}.S", (vh, kd, vd), F32)
        proj, z_raw = self._linear_pair(a, weights, p + "in_proj_qkv.weight", p + "in_proj_z.weight")
        a_proj_raw = self.linear(a, weights, p + "in_proj_a.weight")
        b_proj_raw = self.linear(a, weights, p + "in_proj_b.weight")
        a_log = _f(as_mx(weights[p + "A_log"]))
        dt_bias = _f(as_mx(weights[p + "dt_bias"]))
        norm_w = _f(as_mx(weights[p + "norm.weight"]))
        states: list[dict[str, object]] = []
        if self.gdn_kernel and gk.supported(n, kd, vd) and conv_ctx.shape[1] == 3 and cfg.conv_width == 4:
            conv_w_mx = as_mx(weights[p + "conv1d.weight"])
            y_flat, s_snaps = gk.gdn_fused_capture(
                proj, conv_ctx, conv_w_mx, a_proj_raw, b_proj_raw, z_raw,
                a_log, dt_bias, norm_w, recur, key_heads=kh, eps=cfg.eps)
            hist_bf = mx.concatenate([conv_ctx, proj.T], axis=1)
            for t in range(n):
                ctx_t = mx.contiguous(hist_bf[:, t + 1:t + cfg.conv_width])
                states.append({f"gdn.{layer}.ctx": ctx_t, f"gdn.{layer}.S": s_snaps[t]})
            conv_ctx = ctx_t
            recur = s_snaps[-1]
            self.route_counts["gdn_kernel"] = self.route_counts.get("gdn_kernel", 0) + n
        else:
            hist = mx.concatenate([_f(conv_ctx).T, _f(proj)], axis=0)
            conv_w = _f(as_mx(weights[p + "conv1d.weight"]))
            raw = mx.zeros((n, channels), dtype=F32)
            for j in range(cfg.conv_width):
                raw = raw + hist[j:j + n] * conv_w[:, j]
            conv = _bf(_silu(raw))
            split = kh * kd
            qv = _l2_rows(conv[:, :split].reshape(n, kh, kd), cfg.eps)
            kv_ = _l2_rows(conv[:, split:2 * split].reshape(n, kh, kd), cfg.eps)
            v = conv[:, 2 * split:].reshape(n, vh, vd)
            head_map = mx.arange(vh, dtype=I32) // (vh // kh)
            qf = _f(mx.take(qv, head_map, axis=1)) * (kd ** -0.5)
            kf = _f(mx.take(kv_, head_map, axis=1))
            g = -mx.exp(a_log) * _softplus(_f(a_proj_raw) + dt_bias)
            beta = mx.sigmoid(_f(b_proj_raw))
            vf = _f(v)
            u_rows: list[mx.array] = []
            for t in range(n):
                u_t, recur = _gdn_scan(qf[t:t + 1], kf[t:t + 1], vf[t:t + 1], g[t:t + 1], beta[t:t + 1], recur, 1)
                conv_ctx = _bf(hist[t + 1:t + cfg.conv_width].T)
                u_rows.append(u_t)
                states.append({f"gdn.{layer}.ctx": conv_ctx, f"gdn.{layer}.S": recur})
            u_f = mx.concatenate(u_rows, axis=0)
            uf = _f(_bf(u_f))
            z = _f(z_raw).reshape(n, vh, vd)
            y_flat = _bf(uf * mx.rsqrt(mx.mean(uf * uf, axis=-1, keepdims=True) + cfg.eps) * norm_w * mx.sigmoid(z)).reshape(n, vh * vd)
        st.data[f"gdn.{layer}.ctx"] = conv_ctx
        st.data[f"gdn.{layer}.S"] = recur
        st.conversation_writes += 1
        return self.linear(y_flat, weights, p + "out_proj.weight"), states

    def gdn_rows_capture_deferred(self, x: TensorHandle, weights: Mapping[str, TensorHandle], state: StateHandle, layer: int,
                                  cfg: Geometry) -> tuple[mx.array, list[dict[str, object]]]:
        """検証 block 用の省帯域 GDN capture: forward 中は最終状態 S のみ 1 回書き出し、部分採用（k < N）時だけ k ステップ復元する。

        N 個分の S（36 層 × 4 × 3.15 MiB = 453 MiB/step）の毎ステップ DRAM 書込み・バッファ確保を省く（数値は bit 一致）。
        """
        st = check_state(state)
        a = as_mx(x)
        n, kh, kd, vh, vd = a.shape[0], cfg.key_heads, cfg.key_dim, cfg.value_heads, cfg.value_dim
        channels = 2 * kh * kd + vh * vd
        conv_ctx0 = self._state_tensor(st, f"gdn.{layer}.ctx", (channels, cfg.conv_width - 1), BF)
        if not (self.gdn_kernel and gk.supported(n, kd, vd) and conv_ctx0.shape[1] == 3 and cfg.conv_width == 4 and n > 1):
            return self.gdn_rows_capture(x, weights, state, layer, cfg)
        p = f"layers.{layer}.linear_attn."
        recur0 = self._state_tensor(st, f"gdn.{layer}.S", (vh, kd, vd), F32)
        proj, z_raw = self._linear_pair(a, weights, p + "in_proj_qkv.weight", p + "in_proj_z.weight")
        a_proj_raw, b_proj_raw = self._linear_pair(a, weights, p + "in_proj_a.weight", p + "in_proj_b.weight")
        a_log = self._f32_weight(weights, p + "A_log")
        dt_bias = self._f32_weight(weights, p + "dt_bias")
        norm_w = self._f32_weight(weights, p + "norm.weight")
        conv_w_mx = as_mx(weights[p + "conv1d.weight"])
        y_flat, s_end = gk.gdn_fused(
            proj, conv_ctx0, conv_w_mx, a_proj_raw, b_proj_raw, z_raw,
            a_log, dt_bias, norm_w, recur0, key_heads=kh, eps=cfg.eps,
        )
        ctx_width = cfg.conv_width - 1
        ctx_end = (
            mx.contiguous(proj[n - ctx_width:].T)
            if n >= ctx_width
            else mx.contiguous(mx.concatenate([conv_ctx0, proj.T], axis=1)[:, -ctx_width:])
        )
        states: list[dict[str, object]] = []
        for t in range(n):
            if t == n - 1:
                ctx_entry: object = ctx_end
                s_entry: object = s_end
            else:
                ctx_entry = _LazyGDNCtx(conv_ctx0=conv_ctx0, proj=proj, step_end=t + 1, conv_width=cfg.conv_width)
                s_entry = _LazyGDNState(
                    proj=proj[:t + 1], conv_ctx=conv_ctx0, conv_w=conv_w_mx,
                    a_proj=a_proj_raw[:t + 1], b_proj=b_proj_raw[:t + 1],
                    a_log=a_log, dt_bias=dt_bias, s_in=recur0, key_heads=kh, eps=cfg.eps,
                )
            states.append({f"gdn.{layer}.ctx": ctx_entry, f"gdn.{layer}.S": s_entry})
        self.route_counts["gdn_kernel"] = self.route_counts.get("gdn_kernel", 0) + n
        st.data[f"gdn.{layer}.ctx"] = ctx_end
        st.data[f"gdn.{layer}.S"] = s_end
        st.conversation_writes += 1
        return self.linear(y_flat, weights, p + "out_proj.weight"), states

    # --- QSA ----------------------------------------------------------------------------

    def qsa_project(self, x: TensorHandle, weights: Mapping[str, TensorHandle], layer: int,
                    positions: tuple[int, ...], cfg: Geometry) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        """Q/gate・K・V の射影と、Q/K の Gemma norm・RoPE（参照 qsa_project と同じ）。"""
        a = as_mx(x)
        p = f"layers.{layer}.self_attn."
        n, qh, kvh, d = a.shape[0], cfg.query_heads, cfg.kv_heads, cfg.head_dim
        q_flat, k_flat, v_flat = self._linear_triple(
            a, weights, p + "q_proj.weight", p + "k_proj.weight", p + "v_proj.weight",
        )
        pairs = q_flat.reshape(n, qh, 2, d)
        raw_q, gate = pairs[:, :, 0], pairs[:, :, 1]
        raw_k = k_flat.reshape(n, kvh, d)
        v = v_flat.reshape(n, kvh, d)
        q_norm = as_mx(weights[p + "q_norm.weight"])
        k_norm = as_mx(weights[p + "k_norm.weight"])
        qo = _gemma_norm_neox_rope(raw_q, q_norm, positions, cfg.rotary_dim, cfg.theta, cfg.eps)
        ko = _gemma_norm_neox_rope(raw_k, k_norm, positions, cfg.rotary_dim, cfg.theta, cfg.eps)
        return qo, ko, v, _bf(gate)

    def qsa_index(self, x: TensorHandle, weights: Mapping[str, TensorHandle], state: StateHandle, layer: int,
                  positions: tuple[int, ...], cfg: Geometry) -> mx.array:
        """決定的 indexer（参照 qsa_index と同じ状態遷移）。packed int32[N, 4·budget+4]、末尾 count。

        query は一括で射影し、圧縮 key は QSA_GROUP_BLOCK 個ずつ、query は QSA_QUERY_TILE 行ずつ top-k に畳む。
        score の作業領域は tile × block で決まり、文脈長に比例しない（選ばれた ID の列だけを host へ送る）。
        """
        st = check_state(state)
        a = as_mx(x)
        n = a.shape[0]
        if len(positions) != n or n < 1:
            raise ValueError("qsa_index positions must match the number of rows (≥1)")
        p = f"layers.{layer}.self_attn.indexer."
        ih, idim, budget = cfg.index_heads, cfg.index_dim, cfg.block_budget
        q_norm = as_mx(weights[p + "q_layernorm.weight"])
        k_norm = as_mx(weights[p + "k_layernorm.weight"])
        width = budget * 4 + 4
        key = f"idx.{layer}"
        raw_state = st.data.get(key)
        if raw_state is None:
            if positions[0] != 0:
                raise ValueError("no indexer state except for the first chunk")
            groups_prior = mx.zeros((0, idim), dtype=BF)
            tail_prior = mx.zeros((0, idim), dtype=BF)
            tail_pos_prior: tuple[int, ...] = ()
        else:
            sd = _state_dict(raw_state)
            groups_prior, tail_prior = sd["groups"], sd["tail"]
            tail_pos_prior = tuple(sd["tail_pos"])
        idx_wname = p + "index_qk_proj.weight"
        if n > fk.MAX_TOKENS:
            proj = self.linear(a, weights, idx_wname)
        else:
            idx_fp8 = self._verified_fp8(weights, idx_wname) if (self.fp8_kernel and a.dtype == BF and a.ndim == 2) else None
            if idx_fp8 is not None and fk.supported(n, int(a.shape[1])) and int(idx_fp8[0].shape[1]) == int(a.shape[1]):
                self.route_counts["fp8_kernel_index"] = self.route_counts.get("fp8_kernel_index", 0) + 1
                proj = fk.fp8_linear(a, idx_fp8[0], idx_fp8[1], out_dtype=BF, codes_u32=idx_fp8[2])
            else:
                proj = _bf(self._matmul_f32(a, weights, idx_wname, route="fp8_kernel_index"))
        raw_q = proj[:, : ih * idim].reshape(n, ih, idim)
        q = _gemma_norm_neox_rope(raw_q, q_norm, positions, cfg.rotary_dim, cfg.theta, cfg.eps)
        # 未完の tail と今回の行を合わせ、4 行ごとに圧縮 key を作る（参照と同じ pool・norm・RoPE 位置）。
        tail_len0 = int(tail_prior.shape[0])
        comb_proj = mx.concatenate([tail_prior, proj[:, -idim:]], axis=0)
        comb_pos = list(tail_pos_prior) + list(positions)
        total = tail_len0 + n
        new_groups = total // 4
        if new_groups:
            pooled = _bf(mx.mean(_f(comb_proj[: 4 * new_groups]).reshape(new_groups, 4, idim), axis=1))
            gpos = tuple(comb_pos[4 * g] for g in range(new_groups))
            new_keys = _gemma_norm_neox_rope(pooled[:, None, :], k_norm, gpos, cfg.rotary_dim, cfg.theta, cfg.eps)[:, 0, :]
            groups_all = mx.concatenate([groups_prior, new_keys], axis=0)
        else:
            groups_all = groups_prior
        g_prior = int(groups_prior.shape[0])
        g_total = g_prior + new_groups
        # 行 i が見てよい圧縮 key 数（その行で完成した group を含む）。参照の len(groups) と同じ。
        avail = g_prior + (tail_len0 + np.arange(1, n + 1)) // 4
        cnt = np.minimum(budget, avail).astype(np.int64)
        pos_np = np.array(positions, dtype=np.int64)
        tail_n = np.maximum(0, pos_np + 1 - 4 * avail)
        width_tok = width - 1
        total_cnt = 4 * cnt + tail_n
        if int(total_cnt.max()) > width_tok:
            raise ValueError("selected token count exceeds packed width")
        sel_mx = self._qsa_topk(q, groups_all, avail, g_total, budget, idim)
        # packed int32[N, width] は全工程を GPU 上で組み立て、host 同期を避ける（参照と bit 一致）
        meta_i32 = mx.array(np.stack([(4 * cnt), (4 * avail), total_cnt], axis=0).astype(np.int32))
        packed = _qsa_pack_selection_c(
            sel_mx, meta_i32[0][:, None], meta_i32[1][:, None], meta_i32[2][:, None], budget, width_tok,
        )
        tail_out = comb_proj[4 * new_groups:]
        st.data[key] = {
            "groups": groups_all,
            "tail": tail_out,
            "tail_pos": tuple(comb_pos[4 * new_groups:]),
        }
        if n > 8:
            self._pending_state_eval.extend((groups_all, tail_out))
        self._idx_recent[(id(st.owner), layer)] = (comb_proj, tuple(comb_pos))
        self._qsa_issued[layer] = (packed, tuple(positions), total_cnt)
        st.conversation_writes += 1
        return packed

    def qsa_truncate(self, state: StateHandle, layer: int, length: int) -> None:
        """spec_state_capture 用: QSA の KV と indexer 状態を指定長 length へ縮める。"""
        st = check_state(state)
        self.kv_truncate(st, layer, length)
        key = f"idx.{layer}"
        raw_state = st.data.get(key)
        if raw_state is None:
            if length != 0:
                raise BlockError(f"BLOCK qsa_truncate missing indexer state for layer {layer} length {length}")
            return
        sd = _state_dict(raw_state)
        groups_all = sd["groups"]
        g_keep = length // 4
        rem = length % 4
        groups = groups_all[:g_keep]
        idim = st.cfg.index_dim
        if rem == 0:
            tail = mx.zeros((0, idim), dtype=BF)
            tail_pos: tuple[int, ...] = ()
        else:
            want_pos = tuple(range(g_keep * 4, length))
            cur_tail = sd["tail"]
            cur_pos = tuple(sd["tail_pos"])
            if len(cur_pos) >= rem and cur_pos[:rem] == want_pos:
                tail = cur_tail[:rem]
                tail_pos = want_pos
            else:
                recent = self._idx_recent.get((id(st.owner), layer))
                if recent is None:
                    raise BlockError(f"BLOCK qsa_truncate cannot reconstruct indexer tail for layer {layer} length {length}")
                r_proj, r_pos = recent
                pos_to_idx = {p: i for i, p in enumerate(r_pos)}
                if not all(p in pos_to_idx for p in want_pos):
                    raise BlockError(f"BLOCK qsa_truncate missing recent indexer rows for layer {layer} length {length}")
                indices = [pos_to_idx[p] for p in want_pos]
                if indices == list(range(indices[0], indices[0] + rem)):
                    tail = r_proj[indices[0]:indices[0] + rem]
                else:
                    tail = mx.take(r_proj, mx.array(indices, dtype=I64), axis=0)
                tail_pos = want_pos
        st.data[key] = {"groups": groups, "tail": tail, "tail_pos": tail_pos}
        st.conversation_writes += 1

    def _qsa_topk(self, q: mx.array, keys_bf: mx.array, avail: np.ndarray, g_total: int, budget: int,
                  idim: int) -> mx.array:
        """query tile × 圧縮 key ブロックの score を top-budget へ畳む。戻り値 int 列 [N, budget]（score 降順・同点は ID 昇順）。"""
        n = q.shape[0]
        if g_total == 0:
            return mx.zeros((n, budget), dtype=U64)
        if (self.fp8_kernel and q.dtype == BF and keys_bf.dtype == BF
                and qk.supported_score_topk(int(n), int(q.shape[1]), idim, g_total)):
            return qk.qsa_score_topk(q, keys_bf, avail, g_total, budget)
        if (self.fp8_kernel and q.dtype == BF and keys_bf.dtype == BF
                and qk.supported_score_topk_prefill(int(n), int(q.shape[1]), idim, g_total)):
            return qk.qsa_score_topk_prefill(q, keys_bf, avail, g_total, budget)
        keys = _f(keys_bf)
        qf = _f(q)
        tiles: list[mx.array] = []
        for t0 in range(0, n, QSA_QUERY_TILE):
            t1 = min(n, t0 + QSA_QUERY_TILE)
            qT = mx.transpose(qf[t0:t1], (0, 2, 1))
            tile_avail = mx.array(avail[t0:t1].astype(np.int64))
            best: mx.array | None = None
            for g0 in range(0, g_total, QSA_GROUP_BLOCK):
                g1 = min(g_total, g0 + QSA_GROUP_BLOCK)
                score = mx.sum(mx.maximum(mx.matmul(keys[None, g0:g1], qT), 0.0), axis=-1)
                gidx = mx.arange(g0, g1, dtype=I64)
                valid = gidx[None, :] < tile_avail[:, None]
                asc = mx.where(valid, _asc_u32(score), mx.array(0, dtype=U32))
                desc_hi = mx.array(0xFFFFFFFF, dtype=U64) - asc.astype(U64)
                block_keys = (desc_hi << 32) | gidx.astype(U64)[None, :]
                if best is None:
                    sorted_keys = mx.sort(block_keys, axis=1)
                    if g1 - g0 >= budget:
                        best = sorted_keys[:, :budget]
                    else:
                        pad = mx.broadcast_to(mx.array(np.array(0xFFFFFFFFFFFFFFFF, dtype=np.uint64), dtype=U64),
                                              (t1 - t0, budget - (g1 - g0)))
                        best = mx.concatenate([sorted_keys, pad], axis=1)
                else:
                    best = mx.sort(mx.concatenate([best, block_keys], axis=1), axis=1)[:, :budget]
            assert best is not None
            tiles.append(best & mx.array(0xFFFFFFFF, dtype=U64))
        return mx.concatenate(tiles, axis=0)

    def qsa_attention(self, q: TensorHandle, gate: TensorHandle, selection: TensorHandle, state: StateHandle,
                      layer: int, positions: tuple[int, ...], cfg: Geometry) -> mx.array:
        """選択 ID の KV だけを復元して attention（参照 qsa_attention と同じ丸め）。BF16[N, QH*D]。

        query を QSA_ATTN_TILE 行ずつ、そのタイルの最大選択数だけ gather する。K/V は gather した行だけ復元し、
        head の展開はせず KV head 単位の行列積にする。
        """
        st = check_state(state)
        qt, gt = as_mx(q), as_mx(gate)
        n = qt.shape[0]
        if len(positions) != n:
            raise ValueError("positions must match the number of queries")
        width = cfg.block_budget * 4 + 4
        group = cfg.query_heads // cfg.kv_heads
        d = cfg.head_dim
        kv_key = f"kv.{layer}"
        kv_len = _kv_length(st, kv_key)
        k_scale = st.data.get(kv_key + ".scale")
        if not isinstance(k_scale, float):
            raise TypeError(f"{kv_key}.scale must be a float")
        k_buf = _get(st, kv_key + ".k")
        v_buf = _get(st, kv_key + ".v")
        vs_buf = _get(st, kv_key + ".vs")
        vg_buf = _get(st, kv_key + ".vg")
        scale_arr = mx.array(k_scale, dtype=F32)
        inv_sqrt_d = mx.array(d ** -0.5, dtype=F32)
        outs: list[mx.array] = []
        multi_tile = n > QSA_ATTN_TILE
        # prefill（n>8 かつ kv_len<=16384）では全 KV 行を層ごとに 1 回だけ BF16 復元し、
        # タイルごとの重複 E4M3/NVFP4 復元を排除する（参照と bit 完全一致、10× 以上高速化）。
        deq_once = n > qk.DECODE_MAX_ROWS and kv_len <= 16384
        k_all: mx.array | None = None
        v_all: mx.array | None = None
        if deq_once:
            k_all = (mx.from_fp8(k_buf, dtype=F32) * scale_arr).astype(BF)
            v_all = _nvfp4_decode_trusted(v_buf, vs_buf, vg_buf)
        issued = self._qsa_issued.get(layer)
        if issued is not None and issued[0] is selection and issued[1] == tuple(positions):
            # qsa_index 直後の通常経路: GPU 上の packed selection をそのまま使い host 同期を完全に省く
            if n > qk.DECODE_MAX_ROWS:
                # prefill の巨大な packed int32[N, 2052]（~21 MB/層）は消費直後にキャッシュから外して即解放する
                self._qsa_issued.pop(layer, None)
            counts = issued[2]
            if int(counts.min()) < 1 or int(counts.max()) > width - 1:
                raise ValueError("invalid selection: empty, duplicate, or future reference")
            if min(positions) < 0 or max(positions) >= kv_len:
                raise ValueError("KV gather ID out of range")
            sel_mx = issued[0]
            if self.fp8_kernel and qt.dtype == BF and gt.dtype == BF:
                max_c = int(counts.max())
                if k_all is None and qk.supported_decode(n, cfg.kv_heads, group, d):
                    self.route_counts["qsa_flash_decode"] = self.route_counts.get("qsa_flash_decode", 0) + 1
                    return qk.qsa_flash_decode(
                        qt, gt, k_buf, v_buf, vs_buf, vg_buf, sel_mx,
                        k_scale=k_scale, kvh=cfg.kv_heads, grp=group, max_count=max_c,
                    )
                if (k_all is not None and v_all is not None and n * cfg.kv_heads <= 32768
                        and qk.supported_prefill(n, cfg.kv_heads, group, d, max_c)):
                    self.route_counts["qsa_flash_prefill"] = self.route_counts.get("qsa_flash_prefill", 0) + 1
                    return qk.qsa_flash_prefill_bf16(
                        qt, gt, k_all, v_all, sel_mx, counts, kvh=cfg.kv_heads, grp=group, positions=positions,
                    )
            for tile_i, t0 in enumerate(range(0, n, QSA_ATTN_TILE)):
                t1 = min(n, t0 + QSA_ATTN_TILE)
                w_raw = int(counts[t0:t1].max())
                w = _qsa_w_bucket(w_raw, width - 1)
                valid_mx = mx.array(np.arange(w, dtype=np.int64)[None, :] < counts[t0:t1, None])
                ids_mx = mx.where(valid_mx, sel_mx[t0:t1, :w], mx.array(0, dtype=I32))
                qtile = qt[t0:t1].reshape(t1 - t0, cfg.kv_heads, group, d)
                if k_all is not None and v_all is not None:
                    tile_out = _qsa_tile_attn_deq_c(
                        qtile, gt[t0:t1],
                        mx.take(k_all, ids_mx, axis=0),
                        mx.take(v_all, ids_mx, axis=0),
                        valid_mx, inv_sqrt_d,
                    )
                else:
                    tile_out = _qsa_tile_attn_c(
                        qtile,
                        gt[t0:t1],
                        mx.take(k_buf, ids_mx, axis=0),
                        mx.take(v_buf, ids_mx, axis=0),
                        mx.take(vs_buf, ids_mx, axis=0),
                        mx.take(vg_buf, ids_mx, axis=0),
                        valid_mx, scale_arr, inv_sqrt_d,
                    )
                if multi_tile and (tile_i & 3) == 3:
                    mx.eval(tile_out)
                outs.append(tile_out)
        else:
            sel = as_np(selection)
            if sel.dtype != np.int32 or sel.shape != (n, width):
                raise ValueError("selection must be int32[N, width]")
            counts = sel[:, -1].astype(np.int64)
            if bool((counts < 1).any()) or bool((counts > width - 1).any()):
                raise ValueError("invalid selection: empty, duplicate, or future reference")
            body = sel[:, : width - 1].astype(np.int64)
            col = np.arange(width - 1, dtype=np.int64)[None, :]
            valid = col < counts[:, None]
            pos_np = np.array(positions, dtype=np.int64)
            future = valid & (body > pos_np[:, None])
            srt = np.sort(np.where(valid, body, -(col + 1)), axis=1)
            dup = (srt[:, 1:] == srt[:, :-1]) & (srt[:, 1:] >= 0)
            if bool(future.any()) or bool(dup.any()) or bool((valid & (body < 0)).any()):
                raise ValueError("invalid selection: empty, duplicate, or future reference")
            if self.fp8_kernel and qt.dtype == BF and gt.dtype == BF:
                max_c = int(counts.max())
                used_ids = np.where(valid[:, :max_c], body[:, :max_c], 0)
                if int(used_ids.min()) < 0 or int(used_ids.max()) >= kv_len:
                    raise ValueError("KV gather ID out of range")
                if k_all is None and qk.supported_decode(n, cfg.kv_heads, group, d):
                    self.route_counts["qsa_flash_decode"] = self.route_counts.get("qsa_flash_decode", 0) + 1
                    return qk.qsa_flash_decode(
                        qt, gt, k_buf, v_buf, vs_buf, vg_buf, mx.array(sel),
                        k_scale=k_scale, kvh=cfg.kv_heads, grp=group, max_count=max_c,
                    )
                if (k_all is not None and v_all is not None and n * cfg.kv_heads <= 32768
                        and qk.supported_prefill(n, cfg.kv_heads, group, d, max_c)):
                    self.route_counts["qsa_flash_prefill"] = self.route_counts.get("qsa_flash_prefill", 0) + 1
                    return qk.qsa_flash_prefill_bf16(
                        qt, gt, k_all, v_all, mx.array(sel), counts, kvh=cfg.kv_heads, grp=group, positions=positions,
                    )
            for tile_i, t0 in enumerate(range(0, n, QSA_ATTN_TILE)):
                t1 = min(n, t0 + QSA_ATTN_TILE)
                w = int(counts[t0:t1].max())
                ids = np.where(valid[t0:t1, :w], body[t0:t1, :w], 0)
                if int(ids.min()) < 0 or int(ids.max()) >= kv_len:
                    raise ValueError("KV gather ID out of range")
                ids_mx = mx.array(ids.astype(np.int64))
                qtile = qt[t0:t1].reshape(t1 - t0, cfg.kv_heads, group, d)
                if k_all is not None and v_all is not None:
                    tile_out = _qsa_tile_attn_deq_c(
                        qtile, gt[t0:t1],
                        mx.take(k_all, ids_mx, axis=0),
                        mx.take(v_all, ids_mx, axis=0),
                        mx.array(valid[t0:t1, :w]), inv_sqrt_d,
                    )
                else:
                    tile_out = _qsa_tile_attn_c(
                        qtile,
                        gt[t0:t1],
                        mx.take(k_buf, ids_mx, axis=0),
                        mx.take(v_buf, ids_mx, axis=0),
                        mx.take(vs_buf, ids_mx, axis=0),
                        mx.take(vg_buf, ids_mx, axis=0),
                        mx.array(valid[t0:t1, :w]), scale_arr, inv_sqrt_d,
                    )
                if multi_tile and (tile_i & 3) == 3:
                    # prefill の複数 tile 時だけ中間解放のため 4 タイルごとに評価する
                    mx.eval(tile_out)
                outs.append(tile_out)
        return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=0)

    # --- PLE ----------------------------------------------------------------------------

    def async_submit(self, *tensors: TensorHandle) -> None:
        """GPU 計算（shared_expert 等）を非同期投入し、CPU の routing・SSD 並列読込と重ねる（値・順序は不変）。"""
        arrs = [t for t in tensors if isinstance(t, mx.array)]
        if arrs:
            mx.async_eval(*arrs)  # type: ignore[no-untyped-call]

    def _ple_read_pool(self) -> ThreadPoolExecutor:
        return _shared_ple_pool()

    def prefetch_ple_rows(
        self,
        tokens: tuple[int, ...],
        weights: Mapping[str, TensorHandle],
        state: StateHandle,
        cfg: Geometry,
    ) -> int:
        """草案確定直後に 8 層の PLE N-gram 行を背景スレッドで並列 gather＋NaN 検査し、SSD ページフォルトを隠蔽する（値・state 不変）。"""
        if not tokens:
            return 0
        st = check_state(state)
        if len(self._ple_prefetch) > 32:
            self._ple_prefetch.clear()
        pool = self._ple_read_pool()
        submitted = 0
        for layer in cfg.ple_layers:
            table = weights.get(f"layers.{layer}.ple.table")
            if table is None or isinstance(table, mx.array):
                continue
            history = list(_as_list(st.data.get(f"ngram.{layer}.history", [cfg.eos] * (cfg.ngram_size - 1))))
            per_tok: list[tuple[int, ...]] = []
            all_ids_list: list[int] = []
            for t in tokens:
                rows_t, history = ngram_row_ids(cfg, (t,), history)
                flat_t = tuple(int(v) for row in rows_t for v in row)
                per_tok.append(flat_t)
                all_ids_list.extend(flat_t)
            all_key = (id(table), tuple(all_ids_list))
            if all_key in self._ple_prefetch:
                continue
            ids_np = np.asarray(all_ids_list, dtype=np.int64)
            total = len(all_ids_list)
            if total >= 16:
                n_chunks = min(8, total)
                chunks = [c for c in np.array_split(ids_np, n_chunks) if c.size > 0]
                futs = [pool.submit(_gather_ple_u8_checked, table, c) for c in chunks]
            else:
                futs = [pool.submit(_gather_ple_u8_checked, table, ids_np)]
            self._ple_prefetch[all_key] = (futs, 0, total, table)
            if len(tokens) > 1:
                cursor = 0
                for flat_t in per_tok:
                    step = len(flat_t)
                    self._ple_prefetch.setdefault((id(table), flat_t), (futs, cursor, cursor + step, table))
                    cursor += step
            self.ple_prefetch_submitted += 1
            submitted += total
        return submitted

    def ple(self, x: TensorHandle, tokens: tuple[int, ...], weights: Mapping[str, TensorHandle], state: StateHandle,
            layer: int, cfg: Geometry) -> mx.array:
        """PLE の残差加算（参照 ple と同じ式・状態）。N-gram 行は host の表から必要行だけ復元する。"""
        out, _ = self._ple_core(x, tokens, weights, state, layer, cfg, capture=False)
        return out

    def ple_rows_capture(self, x: TensorHandle, tokens: tuple[int, ...], weights: Mapping[str, TensorHandle],
                         state: StateHandle, layer: int, cfg: Geometry) -> tuple[mx.array, list[dict[str, object]]]:
        """spec_state_capture 用の 1-pass PLE: `key_proj`・`value_proj`・N-gram 読込を全行一括 1 回で行い、各位置の状態を採取する。"""
        return self._ple_core(x, tokens, weights, state, layer, cfg, capture=True)

    def _ple_core(self, x: TensorHandle, tokens: tuple[int, ...], weights: Mapping[str, TensorHandle], state: StateHandle,
                  layer: int, cfg: Geometry, *, capture: bool) -> tuple[mx.array, list[dict[str, object]]]:
        """PLE 本体（通常 forward と spec_state_capture 共有。各位置の conv・history 状態は 1 行ずつと bit 一致）。"""
        st = check_state(state)
        h = as_mx(x)
        p = f"layers.{layer}.ple."
        n = h.shape[0]
        if len(tokens) != n or any(type(t) is not int or not 0 <= t < cfg.vocab for t in tokens):
            raise ValueError("invalid PLE token")
        heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram
        hkey = f"ngram.{layer}.history"
        init_history = list(_as_list(st.data.get(hkey, [cfg.eos] * (cfg.ngram_size - 1))))
        rows, new_history = ngram_row_ids(cfg, tokens, init_history)
        st.data[hkey] = new_history
        st.conversation_writes += 1
        ids = np.array(rows, dtype=np.int64).reshape(n * heads)
        table = weights[p + "table"]
        if isinstance(table, mx.array):
            table_rows = self.host_rows(table, ids, "ple table")
            decoded = q.e4m3_decode(table_rows)
        else:
            pref_hit = self._ple_prefetch.pop((id(table), tuple(int(v) for v in ids.tolist())), None)
            if pref_hit is not None and pref_hit[3] is table:
                futs, s0, s1, _tbl = pref_hit
                joined = futs[0].result() if len(futs) == 1 else np.concatenate([f.result() for f in futs], axis=0)
                raw_np = np.ascontiguousarray(joined[s0:s1])
                self.ple_prefetch_hits += 1
            elif ids.size >= 16:
                pool = self._ple_read_pool()
                chunks = [c for c in np.array_split(ids, min(8, int(ids.size))) if c.size > 0]
                futs = [pool.submit(_gather_ple_u8_checked, table, c) for c in chunks]
                raw_np = np.concatenate([f.result() for f in futs], axis=0)
            else:
                raw_np = _gather_ple_u8_checked(table, ids)
            # CPU 側で uint8・NaN 検査済みのため mx.from_fp8 で GPU→CPU 同期を完全に省く
            decoded = mx.from_fp8(mx.array(raw_np), dtype=F32)
        tg_obj = weights[p + "table.global"]
        tg_hit = self._ple_global_cache.get(p)
        if tg_hit is not None and tg_hit[0] is tg_obj:
            table_global = tg_hit[1]
        else:
            table_global = float(as_np(tg_obj).reshape(-1)[0])
            self._ple_global_cache[p] = (tg_obj, table_global)
        emb = (decoded * table_global).reshape(n, -1)
        if emb.shape[1] != cfg.ple_dim:
            raise ValueError("PLE embedding width does not match ple_dim")
        emb_b = _bf(emb)
        key_w = as_mx(weights[p + "key_proj"])
        val_w = as_mx(weights[p + "value_proj"])
        key_raw = mx.matmul(emb_b, key_w.T) if key_w.dtype == BF else _bf(
            self._matmul_f32(emb_b, weights, p + "key_proj", route="fp8_kernel_ple")
        )
        value = mx.matmul(emb_b, val_w.T) if val_w.dtype == BF else _bf(
            self._matmul_f32(emb_b, weights, p + "value_proj", route="fp8_kernel_ple")
        )
        key = _group_rms(key_raw, as_mx(weights[p + "norm_key"]), cfg.hidden, cfg.eps)
        query = _group_rms(h, as_mx(weights[p + "norm_query"]), cfg.hidden, cfg.eps)
        gated, normed = _ple_gated_c(key, query, value, as_mx(weights[p + "norm_conv"]), cfg.streams, cfg.hidden, cfg.eps)
        span = (cfg.ple_conv - 1) * cfg.ngram_size
        ctx = self._state_tensor(st, f"ple.{layer}.conv", (span, cfg.streams * cfg.hidden), BF)
        padded = mx.concatenate([_f(ctx), _f(normed)], axis=0)
        conv_w = self._f32_weight(weights, p + "conv1d.weight")
        h_next = _ple_conv_add_c(h, gated, padded, conv_w, n, cfg.ple_conv, cfg.ngram_size)
        states: list[dict[str, object]] = []
        if capture:
            hist_len = cfg.ngram_size - 1
            cur_hist = list(init_history)
            for t in range(n):
                cur_hist = (cur_hist + [tokens[t]])[-hist_len:]
                states.append({
                    f"ple.{layer}.conv": _bf(padded[t + 1:t + 1 + span]),
                    hkey: list(cur_hist),
                })
        ple_conv_out = _bf(padded[-span:])
        st.data[f"ple.{layer}.conv"] = ple_conv_out
        if n > 8 and not capture:
            self._pending_state_eval.append(ple_conv_out)
        st.conversation_writes += 1
        return h_next, states

    # --- routing・MoE ---------------------------------------------------------------------

    def eval_router_logits(
        self,
        logits: TensorHandle,
        pred_next: TensorHandle | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """router logits（と任意で次層予測 logits）を 1 回の `mx.eval` で確定し、FP32 numpy を返す（重複同期を排除）。"""
        lg_mx = as_mx(logits)
        lg_f32 = _f(lg_mx) if lg_mx.dtype != F32 else lg_mx
        extra = self._pending_state_eval
        if extra:
            self._pending_state_eval = []
        if pred_next is not None:
            pr_mx = as_mx(pred_next)
            pr_f32 = _f(pr_mx) if pr_mx.dtype != F32 else pr_mx
            if extra:
                mx.eval(lg_f32, pr_f32, *extra)
            else:
                mx.eval(lg_f32, pr_f32)
            lg_np = np.array(lg_f32, dtype=np.float32, copy=False)
            pr_np: np.ndarray | None = np.array(pr_f32, dtype=np.float32, copy=False)
        else:
            if extra:
                mx.eval(lg_f32, *extra)
            else:
                mx.eval(lg_f32)
            lg_np = np.array(lg_f32, dtype=np.float32, copy=False)
            pr_np = None
        self._obs_logits_np[id(lg_mx)] = (lg_mx, lg_np)
        return lg_np, pr_np

    def predict_next_router_logits(
        self,
        h: TensorHandle,
        mixed_m: TensorHandle,
        weights: Mapping[str, TensorHandle],
        next_layer: int,
        cfg: Geometry,
    ) -> mx.array:
        """次層（`next_layer`）の先読み用 router logits を `next_layer` 自身の `mlp_hc.norm` を用いた校正済みストリーム平均（CNM）で予測する。

        追加の FP8 重み読込・GPU 同期は 0（20 KB の `mlp_hc.norm` のみ）。推論結果・routing 判定は一切変えない。
        """
        norm_key = f"layers.{next_layer}.mlp_hc.norm"
        gate_key = f"layers.{next_layer}.mlp.gate.weight"
        norm_w = weights.get(norm_key)
        if norm_w is not None:
            h_mx = as_mx(h)
            if h_mx.ndim == 2 and h_mx.shape[1] == cfg.streams * cfg.hidden:
                mm_mx = as_mx(mixed_m)
                use_mm = (
                    mm_mx.dtype == BF and mm_mx.ndim == 2
                    and mm_mx.shape == (h_mx.shape[0], cfg.hidden)
                )
                if (h_mx.dtype == BF and cfg.streams <= 8 and cfg.hidden >= 64 and cfg.hidden % 4 == 0
                        and mx.default_device().type == mx.DeviceType.gpu):
                    cnm = fk.cnm_predict_bf16(
                        h_mx, as_mx(norm_w), streams=cfg.streams, hidden=cfg.hidden, eps=cfg.eps,
                        mixed_m=mm_mx if use_mm else None,
                    )
                else:
                    cnm = _cnm_predict_c(h_mx, as_mx(norm_w), cfg.streams, cfg.hidden, cfg.eps)
                return self.linear(cnm, weights, gate_key)
        return self.linear(mixed_m, weights, gate_key)

    def eval_prefill_route(
        self,
        logits: TensorHandle,
        res_mask: np.ndarray,
        *,
        prefill_cap: int,
        selection: str,
    ) -> Any | None:
        """Metal GPU 上で prefill 1 層の routing（top-10・需要集計・refill）を厳密実行する（非対応・境界時は None）。"""
        from vtrino_engine.backends.mlx import prefill_route_kernel as prk

        lg_mx = as_mx(logits)
        if lg_mx.ndim != 2 or not prk.supported(int(lg_mx.shape[0]), int(lg_mx.shape[1]), lg_mx.dtype, selection):
            return None
        extra = self._pending_state_eval
        if extra:
            self._pending_state_eval = []
        got = prk.run_prefill_route_metal(
            lg_mx,
            res_mask,
            prefill_cap=prefill_cap,
            extra_eval=tuple(extra),
        )
        if got is None:
            return None
        summary, before_i64, topv_f32 = got
        self._obs_top10[id(lg_mx)] = (lg_mx, before_i64, topv_f32, int(lg_mx.shape[1]))
        self.route_counts["prefill_route_gpu"] = self.route_counts.get("prefill_route_gpu", 0) + 1
        return summary

    def eval_verify_route(
        self,
        logits: TensorHandle,
        res_mask_all: mx.array,
        layer: int,
        used: tuple[int, ...],
        *,
        threshold: float,
        token_cap: int,
        layer_cap: int,
        semantics: str,
        count_forced_in_used: bool,
        selection: str,
        pred_next: TensorHandle | None = None,
        threshold_next: float = 0.0,
        pred_cap: int = 5,
        extra_async: tuple[TensorHandle, ...] = (),
    ) -> tuple[Any, list[int]] | None:
        """Metal GPU 上で `block_route`＋次層先読み候補抽出を 1 回の `mx.eval` で完結させる（境界・非対応時は None）。"""
        from vtrino_engine.backends.mlx import block_route_kernel as brk

        lg_mx = as_mx(logits)
        if lg_mx.ndim != 2 or not brk.supported(int(lg_mx.shape[0]), int(lg_mx.shape[1]), lg_mx.dtype, selection):
            return None
        pr_mx = as_mx(pred_next) if pred_next is not None else None
        res_next = res_mask_all[layer + 1] if (pr_mx is not None and layer + 1 < int(res_mask_all.shape[0])) else None
        extra_mx = tuple(t for t in extra_async if isinstance(t, mx.array))
        got = brk.run_block_route_metal(
            lg_mx,
            res_mask_all[layer],
            used,
            threshold=threshold,
            token_cap=token_cap,
            layer_cap=layer_cap,
            semantics=semantics,
            count_forced_in_used=count_forced_in_used,
            pred_logits=pr_mx,
            res_mask_next_mx=res_next,
            threshold_next=threshold_next,
            pred_cap=pred_cap,
            extra_async=extra_mx,
        )
        if got is None:
            return None
        block_route_out, lanes_i64, topv_f32, pred_cands = got
        self._obs_top10[id(lg_mx)] = (lg_mx, lanes_i64, topv_f32, int(lg_mx.shape[1]))
        return block_route_out, pred_cands

    def eval_verify_route_arena(
        self,
        logits: TensorHandle,
        x: TensorHandle,
        slot_table_all: mx.array,
        arena_info: tuple[list[mx.array], int, int, Any],
        layer: int,
        used: tuple[int, ...],
        *,
        shared: TensorHandle,
        stream: TensorHandle,
        injection: TensorHandle | None,
        cfg: Geometry,
        threshold: float,
        token_cap: int,
        layer_cap: int,
        semantics: str,
        count_forced_in_used: bool,
        selection: str,
        pred_next: TensorHandle | None = None,
        threshold_next: float = 0.0,
        pred_cap: int = 5,
    ) -> tuple[Any, list[int], tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, int, int]] | None:
        """統一 Metal アリーナ上で `block_route` → `shared` → GPU 自律常駐 MoE → hit-layer combine を
        ゼロバブル投入し、`out_i32`/`out_f32` のみ先行同期して `(BlockRoute, pred_cands, arena_ctx)` を返す。
        """
        if not self.routed_kernel:
            return None
        from vtrino_engine.backends.mlx import block_route_kernel as brk
        from vtrino_engine.backends.mlx import nvfp4_moe_kernel as nk

        lg_mx = as_mx(logits)
        x_mx = as_mx(x)
        if lg_mx.ndim != 2 or x_mx.ndim != 2 or x_mx.dtype != BF:
            return None
        n, e_dim = int(lg_mx.shape[0]), int(lg_mx.shape[1])
        if not brk.supported(n, e_dim, lg_mx.dtype, selection):
            return None
        chunks16, chunk_shift, slot_stride, lay = arena_info
        inter = lay.w_shapes["gate"][0]
        hidden = lay.w_shapes["down"][0]
        if (
            not nk.supported(n, hidden, inter)
            or hidden % 4 != 0
            or int(x_mx.shape[0]) != n
            or int(x_mx.shape[1]) != hidden
        ):
            return None
        pr_mx = as_mx(pred_next) if pred_next is not None else None
        slot_next = slot_table_all[layer + 1] if (pr_mx is not None and layer + 1 < int(slot_table_all.shape[0])) else None
        launched = brk.launch_block_route_arena_metal(
            lg_mx,
            slot_table_all[layer],
            used,
            threshold=threshold,
            token_cap=token_cap,
            layer_cap=layer_cap,
            semantics=semantics,
            count_forced_in_used=count_forced_in_used,
            pred_logits=pr_mx,
            slot_table_next_mx=slot_next,
            threshold_next=threshold_next,
        )
        if launched is None:
            return None
        out_i32, out_f32, gpu_plan, has_pred, max_p = launched
        sh_mx = as_mx(shared)
        st_mx = as_mx(stream)
        coef_mx = mx.ones((n, cfg.streams), dtype=F32) if injection is None else as_mx(injection)
        x_contig = mx.contiguous(x_mx)
        res_contribs = nk.expert_ffn_weighted_arena_gpu(
            x_contig,
            gpu_plan,
            chunks16,
            lay,
            chunk_shift=chunk_shift,
            slot_stride=slot_stride,
            max_p=max_p,
            max_m=n,
        )
        h_hit_fast = nk.moe_gather_sum_arena_hc_combine(
            res_contribs,
            gpu_plan,
            sh_mx,
            st_mx,
            coef_mx,
            n,
            cfg.streams,
            max_p,
        )
        # CB1: block_route 完了で CPU を即起床 / CB2: shared + 常駐アリーナ MoE + hit combine を隙間 0 で連続投入
        mx.async_eval(out_i32, out_f32, gpu_plan)  # type: ignore[no-untyped-call]
        mx.async_eval(sh_mx, res_contribs, h_hit_fast)  # type: ignore[no-untyped-call]
        mx.eval(out_i32, out_f32)
        got = brk.parse_block_route_outputs(out_i32, out_f32, n, has_pred=has_pred, pred_cap=pred_cap)
        if got is None:
            return None
        block_route_out, lanes_i64, topv_f32, pred_cands = got
        self._obs_top10[id(lg_mx)] = (lg_mx, lanes_i64, topv_f32, e_dim)
        arena_ctx = (gpu_plan, res_contribs, h_hit_fast, sh_mx, st_mx, coef_mx, n, max_p)
        return block_route_out, pred_cands, arena_ctx

    def record_arena_hit(self) -> None:
        """GPU 自律アリーナ hit 層（CPU MoE 準備 0・GPU バブル 0）の統計を計上する。"""
        self.route_counts["nvfp4_routed_arena_hit"] = self.route_counts.get("nvfp4_routed_arena_hit", 0) + 1

    def finish_arena_miss_combine(
        self,
        x: TensorHandle,
        route: Route,
        miss_experts: frozenset[int],
        experts: Any,
        arena_ctx: tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, int, int],
        *,
        cfg: Geometry,
    ) -> mx.array:
        """miss 層向け: 既に GPU で進行・完了済みの常駐 `res_contribs` に、遅延ロードした欠損 1〜数 expert だけを
        アリーナから追加計算し、logical ID 昇順 r=0..9 で厳密合算＋shared＋hc_combine を 1 起動完結する。
        """
        from vtrino_engine.backends.mlx import nvfp4_moe_kernel as nk

        gpu_plan, res_contribs, _h_hit_fast, sh_mx, st_mx, coef_mx, n, max_p = arena_ctx
        ids_l: list[list[int]] = np.asarray(route.ids, dtype=np.int64).tolist()
        ws_l: list[list[float]] = np.asarray(route.weights, dtype=np.float32).tolist()
        miss_by_exp: dict[int, list[tuple[int, int, float]]] = {}
        for j in range(n):
            row_i = ids_l[j]
            if miss_experts.isdisjoint(row_i):
                continue
            # logical ID 昇順（gpu_plan の pair_to_res と完全一致）で欠損対だけを抽出
            pairs = sorted(zip(row_i, ws_l[j], strict=True))
            for r, (eid, wv) in enumerate(pairs):
                if eid in miss_experts:
                    miss_by_exp.setdefault(eid, []).append((j, r, wv))
        self.route_counts["nvfp4_routed_arena_miss"] = self.route_counts.get("nvfp4_routed_arena_miss", 0) + 1
        if not miss_by_exp:
            return nk.moe_gather_sum_arena_miss_hc_combine(
                res_contribs,
                res_contribs,
                gpu_plan,
                mx.zeros((n * 10,), dtype=mx.uint32),
                sh_mx,
                st_mx,
                coef_mx,
                n,
                cfg.streams,
                max_p,
            )
        pool = experts.pool
        u_eids = np.array(sorted(miss_by_exp.keys()), dtype=np.int64)
        u_aidxs = pool.arena_slots_of(experts.layer, u_eids, trusted=True)
        # reserve 中に新チャンクが増設された可能性に備えて最新 chunks16 を取得
        fresh_info = pool.arena_info()
        if fresh_info is None:
            raise BlockError("BLOCK arena pool unexpectedly unavailable during miss combine")
        chunks16, chunk_shift, slot_stride, lay = fresh_info
        k_miss = int(u_eids.size)
        m_miss = sum(len(v) for v in miss_by_exp.values())
        max_m_miss = max(len(v) for v in miss_by_exp.values())
        mplan = np.zeros(3 + 4 * max_p, dtype=np.uint32)
        mplan[0] = k_miss
        mplan[2:2 + k_miss] = u_aidxs.astype(np.uint32, copy=False)
        miss_pair_idx = np.zeros(n * 10, dtype=np.uint32)
        offs_base = 2 + max_p
        tok_base = 3 + 2 * max_p
        rw_base = 3 + 3 * max_p
        cur = 0
        for gi, eid in enumerate(u_eids.tolist()):
            mplan[offs_base + gi] = cur
            for j, r, wv in miss_by_exp[eid]:
                mplan[tok_base + cur] = j
                mplan[rw_base + cur] = int(np.float32(wv).view(np.uint32))
                miss_pair_idx[j * 10 + r] = cur
                cur += 1
        mplan[offs_base + k_miss] = cur
        x_contig = mx.contiguous(as_mx(x))
        miss_contribs = nk.expert_ffn_weighted_arena_gpu(
            x_contig,
            mx.array(mplan),
            chunks16,
            lay,
            chunk_shift=chunk_shift,
            slot_stride=slot_stride,
            max_p=max_p,
            max_m=max_m_miss,
            k_dispatch=k_miss,
            out_rows=m_miss,
        )
        return nk.moe_gather_sum_arena_miss_hc_combine(
            res_contribs,
            miss_contribs,
            gpu_plan,
            mx.array(miss_pair_idx),
            sh_mx,
            st_mx,
            coef_mx,
            n,
            cfg.streams,
            max_p,
        )

    def clear_observed_logits(self) -> None:
        """forward 末の観測処理後に router logits の numpy キャッシュを解放する。"""
        from vtrino_engine.backends.mlx.dynamic_route import clear_prefill_top10

        self._obs_logits_np.clear()
        self._obs_top10.clear()
        self._pending_state_eval.clear()
        clear_prefill_top10()

    def observe(self, logits: TensorHandle) -> tuple[tuple[float, ...], ...]:
        """mask 前 logits の上位 10（同点は ID 昇順）だけを FP64 softmax して token ごとの質量にする（host の FP64）。"""
        a = as_np(logits).astype(np.float64)
        if a.ndim != 2 or a.shape[1] < 10:
            raise ValueError("observe requires [N,E] with E>=10")
        mass = _top10_mass_fp64(a)
        return tuple(tuple(float(v) for v in row) for row in mass.tolist())

    def observe_logits_defer(self, logits: TensorHandle) -> mx.array:
        """forward 中の層ごとの GPU 同期と Python float 化を避け、logits 参照だけを forward 末の `_flush_observe` へ遅延する。"""
        a = as_mx(logits)
        if a.ndim != 2 or a.shape[1] < 10:
            raise ValueError("observe requires [N,E] with E>=10")
        return a

    def observe_mass_sum(self, logits: TensorHandle) -> tuple[str, mx.array]:
        """prefill（N>8）用: forward 末で `[1, E]` FP64 へ直接集計するための遅延印（500 MB 中間確保と重複同期を防ぐ）。"""
        a = as_mx(logits)
        if a.ndim != 2 or a.shape[1] < 10:
            raise ValueError("observe requires [N,E] with E>=10")
        return ("sum", a)

    def _resolve_obs_np(self, item: Any) -> np.ndarray:
        hit = self._obs_logits_np.get(id(item))
        if hit is not None and hit[0] is item:
            return hit[1]
        return as_np(item)

    def observe_stack_host_array(self, items: list[Any]) -> np.ndarray:
        """forward 末に全層分の遅延 logits から正確な FP64 top-10 mass（`[L, N, E]` または prefill 集計 `[L, 1, E]`）を一括計算する。"""
        if not items:
            return np.empty((0, 0, 0), dtype=np.float64)
        if isinstance(items[0], tuple) and len(items[0]) == 2 and items[0][0] == "sum":
            # prefill 集約経路: 各層を [1, E] FP64 へ直接加算（[L, N, E] の巨大確保と重複 top-10 探索を避ける）
            from vtrino_engine.backends.mlx.dynamic_route import pop_prefill_top10

            l_cnt = len(items)
            first_lg = items[0][1]
            pf_first_hit = self._obs_top10.get(id(first_lg))
            if pf_first_hit is not None and pf_first_hit[0] is first_lg:
                e_dim = pf_first_hit[3]
                first_np: np.ndarray | None = None
            else:
                first_np = self._resolve_obs_np(first_lg)
                e_dim = int(first_np.shape[1])
            out = np.zeros((l_cnt, 1, e_dim), dtype=np.float64)
            for idx, (_tag, lg) in enumerate(items):
                pf_hit = self._obs_top10.get(id(lg))
                if pf_hit is not None and pf_hit[0] is lg:
                    top, tv = pf_hit[1], pf_hit[2]
                    vals = tv.astype(np.float64, copy=False)
                else:
                    arr = first_np if (idx == 0 and first_np is not None) else self._resolve_obs_np(lg)
                    cached = pop_prefill_top10(arr)
                    if cached is not None:
                        top, tv = cached
                        vals = tv.astype(np.float64, copy=False)
                    else:
                        if arr.dtype not in (np.float32, np.float64):
                            arr = arr.astype(np.float64)
                        if not np.isfinite(arr).all():
                            raise ValueError("observe logits must be finite")
                        top = _top10_stable_nd(arr)
                        vals = np.take_along_axis(arr, top, axis=-1).astype(np.float64, copy=False)
                e = np.exp(vals - vals.max(axis=-1, keepdims=True))
                probs = e / e.sum(axis=-1, keepdims=True)
                out[idx, 0] = np.bincount(top.reshape(-1), weights=probs.reshape(-1), minlength=e_dim)
            return out
        # verify / decode 経路: Metal GPU block_route で既に確定済みの top-10 (lanes, topv) を優先利用し、
        # フォールバック層のみキャッシュ済み numpy logits から計算（余分な GPU 同期ゼロ）
        if self._obs_top10:
            hits_top: list[tuple[np.ndarray, np.ndarray, int] | None] = []
            n_hits = 0
            for it in items:
                entry = self._obs_top10.get(id(it))
                if entry is not None and entry[0] is it:
                    hits_top.append((entry[1], entry[2], entry[3]))
                    n_hits += 1
                else:
                    hits_top.append(None)
            if n_hits == len(items):
                first_hit = hits_top[0]
                assert first_hit is not None
                e_dim = first_hit[2]
                lanes_s = np.stack([h[0] for h in hits_top if h is not None], axis=0)
                vals_64 = np.stack([h[1] for h in hits_top if h is not None], axis=0).astype(np.float64)
                e_exp = np.exp(vals_64 - vals_64[..., :1])
                probs_64 = e_exp / e_exp.sum(axis=-1, keepdims=True)
                out = np.zeros(lanes_s.shape[:-1] + (e_dim,), dtype=np.float64)
                np.put_along_axis(out, lanes_s, probs_64, axis=-1)
                return out
            if n_hits > 0:
                first_hit = next(h for h in hits_top if h is not None)
                n_tok, e_dim = int(first_hit[0].shape[0]), first_hit[2]
                out = np.zeros((len(items), n_tok, e_dim), dtype=np.float64)
                for idx, (it, hit) in enumerate(zip(items, hits_top, strict=True)):
                    if hit is not None:
                        lanes_l, topv_l, _ = hit
                        v64 = topv_l.astype(np.float64)
                        e_exp = np.exp(v64 - v64[:, :1])
                        p64 = e_exp / e_exp.sum(axis=-1, keepdims=True)
                        np.put_along_axis(out[idx], lanes_l, p64, axis=-1)
                    else:
                        arr = self._resolve_obs_np(it)
                        a64 = arr.astype(np.float64, copy=False)
                        if not np.isfinite(a64).all():
                            raise ValueError("observe logits must be finite")
                        out[idx] = _top10_mass_fp64(a64)
                return out
        # 既に eval 済みの numpy logits を [L, N, E] に束ね、FP32 のまま順序決定後に上位 10 のみ FP64 化
        mats = [self._resolve_obs_np(it) for it in items]
        stacked = np.stack(mats, axis=0)
        if stacked.dtype not in (np.float32, np.float64):
            stacked = stacked.astype(np.float64)
        if not np.isfinite(stacked).all():
            raise ValueError("observe logits must be finite")
        return _top10_mass_fp64(stacked)

    def observe_stack_host(self, items: list[Any]) -> list[np.ndarray]:
        """`observe_stack_host_array` の層リスト版（`TwoPhasePool.observe` 互換）。"""
        if not items:
            return []
        return list(self.observe_stack_host_array(items))

    def logits_stack_host(self, logits: list[Any]) -> list[np.ndarray]:
        """層ごとの router logits を FP32 numpy リストとして返す（キャッシュ済みの eval 結果を再利用）。"""
        return [self._resolve_obs_np(lg).astype(np.float32, copy=False) for lg in logits]

    def route(self, logits: TensorHandle, allowed: tuple[int, ...]) -> Route:
        """許可集合の中から上位 10（同点は ID 昇順）を選び、その 10 個だけで softmax する（FP32）。"""
        a = _f(as_mx(logits))
        if a.ndim != 2 or len(set(allowed)) != len(allowed) or len(allowed) < 10:
            raise ValueError("allowed set must have 10 or more unique entries")
        if any(type(i) is not int or not 0 <= i < a.shape[1] for i in allowed):
            raise ValueError("allowed set ID out of range")
        order = mx.array(np.array(sorted(allowed), dtype=np.int64))
        sub = mx.take(a, order, axis=1)
        pick = mx.argsort(_desc_key(sub), axis=-1)[:, :10]
        ids = mx.take(order, pick)
        weights = mx.softmax(mx.take_along_axis(a, ids, axis=1), axis=-1, precise=True)
        return Route(ids, weights)

    def _dequant_proj(self, data: np.ndarray, block: np.ndarray, global_: float) -> mx.array:
        """配布 NVFP4 の1射影を BF16 [O, I] に復元する（mx.dequantize が nvfp4 の nibble・scale・global を読む）。"""
        w, s, g = q.routed_projection(data, block, global_)
        return mx.dequantize(w, s, None, group_size=q.GROUP_FP4, bits=4, mode="nvfp4", global_scale=g, dtype=BF)

    def _routed_proj(self, x: mx.array, w: Mapping[str, Any], proj: str) -> mx.array:
        """1射影: BF16 復元した重みで BF16 の matmul（参照 packed_linear と同じ丸め）。"""
        data = as_np(w[proj])
        block = as_np(w[proj + ".scale"])
        gl = as_np(w[proj + ".global"]).reshape(-1)
        if gl.size != 1 or not float(gl[0]) > 0:
            raise ValueError("NVFP4 global must be a positive FP32 scalar")
        wb = self._dequant_proj(data, block, float(gl[0]))
        return _bf(mx.matmul(x, wb.T))

    def routed_moe(self, x: TensorHandle, route: Route, experts: Mapping[int, Mapping[str, TensorHandle]] | ResidentLayer,
                   expert_map: Mapping[int, int]) -> mx.array:
        """logical ID を slot へ写して選ばれた expert だけを NVFP4 W4A16 で計算し、logical ID 昇順の FP32 で加算する。

        `experts` が常駐の層（`ResidentLayer`）なら MLX 常駐の置き場から `gather_qmm(mode="nvfp4")` で計算する
        （置き場の block ごとに 1 回ずつ。expert_map は恒等でなければ BLOCK）。それ以外は従来の経路（配布 dict）。
        """
        return self._routed_moe_impl(x, route, experts, expert_map)

    def routed_moe_split(
        self,
        x: TensorHandle,
        route: Route,
        experts: Mapping[int, Mapping[str, TensorHandle]] | ResidentLayer,
        expert_map: Mapping[int, int],
        *,
        pending_experts: frozenset[int],
        finish_pending: Callable[[], None],
        extra_async: tuple[TensorHandle, ...] = (),
        on_after_resident_submit: Callable[[], None] | None = None,
    ) -> mx.array:
        """常駐 expert 群（＋`extra_async`）を Metal GPU へ非同期先行投入し、裏で走る欠損 SSD 読込の完了後に残りを計算して合算する。

        全 `(token, rank)` 寄与を元の logical ID 昇順 `(n, 10)` へ戻してから FP32 加算するため、同期実行と bit 一致する。
        """
        if not pending_experts:
            finish_pending()
            out = self._routed_moe_impl(x, route, experts, expert_map)
            if on_after_resident_submit is not None:
                on_after_resident_submit()
            return out
        return self._routed_moe_impl(
            x,
            route,
            experts,
            expert_map,
            pending_experts=pending_experts,
            finish_pending=finish_pending,
            extra_async=extra_async,
            on_after_resident_submit=on_after_resident_submit,
        )

    def routed_moe_split_combine(
        self,
        x: TensorHandle,
        route: Route,
        experts: Mapping[int, Mapping[str, TensorHandle]] | ResidentLayer,
        expert_map: Mapping[int, int],
        *,
        shared: TensorHandle,
        stream: TensorHandle,
        injection: TensorHandle | None,
        cfg: Geometry,
        pending_experts: frozenset[int] = frozenset(),
        finish_pending: Callable[[], None] | None = None,
        extra_async: tuple[TensorHandle, ...] = (),
        on_after_resident_submit: Callable[[], None] | None = None,
        trusted: bool = False,
    ) -> mx.array:
        """`routed_moe(_split)` + `add(routed, shared)` + `hc_combine(stream, moe, injection)` を 1 カーネル融合で実行する（bit 一致）。"""
        s_mx = as_mx(stream)
        sh_mx = as_mx(shared)
        n = int(s_mx.shape[0])
        coef = mx.ones((n, cfg.streams), dtype=F32) if injection is None else as_mx(injection)
        hc_fuse = (sh_mx, s_mx, coef, cfg.streams)
        if not pending_experts:
            if finish_pending is not None:
                finish_pending()
            out = self._routed_moe_impl(x, route, experts, expert_map, hc_fuse=hc_fuse, trusted=trusted)
            if on_after_resident_submit is not None:
                on_after_resident_submit()
            return out
        return self._routed_moe_impl(
            x,
            route,
            experts,
            expert_map,
            pending_experts=pending_experts,
            finish_pending=finish_pending,
            extra_async=extra_async,
            on_after_resident_submit=on_after_resident_submit,
            hc_fuse=hc_fuse,
            trusted=trusted,
        )

    def _routed_moe_impl(
        self,
        x: TensorHandle,
        route: Route,
        experts: Mapping[int, Mapping[str, TensorHandle]] | ResidentLayer,
        expert_map: Mapping[int, int],
        *,
        pending_experts: frozenset[int] = frozenset(),
        finish_pending: Callable[[], None] | None = None,
        extra_async: tuple[TensorHandle, ...] = (),
        on_after_resident_submit: Callable[[], None] | None = None,
        hc_fuse: tuple[mx.array, mx.array, mx.array, int] | None = None,
        trusted: bool = False,
    ) -> mx.array:
        a = as_mx(x)
        ids = as_np(route.ids)
        rw = as_np(route.weights)
        n = a.shape[0]
        if not trusted:
            if ids.dtype != np.int64 or ids.shape != (n, 10) or rw.shape != ids.shape or rw.dtype != np.float32:
                raise ValueError("invalid route dtype/shape")
            if bool((rw < 0).any()):
                raise ValueError("route weights are not normalized")
            rw_sum = rw.sum(axis=-1)
            if not bool(((rw_sum >= 1.0 - 1e-6) & (rw_sum <= 1.0 + 1e-6)).all()):
                raise ValueError("route weights are not normalized")
        if isinstance(experts, (ResidentLayer, MLXDynamicLayer)):
            return self._routed_moe_resident(
                a, ids, rw, experts, expert_map,
                pending_experts=pending_experts, finish_pending=finish_pending,
                extra_async=extra_async, on_after_resident_submit=on_after_resident_submit,
                hc_fuse=hc_fuse, trusted=trusted,
            )
        if finish_pending is not None:
            if extra_async:
                self.async_submit(*extra_async)
            if on_after_resident_submit is not None:
                on_after_resident_submit()
            finish_pending()
        chosen = sorted({int(v) for v in ids.reshape(-1).tolist()})
        for e in chosen:
            if e not in expert_map or expert_map[e] not in experts or expert_map[e] < 0:
                raise ValueError("expert_map/slot missing")
        if len({expert_map[e] for e in chosen}) != len(chosen):
            raise ValueError("slot alias")
        out = mx.zeros((n, a.shape[1]), dtype=F32)
        for e in chosen:
            mask = ids == e
            rows = np.nonzero(mask.any(axis=1))[0]
            weight = (rw * mask.astype(np.float32)).sum(axis=1)[rows].astype(np.float32)
            w = experts[expert_map[e]]
            xr = mx.take(a, mx.array(rows.astype(np.int64)), axis=0)
            gate = self._routed_proj(xr, w, "gate")
            up = self._routed_proj(xr, w, "up")
            mixed = _bf(_f(_bf(_silu(_f(gate)))) * _f(up))
            down = self._routed_proj(mixed, w, "down")
            contrib = _f(down) * mx.array(weight)[:, None]
            out = out.at[mx.array(rows.astype(np.int64))].add(contrib)
        routed_bf = _bf(out)
        if hc_fuse is not None:
            sh_mx, s_mx, coef, _streams = hc_fuse
            return _hc_combine_c(s_mx, _bf(_f(routed_bf) + _f(sh_mx)), coef)
        return routed_bf

    def _check_nk_blob(self, first_blk: Any) -> tuple[bool, bool]:
        """`first_blk` が NVFP4 融合カーネル（および 1-blob 経路）に対応するか判定して `(use_nk, has_blob)` を返す。"""
        if first_blk is None:
            raise BlockError("BLOCK resident block is empty (pool miss)")
        if first_blk.blob is not None and first_blk.blob_layout is not None:
            lay0 = first_blk.blob_layout
            inter_dim = lay0.w_shapes["gate"][0]
            hidden_dim = lay0.w_shapes["down"][0]
            ok = (
                nk.supported(1, hidden_dim, inter_dim)
                and lay0.w_shapes["gate"][1] * 8 == hidden_dim
                and lay0.w_shapes["down"][1] * 8 == inter_dim
            )
            return ok, ok
        inter_dim = int(first_blk.w["gate"].shape[1])
        hidden_dim = int(first_blk.w["down"].shape[1])
        return nk.supported(1, hidden_dim, inter_dim), False

    def _dispatch_nk_subset(
        self,
        a_contig: mx.array,
        slots: np.ndarray,
        orig_idx: np.ndarray,
        tok_all: np.ndarray,
        rw_all: np.ndarray,
        blocks_list: list[Any],
        *,
        has_blob: bool,
        contribs: list[mx.array],
        out_order_parts: list[np.ndarray],
        arena_info: tuple[list[mx.array], int, int, Any] | None = None,
    ) -> None:
        """指定サブセットの `(token, rank)` 対を slot 単位に束ね、NVFP4 融合カーネル（or big_spans GEMM）へ投入する。"""
        if slots.size == 0:
            return
        order_s = np.argsort(slots, kind="stable")
        slots_s = slots[order_s]
        orig_s = orig_idx[order_s]
        tok_np = tok_all[order_s]
        rw_np = rw_all[order_s]
        slots_list = slots_s.tolist()
        max_k_m = nk.MAX_TOKENS
        singles: list[int] = []
        multi: list[tuple[int, int]] = []
        big_spans: list[tuple[int, int]] = []
        n_groups = 0
        s0 = 0
        total_s = len(slots_list)
        max_m_all = 0
        offs_all: list[int] = [0]
        blks_all: list[Any] = []
        while s0 < total_s:
            cur = slots_list[s0]
            s1 = s0 + 1
            while s1 < total_s and slots_list[s1] == cur:
                s1 += 1
            m_e = s1 - s0
            max_m_all = max(max_m_all, m_e)
            if has_blob:
                blk = blocks_list[cur]
                if blk is None:
                    raise BlockError("BLOCK resident block is empty (pool miss)")
                blks_all.append(blk)
                offs_all.append(s1)
            if m_e == 1:
                singles.append(s0)
            elif m_e <= max_k_m:
                multi.append((s0, s1))
            else:
                big_spans.append((s0, s1))
            n_groups += 1
            s0 = s1
        use_arena_batch = (
            has_blob
            and arena_info is not None
            and bool(blks_all)
            and blks_all[0].arena_idx >= 0
        )
        n_m1_batches = 0
        n_var = 0
        n_blob_batches = 0
        if use_arena_batch and arena_info is not None:
            chunks16, chunk_shift, slot_stride, lay_a = arena_info
            if not big_spans and max_m_all <= 4:
                a_idxs = [int(blk.arena_idx) for blk in blks_all]
                if total_s == n_groups:
                    contribs.append(nk.expert_ffn_weighted_arena_m1(
                        a_contig, mx.array(tok_np), mx.array(rw_np), mx.array(a_idxs, dtype=mx.uint32),
                        chunks16, lay_a, chunk_shift=chunk_shift, slot_stride=slot_stride,
                    ))
                    n_m1_batches += 1
                else:
                    meta_gu, meta_dn = _pack_arena_var_meta(offs_all, 0, a_idxs, tok_np, rw_np)
                    contribs.append(nk.expert_ffn_weighted_arena_var_batch(
                        a_contig, meta_gu, meta_dn, chunks16, lay_a,
                        chunk_shift=chunk_shift, slot_stride=slot_stride,
                        k_exp=n_groups, m_tot=total_s, max_m=max_m_all,
                    ))
                    n_var += 1
                out_order_parts.append(orig_s)
                n_blob_batches += 1
                singles = []
                multi = []
            if singles:
                g_arr = np.asarray(singles, dtype=np.intp)
                a_idxs_s: list[int] = []
                for idx in singles:
                    blk = blocks_list[slots_list[idx]]
                    if blk is None:
                        raise BlockError("BLOCK resident block is empty (pool miss)")
                    a_idxs_s.append(int(blk.arena_idx))
                contribs.append(nk.expert_ffn_weighted_arena_m1(
                    a_contig, mx.array(tok_np[g_arr]), mx.array(rw_np[g_arr]),
                    mx.array(a_idxs_s, dtype=mx.uint32),
                    chunks16, lay_a, chunk_shift=chunk_shift, slot_stride=slot_stride,
                ))
                out_order_parts.append(orig_s[g_arr])
                n_m1_batches += 1
                n_blob_batches += 1
            if multi:
                multi_le4 = [sp for sp in multi if sp[1] - sp[0] <= 4]
                multi_gt4 = [sp for sp in multi if sp[1] - sp[0] > 4]
                for bucket in (multi_le4, multi_gt4):
                    if not bucket:
                        continue
                    a_idxs_m: list[int] = []
                    offs_m_a: list[int] = [0]
                    tok_parts_a: list[np.ndarray] = []
                    rw_parts_a: list[np.ndarray] = []
                    max_m = 1
                    for s0, s1 in bucket:
                        blk = blocks_list[slots_list[s0]]
                        if blk is None:
                            raise BlockError("BLOCK resident block is empty (pool miss)")
                        a_idxs_m.append(int(blk.arena_idx))
                        m_e = s1 - s0
                        max_m = max(max_m, m_e)
                        offs_m_a.append(offs_m_a[-1] + m_e)
                        tok_parts_a.append(tok_np[s0:s1])
                        rw_parts_a.append(rw_np[s0:s1])
                        out_order_parts.append(orig_s[s0:s1])
                    meta_gu_m, meta_dn_m = _pack_arena_var_meta(
                        offs_m_a, 0, a_idxs_m,
                        tok_parts_a[0] if len(tok_parts_a) == 1 else np.concatenate(tok_parts_a),
                        rw_parts_a[0] if len(rw_parts_a) == 1 else np.concatenate(rw_parts_a),
                    )
                    contribs.append(nk.expert_ffn_weighted_arena_var_batch(
                        a_contig, meta_gu_m, meta_dn_m, chunks16, lay_a,
                        chunk_shift=chunk_shift, slot_stride=slot_stride,
                        k_exp=len(a_idxs_m), m_tot=offs_m_a[-1], max_m=max_m,
                    ))
                    n_var += 1
                    n_blob_batches += 1
        elif has_blob:
            if not big_spans and max_m_all <= 4:
                # 高速連続スライス経路（B≤4 層の 100%）: n_groups≤28 は 1 起動、29..40 も 2 スライス起動（結合ゼロ）
                max_exp = nk.BLOB_MULTI_EXP
                for g0 in range(0, n_groups, max_exp):
                    g1 = min(n_groups, g0 + max_exp)
                    p0, p1 = offs_all[g0], offs_all[g1]
                    m_chunk = p1 - p0
                    k_chunk = g1 - g0
                    blks_c = blks_all if (g0 == 0 and g1 == n_groups) else blks_all[g0:g1]
                    tok_c = tok_np if (p0 == 0 and p1 == total_s) else tok_np[p0:p1]
                    rw_c = rw_np if (p0 == 0 and p1 == total_s) else rw_np[p0:p1]
                    orig_c = orig_s if (p0 == 0 and p1 == total_s) else orig_s[p0:p1]
                    if m_chunk == k_chunk:
                        contribs.append(nk.expert_ffn_weighted_blob_m1(
                            a_contig, mx.array(tok_c), mx.array(rw_c), blks_c))
                        n_m1_batches += 1
                    else:
                        if g0 == 0 and g1 == n_groups:
                            max_m_c = max_m_all
                            offs_c = offs_all
                        else:
                            offs_c = offs_all[g0:g1 + 1]
                            max_m_c = max(offs_c[i + 1] - offs_c[i] for i in range(k_chunk))
                        meta_gu, meta_dn = _pack_blob_meta(offs_c, p0, tok_c, rw_c)
                        contribs.append(nk.expert_ffn_weighted_blob_batch(
                            a_contig, None, None, None, blks_c,
                            max_m=max_m_c, meta_gu_u32=meta_gu, meta_dn_u32=meta_dn, m_tot=m_chunk,
                        ))
                        n_var += 1
                    out_order_parts.append(orig_c)
                    n_blob_batches += 1
                singles = []
                multi = []
            for pos in range(0, len(singles), nk.BLOB_MULTI_EXP):
                group = singles[pos:pos + nk.BLOB_MULTI_EXP]
                blk_list = [blocks_list[slots_list[idx]] for idx in group]
                if any(blk is None for blk in blk_list):
                    raise BlockError("BLOCK resident block is empty (pool miss)")
                g_arr = np.asarray(group, dtype=np.intp)
                contribs.append(nk.expert_ffn_weighted_blob_m1(
                    a_contig, mx.array(tok_np[g_arr]), mx.array(rw_np[g_arr]), blk_list))
                out_order_parts.append(orig_s[g_arr])
                n_m1_batches += 1
                n_blob_batches += 1
            if multi:
                multi.sort(key=lambda sp: sp[1] - sp[0])
                for pos in range(0, len(multi), nk.BLOB_MULTI_EXP):
                    chunk = multi[pos:pos + nk.BLOB_MULTI_EXP]
                    blks_m: list[Any] = []
                    offs_m: list[int] = [0]
                    tok_parts: list[np.ndarray] = []
                    rw_parts: list[np.ndarray] = []
                    max_m = 1
                    for s0, s1 in chunk:
                        blk = blocks_list[slots_list[s0]]
                        if blk is None:
                            raise BlockError("BLOCK resident block is empty (pool miss)")
                        blks_m.append(blk)
                        m_e = s1 - s0
                        max_m = max(max_m, m_e)
                        offs_m.append(offs_m[-1] + m_e)
                        tok_parts.append(tok_np[s0:s1])
                        rw_parts.append(rw_np[s0:s1])
                        out_order_parts.append(orig_s[s0:s1])
                    meta_gu_m, meta_dn_m = _pack_blob_meta(
                        offs_m, 0, np.concatenate(tok_parts), np.concatenate(rw_parts),
                    )
                    contribs.append(nk.expert_ffn_weighted_blob_batch(
                        a_contig,
                        None,
                        None,
                        None,
                        blks_m,
                        max_m=max_m,
                        meta_gu_u32=meta_gu_m,
                        meta_dn_u32=meta_dn_m,
                        m_tot=offs_m[-1],
                    ))
                    n_var += 1
                    n_blob_batches += 1
        else:
            n_x5 = len(singles) // nk.MULTI_EXP
            for g_idx in range(n_x5):
                group = singles[g_idx * nk.MULTI_EXP:(g_idx + 1) * nk.MULTI_EXP]
                blk_list = [blocks_list[int(slots_s[idx])] for idx in group]
                if any(blk is None for blk in blk_list):
                    raise BlockError("BLOCK resident block is empty (pool miss)")
                blk5 = (blk_list[0], blk_list[1], blk_list[2], blk_list[3], blk_list[4])
                g_arr = np.asarray(group, dtype=np.intp)
                contribs.append(nk.expert_ffn_weighted_x5(
                    a_contig, mx.array(tok_np[g_arr]), mx.array(rw_np[g_arr]), blk5))
                out_order_parts.append(orig_s[g_arr])
            n_m1_batches = n_x5
            rem_spans: list[tuple[int, int]] = [(idx, idx + 1) for idx in singles[n_x5 * nk.MULTI_EXP:]]
            if multi:
                multi.sort(key=lambda sp: sp[1] - sp[0])
                rem_spans.extend(multi)
            for pos in range(0, len(rem_spans), nk.MULTI_EXP):
                chunk = rem_spans[pos:pos + nk.MULTI_EXP]
                if len(chunk) == 1:
                    s0, s1 = chunk[0]
                    blk = blocks_list[int(slots_s[s0])]
                    if blk is None:
                        raise BlockError("BLOCK resident block is empty (pool miss)")
                    contribs.append(nk.expert_ffn_weighted(
                        a_contig, mx.array(tok_np[s0:s1]), mx.array(rw_np[s0:s1]), blk))
                    out_order_parts.append(orig_s[s0:s1])
                else:
                    blks_c = []
                    offs_c = [0]
                    tok_parts = []
                    rw_parts = []
                    max_m = 1
                    for s0, s1 in chunk:
                        blk = blocks_list[int(slots_s[s0])]
                        if blk is None:
                            raise BlockError("BLOCK resident block is empty (pool miss)")
                        blks_c.append(blk)
                        m_e = s1 - s0
                        max_m = max(max_m, m_e)
                        offs_c.append(offs_c[-1] + m_e)
                        tok_parts.append(tok_np[s0:s1])
                        rw_parts.append(rw_np[s0:s1])
                        out_order_parts.append(orig_s[s0:s1])
                    contribs.append(nk.expert_ffn_weighted_batch(
                        a_contig,
                        mx.array(np.concatenate(tok_parts)),
                        mx.array(np.concatenate(rw_parts)),
                        mx.array(np.asarray(offs_c, dtype=np.uint32)),
                        blks_c,
                        max_m=max_m,
                    ))
                    n_var += 1
        n_blob_gemm_batches = 0
        rem_big_spans = big_spans
        if big_spans and has_blob and blks_all:
            lay0 = blks_all[0].blob_layout
            if lay0 is not None and nk.supported_blob_gemm(lay0.w_shapes["down"][0], lay0.w_shapes["gate"][0]):
                gemm_spans: list[tuple[int, int]] = []
                huge_spans: list[tuple[int, int]] = []
                for sp in big_spans:
                    if sp[1] - sp[0] <= nk.BLOB_GEMM_MAX_M:
                        gemm_spans.append(sp)
                    else:
                        huge_spans.append(sp)
                rem_big_spans = huge_spans
                gi = 0
                n_gemm = len(gemm_spans)
                if use_arena_batch and arena_info is not None:
                    chunks16, chunk_shift, slot_stride, lay_a = arena_info
                    while gi < n_gemm:
                        a_idxs_g: list[int] = []
                        offs_g: list[int] = [0]
                        tok_g: list[np.ndarray] = []
                        rw_g: list[np.ndarray] = []
                        m_acc = 0
                        while gi < n_gemm:
                            s0, s1 = gemm_spans[gi]
                            m_e = s1 - s0
                            if a_idxs_g and m_acc + m_e > 32768:
                                break
                            blk = blocks_list[slots_list[s0]]
                            if blk is None:
                                raise BlockError("BLOCK resident block is empty (pool miss)")
                            a_idxs_g.append(int(blk.arena_idx))
                            m_acc += m_e
                            offs_g.append(m_acc)
                            tok_g.append(tok_np[s0:s1])
                            rw_g.append(rw_np[s0:s1])
                            out_order_parts.append(orig_s[s0:s1])
                            gi += 1
                        tok_cat = tok_g[0] if len(tok_g) == 1 else np.concatenate(tok_g)
                        rw_cat = rw_g[0] if len(rw_g) == 1 else np.concatenate(rw_g)
                        m_gu, m_dn, n_tiles = _pack_arena_gemm_meta(offs_g, a_idxs_g, tok_cat, rw_cat)
                        contribs.append(nk.expert_ffn_weighted_arena_gemm_batch(
                            a_contig, m_gu, m_dn, chunks16, lay_a,
                            chunk_shift=chunk_shift, slot_stride=slot_stride,
                            n_tiles=n_tiles, m_tot=m_acc,
                        ))
                        n_blob_gemm_batches += 1
                        n_blob_batches += 1
                else:
                    while gi < n_gemm:
                        blks_g: list[Any] = []
                        offs_g = [0]
                        tok_g = []
                        rw_g = []
                        m_acc = 0
                        while gi < n_gemm and len(blks_g) < nk.BLOB_MULTI_EXP:
                            s0, s1 = gemm_spans[gi]
                            m_e = s1 - s0
                            if blks_g and m_acc + m_e > 4096:
                                break
                            blk = blocks_list[slots_list[s0]]
                            if blk is None:
                                raise BlockError("BLOCK resident block is empty (pool miss)")
                            blks_g.append(blk)
                            m_acc += m_e
                            offs_g.append(m_acc)
                            tok_g.append(tok_np[s0:s1])
                            rw_g.append(rw_np[s0:s1])
                            out_order_parts.append(orig_s[s0:s1])
                            gi += 1
                        tok_cat = tok_g[0] if len(tok_g) == 1 else np.concatenate(tok_g)
                        rw_cat = rw_g[0] if len(rw_g) == 1 else np.concatenate(rw_g)
                        m_gu, m_dn, n_tiles = _pack_blob_gemm_meta(offs_g, tok_cat, rw_cat)
                        contribs.append(nk.expert_ffn_weighted_blob_gemm_batch(
                            a_contig, m_gu, m_dn, blks_g, n_tiles=n_tiles, m_tot=m_acc,
                        ))
                        n_blob_gemm_batches += 1
                        n_blob_batches += 1
        inv_g = mx.array(1.0 / q.NVFP4_GLOBAL_DIVISOR, dtype=F32) if rem_big_spans else None
        for s0, s1 in rem_big_spans:
            blk = blocks_list[int(slots_s[s0])]
            if blk is None:
                raise BlockError("BLOCK resident block is empty (pool miss)")
            xr = mx.take(a_contig, mx.array(tok_np[s0:s1].astype(np.int64)), axis=0)
            if (s1 - s0 <= 96 and inv_g is not None
                    and int(blk.w["gate"].shape[1]) >= 32 and int(a_contig.shape[1]) >= 32):
                # prefill 中規模 span（m=13..96、O,K>=32）: NVFP4 を BF16 全展開せず直接 quantized_matmul（1.5–1.7× 高速・省メモリ）
                # 注: MLX 0.32 の nvfp4 qmm_t は O<32 または K<32（toy 16×16）で scale 末尾を越えて読む不具合があるため 32 以上に限定する。
                xf = _f(xr)
                g_out = _bf(mx.quantized_matmul(
                    xf, blk.w["gate"][0], blk.s["gate"][0], transpose=True,
                    group_size=q.GROUP_FP4, bits=4, mode="nvfp4",
                ) * (blk.g["gate"][0] * inv_g))
                u_out = _bf(mx.quantized_matmul(
                    xf, blk.w["up"][0], blk.s["up"][0], transpose=True,
                    group_size=q.GROUP_FP4, bits=4, mode="nvfp4",
                ) * (blk.g["up"][0] * inv_g))
                mixed = _shared_swiglu_c(g_out, u_out)
                down = _bf(mx.quantized_matmul(
                    _f(mixed), blk.w["down"][0], blk.s["down"][0], transpose=True,
                    group_size=q.GROUP_FP4, bits=4, mode="nvfp4",
                ) * (blk.g["down"][0] * inv_g))
            else:
                wg = mx.dequantize(blk.w["gate"][0], blk.s["gate"][0], None, group_size=q.GROUP_FP4, bits=4,
                                   mode="nvfp4", global_scale=blk.g["gate"][0], dtype=BF)
                wu = mx.dequantize(blk.w["up"][0], blk.s["up"][0], None, group_size=q.GROUP_FP4, bits=4,
                                   mode="nvfp4", global_scale=blk.g["up"][0], dtype=BF)
                wd = mx.dequantize(blk.w["down"][0], blk.s["down"][0], None, group_size=q.GROUP_FP4, bits=4,
                                   mode="nvfp4", global_scale=blk.g["down"][0], dtype=BF)
                mixed = _shared_swiglu_c(_bf(mx.matmul(xr, wg.T)), _bf(mx.matmul(xr, wu.T)))
                down = _bf(mx.matmul(mixed, wd.T))
            contribs.append(_f(down) * mx.array(rw_np[s0:s1])[:, None])
            out_order_parts.append(orig_s[s0:s1])
        self.route_counts["nvfp4_routed_kernel"] = self.route_counts.get("nvfp4_routed_kernel", 0) + n_groups
        if n_m1_batches:
            self.route_counts["nvfp4_routed_kernel_x5"] = self.route_counts.get("nvfp4_routed_kernel_x5", 0) + n_m1_batches
        if n_var:
            self.route_counts["nvfp4_routed_kernel_var"] = self.route_counts.get("nvfp4_routed_kernel_var", 0) + n_var
        if n_blob_batches:
            self.route_counts["nvfp4_routed_kernel_blob"] = self.route_counts.get("nvfp4_routed_kernel_blob", 0) + n_blob_batches
        if n_blob_gemm_batches:
            self.route_counts["nvfp4_routed_kernel_gemm"] = self.route_counts.get("nvfp4_routed_kernel_gemm", 0) + n_blob_gemm_batches
        if big_spans:
            self.route_counts["nvfp4_routed_deq_mm"] = self.route_counts.get("nvfp4_routed_deq_mm", 0) + len(big_spans)
        if rem_big_spans:
            self.route_counts["nvfp4_routed_fallback_deq_mm"] = (
                self.route_counts.get("nvfp4_routed_fallback_deq_mm", 0) + len(rem_big_spans)
            )

    def _routed_moe_resident(
        self,
        a: mx.array,
        ids: np.ndarray,
        rw: np.ndarray,
        layer: ResidentLayer | MLXDynamicLayer,
        expert_map: Mapping[int, int],
        *,
        pending_experts: frozenset[int] = frozenset(),
        finish_pending: Callable[[], None] | None = None,
        extra_async: tuple[TensorHandle, ...] = (),
        on_after_resident_submit: Callable[[], None] | None = None,
        hc_fuse: tuple[mx.array, mx.array, mx.array, int] | None = None,
        trusted: bool = False,
    ) -> mx.array:
        """常駐の置き場から選ばれた (token, expert) の対だけを gather_qmm で計算し、token ごとに logical ID 昇順で加算する。

        対は置き場の block ごとにまとめ、1 block 1 回の gather_qmm。結果は (token, 昇順の rank) の順へ戻してから
        rank 順に FP32 で加算する（参照の `out[rows] += down*weight` を logical ID 昇順で行うのと同じ加算順）。
        """
        pool = layer.pool
        n = a.shape[0]
        srt = np.argsort(ids, axis=1, kind="stable")
        r_idx = _ROW_IDX_CACHE.get(n)
        if r_idx is None:
            r_idx = np.arange(n, dtype=np.intp)[:, None]
            if n <= 32:
                _ROW_IDX_CACHE[n] = r_idx
        ids_s = ids[r_idx, srt]
        rw_s = rw[r_idx, srt]
        n_experts = len(layer)
        if trusted:
            if type(expert_map).__name__ != "IdentityMap" or len(expert_map) != n_experts:
                for e in np.unique(ids_s).tolist():
                    if expert_map.get(int(e)) != int(e):
                        raise BlockError("BLOCK expert_map must be the identity for the resident pool (the slot is the pool's map)")
        else:
            # ids_s は行ごとに昇順済み。隣接同値が無ければ重複検査を丸ごと省ける（99%+ の通常層でゼロオーバーヘッド）。
            if bool((ids_s[:, 1:] == ids_s[:, :-1]).any()):
                unique_neg = -(np.arange(ids_s.shape[1], dtype=np.int64)[None, :] + 1)
                keyed = np.where(rw_s > 0, ids_s, np.broadcast_to(unique_neg, ids_s.shape))
                keyed.sort(axis=1)
                if bool((np.diff(keyed, axis=1) == 0).any()):
                    raise ValueError("routed top-10 has a repeated expert (among live lanes)")
            if not (type(expert_map).__name__ == "IdentityMap" and len(expert_map) == n_experts
                    and 0 <= int(ids_s.min()) and int(ids_s.max()) < n_experts):
                for e in np.unique(ids_s).tolist():
                    if expert_map.get(int(e)) != int(e):
                        raise BlockError("BLOCK expert_map must be the identity for the resident pool (the slot is the pool's map)")
        ids_flat = ids_s.reshape(-1)
        weights_flat = rw_s.reshape(-1)
        contribs: list[mx.array] = []
        out_order_parts: list[np.ndarray] = []

        def _combine_contribs(n_tok: int) -> mx.array:
            if 1 <= len(contribs) <= 4 and n_tok <= nk.MAX_TOKENS and int(contribs[0].shape[1]) % 16 == 0:
                total_p = n_tok * 10
                br_arr = np.empty(total_p, dtype=np.uint32)
                p_idx = 0
                for ci, c_arr in enumerate(contribs):
                    c_len = int(c_arr.shape[0])
                    if c_len == len(out_order_parts[p_idx]):
                        orig = out_order_parts[p_idx]
                        p_idx += 1
                    else:
                        sub_parts: list[np.ndarray] = []
                        acc_len = 0
                        while acc_len < c_len:
                            sub_parts.append(out_order_parts[p_idx])
                            acc_len += len(out_order_parts[p_idx])
                            p_idx += 1
                        orig = np.concatenate(sub_parts)
                    ar_pk = _ARANGE_PACKED_CACHE.get((ci, c_len))
                    if ar_pk is None:
                        ar_pk = np.arange(c_len, dtype=np.uint32) | np.uint32(ci << 16)
                        if c_len <= 128:
                            _ARANGE_PACKED_CACHE[(ci, c_len)] = ar_pk
                    br_arr[orig] = ar_pk
                br_mx = mx.array(br_arr)
                if hc_fuse is not None:
                    sh_mx, s_mx, coef, streams = hc_fuse
                    return nk.moe_gather_sum_hc_combine(
                        contribs, br_mx, None, sh_mx, s_mx, coef, n_tok, streams,
                    )
                return nk.moe_gather_sum_bf16(contribs, br_mx, None, n_tok)
            if (2 <= len(contribs) <= 8
                    and int(contribs[0].shape[1]) % 4 == 0
                    and all(c.dtype == F32 for c in contribs)
                    and mx.default_device().type == mx.DeviceType.gpu):
                total_p = n_tok * 10
                br_arr = np.empty(total_p, dtype=np.uint32)
                p_idx = 0
                for ci, c_arr in enumerate(contribs):
                    c_len = int(c_arr.shape[0])
                    if c_len == len(out_order_parts[p_idx]):
                        orig = out_order_parts[p_idx]
                        p_idx += 1
                    else:
                        sub_parts_m: list[np.ndarray] = []
                        acc_len_m = 0
                        while acc_len_m < c_len:
                            sub_parts_m.append(out_order_parts[p_idx])
                            acc_len_m += len(out_order_parts[p_idx])
                            p_idx += 1
                        orig = np.concatenate(sub_parts_m)
                    br_arr[orig] = np.arange(c_len, dtype=np.uint32) | np.uint32(ci << 29)
                br_mx = mx.array(br_arr)
                if hc_fuse is not None:
                    sh_mx, s_mx, coef, streams = hc_fuse
                    if sh_mx.dtype == BF and s_mx.dtype == BF and coef.dtype in (BF, F32):
                        return nk.moe_gather_sum_multi8_hc_combine(
                            contribs, br_mx, sh_mx, s_mx, coef, n_tok, streams,
                        )
                else:
                    return nk.moe_gather_sum_multi8_bf16(contribs, br_mx, n_tok)
            cat = contribs[0] if len(contribs) == 1 else mx.concatenate(contribs, axis=0)
            out_order = np.concatenate(out_order_parts)
            inv = np.empty(out_order.size, dtype=np.int32)
            inv[out_order] = np.arange(out_order.size, dtype=np.int32)
            inv_mx = mx.array(inv)
            use_cat_k = (
                int(cat.shape[1]) % 4 == 0
                and cat.dtype == F32
                and mx.default_device().type == mx.DeviceType.gpu
            )
            if hc_fuse is not None:
                sh_mx, s_mx, coef, streams = hc_fuse
                if use_cat_k and sh_mx.dtype == BF and s_mx.dtype == BF and coef.dtype in (BF, F32):
                    return nk.moe_gather_sum_cat_hc_combine(cat, inv_mx, sh_mx, s_mx, coef, n_tok, streams)
                return _combine_large_hc_c(cat, inv_mx, sh_mx, s_mx, coef, n_tok)
            if use_cat_k:
                return nk.moe_gather_sum_cat_bf16(cat, inv_mx, n_tok)
            return _combine_large_c(cat, inv_mx, n_tok)

        # 層内分割オーバーラップ経路（MLX block=1 + NVFP4 カーネル）: 常駐 expert 群と shared_expert を GPU へ非同期先行投入し、
        # Metal 実行の裏で背景 SSD 読込の完了を待ってから欠損 1〜数個の expert を計算・合算する（数値は bit 完全一致）。
        if pending_experts and finish_pending is not None and self.routed_kernel and pool.block == 1:
            n_pend = len(pending_experts)
            if n_pend == 1:
                e0 = next(iter(pending_experts))
                is_miss = ids_flat == e0
            elif n_pend == 2:
                it = iter(pending_experts)
                is_miss = (ids_flat == next(it)) | (ids_flat == next(it))
            elif n_pend == 3:
                it = iter(pending_experts)
                is_miss = (ids_flat == next(it)) | (ids_flat == next(it)) | (ids_flat == next(it))
            else:
                is_miss = np.isin(ids_flat, list(pending_experts))
            res_idx = np.flatnonzero(~is_miss)
            miss_idx = np.flatnonzero(is_miss)
            if res_idx.size > 0 and miss_idx.size > 0:
                res_slots = layer.pool.slots_of(layer.layer, ids_flat[res_idx], trusted=trusted) if isinstance(layer, MLXDynamicLayer) else pool.slots_of(layer.layer, ids_flat[res_idx])
                blocks_list = pool.blocks
                use_nk, has_blob = self._check_nk_blob(blocks_list[int(res_slots[0])])
                if use_nk:
                    a_contig = mx.contiguous(a)
                    tok_all = _TOK_ALL_CACHE.get(n)
                    if tok_all is None:
                        tok_all = (np.arange(ids_flat.size, dtype=np.uint32) // 10).astype(np.uint32)
                        if n <= 16:
                            _TOK_ALL_CACHE[n] = tok_all
                    rw_all = weights_flat.astype(np.float32, copy=False)
                    arena_info_fn = getattr(pool, "arena_info", None)
                    a_info_r = arena_info_fn() if callable(arena_info_fn) else None
                    self._dispatch_nk_subset(
                        a_contig, res_slots, res_idx, tok_all[res_idx], rw_all[res_idx],
                        blocks_list, has_blob=has_blob, contribs=contribs, out_order_parts=out_order_parts,
                        arena_info=a_info_r,
                    )
                    # 常駐 routed_moe + shared_expert を直ちに Metal GPU へ非同期投入し、SSD 並列読込の完了待ちと重ねる
                    async_arrs: list[mx.array] = [t for t in extra_async if isinstance(t, mx.array)]
                    async_arrs.extend(contribs)
                    if async_arrs:
                        mx.async_eval(*async_arrs)  # type: ignore[no-untyped-call]
                    if on_after_resident_submit is not None:
                        on_after_resident_submit()
                    finish_pending()
                    blocks_list = pool.blocks
                    miss_slots = layer.pool.slots_of(layer.layer, ids_flat[miss_idx], trusted=trusted) if isinstance(layer, MLXDynamicLayer) else pool.slots_of(layer.layer, ids_flat[miss_idx])
                    a_info_m = arena_info_fn() if callable(arena_info_fn) else None
                    self._dispatch_nk_subset(
                        a_contig, miss_slots, miss_idx, tok_all[miss_idx], rw_all[miss_idx],
                        blocks_list, has_blob=has_blob, contribs=contribs, out_order_parts=out_order_parts,
                        arena_info=a_info_m,
                    )
                    return _combine_contribs(n)
            # 非分割フォールバック（全欠損・block!=1・カーネル非対応等）: shared_expert だけ非同期投入して完了待ち
            if extra_async:
                self.async_submit(*extra_async)
            if on_after_resident_submit is not None:
                on_after_resident_submit()
            finish_pending()
        elif finish_pending is not None:
            if extra_async:
                self.async_submit(*extra_async)
            if on_after_resident_submit is not None:
                on_after_resident_submit()
            finish_pending()
        slots = (
            layer.pool.slots_of(layer.layer, ids_flat, trusted=trusted)
            if isinstance(layer, MLXDynamicLayer)
            else pool.slots_of(layer.layer, ids_flat)
        )
        blocks = slots // pool.block
        local = (slots % pool.block).astype(np.uint32)
        blocks_list = pool.blocks  # 層ごとに 1 回だけ flush 検査・参照する
        pair_index: list[np.ndarray] = []
        use_nk = (self.routed_kernel and pool.block == 1)
        has_blob = False
        if use_nk:
            use_nk, has_blob = self._check_nk_blob(blocks_list[int(blocks[0])])
        if use_nk:
            a_contig = mx.contiguous(a)
            orig_idx = _ORIG_IDX_CACHE.get(n)
            if orig_idx is None:
                orig_idx = np.arange(ids_flat.size, dtype=np.intp)
                if n <= 16:
                    _ORIG_IDX_CACHE[n] = orig_idx
            tok_all = _TOK_ALL_CACHE.get(n)
            if tok_all is None:
                tok_all = (orig_idx // 10).astype(np.uint32)
                if n <= 16:
                    _TOK_ALL_CACHE[n] = tok_all
            rw_all = weights_flat.astype(np.float32, copy=False)
            arena_info_fn = getattr(pool, "arena_info", None)
            a_info_all = arena_info_fn() if callable(arena_info_fn) else None
            self._dispatch_nk_subset(
                a_contig, slots, orig_idx, tok_all, rw_all,
                blocks_list, has_blob=has_blob, contribs=contribs, out_order_parts=out_order_parts,
                arena_info=a_info_all,
            )
            return _combine_contribs(n)
        else:
            for b in np.unique(blocks).tolist():
                sel0 = np.nonzero(blocks == b)[0]
                # 同じ expert の対を続けて並べる（gather_qmm の sorted_indices で重みを再利用する）。安定ソートで順序を決定的にする。
                sel = sel0[np.argsort(local[sel0], kind="stable")]
                blk = blocks_list[int(b)]
                if blk is None:
                    raise BlockError("BLOCK resident block is empty (pool miss)")
                for c0 in range(0, len(sel), GATHER_PAIRS):
                    part = sel[c0:c0 + GATHER_PAIRS]
                    xr = mx.take(a, mx.array((part // 10).astype(np.int64)), axis=0)[:, None, :]
                    rhs = mx.array(local[part])
                    gate = self._gather_proj(xr, blk, "gate", rhs)
                    up = self._gather_proj(xr, blk, "up", rhs)
                    mixed = _shared_swiglu_c(gate, up)
                    down = self._gather_proj(mixed, blk, "down", rhs)
                    wgt = mx.array(weights_flat[part].astype(np.float32))
                    contribs.append(_f(down.reshape(len(part), -1)) * wgt[:, None])
                    pair_index.append(part)
        order = np.concatenate(pair_index)
        cat = mx.concatenate(contribs, axis=0)
        flat = mx.take(cat, mx.array(np.argsort(order).astype(np.int64)), axis=0).reshape(n, 10, -1)
        acc = flat[:, 0]
        for k in range(1, 10):
            acc = acc + flat[:, k]
        routed_bf = _bf(acc)
        if hc_fuse is not None:
            sh_mx, s_mx, coef, _streams = hc_fuse
            return _hc_combine_c(s_mx, _bf(_f(routed_bf) + _f(sh_mx)), coef)
        return routed_bf

    def _gather_proj(self, x: mx.array, blk: Any, proj: str, rhs: mx.array) -> mx.array:
        """常駐 block の1射影（nvfp4・per-slot global）を gather_qmm で計算する。出力は BF16（参照 packed_linear と同じ丸め）。

        rhs は昇順に並べてあり、1 回の対数は GATHER_PAIRS 以下であること（sorted_indices=True の前提。呼出し側が分割する）。
        block=1（単一 expert）では MLX の `gather_qmm(sorted_indices=True)` が M≥32 で NaN を出す不具合を避け、
        M≥16 は BF16 復元＋matmul（prefill で 1.3–2.5× 高速、参照 `_routed_proj` と同式）、M<16 は `sorted_indices=False` を使う。
        """
        w = blk.w[proj]
        if int(w.shape[1]) < 32 or int(w.shape[2]) < 4:
            # MLX 0.32 の nvfp4 gather_qmm は O<32 または K<32（toy 16×16）で scale バッファ末尾を越えて読み NaN を混入し得るため
            # 極小寸法のみ厳密な mx.dequantize + matmul へ逃がす（実寸 640×2560 では一切通らない）。
            ws = mx.take(w, rhs, axis=0)
            ss = mx.take(blk.s[proj], rhs, axis=0)
            gs = mx.take(blk.g[proj], rhs, axis=0)
            inv_g = mx.array(1.0 / q.NVFP4_GLOBAL_DIVISOR, dtype=F32)
            wb = _bf(mx.dequantize(ws, ss, None, group_size=q.GROUP_FP4, bits=4, mode="nvfp4", dtype=F32) * (gs[:, None, None] * inv_g))
            return _bf(mx.matmul(x, mx.swapaxes(wb, -1, -2)))
        if int(w.shape[0]) == 1:
            if int(x.shape[0]) >= 16:
                wb = mx.dequantize(w[0], blk.s[proj][0], None, group_size=q.GROUP_FP4, bits=4, mode="nvfp4",
                                   global_scale=blk.g[proj][0], dtype=BF)
                return _bf(mx.matmul(x[:, 0, :], wb.T))[:, None, :]
            out1: mx.array = mx.gather_qmm(x, w, blk.s[proj], None, rhs_indices=rhs, transpose=True,
                                           group_size=q.GROUP_FP4, bits=4, mode="nvfp4", global_scale=blk.g[proj],
                                           sorted_indices=False)
            return out1
        out: mx.array = mx.gather_qmm(x, w, blk.s[proj], None, rhs_indices=rhs, transpose=True,
                                      group_size=q.GROUP_FP4, bits=4, mode="nvfp4", global_scale=blk.g[proj],
                                      sorted_indices=True)
        return out



    def shared_expert(self, x: TensorHandle, weights: Mapping[str, TensorHandle], prefix: str) -> mx.array:
        """shared SwiGLU と scalar sigmoid gate（参照と同じ）。検査済み FP8・1〜8 行は `fp8_swiglu` 1 カーネルで融合。"""
        a = as_mx(x)
        g_name = prefix + "shared_expert.gate_proj.weight"
        u_name = prefix + "shared_expert.up_proj.weight"
        d_name = prefix + "shared_expert.down_proj.weight"
        sg_name = prefix + "shared_expert_gate.weight"
        mixed: mx.array | None = None
        if (self.fp8_kernel and a.dtype == BF and a.ndim == 2
                and 1 <= int(a.shape[0]) <= fk.MAX_TOKENS and int(a.shape[1]) % 16 == 0
                and self.hooks.resolve("linear_fp8_metal") != "registered"):
            g_fp8 = self._verified_fp8(weights, g_name)
            u_fp8 = self._verified_fp8(weights, u_name)
            if (g_fp8 is not None and u_fp8 is not None and g_fp8[2] is not None and u_fp8[2] is not None
                    and g_fp8[0].shape == u_fp8[0].shape and int(g_fp8[0].shape[1]) == int(a.shape[1])):
                d_fp8 = self._verified_fp8(weights, d_name)
                sg_w = weights.get(sg_name)
                inter_o = int(g_fp8[0].shape[0])
                if (d_fp8 is not None and d_fp8[2] is not None and inter_o % 16 == 0
                        and int(d_fp8[0].shape[1]) == inter_o
                        and isinstance(sg_w, mx.array) and sg_w.dtype == BF
                        and tuple(sg_w.shape) == (1, int(a.shape[1])) and (sg_name + ".scale") not in weights):
                    self.route_counts["fp8_kernel_swiglu"] = self.route_counts.get("fp8_kernel_swiglu", 0) + 1
                    self.route_counts["fp8_kernel"] = self.route_counts.get("fp8_kernel", 0) + 1
                    mixed, gate_sig = fk.fp8_swiglu_with_gate(
                        a, g_fp8[2], g_fp8[1], u_fp8[2], u_fp8[1], sg_w,
                        o=inter_o, k=int(a.shape[1]),
                    )
                    return fk.fp8_linear_gated(
                        mixed, d_fp8[2], d_fp8[1], gate_sig,
                        o=int(d_fp8[0].shape[0]), k=inter_o,
                    )
                self.route_counts["fp8_kernel_swiglu"] = self.route_counts.get("fp8_kernel_swiglu", 0) + 1
                mixed = fk.fp8_swiglu(
                    a, g_fp8[2], g_fp8[1], u_fp8[2], u_fp8[1],
                    o=inter_o, k=int(a.shape[1]),
                )
            elif mx.default_device().type == mx.DeviceType.gpu:
                g_nv4 = self._verified_nvfp4(weights, g_name)
                u_nv4 = self._verified_nvfp4(weights, u_name)
                d_nv4 = self._verified_nvfp4(weights, d_name)
                sg_w = weights.get(sg_name)
                if (g_nv4 is not None and u_nv4 is not None and d_nv4 is not None
                        and g_nv4[0].shape == u_nv4[0].shape
                        and int(g_nv4[0].shape[1]) * 2 == int(a.shape[1])
                        and int(g_nv4[0].shape[0]) % 16 == 0
                        and int(d_nv4[0].shape[1]) * 2 == int(g_nv4[0].shape[0])
                        and int(d_nv4[0].shape[0]) % 2 == 0
                        and isinstance(sg_w, mx.array) and sg_w.dtype == BF
                        and tuple(sg_w.shape) == (1, int(a.shape[1])) and (sg_name + ".scale") not in weights):
                    inter_nv = int(g_nv4[0].shape[0])
                    self.route_counts["nvfp4_dense_swiglu"] = self.route_counts.get("nvfp4_dense_swiglu", 0) + 1
                    mixed_nv, gate_sig_nv = nkd.nvfp4_swiglu_with_gate(
                        a, g_nv4[3], g_nv4[1], g_nv4[4], u_nv4[3], u_nv4[1], u_nv4[4], sg_w,
                        o=inter_nv, k=int(a.shape[1]),
                    )
                    return nkd.nvfp4_linear_gated(
                        mixed_nv, d_nv4[3], d_nv4[1], d_nv4[4], gate_sig_nv,
                        o=int(d_nv4[0].shape[0]), k=inter_nv,
                    )
        if mixed is None:
            gate = self.linear(a, weights, g_name)
            up = self.linear(a, weights, u_name)
            mixed = _shared_swiglu_c(gate, up)
        down = self.linear(mixed, weights, d_name)
        scalar_gate = self.linear(a, weights, sg_name)
        return _shared_scale_c(down, scalar_gate)

    # --- KV --------------------------------------------------------------------------------

    def kv_append(self, state: StateHandle, layer: int, k: TensorHandle, v: TensorHandle, *, k_scale: float) -> None:
        """K を E4M3（clamp(K/scale,±448)、RNE）、V を E2M1 group16 と token/head global で格納し末尾へ append（参照と同じ）。"""
        st = check_state(state)
        kt, vt = as_mx(k), as_mx(v)
        c = st.cfg
        if kt.shape != vt.shape or kt.ndim != 3 or tuple(kt.shape[1:]) != (c.kv_heads, c.head_dim) or kt.dtype != BF or vt.dtype != BF:
            raise ValueError("invalid KV append shape/dtype")
        if not math.isfinite(k_scale) or k_scale <= 0 or float(np.float32(k_scale)) != k_scale:
            raise ValueError("K scale must be a positive finite FP32 value")
        key = f"kv.{layer}"
        old_scale = st.data.get(key + ".scale", k_scale)
        if old_scale != k_scale:
            raise ValueError("K scale of the layer changed")
        length = _kv_length(st, key)
        if length + kt.shape[0] > c.max_tokens:
            raise ValueError("exceeds the maximum KV length")
        k_code, v_data, v_block, global_f = _kv_encode_c(kt, vt, mx.array(k_scale, dtype=F32))
        _append(st, key + ".k", k_code)
        _append(st, key + ".v", v_data)
        _append(st, key + ".vs", v_block)
        _append(st, key + ".vg", global_f)
        st.data[key + ".scale"] = k_scale

    def kv_gather(self, state: StateHandle, layer: int, ids: tuple[int, ...]) -> tuple[mx.array, mx.array]:
        """選択 token だけを BF16 に戻す（K は code×scale、V は E2M1×block×global）。存在しない位置は拒否する。"""
        st = check_state(state)
        if not ids or any(type(i) is not int for i in ids):
            raise ValueError("KV gather ID out of range")
        k, v = self._kv_gather_rows(st, layer, np.array(ids, dtype=np.int64)[None, :])
        return _bf(k[0]), _bf(v[0])  # 復元値は BF16 の値そのもの（広げて戻すだけで丸めは起きない）

    def _kv_gather_rows(self, st: MLXState, layer: int, ids: np.ndarray) -> tuple[mx.array, mx.array]:
        """ID 行列 [T, W] の KV を BF16 値（FP32 で保持）として復元する。範囲外は拒否する。

        格納は kv_append だけが作る code（E4M3・E2M1 とも NaN を含まない）なので、復元は NaN 検査を省く（host 同期なし）。
        """
        key = f"kv.{layer}"
        length = _kv_length(st, key)
        if ids.ndim != 2 or ids.size == 0 or int(ids.min()) < 0 or int(ids.max()) >= length:
            raise ValueError("KV gather ID out of range")
        scale = st.data[key + ".scale"]
        if not isinstance(scale, float):
            raise TypeError(f"{key}.scale must be a float")
        index = mx.array(ids.astype(np.int64))
        k = _bf(q.e4m3_decode_trusted(mx.take(_get(st, key + ".k"), index, axis=0)) * scale)
        v = q.nvfp4_decode_trusted(mx.take(_get(st, key + ".v"), index, axis=0),
                                   mx.take(_get(st, key + ".vs"), index, axis=0),
                                   mx.take(_get(st, key + ".vg"), index, axis=0))
        return _f(k), _f(v)

    def kv_truncate(self, state: StateHandle, layer: int, length: int) -> None:
        """有効長を縮める。伸長・負数・frozen は拒否する。"""
        st = check_state(state)
        if st.frozen or type(length) is not int or not 0 <= length <= _kv_length(st, f"kv.{layer}"):
            raise ValueError("invalid KV truncate length")
        for suffix in ("k", "v", "vs", "vg"):
            key = f"kv.{layer}.{suffix}"
            if key in st.data:
                st.data[key] = _get(st, key)[:length]
        st.conversation_writes += 1

    # --- sampling ------------------------------------------------------------------------

    def sample(self, logits: TensorHandle, policy: Sampling, history: tuple[int, ...], *, uniform: float) -> int:
        """参照 sample と同じ順序（繰返し→presence/frequency→temperature→top-k→min-p→top-p→抽選）を host の FP64 で行う。"""
        a = as_np(logits).astype(np.float64).reshape(-1).copy()
        if a.ndim != 1 or a.size < 1 or not 0.0 <= uniform < 1.0:
            raise ValueError("invalid sample logits/uniform")
        if policy.temperature < 0 or not 0 < policy.top_p <= 1 or not 0 <= policy.min_p <= 1 or policy.repetition <= 0:
            raise ValueError("invalid sampling policy")
        if type(policy.top_k) is not int or policy.top_k < 0:
            raise ValueError("top_k must be an integer ≥ 0")
        if any(type(t) is not int or not 0 <= t < a.size for t in history):
            raise ValueError("history token ID out of range")
        counts = np.bincount(np.array(history, dtype=np.int64), minlength=a.size).astype(np.float64) if history else np.zeros(a.size)
        seen = counts > 0
        penal = np.where(a > 0, a / policy.repetition, a * policy.repetition)
        a = np.where(seen, penal, a)
        a = a - policy.presence * seen - policy.frequency * counts
        if policy.temperature == 0:
            best = a.max()
            return int(np.flatnonzero(a == best)[0])
        a = a / policy.temperature
        if policy.top_k:
            # E-H18 B: argsort(-a, stable)[:top_k] と同じ index・同じ順を、全体を並べずに求める（実寸の語彙で 約 35ms → 数 ms）
            from vtrino_engine.backends.mlx.drafter import topk_stable_desc

            order = topk_stable_desc(a[None, :], min(policy.top_k, a.size))[0]
        else:
            order = np.argsort(-a, kind="stable")
        probs = _softmax_np(a[order])
        keep = probs >= probs[0] * policy.min_p
        order, probs = order[keep], probs[keep]
        cum = np.cumsum(probs)
        keep_top_p = (cum - probs) < policy.top_p
        order, probs = order[keep_top_p], probs[keep_top_p]
        probs = probs / probs.sum()
        index = int(np.searchsorted(np.cumsum(probs), uniform, side="right"))
        return int(order[min(index, len(order) - 1)])

    def decide_speculative_round(
        self,
        logits: TensorHandle,
        drafts: tuple[int, ...],
        *,
        policy: Sampling,
        histories: list[tuple[int, ...]],
        rng: Any,
        draft_q: Any = None,
    ) -> Any:
        """Metal GPU 上で `temperature > 0` & `0 < top_k <= 4096` の speculative sampling を行う。

        全語彙 `[B, V]`（約 8 MB）の CPU 転送と CPU argsort を省き、境界同点・NaN が無ければ `[B, K]` のみ host へ渡して
        `decide_round_topk_rows`（FP64 exact）で採否・残差抽選する。非対応条件は None を返し CPU 経路へフォールバック。
        """
        from vtrino_engine.speculative import SparseDist, decide_round_topk_rows

        if not (isinstance(logits, mx.array) and policy.temperature > 0):
            return None
        if not (0 < policy.top_k <= 4096):
            return None
        if not (0 < policy.top_p <= 1 and 0 <= policy.min_p <= 1 and policy.repetition > 0):
            return None
        sparse_q: list[SparseDist] | None = None
        if draft_q is not None:
            if not all(isinstance(q_i, SparseDist) for q_i in draft_q):
                return None
            sparse_q = list(draft_q)
        t = logits[0] if logits.ndim == 3 else logits
        if t.ndim != 2:
            return None
        n, vocab = int(t.shape[0]), int(t.shape[1])
        if n != len(drafts) + 1 or len(histories) != n or vocab < 1:
            return None
        has_penalty = policy.repetition != 1.0 or policy.presence != 0.0 or policy.frequency != 0.0
        k = min(policy.top_k, vocab)
        if not has_penalty:
            from vtrino_engine.backends.mlx import topk_kernel as tk

            fast = tk.topk_exact_rows(t, k)
            if fast is not None:
                idxs_np, vals_f32 = fast
                return decide_round_topk_rows(
                    vals_f32.astype(np.float64), idxs_np, vocab, drafts,
                    policy=policy, histories=histories, rng=rng, draft_q=sparse_q,
                )
        a = t.astype(F32)
        if has_penalty:
            for hist in histories:
                if any(type(tok) is not int or not 0 <= tok < vocab for tok in hist):
                    return None
            rows_mod: list[mx.array] = []
            for i, hist in enumerate(histories):
                row_i = a[i]
                if hist:
                    uniq_np, cnt_np = np.unique(np.asarray(hist, dtype=np.int64), return_counts=True)
                    idx_u = mx.array(uniq_np)
                    vals_u = row_i[idx_u]
                    if policy.repetition != 1.0:
                        vals_u = mx.where(vals_u > 0.0, vals_u / policy.repetition, vals_u * policy.repetition)
                    if policy.presence != 0.0:
                        vals_u = vals_u - policy.presence
                    if policy.frequency != 0.0:
                        vals_u = vals_u - policy.frequency * mx.array(cnt_np.astype(np.float32))
                    row_i = row_i.at[idx_u].add(vals_u - row_i[idx_u])
                rows_mod.append(row_i)
            a = mx.stack(rows_mod, axis=0)
            from vtrino_engine.backends.mlx import topk_kernel as tk

            fast_p = tk.topk_exact_rows(a, k)
            if fast_p is not None:
                idxs_np, vals_f32 = fast_p
                return decide_round_topk_rows(
                    vals_f32.astype(np.float64), idxs_np, vocab, drafts,
                    policy=policy, histories=histories, rng=rng, draft_q=sparse_q,
                )
        if k < vocab < (1 << 20):
            v = a + 0.0
            bits = v.view(U32)
            neg = (bits >> 31) != 0
            asc = mx.where(neg, mx.array(0xFFFFFFFF, dtype=U32) - bits, bits | mx.array(0x80000000, dtype=U32))
            desc = mx.array(0xFFFFFFFF, dtype=U32) - asc
            key = (desc.astype(U64) << 20) | mx.arange(vocab, dtype=U64)[None, :]
            part_idx = mx.argpartition(key, k - 1, axis=-1)[:, :k]
            part_vals = mx.take_along_axis(a, part_idx, axis=-1)
            has_nan = mx.any(mx.isnan(a))
            mx.eval(part_idx, part_vals, has_nan)
            if bool(has_nan.item()):
                return None
            vals_np = np.array(part_vals, dtype=np.float64)
            idxs_np = np.array(part_idx, dtype=np.int64)
        else:
            has_nan = mx.any(mx.isnan(a))
            mx.eval(a, has_nan)
            if bool(has_nan.item()):
                return None
            vals_np = np.array(a, dtype=np.float64)
            idxs_np = np.broadcast_to(np.arange(vocab, dtype=np.int64)[None, :], (n, vocab)).copy()
        return decide_round_topk_rows(
            vals_np, idxs_np, vocab, drafts,
            policy=policy, histories=histories, rng=rng, draft_q=sparse_q,
        )

    # --- 状態・同期 --------------------------------------------------------------------------

    def new_state(self, cfg: Geometry, identity: str) -> MLXState:
        """空の単一 sequence 状態。identity は空でない必要がある。"""
        if not identity:
            raise ValueError("state identity is empty")
        return MLXState(cfg, identity)

    def snapshot_conversation(self, state: StateHandle, position: int) -> Any:
        """会話 boundary（長さ＋小状態のコピー）。KV の全量コピーはしない。"""
        from vtrino_engine.backends.mlx import conversation as conv

        return conv.capture(check_state(state), position)

    def validate_conversation(self, state: StateHandle, mark: object, position: int) -> None:
        """LRU の I/O より前に印と live 全層の schema を照合する。"""
        from vtrino_engine.backends.mlx import conversation as conv

        conv.validate(check_state(state), mark, position)

    def restore_conversation(self, state: StateHandle, mark: Any, position: int) -> None:
        """live prefix を slice し、上書きされる小状態だけを戻す。"""
        from vtrino_engine.backends.mlx import conversation as conv

        conv.restore(check_state(state), mark, position)

    def conversation_revision(self, state: StateHandle, position: int) -> tuple[object, ...]:
        """terminal は live の照合だけ（tensor をコピーしない）。"""
        from vtrino_engine.backends.mlx import conversation as conv

        st = check_state(state)
        conv.layout(st, position)
        return st.conversation_epoch, st.conversation_writes, st.owner, st.cfg, st.identity

    def discard_conversation(self, state: StateHandle, *, release: bool = True) -> None:
        """長期印を失効する。MLX に共有 holder は無く、release=False も同じ印消費。"""
        check_state(state).retire_conversation()

    def snapshot_draft_conversation(self, source: object, position: int, layers: tuple[int, ...], hidden: int) -> object:
        """drafter 境界を、窓だけの独立配列（MLX）へ保存する。"""
        from vtrino_engine.backends.mlx.draft_source import compact_snapshot_mlx

        return compact_snapshot_mlx(source, position, layers, hidden)

    def validate_draft_conversation(self, source: object, saved: object, position: int, layers: tuple[int, ...], hidden: int) -> None:
        """tap の schema を state・LRU の変更より前に照合する。"""
        from vtrino_engine.backends.mlx.draft_source import validate_compact_mlx

        validate_compact_mlx(source, saved, position, layers, hidden)

    def restore_draft_conversation(self, source: object, saved: Any) -> None:
        """検査済みの compact tap から drafter へ戻す。"""
        from vtrino_engine.backends.mlx.draft_source import restore_compact_mlx

        restore_compact_mlx(source, saved)

    def draft_conversation_position(self, source: object) -> tuple[int, int, int] | None:
        """terminal の tap は live の観測数・revision・owner だけ（コピーを作らない）。"""
        target = getattr(source, "inner", source)
        observed = getattr(target, "observed", None)
        revision = getattr(target, "_conversation_revision", None)
        return (observed, revision, id(target)) if type(observed) is int and type(revision) is int else None

    def capture_state(self, state: StateHandle, keys: tuple[str, ...]) -> dict[str, object]:
        """spec_state_capture 用: 指定 key の小状態（不変 mx.array と小 list）を採取する。"""
        st = check_state(state)
        return {k: clone_data(st.data[k]) for k in keys if k in st.data}

    def install_state(self, state: StateHandle, values: Mapping[str, object]) -> None:
        """spec_state_capture 用: 採取済みの小状態を state へ反映する（遅延 GDN 状態はここで k ステップ復元する）。"""
        st = check_state(state)
        if st.frozen:
            raise ValueError("cannot install state into a frozen checkpoint")
        for k, v in values.items():
            if isinstance(v, _LazyGDNCtx):
                ctx_w = v.conv_width - 1
                if v.step_end >= ctx_w:
                    st.data[k] = mx.contiguous(v.proj[v.step_end - ctx_w:v.step_end].T)
                else:
                    need_old = ctx_w - v.step_end
                    st.data[k] = mx.contiguous(mx.concatenate([v.conv_ctx0[:, -need_old:], v.proj[:v.step_end].T], axis=1))
            elif isinstance(v, _LazyGDNState):
                st.data[k] = gk.gdn_advance_state(
                    v.proj, v.conv_ctx, v.conv_w, v.a_proj, v.b_proj,
                    v.a_log, v.dt_bias, v.s_in, key_heads=v.key_heads, eps=v.eps,
                )
            else:
                st.data[k] = clone_data(v)
        st.conversation_writes += 1

    def concat_rows(self, rows: list[TensorHandle]) -> mx.array:
        """spec_state_capture 用: 行ごとの出力を軸 0 で結合する。"""
        return mx.concatenate([as_mx(r) for r in rows], axis=0)

    def snapshot_light(self, state: StateHandle) -> MLXState:
        """round の巻戻し用の軽い checkpoint（E-H12c の MLX 版）。配列は不変なので dict の浅い写しで足りる（値は複製しない）。

        会話の印（boundary）には触れない。reference の snapshot_light と同じく、印の失効は full の restore だけが行う。
        """
        st = check_state(state)
        return MLXState(st.cfg, st.identity, st.owner, clone_data(st.data), frozen=True)

    def restore_light(self, state: StateHandle, checkpoint: StateHandle) -> None:
        """snapshot_light を戻す（同じ owner・identity・geometry）。会話の印は消さず、書込み世代だけ進める。"""
        st, ck = check_state(state), check_state(checkpoint)
        if st.frozen or not ck.frozen or st.owner is not ck.owner or st.identity != ck.identity or st.cfg != ck.cfg:
            raise ValueError("checkpoint binding mismatch")
        st.conversation_writes += 1
        st.data = clone_data(ck.data)

    def snapshot(self, state: StateHandle) -> MLXState:
        """不変 checkpoint（辞書の深いコピー。配列は不変なので共有）。"""
        st = check_state(state)
        return MLXState(st.cfg, st.identity, st.owner, clone_data(st.data), frozen=True)

    def restore(self, state: StateHandle, checkpoint: StateHandle) -> None:
        """同じ owner・identity・geometry の checkpoint だけを戻す。"""
        st, ck = check_state(state), check_state(checkpoint)
        if st.frozen or not ck.frozen or st.owner is not ck.owner or st.identity != ck.identity or st.cfg != ck.cfg:
            raise ValueError("checkpoint binding mismatch")
        st.data = clone_data(ck.data)
        st.retire_conversation()

    def state_bytes(self, state: StateHandle) -> int:
        """保持している tensor payload の byte 数。"""
        return state_nbytes(check_state(state).data)

    def synchronize(self) -> None:
        """MLX の遅延評価を完了させる（失敗は例外として伝播する）。"""
        mx.synchronize()

    def capabilities_device(self) -> str:
        """実行 device（検査用）。"""
        return str(mx.default_device())

    def dynamic_route_fn(self) -> Callable[..., Any]:
        """動的 cache の routing 関数（MLX 経路の numpy 版。torch を読まない）。logits は host へ写してから渡す。"""
        from vtrino_engine.backends.mlx.dynamic_route import dynamic_route as _numpy_route

        def route(logits: Any, resident: tuple[int, ...], used: tuple[int, ...], policy: Any, *, phase: str) -> Any:
            """MLX の logits（BF16/FP32）を FP32 の numpy に写して routing する（値は変えない）。"""
            raw = np.array(as_mx(logits).astype(F32)) if isinstance(logits, mx.array) else np.asarray(logits, dtype=np.float32)
            return _numpy_route(raw, resident, used, policy, phase=phase)  # type: ignore[arg-type]

        return route

    def dynamic_block_route_fn(self) -> Callable[..., Any]:
        """検証 block の routing 関数（MLX 経路の numpy 版。torch を読まない）。logits は host へ写してから渡す。"""
        from vtrino_engine.backends.mlx.dynamic_route import block_route as _numpy_block_route

        def route(logits: Any, resident: tuple[int, ...], used: tuple[int, ...], policy: Any, *, semantics: str,
                  count_forced_in_used: bool, resident_mask: np.ndarray | None = None) -> Any:
            """MLX の logits（BF16/FP32）を FP32 の numpy に写して block routing する（値は変えない）。"""
            raw = np.array(as_mx(logits).astype(F32)) if isinstance(logits, mx.array) else np.asarray(logits, dtype=np.float32)
            return _numpy_block_route(raw, resident, used, policy, semantics=semantics,
                                      count_forced_in_used=count_forced_in_used, resident_mask=resident_mask)

        route._accepts_resident_mask = True  # type: ignore[attr-defined]
        route._vtrino_mlx_default = True  # type: ignore[attr-defined]
        return route


# --- 内部 ---------------------------------------------------------------------------------


def _gather_ple_u8_checked(table: Any, ids: np.ndarray) -> np.ndarray:
    """host 上の PLE E4M3 テーブルから必要行を gather し、CPU 側で uint8・NaN 検査を完了する（thread 安全・GPU 同期なし）。"""
    view = as_np(table) if not _is_torch_bf16(table) else None
    if view is None or view.ndim != 2:
        raise ValueError("ple table: invalid host table")
    if ids.ndim != 1 or ids.size == 0 or int(ids.min()) < 0 or int(ids.max()) >= view.shape[0]:
        raise ValueError("ple table: row ID out of range")
    raw = np.ascontiguousarray(view[ids])
    if raw.dtype != np.uint8:
        raise ValueError("E4M3 code must be uint8")
    if bool(((raw & 127) == 127).any()):
        raise ValueError("E4M3 NaN code rejected")
    return raw


def _top10_stable_nd(a: np.ndarray) -> np.ndarray:
    """末尾軸の上位 10（降順・同点は添字昇順）。argpartition＋境界同点フォールバックで stable argsort と完全一致。"""
    n_cols = a.shape[-1]
    if n_cols <= 16:
        return np.argsort(-a, axis=-1, kind="stable")[..., :10]
    cands = np.argpartition(a, -10, axis=-1)[..., -10:]
    cand_vals = np.take_along_axis(a, cands, axis=-1)
    val_ord = np.argsort(-cand_vals, axis=-1)
    top_vals = np.take_along_axis(cand_vals, val_ord, axis=-1)
    top = np.take_along_axis(cands, val_ord, axis=-1)
    strict_inner = (top_vals[..., :-1] > top_vals[..., 1:]).all(axis=-1)
    tenth_unique = (a >= top_vals[..., 9:10]).sum(axis=-1) == 10
    tied = ~(strict_inner & tenth_unique)
    if bool(tied.any()):
        for loc in zip(*np.nonzero(tied), strict=True):
            top[loc] = np.argsort(-a[loc], kind="stable")[:10]
    return top


def _top10_mass_fp64(a: np.ndarray) -> np.ndarray:
    """末尾軸の上位 10（同点は ID 昇順）だけの FP64 softmax 質量を返す（`observe` と bit 一致）。"""
    # IEEE-754 の FP32→FP64 変換は厳密単調（同点含む全順序を保存）なため、上位 10 の選択は入力精度のまま行い
    # 選ばれた 10 要素のみ FP64 で exp・正規化する（全 512 列の FP64 複製を省き 3 倍高速・bit 完全一致）。
    top = _top10_stable_nd(a)
    vals = np.take_along_axis(a, top, axis=-1).astype(np.float64, copy=False)
    e = np.exp(vals - vals.max(axis=-1, keepdims=True))
    mass = np.zeros(a.shape, dtype=np.float64)
    np.put_along_axis(mass, top, e / e.sum(axis=-1, keepdims=True), axis=-1)
    return mass


def _is_torch_bf16(value: Any) -> bool:
    """torch の bf16 tensor か（import はしない。torch 側の型名で判定）。"""
    return bool(hasattr(value, "numpy") and str(getattr(value, "dtype", "")) == "torch.bfloat16")


def _softmax_np(x: np.ndarray) -> np.ndarray:
    """FP64 の softmax（最大値を引く）。"""
    e: np.ndarray = np.exp(x - x.max())
    out: np.ndarray = e / e.sum()
    return out


def check_dense_tile(rows: int) -> None:
    """dense tile の行数は block128 の倍数で正でなければ BLOCK（scale の格子を跨いで黙って復元しない）。"""
    if type(rows) is not int or rows <= 0 or rows % q.BLOCK_FP8 != 0:
        raise BlockError(f"BLOCK dense tile rows must be a positive multiple of {q.BLOCK_FP8} (got {rows})")


def _kv_length(st: MLXState, key: str) -> int:
    """層の有効長（K の行数）。未作成は 0。"""
    value = st.data.get(key + ".k")
    return 0 if value is None else int(value.shape[0])  # type: ignore[attr-defined]


def _get(st: MLXState, key: str) -> mx.array:
    """KV の内部配列。"""
    value = st.data.get(key)
    if value is None:
        raise ValueError(f"{key} is missing")
    if not isinstance(value, mx.array):
        raise TypeError(f"{key} must be an array")
    return value


def _append(st: MLXState, key: str, value: mx.array) -> None:
    """末尾へ連結する（新しい配列を作る。旧配列は checkpoint が参照し得るので書き換えない）。"""
    old = st.data.get(key)
    st.data[key] = value if old is None else mx.concatenate([old, value], axis=0)  # type: ignore[list-item]
    st.conversation_writes += 1


def _state_dict(value: object) -> dict[str, Any]:
    """indexer 状態の辞書（型を絞る）。"""
    if not isinstance(value, dict):
        raise TypeError("indexer state must be a dict")
    return value


def _as_list(value: object) -> list[int]:
    """N-gram 履歴（Python の int 列）。"""
    return [int(v) for v in value]  # type: ignore[attr-defined]


__all__ = ["HOST_RESIDENT_SUFFIXES", "MLXBackend", "as_mx", "as_np", "configure_metal_wired_limit", "recommended_metal_wired_limit"]
