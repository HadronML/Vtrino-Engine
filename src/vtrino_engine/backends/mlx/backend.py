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
速度は見ない。GDN の再帰と QSA の選択は参照と同じく行ごとの逐次計算。
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import mlx.core as mx
import numpy as np

from vtrino_engine.backends.base import Capabilities, Geometry, Route, Sampling
from vtrino_engine.backends.handles import StateHandle, TensorHandle
from vtrino_engine.backends.mlx import quant as q
from vtrino_engine.backends.mlx.state import MLXState, check_state, clone_data, state_nbytes
from vtrino_engine.backends.ngram_math import ngram_row_ids
from vtrino_engine.backends.torch_device.hooks import KernelHooks
from vtrino_engine.errors import BlockError

BF = mx.bfloat16
F32 = mx.float32
U8 = mx.uint8
I64 = mx.int64
I32 = mx.int32
# MLX backend の差し込み口の語彙（Metal kernel 用）。未登録は参照の式を使う。
KNOWN_MLX_HOOKS: frozenset[str] = frozenset({"linear_fp8_metal"})
# 配布の host 常駐（行だけ引いて MLX へ送る）。N-gram 表（memmap）と embedding。
HOST_RESIDENT_SUFFIXES: tuple[str, ...] = ("embed.weight", ".ple.table")
_DTYPE_NAMES = {"bfloat16": "BF16", "float32": "F32", "uint8": "U8", "int64": "I64", "int32": "I32"}
_MATERIALIZE = {"BF16": (np.uint16, BF), "F32": (np.float32, F32), "U8": (np.uint8, U8), "I64": (np.int64, I64)}


def _metal_or_block() -> None:
    """既定の device が Metal GPU であることを検査する。CPU へ黙って落ちない。"""
    device = mx.default_device()
    if device.type != mx.DeviceType.gpu:
        raise BlockError(f"BLOCK MLX default device is not the GPU ({device}). CPU results do not count as MLX passes")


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


def _group_rms(x: mx.array, weight: mx.array, group: int, eps: float) -> mx.array:
    """group 単位の Gemma RMSNorm（参照 group_rms）。x は BF16 [N, groups*group]。"""
    n = x.shape[0]
    grouped = _f(x).reshape(n, -1, group)
    scaled = grouped * mx.rsqrt(mx.mean(grouped * grouped, axis=-1, keepdims=True) + eps)
    return _bf(scaled.reshape(n, -1) * (1.0 + _f(weight)))


def _gemma_norm(x: mx.array, weight: mx.array, eps: float) -> mx.array:
    """Gemma RMSNorm（1+w）。最後の軸で FP32 計算し BF16 へ丸める（参照 gemma_norm）。"""
    xf = _f(x)
    return _bf(xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps) * (1.0 + _f(weight)))


def _l2_rows(x: mx.array, eps: float) -> mx.array:
    """最後の軸の L2 正規化（FP32 計算、BF16 格納）。"""
    xf = _f(x)
    return _bf(xf * mx.rsqrt(mx.sum(xf * xf, axis=-1, keepdims=True) + eps))


def _neox_rope(x: mx.array, positions: tuple[int, ...], rotary: int, theta: float) -> mx.array:
    """x[N,H,D] の先頭 rotary 幅に NeoX partial RoPE を掛け BF16 へ丸める（参照 neox_rope）。"""
    inv = mx.power(mx.array(theta, dtype=F32), -mx.array(np.arange(0, rotary, 2, dtype=np.float32)) / rotary)
    pos = mx.array(np.array(positions, dtype=np.float32))
    angles = pos[:, None] * inv[None, :]
    cos, sin = mx.cos(angles)[:, None, :], mx.sin(angles)[:, None, :]
    xf = _f(x)
    half = rotary // 2
    first, second = xf[..., :half], xf[..., half:rotary]
    parts = [first * cos - second * sin, second * cos + first * sin]
    if xf.shape[-1] > rotary:
        parts.append(xf[..., rotary:])
    return _bf(mx.concatenate(parts, axis=-1))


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


class MLXBackend:
    """Metal 上の MLX 計算。Backend protocol の全操作を実装する（正しさの版）。"""

    def __init__(self) -> None:
        """Metal GPU で動くことを確かめる（CPU へ黙って落ちない）。差し込み口は空（全て参照の式）。"""
        _metal_or_block()
        self.route_counts: dict[str, int] = {"mlx": 0}
        self.hooks = KernelHooks(known=KNOWN_MLX_HOOKS)

    # --- 能力・配置 ---------------------------------------------------------------------

    def capabilities(self) -> Capabilities:
        """Metal の MLX であることを申告する。性能・実機資格ではない。"""
        return Capabilities("mlx-metal", ("bf16", "fp8-block128", "nvfp4-group16", "kv-k-fp8-v-nvfp4"),
                            "A16-fp32-accumulate-rne-bf16", 262144)

    def place_weights(self, weights: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
        """non-routed を MLX 配列へ写す。host 常駐の表（HOST_RESIDENT_SUFFIXES）は元の表のまま残し、行だけ引く。

        戻り値は（置いた後の重み, host に残した名前）。
        """
        placed: dict[str, Any] = {}
        kept: list[str] = []
        for name, value in weights.items():
            if name.endswith(HOST_RESIDENT_SUFFIXES):
                placed[name] = value
                kept.append(name)
            else:
                placed[name] = as_mx(value)
        return placed, kept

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
            if scale.dtype != BF:
                raise ValueError(f"{name}: FP8 block scale must be BF16")
            wf = q.block_dequant(w, scale)
            out = _bf(wf)
            if not bool(mx.array_equal(_f(out), wf).item()):
                raise ValueError(f"{name}: FP8 restored value cannot be represented exactly in BF16 (rounding would be involved; BLOCK)")
            return out
        raise ValueError(f"{name}: unsupported weight dtype {w.dtype}")

    def _dense_f32(self, weights: Mapping[str, TensorHandle], name: str) -> mx.array:
        """FP32 の行列（BF16 厳密値の広げ）。hc・indexer・PLE の射影が使う。"""
        return _f(self._dense_bf16(weights, name))

    def linear(self, x: TensorHandle, weights: Mapping[str, TensorHandle], name: str) -> mx.array:
        """BF16[N,I] × weights[name] → BF16[N,O]。FP8 は厳密 BF16 に復元してから bf16 matmul（FP32 累積）。

        登録済みの `linear_fp8_metal` があればそれを使う（未登録は参照の式）。
        """
        a = as_mx(x)
        if a.dtype != BF or a.ndim != 2:
            raise ValueError("linear input must be BF16[N,I]")
        if self.hooks.resolve("linear_fp8_metal") == "registered":
            out: mx.array = self.hooks.call("linear_fp8_metal", a, weights, name)
            return out
        wb = self._dense_bf16(weights, name)
        if a.shape[1] != wb.shape[1]:
            raise ValueError("linear inner dimensions do not match")
        return mx.matmul(a, wb.T)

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

    def hc_mix(self, x: TensorHandle, weights: Mapping[str, TensorHandle], cfg: Geometry, prefix: str,
               *, final: bool = False) -> tuple[mx.array, mx.array | None]:
        """HC の mix（参照 hc_mix と同じ順序: norm → down/C → SiLU → up → sigmoid → stream 平均）。"""
        s = as_mx(x)
        width = cfg.streams * cfg.hidden
        if s.dtype != BF or s.ndim != 2 or s.shape[1] != width:
            raise ValueError("hc_mix input must be BF16[N,C*H]")
        n = s.shape[0]
        normed = _group_rms(s, as_mx(weights[prefix + "norm"]), cfg.hidden, cfg.eps)
        down = self._dense_f32(weights, prefix + "down")
        up = self._dense_f32(weights, prefix + "up")
        z = _bf(mx.matmul(_f(normed), down.T) / cfg.streams)
        s1 = _bf(_silu(_f(z)))
        mix_pre = _bf(mx.matmul(_f(s1), up.T))
        mix = _bf(mx.sigmoid(_f(mix_pre))).reshape(n, cfg.streams, cfg.hidden)
        mixed = _bf(mx.mean(_f(mix) * _f(normed).reshape(n, cfg.streams, cfg.hidden), axis=1))
        if final:
            return mixed, None
        inject = self._dense_f32(weights, prefix + "inject")
        logits = _bf(mx.matmul(_f(normed), inject.T) / cfg.streams)
        injection = _bf(2.0 * mx.sigmoid(_f(logits)))
        return mixed, injection

    def hc_combine(self, stream: TensorHandle, sub: TensorHandle, injection: TensorHandle | None,
                   cfg: Geometry) -> mx.array:
        """stream + sub ⊗ injection（None は係数 1）。FP32 加算後 BF16。"""
        s, y = as_mx(stream), as_mx(sub)
        n = s.shape[0]
        if s.shape != (n, cfg.streams * cfg.hidden) or y.shape != (n, cfg.hidden):
            raise ValueError("invalid hc_combine shape")
        coef = mx.ones((n, cfg.streams), dtype=F32) if injection is None else _f(as_mx(injection))
        if coef.shape != (n, cfg.streams):
            raise ValueError("invalid injection shape")
        out = _f(s).reshape(n, cfg.streams, cfg.hidden) + _f(y)[:, None, :] * coef[:, :, None]
        return _bf(out.reshape(n, -1))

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

    def gdn(self, x: TensorHandle, weights: Mapping[str, TensorHandle], state: StateHandle, layer: int,
            cfg: Geometry) -> mx.array:
        """GDN 層の forward（conv4・L2・gate/beta・FP32 再帰 S・RMS・sigmoid(z)）。参照 gdn と同じ順序。"""
        st = check_state(state)
        a = as_mx(x)
        p = f"layers.{layer}.linear_attn."
        n, kh, kd, vh, vd = a.shape[0], cfg.key_heads, cfg.key_dim, cfg.value_heads, cfg.value_dim
        channels = 2 * kh * kd + vh * vd
        conv_ctx = self._state_tensor(st, f"gdn.{layer}.ctx", (channels, cfg.conv_width - 1), BF)
        recur = self._state_tensor(st, f"gdn.{layer}.S", (vh, kd, vd), F32)
        proj = self.linear(a, weights, p + "in_proj_qkv.weight")
        hist = mx.concatenate([_f(conv_ctx).T, _f(proj)], axis=0)
        conv_w = _f(as_mx(weights[p + "conv1d.weight"]))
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
        a_proj = _f(self.linear(a, weights, p + "in_proj_a.weight"))
        b_proj = _f(self.linear(a, weights, p + "in_proj_b.weight"))
        z = _f(self.linear(a, weights, p + "in_proj_z.weight")).reshape(n, vh, vd)
        a_log = _f(as_mx(weights[p + "A_log"]))
        dt_bias = _f(as_mx(weights[p + "dt_bias"]))
        g = -mx.exp(a_log) * _softplus(a_proj + dt_bias)
        beta = mx.sigmoid(b_proj)
        vf = _f(v)
        state_s = recur
        outs = []
        for t in range(n):
            decayed = mx.exp(g[t])[:, None, None] * state_s
            pred = mx.sum(kf[t][:, :, None] * decayed, axis=1)
            delta = beta[t][:, None] * (vf[t] - pred)
            state_s = decayed + kf[t][:, :, None] * delta[:, None, :]
            outs.append(mx.sum(qf[t][:, :, None] * state_s, axis=1))
        u = _bf(mx.stack(outs))
        uf = _f(u)
        norm_w = _f(as_mx(weights[p + "norm.weight"]))
        y = _bf(uf * mx.rsqrt(mx.mean(uf * uf, axis=-1, keepdims=True) + cfg.eps) * norm_w * mx.sigmoid(z))
        st.data[f"gdn.{layer}.ctx"] = new_ctx
        st.data[f"gdn.{layer}.S"] = state_s
        return self.linear(y.reshape(n, vh * vd), weights, p + "out_proj.weight")

    # --- QSA ----------------------------------------------------------------------------

    def qsa_project(self, x: TensorHandle, weights: Mapping[str, TensorHandle], layer: int,
                    positions: tuple[int, ...], cfg: Geometry) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        """Q/gate・K・V の射影と、Q/K の Gemma norm・RoPE（参照 qsa_project と同じ）。"""
        a = as_mx(x)
        p = f"layers.{layer}.self_attn."
        n, qh, kvh, d = a.shape[0], cfg.query_heads, cfg.kv_heads, cfg.head_dim
        pairs = self.linear(a, weights, p + "q_proj.weight").reshape(n, qh, 2, d)
        raw_q, gate = pairs[:, :, 0], pairs[:, :, 1]
        raw_k = self.linear(a, weights, p + "k_proj.weight").reshape(n, kvh, d)
        v = self.linear(a, weights, p + "v_proj.weight").reshape(n, kvh, d)
        q_norm = as_mx(weights[p + "q_norm.weight"])
        k_norm = as_mx(weights[p + "k_norm.weight"])
        qo = _neox_rope(_gemma_norm(raw_q, q_norm, cfg.eps), positions, cfg.rotary_dim, cfg.theta)
        ko = _neox_rope(_gemma_norm(raw_k, k_norm, cfg.eps), positions, cfg.rotary_dim, cfg.theta)
        return qo, ko, v, _bf(gate)

    def qsa_index(self, x: TensorHandle, weights: Mapping[str, TensorHandle], state: StateHandle, layer: int,
                  positions: tuple[int, ...], cfg: Geometry) -> mx.array:
        """決定的 indexer（参照 qsa_index と同じ状態遷移）。packed int32[N, 4·budget+4]、末尾 count。"""
        st = check_state(state)
        a = as_mx(x)
        p = f"layers.{layer}.self_attn.indexer."
        ih, idim, budget = cfg.index_heads, cfg.index_dim, cfg.block_budget
        proj_w = self._dense_f32(weights, p + "index_qk_proj.weight")
        q_norm = as_mx(weights[p + "q_layernorm.weight"])
        k_norm = as_mx(weights[p + "k_layernorm.weight"])
        width = budget * 4 + 4
        key = f"idx.{layer}"
        raw_state = st.data.get(key)
        if raw_state is None:
            if positions and positions[0] != 0:
                raise ValueError("no indexer state except for the first chunk")
            groups_arr = mx.zeros((0, idim), dtype=BF)
            tail_arr = mx.zeros((0, idim), dtype=BF)
            tail_pos: list[int] = []
        else:
            groups_arr = _state_dict(raw_state)["groups"]
            tail_arr = _state_dict(raw_state)["tail"]
            tail_pos = list(_state_dict(raw_state)["tail_pos"])
        groups: list[mx.array] = [groups_arr[i] for i in range(groups_arr.shape[0])]
        tail: list[mx.array] = [tail_arr[i] for i in range(tail_arr.shape[0])]
        packed = np.full((a.shape[0], width), -1, dtype=np.int32)
        packed[:, -1] = 0
        for row, pos in enumerate(positions):
            proj = _bf(mx.matmul(_f(a[row:row + 1]), proj_w.T)[0])
            raw_q = proj[: ih * idim].reshape(1, ih, idim)
            q = _neox_rope(_gemma_norm(raw_q, q_norm, cfg.eps), (pos,), cfg.rotary_dim, cfg.theta)[0]
            tail.append(proj[-idim:])
            tail_pos.append(pos)
            if len(tail) == 4:
                pooled = _bf(mx.mean(_f(mx.stack(tail)), axis=0))
                normed = _gemma_norm(pooled[None, None, :], k_norm, cfg.eps)[0, 0]
                groups.append(_neox_rope(normed[None, None, :], (tail_pos[0],), cfg.rotary_dim, cfg.theta)[0, 0])
                tail, tail_pos = [], []
            if groups:
                keys = _f(mx.stack(groups))
                score = mx.sum(mx.maximum(keys @ _f(q).T, 0.0), axis=1)
                score_np = np.array(score)
                order = np.lexsort((np.arange(len(score_np)), -score_np))[:budget].tolist()
            else:
                order = []
            tokens = [4 * g + j for g in order for j in range(4)]
            tokens.extend(range(4 * len(groups), pos + 1))
            if len(tokens) > width - 1:
                raise ValueError("selected token count exceeds packed width")
            packed[row, : len(tokens)] = np.array(tokens, dtype=np.int32)
            packed[row, -1] = len(tokens)
        st.data[key] = {
            "groups": mx.stack(groups) if groups else mx.zeros((0, idim), dtype=BF),
            "tail": mx.stack(tail) if tail else mx.zeros((0, idim), dtype=BF),
            "tail_pos": tuple(tail_pos),
        }
        return mx.array(packed)

    def qsa_attention(self, q: TensorHandle, gate: TensorHandle, selection: TensorHandle, state: StateHandle,
                      layer: int, positions: tuple[int, ...], cfg: Geometry) -> mx.array:
        """選択 ID の KV だけを復元して attention（参照 qsa_attention と同じ丸め）。BF16[N, QH*D]。"""
        st = check_state(state)
        qt, gt, sel = as_mx(q), as_mx(gate), as_np(selection)
        n = qt.shape[0]
        if len(positions) != n:
            raise ValueError("positions must match the number of queries")
        width = cfg.block_budget * 4 + 4
        if sel.dtype != np.int32 or sel.shape != (n, width):
            raise ValueError("selection must be int32[N, width]")
        group = cfg.query_heads // cfg.kv_heads
        kv_map = mx.arange(cfg.query_heads, dtype=I32) // group
        rows: list[mx.array] = []
        for row in range(n):
            count = int(sel[row, -1])
            ids = tuple(int(i) for i in sel[row, :count].tolist())
            if count < 1 or len(set(ids)) != len(ids) or any(i > positions[row] for i in ids):
                raise ValueError("invalid selection: empty, duplicate, or future reference")
            keys, values = self.kv_gather(st, layer, ids)
            kexp = _f(mx.take(_f(keys), kv_map, axis=1))
            vexp = _f(mx.take(_f(values), kv_map, axis=1))
            logits = mx.sum(kexp * _f(qt[row])[None, :, :], axis=-1) * (cfg.head_dim ** -0.5)
            prob = _bf(mx.softmax(logits.T, axis=-1, precise=True))
            u = _bf(mx.sum(_f(prob.T)[:, :, None] * vexp, axis=0))
            rows.append(_f(u))
        out = mx.stack(rows)
        gated = _bf(out * mx.sigmoid(_f(gt)))
        return gated.reshape(n, cfg.query_heads * cfg.head_dim)

    # --- PLE ----------------------------------------------------------------------------

    def ple(self, x: TensorHandle, tokens: tuple[int, ...], weights: Mapping[str, TensorHandle], state: StateHandle,
            layer: int, cfg: Geometry) -> mx.array:
        """PLE の残差加算（参照 ple と同じ式・状態）。N-gram 行は host の表から必要行だけ復元する。"""
        st = check_state(state)
        h = as_mx(x)
        p = f"layers.{layer}.ple."
        n = h.shape[0]
        if len(tokens) != n or any(type(t) is not int or not 0 <= t < cfg.vocab for t in tokens):
            raise ValueError("invalid PLE token")
        heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram
        hkey = f"ngram.{layer}.history"
        history = list(_as_list(st.data.get(hkey, [cfg.eos] * (cfg.ngram_size - 1))))
        rows, new_history = ngram_row_ids(cfg, tokens, history)
        st.data[hkey] = new_history
        ids = np.array(rows, dtype=np.int64).reshape(n * heads)
        table_rows = self.host_rows(weights[p + "table"], ids, "ple table")
        table_global = float(as_np(weights[p + "table.global"]).reshape(-1)[0])
        emb = (q.e4m3_decode(table_rows) * table_global).reshape(n, -1)
        if emb.shape[1] != cfg.ple_dim:
            raise ValueError("PLE embedding width does not match ple_dim")
        emb_b = _bf(emb)
        key = _group_rms(_bf(mx.matmul(_f(emb_b), self._dense_f32(weights, p + "key_proj").T)),
                         as_mx(weights[p + "norm_key"]), cfg.hidden, cfg.eps)
        value = _bf(mx.matmul(_f(emb_b), self._dense_f32(weights, p + "value_proj").T))
        query = _group_rms(h, as_mx(weights[p + "norm_query"]), cfg.hidden, cfg.eps)
        key3 = _f(key).reshape(n, cfg.streams, cfg.hidden)
        query3 = _f(query).reshape(n, cfg.streams, cfg.hidden)
        gate_raw = _bf(mx.sum(key3 * query3, axis=-1) / math.sqrt(cfg.hidden))
        gate = _bf(mx.sqrt(mx.maximum(mx.abs(_f(gate_raw)), 1e-6)) * mx.sign(_f(gate_raw)))
        sg = _bf(mx.sigmoid(_f(gate)))
        gated = _bf(_f(sg)[:, :, None] * _f(value)[:, None, :]).reshape(n, cfg.streams * cfg.hidden)
        normed = _group_rms(gated, as_mx(weights[p + "norm_conv"]), cfg.hidden, cfg.eps)
        span = (cfg.ple_conv - 1) * cfg.ngram_size
        ctx = self._state_tensor(st, f"ple.{layer}.conv", (span, cfg.streams * cfg.hidden), BF)
        padded = mx.concatenate([_f(ctx), _f(normed)], axis=0)
        conv_w = _f(as_mx(weights[p + "conv1d.weight"]))
        raw = mx.zeros((n, cfg.streams * cfg.hidden), dtype=F32)
        for j in range(cfg.ple_conv):
            raw = raw + padded[j * cfg.ngram_size:j * cfg.ngram_size + n] * conv_w[:, j]
        conv = _bf(raw)
        out = _bf(_f(gated) + _silu(_f(conv)))
        st.data[f"ple.{layer}.conv"] = _bf(padded[-span:])
        return _bf(_f(h) + _f(out))

    # --- routing・MoE ---------------------------------------------------------------------

    def observe(self, logits: TensorHandle) -> tuple[tuple[float, ...], ...]:
        """mask 前 logits の上位 10（同点は ID 昇順）だけを FP64 softmax して token ごとの質量にする（host の FP64）。"""
        a = as_np(logits).astype(np.float64)
        if a.ndim != 2 or a.shape[1] < 10:
            raise ValueError("observe requires [N,E] with E>=10")
        top = np.argsort(-a, axis=-1, kind="stable")[:, :10]
        vals = np.take_along_axis(a, top, axis=1)
        e = np.exp(vals - vals.max(axis=1, keepdims=True))
        mass = np.zeros_like(a)
        np.put_along_axis(mass, top, e / e.sum(axis=1, keepdims=True), axis=1)
        return tuple(tuple(float(v) for v in row) for row in mass.tolist())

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

    def routed_moe(self, x: TensorHandle, route: Route, experts: Mapping[int, Mapping[str, TensorHandle]],
                   expert_map: Mapping[int, int]) -> mx.array:
        """logical ID を slot へ写して選ばれた expert だけを NVFP4 W4A16 で計算し、logical ID 昇順の FP32 で加算する。"""
        a = as_mx(x)
        ids = as_np(route.ids)
        rw = as_np(route.weights)
        n = a.shape[0]
        if ids.dtype != np.int64 or ids.shape != (n, 10) or rw.shape != ids.shape or rw.dtype != np.float32:
            raise ValueError("invalid route dtype/shape")
        if bool((rw < 0).any()) or not np.allclose(rw.sum(-1), 1.0, atol=1e-6, rtol=0):
            raise ValueError("route weights are not normalized")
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
        return _bf(out)

    def shared_expert(self, x: TensorHandle, weights: Mapping[str, TensorHandle], prefix: str) -> mx.array:
        """shared SwiGLU と scalar sigmoid gate（参照と同じ）。"""
        a = as_mx(x)
        gate = self.linear(a, weights, prefix + "shared_expert.gate_proj.weight")
        up = self.linear(a, weights, prefix + "shared_expert.up_proj.weight")
        mixed = _bf(_f(_bf(_silu(_f(gate)))) * _f(up))
        down = self.linear(mixed, weights, prefix + "shared_expert.down_proj.weight")
        scalar_gate = _f(self.linear(a, weights, prefix + "shared_expert_gate.weight"))
        return _bf(_f(down) * mx.sigmoid(scalar_gate))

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
        k_code = q.e4m3_encode(_f(kt) / k_scale)
        vf = _f(vt)
        amax = mx.max(mx.abs(vf), axis=-1, keepdims=True)
        global_ = mx.where(amax > 0, amax / q.NVFP4_GLOBAL_DIVISOR, mx.ones_like(amax))
        v_data, v_block = q.nvfp4_encode(vf, global_)
        _append(st, key + ".k", k_code)
        _append(st, key + ".v", v_data)
        _append(st, key + ".vs", v_block)
        _append(st, key + ".vg", _f(global_))
        st.data[key + ".scale"] = k_scale

    def kv_gather(self, state: StateHandle, layer: int, ids: tuple[int, ...]) -> tuple[mx.array, mx.array]:
        """選択 token だけを BF16 に戻す（K は code×scale、V は E2M1×block×global）。存在しない位置は拒否する。"""
        st = check_state(state)
        key = f"kv.{layer}"
        length = _kv_length(st, key)
        if not ids or any(type(i) is not int or not 0 <= i < length for i in ids):
            raise ValueError("KV gather ID out of range")
        index = mx.array(np.array(ids, dtype=np.int64))
        scale = st.data[key + ".scale"]
        if not isinstance(scale, float):
            raise TypeError(f"{key}.scale must be a float")
        k = _bf(q.e4m3_decode(mx.take(_get(st, key + ".k"), index, axis=0)) * scale)
        v = q.nvfp4_decode(mx.take(_get(st, key + ".v"), index, axis=0), mx.take(_get(st, key + ".vs"), index, axis=0),
                           mx.take(_get(st, key + ".vg"), index, axis=0))
        return k, v

    def kv_truncate(self, state: StateHandle, layer: int, length: int) -> None:
        """有効長を縮める。伸長・負数・frozen は拒否する。"""
        st = check_state(state)
        if st.frozen or type(length) is not int or not 0 <= length <= _kv_length(st, f"kv.{layer}"):
            raise ValueError("invalid KV truncate length")
        for suffix in ("k", "v", "vs", "vg"):
            key = f"kv.{layer}.{suffix}"
            if key in st.data:
                st.data[key] = _get(st, key)[:length]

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
        order = np.argsort(-a, kind="stable")
        if policy.top_k:
            order = order[: policy.top_k]
        probs = _softmax_np(a[order])
        keep = probs >= probs[0] * policy.min_p
        order, probs = order[keep], probs[keep]
        cum = np.cumsum(probs)
        keep_top_p = (cum - probs) < policy.top_p
        order, probs = order[keep_top_p], probs[keep_top_p]
        probs = probs / probs.sum()
        index = int(np.searchsorted(np.cumsum(probs), uniform, side="right"))
        return int(order[min(index, len(order) - 1)])

    # --- 状態・同期 --------------------------------------------------------------------------

    def new_state(self, cfg: Geometry, identity: str) -> MLXState:
        """空の単一 sequence 状態。identity は空でない必要がある。"""
        if not identity:
            raise ValueError("state identity is empty")
        return MLXState(cfg, identity)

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

    def state_bytes(self, state: StateHandle) -> int:
        """保持している tensor payload の byte 数。"""
        return state_nbytes(check_state(state).data)

    def synchronize(self) -> None:
        """MLX の遅延評価を完了させる（失敗は例外として伝播する）。"""
        mx.synchronize()

    def capabilities_device(self) -> str:
        """実行 device（検査用）。"""
        return str(mx.default_device())


# --- 内部 ---------------------------------------------------------------------------------


def _is_torch_bf16(value: Any) -> bool:
    """torch の bf16 tensor か（import はしない。torch 側の型名で判定）。"""
    return bool(hasattr(value, "numpy") and str(getattr(value, "dtype", "")) == "torch.bfloat16")


def _softmax_np(x: np.ndarray) -> np.ndarray:
    """FP64 の softmax（最大値を引く）。"""
    e: np.ndarray = np.exp(x - x.max())
    out: np.ndarray = e / e.sum()
    return out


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


def _state_dict(value: object) -> dict[str, Any]:
    """indexer 状態の辞書（型を絞る）。"""
    if not isinstance(value, dict):
        raise TypeError("indexer state must be a dict")
    return value


def _as_list(value: object) -> list[int]:
    """N-gram 履歴（Python の int 列）。"""
    return [int(v) for v in value]  # type: ignore[attr-defined]


__all__ = ["HOST_RESIDENT_SUFFIXES", "MLXBackend", "as_mx", "as_np"]
