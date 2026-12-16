"""DFlash2 drafter の MLX 版（E-G）。reference（`backends/reference/drafter.py`・torch）の式を MLX で書き直す。

torch を読まない（MLX 経路へ持ち込まない方針）。dtype の規則は reference と同じ:
- 重み（fc・層・selector）は FP32。入力の tap と embed・lm_head は BF16。
- `_rms` は FP32 で計算し、入力の dtype（BF16 または FP32）へ戻す。
- 注意の score・softmax は FP32。RoPE は FP32 で計算し dtype へ戻す。
- logits は `pred_hidden`（BF16 へ丸めた値）と lm_head（BF16）の matmul の FP32 結果。

出典: `backends/reference/drafter.py`（学習側 Vtrino-V1-Flash の式を移植したもの）。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import numpy as np

from vtrino_engine.errors import BlockError

BF = mx.bfloat16
F32 = mx.float32
BLOCK_CHOICES: tuple[int, ...] = (4, 8)


@dataclass(frozen=True)
class MLXDrafterShape:
    """drafter の形状（reference の DrafterShape と同じ項目・同じ検査）。"""

    hidden: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    intermediate: int
    layer_ids: tuple[int, ...]
    vocab: int
    mask_id: int
    rank: int
    top_k: int
    group: int
    taps: int
    window: int
    rope_theta: float
    eps: float

    def __post_init__(self) -> None:
        """形状の前提を検査する（外れたら BLOCK）。"""
        if self.heads % self.kv_heads or self.head_dim % 2 or self.head_dim < 2:
            raise BlockError("BLOCK drafter head geometry (heads % kv_heads, even head_dim)")
        if self.hidden % self.group or self.taps != 2 or self.window < 2 or self.top_k < 1 or self.rank < 1:
            raise BlockError("BLOCK drafter conv/window/selector geometry")
        if len(self.layer_ids) != self.layers:
            raise BlockError("BLOCK drafter layer_ids must match layer count")

    @property
    def context_features(self) -> int:
        """target の tap 数 × hidden（文脈の fc 入力幅）。"""
        return len(self.layer_ids) * self.hidden

    def tensor_shapes(self) -> dict[str, tuple[int, ...]]:
        """reference と同じ名前・形状の表（backbone. を外した名前）。"""
        h, groups = self.hidden, self.hidden // self.group
        q_out, kv_out = self.heads * self.head_dim, self.kv_heads * self.head_dim
        shapes: dict[str, tuple[int, ...]] = {
            "fc.weight": (h, self.context_features),
            "hidden_norm.weight": (h,),
            "norm.weight": (h,),
            "candidate_selector.hidden_projection.weight": (self.rank, h),
            "candidate_selector.predecessor_codebook": (self.vocab, self.rank),
            "candidate_selector.successor_codebook": (self.vocab, self.rank),
        }
        for i in range(self.layers):
            p = f"layers.{i}."
            shapes.update({
                p + "input_layernorm.weight": (h,),
                p + "post_attention_layernorm.weight": (h,),
                p + "self_attn.q_proj.weight": (q_out, h),
                p + "self_attn.k_proj.weight": (kv_out, h),
                p + "self_attn.v_proj.weight": (kv_out, h),
                p + "self_attn.o_proj.weight": (h, q_out),
                p + "self_attn.q_norm.weight": (self.head_dim,),
                p + "self_attn.k_norm.weight": (self.head_dim,),
                p + "mlp.gate_proj.weight": (self.intermediate, h),
                p + "mlp.up_proj.weight": (self.intermediate, h),
                p + "mlp.down_proj.weight": (h, self.intermediate),
            })
            for conv in ("attention_conv", "mlp_conv"):
                shapes[p + conv + ".base_kernel"] = (2, self.taps, h)
                shapes[p + conv + ".kernel_projection.weight"] = (2 * self.taps * groups, h)
        return shapes


class MLXPackedWeights(Mapping[str, mx.array]):
    """E-H28: MLX drafter の重みを NVFP4（線形 36 本）＋BF16 raw（codebook）のまま省メモリ常駐する Mapping。

    従来の BF16 全展開（0.918 GiB）＋FP32 codebook（0.474 GiB）＝ 1.392 GiB から、
    NVFP4 常駐（0.273 GiB）＋BF16 codebook（0.237 GiB）＝ 0.510 GiB（−0.882 GiB）へ削減する（値は bit 完全一致）。
    """

    def __init__(
        self,
        *,
        nvfp4: dict[str, tuple[mx.array, mx.array, mx.array]],
        bf16_raw: dict[str, mx.array],
        dense: dict[str, mx.array],
    ) -> None:
        self._nvfp4: dict[str, tuple[mx.array, mx.array, mx.array]] = dict(nvfp4)
        self._nvfp4_u32: dict[str, tuple[mx.array, mx.array, mx.array]] = {}
        self._fused_qkv: dict[int, tuple[mx.array, mx.array, int, int, int, mx.array, mx.array, mx.array]] = {}
        self._fused_gu: dict[int, tuple[mx.array, mx.array, int, mx.array, mx.array]] = {}
        fused_names: set[str] = set()
        to_eval: list[mx.array] = []
        # 実寸ドラフターでは層ごとの (q,k,v) と (gate,up) を 1 本の連続 NVFP4 配列へ結合し、
        # 個別参照はゼロコピーのスライス view で保持する（追加メモリ 0・起動回数半減・値完全一致）
        layer_idx = 0
        while f"layers.{layer_idx}.self_attn.q_proj.weight" in self._nvfp4:
            p_a = f"layers.{layer_idx}.self_attn."
            qn, kn, vn = p_a + "q_proj.weight", p_a + "k_proj.weight", p_a + "v_proj.weight"
            if qn in self._nvfp4 and kn in self._nvfp4 and vn in self._nvfp4:
                dq, sq, gq = self._nvfp4[qn]
                dk, sk, gk = self._nvfp4[kn]
                dv, sv, gv = self._nvfp4[vn]
                if (dq.ndim == 2 and dk.ndim == 2 and dv.ndim == 2
                        and dq.shape[1] == dk.shape[1] == dv.shape[1]
                        and min(int(dq.shape[0]), int(dk.shape[0]), int(dv.shape[0])) * int(dq.shape[1]) * 2 >= 262_144):
                    oq, ok, ov = int(dq.shape[0]), int(dk.shape[0]), int(dv.shape[0])
                    d_qkv_u8 = mx.concatenate([mx.contiguous(dq), mx.contiguous(dk), mx.contiguous(dv)], axis=0)
                    s_qkv = mx.concatenate([mx.contiguous(sq), mx.contiguous(sk), mx.contiguous(sv)], axis=0)
                    d_qkv_u32 = d_qkv_u8.view(mx.uint32)
                    self._fused_qkv[layer_idx] = (d_qkv_u32, s_qkv, oq, ok, ov, gq, gk, gv)
                    self._nvfp4[qn] = (d_qkv_u8[:oq], s_qkv[:oq], gq)
                    self._nvfp4[kn] = (d_qkv_u8[oq:oq + ok], s_qkv[oq:oq + ok], gk)
                    self._nvfp4[vn] = (d_qkv_u8[oq + ok:], s_qkv[oq + ok:], gv)
                    self._nvfp4_u32[qn] = (d_qkv_u32[:oq], s_qkv[:oq], gq)
                    self._nvfp4_u32[kn] = (d_qkv_u32[oq:oq + ok], s_qkv[oq:oq + ok], gk)
                    self._nvfp4_u32[vn] = (d_qkv_u32[oq + ok:], s_qkv[oq + ok:], gv)
                    fused_names.update((qn, kn, vn))
                    to_eval.extend((d_qkv_u8, d_qkv_u32, s_qkv, gq, gk, gv))
            p_m = f"layers.{layer_idx}.mlp."
            gn, un = p_m + "gate_proj.weight", p_m + "up_proj.weight"
            if gn in self._nvfp4 and un in self._nvfp4:
                dg, sg, gg = self._nvfp4[gn]
                du, su, gu = self._nvfp4[un]
                if (dg.ndim == 2 and du.ndim == 2 and dg.shape[1] == du.shape[1]
                        and int(dg.shape[0]) * int(dg.shape[1]) * 2 >= 262_144):
                    og = int(dg.shape[0])
                    d_gu_u8 = mx.concatenate([mx.contiguous(dg), mx.contiguous(du)], axis=0)
                    s_gu = mx.concatenate([mx.contiguous(sg), mx.contiguous(su)], axis=0)
                    d_gu_u32 = d_gu_u8.view(mx.uint32)
                    self._fused_gu[layer_idx] = (d_gu_u32, s_gu, og, gg, gu)
                    self._nvfp4[gn] = (d_gu_u8[:og], s_gu[:og], gg)
                    self._nvfp4[un] = (d_gu_u8[og:], s_gu[og:], gu)
                    self._nvfp4_u32[gn] = (d_gu_u32[:og], s_gu[:og], gg)
                    self._nvfp4_u32[un] = (d_gu_u32[og:], s_gu[og:], gu)
                    fused_names.update((gn, un))
                    to_eval.extend((d_gu_u8, d_gu_u32, s_gu, gg, gu))
            layer_idx += 1
        for k, (d, s, g) in self._nvfp4.items():
            if k not in fused_names:
                d_u32 = mx.contiguous(d).view(mx.uint32)
                self._nvfp4_u32[k] = (d_u32, s, g)
                to_eval.extend((d_u32, s, g))
        self._bf16_raw = bf16_raw
        self._dense = dense
        # 別スレッド（vtrino serve の生成ワーカー等）から参照しても MLX のスレッド別ストリーム例外が出ないよう実体化する
        to_eval.extend(self._bf16_raw.values())
        to_eval.extend(self._dense.values())
        if to_eval:
            mx.eval(*to_eval)

    def nvfp4_packed(self, name: str) -> tuple[mx.array, mx.array, mx.array] | None:
        """NVFP4 線形重みを `(uint32[O, K//8], scale uint8[O, K//16], global FP32[1])` で返す（非対象なら None）。"""
        return self._nvfp4_u32.get(name)

    def fused_qkv(self, layer: int) -> tuple[mx.array, mx.array, int, int, int, mx.array, mx.array, mx.array] | None:
        """層 layer の結合済み QKV NVFP4 重み `(w_u32, s, oq, ok, ov, gq, gk, gv)` を返す。"""
        return self._fused_qkv.get(layer)

    def fused_gu(self, layer: int) -> tuple[mx.array, mx.array, int, mx.array, mx.array] | None:
        """層 layer の結合済み Gate+Up NVFP4 重み `(w_u32, s, og, gg, gu)` を返す。"""
        return self._fused_gu.get(layer)

    def __getitem__(self, name: str) -> mx.array:
        if name in self._nvfp4:
            from vtrino_engine.backends.mlx.quant import nvfp4_decode

            data, scale, global_ = self._nvfp4[name]
            return nvfp4_decode(data, scale, global_)
        if name in self._bf16_raw:
            return self._bf16_raw[name].astype(mx.float32)
        return self._dense[name]

    def __iter__(self) -> Any:
        yield from self._nvfp4
        yield from self._bf16_raw
        yield from self._dense

    def __len__(self) -> int:
        return len(self._nvfp4) + len(self._bf16_raw) + len(self._dense)

    def __contains__(self, name: object) -> bool:
        return name in self._nvfp4 or name in self._bf16_raw or name in self._dense

    def pop(self, name: str) -> mx.array:
        """非線形の tensor を取り出す（codebook 退避用）。"""
        if name in self._bf16_raw:
            return self._bf16_raw.pop(name)
        return self._dense.pop(name)

    def pop_codebook_numpy(self, name: str) -> np.ndarray:
        """codebook を BF16 の raw `uint16`（半分の RAM）または FP32 numpy として取り出す。"""
        if name in self._bf16_raw:
            arr = self._bf16_raw.pop(name)
            if arr.dtype == mx.bfloat16:
                out = np.array(arr.view(mx.uint16), copy=True)
                out.setflags(write=False)
                return out
            out = np.array(arr.astype(mx.float32), copy=True)
            out.setflags(write=False)
            return out
        out = np.array(self._dense.pop(name), copy=True)
        out.setflags(write=False)
        return out


MLXWeights = Mapping[str, mx.array]


def mlx_weights(shape: MLXDrafterShape, tensors: Mapping[str, Any]) -> MLXPackedWeights:
    """配布の形式（NVFP4 の線形 36 本＋BF16）を検査し、省メモリ常駐の `MLXPackedWeights` を作る（E-H28）。

    名前・形・dtype は `dist.drafter_layout` と 1 対 1（欠落・余剰・形状違い・dtype 違いは BLOCK）。
    線形 36 本は NVFP4 のまま常駐して参照時に `nvfp4_decode` で BF16 復元（bit 完全一致）、codebook は BF16 raw のまま保持する。
    """
    from vtrino_engine.dist.drafter_layout import file_layout, is_linear

    logical = shape.tensor_shapes()
    expected = file_layout(logical)
    actual: dict[str, tuple[str, tuple[int, ...]]] = {}
    for name, value in tensors.items():
        actual[name] = (_mlx_dtype_name(name, value), tuple(value.shape))
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    if missing or extra:
        raise BlockError(f"BLOCK drafter tensor names missing={missing[:3]} extra={extra[:3]}")
    for name, want in expected.items():
        if actual[name] != want:
            raise BlockError(f"BLOCK drafter tensor {name} is {actual[name]}, expected {want}")
    nvfp4: dict[str, tuple[mx.array, mx.array, mx.array]] = {}
    bf16_raw: dict[str, mx.array] = {}
    dense: dict[str, mx.array] = {}
    for name in logical:
        if is_linear(name):
            base = name.removesuffix(".weight")
            data = tensors[base + ".weight"]
            scale = tensors[base + ".weight_scale"]
            global_ = mx.array(np.asarray(tensors[base + ".weight_scale_2"], dtype=np.float32)).reshape(())
            data_mx = data if isinstance(data, mx.array) else mx.array(np.asarray(data))
            scale_mx = scale if isinstance(scale, mx.array) else mx.array(np.asarray(scale))
            nvfp4[name] = (data_mx, scale_mx, global_)
        elif name.endswith("_codebook"):
            val = tensors[name]
            arr = val if isinstance(val, mx.array) else mx.array(np.asarray(val))
            if tuple(arr.shape) != logical[name]:
                raise BlockError(f"BLOCK drafter tensor shape {name}={tuple(arr.shape)} expected {logical[name]}")
            bf16_raw[name] = arr
        else:
            arr = _as_f32(tensors[name])
            if tuple(arr.shape) != logical[name]:
                raise BlockError(f"BLOCK drafter tensor shape {name}={tuple(arr.shape)} expected {logical[name]}")
            dense[name] = arr
    return MLXPackedWeights(nvfp4=nvfp4, bf16_raw=bf16_raw, dense=dense)


def _as_f32(value: Any) -> mx.array:
    """非線形の値を FP32 の mx 配列にする（BF16 の mx 配列は numpy を経由せず mx の astype で変換する）。"""
    array = value if isinstance(value, mx.array) else mx.array(np.asarray(value))
    return array.astype(mx.float32)


def _mlx_dtype_name(name: str, value: Any) -> str:
    """配布の dtype 名（検査用）。F8_E4M3 の scale は uint8 の raw code、BF16 の値は mx/numpy の dtype から判定する。

    mx 配列と numpy 配列の両方を受ける（numpy の uint8 は U8、float32 は F32。BF16 は mx の dtype だけ）。
    """
    if name.endswith(".weight_scale"):
        return "F8_E4M3"
    dtype = getattr(value, "dtype", None)
    if dtype == mx.bfloat16:
        return "BF16"
    if dtype == mx.float32 or (isinstance(value, np.ndarray) and dtype == np.float32):
        return "F32"
    if dtype == mx.uint8 or (isinstance(value, np.ndarray) and dtype == np.uint8):
        return "U8"
    return str(dtype)



@dataclass(frozen=True)
class MLXDraftResult:
    """1 block の草案（reference の DraftResult と同じ項目）。hidden は位置 1..B-1、logits は [B-1, V]（FP32）。"""

    draft_tokens: tuple[int, ...]
    candidate_ids: np.ndarray
    path_indices: tuple[int, ...]
    logits: mx.array
    hidden: mx.array


@mx.compile
def _rms_f32_c(x: mx.array, weight: mx.array, eps: float) -> mx.array:
    return mx.fast.rms_norm(x.astype(F32), weight.astype(F32), eps)


def _rms(x: mx.array, weight: mx.array, eps: float) -> mx.array:
    """RMSNorm（FP32 で正規化し weight を掛け、入力の dtype へ戻す）。`mx.fast.rms_norm` で融合実行。"""
    if x.dtype == F32:
        return _rms_f32_c(x, weight, eps)
    return _rms_f32_c(x, weight, eps).astype(x.dtype)


_DRAFTER_ROPE_INV_CACHE: dict[tuple[int, float], np.ndarray] = {}
_DRAFTER_CONV_KEEP_CACHE: dict[tuple[int, int, int], mx.array] = {}
_DRAFTER_MASK_CACHE: dict[tuple[int, int, int, int], mx.array] = {}


def _rope_cos_sin(positions: np.ndarray, head_dim: int, theta: float) -> tuple[mx.array, mx.array]:
    """neox 形式の cos/sin（FP32）。reference の _rope_cos_sin と同じ式。"""
    key = (head_dim, theta)
    inv = _DRAFTER_ROPE_INV_CACHE.get(key)
    if inv is None:
        half = head_dim // 2
        inv = np.float32(1.0) / (np.float32(theta) ** (np.arange(0, half, dtype=np.float32) / np.float32(half)))
        _DRAFTER_ROPE_INV_CACHE[key] = inv
    angles = positions.astype(np.float32)[:, None] * inv[None, :]
    emb = np.concatenate([angles, angles], axis=-1)
    emb_mx = mx.array(emb)
    return mx.cos(emb_mx), mx.sin(emb_mx)


@mx.compile
def _apply_rope_f32_c(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    x32 = x.astype(F32)
    rotated = mx.concatenate([-x32[..., half:], x32[..., :half]], axis=-1)
    return x32 * cos[:, None, :] + rotated * sin[:, None, :]


def _apply_rope(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """x [N, heads, head_dim] に neox RoPE（FP32 計算・dtype 復元）。"""
    out = _apply_rope_f32_c(x, cos, sin)
    return out if x.dtype == F32 else out.astype(x.dtype)


def _block_mask(n: int, block: int, window: int, ctx: int) -> mx.array:
    """query の可視マスク（True が可視）。block 内は双方向。文脈は block 先頭より前の直近 (window-1) 位置だけ。"""
    mkey = (n, block, window, ctx)
    hit = _DRAFTER_MASK_CACHE.get(mkey)
    if hit is not None:
        return hit
    q = np.arange(n)
    k = np.arange(ctx + n)
    block_of_q = q // block
    block_of_k = (k - ctx) // block
    in_block = (k[None, :] >= ctx) & (block_of_k[None, :] == block_of_q[:, None])
    block_start = ctx + block_of_q * block
    lo = block_start[:, None] - (window - 1)
    in_ctx = (k[None, :] < ctx) & (k[None, :] >= lo)
    out = mx.array(in_block | in_ctx)
    if len(_DRAFTER_MASK_CACHE) < 128:
        _DRAFTER_MASK_CACHE[mkey] = out
    return out


@mx.compile
def _grouped_conv_t2_c(hidden: mx.array, delta: mx.array, base: mx.array, keep: mx.array) -> mx.array:
    """`taps=2` の GroupedConv を 1 融合グラフで実行する（`_grouped_conv` と bit 一致）。"""
    n, groups, group = delta.shape[0], delta.shape[2], hidden.shape[1] // delta.shape[2]
    blocks = hidden.reshape(n, groups, group)
    coefficients = base.reshape(1, 2, groups, group) + delta[..., None]
    out = coefficients[:, 0] * blocks
    shifted = mx.concatenate([mx.zeros((1, groups, group), dtype=blocks.dtype), blocks[:-1]], axis=0)
    shifted = mx.where(keep, shifted, mx.zeros_like(shifted))
    return (out + coefficients[:, 1] * shifted).reshape(n, groups * group)


@mx.compile
def _swiglu_fused_gu_c(gu_raw: mx.array, gg: mx.array, gu: mx.array, og: int) -> mx.array:
    gate = gu_raw[:, :og] * gg
    up = gu_raw[:, og:] * gu
    return (gate * mx.sigmoid(gate)) * up


@mx.compile
def _qkv_post_c(
    qkv_raw: mx.array,
    gq: mx.array,
    gk: mx.array,
    gv: mx.array,
    q_norm_w: mx.array,
    k_norm_w: mx.array,
    cos: mx.array,
    sin: mx.array,
    oq: int,
    ok: int,
    heads: int,
    kv_heads: int,
    head_dim: int,
    eps: float,
) -> tuple[mx.array, mx.array, mx.array]:
    n = qkv_raw.shape[0]
    q = (qkv_raw[:, :oq] * gq).reshape(n, heads, head_dim)
    k = (qkv_raw[:, oq:oq + ok] * gk).reshape(n, kv_heads, head_dim)
    v = (qkv_raw[:, oq + ok:] * gv).reshape(n, kv_heads, head_dim)
    q = mx.fast.rms_norm(q, q_norm_w, eps)
    k = mx.fast.rms_norm(k, k_norm_w, eps)
    half = head_dim // 2
    q_rot = mx.concatenate([-q[..., half:], q[..., :half]], axis=-1)
    k_rot = mx.concatenate([-k[..., half:], k[..., :half]], axis=-1)
    q = q * cos[:, None, :] + q_rot * sin[:, None, :]
    k = k * cos[:, None, :] + k_rot * sin[:, None, :]
    return q, k, v


def _grouped_conv(hidden: mx.array, delta: mx.array, base: mx.array, block: int, groups: int, group: int,
                  taps: int) -> mx.array:
    """学習側 grouped_conv と同じ式。位置 i の tap t は同じ block 内の i−t だけを読む。"""
    n, h = hidden.shape
    if h != groups * group or delta.shape != (n, taps, groups) or base.shape != (taps, h):
        raise BlockError("BLOCK grouped conv shape")
    if n % block:
        raise BlockError("BLOCK grouped conv length must be a multiple of block")
    if taps == 2:
        ckey = (n, block, 1)
        keep = _DRAFTER_CONV_KEEP_CACHE.get(ckey)
        if keep is None:
            keep = mx.array(((np.arange(n) % block) >= 1).reshape(-1, 1, 1))
            if len(_DRAFTER_CONV_KEEP_CACHE) < 32:
                _DRAFTER_CONV_KEEP_CACHE[ckey] = keep
        return _grouped_conv_t2_c(hidden, delta, base, keep)
    blocks = hidden.reshape(n, groups, group)
    coefficients = base.reshape(1, taps, groups, group) + delta[..., None]
    out = coefficients[:, 0] * blocks
    for tap in range(1, taps):
        shifted = mx.concatenate([mx.zeros((tap, groups, group), dtype=blocks.dtype), blocks[:-tap]], axis=0)
        ckey = (n, block, tap)
        keep = _DRAFTER_CONV_KEEP_CACHE.get(ckey)
        if keep is None:
            keep = mx.array(((np.arange(n) % block) >= tap).reshape(-1, 1, 1))
            if len(_DRAFTER_CONV_KEEP_CACHE) < 32:
                _DRAFTER_CONV_KEEP_CACHE[ckey] = keep
        shifted = mx.where(keep, shifted, mx.zeros_like(shifted))
        out = out + coefficients[:, tap] * shifted
    return out.reshape(n, h)


def _linear(x: mx.array, weights: MLXWeights, name: str) -> mx.array:
    """drafter 用の線形射影 `x @ W.T`。NVFP4 常駐重みは BF16 全展開せず直接計算する。

    実寸ドラフター（`O*K >= 262144`）では MLX 組み込み NVFP4 `quantized_matmul`（BF16 入力・約 2 倍高速）を使い、
    小規模テストフィクスチャでは FP32 参照一致の `nvfp4_linear_f32` を維持する。
    """
    if isinstance(weights, MLXPackedWeights) and mx.default_device().type == mx.DeviceType.gpu:
        packed = weights.nvfp4_packed(name)
        if packed is not None:
            w_u32, scale, global_ = packed
            o_dim, k_packed = int(w_u32.shape[0]), int(w_u32.shape[1])
            if o_dim * (k_packed * 8) >= 262_144:
                return (
                    mx.quantized_matmul(
                        x.astype(mx.bfloat16), w_u32, scale,
                        transpose=True, group_size=16, bits=4, mode="nvfp4",
                    ).astype(F32) * global_
                )
            xf = x.astype(F32)
            n = int(xf.shape[0])
            if n <= 256:
                from vtrino_engine.backends.mlx.nvfp4_moe_kernel import nvfp4_linear_f32

                return nvfp4_linear_f32(xf, w_u32, scale, global_)
            return mx.quantized_matmul(xf, w_u32, scale, transpose=True, group_size=16, bits=4, mode="nvfp4") * global_
    return x.astype(F32) @ weights[name].T


def mlx_project_context(weights: MLXWeights, shape: MLXDrafterShape, taps: Mapping[int, mx.array], *,
                        anchor_pos: int) -> mx.array:
    """target の tap（層ごとの HC 平均 [N, H]・BF16）を文脈 [anchor_pos+1, H] にする（anchor 自身を含む）。"""
    if sorted(taps) != sorted(shape.layer_ids):
        raise BlockError("BLOCK drafter context needs exactly the configured tap layers")
    rows = [taps[k] for k in shape.layer_ids]
    n = rows[0].shape[0]
    if not 0 <= anchor_pos < n:
        raise BlockError("BLOCK drafter anchor position outside the tap rows")
    for r in rows:
        if r.ndim != 2 or tuple(r.shape) != (n, shape.hidden):
            raise BlockError("BLOCK drafter tap shape must be [N, H]")
    stacked = mx.concatenate([r[: anchor_pos + 1].astype(F32) for r in rows], axis=1)
    if stacked.shape[1] != shape.context_features:
        raise BlockError("BLOCK drafter context feature dim")
    fc = _linear(stacked, weights, "fc.weight")
    return _rms(fc, weights["hidden_norm.weight"], shape.eps)


def _attention(shape: MLXDrafterShape, weights: MLXWeights, layer: int, x: mx.array, ctx_kv: tuple[mx.array, mx.array],
               positions: np.ndarray, ctx: int, block: int,
               *, cos_sin: tuple[mx.array, mx.array] | None = None, mask: mx.array | None = None,
               all_visible: bool = False) -> mx.array:
    """self_attn（block の query・文脈＋block の key/value）。reference の _attention と同じ順。"""
    p = f"layers.{layer}.self_attn."
    n = x.shape[0]
    cos, sin = _rope_cos_sin(positions[ctx:], shape.head_dim, shape.rope_theta) if cos_sin is None else cos_sin
    fqkv = weights.fused_qkv(layer) if isinstance(weights, MLXPackedWeights) and mx.default_device().type == mx.DeviceType.gpu else None
    if fqkv is not None and x.dtype == F32:
        w_qkv, s_qkv, oq, ok, _ov, gq, gk, gv = fqkv
        qkv_raw = mx.quantized_matmul(
            x.astype(mx.bfloat16), w_qkv, s_qkv, transpose=True, group_size=16, bits=4, mode="nvfp4",
        ).astype(F32)
        q, k_blk, v_blk = _qkv_post_c(
            qkv_raw, gq, gk, gv,
            weights[p + "q_norm.weight"], weights[p + "k_norm.weight"],
            cos, sin, oq, ok, shape.heads, shape.kv_heads, shape.head_dim, shape.eps,
        )
    else:
        q = _linear(x, weights, p + "q_proj.weight").astype(x.dtype).reshape(n, shape.heads, shape.head_dim)
        q = _rms(q, weights[p + "q_norm.weight"], shape.eps)
        q = _apply_rope(q, cos, sin)
        k_blk = _linear(x, weights, p + "k_proj.weight").astype(x.dtype).reshape(n, shape.kv_heads, shape.head_dim)
        k_blk = _rms(k_blk, weights[p + "k_norm.weight"], shape.eps)
        k_blk = _apply_rope(k_blk, cos, sin)
        v_blk = _linear(x, weights, p + "v_proj.weight").astype(x.dtype).reshape(n, shape.kv_heads, shape.head_dim)
    k = mx.concatenate([ctx_kv[0], k_blk], axis=0)
    v = mx.concatenate([ctx_kv[1], v_blk], axis=0)
    if mx.default_device().type == mx.DeviceType.gpu:
        qt = mx.transpose(q.astype(F32), (1, 0, 2))[None]
        kt = mx.transpose(k.astype(F32), (1, 0, 2))[None]
        vt = mx.transpose(v.astype(F32), (1, 0, 2))[None]
        sdpa_mask = None if all_visible else (_block_mask(n, block, shape.window, ctx) if mask is None else mask)
        out_sdpa = mx.fast.scaled_dot_product_attention(qt, kt, vt, scale=shape.head_dim ** -0.5, mask=sdpa_mask)[0]
        flat = mx.transpose(out_sdpa, (1, 0, 2)).reshape(n, shape.heads * shape.head_dim).astype(x.dtype)
        return _linear(flat, weights, p + "o_proj.weight").astype(x.dtype)
    mask_mx = _block_mask(n, block, shape.window, ctx) if mask is None else mask
    rep = shape.heads // shape.kv_heads
    k = mx.repeat(k, rep, axis=1).astype(F32)
    v = mx.repeat(v, rep, axis=1).astype(F32)
    scores = mx.einsum("qhd,khd->hqk", q.astype(F32), k) / math.sqrt(shape.head_dim)
    scores = mx.where(mask_mx[None], scores, mx.array(-np.inf, dtype=F32))
    probs = mx.softmax(scores, axis=-1)
    out = mx.einsum("hqk,khd->qhd", probs, v)
    flat = out.reshape(n, shape.heads * shape.head_dim).astype(x.dtype)
    return _linear(flat, weights, p + "o_proj.weight").astype(x.dtype)


def _context_kv(shape: MLXDrafterShape, weights: MLXWeights, layer: int, context: mx.array,
                positions: np.ndarray, *, cos_sin: tuple[mx.array, mx.array] | None = None) -> tuple[mx.array, mx.array]:
    """文脈の K/V（層ごと）。reference の _context_kv と同じ: k_proj → k_norm → RoPE、v_proj。"""
    p = f"layers.{layer}.self_attn."
    cos, sin = _rope_cos_sin(positions, shape.head_dim, shape.rope_theta) if cos_sin is None else cos_sin
    fqkv = weights.fused_qkv(layer) if isinstance(weights, MLXPackedWeights) and mx.default_device().type == mx.DeviceType.gpu else None
    if fqkv is not None and context.dtype == F32:
        w_qkv, s_qkv, oq, ok, _ov, _gq, gk, gv = fqkv
        kv_raw = mx.quantized_matmul(
            context.astype(mx.bfloat16), w_qkv[oq:], s_qkv[oq:], transpose=True, group_size=16, bits=4, mode="nvfp4",
        ).astype(F32)
        k = (kv_raw[:, :ok] * gk).reshape(-1, shape.kv_heads, shape.head_dim)
        k = _rms(k, weights[p + "k_norm.weight"], shape.eps)
        v = (kv_raw[:, ok:] * gv).reshape(-1, shape.kv_heads, shape.head_dim)
        return _apply_rope(k, cos, sin), v
    k = _linear(context, weights, p + "k_proj.weight").astype(context.dtype).reshape(-1, shape.kv_heads, shape.head_dim)
    k = _rms(k, weights[p + "k_norm.weight"], shape.eps)
    v = _linear(context, weights, p + "v_proj.weight").astype(context.dtype).reshape(-1, shape.kv_heads, shape.head_dim)
    return _apply_rope(k, cos, sin), v


def mlx_context_kvs(
    shape: MLXDrafterShape,
    weights: MLXWeights,
    context: mx.array,
    positions: np.ndarray,
) -> list[tuple[mx.array, mx.array]]:
    """全層の文脈 K/V を一括計算する（増分キャッシュの構築・追記用。位置ごとに独立）。"""
    cos_sin = _rope_cos_sin(positions, shape.head_dim, shape.rope_theta)
    return [_context_kv(shape, weights, layer, context, positions, cos_sin=cos_sin) for layer in range(shape.layers)]


def _mlp(weights: MLXWeights, layer: int, x: mx.array) -> mx.array:
    """SwiGLU（gate/up/down、bias なし）。"""
    p = f"layers.{layer}.mlp."
    fgu = weights.fused_gu(layer) if isinstance(weights, MLXPackedWeights) and mx.default_device().type == mx.DeviceType.gpu else None
    if fgu is not None:
        w_gu, s_gu, og, gg, gu = fgu
        gu_raw = mx.quantized_matmul(
            x.astype(mx.bfloat16), w_gu, s_gu, transpose=True, group_size=16, bits=4, mode="nvfp4",
        ).astype(F32)
        mixed = _swiglu_fused_gu_c(gu_raw, gg, gu, og)
        return _linear(mixed, weights, p + "down_proj.weight").astype(x.dtype)
    gate = _linear(x, weights, p + "gate_proj.weight")
    up = _linear(x, weights, p + "up_proj.weight")
    mixed = (gate * mx.sigmoid(gate)) * up
    return _linear(mixed, weights, p + "down_proj.weight").astype(x.dtype)


def _conv(shape: MLXDrafterShape, weights: MLXWeights, layer: int, name: str, x: mx.array,
          block: int) -> tuple[mx.array, mx.array]:
    """GroupedConv.prepare（係数の前半で畳み込み、後半の係数を返す）。"""
    p = f"layers.{layer}.{name}."
    groups = shape.hidden // shape.group
    coef = (x.astype(F32) @ weights[p + "kernel_projection.weight"].T).reshape(x.shape[0], 2, shape.taps, groups)
    base = weights[p + "base_kernel"]
    return _grouped_conv(x, coef[:, 0], base[0], block, groups, shape.group, shape.taps), coef[:, 1]


def _conv_finish(shape: MLXDrafterShape, weights: MLXWeights, layer: int, name: str, x: mx.array, coef: mx.array,
                 block: int) -> mx.array:
    """GroupedConv.finish（後半の基底で畳み込む）。"""
    base = weights[f"layers.{layer}.{name}.base_kernel"]
    groups = shape.hidden // shape.group
    return _grouped_conv(x, coef, base[1], block, groups, shape.group, shape.taps)


def _decoder_layer(shape: MLXDrafterShape, weights: MLXWeights, layer: int, positions: np.ndarray, x: mx.array,
                   ctx_kv: tuple[mx.array, mx.array], ctx: int, block: int,
                   residual: mx.array | None, *, cos_sin: tuple[mx.array, mx.array] | None = None,
                   mask: mx.array | None = None, all_visible: bool = False) -> tuple[mx.array, mx.array]:
    """1 層。reference の _decoder_layer の残差融合の順序をそのまま書く。"""
    p = f"layers.{layer}."
    if residual is None:
        residual = x
        x = _rms(x, weights[p + "input_layernorm.weight"], shape.eps)
    else:
        residual = x + residual
        x = _rms(residual, weights[p + "input_layernorm.weight"], shape.eps)
    conv, coef = _conv(shape, weights, layer, "attention_conv", x, block)
    attn_out = _attention(shape, weights, layer, conv, ctx_kv, positions, ctx, block,
                          cos_sin=cos_sin, mask=mask, all_visible=all_visible)
    attn = _conv_finish(shape, weights, layer, "attention_conv", attn_out, coef, block)
    residual = attn + residual
    x = _rms(residual, weights[p + "post_attention_layernorm.weight"], shape.eps)
    conv_m, coef_m = _conv(shape, weights, layer, "mlp_conv", x, block)
    mlp = _mlp(weights, layer, conv_m)
    return _conv_finish(shape, weights, layer, "mlp_conv", mlp, coef_m, block), residual


def mlx_backbone_forward(
    shape: MLXDrafterShape,
    weights: MLXWeights,
    block_embeds: mx.array,
    context: mx.array | None,
    positions: np.ndarray,
    *,
    ctx_kvs: Sequence[tuple[mx.array, mx.array]] | None = None,
) -> mx.array:
    """backbone の forward。block_embeds [B, H]、context [ctx, H]（または事前計算済み `ctx_kvs`）、positions [ctx+B]。戻り [B, H]。"""
    if ctx_kvs is not None:
        if len(ctx_kvs) != shape.layers:
            raise BlockError("BLOCK drafter ctx_kvs layer count mismatch")
        ctx = int(ctx_kvs[0][0].shape[0])
    else:
        if context is None:
            raise BlockError("BLOCK drafter needs either context or ctx_kvs")
        ctx = context.shape[0]
    block = block_embeds.shape[0]
    if block not in BLOCK_CHOICES or positions.shape != (ctx + block,):
        raise BlockError("BLOCK drafter block size (4 or 8) / positions must cover context and block")
    x = block_embeds
    residual: mx.array | None = None
    blk_cos_sin = _rope_cos_sin(positions[ctx:], shape.head_dim, shape.rope_theta)
    all_vis = ctx <= shape.window - 1
    blk_mask = None if all_vis else _block_mask(block, block, shape.window, ctx)
    ctx_cos_sin = _rope_cos_sin(positions[:ctx], shape.head_dim, shape.rope_theta) if ctx_kvs is None else None
    for layer in range(shape.layers):
        if ctx_kvs is not None:
            ctx_kv = ctx_kvs[layer]
        else:
            assert context is not None
            ctx_kv = _context_kv(shape, weights, layer, context, positions[:ctx], cos_sin=ctx_cos_sin)
        x, residual = _decoder_layer(
            shape, weights, layer, positions, x, ctx_kv, ctx, block, residual,
            cos_sin=blk_cos_sin, mask=blk_mask, all_visible=all_vis,
        )
    total = x + residual if residual is not None else x
    return _rms(total, weights["norm.weight"], shape.eps)


def _greedy_path(scores: np.ndarray) -> np.ndarray:
    """greedy walk（reference の greedy_path と同じ）。形 [B,E,K,K] → [B,E]。スロット0 は p=0 行の argmax、以後は前スロットの候補の行の argmax。"""
    b, e, _k, _ = scores.shape
    first = scores[:, 0, 0].argmax(axis=-1)
    path = [first]
    current = first
    for slot in range(1, e):
        row = scores[np.arange(b), slot, current]
        current = row.argmax(axis=-1)
        path.append(current)
    return np.stack(path, axis=1)


def _gpu_topk_stable_desc(
    logits: mx.array,
    top_k: int,
    rank_hidden: mx.array,
    extra_eval: Sequence[mx.array] = (),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """語彙次元が大きい時に Metal GPU 上で 2-pass 厳密 top-k（または uint64 `argpartition`）を行い `[B-1, V]` 転送を避ける。

    BF16/FP32 どちらの logits でも 1 回の GPU 同期で `(cand, unary, rank_np)` を確定し、
    NaN や大量同点オーバーフロー時は従来の厳密経路へフォールバックして bit 完全一致を保証する。
    """
    from vtrino_engine.backends.mlx import topk_kernel as tk

    n_rows, vocab = int(logits.shape[0]), int(logits.shape[1])
    if tk.supported(n_rows, vocab, top_k, logits.dtype):
        out_val, out_idx, counts, has_nan = tk.build_topk_candidates(logits, top_k)
        to_eval_2p: list[mx.array] = [out_val, out_idx, counts, has_nan, rank_hidden]
        if extra_eval:
            to_eval_2p.extend(extra_eval)
        mx.eval(*to_eval_2p)
        fast = tk.finalize_topk_candidates(out_val, out_idx, counts, has_nan, top_k)
        if fast is not None:
            cand, unary = fast
            return cand, unary, np.array(rank_hidden)
    logits_f32 = logits if logits.dtype == F32 else logits.astype(F32)
    if mx.default_device().type == mx.DeviceType.gpu and max(top_k * 2, 1024) <= vocab < (1 << 20):
        v = logits_f32 + 0.0
        bits = v.view(mx.uint32)
        neg = (bits >> 31) != 0
        asc = mx.where(neg, mx.array(0xFFFFFFFF, dtype=mx.uint32) - bits, bits | mx.array(0x80000000, dtype=mx.uint32))
        desc = mx.array(0xFFFFFFFF, dtype=mx.uint32) - asc
        key = (desc.astype(mx.uint64) << 20) | mx.arange(vocab, dtype=mx.uint64)[None, :]
        part_idx = mx.argpartition(key, top_k - 1, axis=-1)[:, :top_k]
        part_vals = mx.take_along_axis(logits_f32, part_idx, axis=-1)
        has_nan = mx.any(mx.isnan(logits_f32))
        to_eval: list[mx.array] = [part_idx, part_vals, has_nan, rank_hidden]
        if extra_eval:
            to_eval.extend(extra_eval)
        mx.eval(*to_eval)
        if not bool(has_nan.item()):
            idx_np = np.array(part_idx, dtype=np.int64)
            val_np = np.array(part_vals, dtype=np.float32)
            rows = idx_np.shape[0]
            cand = np.empty((rows, top_k), dtype=np.int64)
            unary = np.empty((rows, top_k), dtype=np.float32)
            for r in range(rows):
                order = np.lexsort((idx_np[r], -val_np[r]))
                cand[r] = idx_np[r][order]
                unary[r] = val_np[r][order]
            return cand, unary, np.array(rank_hidden)
    to_eval_fb: list[mx.array] = [logits_f32, rank_hidden]
    if extra_eval:
        to_eval_fb.extend(extra_eval)
    mx.eval(*to_eval_fb)
    logits_np = np.array(logits_f32)
    cand = topk_stable_desc(logits_np, top_k)
    unary = np.take_along_axis(logits_np, cand, axis=1)
    return cand, unary, np.array(rank_hidden)


def mlx_begin_draft_step(
    weights: MLXWeights,
    shape: MLXDrafterShape,
    *,
    context: mx.array | None = None,
    anchor_id: int,
    embed: Any,
    lm_head: Any,
    block: int,
    context_start: int = 0,
    ctx_kvs: Sequence[tuple[mx.array, mx.array]] | None = None,
    extra_eval: Sequence[mx.array] = (),
) -> tuple[list[mx.array], Any]:
    """backbone + lm_head + 2-pass top-k の遅延 MLX グラフを構築し `(to_eval, finalize_fn)` を返す。

    `begin_draft_async` が `mx.async_eval(*to_eval)` で GPU 実行を先行投入し、CPU 側の `commit_block` /
    トークンデコードと drafter 計算を並列化する（同期実行と数値は完全一致）。
    """
    from vtrino_engine.backends.mlx import topk_kernel as tk

    if block not in BLOCK_CHOICES:
        raise BlockError("BLOCK drafter block must be 4 or 8")
    if type(context_start) is not int or context_start < 0:
        raise BlockError("BLOCK drafter context_start must be a non-negative int")
    if not 0 <= anchor_id < shape.vocab:
        raise BlockError("BLOCK drafter anchor id outside vocabulary")
    if ctx_kvs is None and context is None:
        raise BlockError("BLOCK drafter needs either context or ctx_kvs")
    ids_np = np.array((anchor_id,) + (shape.mask_id,) * (block - 1), dtype=np.int64)
    rows = embed(ids_np) if callable(embed) else mx.take(embed, mx.array(ids_np), axis=0)
    block_embeds = rows.astype(F32)
    ctx = int(ctx_kvs[0][0].shape[0]) if ctx_kvs is not None else int(context.shape[0])  # type: ignore[union-attr]
    positions = np.arange(context_start, context_start + ctx + block, dtype=np.int64)
    hidden = mlx_backbone_forward(shape, weights, block_embeds, context, positions, ctx_kvs=ctx_kvs)
    pred_hidden = hidden[1:]
    rank_hidden = pred_hidden.astype(F32) @ weights["candidate_selector.hidden_projection.weight"].T
    if callable(lm_head):
        logits_raw = lm_head(pred_hidden.astype(mx.bfloat16))
    else:
        logits_raw = pred_hidden.astype(lm_head.dtype) @ lm_head.T
    n_rows, vocab = int(logits_raw.shape[0]), int(logits_raw.shape[1])
    if tk.supported(n_rows, vocab, shape.top_k, logits_raw.dtype):
        out_val, out_idx, counts, has_nan = tk.build_topk_candidates(logits_raw, shape.top_k)
        to_eval: list[mx.array] = [out_val, out_idx, counts, has_nan, rank_hidden]
        if extra_eval:
            to_eval.extend(extra_eval)

        def _finalize_2p() -> tuple[np.ndarray, np.ndarray, np.ndarray, mx.array, mx.array]:
            mx.eval(*to_eval)
            fast = tk.finalize_topk_candidates(out_val, out_idx, counts, has_nan, shape.top_k)
            if fast is not None:
                cand, unary = fast
                rank_np = np.array(rank_hidden)
            else:
                cand, unary, rank_np = _gpu_topk_stable_desc(logits_raw, shape.top_k, rank_hidden)
            logits_f32 = logits_raw if logits_raw.dtype == F32 else logits_raw.astype(F32)
            return cand, unary, rank_np, logits_f32, pred_hidden

        return to_eval, _finalize_2p

    to_eval_fb: list[mx.array] = [logits_raw, rank_hidden]
    if extra_eval:
        to_eval_fb.extend(extra_eval)

    def _finalize_fb() -> tuple[np.ndarray, np.ndarray, np.ndarray, mx.array, mx.array]:
        cand, unary, rank_np = _gpu_topk_stable_desc(logits_raw, shape.top_k, rank_hidden, extra_eval=extra_eval)
        logits_f32 = logits_raw if logits_raw.dtype == F32 else logits_raw.astype(F32)
        return cand, unary, rank_np, logits_f32, pred_hidden

    return to_eval_fb, _finalize_fb


def mlx_draft_step_inputs(
    weights: MLXWeights,
    shape: MLXDrafterShape,
    *,
    context: mx.array | None = None,
    anchor_id: int,
    embed: Any,
    lm_head: Any,
    block: int,
    context_start: int = 0,
    ctx_kvs: Sequence[tuple[mx.array, mx.array]] | None = None,
    extra_eval: Sequence[mx.array] = (),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, mx.array, mx.array]:
    """backbone + lm_head + GPU top-k までを実行し `(cand, unary, rank_np, logits_f32, pred_hidden)` を返す。"""
    _to_eval, finalize = mlx_begin_draft_step(
        weights, shape, context=context, anchor_id=anchor_id, embed=embed, lm_head=lm_head,
        block=block, context_start=context_start, ctx_kvs=ctx_kvs, extra_eval=extra_eval,
    )
    out: tuple[np.ndarray, np.ndarray, np.ndarray, mx.array, mx.array] = finalize()
    return out


def selector_row_scores(
    prev_tok: int,
    cand_row: np.ndarray,
    unary_row: np.ndarray,
    hidden_row: np.ndarray,
    pred_table: np.ndarray,
    succ_table: np.ndarray,
) -> np.ndarray:
    """1 スロット・1 直前トークン分だけの selector スコア `[K]` を計算する（全 `[K, K]` 行列を作らず 64 倍省力化）。"""
    pred_vec = _decode_codebook_rows(pred_table, np.asarray(prev_tok, dtype=np.int64))  # [r]
    succ_mat = _decode_codebook_rows(succ_table, cand_row)  # [K, r]
    out: np.ndarray = unary_row + succ_mat @ (pred_vec * hidden_row)
    return out


def mlx_draft_candidates(
    weights: MLXWeights,
    shape: MLXDrafterShape,
    *,
    context: mx.array | None = None,
    anchor_id: int,
    embed: Any,
    lm_head: Any,
    block: int,
    context_start: int = 0,
    codebooks: tuple[np.ndarray, np.ndarray] | None = None,
    ctx_kvs: Sequence[tuple[mx.array, mx.array]] | None = None,
    extra_eval: Sequence[mx.array] = (),
) -> tuple[np.ndarray, np.ndarray, mx.array, mx.array]:
    """1 block の候補 ID・selector スコア行列 `[B-1, K, K]`・logits・pred_hidden を返す。"""
    cand, unary, rank_np, logits, pred_hidden = mlx_draft_step_inputs(
        weights, shape, context=context, anchor_id=anchor_id, embed=embed, lm_head=lm_head,
        block=block, context_start=context_start, ctx_kvs=ctx_kvs, extra_eval=extra_eval,
    )
    scores = _selector_scores(anchor_id, cand, unary, rank_np,
                              *(codebooks if codebooks is not None else
                                (_host_copy(weights["candidate_selector.predecessor_codebook"]),
                                 _host_copy(weights["candidate_selector.successor_codebook"]))))
    return cand, scores, logits, pred_hidden


def mlx_draft_block(weights: MLXWeights, shape: MLXDrafterShape, *, context: mx.array | None = None, anchor_id: int, embed: Any,
                    lm_head: Any, block: int, context_start: int = 0,
                    codebooks: tuple[np.ndarray, np.ndarray] | None = None,
                    ctx_kvs: Sequence[tuple[mx.array, mx.array]] | None = None,
                    extra_eval: Sequence[mx.array] = ()) -> MLXDraftResult:
    """1 block の草案（reference の draft_block と同じ式）。embed・lm_head は BF16 のまま掛ける。

    E-H19: embed は BF16[V,H] の配列か「ID の列 → BF16 の行」の関数、lm_head は BF16[V,H] の配列か「BF16[N,H] → [N,V]」の関数
    （target の重みを共有して丸ごとの複製を持たないため）。codebooks は selector の (predecessor, successor) の numpy
    （None なら weights から読む）。
    """
    cand, unary, rank_np, logits, pred_hidden = mlx_draft_step_inputs(
        weights, shape, context=context, anchor_id=anchor_id, embed=embed, lm_head=lm_head,
        block=block, context_start=context_start, ctx_kvs=ctx_kvs, extra_eval=extra_eval,
    )
    pred_tbl, succ_tbl = (
        codebooks if codebooks is not None else (
            _host_copy(weights["candidate_selector.predecessor_codebook"]),
            _host_copy(weights["candidate_selector.successor_codebook"]),
        )
    )
    prev_tok = anchor_id
    path_idx: list[int] = []
    tokens_list: list[int] = []
    for slot in range(block - 1):
        row_scores = selector_row_scores(prev_tok, cand[slot], unary[slot], rank_np[slot], pred_tbl, succ_tbl)
        best = int(row_scores.argmax())
        tok = int(cand[slot, best])
        path_idx.append(best)
        tokens_list.append(tok)
        prev_tok = tok
    return MLXDraftResult(draft_tokens=tuple(tokens_list), candidate_ids=cand, path_indices=tuple(path_idx),
                          logits=logits, hidden=pred_hidden)


_HOST_COPIES: dict[int, tuple[mx.array, np.ndarray]] = {}


def _host_copy(value: mx.array) -> np.ndarray:
    """変わらない重み（selector の codebook、語彙×rank の FP32）の numpy の写しを 1 回だけ作って使い回す（E-H18 B）。

    従来は block ごとに 2 本（実寸で計 約 500MB）を写していた（M2 で 約 150ms）。同じ配列（同一 object）の時だけ写しを返す。
    """
    hit = _HOST_COPIES.get(id(value))
    if hit is not None and hit[0] is value:
        return hit[1]
    copy = np.array(value)
    copy.setflags(write=False)
    _HOST_COPIES[id(value)] = (value, copy)
    return copy


def topk_stable_desc(values: np.ndarray, k: int) -> np.ndarray:
    """各行の `np.argsort(-values, kind="stable")[:, :k]` と同じ index を、全体を並べずに求める（E-H18 B）。

    大きい順、同じ値は index の小さい順。argpartition で k 番目の値 t を求め、t より大きいものは全部、t と等しいものは
    index の小さい順に足りない数だけ取り、最後にその k 個を (値の降順, index の昇順) で並べる。NaN を含む行は従来の argsort。
    実寸の語彙（248,320）×7 行で M2 240ms → 数 ms。
    """
    rows, width = values.shape
    if not 1 <= k <= width:
        raise ValueError("top-k must be within the row width")
    out = np.empty((rows, k), dtype=np.int64)
    for r in range(rows):
        row = values[r]
        neg = -row
        if np.isnan(neg).any():
            out[r] = np.argsort(neg, kind="stable")[:k]
            continue
        kth = neg[np.argpartition(neg, k - 1)[k - 1]]
        less = np.flatnonzero(neg < kth)
        equal = np.flatnonzero(neg == kth)[: k - less.size]
        chosen = np.concatenate([less, equal])
        out[r] = chosen[np.lexsort((chosen, neg[chosen]))]
    return out


def _decode_codebook_rows(table: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """codebook の引いた行だけを FP32 へ厳密変換する（raw BF16 `uint16` は 16bit 左シフトで bit 完全一致）。"""
    rows = table[idx]
    if rows.dtype == np.uint16:
        out: np.ndarray = (rows.astype(np.uint32) << 16).view(np.float32)
        return out
    out_f32: np.ndarray = rows.astype(np.float32, copy=False)
    return out_f32


def _selector_scores(anchor: int, cand: np.ndarray, unary: np.ndarray, hidden: np.ndarray,
                     pred_table: np.ndarray, succ_table: np.ndarray) -> np.ndarray:
    """score[e,p,c] = unary[e,c] + <pred_table[pred[e,p]] ⊙ hidden[e], succ_table[cand[e,c]]>（reference と同じ）。"""
    _e, k = cand.shape
    pred_ids = np.concatenate([np.full((1, k), anchor, dtype=np.int64), cand[:-1]], axis=0)
    predecessors = _decode_codebook_rows(pred_table, pred_ids)  # [e, k(p), r]
    successors = _decode_codebook_rows(succ_table, cand)  # [e, k(c), r]
    interaction: np.ndarray = np.einsum("epr,ecr->epc", predecessors * hidden[:, None, :], successors)
    out: np.ndarray = unary[:, None, :] + interaction
    return out


__all__ = ["BLOCK_CHOICES", "MLXDraftResult", "MLXDrafterShape", "MLXPackedWeights", "MLXWeights", "mlx_backbone_forward",
           "mlx_begin_draft_step", "mlx_context_kvs", "mlx_draft_block", "mlx_draft_candidates", "mlx_draft_step_inputs",
           "mlx_project_context", "mlx_weights", "selector_row_scores"]
