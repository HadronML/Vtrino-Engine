"""DFlash2 drafter の reference 実行器（torch CPU）。学習側の式を素朴に写す。

出典（式・dtype・丸めは学習側と同じ。Apache-2.0 の DFlash2 / SGLang 由来の式を、学習側の torch 実装から移植）:
- Vtrino-V1-Flash `src/vtrino/train/gb2_dflash2_backbone.py`（RMSNorm・RoPE・block 注意マスク・GroupedConv・
  Attention・MLP・DecoderLayer・DFlash2Backbone）
- Vtrino-V1-Flash `src/vtrino/train/gb2_dflash2_measure.py`（grouped_conv・selector_scores・greedy_path）
- Vtrino-V1-Flash `src/vtrino/train/gb2_dflash2_run.py`（hc_mean・stack_context・draft_block）

入力の作り方（Engine の executor の既存 taps を読むだけで、target の計算は変えない）:
- 文脈は層 5/15/25/35/45 の HC 平均（BF16）を連結して fc → hidden_norm。文脈は `taps[: anchor+1]`（anchor 自身を含む）。
- block 入力は [anchor, mask×(B-1)]（B は 4 か 8）。位置は文脈 0..ctx-1、block は ctx..ctx+B-1。
- 草案は位置 1..B-1 の hidden から target lm_head の top-K 候補を出し、candidate selector の greedy walk で決める。
  単純な argmax ではない。

core には置かない（torch を使うため。`tests/test_package.py` の境界）。F2 の多 token 検証 forward の入力にも同じ hidden を使う。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

BLOCK_CHOICES: tuple[int, ...] = (4, 8)


@dataclass(frozen=True)
class DrafterShape:
    """drafter の形状（学習側 BackboneShape と同じ項目）。toy でも実寸法でも同じ検査を通す。"""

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
        """形状の前提を検査する（外れたら BLOCK）。学習側 check_config の数値制約に相当する。"""
        if self.heads % self.kv_heads or self.head_dim % 2 or self.head_dim < 2:
            raise ValueError("BLOCK drafter head geometry (heads % kv_heads, even head_dim)")
        if self.hidden % self.group or self.taps != 2 or self.window < 2 or self.top_k < 1 or self.rank < 1:
            raise ValueError("BLOCK drafter conv/window/selector geometry")
        if len(self.layer_ids) != self.layers:
            raise ValueError("BLOCK drafter layer_ids must match layer count")

    @property
    def context_features(self) -> int:
        """target の tap 数 × hidden（文脈の fc 入力幅）。"""
        return len(self.layer_ids) * self.hidden

    def tensor_shapes(self) -> dict[str, tuple[int, ...]]:
        """学習側 checkpoint と同じ名前・形状の表（backbone. を外した名前）。"""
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


_CHECKED: dict[int, Tensor] = {}  # E-H20: NaN の code を検査済みの block scale（id → tensor。同じ object の時だけ省く）


@dataclass(frozen=True)
class DrafterWeights:
    """配布の drafter の重み表（E-H15-3 段 2a）。

    線形 36 本は NVFP4（`<pre>.weight` U8 packed・`<pre>.weight_scale` F8_E4M3・`<pre>.weight_scale_2` F32）のまま保持し、
    参照時（`__getitem__`）だけ既存の `ops.nvfp4_decode` で BF16 へ復元する（全展開を常駐させない）。
    それ以外（norm・conv・selector・codebook）は元の dtype（BF16）のまま。名前・形・dtype は `dist.drafter_layout` と 1 対 1。
    """

    tensors: Mapping[str, Tensor]
    shape: DrafterShape | None = None
    logical: bool = False  # True は論理名の F32 の表（参照・テスト用）。False は配布の形式（NVFP4 の線形 3 tensor＋BF16）。

    def __getitem__(self, name: str) -> Tensor:
        """論理名の F32 の値を返す。

        - 論理の表（logical=True）: その値を返す。
        - 配布の形式（logical=False）: 線形の論理名は `.weight`・`.weight_scale`・`.weight_scale_2` から既存の復元式で作る（保持はしない）。
        """
        from vtrino_engine.backends.reference.ops import nvfp4_decode
        from vtrino_engine.dist.drafter_layout import is_linear

        if self.logical:
            return self.tensors[name]
        if is_linear(name):
            base = name.removesuffix(".weight")
            global_ = self.tensors[base + ".weight_scale_2"].reshape(())
            # 復元は BF16 の値（QDQ の格子）。計算の dtype は学習側の F32 に合わせ、値を FP32 へ厳密に上げる。
            data, block = self.tensors[base + ".weight"], self.tensors[base + ".weight_scale"]
            if _CHECKED.get(id(block)) is block:
                # E-H20: 同じ scale の tensor は 1 回目の復元で NaN の code を検査済み。以後は検査なしの同じ式（毎回の同期をしない）
                if data.device.type == "cuda" and data.dim() == 2:
                    # E-H20: CUDA は同じ式を 1 つの Triton kernel で（約 20 個の elementwise kernel の代わり。値は bit 一致）
                    from vtrino_engine.backends.torch_device.nvfp4_triton import nvfp4_decode_fp32_cuda

                    return nvfp4_decode_fp32_cuda(data, block, global_.reshape(1))
                from vtrino_engine.backends.torch_device.qsa_resident import nvfp4_decode_trusted

                return nvfp4_decode_trusted(data, block, global_).float()
            out = nvfp4_decode(data, block, global_).float()
            _CHECKED[id(block)] = block
            return out
        return self.tensors[name].float()

    def raw(self, name: str) -> Tensor:
        """非線形の tensor を元の dtype（BF16 等）のまま返す（巨大 codebook の全行 FP32 複製を避ける）。"""
        return self.tensors[name]

    def linear(self, x: Tensor, name: str) -> Tensor:
        """線形の計算。CUDA の配布 NVFP4 重みかつ 1<=M<=8 なら FP32 全展開せず融合 `__dp4a` kernel で直接計算する。"""
        if not self.logical and x.device.type == "cuda" and x.ndim == 2 and 1 <= int(x.shape[0]) <= 8:
            from vtrino_engine.dist.drafter_layout import is_linear

            if is_linear(name):
                base = name.removesuffix(".weight")
                data = self.tensors[base + ".weight"]
                block = self.tensors[base + ".weight_scale"]
                global_ = self.tensors[base + ".weight_scale_2"].reshape(())
                if _CHECKED.get(id(block)) is not block:
                    # 初回だけ NaN code を検査（以降は検査済みとして融合 kernel を直接呼ぶ）
                    from vtrino_engine.backends.reference.ops import nvfp4_decode

                    nvfp4_decode(data, block, global_)
                    _CHECKED[id(block)] = block
                from vtrino_engine.backends.torch_device.fused_routed_int8 import nvfp4_linear_dp4a_cuda

                got = nvfp4_linear_dp4a_cuda(x, data, block, global_)
                if got is not None:
                    return got
        return F.linear(x, self[name])

    @classmethod
    def from_logical(cls, shape: DrafterShape, tensors: Mapping[str, Tensor]) -> DrafterWeights:
        """論理名の F32 の表を受ける（参照・テストの oracle 用）。名前と形状は shape と 1 対 1 でなければ BLOCK。"""
        expected = shape.tensor_shapes()
        missing = sorted(set(expected) - set(tensors))
        extra = sorted(set(tensors) - set(expected))
        if missing or extra:
            raise ValueError(f"BLOCK drafter logical tensor names missing={missing[:3]} extra={extra[:3]}")
        for name, want in expected.items():
            if tuple(tensors[name].shape) != want:
                raise ValueError(f"BLOCK drafter logical tensor shape {name}={tuple(tensors[name].shape)} expected {want}")
        return cls({name: tensors[name].float() for name in expected}, shape, logical=True)

    @classmethod
    def from_tensors(cls, shape: DrafterShape, tensors: Mapping[str, Tensor]) -> DrafterWeights:
        """配布の形式（NVFP4 の線形＋BF16）だけを受理する。F32 の通常の線形や欠落・余剰・形状違いは BLOCK。"""
        from vtrino_engine.dist.drafter_layout import file_layout

        logical = shape.tensor_shapes()
        expected = file_layout(logical)
        actual: dict[str, tuple[str, tuple[int, ...]]] = {}
        for name, value in tensors.items():
            # F8_E4M3 の scale は uint8 の raw code として保持する（名前で配布の dtype を決める）。
            dtype = "F8_E4M3" if name.endswith(".weight_scale") else _dtype_name(value)
            actual[name] = (dtype, tuple(value.shape))
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        if missing or extra:
            raise ValueError(f"BLOCK drafter tensor names missing={missing[:3]} extra={extra[:3]}")
        for name, want in expected.items():
            if actual[name] != want:
                raise ValueError(f"BLOCK drafter tensor {name} is {actual[name]}, expected {want}")
        return cls(dict(tensors), shape)


def _dtype_name(value: Tensor) -> str:
    """torch の dtype を配布の dtype 名へ写す（検査用）。NVFP4 の raw code は U8 として扱う。"""
    if value.dtype == torch.bfloat16:
        return "BF16"
    if value.dtype == torch.float32:
        return "F32"
    if value.dtype == torch.uint8:
        return "U8"
    if value.dtype == torch.float8_e4m3fn:
        return "F8_E4M3"
    return str(value.dtype)



@dataclass(frozen=True)
class DraftResult:
    """1 block の草案。hidden は位置 1..B-1 の最終層 hidden（A21 の DraftHead の入力、F1 では返すだけ）。"""

    draft_tokens: tuple[int, ...]
    candidate_ids: Tensor
    path_indices: tuple[int, ...]
    logits: Tensor
    hidden: Tensor


def hc_mean(hidden: Tensor, *, streams: int = 4, hidden_size: int = 2560) -> Tensor:
    """[N, streams*H] → [N, H]。学習側 reshape(N, streams, H).mean(dim=1) と同じ式（stream 主順）。"""
    if hidden.ndim != 2 or hidden.shape[1] != streams * hidden_size:
        raise ValueError("BLOCK HC hidden must be [N, streams*H] before the stream mean")
    return hidden.reshape(hidden.shape[0], streams, hidden_size).mean(dim=1)


def block_input_ids(anchor_id: int, mask_id: int, block: int) -> tuple[int, ...]:
    """block 入力 [anchor, mask×(B-1)]。B は学習側の計測値 4 か 8 だけ。"""
    if block not in BLOCK_CHOICES:
        raise ValueError("BLOCK drafter block must be 4 or 8")
    return (anchor_id,) + (mask_id,) * (block - 1)


def _rms(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    """RMSNorm（float32 で正規化し、weight を掛けて元の dtype へ戻す）。学習側 RMSNorm と同じ。"""
    x32 = x.float()
    out = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)
    return (out * weight.float()).to(x.dtype)


def _rope_cos_sin(positions: Tensor, head_dim: int, theta: float) -> tuple[Tensor, Tensor]:
    """neox 形式の cos/sin（学習側 rope_cos_sin と同じ）。"""
    half = head_dim // 2
    inv = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32, device=positions.device) / half))
    angles = positions.float()[:, None] * inv[None, :]
    emb = torch.cat([angles, angles], dim=-1)
    return emb.cos(), emb.sin()


def _apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """x [N, heads, head_dim] に neox RoPE（float32 計算・dtype 復元）。"""
    half = x.shape[-1] // 2
    x32 = x.float()
    rotated = torch.cat([-x32[..., half:], x32[..., :half]], dim=-1)
    return (x32 * cos[:, None, :] + rotated * sin[:, None, :]).to(x.dtype)


def _block_mask(n: int, block: int, window: int, ctx: int, device: torch.device) -> Tensor:
    """query の可視マスク（True が可視）。block 内は双方向。文脈は block 先頭より前の直近 (window-1) 位置だけ。"""
    q = torch.arange(n, device=device)
    k = torch.arange(ctx + n, device=device)
    block_of_q = q // block
    block_of_k = (k - ctx) // block
    in_block = (k[None, :] >= ctx) & (block_of_k[None, :] == block_of_q[:, None])
    block_start = ctx + block_of_q * block
    lo = block_start[:, None] - (window - 1)
    in_ctx = (k[None, :] < ctx) & (k[None, :] >= lo)
    return in_block | in_ctx


def _grouped_conv(hidden: Tensor, delta: Tensor, base: Tensor, block: int, groups: int, group: int, taps: int) -> Tensor:
    """学習側 grouped_conv と同じ式。位置 i の tap t は同じ block 内の i−t だけを読む。"""
    n, h = hidden.shape
    if h != groups * group or delta.shape != (n, taps, groups) or base.shape != (taps, h):
        raise ValueError("BLOCK grouped conv shape")
    if n % block:
        raise ValueError("BLOCK grouped conv length must be a multiple of block")
    blocks = hidden.reshape(n, groups, group)
    coefficients = base.view(1, taps, groups, group) + delta.unsqueeze(-1)
    out: Tensor = coefficients[:, 0] * blocks
    position = torch.arange(n, device=hidden.device) % block
    for tap in range(1, taps):
        shifted = F.pad(blocks[:-tap], (0, 0, 0, 0, tap, 0))
        shifted = torch.where((position >= tap).view(-1, 1, 1), shifted, torch.zeros((), dtype=shifted.dtype, device=shifted.device))
        out = out + coefficients[:, tap] * shifted
    return out.reshape(n, h)


def project_context(weights: DrafterWeights, shape: DrafterShape, taps: Mapping[int, Tensor], *, anchor_pos: int) -> Tensor:
    """target の tap（層ごとの HC 平均 [N, H]）を文脈 [anchor_pos+1, H] にする（anchor 自身を含む）。

    学習側 stack_context（層順連結）→ fc → hidden_norm。anchor より後ろの行は読まない。
    """
    if sorted(taps) != sorted(shape.layer_ids):
        raise ValueError("BLOCK drafter context needs exactly the configured tap layers")
    rows = [taps[k] for k in shape.layer_ids]
    n = rows[0].shape[0]
    if not 0 <= anchor_pos < n:
        raise ValueError("BLOCK drafter anchor position outside the tap rows")
    for r in rows:
        if r.ndim != 2 or r.shape != (n, shape.hidden):
            raise ValueError("BLOCK drafter tap shape must be [N, H]")
    # 学習側 fixture と同じ順: tap（BF16）→ float32 へ上げる → 層順に連結 → fc。
    stacked = torch.cat([r[: anchor_pos + 1].float() for r in rows], dim=1)
    if stacked.shape[1] != shape.context_features:
        raise ValueError("BLOCK drafter context feature dim")
    fc = weights.linear(stacked, "fc.weight")
    return _rms(fc, weights["hidden_norm.weight"], shape.eps)


def _attention(shape: DrafterShape, weights: DrafterWeights, layer: int, x: Tensor, ctx_kv: tuple[Tensor, Tensor],
               positions: Tensor, ctx: int, block: int, *, ctx_mask: Tensor | None = None,
               ring_ctx: tuple[Tensor, Tensor] | None = None) -> Tensor:
    """self_attn（block の query・文脈＋block の key/value）。学習側 Attention・DecoderLayer._attend と同じ順。"""
    p = f"layers.{layer}.self_attn."
    n = x.shape[0]
    q = weights.linear(x, p + "q_proj.weight").reshape(n, shape.heads, shape.head_dim)
    q = _rms(q, weights[p + "q_norm.weight"], shape.eps)
    blk_pos = positions if positions.shape[0] == n else positions[ctx:]
    cos, sin = _rope_cos_sin(blk_pos, shape.head_dim, shape.rope_theta)
    q = _apply_rope(q, cos, sin)
    k_blk = _rms(weights.linear(x, p + "k_proj.weight").reshape(n, shape.kv_heads, shape.head_dim), weights[p + "k_norm.weight"], shape.eps)
    k_blk = _apply_rope(k_blk, cos, sin)
    v_blk = weights.linear(x, p + "v_proj.weight").reshape(n, shape.kv_heads, shape.head_dim)
    if ring_ctx is not None and x.device.type == "cuda":
        from vtrino_engine.backends.torch_device.fused_routed_int8 import drafter_gqa_attn_cuda

        fast = drafter_gqa_attn_cuda(
            q, ctx_kv[0], ctx_kv[1], k_blk, v_blk, ring_ctx[0], ring_ctx[1],
            scale=shape.head_dim ** -0.5,
        )
        if fast is not None:
            return weights.linear(fast.reshape(n, shape.heads * shape.head_dim).to(x.dtype), p + "o_proj.weight")
    k = torch.cat([ctx_kv[0], k_blk], dim=0)
    v = torch.cat([ctx_kv[1], v_blk], dim=0)
    rep = shape.heads // shape.kv_heads
    if ctx_mask is not None:
        # GQA: 固定長リングバッファ（window=2048）の repeat_interleave 複製（168 MB/draft）を回避
        q_gqa = q.float().reshape(n, shape.kv_heads, rep, shape.head_dim)
        scores = torch.einsum("qgrd,kgd->grqk", q_gqa, k.float()) / math.sqrt(shape.head_dim)
        mask = torch.cat([ctx_mask, torch.ones(n, dtype=torch.bool, device=x.device)], dim=0)
        scores = scores.masked_fill(~mask[None, None, None, :], float("-inf"))
        out = torch.einsum("grqk,kgd->qgrd", torch.softmax(scores, dim=-1), v.float()).reshape(n, shape.heads, shape.head_dim)
    else:
        k = k.repeat_interleave(rep, dim=1).float()
        v = v.repeat_interleave(rep, dim=1).float()
        mask = _block_mask(n, block, shape.window, ctx, x.device)
        scores = torch.einsum("qhd,khd->hqk", q.float(), k) / math.sqrt(shape.head_dim)
        scores = scores.masked_fill(~mask[None], float("-inf"))
        out = torch.einsum("hqk,khd->qhd", torch.softmax(scores, dim=-1), v)
    return weights.linear(out.reshape(n, shape.heads * shape.head_dim).to(x.dtype), p + "o_proj.weight")


def _context_kv(shape: DrafterShape, weights: DrafterWeights, layer: int, context: Tensor, positions: Tensor) -> tuple[Tensor, Tensor]:
    """文脈の K/V（層ごと。学習側 Attention.kv と同じ: k_proj → k_norm → RoPE、v_proj）。"""
    p = f"layers.{layer}.self_attn."
    k = _rms(weights.linear(context, p + "k_proj.weight").reshape(-1, shape.kv_heads, shape.head_dim), weights[p + "k_norm.weight"], shape.eps)
    v = weights.linear(context, p + "v_proj.weight").reshape(-1, shape.kv_heads, shape.head_dim)
    cos, sin = _rope_cos_sin(positions, shape.head_dim, shape.rope_theta)
    return _apply_rope(k, cos, sin), v


def context_kv(shape: DrafterShape, weights: DrafterWeights, layer: int, context: Tensor, positions: Tensor) -> tuple[Tensor, Tensor]:
    """文脈の K/V の公開の口（E-H23b: 草案の文脈の K/V を位置ごとに控えて使い回す）。値は `_context_kv` と同じ。"""
    return _context_kv(shape, weights, layer, context, positions)


def _mlp(weights: DrafterWeights, layer: int, x: Tensor) -> Tensor:
    """SwiGLU（gate/up/down、bias なし）。"""
    p = f"layers.{layer}.mlp."
    return weights.linear(F.silu(weights.linear(x, p + "gate_proj.weight")) * weights.linear(x, p + "up_proj.weight"), p + "down_proj.weight")


def _conv(shape: DrafterShape, weights: DrafterWeights, layer: int, name: str, x: Tensor, block: int) -> tuple[Tensor, Tensor]:
    """GroupedConv.prepare（係数の前半で畳み込み、後半の係数を返す）。"""
    p = f"layers.{layer}.{name}."
    groups = shape.hidden // shape.group
    coef = weights.linear(x, p + "kernel_projection.weight").reshape(*x.shape[:-1], 2, shape.taps, groups)
    base = weights[p + "base_kernel"]
    return _grouped_conv(x, coef[..., 0, :, :], base[0], block, groups, shape.group, shape.taps), coef[..., 1, :, :]


def _conv_finish(shape: DrafterShape, weights: DrafterWeights, layer: int, name: str, x: Tensor, coef: Tensor, block: int) -> Tensor:
    """GroupedConv.finish（後半の基底で畳み込む）。"""
    base = weights[f"layers.{layer}.{name}.base_kernel"]
    groups = shape.hidden // shape.group
    return _grouped_conv(x, coef, base[1], block, groups, shape.group, shape.taps)


def _decoder_layer(shape: DrafterShape, weights: DrafterWeights, layer: int, positions: Tensor, x: Tensor,
                   ctx_kv: tuple[Tensor, Tensor], ctx: int, block: int, residual: Tensor | None, *,
                   ctx_mask: Tensor | None = None,
                   ring_ctx: tuple[Tensor, Tensor] | None = None) -> tuple[Tensor, Tensor]:
    """1 層。学習側 DecoderLayer.forward の残差融合の順序をそのまま書く。"""
    p = f"layers.{layer}."
    if residual is None:
        residual = x
        x = _rms(x, weights[p + "input_layernorm.weight"], shape.eps)
    else:
        residual = x + residual
        x = _rms(residual, weights[p + "input_layernorm.weight"], shape.eps)
    conv, coef = _conv(shape, weights, layer, "attention_conv", x, block)
    attn_out = _attention(shape, weights, layer, conv, ctx_kv, positions, ctx, block, ctx_mask=ctx_mask, ring_ctx=ring_ctx)
    attn = _conv_finish(shape, weights, layer, "attention_conv", attn_out, coef, block)
    residual = attn + residual
    x = _rms(residual, weights[p + "post_attention_layernorm.weight"], shape.eps)
    conv_m, coef_m = _conv(shape, weights, layer, "mlp_conv", x, block)
    mlp = _mlp(weights, layer, conv_m)
    return _conv_finish(shape, weights, layer, "mlp_conv", mlp, coef_m, block), residual


def backbone_forward(shape: DrafterShape, weights: DrafterWeights, block_embeds: Tensor, context: Tensor | None,
                     positions: Tensor, *, ctx_kv: Sequence[tuple[Tensor, Tensor]] | None = None,
                     ctx_mask: Tensor | None = None,
                     ring_ctx: tuple[Tensor, Tensor] | None = None) -> Tensor:
    """backbone の forward。block_embeds [B, H]、context [ctx, H]（project_context 済み）、positions [ctx+B]。戻り [B, H]。

    ctx_kv（E-H23b）: 層ごとの文脈の K/V（`_context_kv` の値）を外から渡す（草案ごとに文脈全体を射影し直さない）。context は使わない。
    ctx_mask: 固定長 KV キャッシュ用の有効マスク `[ctx]`（bool）。指定時は `positions` は `[B]` でも可（CUDA Graph 用）。
    ring_ctx: E-H39e 融合リングバッファ attention 用の `(lo_dev, n_rows_dev)`。
    """
    if ctx_kv is not None:
        if len(ctx_kv) != shape.layers:
            raise ValueError("BLOCK drafter context K/V must cover every layer")
        ctx = int(ctx_kv[0][0].shape[0])
    elif context is not None:
        ctx = int(context.shape[0])
    else:
        raise ValueError("BLOCK drafter backbone needs the context or its K/V")
    block = block_embeds.shape[0]
    valid_pos = positions.shape == (ctx + block,) or ((ctx_mask is not None or ring_ctx is not None) and positions.shape == (block,))
    if block not in BLOCK_CHOICES or not valid_pos:
        raise ValueError("BLOCK drafter block size (4 or 8) / positions must cover context and block")
    x = block_embeds
    residual: Tensor | None = None
    for layer in range(shape.layers):
        if ctx_kv is not None:
            kv = ctx_kv[layer]
        else:
            assert context is not None
            kv = _context_kv(shape, weights, layer, context, positions[:ctx])
        x, residual = _decoder_layer(shape, weights, layer, positions, x, kv, ctx, block, residual,
                                     ctx_mask=ctx_mask, ring_ctx=ring_ctx)
    total = x + residual if residual is not None else x
    return _rms(total, weights["norm.weight"], shape.eps)


def greedy_path(scores: Tensor) -> Tensor:
    """greedy walk（学習側 greedy_path と同じ）。スロット0 は p=0 行の argmax、以後は前スロットで選んだ候補の行の argmax。
    形 [B,E,K,K] → [B,E]（候補位置）。
    """
    b, e, _k, _ = scores.shape
    first = scores[:, 0, 0].argmax(dim=-1)
    path = [first]
    current = first
    for slot in range(1, e):
        row = scores[torch.arange(b, device=scores.device), slot, current]
        current = row.argmax(dim=-1)
        path.append(current)
    return torch.stack(path, dim=1)


def _selector_scores(anchor: Tensor, cand: Tensor, unary: Tensor, hidden: Tensor, pred_table: Tensor, succ_table: Tensor) -> Tensor:
    """score[b,e,p,c] = unary[b,e,c] + <pred_table[pred[b,e,p]] ⊙ hidden[b,e], succ_table[cand[b,e,c]]>（学習側と同じ）。"""
    b, _e, k = cand.shape
    pred_ids = torch.cat([anchor[:, None, None].expand(b, 1, k), cand[:, :-1]], dim=1)
    # 表は BF16 のまま渡され得る（E-H20: 表全体を FP32 にせず、引いた行だけを FP32 にする。BF16 → FP32 は厳密なので値は同じ）
    predecessors = pred_table[pred_ids].float()
    successors = succ_table[cand].float()
    interaction = torch.einsum("bepr,becr->bepc", predecessors * hidden[:, :, None], successors)
    return unary[:, :, None, :] + interaction


def draft_block(weights: DrafterWeights, shape: DrafterShape, *, context: Tensor, anchor_id: int, embed: Tensor,
                lm_head: Tensor, block: int, context_start: int = 0, head_fn: Any = None) -> DraftResult:
    """1 block の草案（学習側 draft_block と同じ式）。

    位置 1..B-1 の hidden から lm_head の top-K 候補を出し、candidate selector の greedy walk で草案を決める。
    embed・lm_head は BF16 のまま掛ける（学習側と同じ）。context_start は文脈先頭の絶対位置（窓の切出しに使う）。
    """
    if block not in BLOCK_CHOICES:
        raise ValueError("BLOCK drafter block must be 4 or 8")
    if type(context_start) is not int or context_start < 0:
        raise ValueError("BLOCK drafter context_start must be a non-negative int")
    if not 0 <= anchor_id < shape.vocab:
        raise ValueError("BLOCK drafter anchor id outside vocabulary")
    device = context.device
    ids = torch.tensor(block_input_ids(anchor_id, shape.mask_id, block), dtype=torch.long, device=device)
    block_embeds = embed[ids.to(embed.device)].to(device=device, dtype=torch.float32)
    ctx = context.shape[0]
    positions = torch.arange(context_start, context_start + ctx + block, dtype=torch.long, device=device)
    cand, idx, logits, pred_hidden = draft_core(weights, shape, context=context, block_embeds=block_embeds, ids=ids,
                                                positions=positions, lm_head=lm_head, head_fn=head_fn)
    tokens = tuple(cand.gather(1, idx[:, None])[:, 0].tolist())
    return DraftResult(draft_tokens=tokens, candidate_ids=cand, path_indices=tuple(idx.tolist()), logits=logits, hidden=pred_hidden)


def select_draft_path(anchor_id: Tensor, cand: Tensor, unary: Tensor, rank_hidden: Tensor,
                      pred_table: Tensor, succ_table: Tensor) -> Tensor:
    """候補 (cand, unary, rank_hidden) と codebook から greedy 経路 `idx`（`[E]`）を選ぶ。

    codebook が CPU に退避されている場合（CUDA 時の VRAM 節約）は、数 KB の入力だけ CPU へ移して計算する。
    """
    tdev = pred_table.device
    scores = _selector_scores(
        anchor_id.to(tdev), cand.to(tdev)[None], unary.to(tdev)[None], rank_hidden.to(tdev)[None],
        pred_table, succ_table,
    )
    return greedy_path(scores)[0]


def draft_core_candidates(weights: DrafterWeights, shape: DrafterShape, *, context: Tensor | None, block_embeds: Tensor,
                          positions: Tensor, lm_head: Tensor, head_fn: Any = None,
                          ctx_kv: Sequence[tuple[Tensor, Tensor]] | None = None,
                          ctx_mask: Tensor | None = None,
                          ring_ctx: tuple[Tensor, Tensor] | None = None) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """`draft_core` の codebook 参照前まで（backbone・lm_head・top-K・rank_hidden）。host 同期なし・CUDA Graph 対応。"""
    if ctx_kv is None:
        hidden = backbone_forward(shape, weights, block_embeds, context, positions)
    else:
        hidden = backbone_forward(shape, weights, block_embeds, context, positions,
                                  ctx_kv=ctx_kv, ctx_mask=ctx_mask, ring_ctx=ring_ctx)
    pred_hidden = hidden[1:]
    rank_hidden = weights.linear(pred_hidden, "candidate_selector.hidden_projection.weight")
    if head_fn is not None:
        # E-H21（--drafter-shared-head、既定 off）: target の lm_head の線形（FP8 の W8A16）をそのまま使い、BF16 の複製（約 1.27GB）を
        # 持たない。草案の logits は加算順・精度の差で変わり得る（草案は提案だけで、greedy の出力は target が決める）
        logits = head_fn(pred_hidden.to(torch.bfloat16)).float()
    else:
        logits = (pred_hidden.to(lm_head.dtype) @ lm_head.T).float()
    # CUDA の大語彙は topk で上位 K 個だけ抽出（全語彙 argsort を回避）。CPU・小語彙は従来の安定 argsort。
    if logits.device.type == "cuda" and int(logits.shape[-1]) > 1024:
        cand = torch.topk(logits, k=shape.top_k, dim=-1, largest=True, sorted=True).indices
    else:
        cand = torch.argsort(logits, dim=-1, descending=True, stable=True)[:, :shape.top_k]
    unary = logits.gather(1, cand)
    return cand, unary, rank_hidden, logits, pred_hidden


def draft_core(weights: DrafterWeights, shape: DrafterShape, *, context: Tensor | None, block_embeds: Tensor, ids: Tensor,
               positions: Tensor, lm_head: Tensor, head_fn: Any = None,
               ctx_kv: Sequence[tuple[Tensor, Tensor]] | None = None,
               ctx_mask: Tensor | None = None,
               ring_ctx: tuple[Tensor, Tensor] | None = None) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """`draft_block` の device の計算（codebook が同一 device なら host と同期しない）。戻りは (候補, 経路, logits, hidden)。

    ids は block の入力 ID（先頭が anchor）、positions は文脈＋block の絶対位置（ctx_mask/ring_ctx 指定時は block のみ可）。
    ctx_kv（E-H23b）は `backbone_forward` と同じ（文脈の K/V を外から渡す）。
    """
    cand, unary, rank_hidden, logits, pred_hidden = draft_core_candidates(
        weights, shape, context=context, block_embeds=block_embeds, positions=positions,
        lm_head=lm_head, head_fn=head_fn, ctx_kv=ctx_kv, ctx_mask=ctx_mask, ring_ctx=ring_ctx,
    )
    pred_table = weights.raw("candidate_selector.predecessor_codebook")
    succ_table = weights.raw("candidate_selector.successor_codebook")
    idx = select_draft_path(ids[:1], cand, unary, rank_hidden, pred_table, succ_table)
    if idx.device != cand.device:
        idx = idx.to(cand.device)
    return cand, idx, logits, pred_hidden


__all__ = ["BLOCK_CHOICES", "DraftResult", "DrafterShape", "DrafterWeights", "backbone_forward", "block_input_ids",
           "context_kv", "draft_block", "draft_core", "draft_core_candidates", "greedy_path", "hc_mean",
           "project_context", "select_draft_path"]
