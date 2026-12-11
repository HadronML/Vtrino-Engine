"""E-H19（prefill の速さ）: QSA の attention を、選んだ key の ID から直接計算する Triton kernel（実験、既定 off）。

今の経路（`ResidentQSA.qsa_attention`）は query 行ごとに bmm・softmax・bmm を回し、prefill の 1 chunk（1,680 行）で
層あたり約 240ms（実機 RTX 3060、kernel の起動回数が律速）。ここは (行, kv head) ごとに 1 つの program で:

1. 1 回目: 選んだ key を BK 個ずつ集め、K（E4M3 code × 層の scale → BF16 に丸める）と q（BF16）の積 × d^-0.5（FP32）から
   softmax の最大値と分母を online で求める。
2. 2 回目: logits を作り直し、確率 = exp(logit − 最大)/分母 を BF16 に丸め、V（NVFP4: E2M1 × (E4M3 の block scale × global)
   → BF16 に丸める）との積を FP32 で足し、最後に BF16 に丸める。

式と丸めの位置は参照（行ごとの経路）と同じ。違うのは内積・softmax の分母の加算順だけ（値は bit 一致しない。既定 off）。
"""

from __future__ import annotations

try:
    import triton.language as tl  # type: ignore[import-not-found, unused-ignore]
except ImportError:
    tl = None  # type: ignore[assignment, unused-ignore]

from typing import Any

import torch
from torch import Tensor

from vtrino_engine.errors import BlockError

_KERNEL_CACHE: dict[str, Any] = {}
BK = 32  # 1 回に集める key の数
GP = 16  # query head の群（12）を tl.dot の最小の 16 に詰める


def _kernel() -> Any:
    """kernel を初回の呼出しで 1 回だけ定義する（triton は CUDA の host にだけある）。"""
    cached = _KERNEL_CACHE.get("qsa_sparse")
    if cached is not None:
        return cached
    import triton  # type: ignore[import-not-found, unused-ignore]
    import triton.language as tl  # type: ignore[import-not-found, unused-ignore]

    from vtrino_engine.backends.torch_device.e4m3_triton import _jit_helper

    e4m3_to_f32 = _jit_helper()

    @triton.jit  # type: ignore[untyped-decorator, unused-ignore]
    def e2m1_to_f32(code):  # type: ignore[no-untyped-def, unused-ignore]
        """E2M1 の 4bit code（int32）→ FP32（0, .5, 1, 1.5, 2, 3, 4, 6、符号は bit3）。"""
        idx = code & 7
        e = (idx >> 1) & 3
        m = (idx & 1).to(tl.float32)
        mag = tl.where(idx < 2, idx.to(tl.float32) * 0.5, (1.0 + 0.5 * m) * tl.exp2((e - 1).to(tl.float32)))
        return tl.where((code & 8) != 0, -mag, mag)

    globals()["e2m1_to_f32"] = e2m1_to_f32
    globals()["e4m3_to_f32"] = e4m3_to_f32

    @triton.jit  # type: ignore[untyped-decorator, unused-ignore]
    def qsa_sparse(q_ptr, ids_ptr, starts_ptr, counts_ptr, kc_ptr, vd_ptr, vs_ptr, vg_ptr, out_ptr, k_scale, sm_scale,  # type: ignore[no-untyped-def, unused-ignore]
                   HK: tl.constexpr, G: tl.constexpr, D: tl.constexpr, BLOCK_K: tl.constexpr, GPAD: tl.constexpr):
        row = tl.program_id(0)
        h = tl.program_id(1)
        start = tl.load(starts_ptr + row)
        count = tl.load(counts_ptr + row)
        gi = tl.arange(0, GPAD)
        di = tl.arange(0, D)
        gmask = gi < G
        qh = h * G + gi  # query head
        q = tl.load(q_ptr + (row * HK * G + qh)[:, None] * D + di[None, :], mask=gmask[:, None], other=0.0).to(tl.float32)
        q = q.to(tl.bfloat16)
        m_i = tl.full([GPAD], float("-inf"), tl.float32)
        l_i = tl.zeros([GPAD], tl.float32)
        ki = tl.arange(0, BLOCK_K)
        # 1 回目: 最大値と分母（online）
        for k0 in range(0, count, BLOCK_K):
            kmask = (k0 + ki) < count
            ids = tl.load(ids_ptr + start + k0 + ki, mask=kmask, other=0).to(tl.int64)
            kc = tl.load(kc_ptr + (ids[:, None] * HK + h) * D + di[None, :], mask=kmask[:, None], other=0).to(tl.int32)
            k = (e4m3_to_f32(kc) * k_scale).to(tl.bfloat16)
            s = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale
            s = tl.where(kmask[None, :], s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            l_i = l_i * tl.exp(m_i - m_new) + tl.sum(tl.exp(s - m_new[:, None]), axis=1)
            m_i = m_new
        # 2 回目: 確率（BF16 に丸める）× V
        acc = tl.zeros([GPAD, D], tl.float32)
        half = tl.arange(0, D // 2)
        grp = tl.arange(0, D // 16)
        for k0 in range(0, count, BLOCK_K):
            kmask = (k0 + ki) < count
            ids = tl.load(ids_ptr + start + k0 + ki, mask=kmask, other=0).to(tl.int64)
            kc = tl.load(kc_ptr + (ids[:, None] * HK + h) * D + di[None, :], mask=kmask[:, None], other=0).to(tl.int32)
            k = (e4m3_to_f32(kc) * k_scale).to(tl.bfloat16)
            s = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale
            s = tl.where(kmask[None, :], s, float("-inf"))
            p = (tl.exp(s - m_i[:, None]) / l_i[:, None]).to(tl.bfloat16)
            # V: data [BK, D/2]（低 nibble が偶数要素）、block scale [BK, D/16]、global [BK]
            byte = tl.load(vd_ptr + (ids[:, None] * HK + h) * (D // 2) + half[None, :], mask=kmask[:, None], other=0).to(tl.int32)
            lo = e2m1_to_f32(byte & 15)
            hi = e2m1_to_f32(byte >> 4)
            vals = tl.interleave(lo, hi)  # [BK, D]（偶数 = lo、奇数 = hi）
            bsc = e4m3_to_f32(tl.load(vs_ptr + (ids[:, None] * HK + h) * (D // 16) + grp[None, :], mask=kmask[:, None],
                                      other=0).to(tl.int32))
            glob = tl.load(vg_ptr + ids * HK + h, mask=kmask, other=0.0)
            mult = bsc * glob[:, None]  # [BK, D/16]
            v = (tl.reshape(vals, [BLOCK_K, D // 16, 16]) * mult[:, :, None]).to(tl.bfloat16)
            v = tl.reshape(v, [BLOCK_K, D])
            acc += tl.dot(p, v).to(tl.float32)
        o = acc.to(tl.bfloat16)
        tl.store(out_ptr + (row * HK * G + qh)[:, None] * D + di[None, :], o, mask=gmask[:, None])

    _KERNEL_CACHE["qsa_sparse"] = qsa_sparse
    return qsa_sparse


def _kernel_bf16() -> Any:
    """E-H38d: 事前復元済み BF16 K/V を 1-pass online FlashAttention で読む Prefill QSA カーネル。"""
    cached = _KERNEL_CACHE.get("qsa_sparse_bf16")
    if cached is not None:
        return cached
    import triton  # type: ignore[import-not-found, unused-ignore]
    import triton.language as tl  # type: ignore[import-not-found, unused-ignore]

    @triton.jit  # type: ignore[untyped-decorator, unused-ignore]
    def qsa_sparse_bf16(q_ptr, ids_ptr, starts_ptr, counts_ptr, k_ptr, v_ptr, out_ptr, sm_scale,  # type: ignore[no-untyped-def, unused-ignore]
                        HK: tl.constexpr, G: tl.constexpr, D: tl.constexpr, BLOCK_K: tl.constexpr, GPAD: tl.constexpr):
        row = tl.program_id(0)
        h = tl.program_id(1)
        start = tl.load(starts_ptr + row)
        count = tl.load(counts_ptr + row)
        gi = tl.arange(0, GPAD)
        di = tl.arange(0, D)
        gmask = gi < G
        qh = h * G + gi
        q = tl.load(q_ptr + (row * HK * G + qh)[:, None] * D + di[None, :], mask=gmask[:, None], other=0.0).to(tl.bfloat16)
        m_i = tl.full([GPAD], float("-inf"), tl.float32)
        l_i = tl.zeros([GPAD], tl.float32)
        acc = tl.zeros([GPAD, D], tl.float32)
        ki = tl.arange(0, BLOCK_K)
        for k0 in range(0, count, BLOCK_K):
            kmask = (k0 + ki) < count
            ids = tl.load(ids_ptr + start + k0 + ki, mask=kmask, other=0).to(tl.int64)
            base = (ids[:, None] * HK + h) * D + di[None, :]
            k = tl.load(k_ptr + base, mask=kmask[:, None], other=0.0).to(tl.bfloat16)
            s = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale
            s = tl.where(kmask[None, :], s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v = tl.load(v_ptr + base, mask=kmask[:, None], other=0.0).to(tl.bfloat16)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v).to(tl.float32)
            m_i = m_new
        o = (acc / l_i[:, None]).to(tl.bfloat16)
        tl.store(out_ptr + (row * HK * G + qh)[:, None] * D + di[None, :], o, mask=gmask[:, None])

    _KERNEL_CACHE["qsa_sparse_bf16"] = qsa_sparse_bf16
    return qsa_sparse_bf16


def qsa_sparse_bf16_attention(
    q: Tensor, ids: Tensor, counts: Tensor, k_bf16: Tensor, v_bf16: Tensor, *, kv_heads: int
) -> Tensor:
    """E-H38d: 事前復元済み BF16 K/V `[T, Hk, D]` に対する 1-pass online FlashAttention（Triton）。"""
    n, hq, d = q.shape
    if hq % kv_heads or d % 16 or q.dtype != torch.bfloat16 or not q.is_cuda:
        raise BlockError("BLOCK qsa_sparse_bf16_attention: unsupported shape/dtype/device")
    group = hq // kv_heads
    if group > GP:
        raise BlockError("BLOCK qsa_sparse_bf16_attention: query group larger than the kernel's 16")
    counts = counts.to(device=q.device, dtype=torch.int64)
    starts = torch.cumsum(counts, 0) - counts
    out = torch.empty_like(q)
    _kernel_bf16()[(n, kv_heads)](
        q.contiguous(), ids.contiguous(), starts, counts, k_bf16.contiguous(), v_bf16.contiguous(),
        out, float(d) ** -0.5, HK=kv_heads, G=group, D=d, BLOCK_K=64, GPAD=GP,
    )
    return out


def qsa_sparse_attention(q: Tensor, ids: Tensor, counts: Tensor, k_code: Tensor, k_scale: float, v_data: Tensor,
                         v_block: Tensor, v_global: Tensor, *, kv_heads: int) -> Tensor:
    """BF16 [n, Hq, D] の attention（gate を掛ける前）。ids は行の順に連結した選択 ID（int64、長さ Σcounts）。

    k_code [N, Hk, D] uint8、v_data [N, Hk, D/2] uint8、v_block [N, Hk, D/16] uint8、v_global [N, Hk, 1] FP32（全て device）。
    """
    n, hq, d = q.shape
    if hq % kv_heads or d % 16 or q.dtype != torch.bfloat16 or not q.is_cuda:
        raise BlockError("BLOCK qsa_sparse_attention: unsupported shape/dtype/device")
    group = hq // kv_heads
    if group > GP:
        raise BlockError("BLOCK qsa_sparse_attention: query group larger than the kernel's 16")
    counts = counts.to(device=q.device, dtype=torch.int64)
    starts = torch.cumsum(counts, 0) - counts
    out = torch.empty_like(q)
    _kernel()[(n, kv_heads)](q.contiguous(), ids.contiguous(), starts, counts, k_code, v_data, v_block, v_global.reshape(-1),
                             out, float(k_scale), float(d) ** -0.5, HK=kv_heads, G=group, D=d, BLOCK_K=BK, GPAD=GP)
    return out
