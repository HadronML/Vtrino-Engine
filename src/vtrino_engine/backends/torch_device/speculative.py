"""CUDA 上での speculative sampling（temperature > 0）高速経路。

`model/executor.py` の torch 非依存境界を保つため、`backends/torch_device/` 配下に配置する。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from vtrino_engine.backends.base import Sampling
from vtrino_engine.backends.handles import TensorHandle
from vtrino_engine.errors import BlockError
from vtrino_engine.speculative import RoundDecision, SparseDist, _check_sparse_dist, decide_round_topk_rows


def is_cuda_tensor(logits: TensorHandle) -> bool:
    """logits が CUDA 上の torch Tensor かどうかを判定する。"""
    if type(logits).__module__.startswith("mlx."):
        return False
    dev = getattr(logits, "device", None)
    return getattr(dev, "type", None) == "cuda"


def decide_round_cuda(logits: TensorHandle, drafts: tuple[int, ...], *, policy: Sampling,
                      histories: list[tuple[int, ...]], rng: Any,
                      draft_q: Sequence[SparseDist] | None = None) -> RoundDecision:
    """CUDA 上で temperature>0 の speculative sampling を行い、全語彙 D2H と CPU argsort を省く。

    - `0 < top_k <= 4096`: GPU 上で top-k だけを抽出（境界同点が無ければ [B, K] のみ D2H して FP64 の
      `decide_round_topk_rows` で exact に採否・残差抽選する）。`draft_q`（点質量 None または `SparseDist` 列）対応。
    - `top_k == 0` / 大 K: GPU 上で batched `torch.sort`・softmax・min_p/top_p・残差 `searchsorted` を実行し、
      scalar だけを host へ返す。
    """
    t: Any = logits
    if t.ndim == 3:
        t = t[0]
    if t.ndim != 2:
        raise BlockError("BLOCK verify logits must be [positions, vocab]")
    n, vocab = int(t.shape[0]), int(t.shape[1])
    if n != len(drafts) + 1 or len(histories) != n:
        raise BlockError("BLOCK verify rows must be one more than the drafts, with one history per row")
    if any(type(tok) is not int for tok in drafts):
        raise BlockError("BLOCK draft tokens must be integers")
    if vocab < 1:
        raise BlockError("BLOCK distribution needs a 1-D logits row")
    if policy.temperature <= 0 or not 0 < policy.top_p <= 1 or not 0 <= policy.min_p <= 1 or policy.repetition <= 0:
        raise BlockError("BLOCK invalid sampling policy")
    if type(policy.top_k) is not int or policy.top_k < 0:
        raise BlockError("BLOCK top_k must be an integer ≥ 0")
    if draft_q is not None and len(draft_q) != len(drafts):
        raise BlockError("BLOCK draft_q length must match drafts")

    a = t.detach().float()
    has_penalty = policy.repetition != 1.0 or policy.presence != 0.0 or policy.frequency != 0.0
    if has_penalty:
        a = a.clone()
        for i, hist in enumerate(histories):
            if any(type(tok) is not int or not 0 <= tok < vocab for tok in hist):
                raise BlockError("BLOCK history token ID out of range")
            if not hist:
                continue
            h_t = torch.tensor(hist, dtype=torch.int64, device=a.device)
            uniq, cnt = torch.unique(h_t, return_counts=True)
            vals_u = a[i, uniq].double()
            if policy.repetition != 1.0:
                vals_u = torch.where(vals_u > 0, vals_u / policy.repetition, vals_u * policy.repetition)
            if policy.presence != 0.0:
                vals_u = vals_u - policy.presence
            if policy.frequency != 0.0:
                vals_u = vals_u - policy.frequency * cnt.double()
            a[i, uniq] = vals_u.float()

    # Fast Path A: top_k > 0（Vtrino 既定 top_k=20 を含む）— GPU topk の [B, K] だけ D2H して FP64 exact 判定
    if 0 < policy.top_k <= 4096:
        k = min(policy.top_k, vocab)
        vals_k, idx_k = torch.topk(a, k=k, dim=-1, largest=True, sorted=True)
        has_tie = (k < vocab) and bool(((a == vals_k[:, -1:]).sum(dim=-1) > 1).any().item())
        if not has_tie:
            return decide_round_topk_rows(
                vals_k.double().cpu().numpy(), idx_k.cpu().numpy(), vocab, drafts,
                policy=policy, histories=histories, rng=rng, draft_q=draft_q,
            )

    # Fast Path B: top_k == 0 / 大 K / 境界同点 — GPU 上で batched sort + softmax + searchsorted
    vals, idx = torch.sort(a / policy.temperature, dim=-1, descending=True, stable=True)
    if policy.top_k > 0:
        k = min(policy.top_k, vocab)
        if k <= 4096:
            idx_k = idx[:, :k]
            vals_k = a.gather(1, idx_k)
            return decide_round_topk_rows(
                vals_k.double().cpu().numpy(), idx_k.cpu().numpy(), vocab, drafts,
                policy=policy, histories=histories, rng=rng, draft_q=draft_q,
            )
        vals = vals[:, :k]
        idx = idx[:, :k]
    probs = torch.softmax(vals, dim=-1)
    zero = torch.zeros((), dtype=probs.dtype, device=probs.device)
    if policy.min_p > 0.0:
        keep = probs >= (probs[:, :1] * policy.min_p)
        probs = torch.where(keep, probs, zero)
    else:
        keep = probs > 0.0
    if policy.top_p < 1.0:
        cum = probs.cumsum(dim=-1)
        keep_top_p = keep & ((cum - probs) < policy.top_p)
        probs = torch.where(keep_top_p, probs, zero)
    probs = probs / probs.sum(dim=-1, keepdim=True)

    def _sample_row_gpu(row_probs: Any, row_idx: Any, uniform: float) -> int:
        if not 0.0 <= uniform < 1.0:
            raise BlockError("BLOCK uniform must be in [0, 1)")
        pos = row_probs > 0.0
        rp = row_probs[pos]
        ri = row_idx[pos]
        rcum = rp.cumsum(0)
        u_t = torch.tensor(uniform, dtype=rcum.dtype, device=rcum.device)
        pick = int(torch.searchsorted(rcum, u_t, right=True).item())
        return int(ri[min(pick, int(ri.numel()) - 1)].item())

    tokens: list[int] = []
    for i, d in enumerate(drafts):
        if not has_penalty and any(type(tok) is not int or not 0 <= tok < vocab for tok in histories[i]):
            raise BlockError("BLOCK history token ID out of range")
        if not 0 <= d < vocab:
            raise BlockError("BLOCK draft token ID out of range")
        mask_d = idx[i] == d
        p_d = float(probs[i][mask_d].sum().item())
        if draft_q is None:
            alpha = min(1.0, p_d)
            if float(rng.random()) < alpha:
                tokens.append(d)
                continue
            res = torch.where(mask_d, zero, probs[i])
        else:
            qi = draft_q[i]
            _check_sparse_dist(qi, vocab)
            q_ids = np.asarray(qi.ids, np.int64)
            q_probs = np.asarray(qi.probs, np.float64)
            q_matches = np.flatnonzero(q_ids == d)
            q_d = float(q_probs[q_matches[0]]) if len(q_matches) else 0.0
            if q_d <= 0.0:
                raise BlockError("BLOCK draft token has zero proposal probability")
            alpha = min(1.0, p_d / q_d)
            if float(rng.random()) < alpha:
                tokens.append(d)
                continue
            q_dense = torch.zeros(vocab, dtype=probs.dtype, device=probs.device)
            q_dense[torch.tensor(q_ids, dtype=torch.int64, device=probs.device)] = torch.tensor(
                q_probs, dtype=probs.dtype, device=probs.device
            )
            res = torch.clamp(probs[i] - q_dense.gather(0, idx[i]), min=0.0)
        mass = float(res.sum().item())
        if mass <= 0.0:
            raise BlockError("BLOCK residual distribution is empty (p equals q on a rejected draft)")
        tokens.append(_sample_row_gpu(res / mass, idx[i], float(rng.random())))
        return RoundDecision(accepted=i, tokens=tuple(tokens))
    if not has_penalty and any(type(tok) is not int or not 0 <= tok < vocab for tok in histories[n - 1]):
        raise BlockError("BLOCK history token ID out of range")
    tokens.append(_sample_row_gpu(probs[n - 1], idx[n - 1], float(rng.random())))
    return RoundDecision(accepted=len(drafts), tokens=tuple(tokens))
