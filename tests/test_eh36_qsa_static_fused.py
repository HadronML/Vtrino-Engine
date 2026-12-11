"""E-H36a: QSA score_static（有効長早期終了＋exact 3-pass radix topK）と post_static（UVA 直接 FlashDecoding）の精度検証。"""

from __future__ import annotations

import math

import pytest
import torch

from vtrino_engine.backends.reference.ops import BF, bf, e4m3_decode_unchecked, e4m3_encode
from vtrino_engine.backends.torch_device.fused_routed_int8 import qsa_post_static_cuda, qsa_score_static_cuda
from vtrino_engine.backends.torch_device.qsa_resident import NVFP4_GLOBAL_DIVISOR, nvfp4_decode_trusted, nvfp4_encode_trusted


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_eh36_qsa_score_static_parity() -> None:
    """E-H36a: `qsa_score_static_cuda` が g_row <= budget と g_row > budget の両方で参照 top-budget 集合と一致する。"""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(360)
    n, ih, idim, cap, budget = 4, 4, 128, 4096, 512
    groups = torch.randn((cap + 1, idim), generator=gen, device=dev, dtype=BF) * 0.5
    q32 = torch.randn((n, ih, idim), generator=gen, device=dev, dtype=torch.float32) * 0.5
    sc_buf = torch.empty((n, cap), dtype=torch.float32, device=dev)
    order_out = torch.zeros((n, budget), dtype=torch.int64, device=dev)

    # 1. 短文脈: g_row <= budget → 0..budget-1 を即時返却
    g_short = torch.tensor([60, 61, 61, 61], dtype=torch.int64, device=dev)
    assert qsa_score_static_cuda(groups, q32, g_short, sc_buf, order_out, cap=cap, budget=budget)
    expected_iota = torch.arange(budget, dtype=torch.int64, device=dev).unsqueeze(0).expand(n, -1)
    assert torch.equal(order_out, expected_iota)

    # 2. 長文脈: g_row > budget（同点を含む）→ exact top-budget 集合と一致
    groups[100:120] = groups[100]  # 意図的な同点群
    g_long = torch.tensor([900, 1500, 2048, 4096], dtype=torch.int64, device=dev)
    assert qsa_score_static_cuda(groups, q32, g_long, sc_buf, order_out, cap=cap, budget=budget)

    keys32 = groups[:cap].float()
    ref_sc = torch.relu(keys32 @ q32.reshape(n * ih, idim).T).view(cap, n, ih).sum(dim=2).T
    cols = torch.arange(cap, dtype=torch.int64, device=dev)[None, :]
    ref_sc = torch.where(cols < g_long[:, None], ref_sc, torch.full_like(ref_sc, -math.inf))
    ref_order = torch.argsort(-ref_sc, dim=1, stable=True)[:, :budget]
    for r in range(n):
        got_set = set(order_out[r].tolist())
        ref_set = set(ref_order[r].tolist())
        assert len(got_set) == budget
        # FP32 積和の丸め差が境界 1e-6 に乗らない要素の一致・集合の一致を検証
        diff_got = got_set - ref_set
        diff_ref = ref_set - got_set
        if diff_got:
            min_ref_sc = float(ref_sc[r, ref_order[r, -1]].item())
            for idx in diff_got:
                assert abs(float(ref_sc[r, idx].item()) - min_ref_sc) < 1e-3, (r, idx, len(diff_got), len(diff_ref))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("kv_host", [False, True])
def test_cuda_eh36_qsa_post_static_parity(kv_host: bool) -> None:
    """E-H36a: `qsa_post_static_cuda`（GPU KV / pinned CPU UVA KV）が参照 `post_static` と高精度一致する。"""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(361)
    n, qh, kvh, d, budget, cap_tok = 4, 24, 2, 256, 512, 2500
    group = qh // kvh
    k_scale = 0.125

    k_raw_bf = torch.randn((cap_tok, kvh, d), generator=gen, device=dev, dtype=BF) * 0.5
    v_raw_bf = torch.randn((cap_tok, kvh, d), generator=gen, device=dev, dtype=BF) * 0.5
    k_code = e4m3_encode(k_raw_bf.float() / k_scale).contiguous()
    vf = v_raw_bf.float()
    amax = vf.abs().amax(dim=-1, keepdim=True)
    vg = torch.where(amax > 0, amax / NVFP4_GLOBAL_DIVISOR, torch.ones_like(amax)).float().contiguous()
    v_code, v_block = nvfp4_encode_trusted(vf, vg)
    v_code, v_block = v_code.contiguous(), v_block.contiguous()

    if kv_host:
        bk = k_code.cpu().pin_memory()
        bv = v_code.cpu().pin_memory()
        bvs = v_block.cpu().pin_memory()
        bvg = vg.cpu().pin_memory()
    else:
        bk, bv, bvs, bvg = k_code, v_code, v_block, vg

    q = torch.randn((n, qh, d), generator=gen, device=dev, dtype=BF)
    gate = torch.randn((n, qh, d), generator=gen, device=dev, dtype=BF)
    ws = (
        torch.empty((n, kvh, 8, group), dtype=torch.float32, device=dev),
        torch.empty((n, kvh, 8, group), dtype=torch.float32, device=dev),
        torch.empty((n, kvh, 8, group, d), dtype=torch.float32, device=dev),
    )

    # 短文脈 (start=240) と長文脈 (start=2300, budget 超過) の両方を検証
    for start in (240, 2300):
        positions = tuple(range(start, start + n))
        g_row = [(ps + 1) // 4 for ps in positions]
        m4 = [4 * min(g, budget) for g in g_row]
        base = [4 * g for g in g_row]
        cnt = [m + (ps + 1 - b_) for m, ps, b_ in zip(m4, positions, base, strict=True)]
        meta = torch.tensor([m4, base, cnt], dtype=torch.int64, device=dev)
        pos_long = torch.tensor(positions, dtype=torch.int64, device=dev)
        kv_max = torch.tensor([start + n - 1], dtype=torch.int64, device=dev)
        order_in = torch.zeros((n, budget), dtype=torch.int64, device=dev)
        for r in range(n):
            if g_row[r] <= budget:
                order_in[r] = torch.arange(budget, dtype=torch.int64, device=dev)
            else:
                order_in[r] = torch.randperm(g_row[r], generator=gen, device=dev)[:budget]
        bad = torch.zeros(1, dtype=torch.int32, device=dev)

        got = qsa_post_static_cuda(
            q, gate, order_in, meta, pos_long, kv_max,
            bk, bv, bvs, bvg, ws[0], ws[1], ws[2], bad, k_scale=k_scale,
        )
        assert got is not None
        assert int(bad.item()) == 0

        # 参照計算（qsa_resident.post_static と同一の式）
        k_dec = bf(e4m3_decode_unchecked(k_code) * k_scale).float()
        v_dec = nvfp4_decode_trusted(v_code, v_block, vg).float()
        ref_rows = []
        for r in range(n):
            m4_r, base_r, cnt_r = m4[r], base[r], cnt[r]
            ids_r = []
            for t in range(cnt_r):
                if t < m4_r:
                    ids_r.append(int(order_in[r, t // 4].item()) * 4 + (t % 4))
                else:
                    ids_r.append(base_r + (t - m4_r))
            idx_t = torch.tensor(ids_r, dtype=torch.int64, device=dev)
            kq = k_dec[idx_t].permute(1, 0, 2)  # [kvh, cnt, d]
            vv = v_dec[idx_t].permute(1, 0, 2)
            qq = q[r].float().reshape(kvh, group, d)
            logits = torch.bmm(qq, kq.transpose(1, 2)) * (d ** -0.5)
            prob = bf(torch.softmax(logits, dim=-1))
            out_r = bf(torch.bmm(prob.float(), vv)).float().reshape(qh, d)
            ref_rows.append(bf(out_r * torch.sigmoid(gate[r].float())).reshape(qh * d))
        ref = torch.stack(ref_rows, dim=0)
        max_err = float((got.float() - ref.float()).abs().max().item())
        assert max_err <= 2e-2, f"kv_host={kv_host} start={start} max_err={max_err}"
