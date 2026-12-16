"""E-H35: 複数層先読み（L+1/L+2 拡張 hint）・GDN 融合カーネル・shared_expert FP8 gate_up+SiLU・層別閾値 CUDA 検査。"""

from __future__ import annotations

import pytest
import torch

from tests.conftest import ensure_native_moe_lib
from vtrino_engine.backends.cpu.native import NativeMoE
from vtrino_engine.backends.reference.ops import BF, bf
from vtrino_engine.backends.torch_device.ram_handshake import RamHandshake
from vtrino_engine.routed.dynamic_types import LAYER_THRESHOLDS_14, DynamicPolicy


def test_ram_handshake_multi_layer_hint_encoding() -> None:
    """E-H35a: `_select_hint_ids` が L+1（素の ID）と L+2（`(layer<<9)|e`）を 1 回の hint へ正しくパックする。"""
    # NativeMoE の共有ライブラリがロードでき、ABI が整合することも確認する
    ensure_native_moe_lib()
    moe = NativeMoE.shared()
    assert int(moe.lib.vt_abi_version()) >= 9

    hs = object.__new__(RamHandshake)
    hs.layers = 48
    hs.loads_enabled = True
    hs.prefetch_rule = True
    hs.prefetch_top_k = 2
    hs.prefetch_max_rows = 0
    hs.prefetch_scale = 1.0
    hs.prefetch_per_row = 2

    res1 = torch.zeros(512, dtype=torch.bool)
    res1[0] = True  # ID 0 は常駐（除外される）
    logits1 = torch.zeros((2, 512), dtype=torch.bfloat16)
    logits1[:, 0] = 5.0
    logits1[:, 17] = 4.0  # 非駐在・高確率 → 選ばれる

    res2 = torch.zeros(512, dtype=torch.bool)
    logits2 = torch.zeros((2, 512), dtype=torch.bfloat16)
    logits2[:, 29] = 5.0  # 非駐在・高確率 → (2<<9)|29 = 1053 にパックされる

    ids1 = hs._select_hint_ids(1, logits1, None, resident=res1, threshold=0.015, cap=2, encode_layer=False)
    ids2 = hs._select_hint_ids(2, logits2, None, resident=res2, threshold=0.015, cap=2, encode_layer=True)
    kept1 = [int(v) for v in ids1.tolist() if v >= 0]
    kept2 = [int(v) for v in ids2.tolist() if v >= 0]
    assert kept1 == [17, 17]
    assert kept2 == [(2 << 9) | 29, (2 << 9) | 29]


def test_c_worker_multi_layer_prefetch_reads_l1_and_l2(tmp_path) -> None:
    """E-H35a: C worker の `hs_prefetch` / `hs_drain_hint` が L+1 と L+2 の拡張 hint を両方先読みする。"""
    import time

    import numpy as np

    from tests.test_cpu_native import _case, _pack
    from tests.test_eh21_ram_handshake import _FileSource
    from vtrino_engine.backends.cpu import native

    ensure_native_moe_lib()
    moe = NativeMoE.shared()
    hidden, inter, experts, n = 64, 32, 16, 2
    x, route, bank = _case(83, n, hidden, inter, experts)
    buf, offsets, _ = _pack(bank)
    layout = native.ExpertLayout.from_offsets(offsets, hidden=hidden, inter=inter)
    bufs = [np.ascontiguousarray(buf[e]) for e in range(experts)]
    src = _FileSource(tmp_path / "experts_eh35.bin", bufs, 4)
    ids = route.ids.numpy().copy()
    hs = RamHandshake(torch.device("cpu"), layers=4, layout=layout, max_rows=8, moe=moe, source=src, pool_size=128,
                      expert_bytes=src.size)
    hs.prefetch_rule = True
    try:
        zero, nogpu = np.zeros(512, np.uint64), np.zeros(512, np.uint8)
        for layer in range(4):
            hs.set_layer_addresses(layer, zero)
            hs.set_layer_gpu(layer, nogpu)
        hs.begin_block()
        pairs = torch.zeros((n * 10, hidden), dtype=torch.bfloat16)
        hs.publish(0, torch.from_numpy(ids).to(torch.int64), x)
        hs.collect(pairs)
        base = int(hs.loaded_n[0])
        logits1 = torch.full((n, 512), -30.0)
        logits1[:, [5, 9]] = torch.tensor([6.0, 5.0])
        logits2 = torch.full((n, 512), -30.0)
        logits2[:, [12, 14]] = torch.tensor([6.0, 5.0])
        res = torch.zeros(512, dtype=torch.bool)
        hs.hint_next(1, logits1, resident=res, threshold=0.01, cap=2, extra=[(2, logits2, res, 0.01)])
        for _ in range(300):
            if int(hs.loaded_n[0]) >= base + 4:
                break
            time.sleep(0.01)
        time.sleep(0.05)
        got = {(int(hs.loaded[3 * i]), int(hs.loaded[3 * i + 1])) for i in range(base, int(hs.loaded_n[0]))}
        assert got == {(1, 5), (1, 9), (2, 12), (2, 14)}
    finally:
        hs.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_eh35_gdn_and_fp8_gate_up_silu_and_layer_thr() -> None:
    """CUDA 上で E-H35b GDN 融合 3 カーネル・E-H35c FP8 gate_up+SiLU・E-H34 層別閾値融合 routing の精度を検証する。"""
    from vtrino_engine.backends.torch_device.device_routing import device_block_route
    from vtrino_engine.backends.torch_device.fp8_linear import linear_cuda, prepare_fp8_weights
    from vtrino_engine.backends.torch_device.fused_routed_int8 import (
        bf16_gemv_cuda,
        device_block_route_fused_cuda,
        fp8_gate_up_silu_cuda,
        gdn_conv1d_silu_capture_cuda,
        gdn_gate_beta_cuda,
        gdn_norm_gate_cuda,
        hs_hint_select_cuda,
        silu_mul_bf16_cuda,
    )

    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(350)

    # 1. GDN conv1d + SiLU + capture
    c, w = 512, 4
    for n in (1, 4):
        for w_dtype in (BF, torch.float32):
            conv_ctx = torch.randn((c, w - 1), generator=gen, device=dev, dtype=BF)
            proj = torch.randn((n, c), generator=gen, device=dev, dtype=BF)
            conv_w = torch.randn((c, w), generator=gen, device=dev, dtype=w_dtype) * 0.2
            hist = torch.cat((conv_ctx.float().T, proj.float()), dim=0)
            raw = sum(hist[j:j + n] * conv_w.float()[:, j] for j in range(w))
            ref_conv = bf(torch.nn.functional.silu(raw))
            ref_ctx_all = torch.stack([bf(hist[j + 1:j + w].T) for j in range(n)], dim=0)
            got = gdn_conv1d_silu_capture_cuda(conv_ctx, proj, conv_w, capture_all=True)
            assert got is not None
            got_conv, got_ctx = got
            assert float((got_conv.float() - ref_conv.float()).abs().max().item()) <= 1e-2
            assert torch.equal(got_ctx, ref_ctx_all)
            got_single = gdn_conv1d_silu_capture_cuda(conv_ctx, proj, conv_w, capture_all=False)
            assert got_single is not None and torch.equal(got_single[1], ref_ctx_all[-1])

    # 2. GDN gate_beta (including softplus threshold x > 20)
    vh = 32
    for n in (1, 4):
        a_proj = torch.randn((n, vh), generator=gen, device=dev, dtype=BF) * 15.0
        b_proj = torch.randn((n, vh), generator=gen, device=dev, dtype=BF) * 3.0
        a_log = torch.randn((vh,), generator=gen, device=dev, dtype=torch.float32) * 0.5
        dt_bias = torch.randn((vh,), generator=gen, device=dev, dtype=BF) * 5.0
        ref_g = (-torch.exp(a_log.float()) * torch.nn.functional.softplus(a_proj.float() + dt_bias.float())).reshape(1, n, vh)
        ref_beta = torch.sigmoid(b_proj.float()).reshape(1, n, vh)
        gb = gdn_gate_beta_cuda(a_proj, b_proj, a_log, dt_bias)
        assert gb is not None
        assert float((gb[0] - ref_g).abs().max().item()) < 2e-4
        assert float((gb[1] - ref_beta).abs().max().item()) < 1e-6

    # 3. GDN norm_gate
    vd = 128
    for n in (1, 4):
        u = torch.randn((n, vh, vd), generator=gen, device=dev, dtype=BF)
        z = torch.randn((n, vh, vd), generator=gen, device=dev, dtype=BF)
        nw = torch.randn((vd,), generator=gen, device=dev, dtype=torch.float32)
        uf = u.float()
        ref_y = bf(uf * torch.rsqrt(uf.square().mean(dim=-1, keepdim=True) + 1e-6) * nw * torch.sigmoid(z.float())).reshape(n, vh * vd)
        got_y = gdn_norm_gate_cuda(u, z, nw, 1e-6)
        assert got_y is not None
        assert float((got_y.float() - ref_y.float()).abs().max().item()) <= 0.05

    # 4. FP8 shared_expert fused gate_up + SiLU*mul
    n_out, k_in = 640, 2560
    def _rand_fp8() -> tuple[torch.Tensor, torch.Tensor]:
        exps = torch.randint(-10, -5, (-(-n_out // 128), k_in // 128), generator=gen, device=dev)
        sc = (2.0 ** exps.float()).to(BF).contiguous()
        cd = (torch.randint(0, 110, (n_out, k_in), generator=gen, device=dev, dtype=torch.uint8)
              | (torch.randint(0, 2, (n_out, k_in), generator=gen, device=dev, dtype=torch.uint8) << 7)).contiguous()
        return cd, sc

    gc, gs = _rand_fp8()
    uc, us = _rand_fp8()
    prepped = prepare_fp8_weights({"g": gc, "g.scale": gs, "u": uc, "u.scale": us}, device=dev)
    for m in (1, 3, 4, 8):
        x = torch.randn((m, k_in), generator=gen, device=dev, dtype=BF)
        ref_mixed = silu_mul_bf16_cuda(linear_cuda(x, prepped["g"], prec=1), linear_cuda(x, prepped["u"], prec=1))
        assert ref_mixed is not None
        got_mixed = fp8_gate_up_silu_cuda(x, gc, gs, uc, us)
        assert got_mixed is not None
        assert float((got_mixed.float() - ref_mixed.float()).abs().max().item()) <= 1e-2

    # 5. E-H34 CUDA fused k_device_block_route with layer_thr
    policy = DynamicPolicy(layer_thresholds=LAYER_THRESHOLDS_14)
    layer_thr_dev = torch.tensor(LAYER_THRESHOLDS_14, dtype=torch.float32, device=dev)
    raw = torch.zeros((4, 512), dtype=BF, device=dev)
    raw[:, 0:9] = 4.0
    raw[:, 100] = 2.5
    resident_all = torch.zeros((48, 512), dtype=torch.bool, device=dev)
    resident_all[:, :100] = True
    slots_all = torch.full((48, 512), -1, dtype=torch.int64, device=dev)
    for layer in (0, 3, 15):
        used_io = torch.zeros((4,), dtype=torch.int64, device=dev)
        errors = torch.zeros((), dtype=torch.int64, device=dev)
        layer_t = torch.tensor([layer], dtype=torch.int64, device=dev)
        ref = device_block_route(raw, resident_row=resident_all[layer], used=used_io.clone(), policy=policy,
                                 semantics="union", count_forced_in_used=True, threshold=layer_thr_dev[layer:layer + 1])
        fields = {
            "ids": torch.zeros((48, 4, 10), dtype=torch.int64, device=dev),
            "weights": torch.zeros((48, 4, 10), dtype=torch.float32, device=dev),
            "token_loads": torch.zeros((48, 4, 3), dtype=torch.int64, device=dev),
            "used_ids": torch.zeros((48, 4, 10), dtype=torch.int64, device=dev),
            "used_out": torch.zeros((48, 4), dtype=torch.int64, device=dev),
            "loads": torch.zeros((48, 512), dtype=torch.bool, device=dev),
            "n_loads": torch.zeros((48,), dtype=torch.int64, device=dev),
            "added": torch.zeros((48, 4), dtype=torch.int64, device=dev),
            "forced": torch.zeros((48, 4), dtype=torch.bool, device=dev),
            "hits": torch.zeros((48, 4), dtype=torch.int64, device=dev),
            "misses": torch.zeros((48, 4), dtype=torch.int64, device=dev),
            "refilled": torch.zeros((48, 4), dtype=torch.int64, device=dev),
            "dropped": torch.zeros((48, 4), dtype=torch.float32, device=dev),
            "retention": torch.zeros((48, 4), dtype=torch.float64, device=dev),
            "lanes": torch.zeros((48, 4, 10), dtype=torch.int64, device=dev),
            "lane_probs": torch.zeros((48, 4, 10), dtype=torch.float32, device=dev),
            "keep": torch.zeros((48, 4, 10), dtype=torch.bool, device=dev),
        }
        record = torch.zeros((48, 512 + 24), dtype=torch.int64, device=dev)
        ok = device_block_route_fused_cuda(
            raw, resident_all, used_io, slots_all, None, layer_t, errors, fields, record,
            lmax=3, thr=0.015, token_cap=96, layer_cap=2,
            semantics_union=True, count_forced_in_used=True, standin_rank=0, layer_thr=layer_thr_dev,
        )
        assert ok
        assert torch.equal(fields["loads"][layer], ref.loads)
        assert torch.equal(fields["ids"][layer], ref.ids)
        if layer == 0:
            assert int(fields["n_loads"][layer].item()) == 0
        else:
            assert int(fields["n_loads"][layer].item()) == 1

    # 6. E-H35e BF16 GEMV (small-N split-K & w16_u4, BF16 & F32 output)
    for n_out, k_in in ((1, 2560), (48, 2560), (320, 2560), (512, 2560)):
        w = torch.randn((n_out, k_in), generator=gen, device=dev, dtype=BF) * 0.2
        for m in (1, 3, 4, 8):
            x = torch.randn((m, k_in), generator=gen, device=dev, dtype=BF)
            ref_f32 = torch.nn.functional.linear(x.float(), w.float())
            got_f32 = bf16_gemv_cuda(x, w, out_f32=True)
            assert got_f32 is not None and got_f32.dtype == torch.float32
            assert float((got_f32 - ref_f32).abs().max().item()) < 2e-4
            got_bf = bf16_gemv_cuda(x, w, out_f32=False)
            assert got_bf is not None and got_bf.dtype == BF
            assert float((got_bf.float() - bf(ref_f32).float()).abs().max().item()) <= 1e-2

    # 7. E-H35g 融合 hint 候補抽出 (L+1 / L+2) が `_select_hint_ids` と完全一致すること
    hs = object.__new__(RamHandshake)
    hs.layers, hs.loads_enabled, hs.prefetch_rule = 48, True, True
    hs.prefetch_top_k, hs.prefetch_max_rows, hs.prefetch_scale, hs.prefetch_per_row = 2, 0, 1.0, 2
    for rows in (1, 4, 8):
        lg1 = torch.randn((rows, 512), generator=gen, device=dev, dtype=BF) * 3.0
        lg2 = torch.randn((rows, 512), generator=gen, device=dev, dtype=BF) * 3.0
        r1 = torch.rand((512,), generator=gen, device=dev) < 0.2
        r2 = torch.rand((512,), generator=gen, device=dev) < 0.2
        hint_buf = torch.zeros((131,), dtype=torch.int32, device=dev)
        seq_dev = torch.zeros((1,), dtype=torch.int32, device=dev)
        ref1 = hs._select_hint_ids(5, lg1, None, resident=r1, threshold=0.015, cap=2, encode_layer=False)
        ref2 = hs._select_hint_ids(6, lg2, None, resident=r2, threshold=0.012, cap=2, encode_layer=True)
        ref_cat = torch.cat((ref1, ref2)).to(torch.int32)
        ok = hs_hint_select_cuda(
            lg1, r1, hint_buf, seq_dev, layer1=5, thr1=0.015, top_k=2, cap=2,
            logits2=lg2, res2=r2, layer2=6, thr2=0.012,
        )
        assert ok
        torch.cuda.synchronize()
        assert int(hint_buf[0].item()) == 1 and int(hint_buf[1].item()) == 5 and int(hint_buf[2].item()) == int(ref_cat.numel())
        assert torch.equal(hint_buf[3:3 + int(ref_cat.numel())], ref_cat)
