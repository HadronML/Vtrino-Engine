"""E-H19: QSA の attention の Triton sparse kernel（GPU host で流す。CUDA が無ければ skip）。

- 乱数の入力で、参照の式（行ごと: K=BF16(E4M3×scale)、logits FP32、prob=BF16(softmax)、out=BF16(prob·V)）と近い。
- 常駐 QSA の経路で、flag on の prefill（9 行以上）の出力が flag off と近く、状態は同じ。
"""
from __future__ import annotations

import pytest
import torch

from vtrino_engine.backends.reference.ops import e4m3_decode_unchecked, e4m3_encode
from vtrino_engine.backends.torch_device.qsa_resident import nvfp4_decode_trusted, nvfp4_encode_trusted

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA が無い（GPU host で流す）")
BF = torch.bfloat16


@needs_cuda
def test_sparse_kernel_matches_the_reference_formula() -> None:
    from vtrino_engine.backends.torch_device.qsa_sparse_triton import qsa_sparse_attention

    g = torch.Generator(device="cuda").manual_seed(0)
    dev = torch.device("cuda")
    n_kv, hk, hq, d, rows = 3000, 2, 24, 256, 40
    k_f = torch.randn(n_kv, hk, d, device=dev, generator=g) * 3
    scale = float(k_f.abs().max()) / 448
    k_code = e4m3_encode(k_f / scale)
    v_f = torch.randn(n_kv, hk, d, device=dev, generator=g)
    amax = v_f.abs().amax(dim=-1, keepdim=True)
    v_glob = (amax / (6 * 448)).float()
    v_data, v_block = nvfp4_encode_trusted(v_f, v_glob)
    q = torch.randn(rows, hq, d, device=dev, generator=g).to(BF)
    counts = torch.randint(1, 2052, (rows,), device=dev, generator=g)
    ids = torch.cat([torch.randperm(n_kv, device=dev, generator=g)[: int(c)] for c in counts])
    got = qsa_sparse_attention(q, ids, counts, k_code, scale, v_data, v_block, v_glob, kv_heads=hk)
    k_all = (e4m3_decode_unchecked(k_code) * scale).to(BF)
    v_all = nvfp4_decode_trusted(v_data, v_block, v_glob)
    ref = torch.empty_like(q)
    o = 0
    for r in range(rows):
        c = int(counts[r])
        sel = ids[o:o + c]
        o += c
        kq = k_all[sel].permute(1, 0, 2).float()
        vv = v_all[sel].permute(1, 0, 2).float()
        qq = q[r].float().reshape(hk, hq // hk, d)
        logits = torch.bmm(qq, kq.transpose(1, 2)) * d ** -0.5
        prob = torch.softmax(logits, dim=-1).to(BF)
        ref[r] = torch.bmm(prob.float(), vv).to(BF).reshape(hq, d)
    diff = (got.float() - ref.float()).abs()
    assert float(diff.max()) <= 0.02 * float(ref.float().abs().max())
    assert float(diff.mean()) <= 1e-3


@needs_cuda
def test_resident_qsa_with_the_triton_attention_is_close_and_keeps_the_state() -> None:
    import dataclasses

    from tests.test_qsa_resident import LAYER, assert_same, drive, qsa_snapshot, qsa_weights
    from vtrino_engine.backends.base import Geometry
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend

    cfg = dataclasses.replace(Geometry(), hidden=256, block_budget=512)
    w = qsa_weights(cfg, LAYER, seed=51, device="cuda:0")

    def backend(triton: bool) -> TorchDeviceBackend:
        return TorchDeviceBackend("cuda:0", gdn_kernel="reference", hc_kernel="torch", cuda_graphs=False, fused_routed=False,
                                  qsa_resident=True, qsa_triton_attention=triton)

    old, new = backend(False), backend(True)
    chunks = (1100, 1100, 1, 4)
    so, sn = old.new_state(cfg, "o"), new.new_state(cfg, "n")
    got_old = drive(old, so, chunks, cfg, w, seed=52)
    got_new = drive(new, sn, chunks, cfg, w, seed=52)
    assert new._qsa is not None and new._qsa.stats.get("triton_attention", 0) >= 2
    for a, b in zip(got_old, got_new, strict=True):
        attn_old, attn_new = a[-1], b[-1]
        diff = (attn_old.float() - attn_new.float()).abs()
        assert float(diff.max()) <= 0.02 * float(attn_old.float().abs().max()) + 1e-3
    assert_same(qsa_snapshot(old, so), qsa_snapshot(new, sn), "state")


@needs_cuda
@pytest.mark.parametrize("contig_limit", [16384, 512])
def test_resident_qsa_kv_host_triton_attention_matches_reference(monkeypatch: pytest.MonkeyPatch, contig_limit: int) -> None:
    """E-H29: kv_host=True でも Triton sparse attention（連続 DMA 経路と unique gather 経路）が参照と一致する。"""
    import dataclasses

    from tests.test_qsa_resident import LAYER, assert_same, drive, qsa_snapshot, qsa_weights
    from vtrino_engine.backends.base import Geometry
    from vtrino_engine.backends.torch_device import qsa_resident as qr
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend

    monkeypatch.setattr(qr, "KV_HOST_TRITON_CONTIG_ROWS", contig_limit)
    cfg = dataclasses.replace(Geometry(), hidden=256, block_budget=512)
    w = qsa_weights(cfg, LAYER, seed=61, device="cuda:0")

    def backend(triton: bool) -> TorchDeviceBackend:
        return TorchDeviceBackend("cuda:0", gdn_kernel="reference", hc_kernel="torch", cuda_graphs=False, fused_routed=False,
                                  qsa_resident=True, kv_host=True, qsa_triton_attention=triton)

    old, new = backend(False), backend(True)
    chunks = (1100, 1100, 1, 4)
    so, sn = old.new_state(cfg, "o"), new.new_state(cfg, "n")
    got_old = drive(old, so, chunks, cfg, w, seed=62)
    got_new = drive(new, sn, chunks, cfg, w, seed=62)
    assert new._qsa is not None and new._qsa.stats.get("triton_attention", 0) >= 2
    for a, b in zip(got_old, got_new, strict=True):
        attn_old, attn_new = a[-1], b[-1]
        diff = (attn_old.float() - attn_new.float()).abs()
        assert float(diff.max()) <= 0.02 * float(attn_old.float().abs().max()) + 1e-3
    assert_same(qsa_snapshot(old, so), qsa_snapshot(new, sn), "state")
