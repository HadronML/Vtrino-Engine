"""E-H39: Decode 40+ tok/s 最適化（FP8 r2 GEMV・device_plan_v2・drafter_gqa_attn・ple_core_capture・DynamicResident O(1)）の整合テスト。"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from vtrino_engine.backends.base import Geometry
from vtrino_engine.backends.reference.ops import BF, ReferenceBackend
from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
from vtrino_engine.backends.torch_device.device_plan import device_plan, gpu_only, tier_rows
from vtrino_engine.backends.torch_device.device_routing import DeviceLRU
from vtrino_engine.backends.torch_device.fp8_linear import check_fp8_exact_bf16, linear_cuda
from vtrino_engine.backends.torch_device.fused_routed_int8 import (
    device_plan_cuda,
    drafter_gqa_attn_cuda,
    fp8_linear_dp4a_cuda,
)
from vtrino_engine.routed.dynamic import DynamicResident


def test_dynamic_resident_flat_arrays_and_device_lru_push() -> None:
    """E-H39c: DynamicResident の O(1) フラット配列（_flat_res/_flat_slot/_flat_stamp）が _lru と常に一致することを検証する。"""
    layers, experts, cap = 4, 16, 10
    res = DynamicResident(capacity=cap, layers=layers, experts=experts, reserve_slots=4, expert_bytes=64)

    def check_invariants() -> None:
        order = list(res._lru.items())
        assert int(res._flat_res.sum()) == len(order)
        for idx, ((ly, ex), sl) in enumerate(order):
            k = ly * experts + ex
            assert bool(res._flat_res[k])
            assert int(res._flat_slot[k]) == sl
            if idx > 0:
                prev_k = order[idx - 1][0][0] * experts + order[idx - 1][0][1]
                assert int(res._flat_stamp[prev_k]) < int(res._flat_stamp[k])
        lru = DeviceLRU(torch.device("cpu"), layers=layers, experts=experts)
        lru.push(res)
        got_order, touches = lru.order()
        assert touches == 0
        assert got_order == [k for k, _ in order]
        for (ly, ex), sl in res.reserved_items():
            assert int(lru.slot[ly * experts + ex]) == sl

    # 1. 初回ロードと追い出し
    for i in range(14):
        res.admit_many([(i % layers, i % experts)])
    check_invariants()

    # 2. touch / use_cached_many による順序更新
    first_key = next(iter(res._lru))
    res.touch([first_key])
    check_invariants()
    same_layer = [ex for (ly, ex) in list(res._lru.keys()) if ly == first_key[0]]
    if same_layer:
        res.use_cached_many(first_key[0], list(reversed(same_layer)) + [999])
        check_invariants()

    # 3. 予備枠（reserve）の確保と昇格（install_reserved）
    res.begin_reserve(4)
    new_key = (3, 15)
    assert not res.contains(new_key)
    res.reserve_keys([new_key])
    check_invariants()
    res.install_reserved(new_key, at_head=False)
    res.end_reserve()
    check_invariants()

    # 4. _reorder（device LRU からの反映）
    cur = list(res._lru.keys())
    rev = list(reversed(cur))
    res._reorder(rev)
    check_invariants()


def test_ple_core_capture_matches_chained_ple_core_cpu() -> None:
    """E-H39a: ple_core_capture が 1 token ずつの ple_core 連鎖と完全一致することを検証する（CPU）。"""
    torch.manual_seed(39)
    cfg = Geometry.toy()
    be = TorchDeviceBackend("cpu", cuda_graphs=False)
    ref = ReferenceBackend()
    n = 4
    heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram
    span = (cfg.ple_conv - 1) * cfg.ngram_size
    p = "layers.0.ple."
    weights: dict[str, torch.Tensor] = {
        p + "table.global": torch.tensor(0.25, dtype=torch.float32),
        p + "key_proj": (torch.randn(cfg.streams * cfg.hidden, cfg.ple_dim) * 0.1).to(BF),
        p + "value_proj": (torch.randn(cfg.hidden, cfg.ple_dim) * 0.1).to(BF),
        p + "norm_key": torch.ones(cfg.streams * cfg.hidden, dtype=BF),
        p + "norm_query": torch.ones(cfg.streams * cfg.hidden, dtype=BF),
        p + "norm_conv": torch.ones(cfg.streams * cfg.hidden, dtype=BF),
        p + "conv1d.weight": (torch.randn(cfg.streams * cfg.hidden, cfg.ple_conv) * 0.1).to(BF),
    }
    h = (torch.randn(n, cfg.streams * cfg.hidden) * 0.5).to(BF)
    # table_rows: E4M3 uint8（NaN 避け）
    rows_all = (torch.randint(0, 0x5F, (n * heads, cfg.ple_dim // heads), dtype=torch.uint8))
    ctx0 = (torch.randn(span, cfg.streams * cfg.hidden) * 0.2).to(BF)

    # 参照: 1 token ずつ ple_core を回す
    c = ctx0
    ref_outs: list[torch.Tensor] = []
    ref_ctxs: list[torch.Tensor] = []
    for j in range(n):
        oj, c = ref.ple_core(h[j:j + 1], rows_all[j * heads:(j + 1) * heads], c, weights, 0, cfg)
        ref_outs.append(oj)
        ref_ctxs.append(c)
    ref_h = torch.cat(ref_outs, dim=0)

    got_h, got_ctxs = be.ple_core_capture(h, rows_all, ctx0, weights, 0, cfg)
    assert torch.equal(got_h, ref_h)
    assert len(got_ctxs) == n
    for j in range(n):
        assert torch.equal(got_ctxs[j], ref_ctxs[j])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("m", [3, 4])
@pytest.mark.parametrize("out_f32", [False, True])
def test_fp8_gemv_w16_r2_cuda_parity(m: int, out_f32: bool) -> None:
    """E-H39d: k_fp8_gemv_w16_r2（M=3/4, N>=512）が FP32 参照と BF16 誤差範囲で一致することを検証する。"""
    torch.manual_seed(390 + m)
    dev = torch.device("cuda:0")
    n, k = 1024, 512
    x = (torch.randn(m, k, device=dev) * 0.3).to(BF)
    codes = torch.randint(0, 0x5F, (n, k), dtype=torch.uint8, device=dev)
    exps = torch.randint(-8, -2, (n // 128, k // 128), device=dev)
    scale = (2.0 ** exps.float()).to(BF).contiguous()
    w = check_fp8_exact_bf16(codes, scale, "test.w")
    ref_f32 = torch.nn.functional.linear(x.float(), w.dense())
    ref = ref_f32 if out_f32 else ref_f32.to(BF)

    got = fp8_linear_dp4a_cuda(x, codes, scale, out_f32=out_f32)
    assert got is not None
    diff = (got.float() - ref.float()).abs()
    rel = diff.norm() / ref.float().norm().clamp_min(1e-6)
    assert rel.item() < 1e-3, f"m={m} out_f32={out_f32} rel={rel.item()}"

    # linear_cuda 経由でも一致確認
    got2 = linear_cuda(x, w, prec=0, out_f32=out_f32)
    assert torch.equal(got, got2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("n", [1, 4, 8])
def test_device_plan_v2_cuda_bit_exact(n: int) -> None:
    """E-H39a: k_device_plan_v2（row_table + gpu_only=True）が tier_rows + device_plan + gpu_only と bit 完全一致することを検証する。"""
    torch.manual_seed(391 + n)
    dev = torch.device("cuda:0")
    ids = torch.randint(0, 512, (n, 10), dtype=torch.int64, device=dev)
    # 重複 lane を意図的に混入
    ids[0, 3] = ids[0, 0]
    ids[0, 7] = ids[0, 0]
    weights = torch.softmax(torch.randn(n, 10, device=dev), dim=-1).float()
    slots = torch.full((512,), -1, dtype=torch.int64, device=dev)
    # 一部を常駐、一部を非常駐に
    present_ids = torch.unique(ids)
    for idx_i, e in enumerate(present_ids.tolist()):
        slots[e] = idx_i * 3
    row_table = torch.full((2048,), -1, dtype=torch.int64, device=dev)
    # 偶数番目だけ GPU 段、奇数番目は RAM 段 (-1)
    for idx_i in range(len(present_ids)):
        if idx_i % 2 == 0:
            row_table[idx_i * 3] = 10 + idx_i

    rows = tier_rows(slots, row_table)
    ref_plan = device_plan(ids, weights, rows)
    ref_idx = gpu_only(ref_plan, rows)

    got = device_plan_cuda(ids, weights, slots, row_table=row_table, gpu_only=True)
    assert got is not None
    blk_row, blk_tok, blk_pair, slot_index, pair_tok, pair_row, folded, n_blocks, experts = got
    assert torch.equal(blk_row, ref_idx.blk_row)
    assert torch.equal(blk_tok, ref_idx.blk_tok)
    assert torch.equal(blk_pair, ref_idx.blk_pair)
    assert torch.equal(slot_index, ref_idx.slot_index)
    assert torch.equal(pair_tok, ref_idx.pair_tok)
    assert torch.equal(pair_row, ref_idx.pair_row)
    assert torch.equal(folded, ref_plan.weights)
    assert torch.equal(n_blocks, ref_plan.n_blocks)
    assert torch.equal(experts, ref_plan.experts)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(("lo", "n_rows", "n"), [(0, 0, 4), (0, 37, 4), (1900, 300, 4), (500, 2047, 8)])
def test_drafter_gqa_attn_cuda_parity(lo: int, n_rows: int, n: int) -> None:
    """E-H39e: k_drafter_gqa_attn がリングバッファ折返しを含め FP32 einsum 参照と高精度一致することを検証する。"""
    torch.manual_seed(392 + lo + n_rows + n)
    dev = torch.device("cuda:0")
    window, heads, kv_heads, d = 2048, 16, 4, 128
    q = torch.randn(n, heads, d, dtype=torch.float32, device=dev) * 0.5
    k_ring = torch.randn(window, kv_heads, d, dtype=torch.float32, device=dev) * 0.5
    v_ring = torch.randn(window, kv_heads, d, dtype=torch.float32, device=dev) * 0.5
    k_blk = torch.randn(n, kv_heads, d, dtype=torch.float32, device=dev) * 0.5
    v_blk = torch.randn(n, kv_heads, d, dtype=torch.float32, device=dev) * 0.5
    lo_t = torch.tensor([lo], dtype=torch.int64, device=dev)
    n_rows_t = torch.tensor([n_rows], dtype=torch.int64, device=dev)
    scale = d ** -0.5

    got = drafter_gqa_attn_cuda(q, k_ring, v_ring, k_blk, v_blk, lo_t, n_rows_t, scale=scale)
    assert got is not None

    # 参照: ctx_mask を用いた FP32 GQA einsum
    slot_idx = torch.arange(window, dtype=torch.long, device=dev)
    ctx_mask = ((slot_idx - lo_t) % window) < n_rows_t
    k = torch.cat([k_ring, k_blk], dim=0)
    v = torch.cat([v_ring, v_blk], dim=0)
    rep = heads // kv_heads
    q_gqa = q.reshape(n, kv_heads, rep, d)
    scores = torch.einsum("qgrd,kgd->grqk", q_gqa, k) / math.sqrt(d)
    mask = torch.cat([ctx_mask, torch.ones(n, dtype=torch.bool, device=dev)], dim=0)
    scores = scores.masked_fill(~mask[None, None, None, :], float("-inf"))
    ref = torch.einsum("grqk,kgd->qgrd", torch.softmax(scores, dim=-1), v).reshape(n, heads, d)

    max_err = (got - ref).abs().max().item()
    assert max_err < 1e-4, f"lo={lo} n_rows={n_rows} n={n} max_err={max_err}"
    assert np.isfinite(max_err)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_observe_mass_e512_and_fp8_r2_k320_cuda() -> None:
    """E-H39f: observe_mass_e512_cuda（同点タイブレーク含む）と K=320 の FP8 r2 GEMV の一致検証。"""
    from vtrino_engine.backends.torch_device.fused_routed_int8 import observe_mass_e512_cuda

    torch.manual_seed(393)
    dev = torch.device("cuda:0")
    logits = (torch.randn(4, 512, device=dev) * 2.0).to(BF)
    # 意図的に同点トップを複数作る
    logits[0, 10] = logits[0, 200] = logits[0, 450] = torch.tensor(5.0, dtype=BF, device=dev)
    got = observe_mass_e512_cuda(logits)
    assert got is not None
    a = logits.double()
    top = torch.argsort(-a, dim=-1, stable=True)[:, :10]
    ref = torch.zeros_like(a).scatter(1, top, torch.softmax(a.gather(1, top), dim=-1))
    assert (got - ref).abs().max().item() < 1e-12

    # K=320（128 の倍数でない hc_mix up 寸法）での w16_r2 検証
    n, k = 1024, 320
    x = (torch.randn(4, k, device=dev) * 0.3).to(BF)
    codes = torch.randint(0, 0x5F, (n, k), dtype=torch.uint8, device=dev)
    exps = torch.randint(-8, -2, (n // 128, -(-k // 128)), device=dev)
    scale = (2.0 ** exps.float()).to(BF).contiguous()
    w = check_fp8_exact_bf16(codes, scale, "test.k320")
    ref_f32 = torch.nn.functional.linear(x.float(), w.dense())
    got_f32 = fp8_linear_dp4a_cuda(x, codes, scale, out_f32=True)
    assert got_f32 is not None
    rel = (got_f32 - ref_f32).norm() / ref_f32.norm().clamp_min(1e-6)
    assert rel.item() < 1e-4


def test_commit_host_block_exact() -> None:
    """E-H41c: `DynamicResident.commit_host_block` が逐次 `use_cached`＋`install_reserved` と bit 一致することを検証する。"""
    from vtrino_engine.routed.dynamic import DynamicResident

    layers, experts = 4, 16
    res_ref = DynamicResident(capacity=12, layers=layers, experts=experts, reserve_slots=8)
    res_fast = DynamicResident(capacity=12, layers=layers, experts=experts, reserve_slots=8)
    init = [(lay, e) for lay in range(layers) for e in range(3)]
    res_ref.fill(init)
    res_fast.fill(init)
    res_ref.begin_reserve(8)
    res_fast.begin_reserve(8)
    loads_keys = [(0, 5), (1, 7), (2, 9), (3, 11)]
    res_ref.reserve_keys(loads_keys)
    res_fast.reserve_keys(loads_keys)

    size, accepted = 4, 2
    used_list = [[[0, 1, -1] for _ in range(size)] for _ in range(layers)]
    used_list[1][0] = [2, 0, -1]
    used_list[2][1] = [1, 2, 0]
    loads_list = [[[-1, -1] for _ in range(size)] for _ in range(layers)]
    loads_list[0][0] = [5, -1]
    loads_list[1][1] = [7, -1]
    loads_list[2][2] = [9, -1]
    loads_list[3][3] = [11, -1]
    has_load = [[any(e >= 0 for e in loads_list[lay][j]) for j in range(size)] for lay in range(layers)]

    inst_ref = 0
    for j in range(size):
        for lay in range(layers):
            if j < accepted:
                for e in used_list[lay][j]:
                    if e >= 0:
                        res_ref.use_cached((lay, e))
            for e in loads_list[lay][j]:
                if e >= 0 and not res_ref.contains((lay, e)):
                    res_ref.install_reserved((lay, e), at_head=(j >= accepted))
                    inst_ref += 1
    res_ref.end_reserve()

    inst_fast = res_fast.commit_host_block(used_list, loads_list, has_load, size, accepted)
    res_fast.end_reserve()

    assert inst_fast == inst_ref == 4
    assert res_fast.order() == res_ref.order()
    assert res_fast.hits == res_ref.hits
    assert np.array_equal(res_fast._flat_res, res_ref._flat_res)
    assert np.array_equal(res_fast._flat_slot, res_ref._flat_slot)
    assert np.array_equal(res_fast._flat_stamp, res_ref._flat_stamp)
