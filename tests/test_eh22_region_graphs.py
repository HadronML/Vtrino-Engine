"""E-H22: 検証 forward の区間の graph の部品。

- `OpGraphs.captured`・`drop`: 区間の wrapper が「再生だけの回か」を知る口と、焼き込んだ address が無効になった graph を捨てる口。
- `scatter_rows_uva`（CUDA）: KV の追記を device の行の番号で pinned の host へ書く。slice への copy と同じ bytes。
区間の graph を通した生成列の一致（flag on と off）は、実重みの 3060 で検査する（handshake は CUDA と 2 段 cache が要る）。
"""

from __future__ import annotations

import pytest
import torch

from vtrino_engine.backends.torch_device.op_graphs import OpGraphs, ReplayGraph


def _graphs() -> OpGraphs:
    return OpGraphs(torch.device("cpu"), None, factory=ReplayGraph)


def test_captured_turns_true_only_after_the_capture_call() -> None:
    """1 回目（eager）と 2 回目（capture）の前は False、3 回目（再生）の前は True。入れ子の再生では変わらない。"""
    graphs = _graphs()
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    key = ("region", 0)

    def inner(a: torch.Tensor) -> torch.Tensor:
        return a + 1.0

    def body(a: torch.Tensor) -> torch.Tensor:
        return graphs.run(("inner",), inner, (a,)) * 2.0  # type: ignore[no-any-return]

    seen = []
    for _ in range(4):
        seen.append(graphs.captured(key, (x,)))
        out = graphs.run(key, body, (x,))
        assert torch.equal(out, (x + 1.0) * 2.0)
    assert seen == [False, False, True, True]


def test_drop_removes_matching_graphs_and_their_warm_records() -> None:
    """捨てた key は 1 回目（eager）からやり直す。他の key は残る。"""
    graphs = _graphs()
    x = torch.ones(2, 3)
    for key in (("qsa_layer_region", 3, "a"), ("qsa_layer_region", 5, "a"), ("ffn_region", 3)):
        graphs.run(key, lambda a: a * 3.0, (x,))
        graphs.run(key, lambda a: a * 3.0, (x,))
        assert graphs.captured(key, (x,))
    dropped = graphs.drop(lambda k: isinstance(k, tuple) and k[0] == "qsa_layer_region" and k[1] == 3)
    assert dropped == 1
    assert not graphs.captured(("qsa_layer_region", 3, "a"), (x,))
    assert graphs.captured(("qsa_layer_region", 5, "a"), (x,))
    assert graphs.captured(("ffn_region", 3), (x,))
    eager_before = graphs.stats["eager"]
    graphs.run(("qsa_layer_region", 3, "a"), lambda a: a * 3.0, (x,))
    assert graphs.stats["eager"] == eager_before + 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA が無い（GPU host で流す）")
@pytest.mark.parametrize(("shape", "dtype"), [((2, 256), torch.uint8), ((2, 128), torch.uint8), ((2, 16), torch.uint8),
                                               ((2, 1), torch.float32)])
def test_cuda_scatter_rows_uva_writes_the_same_bytes_as_a_slice_copy(shape: tuple[int, ...], dtype: torch.dtype) -> None:
    """KV の 4 つの buffer の行の形で、device の番号への書込みが `dst[start:start+n].copy_(src)` と同じ bytes になる。"""
    from vtrino_engine.backends.torch_device.kv_uva import gather_rows_uva, scatter_rows_uva

    dev = torch.device("cuda:0")
    gen = torch.Generator().manual_seed(3)
    cap, n, start = 64, 4, 37
    base = torch.randint(0, 255, (cap, *shape), generator=gen).to(dtype)
    src = torch.randint(0, 255, (n, *shape), generator=gen).to(dtype).to(dev)
    want = base.clone()
    want[start:start + n] = src.cpu()
    dst = base.clone().pin_memory()
    bad = torch.zeros(1, dtype=torch.int32, device=dev)
    ids = torch.arange(start, start + n, dtype=torch.int64, device=dev)
    scatter_rows_uva(dst, ids, src, bad)
    back = gather_rows_uva(dst, ids, bad)  # 同じ stream の後の UVA の読みが、書いた行を見る
    torch.cuda.synchronize()
    assert int(bad.item()) == 0
    assert torch.equal(dst, want)
    assert torch.equal(back.cpu(), src.cpu())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA が無い（GPU host で流す）")
def test_cuda_scatter_rows_uva_marks_out_of_range_rows_and_does_not_write() -> None:
    from vtrino_engine.backends.torch_device.kv_uva import scatter_rows_uva

    dev = torch.device("cuda:0")
    base = torch.zeros(8, 2, 16, dtype=torch.uint8)
    dst = base.clone().pin_memory()
    src = torch.full((2, 2, 16), 7, dtype=torch.uint8, device=dev)
    bad = torch.zeros(1, dtype=torch.int32, device=dev)
    scatter_rows_uva(dst, torch.tensor([3, 8], dtype=torch.int64, device=dev), src, bad)
    torch.cuda.synchronize()
    assert int(bad.item()) != 0
    assert int(dst[3].min()) == 7 and int(dst.sum()) == 7 * 32  # 範囲内の行だけ書かれる


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA が無い（GPU host で流す）")
def test_cuda_scatter_rows_uva_supports_same_device_kv_and_region_plan() -> None:
    """`kv_placement=gpu`（`kv_host=False`）でも `scatter_rows_uva` と `ResidentQSA.region_plan(static=True)` が動作する。"""
    import dataclasses

    from tests.test_qsa_resident import LAYER, assert_same, drive, qsa_weights
    from vtrino_engine.backends.base import Geometry
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
    from vtrino_engine.backends.torch_device.kv_uva import scatter_rows_uva

    dev = torch.device("cuda:0")
    dst = torch.zeros(16, 2, 16, dtype=torch.uint8, device=dev)
    src = torch.full((3, 2, 16), 9, dtype=torch.uint8, device=dev)
    bad = torch.zeros(1, dtype=torch.int32, device=dev)
    ids = torch.tensor([2, 5, 11], dtype=torch.int64, device=dev)
    scatter_rows_uva(dst, ids, src, bad)
    torch.cuda.synchronize()
    assert int(bad.item()) == 0
    assert torch.equal(dst[ids], src)

    cfg = dataclasses.replace(Geometry(), hidden=256, block_budget=16)
    w = qsa_weights(cfg, LAYER, seed=53, device="cuda:0")
    old = TorchDeviceBackend("cuda:0", gdn_kernel="reference", hc_kernel="torch", cuda_graphs=False, fused_routed=False,
                             qsa_resident=True, kv_host=False)
    b = TorchDeviceBackend("cuda:0", gdn_kernel="reference", hc_kernel="torch", cuda_graphs=False, fused_routed=False,
                           qsa_resident=True, kv_host=False)
    so, st = old.new_state(cfg, "o"), b.new_state(cfg, "s")
    drive(old, so, (70,), cfg, w, seed=52)
    drive(b, st, (70,), cfg, w, seed=52)
    assert b._qsa is not None
    positions = (70, 71, 72, 73)
    x_dec = (torch.randn(4, cfg.hidden, generator=torch.Generator().manual_seed(54)) * 0.5).to(torch.bfloat16).to(dev)
    q_o, k_o, v_o, g_o = old.qsa_project(x_dec, w, LAYER, positions, cfg)
    old.kv_append(so, LAYER, k_o, v_o, k_scale=0.0625)
    sel_o = old.qsa_index(x_dec, w, so, LAYER, positions, cfg)
    want = old.qsa_attention(q_o, g_o, sel_o, so, LAYER, positions, cfg)
    plan = b._qsa.region_plan(st, LAYER, positions, cfg, k_scale=0.0625, static=False)
    assert plan is not None
    q_d, g_d, q32_d = plan.pre(x_dec, w)
    out_exact = plan.post(q_d, g_d, plan.score(q32_d))
    plan.done()
    assert_same(want, out_exact, "gpu kv exact region")

    b_s = TorchDeviceBackend("cuda:0", gdn_kernel="reference", hc_kernel="torch", cuda_graphs=False, fused_routed=False,
                             qsa_resident=True, kv_host=False)
    st_s = b_s.new_state(cfg, "s_static")
    drive(b_s, st_s, (70,), cfg, w, seed=52)
    assert b_s._qsa is not None
    plan_s = b_s._qsa.region_plan(st_s, LAYER, positions, cfg, k_scale=0.0625, static=True)
    assert plan_s is not None
    q_s, g_s, q32_s = plan_s.pre(x_dec, w)
    out_s = plan_s.post(q_s, g_s, plan_s.score(q32_s))
    plan_s.done()
    assert out_s.shape == (4, cfg.query_heads * cfg.head_dim)
    assert torch.allclose(want.float(), out_s.float(), atol=2e-3, rtol=2e-2)


def _qsa_backend(graphs: bool):  # type: ignore[no-untyped-def]
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend

    # QSA だけを比べる（GDN・HC・融合 routed は使わない）。KV は pinned の host（区間の経路の条件）
    return TorchDeviceBackend("cuda:0", gdn_kernel="reference", hc_kernel="torch", cuda_graphs=graphs, fused_routed=False,
                              qsa_resident=True, kv_host=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA が無い（GPU host で流す）")
@pytest.mark.parametrize("graphs", [False, True], ids=["eager", "graph"])
def test_cuda_qsa_region_equals_the_current_path_bit_for_bit(graphs: bool) -> None:
    """QSA の区間の部品（`region_plan` の pre → score → post → done）が、今の 4 演算と出力・状態で torch.equal。

    budget を超える文脈から、検証 block の行数（1〜8）と start の位相（mod 12）を混ぜて流す。graph の版は同じ key を 3 回以上通し、
    再生の回も一致することを見る。
    """
    import dataclasses

    from tests.test_qsa_resident import LAYER, assert_same, drive, qsa_snapshot, qsa_weights
    from vtrino_engine.backends.base import Geometry

    cfg = dataclasses.replace(Geometry(), hidden=256, block_budget=16)
    w = qsa_weights(cfg, LAYER, seed=51, device="cuda:0")
    old, new = _qsa_backend(False), _qsa_backend(graphs)
    so, sn = old.new_state(cfg, "o"), new.new_state(cfg, "n")
    drive(old, so, (70,), cfg, w, seed=52)
    drive(new, sn, (70,), cfg, w, seed=52)
    blocks = (4,) * 14 + (1, 3, 8, 2, 4, 4, 4, 5, 4, 4, 4, 7, 4, 4, 4)
    gen = torch.Generator().manual_seed(53)
    pos = 70
    qsa = new._qsa
    assert qsa is not None
    used = 0
    for i, n in enumerate(blocks):
        x = (torch.randn(n, cfg.hidden, generator=gen) * 0.5).to(torch.bfloat16).to("cuda:0")
        positions = tuple(range(pos, pos + n))
        q, k, v, gate = old.qsa_project(x, w, LAYER, positions, cfg)
        old.kv_append(so, LAYER, k, v, k_scale=0.0625)
        sel = old.qsa_index(x, w, so, LAYER, positions, cfg)
        want = old.qsa_attention(q, gate, sel, so, LAYER, positions, cfg)
        old.finite_flush()
        plan = qsa.region_plan(sn, LAYER, positions, cfg, k_scale=0.0625)
        assert plan is not None, i
        if graphs:
            assert new._graphs is not None
            q2, gate2, q32 = new._graphs.run(("qsa_pre", LAYER, plan.key_pre), lambda a, plan=plan: plan.pre(a, w), (x,))
            order = plan.score(q32)
            got = new._graphs.run(("qsa_post", LAYER, plan.key_post), plan.post, (q2, gate2, order))
        else:
            q2, gate2, q32 = plan.pre(x, w)
            got = plan.post(q2, gate2, plan.score(q32))
        plan.done()
        new.finite_flush()
        used += 1
        assert_same(want, got, f"block {i} (n={n}, start={pos})")
        pos += n
    assert_same(qsa_snapshot(old, so), qsa_snapshot(new, sn), "state")
    assert used == len(blocks)
    if graphs:
        assert new._graphs is not None and new._graphs.stats["replays"] >= 10


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA が無い（GPU host で流す）")
def test_cuda_qsa_region_is_refused_while_the_selection_count_depends_on_the_position() -> None:
    """group 数が budget に満たない間（選択の数が位置で変わる）は None（KV が host / device のどちらでも同じ）。"""
    import dataclasses

    from tests.test_qsa_resident import LAYER, drive, qsa_weights
    from vtrino_engine.backends.base import Geometry
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend

    cfg = dataclasses.replace(Geometry(), hidden=256, block_budget=16)
    w = qsa_weights(cfg, LAYER, seed=61, device="cuda:0")
    b = _qsa_backend(False)
    st = b.new_state(cfg, "s")
    drive(b, st, (40,), cfg, w, seed=62)
    assert b._qsa is not None
    assert b._qsa.region_plan(st, LAYER, (40, 41, 42, 43), cfg, k_scale=0.0625) is None
    dev = TorchDeviceBackend("cuda:0", gdn_kernel="reference", hc_kernel="torch", cuda_graphs=False, fused_routed=False,
                             qsa_resident=True, kv_host=False)
    sd = dev.new_state(cfg, "d")
    drive(dev, sd, (40,), cfg, w, seed=62)
    assert dev._qsa is not None
    assert dev._qsa.region_plan(sd, LAYER, (40, 41, 42, 43), cfg, k_scale=0.0625) is None
    sd2 = dev.new_state(cfg, "d2")
    drive(dev, sd2, (70,), cfg, w, seed=63)
    assert dev._qsa.region_plan(sd2, LAYER, (70, 71, 72, 73), cfg, k_scale=0.0625) is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA が無い（GPU host で流す）")
@pytest.mark.parametrize("host", [True, False], ids=["pinned-host", "device"])
@pytest.mark.parametrize("scale", [0.0625, 1.0, 0.10000000149011612, 3.0517578125e-05])
def test_cuda_fused_kv_decode_equals_gather_then_decode_bit_for_bit(host: bool, scale: float) -> None:
    """gather と復元を 1 つにした kernel が、今の経路（4 つの gather → E4M3 × scale の BF16 化・NVFP4 の復元 → FP32 化）と bit 一致。

    code は全ての値（NaN の code 127・255 を除く。encode は出さない）を含む乱数。作業領域（out）へ書く形と、範囲外の ID の印も見る。
    """
    from vtrino_engine.backends.reference.ops import e4m3_decode_unchecked
    from vtrino_engine.backends.torch_device.kv_uva import kv_rows_fp32_uva
    from vtrino_engine.backends.torch_device.nvfp4_triton import nvfp4_decode_rows_bf16_cuda

    dev = torch.device("cuda:0")
    gen = torch.Generator().manual_seed(71)
    cap, heads, d, t_rows = 300, 2, 256, 2051 * 2 + 3

    def codes(*shape: int) -> torch.Tensor:
        c = torch.randint(0, 256, shape, generator=gen, dtype=torch.int64).to(torch.uint8)
        return torch.where((c & 127) == 127, torch.zeros_like(c), c)

    k, vs = codes(cap, heads, d), codes(cap, heads, d // 16)
    v = torch.randint(0, 256, (cap, heads, d // 2), generator=gen, dtype=torch.int64).to(torch.uint8)
    vg = torch.rand(cap, heads, 1, generator=gen) * 4.0 + 1e-3
    place = (lambda t: t.pin_memory()) if host else (lambda t: t.to(dev))
    k, v, vs, vg = (place(t) for t in (k, v, vs, vg))
    ids = torch.randint(0, cap, (t_rows,), generator=gen).to(dev)
    on_dev = [t.to(dev) for t in (k, v, vs, vg)]
    want_k = (e4m3_decode_unchecked(on_dev[0][ids]) * scale).to(torch.bfloat16).float()
    want_v = nvfp4_decode_rows_bf16_cuda(on_dev[1][ids], on_dev[2][ids], on_dev[3][ids]).float()
    bad = torch.zeros(1, dtype=torch.int32, device=dev)
    got_k, got_v = kv_rows_fp32_uva(k, v, vs, vg, ids, scale, bad)
    work = (torch.full((t_rows + 5, heads, d), 9.0, device=dev), torch.full((t_rows + 5, heads, d), 9.0, device=dev))
    out_k, out_v = kv_rows_fp32_uva(k, v, vs, vg, ids, scale, bad, out=work)
    torch.cuda.synchronize()
    assert int(bad.item()) == 0
    for got, want in ((got_k, want_k), (got_v, want_v), (out_k, want_k), (out_v, want_v)):
        assert got.shape == want.shape and torch.equal(got.view(torch.int32), want.view(torch.int32))
    assert out_k.data_ptr() == work[0].data_ptr() and bool((work[0][t_rows:] == 9.0).all())
    kv_rows_fp32_uva(k, v, vs, vg, torch.tensor([0, cap], dtype=torch.int64, device=dev), scale, bad)
    torch.cuda.synchronize()
    assert int(bad.item()) != 0


def test_slot_values_track_host_addresses_and_keep_a_fixed_length() -> None:
    """常駐の slot の値の列は、host の ndarray を書くとその先頭の address を控え、それ以外（None・印）は 0 にする。"""
    import numpy as np

    from vtrino_engine.errors import BlockError
    from vtrino_engine.routed.dynamic import SlotValues

    values = SlotValues(4)
    a, b = np.zeros(16, np.uint8), np.ones(16, np.uint8)
    values[1] = a
    values[3] = b
    assert list(values.addr) == [0, a.ctypes.data, 0, b.ctypes.data] and values[1] is a and len(values) == 4
    values[1] = None
    values[3] = object()
    assert list(values.addr) == [0, 0, 0, 0]
    for bad in (lambda: values.append(1), lambda: values.pop(), lambda: values.__setitem__(slice(0, 2), [a, b]),
                lambda: values.__delitem__(0), lambda: values.clear()):
        with pytest.raises(BlockError):
            bad()
    assert len(values) == 4


def test_accumulate_top10_rows_equals_the_per_row_calls_bit_for_bit() -> None:
    """位置ごとの観測をまとめた版が、行ごとの `accumulate_top10` と bit 一致（同点・負の logit・既に値のある mass を含む）。"""
    import numpy as np

    from vtrino_engine.p2t.routing_observe import accumulate_top10, accumulate_top10_rows

    rng = np.random.default_rng(5)
    for n in (1, 2, 4, 8):
        for trial in range(20):
            x = rng.standard_normal((n, 512)).astype(np.float32) * (1.0 + trial)
            if trial % 3 == 0:
                x = np.round(x * 2.0) / 2.0  # 同点を作る（expert 番号の小さい順）
            base = rng.random((n, 512)) if trial % 2 else np.zeros((n, 512))
            want, got = base.copy(), base.copy()
            for j in range(n):
                accumulate_top10(want[j], x[j:j + 1])
            accumulate_top10_rows(got, x)
            assert np.array_equal(want.view(np.int64), got.view(np.int64))


def test_gather_rows_from_a_big_table_in_threads_equals_plain_indexing(monkeypatch: pytest.MonkeyPatch) -> None:
    """大きい表（SSD の memmap の N-gram）の少ない行も thread で分けて引く。値と順序は `table[ids]` と同じ。"""
    from vtrino_engine.backends.torch_device import backend as mod

    gen = torch.Generator().manual_seed(9)
    table = torch.randint(0, 255, (5000, 80), generator=gen).to(torch.uint8)
    calls: list[int] = []
    real = mod._gather_pool

    def pool():  # type: ignore[no-untyped-def]
        calls.append(1)
        return real()

    monkeypatch.setattr(mod, "_gather_pool", pool)
    for n in (1, 7, 8, 32, 33, 500):
        ids = torch.randint(0, 5000, (n,), generator=gen)
        assert torch.equal(mod._gather_rows(table, ids), table[ids])
    assert not calls  # 小さい表は従来どおり 1 回で引く
    monkeypatch.setattr(mod, "_GATHER_SMALL_TABLE_BYTES", 1)
    for n in (1, 7, 8, 32, 33, 500):
        ids = torch.randint(0, 5000, (n,), generator=gen)
        assert torch.equal(mod._gather_rows(table, ids), table[ids])
    assert len(calls) == 4  # 8 行以上だけ


def test_advise_random_accepts_a_file_mapping_and_keeps_the_rows(tmp_path: object) -> None:
    """mmap の表への先読みの助言（MADV_RANDOM）は通り、行の値は変わらない。device の tensor には何もしない。"""
    import sys
    from pathlib import Path

    import numpy as np

    from vtrino_engine.backends.torch_device import backend as mod

    path = Path(str(tmp_path)) / "table.bin"
    data = np.random.default_rng(3).integers(0, 255, size=(4096, 160), dtype=np.uint8)
    path.write_bytes(data.tobytes())
    mapped = np.memmap(path, dtype=np.uint8, mode="r+").reshape(4096, 160)
    table = torch.from_numpy(mapped)
    ok = mod._advise_random(table)
    assert ok is (sys.platform in ("linux", "darwin"))
    ids = torch.tensor([0, 4095, 17, 2048])
    assert torch.equal(mod._gather_rows(table, ids), torch.from_numpy(data)[ids])


def test_warm_ple_rows_reads_the_block_rows_without_touching_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """E-H22c: 検証 block の全 token の N-gram の行の先読みは、行 ID が token ごとの lookup と同じで、state を書かない。"""
    from vtrino_engine.backends.base import Geometry
    from vtrino_engine.backends.reference.ops import ngram_rows
    from vtrino_engine.backends.reference.state import RefState
    from vtrino_engine.backends.torch_device import backend as mod

    cfg = Geometry.toy()
    layer = cfg.ple_layers[0]
    heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram
    backend = mod.TorchDeviceBackend("cpu")
    table = torch.zeros((4096, 8), dtype=torch.uint8)
    weights = {f"layers.{layer}.ple.table": table}
    st = RefState(cfg, "toy")
    st.data[f"ngram.{layer}.history"] = [3] * (cfg.ngram_size - 1)
    tokens = (5, 7, 9, 11)
    assert backend.warm_ple_rows(tokens, weights, st, layer, cfg) == 0  # 配置で検査済みの host の表でなければ何もしない
    backend._host_checked[id(table)] = table
    assert backend.warm_ple_rows(tokens, weights, st, layer, cfg) == 0  # 小さい表は対象外（lookup は 1 回で済む）
    seen: list[torch.Tensor] = []
    real = mod._gather_rows

    def spy(t: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        seen.append(ids.clone())
        return real(t, ids % t.shape[0])

    monkeypatch.setattr(mod, "_GATHER_SMALL_TABLE_BYTES", 0)
    monkeypatch.setattr(mod, "_gather_rows", spy)
    before = (list(st.data[f"ngram.{layer}.history"]), st.conversation_writes)
    assert backend.warm_ple_rows(tokens, weights, st, layer, cfg) == len(tokens) * heads
    assert (list(st.data[f"ngram.{layer}.history"]), st.conversation_writes) == before
    want = torch.cat([ngram_rows(cfg, (t,), st, layer, torch.device("cpu")).reshape(-1) for t in tokens])  # token ごとの lookup の行 ID
    assert torch.equal(seen[0], want)
    assert backend.warm_ple_rows(tokens[:1], weights, st, layer, cfg) == 0  # 1 token は先読みしない
