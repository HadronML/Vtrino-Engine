"""E-H23: 検証 forward 全体を 1 つの CUDA graph にする部品。

- `OpGraphs.run(share=...)`: 位相ごとの graph が static な入力・出力の buffer を共有する（CPU の代用 graph で検査）。
- `ple_core`: PLE の device の計算の切出し。token ごとに chain した値が、token ごとの `ple` と同じ（CPU 参照）。
- `region_plan(static=True)`（CUDA）: QSA の score を全容量の行で、attention を幅いっぱいの mask で計算する形。今の経路との差は
  加算の順だけ（選択が同じなら出力の差は丸めの範囲）。文脈が短い（選択の数が位置で変わる）間も使える。graph の再生でも同じ。
検証 forward 全体の graph（`verify_whole`）の生成列・KL は、実重みの 3060 で検査する（handshake は CUDA と 2 段 cache が要る）。
"""

from __future__ import annotations

import pytest
import torch

from vtrino_engine.backends.torch_device.op_graphs import OpGraphs, ReplayGraph


def _graphs() -> OpGraphs:
    return OpGraphs(torch.device("cpu"), None, factory=ReplayGraph)


def test_share_reuses_static_buffers_and_outputs_across_keys() -> None:
    """同じ share の 2 つの key は、同じ static な入力（alias 以外）と同じ出力の buffer を使い、値はそれぞれの fn の値。"""
    graphs = _graphs()
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    s = torch.ones(4)
    outs = {}
    for key, k in (("a", 2.0), ("b", 3.0)):
        for _ in range(3):
            got = graphs.run(("whole", key), lambda a, b, k=k: (a * k, b + k), (x, s), share=("whole",))
        outs[key] = got
        assert torch.equal(got[0], x * k) and torch.equal(got[1], s + k)
    assert outs["a"][0] is outs["b"][0]  # 出力の buffer を共有する（次の再生で上書きされる約束）
    entries = list(graphs._entries.values())
    assert len(entries) == 2 and entries[0].inputs[0] is entries[1].inputs[0]
    # 別の値の入力でも、それぞれの key の fn で再生される
    y = x + 10.0
    assert torch.equal(graphs.run(("whole", "a"), lambda a, b: (a * 2.0, b + 2.0), (y, s), share=("whole",))[0], y * 2.0)


def test_share_keeps_alias_inputs_per_graph() -> None:
    """alias の入力は共有しない（capture の時の tensor そのもの）。"""
    graphs = _graphs()
    h1, h2 = torch.ones(2, 2), torch.ones(2, 2)
    for _ in range(2):
        graphs.run(("w", 1), lambda a: a + 1.0, (h1,), alias=(0,), share=("w",))
    for _ in range(2):
        graphs.run(("w", 2), lambda a: a + 2.0, (h2,), alias=(0,), share=("w",))
    e1, e2 = list(graphs._entries.values())
    assert e1.inputs[0] is h1 and e2.inputs[0] is h2


def test_ple_core_chained_per_token_equals_per_token_ple() -> None:
    """token ごとに `ple_core` を chain した出力と conv の文脈が、token ごとの `ple`（state に書く経路）と torch.equal。"""
    from vtrino_engine.backends.base import Geometry
    from vtrino_engine.backends.ngram_math import ngram_row_ids
    from vtrino_engine.backends.reference.ops import ReferenceBackend
    from vtrino_engine.backends.reference.state import RefState
    from vtrino_engine.backends.reference.synthetic import synthetic_model

    cfg = Geometry.toy()
    w = synthetic_model(cfg).weights
    b = ReferenceBackend()
    tokens = (3, 7, 1, 9, 4, 2)
    layer = cfg.ple_layers[0]
    x = (torch.randn(len(tokens), cfg.hidden * cfg.streams, generator=torch.Generator().manual_seed(4)) * 0.5).to(torch.bfloat16)
    st = RefState(cfg, "toy")
    want = [b.ple(x[j:j + 1], (t,), w, st, layer, cfg) for j, t in enumerate(tokens)]
    span = (cfg.ple_conv - 1) * cfg.ngram_size
    ctx = torch.zeros(span, cfg.streams * cfg.hidden, dtype=torch.bfloat16)
    history = [cfg.eos] * (cfg.ngram_size - 1)
    for j, t in enumerate(tokens):
        rows, history = ngram_row_ids(cfg, (t,), history)
        table_rows = b.host_rows(w[f"layers.{layer}.ple.table"], torch.tensor(rows, dtype=torch.int64).reshape(-1), "ple table")
        got, ctx = b.ple_core(x[j:j + 1], table_rows, ctx, w, layer, cfg)
        assert torch.equal(got, want[j]), j
    assert torch.equal(ctx, st.data[f"ple.{layer}.conv"])
    assert history == st.data[f"ngram.{layer}.history"]


def _assert_close(a: object, b: object, name: str) -> None:
    """tensor は丸めの範囲（rtol・atol 2e-2）、dict・tuple・list は要素ごと、それ以外は等しい。"""
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        assert a.shape == b.shape and a.dtype == b.dtype, name
        assert torch.allclose(a.float().cpu(), b.float().cpu(), rtol=2e-2, atol=2e-2), name
    elif isinstance(a, dict) and isinstance(b, dict):
        assert set(a) == set(b), name
        for k in a:
            _assert_close(a[k], b[k], f"{name}.{k}")
    elif isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        assert len(a) == len(b), name
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            _assert_close(x, y, f"{name}[{i}]")
    else:
        assert type(a) is type(b) and a == b, name


def _qsa_backend(graphs: bool):  # type: ignore[no-untyped-def]
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend

    return TorchDeviceBackend("cuda:0", gdn_kernel="reference", hc_kernel="torch", cuda_graphs=graphs, fused_routed=False,
                              qsa_resident=True, kv_host=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA が無い（GPU host で流す）")
@pytest.mark.parametrize("graphs", [False, True], ids=["eager", "graph"])
@pytest.mark.parametrize("start", [9, 70], ids=["short", "long"])
def test_cuda_qsa_static_region_is_close_to_the_current_path(graphs: bool, start: int) -> None:
    """static な QSA（score も graph の中、幅いっぱいの mask の attention）と今の 4 演算の出力の差が丸めの範囲で、状態は同じ。

    文脈が budget に満たない位置（short）から budget を超える位置まで、検証 block の行数（1〜8）と位相を混ぜる。graph の版は
    pre → score → post を 1 つの graph（検証全体の graph と同じ入れ方）で通し、再生の回も見る。
    """
    import dataclasses

    from tests.test_qsa_resident import LAYER, assert_same, drive, qsa_snapshot, qsa_weights
    from vtrino_engine.backends.base import Geometry

    cfg = dataclasses.replace(Geometry(), hidden=256, block_budget=16)
    w = qsa_weights(cfg, LAYER, seed=71, device="cuda:0")
    old, new = _qsa_backend(False), _qsa_backend(graphs)
    so, sn = old.new_state(cfg, "o"), new.new_state(cfg, "n")
    drive(old, so, (start,), cfg, w, seed=72)
    drive(new, sn, (start,), cfg, w, seed=72)
    blocks = (4,) * 14 + (1, 3, 8, 2, 4, 4, 4, 5, 4, 4, 4, 7, 4, 4, 4)
    gen = torch.Generator().manual_seed(73)
    pos = start
    qsa = new._qsa
    assert qsa is not None
    worst = 0.0
    for i, n in enumerate(blocks):
        x = (torch.randn(n, cfg.hidden, generator=gen) * 0.5).to(torch.bfloat16).to("cuda:0")
        positions = tuple(range(pos, pos + n))
        q, k, v, gate = old.qsa_project(x, w, LAYER, positions, cfg)
        old.kv_append(so, LAYER, k, v, k_scale=0.0625)
        sel = old.qsa_index(x, w, so, LAYER, positions, cfg)
        want = old.qsa_attention(q, gate, sel, so, LAYER, positions, cfg)
        old.finite_flush()
        plan = qsa.region_plan(sn, LAYER, positions, cfg, k_scale=0.0625, static=True)
        assert plan is not None, i

        def body(a: torch.Tensor, plan=plan) -> torch.Tensor:  # type: ignore[no-untyped-def]
            q2, gate2, q32 = plan.pre(a, w)
            return plan.post(q2, gate2, plan.score(q32))  # type: ignore[no-any-return]

        if graphs:
            assert new._graphs is not None
            got = new._graphs.run(("qsa_whole", LAYER, plan.key_pre), body, (x,), share=("qsa_whole", n))
        else:
            got = body(x)
        plan.done()
        new.finite_flush()
        diff = (got.float() - want.float()).abs().max().item()
        scale = want.float().abs().max().item()
        worst = max(worst, diff / max(scale, 1e-6))
        assert diff <= 2e-2 * max(scale, 1e-6), f"block {i} (n={n}, start={pos}) diff={diff} scale={scale}"
        pos += n
    want_st, got_st = qsa_snapshot(old, so), qsa_snapshot(new, sn)
    assert set(want_st) == set(got_st)
    for name in want_st:
        a, b_ = want_st[name], got_st[name]
        if name.startswith("kv."):
            assert_same(a, b_, name)  # KV は同じ code（同じ式・同じ値）
        else:
            _assert_close(a, b_, name)  # 圧縮 key は group を束ねた norm（式は同じ、加算の順だけ違う）
    if graphs:
        assert new._graphs is not None and new._graphs.stats["replays"] >= 10
    print(f"worst relative diff {worst:.2e}")
