"""E-H9 段 3: decode・検証 block の演算ごとの CUDA graph（`op_graphs`）の検査。

CPU: 実 graph の代わりに `ReplayGraph`（capture で fn と static を覚え、再生で static に対して fn を実行して出力 buffer へ写す）
を使い、graph の使い方（1 回目 eager・2 回目 capture・以後再生、static な入力への copy、出力 buffer の再利用）と、GDN の層ごとの
常駐状態（別の state への受渡し・snapshot/restore）が eager の計算と bit 一致することを確かめる。FiniteGuard の slot の印も CPU で。
CUDA（host の 3060）: 実 graph と eager の bit 一致（GDN の FLA、HC の mix、shared expert）、graph の中の非有限の検出。
"""

from __future__ import annotations

import dataclasses
import os
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from tests.test_torch_device_h9_gdn_fla import _CpuKernels, _gdn_weights, _geometry
from vtrino_engine.backends.base import Geometry
from vtrino_engine.backends.reference.ops import BF, ReferenceBackend
from vtrino_engine.backends.reference.state import FiniteGuard
from vtrino_engine.backends.torch_device import gdn_fla
from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
from vtrino_engine.backends.torch_device.op_graphs import OpGraphs, ReplayGraph
from vtrino_engine.errors import BlockError

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA が無い（Mac は skip。host の 3060 で実行）")


def _cpu_graph_backend(cfg: Geometry) -> TorchDeviceBackend:
    """CPU の backend に、代用 graph（ReplayGraph）と FLA の口の CPU 代用を付ける（検査用の配線）。"""
    b = TorchDeviceBackend("cpu")
    b._graphs = OpGraphs(torch.device("cpu"), None, factory=ReplayGraph)
    b._gdn_kernels = _CpuKernels(cfg.eps)
    b.hooks.register("gdn_fla", b._gdn_fla)
    return b


def _x(n: int, cfg: Geometry, seed: int) -> Any:
    return (torch.randn(n, cfg.hidden, generator=torch.Generator().manual_seed(seed)) * 0.8).to(BF)


def test_graphed_gdn_matches_the_reference_over_decode_and_verify_lengths() -> None:
    """層ごとの graph（B=1・4・8 は別の graph）で、出力・状態が参照と bit 一致。1 回目 eager・2 回目 capture・以後再生。"""
    cfg = _geometry()
    w = _gdn_weights(cfg, 0, seed=3)
    ref = ReferenceBackend("cpu")
    st_ref = ref.new_state(cfg, "r")
    b = _cpu_graph_backend(cfg)
    st = b.new_state(cfg, "d")
    lengths = (1, 1, 1, 4, 1, 4, 8, 1, 4)
    for i, n in enumerate(lengths):
        x = _x(n, cfg, 100 + i)
        want = ref.gdn(x, w, st_ref, 0, cfg)
        got = b.gdn(x, w, st, 0, cfg)
        assert torch.equal(got, want), (i, n)
        for key in ("gdn.0.ctx", "gdn.0.S"):
            assert torch.equal(st.data[key], st_ref.data[key]), (i, key)
    assert b._graphs is not None
    # E-H12c: 状態の二重化で graph は (token 数, 読む面) ごと。面は呼出しごとに 0→1→0… と入れ替わるので、
    # (1,0)(1,1)(4,1)(8,0)(4,0) の初回が eager、(1,0)(4,1)(1,1) の 2 回目が capture、以後（capture の回を含む）が再生。
    assert b._graphs.stats["eager"] == 5
    assert b._graphs.stats["captures"] == 3
    assert b._graphs.stats["replays"] == len(lengths) - 5


def test_graphed_gdn_hands_the_buffer_over_between_states() -> None:
    """2 つの会話（state）を交互に流しても、それぞれが自分の参照と bit 一致（常駐 buffer を共有しない）。"""
    cfg = _geometry()
    w = _gdn_weights(cfg, 0, seed=4)
    ref = ReferenceBackend("cpu")
    refs = [ref.new_state(cfg, "ra"), ref.new_state(cfg, "rb")]
    b = _cpu_graph_backend(cfg)
    sts = [b.new_state(cfg, "a"), b.new_state(cfg, "b")]
    for i in range(8):
        k = i % 2
        x = _x(1, cfg, 200 + i)
        want = ref.gdn(x, w, refs[k], 0, cfg)
        got = b.gdn(x, w, sts[k], 0, cfg)
        assert torch.equal(got, want), i
        for j in (0, 1):
            assert torch.equal(sts[j].data.get("gdn.0.S", torch.zeros(1)), refs[j].data.get("gdn.0.S", torch.zeros(1))), (i, j)


def test_graphed_gdn_snapshot_is_not_overwritten_and_restore_replays_the_same_values() -> None:
    """snapshot は再生で上書きされず、restore の後の再生は snapshot からの eager と同じ値を返す。"""
    cfg = _geometry()
    w = _gdn_weights(cfg, 0, seed=5)
    b = _cpu_graph_backend(cfg)
    st = b.new_state(cfg, "d")
    for i in range(3):
        b.gdn(_x(1, cfg, 300 + i), w, st, 0, cfg)
    snap = b.snapshot(st)
    saved = snap.data["gdn.0.S"].clone()
    first = [b.gdn(_x(1, cfg, 400 + i), w, st, 0, cfg).clone() for i in range(2)]
    assert torch.equal(snap.data["gdn.0.S"], saved)
    b.restore(st, snap)
    again = [b.gdn(_x(1, cfg, 400 + i), w, st, 0, cfg).clone() for i in range(2)]
    for a, c in zip(first, again, strict=True):
        assert torch.equal(a, c)


def _hc_weights_bf16(cfg: Geometry, prefix: str, seed: int) -> dict[str, Any]:
    gen = torch.Generator().manual_seed(seed)
    width = cfg.streams * cfg.hidden
    return {prefix + "norm": (torch.randn(width, generator=gen) * 0.1).to(BF),
            prefix + "down": (torch.randn(cfg.lowrank, width, generator=gen) * 0.1).to(BF),
            prefix + "up": (torch.randn(width, cfg.lowrank, generator=gen) * 0.1).to(BF),
            prefix + "inject": (torch.randn(cfg.streams, width, generator=gen) * 0.1).to(BF)}


def test_graphed_hc_mix_add_and_shared_reuse_static_buffers_and_match_eager() -> None:
    """hc_mix・add は再生のたびに static な入力へ写して計算し、eager と bit 一致する（出力は同じ buffer）。"""
    cfg = Geometry.toy()
    prefix = "layers.0.attn_hc."
    w = _hc_weights_bf16(cfg, prefix, 6)
    eager = TorchDeviceBackend("cpu")
    b = _cpu_graph_backend(cfg)
    outs = []
    for i in range(4):
        x = (torch.randn(2, cfg.streams * cfg.hidden, generator=torch.Generator().manual_seed(500 + i))).to(BF)
        want = eager.hc_mix(x, w, cfg, prefix)
        got = b.hc_mix(x, w, cfg, prefix)
        assert torch.equal(got[0], want[0]) and got[1] is not None and want[1] is not None and torch.equal(got[1], want[1])
        outs.append(got[0])
        y = (torch.randn(2, cfg.hidden, generator=torch.Generator().manual_seed(600 + i))).to(BF)
        assert torch.equal(b.add(want[0], y), eager.add(want[0], y))
    assert outs[2] is outs[3]  # 再生の出力は同じ static な buffer（次の再生で上書きされる）


def test_op_graphs_eager_for_large_blocks_and_blocks_layout_changes() -> None:
    """token 数が上限を超えると eager。入力の layout が同じ key で変わると BLOCK。capture の失敗は key 名つきで BLOCK。"""
    graphs = OpGraphs(torch.device("cpu"), None, factory=ReplayGraph, max_tokens=2)
    calls: list[int] = []

    def fn(a: Any) -> Any:
        calls.append(len(a))
        return a * 2

    assert torch.equal(graphs.run("k", fn, (torch.ones(3, 2),)), torch.full((3, 2), 2.0))
    assert graphs.stats["too_large"] == 1
    for _ in range(3):
        graphs.run("k", fn, (torch.ones(2, 2),))
    assert graphs.stats == {"eager": 1, "captures": 1, "replays": 2, "too_large": 1}

    class Broken(ReplayGraph):
        def capture(self, fn: Any, static: Any) -> Any:
            raise RuntimeError("operation not permitted when stream is capturing")

    bad = OpGraphs(torch.device("cpu"), None, factory=Broken)
    bad.run("x", fn, (torch.ones(1, 2),))
    with pytest.raises(BlockError, match="capture failed for x"):
        bad.run("x", fn, (torch.ones(1, 2),))
    with pytest.raises(BlockError, match="CUDA"):
        OpGraphs(torch.device("cpu"), None)


def test_finite_guard_slots_are_set_in_capture_and_read_at_flush() -> None:
    """capture 中の検査は slot の印へ OR され、mark_slots の後の flush で label つきで BLOCK。flush で印は 0 に戻る。"""
    guard = FiniteGuard()
    buf = guard.slot_buffer(torch.device("cpu"))
    guard.begin_capture()
    guard.check(torch.tensor([1.0, float("nan")]), "hc_mix")
    guard.check_flags(torch.zeros(2, dtype=torch.int32), "hc_combine")
    assert guard.end_capture("('hc_mix', 'layers.3.attn_hc.', False)") == 0
    assert bool(buf[0])
    guard.flush()  # mark_slots が無ければ slot は読まない（eager の検査も無い）
    guard.mark_slots()
    with pytest.raises(BlockError, match="layers.3.attn_hc"):
        guard.flush()
    assert not bool(buf.any())
    guard.mark_slots()
    guard.flush()
    guard.begin_capture()
    with pytest.raises(BlockError, match="nested"):
        guard.begin_capture()
    guard.abort_capture()


def test_graphs_are_rejected_off_cuda() -> None:
    """CPU の backend で graph を選ぶと BLOCK（既定は off）。"""
    with pytest.raises(BlockError, match="CUDA"):
        TorchDeviceBackend("cpu", cuda_graphs=True)
    assert TorchDeviceBackend("cpu")._graphs is None


def _env_ok() -> bool:
    return all(os.environ.get(k) == v for k, v in gdn_fla.REQUIRED_ENV.items())


@needs_cuda
def test_cuda_graphs_match_eager_bit_for_bit_and_detect_nonfinite() -> None:
    """実 graph（3060）: FLA の GDN・融合 HC の mix・shared の再生が eager と bit 一致。graph の中の非有限は flush で BLOCK。"""
    if not _env_ok():
        pytest.skip("REQUIRED_ENV は import 前に固定する（run_h9.sh が設定する）")
    cfg = dataclasses.replace(Geometry(), hidden=256)
    w = _gdn_weights(cfg, 0, seed=5, device="cuda:0")
    eager = TorchDeviceBackend("cuda:0", gdn_kernel="fla")
    graph = TorchDeviceBackend("cuda:0", gdn_kernel="fla", cuda_graphs=True)
    st_e, st_g = eager.new_state(cfg, "e"), graph.new_state(cfg, "g")
    for i, n in enumerate((1, 1, 1, 4, 4, 1, 8, 8, 1)):
        x = (torch.randn(n, cfg.hidden, generator=torch.Generator().manual_seed(i)) * 0.8).to(BF).cuda()
        want = eager.gdn(x, w, st_e, 0, cfg)
        got = graph.gdn(x, w, st_g, 0, cfg)
        eager.finite_flush()
        graph.finite_flush()
        assert torch.equal(got, want), (i, n)
        assert torch.equal(st_g.data["gdn.0.S"], st_e.data["gdn.0.S"]), i
    # E-H12c: graph は (token 数, 読む面) ごと（状態の二重化）。この並びでは capture の回を含む再生は 3 回
    assert graph._graphs is not None and graph._graphs.stats["replays"] >= 3
    x = torch.full((1, cfg.hidden), float("nan"), dtype=BF, device="cuda:0")
    graph.gdn(x, w, st_g, 0, cfg)
    with pytest.raises(BlockError, match="gdn"):
        graph.finite_flush()


@needs_cuda
def test_cuda_graph_outputs_survive_replays_of_graphs_captured_earlier() -> None:
    """共有 pool の graph で、先に capture した graph（中間の領域を持つ）を後から何度も再生しても、後で capture した graph の
    出力（呼出し側がまだ持っている）が壊れない。executor の順（hc_mix の injection を add の後の hc_combine で使う）と同じ形。"""
    graphs = OpGraphs(torch.device("cuda:0"), None)
    n, d = 1, 4 * 2560

    def temp_heavy(a: Any) -> Any:  # 中間が出力と同じ大きさ（FP32 の展開）を持つ演算（add 相当）
        return ((a.float() * 2.0).to(BF).float() + 1.0).to(BF)

    def make(a: Any) -> Any:  # 後で capture する演算（hc_mix 相当。出力を後で読む）
        return (a.float() * 3.0).to(BF)

    x = torch.ones(n, d, dtype=BF, device="cuda:0")
    for _ in range(3):
        graphs.run("A", temp_heavy, (x,))  # 先に capture（中間は pool へ返る）
    held = None
    for _ in range(3):
        held = graphs.run("B", make, (x * 0.5,))
    want = (x * 0.5).float().mul(3.0).to(BF)
    for i in range(4):
        graphs.run("A", temp_heavy, (torch.full((n, d), float(i + 7), dtype=BF, device="cuda:0"),))
    torch.cuda.synchronize()
    assert torch.equal(held, want)


@needs_cuda
@pytest.mark.parametrize("hc", ["torch", "triton"])
def test_cuda_graphs_of_hc_shared_gate_and_add_match_eager_at_real_size(hc: str) -> None:
    """実寸法（hidden 2560・4 stream・low-rank 320、FP8 の重み）で、hc_mix・shared expert・router gate・add の graph の再生が
    eager と bit 一致する（B=1 を 5 回・B=4 を 3 回、毎回ちがう入力）。"""
    from tests.test_torch_device_h9_hc import _fp8, _hc_weights
    from vtrino_engine.backends.torch_device import fp8_linear

    cfg = Geometry()
    gen = torch.Generator().manual_seed(11)
    p = "layers.0."
    w: dict[str, Any] = dict(_hc_weights(cfg, p + "mlp_hc.", inject_bf16=False, seed=12))
    inter = 512
    for name, shape in (("gate_proj", (inter, cfg.hidden)), ("up_proj", (inter, cfg.hidden)), ("down_proj", (cfg.hidden, inter))):
        codes, scale = _fp8(*shape, gen)
        w[f"{p}mlp.shared_expert.{name}.weight"] = codes.cuda()
        w[f"{p}mlp.shared_expert.{name}.weight.scale"] = scale.cuda()
    w[p + "mlp.shared_expert_gate.weight"] = (torch.randn(1, cfg.hidden, generator=gen) * 0.02).to(BF).cuda()
    w[p + "mlp.gate.weight"] = (torch.randn(64, cfg.hidden, generator=gen) * 0.02).to(BF).cuda()
    eager = TorchDeviceBackend("cuda:0", hc_kernel=hc)
    graph = TorchDeviceBackend("cuda:0", hc_kernel=hc, cuda_graphs=True)
    for b in (eager, graph):
        b._fp8 = fp8_linear.prepare_fp8_weights(w, device=torch.device("cuda:0"))
    bad: list[str] = []
    for i, n in enumerate((1, 1, 1, 4, 4, 1, 4, 1)):
        g = torch.Generator().manual_seed(100 + i)
        h = (torch.randn(n, cfg.streams * cfg.hidden, generator=g)).to(BF).cuda()
        r = (torch.randn(n, cfg.hidden, generator=g) * 0.1).to(BF).cuda()
        outs = []
        for b in (eager, graph):
            mixed, inj = b.hc_mix(h, w, cfg, p + "mlp_hc.")
            logits = b.linear(mixed, w, p + "mlp.gate.weight")
            shared = b.shared_expert(mixed, w, p + "mlp.")
            moe = b.add(r, shared)
            assert inj is not None
            outs.append({"mixed": mixed.clone(), "inj": inj.clone(), "logits": logits.clone(), "shared": shared.clone(),
                         "moe": moe.clone()})
            b.finite_flush()
        bad += [f"{i}:{n}:{k}" for k in outs[0] if not torch.equal(outs[0][k], outs[1][k])]
    assert graph._graphs is not None and graph._graphs.stats["replays"] > 0
    assert not bad, bad
