"""E-H15-3b 段b。torch_deviceの両QSA経路とCPU ReplayGraphを同backend full oracleで検査。"""
from __future__ import annotations

import dataclasses
from typing import Any

import pytest
import torch

from tests.test_h15_3b_conversation import LONG, PREFIX, _same, _step, _tensors
from tests.test_qsa_resident import _RefRouted
from vtrino_engine.backends.base import Geometry
from vtrino_engine.backends.reference.synthetic import synthetic_model
from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
from vtrino_engine.errors import BlockError
from vtrino_engine.model import Executor, TwoPhasePool, full_diff_loader


def _executor(resident: bool, *, graph: bool = False) -> Executor:
    """既存4層toy/参照routedと本物のtorch_device QSA/GDNで実行器を作る。"""
    cfg = Geometry.toy()
    model = synthetic_model(cfg)
    b = _RefRouted("cpu", qsa_resident=resident, qsa_capacity_step=8)
    if graph:
        from tests.test_torch_device_h9_gdn_fla import _CpuKernels
        from vtrino_engine.backends.torch_device.op_graphs import OpGraphs, ReplayGraph

        b._graphs = OpGraphs(torch.device("cpu"), None, factory=ReplayGraph)
        b._gdn_kernels = _CpuKernels(cfg.eps)
        b.hooks.register("gdn_fla", b._gdn_fla)
    full = tuple(tuple(range(cfg.experts)) for _ in range(cfg.layers))
    pool = TwoPhasePool(full, lambda _: full, cfg.layers, full_diff_loader, cfg.experts)
    return Executor(b, cfg, model.weights, model.experts, pool, model.kv_scale, "toy")


@pytest.mark.parametrize("resident", [False, True])
@pytest.mark.parametrize("prefix", [PREFIX[:4], PREFIX[:5], PREFIX[:6], PREFIX])
def test_long_boundary_equals_same_backend_full_oracle(resident: bool, prefix: tuple[int, ...]) -> None:
    """mod4全条件、ring/log/伸長を跨いでもBへ戻せる。full oracleと全state/logits/poolがbit一致。"""
    live, oracle = _executor(resident), _executor(resident)
    for ex in (live, oracle):
        ex.forward(prefix, phase="prefill")
    mark, full = live.snapshot_conversation(), oracle.snapshot()
    short = live.backend.snapshot_light(live.state)
    for i in range(140):
        _step(live, (LONG[i % len(LONG)],))
    terminal = live.snapshot_conversation(terminal=True)
    if resident:
        with pytest.raises(BlockError, match="stale"):
            live.backend.restore_light(live.state, short)
        assert live.backend._qsa.bufs[3].capacity > 8
    live.restore_conversation(mark)
    oracle.restore(full)
    assert _same(live.backend.snapshot(live.state).data, full.state.data)
    assert _same(live.pool.snapshot(), oracle.pool.snapshot())
    with pytest.raises(BlockError, match="retired|consumed"):
        live.restore_conversation(terminal)
    for token in (21, 22, 23):
        assert torch.equal(_step(live, (token,)), _step(oracle, (token,)))
    assert _same(live.backend.snapshot(live.state).data, oracle.backend.snapshot(oracle.state).data)


@pytest.mark.parametrize("resident", [False, True])
def test_graph_two_faces_are_not_a_long_boundary_storage(resident: bool) -> None:
    """graphの両面が上書きされても独立smallは安全。復元後は既存面0ロード経由でfull oracleと一致。"""
    live, oracle = _executor(resident, graph=True), _executor(resident, graph=True)
    for ex in (live, oracle):
        for token in PREFIX:
            ex.forward((token,), phase="prefill")
    mark, full = live.snapshot_conversation(), oracle.snapshot()
    stashed = {k: v.clone() for k, v in mark.state.small.items() if isinstance(v, torch.Tensor)}
    for layer, bufs in live.backend._gdn_bufs.items():
        for key, faces in ((f"gdn.{layer}.ctx", bufs.ctx), (f"gdn.{layer}.S", bufs.recur)):
            assert all(mark.state.small[key].untyped_storage().data_ptr() != f.untyped_storage().data_ptr() for f in faces)
    gens = {layer: tuple(bufs.gen) for layer, bufs in live.backend._gdn_bufs.items()}
    for token in LONG:
        _step(live, (token,))
    assert all(_same(mark.state.small[k], v) for k, v in stashed.items())
    live.restore_conversation(mark)
    assert all(all(x >= y for x, y in zip(bufs.gen, gens[layer], strict=True)) for layer, bufs in live.backend._gdn_bufs.items())
    oracle.restore(full)
    for token in (24, 25):
        assert torch.equal(_step(live, (token,)), _step(oracle, (token,)))
    assert _same(live.backend.snapshot(live.state).data, oracle.backend.snapshot(oracle.state).data)


@pytest.mark.parametrize("kind", ["kv", "idx"])
def test_record_notifies_long_guard_without_reading_the_short_log(kind: str) -> None:
    """prefix書換えをrecord時点で通知。logを空にしても失効理由は消えない。"""
    ex = _executor(True)
    ex.forward(PREFIX, phase="prefill")
    mark = ex.snapshot_conversation()
    bufs = ex.backend._qsa.bufs[3]
    bufs.record(kind, 0, 1)
    bufs.log.clear()
    before = ex.state.data
    with pytest.raises(BlockError, match="overwrit|prefix|stale"):
        ex.restore_conversation(mark)
    assert ex.state.data is before


def test_long_marks_do_not_reach_buffers_or_copy_kv(monkeypatch: pytest.MonkeyPatch) -> None:
    """markの再帰走査からKV/groups/ring storageへ到達せず、captureはfull/release_entriesを呼ばない。"""
    ex = _executor(True)
    ex.forward(PREFIX, phase="prefill")
    qsa = ex.backend._qsa
    bufs = qsa.bufs[3]
    pointers = {t.untyped_storage().data_ptr() for t in (bufs.k, bufs.v, bufs.vs, bufs.vg, bufs.groups, bufs.ring)}
    monkeypatch.setattr(qsa, "release_entries", lambda *_: pytest.fail("full KV release"))
    monkeypatch.setattr(ex.backend, "snapshot", lambda *_: pytest.fail("full snapshot"))
    mark = ex.snapshot_conversation()
    assert all(t.untyped_storage().data_ptr() not in pointers for t in _tensors(mark))
    assert len(bufs.conversation_guards) <= 2
    terminal = ex.snapshot_conversation(terminal=True)
    assert not _tensors(terminal)
    ex.restore_conversation(terminal)
    ex.restore_conversation(mark)


def test_discard_releases_qsa_and_gdn_holder_without_evacuating_kv(monkeypatch: pytest.MonkeyPatch) -> None:
    """新会話ではholderを明示解放。旧Executorが生存していても全KV退避を起こさない。"""
    ex = _executor(True, graph=True)
    ex.forward(PREFIX, phase="prefill")
    mark = ex.snapshot_conversation()
    b, cfg = ex.backend, ex.cfg
    monkeypatch.setattr(b._qsa, "release_entries", lambda *_: pytest.fail("old KV evacuated"))
    ex.discard_conversation()
    assert all(buf.holder is None for buf in b._qsa.bufs.values())
    assert all(buf.holder is None for buf in b._gdn_bufs.values())
    with pytest.raises(BlockError):
        ex.restore_conversation(mark)
    full = tuple(tuple(range(cfg.experts)) for _ in range(cfg.layers))
    new = Executor(b, cfg, ex.weights, ex.experts, TwoPhasePool(full, lambda _: full, cfg.layers, full_diff_loader, cfg.experts),
                   ex.kv_scale, "other")
    new.forward(PREFIX, phase="prefill")
    new.snapshot_conversation()


def test_marks_only_consumption_preserves_live_holder() -> None:
    """turn再利用の印消費は新会話のdiscardと区別し、live holderを失わない。"""
    ex = _executor(True, graph=True)
    ex.forward(PREFIX, phase="prefill")
    ex.snapshot_conversation()
    ex.discard_conversation(release=False)
    assert ex.backend._qsa.bufs[3].holder() is ex.state
    _step(ex, (8,))
    ex.snapshot_conversation()


@pytest.mark.parametrize("change", ["owner", "full", "truncate", "scale", "forged", "missing"])
def test_resident_bad_binding_and_schema_fail_before_mutation(change: str) -> None:
    """owner交代・full/truncate・scale/層/schema破損・偽造をfail closedで拒否。"""
    ex = _executor(True)
    ex.forward(PREFIX, phase="prefill")
    mark = ex.snapshot_conversation()
    b = ex.backend
    if change == "owner":
        from tests.test_qsa_resident import LAYER, drive, qsa_weights

        other = b.new_state(ex.cfg, "other")
        drive(b, other, (3,), ex.cfg, qsa_weights(ex.cfg, LAYER, 50))
    elif change == "full":
        ex.restore(ex.snapshot())
    elif change == "truncate":
        b.kv_truncate(ex.state, 3, 2)
    elif change == "scale":
        view = ex.state.data["qsa.3"]
        ex.state.data["qsa.3"] = dataclasses.replace(view, scale=view.scale * 2)
    elif change == "missing":
        del ex.state.data["qsa.3"]
    else:
        mark = dataclasses.replace(mark)
    before = ex.state.data
    with pytest.raises(BlockError):
        ex.restore_conversation(mark)
    assert ex.state.data is before


def test_capture_after_full_restore_binds_when_live_is_adopted() -> None:
    """fullの参照形を保存したBも、次forwardの既存adopt後に長期印として復元できる。"""
    ex = _executor(True)
    ex.forward(PREFIX, phase="prefill")
    full = ex.snapshot()
    ex.restore(full)
    mark = ex.snapshot_conversation()
    for t in LONG:
        _step(ex, (t,))
    ex.restore_conversation(mark)
    assert _same(ex.backend.snapshot(ex.state).data, full.state.data)


@pytest.mark.parametrize("resident", [False, True])
def test_engine_three_turn_splice_and_new_conversation_do_not_full_copy(byte_tokenizer: Any, monkeypatch: pytest.MonkeyPatch,
                                                                     resident: bool) -> None:
    """Engine._prepareのmarks-onlyとnew会話discardを実forwardで検査する。"""
    from tests.test_engine_multiturn import TEMPLATE, _engine
    from vtrino_engine.chat.template import ChatTemplate

    eng = _engine(byte_tokenizer, ChatTemplate(TEMPLATE.read_text()), [[65, 248046], [66, 248046], [67, 248046], [68, 248046]])
    eng.backend = _RefRouted("cpu", qsa_resident=resident, qsa_capacity_step=32)
    monkeypatch.setattr(eng.backend, "snapshot", lambda *_: pytest.fail("full conversation copy"))
    if resident:
        monkeypatch.setattr(eng.backend._qsa, "release_entries", lambda *_: pytest.fail("KV evacuation"))
    messages: list[dict[str, Any]] = [{"role": "user", "content": "q"}]
    old = None
    for turn in range(3):
        out = eng.generate(messages, sampling=None, max_tokens=3, stop=(), request_id=str(turn), template_kwargs={"enable_thinking": False})
        if turn:
            assert out.cache.path == "splice"
        old = eng._conversation
        assert old.terminal.state is None
        messages += [{"role": "assistant", "content": out.content}, {"role": "user", "content": "r"}]
    out = eng.generate([{"role": "user", "content": "new"}], sampling=None, max_tokens=3, stop=(), request_id="new",
                       template_kwargs={"enable_thinking": False})
    assert out.cache.path == "new" and not old.executor._conv_marks


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable; stage b CPU only")
def test_cuda_conversation_boundary() -> None:
    """CUDAは借りず、利用可能なhostでのみ別途実行する小さい実経路。"""
    cfg = Geometry.toy()
    b = TorchDeviceBackend("cuda:0", gdn_kernel="reference", hc_kernel="torch", cuda_graphs=False, fused_routed=False)
    st = b.new_state(cfg, "cuda")
    mark = b.snapshot_conversation(st, 0)
    b.restore_conversation(st, mark, 0)
