"""E-H15-3b 段a: boundary は長さ＋小状態、terminal は live の印だけ（CPU reference）。"""

from __future__ import annotations

import dataclasses
import weakref
from typing import Any, cast

import numpy as np
import pytest
import torch
from torch import Tensor

from vtrino_engine.backends.base import Geometry
from vtrino_engine.backends.reference import ReferenceBackend
from vtrino_engine.backends.reference.synthetic import synthetic_model
from vtrino_engine.errors import BlockError
from vtrino_engine.model import Executor, TwoPhasePool, full_diff_loader

PREFIX = (3, 7, 1, 9, 4, 2, 5)
LONG = (8, 6, 10, 2, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20)


def _ex(model: Any, cfg: Geometry) -> Executor:
    """既存の合成重みと二相poolで固定poolの実行器を作る。"""
    full = tuple(tuple(range(cfg.experts)) for _ in range(cfg.layers))
    pool = TwoPhasePool(full, lambda _m: full, cfg.layers, full_diff_loader, cfg.experts)
    return Executor(ReferenceBackend(), cfg, model.weights, model.experts, pool, model.kv_scale, "toy")


def _same(a: Any, b: Any) -> bool:
    """配列のdtype・shape・bitとcontainerの全項目を比べる。"""
    if isinstance(a, Tensor) or isinstance(b, Tensor):
        return isinstance(a, Tensor) and isinstance(b, Tensor) and a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and np.array_equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    return bool(a == b)


def _tensors(value: Any) -> list[Tensor]:
    """印から到達するtensorを数える（ownerはtokenでstate参照ではない）。"""
    if isinstance(value, Tensor):
        return [value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return [t for f in dataclasses.fields(value) for t in _tensors(getattr(value, f.name))]
    if isinstance(value, dict):
        return [t for v in value.values() for t in _tensors(v)]
    if isinstance(value, (list, tuple)):
        return [t for v in value for t in _tensors(v)]
    return []


def _step(ex: Executor, tokens: tuple[int, ...]) -> Tensor:
    return cast(Tensor, ex.forward(tokens, phase="decode").logits)


@pytest.mark.parametrize("prefix", [PREFIX[:4], PREFIX[:5], PREFIX[:6], PREFIX])
def test_conversation_restore_equals_full_snapshot_after_long_decode(prefix: tuple[int, ...]) -> None:
    """mod4全条件で、長いdecode後の別suffixが同backend full oracleと全state/logits/pool bit一致。"""
    cfg = Geometry.toy()
    model = synthetic_model(cfg)
    oracle, live = _ex(model, cfg), _ex(model, cfg)
    oracle.forward(prefix, phase="prefill")
    live.forward(prefix, phase="prefill")
    full, mark = oracle.snapshot(), live.snapshot_conversation()
    for t in LONG:
        _step(live, (t,))
    live.restore_conversation(mark)
    oracle.restore(full)
    assert live.position == oracle.position == len(prefix)
    assert live.observed_tokens == oracle.observed_tokens
    assert _same(live.state.data, oracle.state.data)
    assert _same(live.pool.snapshot(), oracle.pool.snapshot())
    for t in (21, 22, 23):
        assert torch.equal(_step(live, (t,)), _step(oracle, (t,)))
    assert _same(live.state.data, oracle.state.data)


def test_boundary_has_no_kv_groups_or_old_storage_and_terminal_has_no_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    """captureがfullを呼ばず、印が旧大KV/groupsを延命せず、小状態が独立storageにある。terminalは空。"""
    cfg = Geometry.toy()
    ex = _ex(synthetic_model(cfg), cfg)
    ex.forward(PREFIX, phase="prefill")
    old_k = weakref.ref(ex.state.data["kv.3.k"])
    old_groups = weakref.ref(ex.state.data["idx.3"]["groups"])
    storages = {t.untyped_storage().data_ptr() for t in _tensors(ex.state.data)}
    monkeypatch.setattr(ReferenceBackend, "snapshot", lambda *_a: pytest.fail("full copy"))
    mark = ex.snapshot_conversation()
    assert all(t.untyped_storage().data_ptr() not in storages for t in _tensors(mark))
    _step(ex, (8,))
    assert old_k() is None and old_groups() is None
    terminal = ex.snapshot_conversation(terminal=True)
    assert not _tensors(terminal)
    assert terminal.pool is None and terminal.dynamic is None and terminal.state is None
    before = ex.state.data
    ex.restore_conversation(terminal)
    assert ex.state.data is before


def test_boundary_replacement_and_branch_consumption() -> None:
    """境界は1個のみ。Bに戻ると同位置でもTは消費され、旧境界も復元できない。"""
    cfg = Geometry.toy()
    ex = _ex(synthetic_model(cfg), cfg)
    ex.forward(PREFIX[:4], phase="prefill")
    first = ex.snapshot_conversation()
    _step(ex, (8,))
    boundary = ex.snapshot_conversation()
    terminal = ex.snapshot_conversation(terminal=True)
    assert len(ex._conv_marks) == 2
    with pytest.raises(BlockError):
        ex.restore_conversation(first)
    ex.restore_conversation(boundary)
    with pytest.raises(BlockError, match="retired|consumed"):
        ex.restore_conversation(terminal)
    _step(ex, (30,))
    with pytest.raises(BlockError):
        ex.restore_conversation(terminal)
    ex.restore_conversation(boundary)
    assert ex.position == 5


@pytest.mark.parametrize("mutation", ["forward", "light", "truncate"])
def test_live_terminal_never_silently_restores_changed_live(mutation: str) -> None:
    """terminal後のforward/light復元/truncateを検出し、位置が同じでもBLOCK。"""
    cfg = Geometry.toy()
    ex = _ex(synthetic_model(cfg), cfg)
    ex.forward(PREFIX, phase="prefill")
    light = ex.backend.snapshot_light(ex.state)
    terminal = ex.snapshot_conversation(terminal=True)
    if mutation == "forward":
        _step(ex, (8,))
    elif mutation == "light":
        ex.backend.restore_light(ex.state, light)
    else:
        ex.backend.kv_truncate(ex.state, 3, len(PREFIX))
    with pytest.raises(BlockError, match="terminal|live"):
        ex.restore_conversation(terminal)


def test_full_light_foreign_and_forged_handles_fail_before_mutation() -> None:
    """不正な印の検査ではstate/pool/位置を変えない。"""
    cfg = Geometry.toy()
    ex = _ex(synthetic_model(cfg), cfg)
    ex.forward(PREFIX, phase="prefill")
    mark = ex.snapshot_conversation()
    other = _ex(synthetic_model(cfg), cfg)
    other.forward(PREFIX, phase="prefill")
    invalid = [ex.snapshot(), ex.backend.snapshot_light(ex.state), dataclasses.replace(mark), other.snapshot_conversation()]
    for bad in invalid:
        before, pool, pos = ex.state.data, ex.pool.snapshot(), ex.position
        with pytest.raises(BlockError):
            ex.restore_conversation(bad)
        assert ex.state.data is before and ex.position == pos and _same(ex.pool.snapshot(), pool)
    ex.restore_conversation(mark)
    full = ex.snapshot()
    ex.restore(full)
    with pytest.raises(BlockError):
        ex.restore_conversation(mark)


@pytest.mark.parametrize("corruption", ["unknown", "dtype", "shape", "tail", "missing", "scale", "future"])
def test_schema_corruption_is_blocked_before_restore(corruption: str) -> None:
    """未知key・dtype/shape・tail位置・欠落層・scale・不足長を黙って補わない。"""
    cfg = Geometry.toy()
    ex = _ex(synthetic_model(cfg), cfg)
    ex.forward(PREFIX, phase="prefill")
    mark = ex.snapshot_conversation()
    if corruption == "unknown":
        ex.state.data["alien"] = 1
    elif corruption == "dtype":
        ex.state.data["gdn.0.S"] = ex.state.data["gdn.0.S"].to(torch.bfloat16)
    elif corruption == "shape":
        ex.state.data["kv.3.v"] = ex.state.data["kv.3.v"][:, :, :1]
    elif corruption == "tail":
        ex.state.data["idx.3"]["tail_pos"] = (9, 10, 11)
    elif corruption == "missing":
        del ex.state.data["gdn.0.S"]
    elif corruption == "scale":
        ex.state.data["kv.3.scale"] *= 2
    else:
        ex.position += 1
    before = ex.state.data
    with pytest.raises(BlockError):
        ex.restore_conversation(mark)
    assert ex.state.data is before


def test_capture_and_restore_are_blocked_outside_forward_boundary() -> None:
    """観測未flush・開いた検証blockでは印を捕捉/復元しない。"""
    cfg = Geometry.toy()
    ex = _ex(synthetic_model(cfg), cfg)
    ex.forward(PREFIX, phase="prefill")
    mark = ex.snapshot_conversation()
    ex._verify_tokens = 1
    for op in (ex.snapshot_conversation, lambda: ex.restore_conversation(mark)):
        with pytest.raises(BlockError):
            op()
    ex._verify_tokens = 0
    ex._pending_observe.append((0, None, None))
    with pytest.raises(BlockError):
        ex.snapshot_conversation()


def test_dynamic_cache_restores_lru_pool_and_io_failure_retires_marks(monkeypatch: pytest.MonkeyPatch) -> None:
    """既存LRU復元を使用。検査落ちはI/Oをせず、I/O失敗は会話を失効する。"""
    from tests.test_p2t_block import _executor, _toy48

    cfg, model = _toy48()
    ex, res, _ = _executor(model, cfg, capacity=600)
    ex.forward(PREFIX, phase="prefill")
    mark = ex.snapshot_conversation()
    lru, pool = res.snapshot(), ex.pool.snapshot()
    _step(ex, (8,))
    ex.restore_conversation(mark)
    assert res.snapshot() == lru and _same(ex.pool.snapshot(), pool)
    monkeypatch.setattr(res, "restore", lambda _snap: (_ for _ in ()).throw(OSError("injected loader failure")))
    with pytest.raises(BlockError, match="retired"):
        ex.restore_conversation(dataclasses.replace(mark))
    with pytest.raises(BlockError, match="I/O"):
        ex.restore_conversation(mark)
    with pytest.raises(BlockError, match="retired"):
        ex.restore_conversation(mark)


def test_dynamic_full_oracle_routing_and_lru_bit_match() -> None:
    """通常容量のLRUと全routing項目が同backend full復元と一致する（stats累積は巻き戻さない）。"""
    from tests.test_p2t_block import _executor, _toy48

    cfg, model = _toy48()
    oracle, _, _ = _executor(model, cfg, capacity=600)
    live, _, _ = _executor(model, cfg, capacity=600)
    for ex in (oracle, live):
        ex.forward(PREFIX, phase="prefill")
    full, mark = oracle.snapshot(), live.snapshot_conversation()
    for token in LONG:
        _step(live, (token,))
    live.restore_conversation(mark)
    oracle.restore(full)
    assert _same(live.state.data, oracle.state.data)
    assert _same(live.pool.snapshot(), oracle.pool.snapshot())
    for token in (23, 24):
        routes: list[list[Any]] = [[], []]
        originals = [ex.dynamic._block_route_fn for ex in (oracle, live)]
        for i, ex in enumerate((oracle, live)):
            original = originals[i]

            def record(*args: Any, _original: Any = original, _i: int = i,
                       _routes: list[list[Any]] = routes, **kwargs: Any) -> Any:
                out = _original(*args, **kwargs)
                _routes[_i].append(out)
                return out

            ex.dynamic._block_route_fn = record
        assert torch.equal(_step(live, (token,)), _step(oracle, (token,)))
        for ex, original in zip((oracle, live), originals, strict=True):
            ex.dynamic._block_route_fn = original
        assert len(routes[0]) == len(routes[1]) == cfg.layers
        for left, right in zip(routes[0], routes[1], strict=True):
            for f in dataclasses.fields(left):
                assert _same(getattr(left, f.name), getattr(right, f.name)), f.name
        assert live.dynamic.resident.snapshot() == oracle.dynamic.resident.snapshot()
        assert _same(live.state.data, oracle.state.data)


def test_terminal_capture_does_not_snapshot_pool_or_lru(monkeypatch: pytest.MonkeyPatch) -> None:
    """terminalはpoolのmassもLRUのtupleも保存しない。"""
    from tests.test_p2t_block import _executor, _toy48

    cfg, model = _toy48()
    ex, res, _ = _executor(model, cfg, capacity=600)
    ex.forward(PREFIX, phase="prefill")
    monkeypatch.setattr(ex.pool, "snapshot", lambda: pytest.fail("pool copied"))
    monkeypatch.setattr(res, "snapshot", lambda: pytest.fail("LRU copied"))
    mark = ex.snapshot_conversation(terminal=True)
    ex.restore_conversation(mark)
    assert not _tensors(mark)


def test_initial_boundary_and_mutated_saved_schema_are_fail_closed() -> None:
    """未作成のstateを作成済みゼロと混同せず、保存側の壊れたsmallを拒否する。"""
    cfg = Geometry.toy()
    ex = _ex(synthetic_model(cfg), cfg)
    zero = ex.snapshot_conversation()
    ex.forward(PREFIX, phase="prefill")
    ex.restore_conversation(zero)
    assert ex.position == 0 and ex.state.data == {}
    ex.forward(PREFIX, phase="prefill")
    mark = ex.snapshot_conversation()
    mark.state.small["gdn.0.S"] = torch.zeros(1)
    before = ex.state.data
    with pytest.raises(BlockError):
        ex.restore_conversation(mark)
    assert ex.state.data is before


def test_terminal_external_lru_mutation_blocks_instead_of_restoring() -> None:
    """terminal後のLRU touchを検出し、古いコピーへの復元をしない。"""
    from tests.test_p2t_block import _executor, _toy48

    cfg, model = _toy48()
    ex, res, _ = _executor(model, cfg, capacity=600)
    ex.forward(PREFIX, phase="prefill")
    terminal = ex.snapshot_conversation(terminal=True)
    res.touch(res.order()[:3])
    before = res.snapshot()
    with pytest.raises(BlockError, match="terminal"):
        ex.restore_conversation(terminal)
    assert res.snapshot() == before


@pytest.mark.parametrize("field", ["kind", "version", "owner", "cfg", "identity"])
def test_registered_handle_metadata_is_validated(field: str) -> None:
    """登録identityだけではなくkind/version/owner/geometry/identityも照合する。"""
    cfg = Geometry.toy()
    ex = _ex(synthetic_model(cfg), cfg)
    ex.forward(PREFIX, phase="prefill")
    mark = ex.snapshot_conversation()
    value = {"kind": "full", "version": 9, "owner": object(), "cfg": dataclasses.replace(cfg, max_tokens=1024),
             "identity": "other"}[field]
    object.__setattr__(mark, field, value)  # schema破損の注入（コピーではなく登録されたhandleを変える）
    before = ex.state.data
    with pytest.raises(BlockError):
        ex.restore_conversation(mark)
    assert ex.state.data is before


@pytest.mark.parametrize("operation", ["begin", "start_turn", "swap", "observe", "restore"])
def test_terminal_external_pool_operations_are_detected(operation: str) -> None:
    """poolの正規操作がforward外で呼ばれてもterminalのコピーは作らずBLOCKする。"""
    cfg = Geometry.toy()
    ex = _ex(synthetic_model(cfg), cfg)
    ex.forward(PREFIX, phase="prefill")
    snap = ex.pool.snapshot()
    terminal = ex.snapshot_conversation(terminal=True)
    if operation == "begin":
        ex.pool.begin("prefill")
    elif operation == "start_turn":
        ex.pool.start_turn(ex.pool.current, ex.pool.decide_decode)
    elif operation == "swap":
        ex.pool.swap_prefill(ex.pool.current)
    elif operation == "observe":
        ex.pool.observe(0, (tuple(0.0 for _ in range(cfg.experts)),))
    else:
        ex.pool.restore(snap)
    with pytest.raises(BlockError, match="terminal"):
        ex.restore_conversation(terminal)


def test_unsupported_backend_has_no_full_fallback() -> None:
    """未宣言の ReferenceBackend 派生は長期印を受けず BLOCK する（段b で torch_device は対応済み、test_h15_3b_torch.py）。"""

    class Undeclared(ReferenceBackend):
        pass

    cfg = Geometry.toy()
    b = Undeclared()
    with pytest.raises(BlockError, match="conversation"):
        b.snapshot_conversation(b.new_state(cfg, "other"), 0)
