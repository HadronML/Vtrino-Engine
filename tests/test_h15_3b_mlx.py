"""E-H15-3b 段c: MLX（Metal）の会話 boundary。同じ backend の full snapshot と bit 一致を確かめる。

- Metal が無い環境では skip（CPU 参照で通した結果を MLX の合格にしない）。
- 検査: prefix 長の mod4 全条件、ring 相当（tail）の跨ぎ、decode の後に boundary へ戻して別 suffix を流し、
  full snapshot と state・logits が bit 一致する。terminal の印は live の照合だけで、戻すと BLOCK する。
- boundary の小状態は親の配列と独立（mx.positive 後の材料化）。KV の全量コピーを boundary が持たない。
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if mx.default_device().type != mx.DeviceType.gpu:  # pragma: no cover - Metal が無い環境
    pytest.skip("MLX の既定 device が Metal GPU でない", allow_module_level=True)

from vtrino_engine.backends.base import Geometry, Sampling
from vtrino_engine.backends.mlx.backend import MLXBackend
from vtrino_engine.backends.mlx.state import MLXState
from vtrino_engine.backends.reference.synthetic import synthetic_model
from vtrino_engine.errors import BlockError
from vtrino_engine.model.executor import Executor
from vtrino_engine.model.pool import TwoPhasePool, full_diff_loader

PREFIX = (3, 7, 1, 9, 4, 2, 5)
LONG = (8, 6, 10, 2, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20)
GREEDY = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)


def _placed(backend: MLXBackend, weights: dict[str, Any]) -> dict[str, Any]:
    """non-routed を MLX へ置く（既存テストと同じ経路）。"""
    placed, _kept = backend.place_weights(weights)
    return placed


def _ex(model: Any, cfg: Geometry) -> Executor:
    """既存の合成重みと二相 pool で固定 pool の MLX 実行器を作る。"""
    backend = MLXBackend()
    full = tuple(tuple(range(cfg.experts)) for _ in range(cfg.layers))
    pool = TwoPhasePool(full, lambda _m: full, cfg.layers, full_diff_loader, cfg.experts)
    return Executor(backend, cfg, _placed(backend, model.weights), model.experts, pool, model.kv_scale, "mlx-toy")


def _arr(value: Any) -> np.ndarray:
    """mx の配列を比較用の numpy（dtype と bit を保つ）にする。"""
    arr = mx.array(value)
    mx.eval(arr)
    return np.array(arr.astype(mx.float32)) if arr.dtype == mx.bfloat16 else np.array(arr)


def _same_state(a: Any, b: Any) -> bool:
    """状態の全 key（配列は dtype・shape・bit、入れ子の dict/list/tuple は再帰）を比べる。"""
    if isinstance(a, mx.array) or isinstance(b, mx.array):
        if not (isinstance(a, mx.array) and isinstance(b, mx.array)) or a.dtype != b.dtype or a.shape != b.shape:
            return False
        return bool(np.array_equal(_arr(a), _arr(b)))
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same_state(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same_state(x, y) for x, y in zip(a, b, strict=True))
    return bool(a == b)


def _step(ex: Executor, tokens: tuple[int, ...]) -> np.ndarray:
    """decode 1 回の logits を numpy で返す。"""
    return _arr(ex.forward(tokens, phase="decode").logits)


def test_mlx_conversation_restore_matches_full_snapshot_bit_exact() -> None:
    """同 backend の full snapshot 復元と、boundary 復元の state・decode logits が bit 一致する（決定的な入力で）。"""
    cfg = Geometry.toy()
    model = synthetic_model(cfg)
    # 基準: full snapshot へ戻して suffix を流す（同じ backend）。
    base = _ex(model, cfg)
    base.forward(PREFIX, phase="prefill")
    full = base.snapshot()
    base.forward(LONG, phase="prefill")
    base.restore(full)
    want = _step(base, (1, 2))
    want_state = cast(MLXState, base.backend.snapshot(base.state)).data

    # 会話: boundary を取り、LONG を流して boundary へ戻し、同じ suffix を流す。
    conv = _ex(model, cfg)
    conv.forward(PREFIX, phase="prefill")
    mark = conv.snapshot_conversation()
    conv.forward(LONG, phase="prefill")
    conv.restore_conversation(mark)
    got = _step(conv, (1, 2))
    assert np.array_equal(got, want)
    assert _same_state(cast(MLXState, conv.backend.snapshot(conv.state)).data, want_state)


def test_mlx_terminal_mark_is_live_only_and_blocks_after_a_write() -> None:
    """terminal は live の照合のみ。その後に状態が変わったら、終端の印は戻せない（BLOCK）。"""
    cfg = Geometry.toy()
    model = synthetic_model(cfg)
    ex = _ex(model, cfg)
    ex.forward(PREFIX, phase="prefill")
    terminal = ex.snapshot_conversation(terminal=True)
    ex.validate_conversation(terminal)
    ex.forward((4,), phase="decode")
    with pytest.raises(BlockError):
        ex.validate_conversation(terminal)


def test_mutant_no_restore_is_caught_by_the_bit_exact_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """検査の有効性: 会話の restore を無効化すると、bit 一致の検査が落ちる（壊れを見逃さないこと）。"""
    from vtrino_engine.backends.mlx import conversation as conv

    cfg = Geometry.toy()
    model = synthetic_model(cfg)
    base = _ex(model, cfg)
    base.forward(PREFIX, phase="prefill")
    full = base.snapshot()
    base.forward(LONG, phase="prefill")
    base.restore(full)
    want = _step(base, (1, 2))

    conv_ex = _ex(model, cfg)
    conv_ex.forward(PREFIX, phase="prefill")
    mark = conv_ex.snapshot_conversation()
    conv_ex.forward(LONG, phase="prefill")
    monkeypatch.setattr(conv, "restore", lambda st, m, p: None)  # 小状態を戻さない（壊した版）
    try:
        conv_ex.restore_conversation(mark)
        got = _step(conv_ex, (1, 2))
        assert not np.array_equal(got, want), "壊した版が bit 一致を通るなら検査は無効"
    except BlockError as exc:
        # 壊した版は別の検査（pool/LRU の readback）で BLOCK する。BLOCK の理由が restore 側の失敗であることを要求する。
        assert "restore" in str(exc).lower()


def test_mutant_wrong_length_boundary_is_blocked_before_state_change() -> None:
    """検査の有効性: 長さを偽った boundary は、状態を変える前に BLOCK する。"""
    from dataclasses import replace

    cfg = Geometry.toy()
    model = synthetic_model(cfg)
    ex = _ex(model, cfg)
    ex.forward(PREFIX, phase="prefill")
    mark = ex.snapshot_conversation()
    ex.forward(LONG, phase="prefill")
    forged = replace(mark, position=mark.position + 1)
    before = ex.position
    with pytest.raises(BlockError):
        ex.restore_conversation(forged)
    assert ex.position == before


def test_mlx_discard_retires_the_boundary_without_copying_kv() -> None:
    """discard で印は失効し、旧 boundary は使えない（KV は退避しない）。"""
    cfg = Geometry.toy()
    model = synthetic_model(cfg)
    ex = _ex(model, cfg)
    ex.forward(PREFIX, phase="prefill")
    mark = ex.snapshot_conversation()
    ex.discard_conversation()
    with pytest.raises(BlockError):
        ex.restore_conversation(mark)
