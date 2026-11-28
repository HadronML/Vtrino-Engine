"""E-H14 P1: QSA の常駐 buffer の経路（`qsa_resident=True`）が、今の経路（`False`）と bit 一致することの検査（CPU）。

- 比べる相手は同じ `TorchDeviceBackend("cpu")` の今の経路（参照の `qsa_index`・`kv_append`・`qsa_attention`）。値は torch.equal、
  状態は full の snapshot（参照の形: `kv.{l}.*`・`idx.{l}`）を key ごとに比べる。
- 常駐の経路は KV・圧縮 key を層ごとの常駐 buffer に置き、shape を決める整数（各行の group 数・選択数）は位置から host で数える
  （device の値を host へ読まない）。行ごとの式・shape は今と同じ。
- CPU の `TorchDeviceBackend` の既定は今の経路（新しい経路は明示の時だけ、親の決定 2026-11-21）。
"""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest
import torch
from torch import Tensor

from vtrino_engine.backends.base import Geometry
from vtrino_engine.backends.reference import ReferenceBackend
from vtrino_engine.backends.reference.state import RefState
from vtrino_engine.backends.reference.synthetic import _fp8_block, synthetic_model
from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
from vtrino_engine.errors import BlockError
from vtrino_engine.model import Executor, TwoPhasePool, full_diff_loader

BF = torch.bfloat16
LAYER = 3


def qsa_weights(cfg: Geometry, layer: int, seed: int, *, fp8_indexer: bool = True, device: str = "cpu") -> dict[str, Tensor]:
    """1 つの QSA 層の重み（BF16。indexer の射影は既定で FP8 block128＋2 冪の BF16 scale、配布の形）。"""
    gen = torch.Generator().manual_seed(seed)
    p = f"layers.{layer}.self_attn."
    qh, kvh, d, ih, idim, hid = cfg.query_heads, cfg.kv_heads, cfg.head_dim, cfg.index_heads, cfg.index_dim, cfg.hidden

    def rnd(*shape: int, scale: float = 0.05) -> Tensor:
        return (torch.randn(*shape, generator=gen) * scale).to(BF)

    w = {p + "q_proj.weight": rnd(qh * 2 * d, hid), p + "k_proj.weight": rnd(kvh * d, hid),
         p + "v_proj.weight": rnd(kvh * d, hid), p + "q_norm.weight": rnd(d, scale=0.1), p + "k_norm.weight": rnd(d, scale=0.1),
         p + "indexer.q_layernorm.weight": rnd(idim, scale=0.1), p + "indexer.k_layernorm.weight": rnd(idim, scale=0.1)}
    name = p + "indexer.index_qk_proj.weight"
    if fp8_indexer:
        import numpy as np

        codes, scale = _fp8_block(np.random.default_rng(seed), (ih * idim + idim, hid), 0.05)
        w[name], w[name + ".scale"] = codes, scale
    else:
        w[name] = rnd(ih * idim + idim, hid)
    return {k: v.to(device) for k, v in w.items()}


def drive(b: Any, st: RefState, chunks: tuple[int, ...], cfg: Geometry, w: dict[str, Tensor], *, start: int = 0,
          seed: int = 0, layer: int = LAYER, scale: float = 0.0625) -> list[tuple[Tensor, ...]]:
    """QSA の 4 演算（executor の並び: project → kv_append → index → attention）を chunk ごとに流す。"""
    gen = torch.Generator().manual_seed(seed)
    dev = b.device
    pos, outs = start, []
    for n in chunks:
        x = (torch.randn(n, cfg.hidden, generator=gen) * 0.5).to(BF).to(dev)
        positions = tuple(range(pos, pos + n))
        q, k, v, gate = b.qsa_project(x, w, layer, positions, cfg)
        b.kv_append(st, layer, k, v, k_scale=scale)
        sel = b.qsa_index(x, w, st, layer, positions, cfg)
        core = b.qsa_attention(q, gate, sel, st, layer, positions, cfg)
        if hasattr(b, "finite_flush"):
            b.finite_flush()
        outs.append((q.clone(), k.clone(), sel.clone(), core.clone()))
        pos += n
    return outs


def assert_same(a: Any, b: Any, where: str = "") -> None:
    """tensor は dtype・shape・値の完全一致、dict・tuple・list は再帰、それ以外は ==。"""
    if isinstance(a, Tensor) or isinstance(b, Tensor):
        assert isinstance(a, Tensor) and isinstance(b, Tensor), where
        assert a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.cpu(), b.cpu()), where
    elif isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b), (where, sorted(set(a) ^ set(b)))
        for key in a:
            assert_same(a[key], b[key], f"{where}.{key}")
    elif isinstance(a, (tuple, list)):
        assert isinstance(b, (tuple, list)) and len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            assert_same(x, y, f"{where}[{i}]")
    else:
        assert a == b, (where, a, b)


def qsa_snapshot(b: Any, st: RefState, layer: int = LAYER) -> dict[str, Any]:
    """full の snapshot の QSA の部分（参照の形）。"""
    data = b.snapshot(st).data
    return {k: v for k, v in data.items() if k.startswith((f"kv.{layer}.", f"idx.{layer}"))}


def geometries() -> list[Geometry]:
    toy = Geometry.toy()
    return [toy, dataclasses.replace(toy, hidden=32, query_heads=4, kv_heads=2, head_dim=32, rotary_dim=8, index_heads=4,
                                     index_dim=16, block_budget=6)]


@pytest.mark.parametrize("cfg", geometries(), ids=["toy", "wider"])
def test_resident_qsa_equals_the_current_path_bit_for_bit(cfg: Geometry) -> None:
    """prefill の chunk → decode の 1 token → 検証 block（4・8）を混ぜ、出力（q・k・選択・attention）と状態が今の経路と torch.equal。

    budget を超える group 数（選択が部分集合になる）まで流す。容量の単位を小さくして伸長も跨がせる。
    """
    w = qsa_weights(cfg, LAYER, seed=1)
    old = TorchDeviceBackend("cpu")
    new = TorchDeviceBackend("cpu", qsa_resident=True, qsa_capacity_step=16)
    assert old.qsa_resident is False and new.qsa_resident is True
    chunks = (7, 1, 1, 4, 8, 1, 3, 13, 1, 8, 2, 1)
    st_old, st_new = old.new_state(cfg, "a"), new.new_state(cfg, "a")
    got_old = drive(old, st_old, chunks, cfg, w)
    got_new = drive(new, st_new, chunks, cfg, w)
    for i, (a, b) in enumerate(zip(got_old, got_new, strict=True)):
        assert_same(a, b, f"chunk {i}")
    assert_same(qsa_snapshot(old, st_old), qsa_snapshot(new, st_new), "state")
    assert int(got_new[-1][2][-1, -1]) < sum(chunks)  # budget を超え、選択が部分集合になっている


def test_reference_format_state_continues_identically_from_an_unaligned_start() -> None:
    """今の経路が作った状態（区間の終わりが 4 の倍数でない、未完の group あり）を新しい経路が引き継ぎ、続きが今の経路と一致する。

    KV 再利用の会話の新しい区間（位置 mod 4 = 1・2・3 から始まる）を模す。
    """
    cfg = geometries()[1]
    w = qsa_weights(cfg, LAYER, seed=2)
    for first in (5, 6, 7, 9):
        old = TorchDeviceBackend("cpu")
        new = TorchDeviceBackend("cpu", qsa_resident=True)
        st_a, st_b = old.new_state(cfg, "a"), old.new_state(cfg, "b")
        drive(old, st_a, (first,), cfg, w, seed=3)
        drive(old, st_b, (first,), cfg, w, seed=3)
        rest = (3, 1, 8, 2)
        want = drive(old, st_a, rest, cfg, w, start=first, seed=4)
        got = drive(new, st_b, rest, cfg, w, start=first, seed=4)
        for i, (a, b) in enumerate(zip(want, got, strict=True)):
            assert_same(a, b, f"first={first} chunk {i}")
        assert_same(qsa_snapshot(old, st_a), qsa_snapshot(new, st_b), f"first={first}")


@pytest.mark.parametrize("block", [4, 8])
def test_verify_block_equals_token_by_token_decode_for_qsa(block: int) -> None:
    """検証 block（B 行を 1 回）と、同じ入力を 1 行ずつ流した結果（出力・状態）が torch.equal（行ごとの式で batch に依らない）。"""
    cfg = geometries()[1]
    w = qsa_weights(cfg, LAYER, seed=5)
    b = TorchDeviceBackend("cpu", qsa_resident=True)
    st_block, st_step = b.new_state(cfg, "blk"), b.new_state(cfg, "step")
    drive(b, st_block, (11,), cfg, w, seed=6)
    drive(b, st_step, (11,), cfg, w, seed=6)
    gen = torch.Generator().manual_seed(7)
    x = (torch.randn(block, cfg.hidden, generator=gen) * 0.5).to(BF)
    positions = tuple(range(11, 11 + block))

    def one(st: RefState, rows: slice, pos: tuple[int, ...]) -> tuple[Tensor, Tensor]:
        q, k, v, gate = b.qsa_project(x[rows], w, LAYER, pos, cfg)
        b.kv_append(st, LAYER, k, v, k_scale=0.0625)
        sel = b.qsa_index(x[rows], w, st, LAYER, pos, cfg)
        return sel.clone(), b.qsa_attention(q, gate, sel, st, LAYER, pos, cfg).clone()

    sel_b, core_b = one(st_block, slice(0, block), positions)
    steps = [one(st_step, slice(i, i + 1), (positions[i],)) for i in range(block)]
    assert torch.equal(sel_b, torch.cat([s for s, _ in steps]))
    assert torch.equal(core_b, torch.cat([c for _, c in steps]))
    assert_same(qsa_snapshot(b, st_block), qsa_snapshot(b, st_step), "state")


def test_light_checkpoint_rolls_back_by_length_without_copy() -> None:
    """軽い checkpoint は値を複製しない（buffer は同じ object、bytes は増えない）。巻戻しの後の続きは、巻き戻さずに流した結果と一致する。

    開いた group の行（ring の slot）を上書きする長い forward（開いた行 3 個＋10 行 → 位置 mod 12 が重なる）の後の restore_light は
    BLOCK（黙って壊れた値に戻さない）。kv_truncate の後に length 未満の行を書き直した後の restore_light も BLOCK。
    """
    cfg = geometries()[1]
    w = qsa_weights(cfg, LAYER, seed=8)
    b = TorchDeviceBackend("cpu", qsa_resident=True)
    b_ref = TorchDeviceBackend("cpu", qsa_resident=True)  # 比べる相手は別の backend（同じ buffer の持ち主の切替えを混ぜない）
    st, ref_st = b.new_state(cfg, "s"), b_ref.new_state(cfg, "r")
    drive(b, st, (7,), cfg, w, seed=9)  # 位置 4..6 が開いた group（3 行）
    drive(b_ref, ref_st, (7,), cfg, w, seed=9)
    bytes_before = b.state_bytes(st)
    view_before = st.data[f"qsa.{LAYER}"]
    ck = b.snapshot_light(st)
    assert b.state_bytes(st) == bytes_before
    assert ck.data[f"qsa.{LAYER}"] is view_before  # 値を写さない（同じ view）
    drive(b, st, (8,), cfg, w, start=7, seed=10)  # 検証 block（棄却される）
    b.restore_light(st, ck)
    want = drive(b_ref, ref_st, (2, 1), cfg, w, start=7, seed=11)
    got = drive(b, st, (2, 1), cfg, w, start=7, seed=11)
    for i, (x, y) in enumerate(zip(want, got, strict=True)):
        assert_same(x, y, f"chunk {i}")
    assert_same(qsa_snapshot(b_ref, ref_st), qsa_snapshot(b, st), "state")
    # 開いた行を上書きする長い forward の後は BLOCK
    st2 = b.new_state(cfg, "s2")
    drive(b, st2, (7,), cfg, w, seed=9)
    ck2 = b.snapshot_light(st2)
    drive(b, st2, (10,), cfg, w, start=7, seed=12)
    with pytest.raises(BlockError, match="stale"):
        b.restore_light(st2, ck2)


def test_light_checkpoint_after_truncate_and_rewrite_is_stale() -> None:
    """kv_truncate で length を縮め、その位置へ書き直した後に、より長い時点の軽い checkpoint へ戻すと BLOCK。"""
    cfg = geometries()[1]
    w = qsa_weights(cfg, LAYER, seed=13)
    b = TorchDeviceBackend("cpu", qsa_resident=True)
    st = b.new_state(cfg, "t")
    drive(b, st, (8,), cfg, w, seed=14)
    ck = b.snapshot_light(st)
    b.kv_truncate(st, LAYER, 5)
    k = torch.zeros(1, cfg.kv_heads, cfg.head_dim, dtype=BF)
    b.kv_append(st, LAYER, k, k, k_scale=0.0625)
    with pytest.raises(BlockError, match="stale"):
        b.restore_light(st, ck)


def test_full_snapshot_copies_only_the_live_rows() -> None:
    """full の snapshot は length の行だけを参照の形で写す（容量の全体を写さない）。restore の後の続きは一致する。"""
    cfg = geometries()[1]
    w = qsa_weights(cfg, LAYER, seed=15)
    b = TorchDeviceBackend("cpu", qsa_resident=True, qsa_capacity_step=64)
    b_ref = TorchDeviceBackend("cpu", qsa_resident=True, qsa_capacity_step=64)
    st, ref_st = b.new_state(cfg, "s"), b_ref.new_state(cfg, "r")
    drive(b, st, (10,), cfg, w, seed=16)
    drive(b_ref, ref_st, (10,), cfg, w, seed=16)
    ck = b.snapshot(st)
    assert ck.data[f"kv.{LAYER}.k"].shape[0] == 10
    assert ck.data[f"idx.{LAYER}"]["groups"].shape[0] == 2 and ck.data[f"idx.{LAYER}"]["tail_pos"] == (8, 9)
    assert f"qsa.{LAYER}" not in ck.data
    drive(b, st, (5,), cfg, w, start=10, seed=17)
    b.restore(st, ck)
    want = drive(b_ref, ref_st, (3, 1), cfg, w, start=10, seed=18)
    got = drive(b, st, (3, 1), cfg, w, start=10, seed=18)
    for i, (x, y) in enumerate(zip(want, got, strict=True)):
        assert_same(x, y, f"chunk {i}")
    live = b.state_bytes(st)
    view = st.data[f"qsa.{LAYER}"]
    assert view.bufs.capacity == 64 and live < view.bufs.nbytes()  # 生きている bytes（length 比例）を数える


def test_holder_switch_between_two_states() -> None:
    """2 つの state を交互に流しても、それぞれを今の経路で単独に流した値と一致する（持ち主の切替えで値を写して返す）。"""
    cfg = geometries()[1]
    w = qsa_weights(cfg, LAYER, seed=19)
    old = TorchDeviceBackend("cpu")
    new = TorchDeviceBackend("cpu", qsa_resident=True)
    sa, sb = new.new_state(cfg, "a"), new.new_state(cfg, "b")
    ra, rb = old.new_state(cfg, "a"), old.new_state(cfg, "b")
    pos_a = pos_b = 0
    for i, (na, nb) in enumerate(((5, 3), (1, 8), (4, 1), (2, 2))):
        assert_same(drive(old, ra, (na,), cfg, w, start=pos_a, seed=100 + i), drive(new, sa, (na,), cfg, w, start=pos_a, seed=100 + i))
        assert_same(drive(old, rb, (nb,), cfg, w, start=pos_b, seed=200 + i), drive(new, sb, (nb,), cfg, w, start=pos_b, seed=200 + i))
        pos_a, pos_b = pos_a + na, pos_b + nb
    assert_same(qsa_snapshot(old, ra), qsa_snapshot(new, sa))
    assert_same(qsa_snapshot(old, rb), qsa_snapshot(new, sb))


def test_positions_must_be_contiguous() -> None:
    """indexer の位置は今の長さから連続でなければ BLOCK（最初の chunk は位置 0 から、参照と同じ ValueError）。"""
    cfg = geometries()[1]
    w = qsa_weights(cfg, LAYER, seed=20)
    b = TorchDeviceBackend("cpu", qsa_resident=True)
    st = b.new_state(cfg, "p")
    x = torch.zeros(2, cfg.hidden, dtype=BF)
    with pytest.raises(ValueError, match="first chunk"):
        b.qsa_index(x, w, st, LAYER, (3, 4), cfg)
    drive(b, st, (4,), cfg, w)
    with pytest.raises(BlockError, match="contiguous"):
        b.qsa_index(x, w, st, LAYER, (6, 7), cfg)


def test_foreign_selection_is_still_validated() -> None:
    """外から渡した選択（backend が出していない packed）は今の検査のまま（重複・未来参照は ValueError）。正しい選択は今の経路と一致。"""
    cfg = geometries()[1]
    w = qsa_weights(cfg, LAYER, seed=21)
    old = TorchDeviceBackend("cpu")
    new = TorchDeviceBackend("cpu", qsa_resident=True)
    so, sn = old.new_state(cfg, "o"), new.new_state(cfg, "n")
    drive(old, so, (9,), cfg, w, seed=22)
    drive(new, sn, (9,), cfg, w, seed=22)
    width = cfg.block_budget * 4 + 4
    sel = torch.full((1, width), -1, dtype=torch.int32)
    sel[0, :5] = torch.tensor([0, 2, 4, 6, 8], dtype=torch.int32)
    sel[0, -1] = 5
    gen = torch.Generator().manual_seed(23)
    q = torch.randn(1, cfg.query_heads, cfg.head_dim, generator=gen).to(BF)
    gate = torch.randn(1, cfg.query_heads, cfg.head_dim, generator=gen).to(BF)
    assert torch.equal(old.qsa_attention(q, gate, sel, so, LAYER, (8,), cfg), new.qsa_attention(q, gate, sel, sn, LAYER, (8,), cfg))
    bad = sel.clone()
    bad[0, 1] = 0
    with pytest.raises(ValueError, match="duplicate"):
        new.qsa_attention(q, gate, bad, sn, LAYER, (8,), cfg)
    future = sel.clone()
    future[0, 4] = 9
    with pytest.raises(ValueError, match="future"):
        new.qsa_attention(q, gate, future, sn, LAYER, (8,), cfg)


def test_corrupted_own_selection_blocks() -> None:
    """backend が出した選択を後から壊すと（範囲外の ID）、gather は範囲内に留め、選択の不変条件の違反として BLOCK する（CPU は即時）。"""
    cfg = geometries()[1]
    w = qsa_weights(cfg, LAYER, seed=24)
    b = TorchDeviceBackend("cpu", qsa_resident=True)
    st = b.new_state(cfg, "c")
    drive(b, st, (9,), cfg, w, seed=25)
    x = torch.zeros(1, cfg.hidden, dtype=BF)
    q, k, v, gate = b.qsa_project(x, w, LAYER, (9,), cfg)
    b.kv_append(st, LAYER, k, v, k_scale=0.0625)
    sel = b.qsa_index(x, w, st, LAYER, (9,), cfg)
    sel[0, 0] = 10 ** 6
    with pytest.raises(BlockError, match="QSA selection invariant"):
        b.qsa_attention(q, gate, sel, st, LAYER, (9,), cfg)


def test_indexer_matrix_is_prepared_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """indexer の射影の行列（FP8 の展開と BF16 厳密性の検査）は 1 回だけ作り、forward ごとに作り直さない。"""
    from vtrino_engine.backends.torch_device import qsa_resident

    cfg = geometries()[1]
    w = qsa_weights(cfg, LAYER, seed=26)
    calls: list[str] = []
    real = qsa_resident.dense_matrix

    def counting(weights: Any, name: str, device: Any = None) -> Tensor:
        calls.append(name)
        return real(weights, name, device)

    monkeypatch.setattr(qsa_resident, "dense_matrix", counting)
    b = TorchDeviceBackend("cpu", qsa_resident=True)
    st = b.new_state(cfg, "i")
    drive(b, st, (5, 1, 1, 4), cfg, w, seed=27)
    assert calls == [f"layers.{LAYER}.self_attn.indexer.index_qk_proj.weight"]


class _RefRouted(TorchDeviceBackend):
    """routed は参照の式（QSA の比較に routed の常駐を持ち込まない）。"""

    routed_moe = ReferenceBackend.routed_moe  # type: ignore[assignment]


def test_executor_logits_and_checkpoints_equal_the_current_path() -> None:
    """Executor（toy・4 層）の prefill → decode → snapshot・restore → decode の logits が今の経路と torch.equal。"""
    cfg = Geometry.toy()
    model = synthetic_model(cfg)
    full = tuple(tuple(range(cfg.experts)) for _ in range(cfg.layers))

    def executor(b: Any) -> Executor:
        pool = TwoPhasePool(full, lambda _m: full, cfg.layers, full_diff_loader, cfg.experts)
        return Executor(b, cfg, model.weights, model.experts, pool, model.kv_scale, "toy")

    old, new = executor(_RefRouted("cpu")), executor(_RefRouted("cpu", qsa_resident=True))
    for ex in (old, new):
        ex.forward((3, 7, 1, 9, 4, 2, 6), phase="prefill")
    outs: dict[int, list[Tensor]] = {0: [], 1: []}
    for i, ex in enumerate((old, new)):
        outs[i].append(ex.forward((5,), phase="decode").logits)
        ck = ex.snapshot()
        outs[i].append(ex.forward((8, 1), phase="decode").logits)
        ex.restore(ck)
        outs[i].append(ex.forward((8, 1), phase="decode").logits)
        outs[i].append(ex.forward((2,), phase="decode").logits)
    for a, b in zip(outs[0], outs[1], strict=True):
        assert torch.equal(a, b)
