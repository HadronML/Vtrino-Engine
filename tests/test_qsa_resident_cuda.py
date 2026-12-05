"""E-H14 P1: QSA の常駐 buffer の経路の CUDA の検査（GPU host で流す。CUDA が無ければ skip）。

- 実寸法の head（24 q head・2 kv head・256 dim・indexer 4×128・budget 512、hidden だけ縮める）で、今の経路（`qsa_resident=False`、
  参照の qsa_index・kv_append と qsa_attention_heads）と torch.equal。budget を超える文脈（2,048 token 超）まで流す。
- QSA の 4 演算が host と同期しないこと（`torch.cuda.set_sync_debug_mode("error")`）。
- 壊した選択が forward 末の flush で BLOCK になること。
"""

from __future__ import annotations

import dataclasses

import pytest
import torch

from tests.test_qsa_resident import LAYER, assert_same, drive, qsa_snapshot, qsa_weights
from vtrino_engine.backends.base import Geometry
from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
from vtrino_engine.errors import BlockError

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA が無い（GPU host で流す）")
DEV = "cuda:0"
BF = torch.bfloat16


def _cfg(budget: int = 512) -> Geometry:
    return dataclasses.replace(Geometry(), hidden=256, block_budget=budget)


def _backend(resident: bool) -> TorchDeviceBackend:
    # QSA だけを比べる（GDN・HC・graph・融合 routed は使わない。QSA の演算は linear と indexer・attention だけ）
    return TorchDeviceBackend(DEV, gdn_kernel="reference", hc_kernel="torch", cuda_graphs=False, fused_routed=False,
                              qsa_resident=resident)


@needs_cuda
def test_cuda_default_is_resident() -> None:
    """CUDA の既定は常駐の経路（親の決定 2026-11-21）。"""
    assert TorchDeviceBackend(DEV).qsa_resident is True


@needs_cuda
@pytest.mark.parametrize("budget", [512, 16])
def test_cuda_resident_equals_the_current_path(budget: int) -> None:
    """prefill の chunk（budget を超える文脈まで）→ decode → 検証 block の出力と状態が、今の CUDA の経路と torch.equal。"""
    cfg = _cfg(budget)
    w = qsa_weights(cfg, LAYER, seed=31, device=DEV)
    old, new = _backend(False), _backend(True)
    chunks = (1100, 1100, 1, 1, 4, 8, 1, 3) if budget == 512 else (70, 1, 4, 8, 1, 3)
    so, sn = old.new_state(cfg, "o"), new.new_state(cfg, "n")
    got_old = drive(old, so, chunks, cfg, w, seed=32)
    got_new = drive(new, sn, chunks, cfg, w, seed=32)
    for i, (a, b) in enumerate(zip(got_old, got_new, strict=True)):
        assert_same(a, b, f"chunk {i}")
    assert_same(qsa_snapshot(old, so), qsa_snapshot(new, sn), "state")
    assert int(got_new[-1][2][-1, -1]) < sum(chunks)


@needs_cuda
@pytest.mark.parametrize("block", [1, 8])
def test_cuda_resident_qsa_ops_do_not_synchronize(block: int) -> None:
    """常駐の経路の QSA の 4 演算は host と同期しない（warm の後、sync debug mode を error にして通る）。"""
    cfg = _cfg()
    w = qsa_weights(cfg, LAYER, seed=33, device=DEV)
    b = _backend(True)
    st = b.new_state(cfg, "s")
    drive(b, st, (3000, block), cfg, w, seed=34)  # 容量の確保・indexer の行列の準備・compile は warm で済ませる
    pos = 3000 + block
    gen = torch.Generator().manual_seed(35)
    x = (torch.randn(block, cfg.hidden, generator=gen) * 0.5).to(BF).to(DEV)
    positions = tuple(range(pos, pos + block))
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        q, k, v, gate = b.qsa_project(x, w, LAYER, positions, cfg)
        b.kv_append(st, LAYER, k, v, k_scale=0.0625)
        sel = b.qsa_index(x, w, st, LAYER, positions, cfg)
        b.qsa_attention(q, gate, sel, st, LAYER, positions, cfg)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    b.finite_flush()


@needs_cuda
def test_cuda_corrupted_selection_blocks_at_the_flush() -> None:
    """backend が出した選択を壊すと（範囲外の ID）、attention は範囲内で計算し、forward 末の flush で BLOCK する。"""
    cfg = _cfg()
    w = qsa_weights(cfg, LAYER, seed=36, device=DEV)
    b = _backend(True)
    st = b.new_state(cfg, "c")
    drive(b, st, (40,), cfg, w, seed=37)
    x = torch.zeros(1, cfg.hidden, dtype=BF, device=DEV)
    q, k, v, gate = b.qsa_project(x, w, LAYER, (40,), cfg)
    b.kv_append(st, LAYER, k, v, k_scale=0.0625)
    sel = b.qsa_index(x, w, st, LAYER, (40,), cfg)
    sel[0, 0] = 10 ** 6
    b.qsa_attention(q, gate, sel, st, LAYER, (40,), cfg)
    with pytest.raises(BlockError, match="QSA selection invariant"):
        b.finite_flush()


def _backend_kv_host(kv_host: bool) -> TorchDeviceBackend:
    return TorchDeviceBackend(DEV, gdn_kernel="reference", hc_kernel="torch", cuda_graphs=False, fused_routed=False,
                              qsa_resident=True, kv_host=kv_host)


@needs_cuda
@pytest.mark.parametrize("budget", [512, 16])
def test_cuda_kv_in_pinned_host_ram_equals_kv_on_the_device(budget: int) -> None:
    """E-H19 7: KV の code を pinned の host RAM に置いた経路（kv_placement=ram_pinned）が、device に置く経路と torch.equal。

    prefill の chunk（budget を超える文脈まで）→ decode → 検証 block。host の buffer が pinned で、圧縮 key は device。
    """
    cfg = _cfg(budget)
    w = qsa_weights(cfg, LAYER, seed=41, device=DEV)
    dev, host = _backend_kv_host(False), _backend_kv_host(True)
    chunks = (1100, 1100, 1, 1, 4, 8, 1, 3) if budget == 512 else (70, 1, 4, 8, 1, 3)
    sd, sh = dev.new_state(cfg, "d"), host.new_state(cfg, "h")
    got_dev = drive(dev, sd, chunks, cfg, w, seed=42)
    got_host = drive(host, sh, chunks, cfg, w, seed=42)
    for i, (a, b) in enumerate(zip(got_dev, got_host, strict=True)):
        assert_same(a, b, f"chunk {i}")
    assert_same(qsa_snapshot(dev, sd), qsa_snapshot(host, sh), "state")
    assert host._qsa is not None
    bufs = host._qsa.bufs[LAYER]
    assert bufs.k.device.type == "cpu" and bufs.k.is_pinned() and bufs.groups.device.type == "cuda"


@needs_cuda
def test_cuda_engine_kv_in_pinned_host_ram_runs_the_conversation_path(tmp_path: object) -> None:
    """E-H19 7（E-H18 実機で見つけた退行の回帰）: Engine → CUDA の TorchDeviceBackend（常駐 QSA）→ 2 turn
    （2 turn 目は splice、会話の boundary の capture・validate・restore を通る）で、KV を pinned の host RAM に置いても
    token 列と routed の出力が device に置く場合と一致する。実機では boundary の検査が kv.* を device に要求して BLOCK した。"""
    from pathlib import Path

    from tests.test_reference_loader import _write_distribution
    from tests.test_torch_device_two_tier_engine import BUDGET, _run
    from vtrino_engine.engine import toy_geometry

    root = Path(str(tmp_path))
    _, sha = _write_distribution(root, toy_geometry(), budget=BUDGET)

    def backend(kv_host: bool) -> TorchDeviceBackend:
        # toy の寸法は融合 kernel・FLA の制約（64 の倍数）に合わないので、他の CUDA の検査と同じく参照の kernel を使う
        # 2 段 cache の GPU 段は融合 kernel を使うので、ここは routed を CPU の参照で通す（見たいのは QSA の KV と会話の経路）
        return TorchDeviceBackend(DEV, qsa_resident=True, kv_host=kv_host,
                                  gdn_kernel="reference", hc_kernel="torch", fused_routed=False)

    dev_tokens, dev_outs, _ = _run(root, sha, backend(False))
    host_tokens, host_outs, eng = _run(root, sha, backend(True))
    assert host_tokens == dev_tokens
    assert len(host_outs) == len(dev_outs) > 0
    for a, b in zip(host_outs, dev_outs, strict=True):
        assert torch.equal(a.cpu().view(torch.int16), b.cpu().view(torch.int16))
    be = eng.backend
    assert isinstance(be, TorchDeviceBackend) and be.kv_host and be._qsa is not None and be._qsa.kv_device.type == "cpu"
