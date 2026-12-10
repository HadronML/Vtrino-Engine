"""E-H24: GPU で計算する割合を上げる部品（C: PCIe share、A: 入替えの非同期の copy）。

- `pcie_select`: (層, expert) の番号の決定的な選び方（割合どおり、block に依らず同じ）。
- `UvaRegistry`: 登録の帳簿（同じ buffer は 1 回、buffer の解放で登録を外す）。CPU は偽の cudart の関数で見る。
- CUDA（GPU host）: 融合 kernel の address の形（host の pinned の buffer を UVA で読む）が、device の buffer の行の形と同じ値。
  UVA の行の copy（device ↔ host）が同じ bytes。GPU 段の非同期の入替えが、同期の入替えと同じ bytes・同じ表になる。
"""

from __future__ import annotations

import gc
from typing import Any

import numpy as np
import pytest
import torch

from vtrino_engine.backends.torch_device.uva_host import UvaRegistry, pcie_select
from vtrino_engine.errors import BlockError


def test_pcie_select_is_deterministic_and_close_to_the_share() -> None:
    flat = np.arange(48 * 512, dtype=np.int64)
    for share in (0.0, 0.2, 0.35, 1.0):
        a, b = pcie_select(flat, share), pcie_select(flat.copy(), share)
        assert np.array_equal(a, b)
        assert abs(float(a.mean()) - share) < 0.02
    assert not pcie_select(flat, 0.0).any() and pcie_select(flat, 1.0).all()
    # 同じ番号は、他の番号の並びに依らず同じ側
    sub = flat[::7]
    assert np.array_equal(pcie_select(sub, 0.3), pcie_select(flat, 0.3)[::7])
    with pytest.raises(BlockError):
        pcie_select(flat, 1.5)


def test_registry_registers_each_buffer_once_and_unregisters_on_free() -> None:
    calls: list[tuple[str, int, int]] = []
    reg = UvaRegistry(register=lambda a, n, f: calls.append(("reg", a, n)) or 0, unregister=lambda a: calls.append(("unreg", a, 0)) or 0)
    a = np.zeros(4096, dtype=np.uint8)
    b = np.zeros(4096, dtype=np.uint8)
    assert reg.ensure([a, b, a]) == 2
    assert reg.ensure([a]) == 0 and reg.live() == 2
    addr_a = int(a.ctypes.data)
    del a
    gc.collect()
    assert ("unreg", addr_a, 0) in calls and reg.live() == 1
    with pytest.raises(BlockError):
        reg.ensure([np.zeros(16, dtype=np.float32)])  # uint8 の 1 次元だけ
    failing = UvaRegistry(register=lambda a, n, f: 1, unregister=lambda a: 0)
    with pytest.raises(BlockError):
        failing.ensure([b])
    del b


def test_uva_select_marks_worker_gpu_of_and_populates_device_tables() -> None:
    """`_uva_select` が RAM 段から hash で選んだ分だけ gpu_of=2 にし、key/off/glob の表と登録帳簿を作る。"""
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend, _UvaTables
    from vtrino_engine.backends.torch_device.routed_fused import layout_sequential
    from vtrino_engine.routed.dynamic import SlotValues, SourceDynamicResident

    layout = layout_sequential(hidden=64, inter=32)
    nbytes = layout.nbytes
    vals = SlotValues(6)
    bufs: list[np.ndarray] = []
    expected_globs: dict[int, tuple[float, float, float]] = {}
    for s in range(6):
        arr = np.zeros(nbytes, dtype=np.uint8)
        g = (float(s + 1), float(s + 10), float(s + 100))
        for off, val in zip((layout.gate.glob, layout.up.glob, layout.down.glob), g, strict=True):
            arr[off:off + 4] = np.array([val], dtype=np.float32).view(np.uint8)
        vals[s] = arr
        bufs.append(arr)
        expected_globs[s] = g

    backend = TorchDeviceBackend("cpu", fused_routed=False)
    backend.pcie_share = 0.5
    # SourceDynamicResident の isinstance 検査を通す最小の代用
    resident = object.__new__(SourceDynamicResident)
    resident._values = vals
    backend._resident = resident
    backend._fused_layout = lambda: layout  # type: ignore[method-assign]

    reg = UvaRegistry(register=lambda a, n, f: 0, unregister=lambda a: 0)
    keys = 2 * 512
    base = torch.zeros((1, nbytes), dtype=torch.uint8)
    uva = _UvaTables(
        registry=reg, base=base,
        key_dev=torch.full((keys,), -1, dtype=torch.int64),
        off_dev=torch.zeros(keys, dtype=torch.int64),
        glob_dev=torch.zeros((keys, 3), dtype=torch.float32),
        key_host=torch.full((keys,), -1, dtype=torch.int64),
        off_host=torch.zeros(keys, dtype=torch.int64),
        glob_host=torch.zeros((keys, 3), dtype=torch.float32),
        glob_cache={},
    )
    backend._uva = uva
    # flat の 0..5 のうち、0 は GPU 段（除外）、1..5 は RAM 段
    flat = np.array([0, 1, 2, 512 + 3, 512 + 4, 512 + 5], dtype=np.int64)
    slots = np.arange(6, dtype=np.int64)
    is_gpu = np.array([True, False, False, False, False, False], dtype=np.bool_)
    gpu_all = np.zeros(keys, dtype=np.uint8)
    gpu_all[flat] = is_gpu

    backend._uva_select(flat, slots, is_gpu, gpu_all, 512)
    want_sel = (~is_gpu) & pcie_select(flat, 0.5)
    assert want_sel.any()
    assert backend._uva_active is True
    assert uva.selected == int(want_sel.sum())
    assert reg.live() == int(want_sel.sum())
    base_addr = int(base.data_ptr())
    for idx, (k, s) in enumerate(zip(flat.tolist(), slots.tolist(), strict=True)):
        if is_gpu[idx]:
            assert gpu_all[k] == 1 and int(uva.key_dev[k]) == -1
        elif want_sel[idx]:
            assert gpu_all[k] == 2
            assert int(uva.key_dev[k]) == k
            assert int(uva.off_dev[k]) == int(bufs[s].ctypes.data) - base_addr
            assert tuple(float(v) for v in uva.glob_dev[k].tolist()) == expected_globs[s]
        else:
            assert gpu_all[k] == 0 and int(uva.key_dev[k]) == -1 and int(uva.off_dev[k]) == 0
    # 2 回目の呼出しで同じ buffer を二重登録しない
    before = reg.registered
    backend._uva_select(flat, slots, is_gpu, gpu_all, 512)
    assert reg.registered == before and uva.blocks == 2


def test_tier_count_updates_score_and_lru_inside_replay_graph() -> None:
    """E-H24 A: `_tier_count` は graph の再生でも使用回数と lru の最新 block 番号を device 上で更新する。"""
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
    from vtrino_engine.backends.torch_device.op_graphs import OpGraphs, ReplayGraph
    from vtrino_engine.routed.gpu_segment import GpuSegment, TopUtilityPolicy

    backend = TorchDeviceBackend("cpu", fused_routed=False)
    backend._segment = GpuSegment(layers=2, experts=8, capacity=2, policy=TopUtilityPolicy())
    backend.tier_policy = "lru"
    backend._tier_buffers()
    graphs = OpGraphs(torch.device("cpu"), None, factory=ReplayGraph)
    ids = torch.tensor([[1, 3]], dtype=torch.int64)

    def body(t: torch.Tensor) -> tuple[torch.Tensor]:
        backend._tier_count(t, layer=1)
        return (t,)

    # 1 回目 eager（block 0）、2 回目 capture（block 1）、3 回目 replay（block 2）
    for step in range(3):
        backend._tier_forwards = step
        assert backend._tier_now is not None
        backend._tier_now.fill_(step)
        graphs.run(("tier",), body, (ids,))
        assert backend._tier_score is not None and backend._tier_last is not None
        assert float(backend._tier_score[8 + 1]) == float(step + 1)
        assert float(backend._tier_score[8 + 3]) == float(step + 1)
        assert int(backend._tier_last[8 + 1]) == step
        assert int(backend._tier_last[8 + 3]) == step
    assert int(backend._tier_last[8 + 0]) == -1


def test_retier_uva_runs_demote_then_promote_async_and_settle_returns_spare(monkeypatch: pytest.MonkeyPatch) -> None:
    """E-H24 A: 非同期 retier は専用 stream で demote→promote を積み host で待たず、settle_retier で完了待ちと _spare 返却を行う。"""
    from contextlib import contextmanager
    from types import SimpleNamespace

    from tests.test_torch_device_gpu_segment_mirror import _setup

    util = np.zeros((2, 8), dtype=np.float64)
    util[0, 0] = 10.0
    util[0, 1] = 9.0
    resident, mirror, seg, stage = _setup(capacity=2, utility=util, cache=4)
    resident._spare = []  # type: ignore[attr-defined]
    resident.SPARE_MAX = 4  # type: ignore[attr-defined]
    # (0, 0)・(0, 1) は GPU 段、(0, 2) は RAM 段へ配置
    for key in ((0, 0), (0, 1), (0, 2)):
        resident.admit(key)
    s0, s1, s2 = resident.slot_of((0, 0)), resident.slot_of((0, 1)), resident.slot_of((0, 2))
    mirror.settle()
    assert mirror.is_gpu(s0) and mirror.is_gpu(s1) and not mirror.is_gpu(s2)

    events: list[tuple[str, Any]] = []

    class _FakeStream:
        def wait_event(self, ev: Any) -> None:
            events.append(("wait_event", ev))

    fake_stream = _FakeStream()

    class _FakeAsyncLane:
        is_async = True
        stream = fake_stream

        def mark_compute(self) -> str:
            events.append(("mark_compute", None))
            return "compute_ev"

        def mark(self) -> str:
            events.append(("mark_copy", None))
            return "copy_ev"

        def wait(self, ev: Any) -> None:
            events.append(("lane_wait", ev))

        def wait_for_copy(self, ev: Any) -> None:
            events.append(("wait_for_copy", ev))

    stage.lane = _FakeAsyncLane()  # type: ignore[assignment]

    @contextmanager
    def _fake_stream_ctx(s: Any) -> Any:
        events.append(("enter_stream", s is fake_stream))
        yield
        events.append(("exit_stream", s is fake_stream))

    monkeypatch.setattr(torch.cuda, "stream", _fake_stream_ctx)

    # (0, 1) を外し、(0, 2) を GPU 段へ入れる
    seg.adjust(frozenset({(0, 2)}), frozenset({(0, 1)}))
    reg = UvaRegistry(register=lambda a, n, f: 0, unregister=lambda a: 0)
    uva = SimpleNamespace(registry=reg, base=torch.zeros((1, 8), dtype=torch.uint8))
    promoted_buf = resident._values[s2]
    assert isinstance(promoted_buf, np.ndarray)
    expected_demoted = mirror.read(s1).numpy().copy()
    expected_promoted = promoted_buf.copy()

    moved = mirror.retier(uva=uva)
    assert moved == {"promoted": 1, "demoted": 1}
    assert not mirror.is_gpu(s1) and mirror.is_gpu(s2)
    # retier 中に host で lane.wait していない
    assert not any(k == "lane_wait" for k, _ in events)
    # 順序: mark_compute → wait_event → stream 内で DMA copy（bytes が正しく往復）→ mark_copy
    names = [k for k, _ in events]
    assert names == ["mark_compute", "wait_event", "enter_stream", "exit_stream", "mark_copy"]
    assert isinstance(resident._values[s1], np.ndarray) and np.array_equal(resident._values[s1], expected_demoted)
    assert len(resident._spare) == 0  # type: ignore[attr-defined]  # まだ copy 完了前なので返却しない

    mirror.settle()
    assert ("lane_wait", "copy_ev") in events
    assert np.array_equal(mirror.read(s2).numpy(), expected_promoted)
    assert len(resident._spare) == 1 and resident._spare[0] is promoted_buf  # type: ignore[attr-defined]


def test_cli_blocks_invalid_eh24_options(capsys: pytest.CaptureFixture[str]) -> None:
    """E-H24 の CLI flag は前提・範囲が合わなければ起動前に BLOCK（rc=2）する。"""
    from vtrino_engine.cli import main

    cases = [
        (["serve", "--toy", "--backend", "reference", "--pcie-share", "0.3"], "BLOCK --pcie-share"),
        (["serve", "--toy", "--backend", "reference", "--pcie-share", "1.5"], "BLOCK --pcie-share"),
        (["serve", "--toy", "--backend", "reference", "--gpu-tier-swaps", "64"], "BLOCK --gpu-tier-swaps"),
        (["serve", "--toy", "--backend", "reference", "--gpu-tier-policy", "lru"], "BLOCK --gpu-tier-policy"),
    ]
    for argv, want in cases:
        assert main(argv) == 2
        assert want in capsys.readouterr().err


def test_dma_pcie_pairs_stages_active_experts_into_vram_and_runs_vram_kernel(monkeypatch: pytest.MonkeyPatch) -> None:
    """E-H24 C (DMA staging): `_uva_pairs` は graph 外では選択済みの active expert だけを staging へ DMA 転送して VRAM 経路で計算する。"""
    from types import SimpleNamespace

    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend, _UvaTables
    from vtrino_engine.backends.torch_device.routed_fused import layout_sequential

    layout = layout_sequential(hidden=64, inter=32)
    nbytes = layout.nbytes
    b = TorchDeviceBackend("cpu", fused_routed=False)
    b.pcie_share = 0.5
    b.pcie_share_dma = True
    b._uva_active = True
    b._fused_layout = lambda: layout  # type: ignore[method-assign]

    arr2 = np.full(nbytes, 22, dtype=np.uint8)
    arr5 = np.full(nbytes, 55, dtype=np.uint8)
    arr9 = np.full(nbytes, 99, dtype=np.uint8)
    reg = UvaRegistry(register=lambda a, n, f: 0, unregister=lambda a: 0)
    base = torch.zeros((1, nbytes), dtype=torch.uint8)
    b._uva = _UvaTables(
        registry=reg, base=base,
        key_dev=torch.full((1024,), -1, dtype=torch.int64),
        off_dev=torch.zeros(1024, dtype=torch.int64),
        glob_dev=torch.zeros((1024, 3), dtype=torch.float32),
        key_host=torch.full((1024,), -1, dtype=torch.int64),
        off_host=torch.zeros(1024, dtype=torch.int64),
        glob_host=torch.zeros((1024, 3), dtype=torch.float32),
        glob_cache={},
        host_by_layer={0: {2: (arr2, (1.0, 2.0, 3.0)), 5: (arr5, (4.0, 5.0, 6.0)), 9: (arr9, (7.0, 8.0, 9.0))}},
    )
    stage = SimpleNamespace(buffer=torch.zeros((48, nbytes), dtype=torch.uint8))
    monkeypatch.setattr(b, "_device_stage", lambda: stage)
    calls: list[tuple[int, int, tuple[float, ...]]] = []

    def fake_pairs_fn(x: Any, plan: Any, lay: Any, rows: torch.Tensor, globs: torch.Tensor, index: Any = None, **kwargs: Any) -> None:
        assert index is not None
        assert kwargs.get("addr") is None  # UVA ではなく VRAM staging 経路
        calls.append((int(rows.shape[0]), int(plan.blocks), tuple(float(v) for v in globs.reshape(-1).tolist())))

    monkeypatch.setattr(b, "_pairs_fn", lambda: fake_pairs_fn)
    # 層 0 で expert 2・5 は active、expert 9 は未使用
    ids = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7, 8, 10]], dtype=torch.int64)
    rw = torch.full((1, 10), 0.1, dtype=torch.float32)
    b._uva_pairs(torch.zeros((1, 64), dtype=torch.bfloat16), ids, rw, layer=0, pairs=torch.zeros((10, 64), dtype=torch.bfloat16))
    assert len(calls) == 1
    assert calls[0] == (2, 2, (1.0, 2.0, 3.0, 4.0, 5.0, 6.0))
    assert torch.equal(stage.buffer[0], torch.from_numpy(arr2))
    assert torch.equal(stage.buffer[1], torch.from_numpy(arr5))
    assert b._uva.dma_calls == 1 and b._uva.dma_experts == 2


def _need_cuda() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA が無い（GPU host で流す）")
    return torch.device("cuda:0")


@pytest.mark.parametrize("tokens", [1, 4, 8])
def test_cuda_fused_pairs_from_registered_host_buffers_equal_the_device_rows(tokens: int) -> None:
    """address の形（UVA）で読んだ pair が、同じ bytes を device の行に置いて読んだ pair と torch.equal。"""
    from tests.test_torch_device_h10_two_tier_cuda import H, I, _bank
    from vtrino_engine.backends.torch_device.device_plan import device_plan, gpu_only, slot_globals
    from vtrino_engine.backends.torch_device.fused_routed_triton import DEFAULT_TILING, fused_pairs_cuda
    from vtrino_engine.backends.torch_device.routed_fused import layout_sequential, pack_expert_bytes
    from vtrino_engine.backends.torch_device.uva_host import self_test

    dev = _need_cuda()
    x, ids, rw, experts = _bank(230 + tokens, 16, tokens)
    layout = layout_sequential(hidden=H, inter=I)
    keys = sorted(experts)
    packed = {e: pack_expert_bytes(experts[e], layout).numpy() for e in keys}
    width = int(next(iter(packed.values())).shape[0])
    # device の行の経路（基準）
    buffer = torch.zeros((len(keys), width), dtype=torch.uint8)
    slots = torch.full((512,), -1, dtype=torch.int64)
    for row, e in enumerate(keys):
        buffer[row] = torch.from_numpy(packed[e])
        slots[e] = row
    buffer, slots = buffer.to(dev), slots.to(dev)
    xd, rwd = x.to(dev), rw.to(dev).float()
    plan = device_plan(ids.to(dev), rwd, slots)
    want = torch.zeros((tokens * 10, H), dtype=torch.bfloat16, device=dev)
    g = slot_globals(buffer, (layout.gate.glob, layout.up.glob, layout.down.glob))
    fused_pairs_cuda(xd, None, layout, buffer, g, gpu_only(plan, slots), DEFAULT_TILING, out=want, shape=(plan.blocks, tokens))
    # UVA の経路: 番号は expert（層 0）、host の buffer を登録し、基準 tensor からの差を表に
    reg = UvaRegistry()
    base = torch.zeros((1, width), dtype=torch.uint8, pin_memory=True)
    self_test(dev, reg, base)
    hosts = {e: packed[e].copy() for e in keys}
    reg.ensure(list(hosts.values()))
    key_t = torch.full((512,), -1, dtype=torch.int64)
    off_t = torch.zeros(512, dtype=torch.int64)
    glob_t = torch.zeros((512, 3), dtype=torch.float32)
    for e in keys:
        key_t[e] = e
        off_t[e] = int(hosts[e].ctypes.data) - int(base.data_ptr())
        glob_t[e] = torch.from_numpy(np.array([hosts[e][o:o + 4].view(np.float32)[0]
                                                for o in (layout.gate.glob, layout.up.glob, layout.down.glob)]))
    key_d, off_d, glob_d = key_t.to(dev), off_t.to(dev), glob_t.to(dev)
    uplan = device_plan(ids.to(dev), rwd, key_d)
    got = torch.zeros_like(want)
    fused_pairs_cuda(xd, None, layout, base, glob_d, gpu_only(uplan, key_d), DEFAULT_TILING, out=got, shape=(uplan.blocks, tokens),
                     addr=off_d)
    torch.cuda.synchronize()
    assert torch.equal(got, want)


def test_cuda_uva_row_copy_round_trips_the_bytes() -> None:
    from vtrino_engine.backends.torch_device.uva_host import copy_rows_uva

    dev = _need_cuda()
    width = 4096 * 3 + 64
    reg = UvaRegistry()
    base = torch.zeros((1, width), dtype=torch.uint8, pin_memory=True)
    rng = np.random.default_rng(5)
    src = [rng.integers(0, 256, size=width, dtype=np.uint8) for _ in range(5)]
    reg.ensure(src)
    buffer = torch.zeros((8, width), dtype=torch.uint8, device=dev)
    copy_rows_uva(buffer, [6, 1, 3, 0, 7], base, [int(a.ctypes.data) for a in src], to_host=False)
    torch.cuda.synchronize()
    for row, a in zip([6, 1, 3, 0, 7], src, strict=True):
        assert np.array_equal(buffer[row].cpu().numpy(), a)
    back = [np.zeros(width, dtype=np.uint8) for _ in range(2)]
    reg.ensure(back)
    copy_rows_uva(buffer, [3, 7], base, [int(a.ctypes.data) for a in back], to_host=True)
    torch.cuda.synchronize()
    assert np.array_equal(back[0], src[2]) and np.array_equal(back[1], src[4])
