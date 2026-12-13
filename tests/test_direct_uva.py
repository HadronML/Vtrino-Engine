"""Direct-UVA（共有 pinned `/dev/shm` 表＋GPU 直接計画・コピー）と QSA `ram_pinned` KV 事前確保の単体検査。"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch

from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
from vtrino_engine.backends.torch_device.direct_uva import (
    EXPERTS,
    SharedPinnedExperts,
    _drop_routed_page_cache,
    align16,
    direct_uva_plan_cpu,
)
from vtrino_engine.backends.torch_device.qsa_resident import CAPACITY_STEP, KV_HOST_CAPACITY_STEP
from vtrino_engine.backends.torch_device.routed_fused import Layout, Proj
from vtrino_engine.routed.dynamic import SourceDynamicResident
from vtrino_engine.routed.shared_slot import SharedStore


@dataclass(frozen=True)
class _FakeRecord:
    file: str
    offset: int
    size: int


class _FakeExpertSource:
    """テスト用の合成 ExpertSource（非 16B 整列の expert_bytes と既知 FP32 global を生成）。"""

    def __init__(self, layers: int, experts: int, expert_bytes: int, layout: Layout) -> None:
        self.layers = layers
        self.experts = experts
        self.expert_bytes = expert_bytes
        self.layout = layout
        self.read_calls = 0

    def record(self, layer: int, expert: int) -> _FakeRecord:
        return _FakeRecord(file=f"routed/layer-{layer:03d}.safetensors", offset=expert * self.expert_bytes, size=self.expert_bytes)

    def make_bytes(self, layer: int, expert: int) -> np.ndarray:
        buf = np.empty(self.expert_bytes, dtype=np.uint8)
        seed = (layer * 521 + expert * 17) & 0xFF
        buf[:] = (np.arange(self.expert_bytes, dtype=np.uint32) + seed) & 0xFF
        globs = (
            float(layer + 1) + float(expert) * 0.001,
            float(layer + 10) + float(expert) * 0.002,
            float(layer + 20) + float(expert) * 0.003,
        )
        for off, val in zip((self.layout.gate.glob, self.layout.up.glob, self.layout.down.glob), globs, strict=True):
            buf[off:off + 4] = np.frombuffer(struct.pack("<f", val), dtype=np.uint8)
        return buf

    def read_into(self, layer: int, expert: int, dst: np.ndarray) -> None:
        self.read_calls += 1
        dst[:] = self.make_bytes(layer, expert)


def _toy_layout(expert_bytes: int = 44) -> Layout:
    """非 16B 整列（44 % 16 == 12）の検査用 Layout（global オフセット 0, 16, 32）。"""
    return Layout(
        hidden=16,
        inter=16,
        nbytes=expert_bytes,
        gate=Proj(data=4, scale=12, glob=0, out_dim=16, in_dim=16),
        up=Proj(data=20, scale=28, glob=16, out_dim=16, in_dim=16),
        down=Proj(data=36, scale=40, glob=32, out_dim=16, in_dim=16),
    )


def test_align16() -> None:
    assert align16(2_764_812) == 2_764_816
    assert align16(44) == 48
    assert align16(16) == 16
    assert align16(1) == 16


def test_shared_pinned_experts_build_and_reuse(tmp_path: Path) -> None:
    layout = _toy_layout(44)
    src = _FakeExpertSource(layers=2, experts=16, expert_bytes=44, layout=layout)

    first = SharedPinnedExperts(
        device=torch.device("cpu"),
        layers=2,
        experts=16,
        expert_bytes=44,
        layout=layout,
        source=src,
        shm_dir=tmp_path,
        pin_cuda=False,
        workers=2,
    )
    try:
        assert first.reused is False
        assert first.shm_stride == 48
        assert first.total_bytes == 2 * 16 * 48
        assert first.data_path.is_file()
        assert first.ready_path.is_file()
        assert src.read_calls == 32

        for lay in range(2):
            for exp in range(16):
                view = first.view(lay, exp)
                expect = src.make_bytes(lay, exp)
                assert view.shape == (44,)
                assert view.dtype == np.uint8
                assert not view.flags.writeable
                assert view.base is not None
                assert np.array_equal(view, expect)
                assert first.host_ptr(lay, exp) == first.shm_ptr + (lay * 16 + exp) * 48
                g_row = first.all_globals[lay * 16 + exp].numpy()
                assert np.allclose(
                    g_row,
                    [lay + 1 + exp * 0.001, lay + 10 + exp * 0.002, lay + 20 + exp * 0.003],
                    rtol=0.0,
                    atol=1e-6,
                )
    finally:
        first.close()

    # 2 つ目のインスタンスは既存 `.ready` 表を 0 読み込みで再利用する
    reads_before = src.read_calls
    second = SharedPinnedExperts(
        device=torch.device("cpu"),
        layers=2,
        experts=16,
        expert_bytes=44,
        layout=layout,
        source=src,
        shm_dir=tmp_path,
        pin_cuda=False,
        workers=2,
    )
    try:
        assert second.reused is True
        assert src.read_calls == reads_before
        assert np.array_equal(second.view(1, 15), src.make_bytes(1, 15))
    finally:
        second.close()
    assert first.data_path.is_file()


def test_direct_view_hook_bypasses_file_reads(tmp_path: Path) -> None:
    layout = _toy_layout(44)
    src = _FakeExpertSource(layers=2, experts=16, expert_bytes=44, layout=layout)
    shared = SharedPinnedExperts(
        device=torch.device("cpu"),
        layers=2,
        experts=16,
        expert_bytes=44,
        layout=layout,
        source=src,
        shm_dir=tmp_path,
        pin_cuda=False,
        workers=2,
    )
    try:
        store = SharedStore(slots=20, layers=2, experts=16, min_k=4, reserve=4)
        res = SourceDynamicResident(src, store, read_workers=2)  # type: ignore[arg-type]
        res._direct_view_fn = shared.view
        reads_before = src.read_calls

        v_single = res._read(1, 7)
        assert np.array_equal(v_single, src.make_bytes(1, 7))
        assert not v_single.flags.writeable

        vals = res._read_values([(0, 1), (1, 14)])
        assert np.array_equal(vals[0], src.make_bytes(0, 1))
        assert np.array_equal(vals[1], src.make_bytes(1, 14))

        wait_fn, cancel_fn = res._begin_read_values_async([(0, 3), (1, 5)])
        vals_async = wait_fn()
        cancel_fn()
        assert np.array_equal(vals_async[0], src.make_bytes(0, 3))
        assert np.array_equal(vals_async[1], src.make_bytes(1, 5))
        assert src.read_calls == reads_before

        # ページキャッシュ解放ヘルパーは _root が無い/ファイル欠如の source でも安全に無動作
        _drop_routed_page_cache(src, 2)
        src._root = tmp_path  # type: ignore[attr-defined]
        (tmp_path / "routed").mkdir(exist_ok=True)
        (tmp_path / "routed" / "layer-000.safetensors").write_bytes(b"0" * 64)
        _drop_routed_page_cache(src, 2)
    finally:
        shared.close()


def test_direct_uva_plan_cpu_dedup_sort_and_tiers() -> None:
    layers = 2
    all_globals = np.arange(layers * EXPERTS * 3, dtype=np.float32).reshape(layers * EXPERTS, 3)
    slots_l = np.full((EXPERTS,), -1, dtype=np.int64)
    # GPU 常駐: e=10 -> slot=0 -> row=5, e=20 -> slot=1 -> row=7
    slots_l[10] = 0
    slots_l[20] = 1
    # RAM 段常駐: e=30 -> slot=2 -> row=-1
    slots_l[30] = 2
    # 非常駐（動的ロード）: e=5, e=15, e=40 -> slot=-1
    row_table = np.array([5, 7, -1], dtype=np.int64)

    # 2 token × 10 lane:
    # tok0: e=10(GPU), e=30(RAM), e=30(同token重複→畳む), e=15(非常駐), e=5(非常駐), 残り e=20(GPU)
    # tok1: e=15(非常駐, tok0と共有), e=40(非常駐), 残り e=10(GPU)
    ids = np.full((2, 10), 10, dtype=np.int64)
    ids[0, :5] = [10, 30, 30, 15, 5]
    ids[0, 5:] = 20
    ids[1, :2] = [15, 40]

    # vram_cache_slots=2: 非常駐は昇順で e=5(c_slot=0→dst=0), e=15(c_slot=1→dst=1), e=40(c_slot=2>=2→dst=2+b)
    nj, keys, dsts, s_glob, blk_row, blk_tok, blk_pair, new_n, new_meta, err = direct_uva_plan_cpu(
        ids,
        slots_l,
        row_table,
        all_globals,
        layer=1,
        blocks=8,
        job_offset=0,
        vram_cache_slots=2,
        pool_size=10,
        record_loads=True,
        loaded_n=0,
    )
    assert err == 0
    assert nj == 4  # 非 GPU ユニーク expert: 5, 15, 30, 40
    assert new_n == 3  # 非常駐のみ: 5, 15, 40（RAM 段 e=30 は含まれない）
    assert new_meta == [(1, 5, 1), (1, 15, 1), (1, 40, 1)]
    assert keys[:4].tolist() == [EXPERTS + 5, EXPERTS + 15, EXPERTS + 30, EXPERTS + 40]
    # dst_row: b=0(e=5)→0, b=1(e=15)→1, b=2(e=30 RAM段)→2+2=4, b=3(e=40 cache溢れ)→2+3=5
    assert dsts[:4].tolist() == [0, 1, 4, 5]
    assert blk_row[:4].tolist() == [0, 1, 4, 5]
    assert (blk_row[4:] == -1).all()
    # e=15 は tok0(pair=3) と tok1(pair=10) の両方に現れる
    assert blk_tok[1, :3].tolist() == [0, 1, -1]
    assert blk_pair[16:19].tolist() == [3, 10, -1]
    # e=30 は tok0 の lane1/2 に重複しているため先頭 pair=1 のみ
    assert blk_tok[2, :2].tolist() == [0, -1]
    assert blk_pair[32:34].tolist() == [1, -1]
    # stage_glob[dst_row] が all_globals[key] と完全一致
    for b in range(4):
        assert np.array_equal(s_glob[dsts[b]], all_globals[keys[b]])


def test_direct_uva_plan_cpu_record_loads_false_chunking_and_errors() -> None:
    all_globals = np.ones((EXPERTS, 3), dtype=np.float32)
    slots_l = np.full((EXPERTS,), -1, dtype=np.int64)
    ids = np.array([[4, 1, 3, 2, 1, 1, 1, 1, 1, 1]], dtype=np.int64)

    # record_loads=False: 非常駐でも loaded_n・new_meta を増やさず一時行へ配置
    nj, _k, dsts, _sg, _br, _bt, _bp, new_n, new_meta, err = direct_uva_plan_cpu(
        ids, slots_l, None, all_globals, layer=0, blocks=6, vram_cache_slots=4, pool_size=10, record_loads=False, loaded_n=2
    )
    assert err == 0
    assert nj == 4
    assert new_n == 2
    assert new_meta == []
    assert dsts[:4].tolist() == [4, 5, 6, 7]

    # チャンク分割（blocks=2, offset=0 → offset=2）で重複割り当てなし
    nj0, k0, _d0, _sg0, _br0, _bt0, _bp0, n1, m1, e0 = direct_uva_plan_cpu(
        ids, slots_l, None, all_globals, layer=0, blocks=2, job_offset=0, vram_cache_slots=4, pool_size=10, record_loads=True, loaded_n=0
    )
    nj1, k1, _d1, _sg1, _br1, _bt1, _bp1, n2, m2, e1 = direct_uva_plan_cpu(
        ids, slots_l, None, all_globals, layer=0, blocks=2, job_offset=2, vram_cache_slots=4, pool_size=10, record_loads=True, loaded_n=n1
    )
    assert e0 == 0 and e1 == 0 and nj0 == 4 and nj1 == 4
    assert k0.tolist() == [1, 2] and k1.tolist() == [3, 4]
    assert n2 == 4
    assert m1 + m2 == [(0, 1, 1), (0, 2, 1), (0, 3, 1), (0, 4, 1)]

    # pool_size 超過で err=1（dst_row は安全に一時行へフォールバック）
    _nj, _k, dsts_ov, _sg, _br, _bt, _bp, n_ov, m_ov, err_ov = direct_uva_plan_cpu(
        ids, slots_l, None, all_globals, layer=0, blocks=4, vram_cache_slots=4, pool_size=2, record_loads=True, loaded_n=0
    )
    assert err_ov == 1
    assert n_ov == 2
    assert len(m_ov) == 2
    assert dsts_ov.tolist() == [0, 1, 6, 7]

    # 範囲外 expert ID で err=1
    bad_ids = np.array([[512, 0, 0, 0, 0, 0, 0, 0, 0, 0]], dtype=np.int64)
    nj_bad, *_rest, err_bad = direct_uva_plan_cpu(
        bad_ids, slots_l, None, all_globals, layer=0, blocks=4, vram_cache_slots=0, pool_size=4, record_loads=True, loaded_n=0
    )
    assert err_bad == 1 and nj_bad == 0


def test_qsa_kv_host_capacity_step_default_and_override() -> None:
    assert CAPACITY_STEP == 8192
    assert KV_HOST_CAPACITY_STEP == 32768

    b_cpu = TorchDeviceBackend("cpu", qsa_resident=True)
    assert b_cpu._qsa is not None
    assert b_cpu._qsa.capacity_step == CAPACITY_STEP

    b_cpu_kv = TorchDeviceBackend("cpu", qsa_resident=True, kv_host=True)
    assert b_cpu_kv._qsa is not None
    assert b_cpu_kv._qsa.capacity_step == CAPACITY_STEP

    b_override = TorchDeviceBackend("cpu", qsa_resident=True, kv_host=True, qsa_capacity_step=64)
    assert b_override._qsa is not None
    assert b_override._qsa.capacity_step == 64


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_direct_uva_stage_parity(tmp_path: Path) -> None:
    from vtrino_engine.backends.torch_device.direct_uva import DEFAULT_SHM_DIR
    from vtrino_engine.backends.torch_device.fused_routed_int8 import direct_uva_stage_cuda

    dev = torch.device("cuda:0")
    layout = _toy_layout(44)
    src = _FakeExpertSource(layers=2, experts=EXPERTS, expert_bytes=44, layout=layout)
    shm_dir = DEFAULT_SHM_DIR if DEFAULT_SHM_DIR.is_dir() else tmp_path
    shared = SharedPinnedExperts(
        device=dev,
        layers=2,
        experts=EXPERTS,
        expert_bytes=44,
        layout=layout,
        source=src,
        shm_dir=shm_dir,
        pin_cuda=True,
        workers=2,
    )
    try:
        slots_np = np.full((EXPERTS,), -1, dtype=np.int64)
        slots_np[10] = 0
        slots_np[20] = 1
        slots_np[30] = 2
        rt_np = np.array([5, 7, -1], dtype=np.int64)
        ids_np = np.full((2, 10), 10, dtype=np.int64)
        ids_np[0, :5] = [10, 30, 30, 15, 5]
        ids_np[0, 5:] = 20
        ids_np[1, :2] = [15, 40]

        vcache, blocks, pool_size = 2, 8, 16
        d_loaded_n = torch.zeros(1, dtype=torch.int32, device=dev)
        h_loaded_n = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        h_loaded_meta = torch.zeros(pool_size * 3, dtype=torch.int32, pin_memory=True)
        err_dev = torch.zeros(1, dtype=torch.int32, device=dev)
        stage_meta = torch.zeros(1 + 2 * blocks, dtype=torch.int32, device=dev)
        stage_buf = torch.zeros((vcache + blocks, shared.shm_stride), dtype=torch.uint8, device=dev)
        stage_glob = torch.zeros((vcache + blocks, 3), dtype=torch.float32, device=dev)
        blk_row = torch.full((blocks,), -1, dtype=torch.int64, device=dev)
        blk_tok = torch.full((blocks, 16), -1, dtype=torch.int32, device=dev)
        blk_pair = torch.full((blocks * 16,), -1, dtype=torch.int64, device=dev)

        ok = direct_uva_stage_cuda(
            torch.from_numpy(ids_np).to(dev),
            torch.from_numpy(slots_np).to(dev),
            torch.from_numpy(rt_np).to(dev),
            shared.all_globals,
            shared.shm_ptr,
            d_loaded_n,
            h_loaded_n,
            h_loaded_meta,
            err_dev,
            stage_meta,
            stage_buf,
            stage_glob,
            blk_row,
            blk_tok,
            blk_pair,
            layer=1,
            rows=2,
            blocks=blocks,
            job_offset=0,
            vram_cache_slots=vcache,
            pool_size=pool_size,
            record_loads=True,
            shm_stride=shared.shm_stride,
            expert_bytes=44,
        )
        assert ok is True
        torch.cuda.synchronize(dev)

        ref = direct_uva_plan_cpu(
            ids_np,
            slots_np,
            rt_np,
            shared.all_globals_cpu,
            layer=1,
            blocks=blocks,
            job_offset=0,
            vram_cache_slots=vcache,
            pool_size=pool_size,
            record_loads=True,
            loaded_n=0,
        )
        nj, r_keys, r_dsts, r_glob, r_row, r_tok, r_pair, r_n, r_meta, r_err = ref
        assert int(err_dev.item()) == r_err == 0
        assert int(stage_meta[0].item()) == nj
        assert int(h_loaded_n[0].item()) == r_n
        assert int(d_loaded_n[0].item()) == r_n
        got_meta = [tuple(h_loaded_meta[3 * i:3 * i + 3].tolist()) for i in range(r_n)]
        assert got_meta == r_meta
        assert np.array_equal(blk_row.to("cpu").numpy(), r_row)
        assert np.array_equal(blk_tok.to("cpu").numpy(), r_tok)
        assert np.array_equal(blk_pair.to("cpu").numpy(), r_pair)
        assert np.array_equal(stage_glob.to("cpu").numpy(), r_glob)
        buf_cpu = stage_buf.to("cpu").numpy()
        for b in range(nj):
            key = int(r_keys[b])
            dst_row = int(r_dsts[b])
            lay, exp = divmod(key, EXPERTS)
            assert np.array_equal(buf_cpu[dst_row, :44], shared.view(lay, exp))
    finally:
        shared.close()
        if shm_dir == DEFAULT_SHM_DIR:
            for p in (shared.data_path, shared.ready_path, shared.lock_path):
                p.unlink(missing_ok=True)


def test_commit_host_block_sparse_matches_dense() -> None:
    from vtrino_engine.routed.dynamic import DynamicResident

    rng = np.random.default_rng(123)
    layers, experts, cap, reserve = 4, 32, 24, 16
    r1 = DynamicResident(cap, layers, experts, reserve_slots=reserve)
    r2 = DynamicResident(cap, layers, experts, reserve_slots=reserve)
    init_keys = [(lay, e) for lay in range(layers) for e in range(6)]
    r1.fill(init_keys)
    r2.fill(init_keys)

    # 検証 block 4 token 分の used / loads を合成（採用 2、不採用 2）
    size, accepted = 4, 2
    used_np = rng.integers(0, experts, size=(layers, size, 4), dtype=np.int64)
    loads_np = np.full((layers, size, 2), -1, dtype=np.int64)
    load_keys: list[tuple[int, int]] = []
    for lay in range(layers):
        for j in range(size):
            e = 10 + j * 3 + lay
            if e < experts and (lay, e) not in init_keys:
                loads_np[lay, j, 0] = e
                load_keys.append((lay, e))

    r1.begin_reserve(reserve)
    r2.begin_reserve(reserve)
    r1.reserve_keys(load_keys)
    r2.reserve_keys(load_keys)

    used_list = used_np.tolist()
    loads_list = loads_np.tolist()
    has_load = (loads_np >= 0).any(axis=2).tolist()
    inst1 = r1.commit_host_block(used_list, loads_list, has_load, size, accepted)

    used_acc = used_np[:, :accepted, :].tolist()
    nz_l, nz_j, nz_k = (loads_np >= 0).nonzero()
    loads_sparse: dict[tuple[int, int], list[int]] = {}
    for lv, jv, ev in zip(nz_l.tolist(), nz_j.tolist(), loads_np[nz_l, nz_j, nz_k].tolist(), strict=True):
        loads_sparse.setdefault((jv, lv), []).append(ev)
    inst2 = r2.commit_host_block_sparse(used_acc, loads_sparse, size, accepted)

    r1.end_reserve()
    r2.end_reserve()
    assert inst1 == inst2
    assert list(r1._lru.keys()) == list(r2._lru.keys())
    assert np.array_equal(r1._flat_stamp, r2._flat_stamp)
    assert np.array_equal(r1._flat_slot, r2._flat_slot)
    assert r1.hits == r2.hits
    assert r1.mutations == r2.mutations


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_batch_copy_ptrs_parity() -> None:
    from vtrino_engine.backends.torch_device.fused_routed_int8 import batch_copy_ptrs_cuda

    dev = torch.device("cuda:0")
    nbytes = 4096 + 12  # 非 16B 整列（4B 整列）
    for count in (4, 40):
        src = torch.randint(0, 256, (count, nbytes), dtype=torch.uint8, device=dev)
        dst = torch.zeros((count, nbytes), dtype=torch.uint8, device=dev)
        dst_ptrs = torch.tensor([int(dst[i].data_ptr()) for i in range(count)], dtype=torch.int64, device=dev)
        src_ptrs = torch.tensor([int(src[i].data_ptr()) for i in range(count)], dtype=torch.int64, device=dev)
        stream = int(torch.cuda.current_stream(dev).cuda_stream)
        ok = batch_copy_ptrs_cuda(dst_ptrs, src_ptrs, count, nbytes, stream, dev)
        assert ok is True
        torch.cuda.synchronize(dev)
        assert torch.equal(dst, src)
