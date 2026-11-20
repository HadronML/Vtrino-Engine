"""E-H12 段 1・2（CUDA、GPU host で実行）: device の routing・LRU の touch・融合 routed の計画を CUDA graph に capture し、
入力の値を替えて再生しても reference と bit 一致すること。Mac では skip。

capture 中に host への読出し（item・nonzero 等）があると CUDA が capture を拒む（例外）ので、capture が通ること自体が
「host 同期 0・固定 shape」の GPU での確認になる。
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tests.test_device_routing import _check_equal, _logits, _resident
from vtrino_engine.backends.reference.dynamic_block_route import block_route
from vtrino_engine.routed.dynamic_types import DynamicPolicy

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")

E = 512


def _row(resident: tuple[int, ...]) -> Any:
    row = torch.zeros(E, dtype=torch.bool)
    if resident:
        row[list(resident)] = True
    return row


@pytest.mark.parametrize("semantics", ["union", "causal"])
@pytest.mark.parametrize("selection", ["refill", "drop"])
@pytest.mark.parametrize("n", [1, 4, 8])
def test_cuda_graph_replay_of_device_routing_is_bit_identical_to_the_reference(semantics: str, selection: str, n: int) -> None:
    """1 回 capture した routing の graph を、logits・常駐・既使用数を書き替えて 8 回再生し、毎回 reference と全項目一致。"""
    from vtrino_engine.backends.torch_device.device_routing import device_block_route

    dev = torch.device("cuda:0")
    policy = DynamicPolicy(selection=selection)
    rng = np.random.default_rng(11 + n)
    raw = torch.zeros((n, E), device=dev)
    row = torch.zeros(E, dtype=torch.bool, device=dev)
    used = torch.zeros(n, dtype=torch.int64, device=dev)
    errors = torch.zeros((), dtype=torch.int64, device=dev)

    def run() -> Any:
        return device_block_route(raw, resident_row=row, used=used, policy=policy, semantics=semantics,
                                  count_forced_in_used=True, errors=errors)

    stream = torch.cuda.Stream(dev)
    stream.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(stream):
        for _ in range(2):  # capture の前の準備（allocator・kernel の読込み）
            run()
    torch.cuda.current_stream(dev).wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    for case in range(8):
        kind = ("normal", "ties", "peaky", "flat")[case % 4]
        resident = _resident(rng, int(rng.choice([0, 3, 40, 300, 512])))
        used_host = tuple(int(u) for u in rng.integers(0, policy.token_cap + 3, size=n))
        logits = _logits(rng, n, kind)
        raw.copy_(logits)
        row.copy_(_row(resident))
        used.copy_(torch.tensor(used_host, dtype=torch.int64))
        errors.zero_()
        graph.replay()
        torch.cuda.synchronize(dev)
        # reference も同じ device の tensor で計算する（host の routing の CUDA 経路と同じ。softmax 等の FP32 の値は device に依る）
        ref = block_route(logits.to(dev), resident, used_host, policy, semantics=semantics, count_forced_in_used=True)
        ref = replace(ref, ids=ref.ids.cpu(), weights=ref.weights.cpu())
        host = type(out)(**{f: (getattr(out, f).cpu() if isinstance(getattr(out, f), torch.Tensor) else getattr(out, f))
                            for f in out.__dataclass_fields__})
        _check_equal(host, ref)
        assert int(errors) == 0


def test_cuda_graph_replay_of_touch_commit_and_device_plan() -> None:
    """block 末の touch（LRU の並び）と融合 routed の計画を capture し、再生の結果が CPU の同じ演算と一致する。"""
    from vtrino_engine.backends.torch_device.device_plan import device_plan
    from vtrino_engine.backends.torch_device.device_routing import DeviceLRU
    from vtrino_engine.routed.dynamic import DynamicResident

    dev = torch.device("cuda:0")
    rng = np.random.default_rng(5)
    res = DynamicResident(900, 48, E)
    keys = [(layer, int(e)) for layer in range(48) for e in rng.choice(E, size=18, replace=False)]
    res.fill([keys[i] for i in rng.permutation(len(keys))])
    lru_gpu, lru_cpu = DeviceLRU(dev), DeviceLRU(torch.device("cpu"))
    lru_gpu.push(res)
    lru_cpu.push(res)
    used = torch.full((4, 48, 10), -1, dtype=torch.int64, device=dev)
    ids = torch.zeros((4, 10), dtype=torch.int64, device=dev)
    weights = torch.zeros((4, 10), dtype=torch.float32, device=dev)
    lru_gpu.touch_commit(used, 3)  # 事象の表を作る（capture の外）
    lru_cpu.touch_commit(used.cpu(), 3)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        lru_gpu.touch_commit(used, 3)
        plan = device_plan(ids, weights, lru_gpu.slot[: lru_gpu.keys].reshape(48, E)[7])
    for _ in range(3):
        new = torch.full((4, 48, 10), -1, dtype=torch.int64)
        for j in range(4):
            for layer in range(48):
                mine = [e for (lay, e) in keys if lay == layer]
                pick = rng.choice(mine, size=int(rng.integers(0, 11)), replace=False)
                new[j, layer, : len(pick)] = torch.from_numpy(pick.astype(np.int64))
        mine7 = [e for (lay, e) in keys if lay == 7]
        id_rows = torch.from_numpy(np.stack([rng.choice(mine7, size=10, replace=True) for _ in range(4)]).astype(np.int64))
        w_rows = torch.from_numpy(rng.random((4, 10)).astype(np.float32))
        used.copy_(new)
        ids.copy_(id_rows)
        weights.copy_(w_rows)
        graph.replay()
        lru_cpu.touch_commit(new, 3)
        expect = device_plan(id_rows, w_rows, lru_cpu.slot[: lru_cpu.keys].reshape(48, E)[7])
        torch.cuda.synchronize(dev)
        assert torch.equal(lru_gpu.stamp.cpu(), lru_cpu.stamp)
        assert torch.equal(lru_gpu.tail.cpu(), lru_cpu.tail)
        assert torch.equal(lru_gpu.touches.cpu(), lru_cpu.touches)
        for field in ("weights", "n_blocks"):
            assert torch.equal(getattr(plan, field).cpu(), getattr(expect, field))
        for name in ("blk_row", "blk_tok", "blk_pair", "slot_index", "pair_tok", "pair_row"):
            assert torch.equal(getattr(plan.index, name).cpu(), getattr(expect.index, name)), name
    assert lru_gpu.order() == lru_cpu.order()
