"""E-H12 段 1: Engine の decode を device routing（optimistic・check）で回しても、host の routing と同じ token・観測になる。

toy 配布（CPU の代用 device）。比べる相手は同じ `TorchDeviceBackend("cpu")` で device routing を使わない Engine（host の正本）。
token 列、request の dynamic_cache の観測（読込み数・追い出し・hit・救済・捨てた mass・forward ごとの内訳）、終わりの LRU の並びが
全て一致することを見る。optimistic は読込みのある token をやり直し、全 hit の token は forward の途中で host へ読み出さない。
"""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from tests.test_reference_loader import _write_distribution
from vtrino_engine.backends.base import Sampling
from vtrino_engine.engine import Engine, EngineConfig, toy_geometry
from vtrino_engine.routed.dynamic_types import DynamicPolicy

GREEDY = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)


def _engine(path: Path, sha: str, config: EngineConfig, device_routing: str | None) -> Engine:
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
    from vtrino_engine.backends.torch_device.hybrid import HybridPolicy

    backend = TorchDeviceBackend("cpu", policy=HybridPolicy(device_min_tokens=1), device_routing=device_routing)
    return Engine.from_distribution(path, manifest_sha256=sha, config=config, backend=backend)


@pytest.mark.parametrize(("selection", "threshold"), [("refill", 0.005), ("drop", 0.005)])
@pytest.mark.parametrize("mode", ["optimistic", "check"])
def test_engine_decode_with_device_routing_matches_the_host_routing(tmp_path: Path, mode: str, selection: str,
                                                                    threshold: float) -> None:
    """toy 配布では毎 token に読込みがある（D1 の pool と toy の routing が重ならず、救済の読込みが毎 token 起きる）ので、
    Engine の toy は「読込みのある token」の経路（optimistic のやり直し・host の反映）の一致を見る。全 hit の token の経路
    （device の touch の反映、forward 途中の読出し 0）は `test_device_dynamic_executor.py` の全常駐の検査が見る。"""
    _, sha = _write_distribution(tmp_path, toy_geometry(), policy=DynamicPolicy(selection=selection, threshold=threshold))
    config = EngineConfig(speculative=None, dynamic_policy=DynamicPolicy(selection=selection, threshold=threshold),
                          allow_legacy_policy=True)
    host = _engine(tmp_path, sha, config, "host")  # E-H12d: 比べる相手は host の routing を明示（既定は構成で決まる）
    dev = _engine(tmp_path, sha, config, mode)
    msgs = [{"role": "user", "content": "hi"}]
    for turn in range(2):  # 2 turn 目は前の turn の LRU（device が進めた並び）から始まる
        a = host.generate(msgs, sampling=GREEDY, max_tokens=6, stop=(), request_id=f"h12-host-{turn}")
        b = dev.generate(msgs, sampling=GREEDY, max_tokens=6, stop=(), request_id=f"h12-dev-{turn}")
        assert a.generated == b.generated
        # backend の expert 単位の読み（routed の計算の回数）は、optimistic では捨てた forward の分だけ多い。他は全て一致。
        backend_reads = ("device_slot_reads", "host_staged_reads", "cpu_host_reads")
        da = {k: v for k, v in (a.p2t.dynamic or {}).items() if mode == "check" or k not in backend_reads}
        db = {k: v for k, v in (b.p2t.dynamic or {}).items() if mode == "check" or k not in backend_reads}
        assert da == db and da
        assert host.residency.snapshot() == dev.residency.snapshot()
    routing = dev.dynamic
    assert routing.device_commits + routing.host_commits > 0
    if mode == "optimistic":
        # 全 hit の decode は forward の途中の読出しが 0（layer_checks は、読込みのある token のやり直しの分だけ）
        assert routing.host_reads["layer_checks"] == 48 * routing.redos
