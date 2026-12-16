"""E-H17: 実機の serve の decode の時間の内訳を取る診断（`vtrino_engine.diag.profile`）の CPU 検査。

- start → generate → stop で、包んだ演算の名前ごとの回数・合計時間と、decode の forward の wall が出る。
- stop の後は元の関数に戻る（包みが残らない）。二重の start は BLOCK。未知の mode は BLOCK。
- cprofile の mode は生成の thread の Python の関数の上位を出す。
- 包みは値を変えない（同じ greedy の token 列）。
- HTTP の `POST /v1/vtrino/profile/start|stop`。
"""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch")

from vtrino_engine.backends.base import Sampling
from vtrino_engine.diag import profile as dp

GREEDY = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)


def _engine(tmp_path: Path) -> Any:
    from tests.conftest import ensure_native_moe_lib
    from tests.test_reference_loader import _write_distribution
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
    from vtrino_engine.engine import Engine, EngineConfig, toy_geometry

    ensure_native_moe_lib()
    _, sha = _write_distribution(tmp_path, toy_geometry())
    return Engine.from_distribution(tmp_path, manifest_sha256=sha, config=EngineConfig(speculative=None),
                                    backend=TorchDeviceBackend("cpu"))


def test_layers_profile_reports_labels_and_decode_walls_and_restores(tmp_path: Path) -> None:
    """layers の mode: 名前ごとの回数・合計、decode の wall、stop の後は元の関数に戻り、値も変わらない。"""
    from vtrino_engine.model.executor import Executor

    eng = _engine(tmp_path)
    original_forward = Executor.forward
    original_routed = type(eng.backend).routed_moe_hybrid
    base = eng.generate([{"role": "user", "content": "a"}], sampling=GREEDY, max_tokens=4, stop=(), request_id="b0").generated
    session = dp.start(eng, mode="layers")
    try:
        got = eng.generate([{"role": "user", "content": "b"}], sampling=GREEDY, max_tokens=4, stop=(), request_id="b1").generated
    finally:
        report = dp.stop(session)
    assert Executor.forward is original_forward and type(eng.backend).routed_moe_hybrid is original_routed
    assert report["schema"] == "vtrino.profile.v1" and report["mode"] == "layers"
    assert report["decode_forwards"]["count"] == len(got) - 1 >= 1
    labels = report["labels"]
    assert labels["routed_moe_hybrid"]["calls"] >= 48 and labels["routed_moe_hybrid"]["total_ms"] >= 0.0
    assert "gdn" in labels and "sample" in labels
    # 包みの有無で値が変わらない: 同じ配布の新しい Engine で、同じ prompt の greedy の列が base と一致する。
    fresh = _engine(tmp_path / "again")
    session = dp.start(fresh, mode="layers")
    try:
        wrapped = fresh.generate([{"role": "user", "content": "a"}], sampling=GREEDY, max_tokens=4, stop=(), request_id="b3").generated
    finally:
        dp.stop(session)
    assert wrapped == base
    assert base  # 生成されている


def test_cprofile_mode_reports_python_functions(tmp_path: Path) -> None:
    """cprofile の mode: 生成の thread の関数の上位（累積時間順）を出す。"""
    eng = _engine(tmp_path)
    session = dp.start(eng, mode="cprofile")
    try:
        def run() -> None:
            eng.generate([{"role": "user", "content": "c"}], sampling=GREEDY, max_tokens=3, stop=(), request_id="c1")

        t = threading.Thread(target=run, name="vtrino-generate")
        t.start()
        t.join()
    finally:
        report = dp.stop(session)
    assert report["mode"] == "cprofile"
    names = [row["function"] for row in report["top_cumulative"]]
    assert any("forward" in n for n in names)


def test_double_start_and_unknown_mode_block(tmp_path: Path) -> None:
    """二重の start・未知の mode は BLOCK（黙って上書きしない）。"""
    from vtrino_engine.errors import BlockError

    eng = _engine(tmp_path)
    with pytest.raises(BlockError):
        dp.start(eng, mode="nothing")
    session = dp.start(eng, mode="layers")
    try:
        with pytest.raises(BlockError):
            dp.start(eng, mode="layers")
    finally:
        dp.stop(session)


def test_http_profile_endpoints(tmp_path: Path) -> None:
    """`POST /v1/vtrino/profile/start`・`/stop` が使える（stop は report を返す）。"""
    from vtrino_engine.server.app import ServerConfig, make_server

    eng = _engine(tmp_path)
    server = make_server(eng, ServerConfig(host="127.0.0.1", port=0, max_queue=1, request_timeout=60.0))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]

        def post(path: str, body: dict[str, Any]) -> dict[str, Any]:
            req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read())  # type: ignore[no-any-return]

        assert post("/v1/vtrino/profile/start", {"mode": "layers"})["started"] == "layers"
        post("/v1/chat/completions", {"model": "Vtrino-V1-Flash", "messages": [{"role": "user", "content": "d"}],
                                      "max_tokens": 3, "temperature": 0})
        report = post("/v1/vtrino/profile/stop", {})
        assert report["schema"] == "vtrino.profile.v1" and report["decode_forwards"]["count"] >= 1
    finally:
        server.shutdown()
        server.server_close()


def test_backend_counters_delta_gives_gpu_fraction_union_and_kernel_bandwidth() -> None:
    """E-H18 M2・M3: 計測の開始〜停止の backend の counter の差から、GPU 段の割合・位置あたりの種類・C kernel の帯域を出す。"""
    from types import SimpleNamespace

    from vtrino_engine.diag import profile as prof

    backend = SimpleNamespace(tier_by_rows={k: {"calls": 0, "positions": 0, "gpu": 0, "ram": 0} for k in ("1", "2-8", "9+")},
                              ram_tier_kernel_stats={"calls": 0, "experts": 0, "bytes": 0, "seconds": 0.0},
                              read_counts={"device_slot_reads": 0, "host_staged_reads": 0, "cpu_host_reads": 0})
    backend.tier_by_rows["1"].update(calls=5, positions=5, gpu=10, ram=40)  # 開始前の値は差し引かれる
    engine = SimpleNamespace(backend=backend)
    session = prof.start(engine, mode="wall")
    try:
        backend.tier_by_rows["2-8"].update(calls=48, positions=192, gpu=600, ram=1800)
        backend.ram_tier_kernel_stats.update(calls=48, experts=1800, bytes=2_000_000_000, seconds=0.5)
    finally:
        report = prof.stop(session)
    t = report["tiers"]
    assert t["1"]["gpu_fraction"] is None and t["1"]["calls"] == 0
    assert t["2-8"]["gpu_fraction"] == 0.25 and t["2-8"]["experts_per_position_over_top10"] == 2400 / 1920
    assert t["ram_tier_kernel"]["gb_per_s"] == 4.0
    assert report["backend_counters"]["tier_by_rows"]["2-8"]["ram"] == 1800
