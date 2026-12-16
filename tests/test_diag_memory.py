"""E-H16a: host の RSS の内訳の計測（診断専用。挙動を変えない）の CPU 検査。

- /proc の文字列の parser（Linux の形式、kB → bytes）。
- Linux・glibc 以外では available=false と理由を返す（0 で埋めない）。
- census: 既知の大きさの ndarray・view・torch tensor・bytes の object graph で、重複除去した合計と root ごとの値。
- toy 配布の Engine で report が schema を満たし、常駐 expert の bytes を数える。
- HTTP の `GET /v1/vtrino/memory`。
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vtrino_engine.diag import memory as dm

torch = pytest.importorskip("torch")


STATUS = """Name:\tpython3
VmPeak:\t 1000 kB
VmHWM:\t  2048 kB
VmRSS:\t  1536 kB
RssAnon:\t  1024 kB
RssFile:\t   256 kB
RssShmem:\t   256 kB
Threads:\t7
"""

SMAPS = """55d0c0000000-7ffd00000000 ---p 00000000 00:00 0                          [rollup]
Rss:                1536 kB
Pss:                1400 kB
Private_Dirty:      1000 kB
Anonymous:          1024 kB
"""


def test_parse_status_reads_kb_fields_as_bytes_and_threads_as_count() -> None:
    """status の kB 項目は bytes、Threads は個数のまま。"""
    got = dm.parse_proc_status(STATUS)
    assert got["RssAnon"] == 1024 * 1024 and got["RssFile"] == 256 * 1024 and got["VmHWM"] == 2048 * 1024
    assert got["Threads"] == 7


def test_parse_smaps_rollup_skips_the_header_line() -> None:
    """smaps_rollup の先頭の範囲行は読まず、kB の項目だけを bytes にする。"""
    got = dm.parse_smaps_rollup(SMAPS)
    assert got == {"Rss": 1536 * 1024, "Pss": 1400 * 1024, "Private_Dirty": 1000 * 1024, "Anonymous": 1024 * 1024}


def test_parse_malloc_info_sums_arenas() -> None:
    """malloc_info の XML から arena ごとの size（system current）と free（total）を読む。"""
    xml = """<malloc version="1">
<heap nr="0"><sizes></sizes><total type="fast" count="0" size="0"/><total type="rest" count="3" size="4096"/>
<system type="current" size="1048576"/><system type="max" size="2097152"/></heap>
<heap nr="1"><sizes></sizes><total type="fast" count="1" size="32"/><total type="rest" count="1" size="64"/>
<system type="current" size="65536"/><system type="max" size="65536"/></heap>
<total type="fast" count="1" size="32"/><total type="rest" count="4" size="4160"/>
<total type="mmap" count="2" size="8192"/><system type="current" size="1114112"/><system type="max" size="2162688"/>
</malloc>"""
    got = dm.parse_malloc_info(xml)
    assert got == [{"nr": 0, "size": 1048576, "free": 4096}, {"nr": 1, "size": 65536, "free": 96}]


def test_non_linux_process_memory_is_unavailable_with_a_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    """/proc が無い（Mac 等）なら available=false と理由。0 で埋めない。"""
    monkeypatch.setattr(dm, "_PROC", Path("/nonexistent-proc-for-test"))
    got = dm.process_memory()
    assert got["available"] is False and "reason" in got and "status" not in got


def test_malloc_stats_without_glibc_is_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    """glibc の mallinfo2 が無いなら available=false と理由。"""
    monkeypatch.setattr(dm, "_libc", lambda: None)
    got = dm.malloc_stats()
    assert got["available"] is False and "reason" in got


class _Holder:
    """census の検査用の object（属性・list・dict・tuple に buffer を持つ）。"""

    def __init__(self) -> None:
        base = np.zeros(1000, dtype=np.uint8)
        self.arrays = [base, base[10:20], np.ones(500, dtype=np.uint8)]  # view は base と重複
        self.table = {"t": torch.zeros(250, dtype=torch.float32)}  # 1,000 B
        self.raw = (bytearray(300), b"x" * 200)
        self.child = _Child(base)
        self.cuda_like = None
        self.small = 3


class _Child:
    def __init__(self, shared: np.ndarray) -> None:
        self.same = shared  # 別の root から同じ buffer（最初に見つけた root にだけ数える）
        self.own = np.empty(64, dtype=np.float64)  # 512 B


def test_census_deduplicates_views_and_shared_buffers_and_groups_by_root() -> None:
    """view と別経路の同じ buffer は 1 回だけ数え、最初の属性名ごとに合計する。"""
    holder = _Holder()
    got = dm.engine_census(holder, min_bytes=1)
    assert got["total_host_bytes"] == 1000 + 500 + 1000 + 300 + 200 + 512
    assert got["by_root"]["arrays"] == 1500
    assert got["by_root"]["table"] == 1000
    assert got["by_root"]["raw"] == 500
    assert got["by_root"]["child"] == 512
    assert got["pinned_bytes"] == 0


def test_census_does_not_follow_modules_or_classes() -> None:
    """module・class・関数は辿らない（numpy や torch の module の中身を数えない）。"""

    class WithModule:
        def __init__(self) -> None:
            self.np = np
            self.cls = _Holder
            self.fn = test_census_does_not_follow_modules_or_classes
            self.data = np.zeros(128, dtype=np.uint8)

    got = dm.engine_census(WithModule(), min_bytes=1)
    assert got["total_host_bytes"] == 128 and set(got["by_root"]) == {"data"}


def test_memory_report_schema_on_the_toy_engine(tmp_path: Path) -> None:
    """toy 配布の Engine（torch cpu）で report が schema を満たし、常駐 expert の bytes を residency に数える。"""
    from tests.conftest import ensure_native_moe_lib
    from tests.test_reference_loader import _write_distribution
    from vtrino_engine.backends.base import Sampling
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
    from vtrino_engine.backends.torch_device.hybrid import HybridPolicy
    from vtrino_engine.engine import Engine, EngineConfig, toy_geometry

    ensure_native_moe_lib()
    _, sha = _write_distribution(tmp_path, toy_geometry())
    eng = Engine.from_distribution(tmp_path, manifest_sha256=sha, config=EngineConfig(speculative=None),
                                   backend=TorchDeviceBackend("cpu", policy=HybridPolicy(device_min_tokens=16)))
    greedy = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)
    eng.generate([{"role": "user", "content": "hi"}], sampling=greedy, max_tokens=2, stop=(), request_id="mem-1")
    rep = dm.memory_report(eng, census=True, census_min_bytes=1)
    assert rep["schema"] == "vtrino.memory.v1"
    assert set(rep) >= {"schema", "platform", "process", "malloc", "pinned", "residency", "census", "unexplained_anon_bytes"}
    res = rep["residency"]
    assert res["available"] is True
    assert res["host_expert_bytes"] == res["host_experts"] * res["expert_bytes"]
    assert res["host_experts"] > 0
    assert rep["census"]["by_root"].get("residency", 0) >= res["host_expert_bytes"]
    json.dumps(rep)  # JSON にできる
    light = dm.memory_report(eng, census=False)
    assert light["census"] is None and light["unexplained_anon_bytes"] is None


def test_http_memory_endpoint_returns_the_report(tmp_path: Path) -> None:
    """`GET /v1/vtrino/memory` は 200 と schema。他の未知の path は従来どおり 404。"""
    import threading

    from tests.test_reference_loader import _write_distribution
    from vtrino_engine.engine import Engine, EngineConfig, toy_geometry
    from vtrino_engine.server.app import ServerConfig, make_server

    _, sha = _write_distribution(tmp_path, toy_geometry())
    eng = Engine.from_distribution(tmp_path, manifest_sha256=sha, config=EngineConfig(speculative=None))
    server = make_server(eng, ServerConfig(host="127.0.0.1", port=0, max_queue=1, request_timeout=30.0))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/vtrino/memory", timeout=30) as resp:
            body: dict[str, Any] = json.loads(resp.read())
            assert resp.status == 200
        assert body["schema"] == "vtrino.memory.v1" and body["census"] is not None
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/vtrino/nothing", timeout=30)
        assert err.value.code == 404
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux の /proc と glibc が要る")
def test_linux_process_and_malloc_are_available() -> None:
    """Linux（CI・実機）では /proc と mallinfo2 が読める。"""
    assert dm.process_memory()["available"] is True
    assert dm.malloc_stats()["available"] is True


def test_census_counts_memmaps_as_file_backed_not_anon(tmp_path: Path) -> None:
    """np.memmap（N-gram 表など）は file に結び付いた写像として別に数え、anon の合計（RssAnon と比べる値）に入れない。"""
    f = tmp_path / "table.bin"
    f.write_bytes(bytes(4096))

    class Holder:
        def __init__(self) -> None:
            self.table = np.memmap(f, dtype=np.uint8, mode="r", shape=(4096,))
            self.data = np.zeros(1000, dtype=np.uint8)

    got = dm.engine_census(Holder(), min_bytes=1)
    assert got["total_host_bytes"] == 1000 and got["by_root"] == {"data": 1000}
    assert got["file_backed_bytes"] == 4096 and got["file_backed_by_root"] == {"table": 4096}


def test_census_does_not_call_getitem_of_custom_mappings() -> None:
    """dict 以外の Mapping（値を作る・読む __getitem__）は要素を引かず、属性だけを辿る（計測が状態に触れない）。"""
    from collections.abc import Mapping

    class Lazy(Mapping[int, int]):
        def __init__(self) -> None:
            self.calls = 0
            self.store = np.zeros(256, dtype=np.uint8)

        def __getitem__(self, key: int) -> int:
            self.calls += 1
            raise AssertionError("census must not read mapping values")

        def __iter__(self):  # type: ignore[no-untyped-def]
            return iter(range(3))

        def __len__(self) -> int:
            return 3

    class Holder:
        def __init__(self) -> None:
            self.experts = Lazy()

    h = Holder()
    got = dm.engine_census(h, min_bytes=1)
    assert h.experts.calls == 0 and got["by_root"] == {"experts": 256}
