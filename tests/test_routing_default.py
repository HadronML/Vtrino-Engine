"""E-H12d: 動的 P2T の routing の経路の既定（親の決定、ユーザー承認 2026-11-21）と、選ばれた経路の receipt。

既定の決まり方（`resolve_routing`）:
- CUDA graph が有効 → device routing の check（graph で再生）。
- CUDA graph が無い（cuda_graphs off・CPU）→ host routing（eager の device routing は明示の時だけ）。
- 2 段 cache（gpu_slots）→ host routing（device routing は未配線。既定で BLOCK を踏まない）。
- 明示指定（"host"・"check"・"optimistic"）はそのまま使う（2 段 cache と device routing の明示は BLOCK のまま）。
receipt（`Engine.routing_receipt`、request の `P2TReport.routing`・`x_vtrino.routing`、serve の起動 log）に経路名・明示か既定か・
理由を残す。CUDA graph ありの既定は CPU で backend を作れないので、決まり方は純関数で、backend・Engine への伝わり方は CPU の構成で見る。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from tests.test_reference_loader import _write_distribution
from vtrino_engine.backends.base import Sampling
from vtrino_engine.backends.torch_device.backend import (
    RoutingChoice,
    TorchDeviceBackend,
    resolve_routing,
)
from vtrino_engine.backends.torch_device.hybrid import HybridPolicy
from vtrino_engine.engine import Engine, EngineConfig, routing_log_line, toy_geometry
from vtrino_engine.errors import BlockError

GREEDY = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)


# ---- 既定の決まり方（4 通り）と明示 ------------------------------------------------------------------


def test_default_with_cuda_graphs_is_device_check_in_graphs() -> None:
    c = resolve_routing(None, cuda_graphs=True, two_tier=False)
    assert c == RoutingChoice(routing="device_check", source="default", graphs=True,
                              reason="CUDA graphs are on: device routing (check) is the default")
    assert c.mode == "check"


def test_default_without_cuda_graphs_is_host_routing() -> None:
    c = resolve_routing(None, cuda_graphs=False, two_tier=False)
    assert (c.routing, c.source, c.graphs, c.mode) == ("host", "default", False, None)
    assert "CUDA graphs are off" in c.reason and "explicit" in c.reason


def test_default_with_the_two_tier_cache_without_graphs_is_host_routing() -> None:
    c = resolve_routing(None, cuda_graphs=False, two_tier=True)
    assert (c.routing, c.source, c.graphs, c.mode) == ("host", "default", False, None)
    assert "CUDA graphs are off" in c.reason


def test_default_with_the_two_tier_cache_and_graphs_is_device_check() -> None:
    """E-H13 (2): 一致（tf_parity_real 336 行・logits）と速さ（5 条件の全てで host 以下）を示したので、2 段 cache でも CUDA graph が
    有効なら既定は device routing の check（RAM 段のある層は host の計画）。"""
    c = resolve_routing(None, cuda_graphs=True, two_tier=True)
    assert (c.routing, c.source, c.graphs, c.mode) == ("device_check", "default", True, "check")
    assert "two-tier cache" in c.reason


@pytest.mark.parametrize(("requested", "graphs", "routing", "uses_graphs"), [
    ("host", True, "host", False),
    ("host", False, "host", False),
    ("check", True, "device_check", True),
    ("check", False, "device_check", False),
    ("optimistic", True, "device_optimistic", True),
    ("optimistic", False, "device_optimistic", False),
])
def test_explicit_routing_is_used_as_requested(requested: str, graphs: bool, routing: str, uses_graphs: bool) -> None:
    c = resolve_routing(requested, cuda_graphs=graphs, two_tier=False)
    assert (c.routing, c.source, c.graphs) == (routing, "explicit", uses_graphs)
    assert f"device_routing={requested!r}" in c.reason
    assert ("eager" in c.reason) == (routing != "host" and not graphs)


def test_explicit_host_routing_with_the_two_tier_cache_is_allowed() -> None:
    c = resolve_routing("host", cuda_graphs=True, two_tier=True)
    assert (c.routing, c.source) == ("host", "explicit")


def test_explicit_check_with_the_two_tier_cache_is_allowed() -> None:
    """E-H13 (2): 2 段 cache と check の明示は通る（RAM 段の層は host の計画）。"""
    c = resolve_routing("check", cuda_graphs=True, two_tier=True)
    assert (c.routing, c.source, c.graphs) == ("device_check", "explicit", True)
    assert "two-tier cache" in c.reason


def test_explicit_optimistic_with_the_two_tier_cache_blocks() -> None:
    with pytest.raises(BlockError, match="use device_routing='check'"):
        resolve_routing("optimistic", cuda_graphs=True, two_tier=True)


@pytest.mark.parametrize("bad", ["device", "Check", "", 1, True])
def test_unknown_routing_blocks(bad: Any) -> None:
    with pytest.raises(BlockError, match="device_routing must be"):
        resolve_routing(bad, cuda_graphs=True, two_tier=False)


def test_choice_document_is_the_receipt_shape() -> None:
    doc = resolve_routing(None, cuda_graphs=True, two_tier=False).document()
    assert doc == {"routing": "device_check", "source": "default", "graphs": True,
                   "reason": "CUDA graphs are on: device routing (check) is the default"}


# ---- backend（CPU の構成）への伝わり方 ---------------------------------------------------------------


def test_cpu_backend_default_is_host_routing() -> None:
    b = TorchDeviceBackend("cpu")
    assert b.routing_choice == resolve_routing(None, cuda_graphs=False, two_tier=False)
    assert b.device_routing is None  # Engine が DeviceDynamicRouting を作らない


@pytest.mark.parametrize(("requested", "mode"), [("host", None), ("check", "check"), ("optimistic", "optimistic")])
def test_cpu_backend_explicit_routing(requested: str, mode: str | None) -> None:
    b = TorchDeviceBackend("cpu", device_routing=requested)
    assert b.routing_choice.source == "explicit"
    assert b.device_routing == mode


def test_backend_with_the_two_tier_cache_defaults_to_host_and_takes_explicit_check() -> None:
    b = TorchDeviceBackend("cpu", gpu_slots=0, device_slots=True)
    assert (b.routing_choice.routing, b.routing_choice.source) == ("host", "default")  # CPU は CUDA graph が無い
    assert "CUDA graphs are off" in b.routing_choice.reason and b.device_routing is None
    c = TorchDeviceBackend("cpu", gpu_slots=0, device_slots=True, device_routing="check")
    assert c.device_routing == "check" and c.routing_choice.source == "explicit"
    with pytest.raises(BlockError, match="two-tier cache"):
        TorchDeviceBackend("cpu", gpu_slots=0, device_slots=True, device_routing="optimistic")


# ---- Engine の receipt（起動の記録・request・log の文） ----------------------------------------------


def _engine(path: Path, sha: str, routing: str | None, **config: Any) -> Engine:
    backend = TorchDeviceBackend("cpu", policy=HybridPolicy(device_min_tokens=1), device_routing=routing)
    return Engine.from_distribution(path, manifest_sha256=sha, config=EngineConfig(speculative=None, **config), backend=backend)


@pytest.mark.parametrize(("requested", "routing", "source", "device"), [
    (None, "host", "default", False),
    ("host", "host", "explicit", False),
    ("check", "device_check", "explicit", True),
    ("optimistic", "device_optimistic", "explicit", True),
])
def test_engine_receipt_names_the_routing_actually_built(tmp_path: Path, requested: str | None, routing: str, source: str,
                                                          device: bool) -> None:
    from vtrino_engine.backends.torch_device.device_dynamic import DeviceDynamicRouting
    from vtrino_engine.server.app import completion_body

    _, sha = _write_distribution(tmp_path, toy_geometry())
    eng = _engine(tmp_path, sha, requested)
    receipt = eng.routing_receipt
    assert receipt["p2t_mode"] == "dynamic"
    assert (receipt["routing"], receipt["source"], receipt["graphs"]) == (routing, source, False)
    assert isinstance(eng.dynamic, DeviceDynamicRouting) == device
    res = eng.generate([{"role": "user", "content": "hi"}], sampling=GREEDY, max_tokens=2, stop=(), request_id="r")
    assert res.p2t.routing == routing  # request の receipt にも経路名
    assert completion_body("r", res, None)["x_vtrino"]["routing"] == routing  # type: ignore[arg-type]  # 応答の観測（x_vtrino）にも出す
    line = routing_log_line(receipt)
    assert line.startswith(f"routing={routing} ({source}, CUDA graphs: off): {receipt['reason']}")
    assert "execution=" in line and "reserve_slots" in line


def test_engine_receipt_for_the_cpu_reference_backend_is_host(tmp_path: Path) -> None:
    from vtrino_engine.backends.reference.ops import ReferenceBackend

    _, sha = _write_distribution(tmp_path, toy_geometry())
    eng = Engine.from_distribution(tmp_path, manifest_sha256=sha, config=EngineConfig(speculative=None), backend=ReferenceBackend())
    assert eng.routing_receipt == {"p2t_mode": "dynamic", "routing": "host", "source": "default", "graphs": False,
                                   "reason": "the backend has no device routing: host routing",
                                   "execution": eng.execution_plan.document()}


def test_engine_receipt_for_the_fixed_pool(tmp_path: Path) -> None:
    _, sha = _write_distribution(tmp_path, toy_geometry())
    eng = _engine(tmp_path, sha, None, p2t_mode="fixed")
    assert eng.routing_receipt["routing"] == "fixed" and eng.routing_receipt["p2t_mode"] == "fixed"
    assert eng.dynamic is None


def test_engine_blocks_when_the_receipt_and_the_built_routing_disagree(tmp_path: Path) -> None:
    """経路名と実際に作った routing の型が食い違えば起動しない（fail closed。receipt が嘘を言わない）。"""
    _, sha = _write_distribution(tmp_path, toy_geometry())
    backend = TorchDeviceBackend("cpu", policy=HybridPolicy(device_min_tokens=1))
    backend.routing_choice = resolve_routing("check", cuda_graphs=False, two_tier=False)  # device_routing は None のまま
    with pytest.raises(BlockError, match="routing receipt"):
        Engine.from_distribution(tmp_path, manifest_sha256=sha, config=EngineConfig(speculative=None), backend=backend)


def test_serve_logs_the_routing_receipt_at_startup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                   capsys: pytest.CaptureFixture[str]) -> None:
    """`vtrino serve`（配布物）の起動 log に、選ばれた経路の 1 行を出す（標準エラー、英語）。"""
    from vtrino_engine import serve

    _, sha = _write_distribution(tmp_path, toy_geometry())

    class _Server:
        server_address = ("127.0.0.1", 0)

        def serve_forever(self) -> None:
            raise KeyboardInterrupt

        def server_close(self) -> None:
            pass

    monkeypatch.setattr(serve, "make_server", lambda engine, config: _Server())
    code = serve.run_distribution_server(root=str(tmp_path), manifest_sha256=sha, host="127.0.0.1", port=0, max_queue=1,
                                         request_timeout=1.0, backend="torch", device="cpu")
    assert code == 0
    err = capsys.readouterr().err
    assert ("vtrino serve: routing=host (default, CUDA graphs: off): "
            "CUDA graphs are off: host routing is the default (eager device routing is explicit only)") in err
