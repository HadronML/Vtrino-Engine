"""SHA固定hookをtoy moduleへ実装と同じ入口から登録して検査する。"""

from __future__ import annotations

import hashlib
import importlib.machinery
import pickle
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from test_server_bridge import request

from vtrino_vllm import vllm_server as backend
from vtrino_vllm.config import VtrinoSettings
from vtrino_vllm.errors import BlockError
from vtrino_vllm.p2t import EXPERTS, LAYERS, toy_params
from vtrino_vllm.patches import PatchTarget
from vtrino_vllm.server_bridge import WorkerBridge
from vtrino_vllm.turn_store import TurnStore


@pytest.fixture(scope="module")
def params() -> Any:
    """既存toy重みをmodule内で共有する。"""
    return toy_params()


class ToyBackend:
    """実device集約の代わりにtoy runnerのmask前logitを渡す。"""

    bridge: WorkerBridge

    def prepare(self, bridge: WorkerBridge) -> None:
        """model呼出し前にpoolを受け取る。"""
        self.bridge = bridge
        assert bridge.pool_spans()

    def finish(self, bridge: WorkerBridge) -> None:
        """toyの同期観測は既に全層済み。"""
        assert bridge is self.bridge


def test_real_install_and_runner_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, params: Any) -> None:
    """標準変換→pickle転送→新規→prepare→forward→decode→完了通知の正経路。"""
    gate = tmp_path / "gate.py"
    gate.write_bytes(b"# toy\n")
    monkeypatch.setattr(backend, "TARGETS", (PatchTarget("gate.py", hashlib.sha256(gate.read_bytes()).hexdigest()),))
    monkeypatch.setattr(backend, "_INSTALLED", None)
    fake = types.ModuleType("vllm")
    fake.__spec__ = importlib.machinery.ModuleSpec("vllm", loader=None, is_package=True)
    fake.__spec__.submodule_search_locations = [str(tmp_path)]
    monkeypatch.setitem(sys.modules, "vllm", fake)
    events: list[str] = []
    device = ToyBackend()

    class ValidationError(ValueError):
        def __init__(self, message: str, **kwargs: Any) -> None:
            super().__init__(message)

    class Protocol:
        def to_sampling_params(self, max_tokens: int, defaults: Any) -> Any:
            events.append("standard-sampling")
            return SimpleNamespace(extra_args=dict(self.vllm_xargs), max_tokens=max_tokens, temperature=1.0)

    class Serving:
        def _effective_chat_template_kwargs(self, req: Any) -> Any:
            return {"reasoning_effort": "medium", **(req.chat_template_kwargs or {})}

    class Config:
        def _resolve_and_verify_engram_config(self) -> None:
            events.append("standard-config")

    class Scheduler:
        def __init__(self) -> None:
            self.requests: dict[str, Any] = {}
            self.output: Any = None

        def _free_request(self, req: Any, delay_free_blocks: bool = False) -> None:
            del self.requests[req.request_id]

        def schedule(self, throttle_prefills: bool = False) -> Any:
            return self.output

    class Runner:
        def prepare_inputs(self, out: Any, *args: Any, **kwargs: Any) -> Any:
            events.append("standard-prepare")
            return SimpleNamespace(req_ids=list(out.num_scheduled_tokens))

        def execute_model(self, out: Any, intermediate_tensors: Any = None, dummy_run: bool = False, **kwargs: Any) -> str:
            if dummy_run:
                return "dummy"
            if out.num_scheduled_tokens:
                self.prepare_inputs(out, None, None, 0)
                events.append("model")
                if getattr(self, "fail", False):
                    raise RuntimeError("toy model失敗")
                for layer in range(LAYERS):
                    n = out.total_num_scheduled_tokens
                    device.bridge.observe_layer(layer, np.zeros((n, EXPERTS)))
            return "standard-result"

    def warmup(runner: Any, *args: Any) -> str:
        """通常requestと同じexecute経路を使う標準JIT warmupを再現する。"""
        assert runner._vtrino_warmup is True
        return runner.execute_model(SimpleNamespace(num_scheduled_tokens={}))

    modules = {
        "vllm.entrypoints.openai.chat_completion.protocol": {"ChatCompletionRequest": Protocol},
        "vllm.entrypoints.openai.chat_completion.serving": {"OpenAIServingChat": Serving},
        "vllm.exceptions": {"VLLMValidationError": ValidationError},
        "vllm.config.vllm": {"VllmConfig": Config},
        "vllm.v1.core.sched.scheduler": {"Scheduler": Scheduler},
        "vllm.v1.worker.gpu.model_runner": {"GPUModelRunner": Runner},
        "vllm.v1.worker.gpu.warmup": {"_warmup_kernels": warmup},
    }
    for name, attrs in modules.items():
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    original = Protocol.to_sampling_params
    gate.write_bytes(b"changed")
    with pytest.raises(BlockError, match="SHA"):
        backend.install_server(VtrinoSettings(), tmp_path)
    assert Protocol.to_sampling_params is original
    gate.write_bytes(b"# toy\n")
    backend.install_server(VtrinoSettings(), tmp_path)
    backend.install_server(VtrinoSettings(), tmp_path)
    req = request()
    Serving()._effective_chat_template_kwargs(req)
    sp = Protocol.to_sampling_params(req, 200000, {})
    assert sp.max_tokens == 65536 and sp.extra_args["vtrino_effort"] == "medium"
    with pytest.raises(ValidationError, match="65536"):
        Protocol.to_sampling_params(request(max_tokens=65537), 1, {})
    new = SimpleNamespace(req_id="a", prompt_token_ids=[1, 2, 3], sampling_params=sp, num_computed_tokens=0)
    sp.max_tokens = 3
    scheduler = Scheduler()
    core_req = SimpleNamespace(request_id="a", _all_token_ids=[1, 2, 3], output_token_ids=[], status=SimpleNamespace(name="RUNNING"))
    scheduler.requests["a"] = core_req

    def step(new_reqs: list[Any], start: int, n: int, finished: set[str] | None = None, preempted: set[str] | None = None) -> Any:
        """標準scheduler dataclassに対応したtoy出力。"""
        scheduler.output = SimpleNamespace(
            scheduled_new_reqs=new_reqs,
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=[] if new_reqs or n == 0 else ["a"], num_computed_tokens=[] if new_reqs or n == 0 else [start]
            ),
            num_scheduled_tokens={"a": n} if n else {},
            total_num_scheduled_tokens=n,
            finished_req_ids=finished or set(),
            preempted_req_ids=preempted or set(),
        )
        # 実MP executorと同じpickleで追加metadataの脱落を検査する。
        return pickle.loads(pickle.dumps(scheduler.schedule()))

    runner = Runner()
    assert runner.execute_model(SimpleNamespace(), dummy_run=True) == "dummy"
    warmup_module: Any = sys.modules["vllm.v1.worker.gpu.warmup"]
    assert warmup_module._warmup_kernels(runner) == "standard-result"
    assert runner._vtrino_warmup is False
    with pytest.raises(BlockError, match="metadata"):
        runner.execute_model(SimpleNamespace())
    with pytest.raises(ValidationError):
        Serving()._effective_chat_template_kwargs(request(use_beam_search=True))
    first = step([new], 0, 3)
    with pytest.raises(BlockError, match="部品B"):
        runner.execute_model(first)
    bridge = WorkerBridge(TurnStore(max_records=4), params, VtrinoSettings())
    backend.bind_runner(runner, bridge, device)
    assert runner.execute_model(first) == "standard-result"
    assert events[-2:] == ["standard-prepare", "model"]
    core_req._all_token_ids.append(9)
    core_req.output_token_ids.append(9)
    runner.execute_model(step([], 3, 1))
    flow = bridge.flows["a"]
    mass = flow.decode_mass.copy()
    runner.execute_model(step([], 0, 0, preempted={"a"}))
    runner.execute_model(step([new], 0, 4))
    assert bridge.flows["a"] is flow
    np.testing.assert_array_equal(flow.decode_mass, mass)
    core_req.output_token_ids.append(10)
    core_req.status.name = "FINISHED_STOPPED"
    scheduler._free_request(core_req)
    runner.execute_model(step([], 0, 0, {"a"}))
    assert len(bridge.store) == 1
    assert not bridge.flows
    scheduler.requests["a"] = core_req
    runner.fail = True
    with pytest.raises(RuntimeError, match="toy model"):
        runner.execute_model(step([new], 0, 3))
    assert len(bridge.store) == 1 and not bridge.flows
    with pytest.raises(BlockError, match="変更"):
        backend.install_server(VtrinoSettings(max_output_tokens=10), tmp_path)
