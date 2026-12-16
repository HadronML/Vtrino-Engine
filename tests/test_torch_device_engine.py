"""toy 全体の一致: 48 層×512 expert の配布物で、reference と torch(cpu) の engine が同じ greedy token 列を生成する。

- greedy は `Sampling(temperature=0)`（backend の sample が logits の argmax を返す）。chooser は使わない（logits を通す）。
- 経路の両方を通す: prefill（プロンプト長 ≥ しきい値 16）は device 経路、decode（1 token）は CPU 経路。
- 重い（48 層の forward）。短い生成（3 token）に限る（実行時間の目安: 約 50 秒）。
"""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from tests.conftest import ensure_native_moe_lib
from tests.test_reference_loader import _write_distribution
from vtrino_engine.backends.base import Sampling
from vtrino_engine.backends.reference.ops import ReferenceBackend
from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
from vtrino_engine.backends.torch_device.hybrid import HybridPolicy
from vtrino_engine.engine import Engine, EngineConfig, toy_geometry

STEPS = 3
GREEDY = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)


def _toy_distribution(root: Path) -> str:
    """48 層×512 expert（P2T 固定寸法）の toy 配布を書き、manifest の SHA を返す。"""
    _, sha = _write_distribution(root, toy_geometry())
    return sha


def _greedy(engine: Engine) -> tuple[tuple[int, ...], int]:
    """greedy（argmax）で生成し、生成 token 列と prompt 長を返す。"""
    messages = [{"role": "user", "content": "hi"}]
    result = engine.generate(messages, sampling=GREEDY, max_tokens=STEPS, stop=(), request_id="toy-greedy")
    return result.generated, result.usage.prompt_tokens


def test_torch_cpu_engine_generates_the_same_greedy_tokens_as_reference(tmp_path: Path) -> None:
    """toy 全体: reference と torch(cpu) の engine が同じ greedy token 列を返す（prefill は device、decode は CPU の経路）。"""
    ensure_native_moe_lib()
    sha = _toy_distribution(tmp_path)
    ref = Engine.from_distribution(tmp_path, manifest_sha256=sha, config=EngineConfig(speculative=None))
    dev = Engine.from_distribution(tmp_path, manifest_sha256=sha, config=EngineConfig(speculative=None),
                                   backend=TorchDeviceBackend("cpu", policy=HybridPolicy(device_min_tokens=16)))
    assert type(ref.backend) is ReferenceBackend
    assert isinstance(dev.backend, TorchDeviceBackend)
    ref_tokens, ref_prompt = _greedy(ref)
    dev_tokens, dev_prompt = _greedy(dev)
    assert ref_prompt == dev_prompt
    assert len(ref_tokens) == STEPS and ref_tokens == dev_tokens
    # 両経路が実際に使われたことを確かめる（prefill は device、decode は CPU。silent な片側だけの成功を防ぐ）。
    assert isinstance(dev.backend, TorchDeviceBackend)
    counts = dev.backend.route_counts
    assert counts["device"] > 0 and counts["cpu"] > 0


def test_engine_without_backend_argument_stays_reference(tmp_path: Path) -> None:
    """backend を省略した既存の呼出しは従来どおり ReferenceBackend（既存挙動は変えない）。"""
    sha = _toy_distribution(tmp_path)
    eng = Engine.from_distribution(tmp_path, manifest_sha256=sha, config=EngineConfig(speculative=None))
    assert type(eng.backend) is ReferenceBackend
