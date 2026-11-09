"""実 install 関数を fake module で通し、SHA と入力準備 hook を検査する。"""
from __future__ import annotations

import hashlib
import importlib.machinery
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from test_ngram import KEY, make_table
from test_vllm_ngram import FakeDevice, config

from vtrino_vllm import vllm_ngram as backend
from vtrino_vllm.config import VtrinoSettings
from vtrino_vllm.errors import BlockError
from vtrino_vllm.patches import PatchTarget


def test_install_hooks_with_sha_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """実際の登録・標準 hash 呼出し・先読み・消費までを検査する。GPU は模倣しない。"""
    _, weight = make_table(tmp_path)
    settings = VtrinoSettings(ngram="nvme", nvme_dir=str(tmp_path), ngram_prefetch_tokens=8)
    gate = tmp_path / "gate.py"
    gate.write_bytes(b"# toy\n")
    target = PatchTarget("gate.py", hashlib.sha256(gate.read_bytes()).hexdigest())
    monkeypatch.setattr(backend, "_INSTALLED", None)
    monkeypatch.setattr(backend, "CONFIG_TARGETS", (target,))
    monkeypatch.setattr(backend, "NVME_TARGETS", ())
    fake_vllm = types.ModuleType("vllm")
    fake_vllm.__spec__ = importlib.machinery.ModuleSpec("vllm", loader=None, is_package=True)
    fake_vllm.__spec__.submodule_search_locations = [str(tmp_path)]
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    events: list[str] = []

    class FakeConfig:
        def _resolve_and_verify_engram_config(self) -> None:
            events.append("standard-resolve")

    class FakeNgram(torch.nn.Module):
        def compute_ngram_ids(self, tokens: torch.Tensor, starts: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
            events.append("upstream-hash")
            return torch.stack((tokens, tokens + 1), dim=-1)

    class FakeState:
        def prepare_inputs(self, batch: Any, states: Any) -> dict[str, torch.Tensor]:
            events.append("standard-prepare")
            return {"query_start_loc": torch.tensor([0, 2]), "ngram_context": torch.zeros(1, 2)}

    modules = {
        "vllm.platforms": {"current_platform": SimpleNamespace(is_cuda=lambda: True)},
        "vllm.config.vllm": {"VllmConfig": FakeConfig},
        "vllm.config.engram": {"EngramConfig": SimpleNamespace},
        "vllm.models.qwen4_exp.common.ngram_embedding": {"Qwen4ExpPLEDeviceEmbedding": FakeDevice},
        "vllm.models.qwen4_exp.nvidia.ngram_embedding": {"Qwen4ExpNGramEmbedding": FakeNgram},
        "vllm.models.qwen4_exp.nvidia.model_state": {"Qwen4ExpModelState": FakeState},
        "vllm.compilation.breakable_cudagraph": {"eager_break_during_capture": lambda f: f},
    }
    for name, fields in modules.items():
        module = types.ModuleType(name)
        module.__dict__.update(fields)
        monkeypatch.setitem(sys.modules, name, module)
    gate.write_bytes(b"# changed\n")
    with pytest.raises(BlockError, match="SHA"):
        backend.install_ngram(settings, tmp_path)
    assert backend._INSTALLED is None
    gate.write_bytes(b"# toy\n")
    backend.install_ngram(settings, tmp_path)
    backend.install_ngram(settings, tmp_path)
    cfg = config()
    FakeConfig._resolve_and_verify_engram_config(cfg)
    assert cfg.engram_config.cpu_offload is False
    assert cfg.load_config.safetensors_load_strategy == "lazy"
    assert events == ["standard-resolve"]
    nvidia: Any = sys.modules["vllm.models.qwen4_exp.nvidia.ngram_embedding"]
    cls = nvidia.Qwen4ExpPLEDeviceEmbedding
    embedding = cls(128, 4, num_ngram_heads=2, prefix=KEY.removesuffix(".weight"))
    try:
        embedding.weight_loader(embedding.weight, weight)
        embedding.weight_loader(embedding.weight_scale, torch.tensor([0.125]))
        ngram = FakeNgram()
        ngram.ngram_embedding = embedding
        state = FakeState()
        state.model = ngram
        state.uses_ngram_embedding = True
        batch = SimpleNamespace(input_ids=torch.tensor([1, 4]), num_tokens_after_padding=2)
        state.prepare_inputs(batch, None)
        assert events[-2:] == ["standard-prepare", "upstream-hash"]
        result = embedding(torch.zeros(2, 8))
        expected = weight.view(torch.uint8)[torch.tensor([[1, 2], [4, 5]])].flatten(-2)
        assert torch.equal(result.view(torch.uint8), expected)
    finally:
        embedding.table.close()
    with pytest.raises(BlockError, match="変更できない"):
        backend.install_ngram(VtrinoSettings(ngram="gpu"), tmp_path)
