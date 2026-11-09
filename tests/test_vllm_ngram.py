"""vLLM 未導入で差し込み契約・標準 loader との接続を検査する。"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from test_ngram import KEY, make_table

from vtrino_vllm.config import VtrinoSettings
from vtrino_vllm.errors import BlockError
from vtrino_vllm.vllm_ngram import bridge_config, make_nvme_embedding


def config() -> Any:
    """本物と同じ入力属性だけを持つ設定。GPU の実行を模倣しない。"""
    return SimpleNamespace(model_config=SimpleNamespace(architecture="Qwen4ExpForCausalLM",
                           hf_text_config=SimpleNamespace(ple_layer_ids=[2], ple_embedding_dtype="float8_e4m3fn")),
                           scheduler_config=SimpleNamespace(max_num_batched_tokens=8),
                           parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1),
                           speculative_config=None, engram_config=None, load_config=SimpleNamespace(load_format="safetensors", safetensors_load_strategy=None))


def test_bridge_configuration_rejects_conflicts() -> None:
    """明示的な offload と配置の矛盾、寸法・容量上限を検査する。"""
    cfg = config()
    bridge_config(cfg, VtrinoSettings(), SimpleNamespace)
    assert cfg.engram_config.cpu_offload is True
    with pytest.raises(BlockError, match="矛盾"):
        bridge_config(cfg, VtrinoSettings(ngram="gpu"), SimpleNamespace)
    for attr, value in (("max_num_batched_tokens", 9000),):
        cfg = config()
        setattr(cfg.scheduler_config, attr, value)
        with pytest.raises(BlockError):
            bridge_config(cfg, VtrinoSettings(), SimpleNamespace)
    cfg = config()
    cfg.model_config.hf_text_config.ple_embedding_dtype = "bfloat16"
    with pytest.raises(BlockError):
        bridge_config(cfg, VtrinoSettings(), SimpleNamespace)
    cfg = config()
    cfg.parallel_config.data_parallel_size = 2
    with pytest.raises(BlockError):
        bridge_config(cfg, VtrinoSettings(), SimpleNamespace)


class FakeDevice(torch.nn.Module):
    """vLLM の create_weights と標準 scale loader の最小契約。"""

    def __init__(self, rows: int, width: int, **kwargs: Any) -> None:
        super().__init__()
        self.org_vocab_size = rows
        self.embedding_dim = width
        self.weight = torch.nn.Parameter(self.allocate_embedding_weight(rows, width, torch.float8_e4m3fn), requires_grad=False)
        self.weight_scale = torch.nn.Parameter(torch.tensor([-1.0]), requires_grad=False)

    def allocate_embedding_weight(self, rows: int, width: int, dtype: torch.dtype) -> torch.Tensor:
        return torch.empty(rows, width, dtype=dtype)

    def weight_loader(self, param: torch.Tensor, value: torch.Tensor) -> None:
        param.data.copy_(value)


def test_nvme_backend_standard_loader_prefetch_and_finalize(tmp_path: Path) -> None:
    """checkpoint 全行・scale を通し、chunk の先読みと forward の同値を確認する。"""
    _, weight = make_table(tmp_path)
    cls = make_nvme_embedding(FakeDevice, lambda f: f, VtrinoSettings(ngram="nvme", nvme_dir=str(tmp_path), ngram_prefetch_tokens=8))
    module = cls(128, 4, num_ngram_heads=2, prefix=KEY.removesuffix(".weight"))
    try:
        assert module.weight.device.type == "meta"
        ids = torch.tensor([[2, 3], [127, 0]])
        with pytest.raises(BlockError, match="欠落"):
            module.queue_ids(ids)
        module.weight_loader(module.weight, weight[:64], checkpoint_start=0)
        module.weight_loader(module.weight, weight[64:], checkpoint_start=64)
        with pytest.raises(BlockError, match="重複"):
            module.weight_loader(module.weight, weight[:64], checkpoint_start=0)
        module.weight_loader(module.weight_scale, torch.tensor([0.125]))
        module.queue_ids(ids)
        module.start_prefetch(torch.zeros(2, 8), ids)
        with pytest.raises(BlockError, match="不一致"):
            module.queue_ids(ids + 1)
        result = module(torch.zeros(2, 8))
        np.testing.assert_array_equal(result.view(torch.uint8).numpy(), weight.view(torch.uint8)[ids].flatten(-2).numpy())
        assert result.dtype == weight.dtype
        with pytest.raises(BlockError, match="先読みが無い"):
            module(torch.zeros(2, 8))
        module.queue_ids(torch.tensor([[1, 0]]))
        assert module(torch.zeros(1, 8)).shape == (1, 8)
    finally:
        module.table.close()


def test_nvme_checkpoint_mismatch_is_blocked(tmp_path: Path) -> None:
    """ファイル SHA だけでなく通常 checkpoint との値の一致も必須。"""
    _, weight = make_table(tmp_path)
    cls = make_nvme_embedding(FakeDevice, lambda f: f, VtrinoSettings(ngram="nvme", nvme_dir=str(tmp_path)))
    module = cls(128, 4, num_ngram_heads=2, prefix=KEY.removesuffix(".weight"))
    try:
        bad = torch.ones_like(weight)
        with pytest.raises(BlockError, match="値が不一致"):
            module.weight_loader(module.weight, bad)
        module.weight_loader(module.weight, weight)
        with pytest.raises(BlockError, match="scale"):
            module.queue_ids(torch.tensor([[0, 1]]))
    finally:
        module.table.close()
