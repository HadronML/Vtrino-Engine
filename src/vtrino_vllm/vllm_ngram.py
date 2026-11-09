"""Engram 設定への橋渡しと SHA 検査付き NVMe backend の登録。vLLM は遅延 import。"""
from __future__ import annotations

import atexit
import importlib
import importlib.util
import logging
from collections.abc import Callable
from concurrent.futures import Future
from functools import wraps
from pathlib import Path
from typing import Any

from vtrino_vllm.config import VtrinoSettings
from vtrino_vllm.errors import BlockError
from vtrino_vllm.ngram import MmapTable, RawRows, engram_options, manifest_path
from vtrino_vllm.patches import PatchTarget, verify_patch_targets

# 正式な Engram 設定はあるが general plugin から設定を変更する拡張点は無い。
CONFIG_TARGETS: tuple[PatchTarget, ...] = (
    PatchTarget("config/vllm.py", "057b0a7f80db28522ee46b41f9ae5bd7a0c1998a08e111c5a6ddcb8c08f07f8d"),
)
NVME_TARGETS: tuple[PatchTarget, ...] = (
    PatchTarget("models/qwen4_exp/nvidia/ngram_embedding.py", "7c3f00b5b77b364062dd28b49f3fc43c52fd74b7b0d63a32870937eb10ff16e4"),
    PatchTarget("models/qwen4_exp/common/ngram_embedding.py", "1392f51ccf0b610542bf05c3021271bf6754221d9616ff92831b94f79fc3a892"),
    PatchTarget("models/qwen4_exp/common/ple.py", "585fabb01a14f8071251e52891843cdc1340f75b4d7173abf4748e2ba8746b76"),
    PatchTarget("models/qwen4_exp/nvidia/model_state.py", "a5b062d0354f82b93ee78f0e5d9089fd011a073c817b6ee0d61e99536e54b3a4"),
    PatchTarget("models/qwen4_exp/nvidia/model.py", "b90aa88d8a0969f3f69c6da7a21bb089fc65a715bc872694c646ab9651855e84"),
)
_INSTALLED: VtrinoSettings | None = None
logger = logging.getLogger(__name__)


def bridge_config(config: Any, settings: VtrinoSettings, engram_class: Callable[..., Any]) -> None:
    """モデル構築・group 初期化の前に標準 Engram 設定を解決する。矛盾は拒否。"""
    model = config.model_config
    if model is None or model.architecture not in {"Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration"}:
        raise BlockError("部品C は Qwen4Exp のみ対応")
    text = model.hf_text_config
    if len(text.ple_layer_ids) != 1 or getattr(text, "ple_embedding_dtype", None) != "float8_e4m3fn":
        raise BlockError("部品C の容量式は PLE 1表・明示的 float8_e4m3fn が必要")
    if config.scheduler_config.max_num_batched_tokens > settings.ngram_prefetch_tokens:
        raise BlockError("max_num_batched_tokens が ngram_prefetch_tokens を超える（黙って短縮しない）")
    parallel = config.parallel_config
    if (parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1 or parallel.data_parallel_size != 1
            or config.speculative_config is not None):
        raise BlockError("部品C 初回は TP1/PP1/DP1・speculative 無効のみ対応")
    if settings.ngram == "nvme" and config.load_config.load_format not in {"auto", "safetensors"}:
        raise BlockError("N-gram NVMe は標準 safetensors loader のみ対応")
    if settings.ngram == "nvme":
        if config.load_config.safetensors_load_strategy not in {None, "lazy"}:
            raise BlockError("N-gram NVMe は safetensors_load_strategy=lazy が必要")
        if config.load_config.safetensors_load_strategy is None:
            logger.info("N-gram NVMe: 未指定の safetensors_load_strategy を lazy に解決する")
            config.load_config.safetensors_load_strategy = "lazy"
    options = engram_options(settings)
    if config.engram_config is not None and any(
        getattr(config.engram_config, key) not in (None, value) for key, value in options.items()
    ):
        raise BlockError("明示された Engram 設定と Vtrino の N-gram 配置が矛盾")
    config.engram_config = engram_class(**options)


def make_nvme_embedding(base: Any, eager_break: Callable[..., Any], settings: VtrinoSettings) -> Any:
    """標準 DeviceEmbedding の loader/scale を残し、weight storage と gather だけを置き換える。"""
    import torch

    class NvmeEmbedding(base):  # type: ignore[misc]
        """全表は meta parameter、実データは SHA 検査済み読み取り専用 mmap に保持する。"""

        supports_prefetch = True

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._future: Future[RawRows] | None = None
            self._ids: torch.Tensor | None = None
            self._coverage: list[tuple[int, int]] = []
            self._validated = False
            super().__init__(*args, **kwargs)
            heads = kwargs["num_ngram_heads"]
            self.table = MmapTable(manifest_path(settings), cache_bytes=settings.ngram_cache_bytes,
                                   max_lookup_rows=settings.ngram_prefetch_tokens * heads)
            try:
                spec = self.table.manifest
                if (spec.rows != self.org_vocab_size or spec.width != self.embedding_dim
                        or spec.weight_key != kwargs["prefix"] + ".weight" or self.weight.dtype != torch.float8_e4m3fn):
                    raise BlockError("N-gram 配布表と実モデルの名前・shape・dtype が不一致")
            except BaseException:
                self.table.close()
                raise
            self._heads = heads
            atexit.register(self.table.close)

        def allocate_embedding_weight(self, num_embeddings: int, embedding_dim: int, dtype: torch.dtype) -> torch.Tensor:
            """表は GPU/RAM に確保しない。loader の形状検査用 parameter のみ持つ。"""
            if dtype != torch.float8_e4m3fn:
                raise BlockError("N-gram NVMe は既存 FP8 のみ対応（再量子化しない）")
            return torch.empty(num_embeddings, embedding_dim, dtype=dtype, device="meta")

        def weight_loader(self, param: torch.Tensor, loaded_weight: torch.Tensor, checkpoint_start: int | None = None) -> None:
            """標準 loader の値を連続行ファイルと照合し、表の全行 coverage を記録する。"""
            if param is not self.weight:
                self._validated = False
                super().weight_loader(param, loaded_weight)
                return
            self._validated = False
            if loaded_weight.ndim != 2:
                raise BlockError("N-gram checkpoint は2次元の表が必要")
            start = 0 if checkpoint_start is None else checkpoint_start
            end = start + loaded_weight.shape[0]
            if (loaded_weight.dtype != self.weight.dtype
                    or loaded_weight.shape[1] != self.embedding_dim or not 0 <= start < end <= self.org_vocab_size):
                raise BlockError("N-gram checkpoint の行範囲・dtype・shape が不正")
            if any(start < b and a < end for a, b in self._coverage):
                raise BlockError("N-gram checkpoint の行範囲が重複")
            # 大きい tensor を H2D/全コピーせず、上限付きの小分けで byte 一致を検査する。
            batch = self.table.max_lookup_rows
            for row in range(start, end, batch):
                stop = min(end, row + batch)
                expected = self.table.read_segment(row, stop)
                actual = loaded_weight[row - start:stop - start].contiguous().view(torch.uint8).cpu().numpy().tobytes()
                if actual != expected:
                    raise BlockError("N-gram checkpoint と NVMe 表の値が不一致")
            self._coverage.append((start, end))

        def validate_loaded(self) -> None:
            """全行・scale の欠落を実 lookup 前に拒否する。"""
            if self._validated:
                return
            cursor = 0
            for start, end in sorted(self._coverage):
                if start != cursor:
                    raise BlockError("N-gram checkpoint の行が欠落")
                cursor = end
            if cursor != self.org_vocab_size or self.weight_scale.numel() != 1 or self.weight_scale.item() != self.table.scale:
                raise BlockError("N-gram checkpoint の全行または global scale が不一致・欠落")
            self._validated = True

        def queue_ids(self, ids: torch.Tensor) -> None:
            """入力準備時、確定済み token の行を先読みする。別 chunk への取り違えは拒否。"""
            self.validate_loaded()
            host_ids = ids.detach().to(device="cpu", dtype=torch.int64)
            if self._future is not None:
                if self._ids is None or not torch.equal(self._ids, host_ids):
                    raise BlockError("N-gram 未消費 chunk と次の入力が不一致")
                return
            self._ids = host_ids.clone()
            self._future = self.table.prefetch(host_ids.numpy())

        @eager_break
        def start_prefetch(self, hidden_states: torch.Tensor, ngram_ids: torch.Tensor) -> None:
            """標準の前層 hook も使う。入力準備で既に投機なし先読み済みなら再読しない。"""
            self.queue_ids(ngram_ids)

        @eager_break
        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            """先読みを join し同 dtype で転送。転送完了まで CPU 所有配列を保持する。"""
            if self._future is None:
                raise BlockError("N-gram 先読みが無い（forward を黙って同期 lookup にしない）")
            if self._ids is None or self._ids.shape != (hidden_states.shape[0], self._heads):
                raise BlockError("N-gram 先読み chunk の shape が不一致")
            raw = self._future.result()
            result = torch.from_numpy(raw).view(self.weight.dtype).to(hidden_states.device)
            self._future = None
            self._ids = None
            return result.flatten(-2)

    return NvmeEmbedding


def install_ngram(settings: VtrinoSettings, root: Path | None = None) -> None:
    """全 process で差し込む。SHA 不一致は import/上書きの前に BLOCK する。"""
    global _INSTALLED
    if _INSTALLED is not None:
        if _INSTALLED != settings:
            raise BlockError("同 process で N-gram 配置設定を変更できない")
        return
    spec = importlib.util.find_spec("vllm")
    if spec is None or spec.submodule_search_locations is None:
        raise BlockError("vLLM root を特定できない")
    actual_root = Path(next(iter(spec.submodule_search_locations)))
    if root is not None and root.resolve() != actual_root.resolve():
        raise BlockError("SHA 検査 root と実際に import する vLLM root が不一致")
    root = actual_root
    targets = CONFIG_TARGETS + (NVME_TARGETS if settings.ngram == "nvme" else ())
    verify_patch_targets(root, targets)
    config_module = importlib.import_module("vllm.config.vllm")
    engram_class = importlib.import_module("vllm.config.engram").EngramConfig
    cls = config_module.VllmConfig
    original = cls._resolve_and_verify_engram_config

    @wraps(original)
    def resolve(config: Any) -> Any:
        bridge_config(config, settings, engram_class)
        return original(config)

    # 全対象 import と class 作成も成功してから上書きする。
    if settings.ngram == "nvme":
        if not importlib.import_module("vllm.platforms").current_platform.is_cuda():
            raise BlockError("N-gram NVMe 差し込みは NVIDIA CUDA のみ対応")
        common = importlib.import_module("vllm.models.qwen4_exp.common.ngram_embedding")
        nvidia: Any = importlib.import_module("vllm.models.qwen4_exp.nvidia.ngram_embedding")
        state = importlib.import_module("vllm.models.qwen4_exp.nvidia.model_state")
        eager_break = importlib.import_module("vllm.compilation.breakable_cudagraph").eager_break_during_capture
        nvme_cls = make_nvme_embedding(common.Qwen4ExpPLEDeviceEmbedding, eager_break, settings)
        original_prepare = state.Qwen4ExpModelState.prepare_inputs

        @wraps(original_prepare)
        def prepare(model_state: Any, input_batch: Any, req_states: Any) -> Any:
            inputs = original_prepare(model_state, input_batch, req_states)
            # この時点で prefill chunk と直前に sample された decode token が確定している。
            if model_state.uses_ngram_embedding:
                ids = input_batch.input_ids[:input_batch.num_tokens_after_padding]
                for module in model_state.model.modules():
                    if isinstance(module, nvidia.Qwen4ExpNGramEmbedding):
                        rows = module.compute_ngram_ids(ids, inputs["query_start_loc"], inputs["ngram_context"])
                        module.ngram_embedding.queue_ids(rows)
            return inputs

        nvidia.Qwen4ExpPLEDeviceEmbedding = nvme_cls
        state.Qwen4ExpModelState.prepare_inputs = prepare
    cls._resolve_and_verify_engram_config = resolve
    _INSTALLED = settings
