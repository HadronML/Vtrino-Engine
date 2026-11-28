"""DFlash2 drafter を toy 配布へ入れる検査用ヘルパー（E-F4）。

配布の既存の書出し（test_reference_loader._write_distribution）に drafter の 2 file（drafter/config.json・
drafter/model.safetensors）と manifest の drafter 項目（repo_id・revision・block）・files の pin を足す。
重みは乱数（固定 seed）の toy。実 drafter の重みは使わない。
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from vtrino_engine.backends.base import Geometry
from vtrino_engine.backends.reference.drafter import DrafterShape
from vtrino_engine.dist.io import Tensor as DistTensor
from vtrino_engine.dist.io import TensorSpec, file_pin, json_bytes, safe_path, write_tensors
from vtrino_engine.model.executor import SPEC_TAP_LAYERS

SEED = 20261118
REVISION = "b" * 40
REPO = "toy/PromptRouter-DFlash2"


def drafter_shape(*, hidden: int, vocab: int, layers: tuple[int, ...] = SPEC_TAP_LAYERS) -> DrafterShape:
    """Engine の toy 寸法に合わせた drafter の形（window 3・小さい head）。"""
    return DrafterShape(hidden=hidden, layers=len(layers), heads=2, kv_heads=1, head_dim=8, intermediate=16,
                        layer_ids=layers, vocab=vocab, mask_id=5, rank=4, top_k=3, group=4, taps=2, window=3,
                        rope_theta=10000.0, eps=1e-6)


def random_weights(shape: DrafterShape, seed: int = SEED) -> dict[str, torch.Tensor]:
    """学習側の名前・形状の乱数重み（F32）。base_kernel の先頭は 1（畳み込みを素通しに近くする）。"""
    gen = torch.Generator().manual_seed(seed)
    named = {name: (torch.randn(shp, generator=gen) * 0.2).float() for name, shp in shape.tensor_shapes().items()}
    for name in list(named):
        if name.endswith("base_kernel"):
            named[name][:, 0] = 1.0
    return named


def shape_document(shape: DrafterShape) -> dict[str, Any]:
    """drafter/config.json の内容（形状。block と revision は manifest の drafter 項目）。"""
    doc = asdict(shape)
    doc["layer_ids"] = list(shape.layer_ids)
    return doc


def _raw_tensor(dtype: str, t: torch.Tensor) -> DistTensor:
    """配布の dtype 名（BF16・U8・F8_E4M3・F32）で raw bytes を持つ DistTensor。F8_E4M3 は uint8 の raw code。"""
    if dtype == "BF16":
        raw = t.to(torch.bfloat16).contiguous().view(torch.int16).numpy().tobytes()
    elif dtype in ("U8", "F8_E4M3"):
        raw = t.to(torch.uint8).contiguous().numpy().tobytes()
    elif dtype == "F32":
        raw = t.to(torch.float32).contiguous().numpy().tobytes()
    else:
        raise ValueError(f"unsupported test dtype {dtype}")
    return DistTensor(TensorSpec(dtype, tuple(t.shape)), lambda o, n, raw=raw: raw[o:o + n])


def write_drafter_files(root: Path, shape: DrafterShape, weights: dict[str, torch.Tensor]) -> None:
    """drafter の 2 file を配布 root へ書く（NVFP4 の線形＋BF16 の配布形式・config.json）。weights は論理名の F32。"""
    from vtrino_engine.backends.reference.drafter_nvfp4 import file_tensors

    (root / "drafter").mkdir(parents=True, exist_ok=True)
    tensors = {name: _raw_tensor(dtype, value) for name, (dtype, value) in file_tensors(weights).items()}
    write_tensors(root / "drafter" / "model.safetensors", tensors, chunk_bytes=1 << 16)
    (root / "drafter" / "config.json").write_bytes(json_bytes(shape_document(shape)))



def add_drafter_to_manifest(root: Path, *, block: int | None, revision: str | None = REVISION) -> None:
    """配布の manifest（write_distribution の出力）に drafter 項目と drafter 2 file の pin を足す。block が None なら項目を入れない。"""
    manifest_path = root / "vtrino-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for name in ("drafter/config.json", "drafter/model.safetensors"):
        manifest["files"][name] = file_pin(safe_path(root, name))
    if block is not None:
        manifest["drafter"] = {"repo_id": REPO, "revision": revision, "block": block}
    manifest_path.write_bytes(json_bytes(manifest))


def write_distribution_with_drafter(root: Path, g: Geometry, *, block: int, shape: DrafterShape | None = None,
                                    weights: dict[str, torch.Tensor] | None = None, revision: str = REVISION, budget: int = 480) -> str:
    """toy 配布（geometry g）に drafter を入れ、manifest の SHA を返す。shape・weights は既定で g の寸法の乱数。"""
    from tests.test_reference_loader import _write_distribution

    _, sha = _write_distribution(root, g, budget=budget)
    del sha
    use_shape = shape if shape is not None else drafter_shape(hidden=g.hidden, vocab=g.vocab)
    use_weights = weights if weights is not None else random_weights(use_shape)
    write_drafter_files(root, use_shape, use_weights)
    add_drafter_to_manifest(root, block=block, revision=revision)
    return file_pin(root / "vtrino-manifest.json")["sha256"]
