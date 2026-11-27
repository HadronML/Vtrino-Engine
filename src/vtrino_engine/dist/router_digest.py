"""学習側combined routerの両family digestをstreamingで再現する。"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

import numpy as np

from vtrino_engine.dist.io import CHUNK, Tensor
from vtrino_engine.errors import BlockError


def combined_router_digest(data: Mapping[str, Tensor]) -> str:
    """gb2_loop_prompt.digestとgb2_loop_ep2_prompt.digestの名前/dtype/shape/raw規則を保持する。"""
    wanted = {"prefill.trunk", "prefill.head", "prefill.bias", "prefill.base", "decode.prior", "decode.weights"}
    if set(data) != wanted:
        raise BlockError("BLOCK combined router digest tensor set mismatch")
    families: dict[str, str] = {}
    for family in ("prefill", "decode"):
        digest = hashlib.sha256()
        for key in sorted(n for n in data if n.startswith(family + ".")):
            name = key.split(".", 1)[1]
            tensor = data[key]
            dtype = "F64" if key == "decode.prior" else "F32"
            if tensor.spec.dtype != dtype:
                raise BlockError("BLOCK combined router digest dtype mismatch")
            torch_dtype = "torch.float64" if dtype == "F64" else "torch.float32"
            digest.update(repr((name, torch_dtype, tensor.spec.shape)).encode())
            for offset in range(0, tensor.spec.size, CHUNK):
                raw = tensor.read(offset, min(CHUNK, tensor.spec.size - offset))
                if not np.isfinite(np.frombuffer(raw, dtype="<f8" if dtype == "F64" else "<f4")).all():
                    raise BlockError("BLOCK non-finite combined router digest input")
                digest.update(raw)
        families[family] = digest.hexdigest()
    return hashlib.sha256(json.dumps(families, sort_keys=True, allow_nan=False).encode()).hexdigest()


def check_combined_router(data: Mapping[str, Tensor], config: dict[str, Any], *, layers: int, experts: int) -> str:
    """両familyの形状と元digestを検査する。出力budgetで元digestを作り替えない。"""
    pc = config.get("config", {}).get("prefill_config", {})
    dc = config.get("config", {}).get("decode_config", {})
    if (config.get("family") != {"prefill": "P1s", "decode": "D1H"}
            or dc.get("router") != "PromptRouter-D1H" or dc.get("layers") != layers or dc.get("experts") != experts):
        raise BlockError("BLOCK combined router decode family/geometry mismatch")
    h, buckets = pc.get("hidden_size"), pc.get("hash_buckets")
    if type(h) is not int or h < 1 or type(buckets) is not int or buckets < 1:
        raise BlockError("BLOCK combined router prefill geometry mismatch")
    shapes = {"prefill.trunk": (buckets + 4, h), "prefill.head": (h, layers * experts),
              "prefill.bias": (layers * experts,), "prefill.base": (layers * experts,),
              "decode.prior": (4, layers, experts), "decode.weights": (layers, 2 * experts + 6, experts)}
    if set(data) != set(shapes) or any(data[n].spec.shape != shape for n, shape in shapes.items()):
        raise BlockError("BLOCK combined router digest shape mismatch")
    digest = combined_router_digest(data)
    if config.get("parameter_digest") != digest:
        raise BlockError("BLOCK production combined router parameter digest mismatch")
    return digest
