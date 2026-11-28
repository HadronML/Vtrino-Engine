"""DFlash2 drafter の再梱包（E-H15-4 段 4）: vLLM 形式の BF16 QDQ artifact → Engine の配布 2 file。

出力: `config.json`（drafter の形状、`dist.drafter_manifest.drafter_shape_doc` のキー集合）と
`model.safetensors`（線形 36 本は NVFP4 の 3 tensor、残り 45 本は BF16。`dist.drafter_layout` の形式）。

- 写し方の表（`_TOP_LEVEL`・`_DFLASH`）は vLLM の config の各項目から Engine の形状の項目へ 1 対 1。表に無い項目・欠落は BLOCK。
- 重みの値は学習側の QDQ 値（BF16）を、`backends.reference.drafter_nvfp4.file_tensors_from_qdq` で詰める（global は
  `nvfp4_global`＝学習側 `nvfp4_reference.quantize` と同じ規則）。詰めて戻して bit 一致しない値は BLOCK。
- 新しい量子化器は作らない（既存の `nvfp4_quantize_matrix` 等を使う）。
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # core は torch を import しない（tests/test_package.py）。torch は関数の中で読む
    import torch

from vtrino_engine.dist.drafter_convert import match_header, read_header
from vtrino_engine.dist.drafter_layout import file_layout, is_linear
from vtrino_engine.dist.drafter_manifest import DRAFTER_SHAPE_KEYS, drafter_shape_doc
from vtrino_engine.errors import BlockError

# vLLM の config の項目 → Engine の drafter 形状の項目（写し方の表。ここに無い項目は推測しない）。
# 表の根拠は段 4 の report（vLLM 側の config の読み先は gb2_dflash2_convert.py の docstring と build_config）。
_TOP_LEVEL = {
    "hidden_size": "hidden", "num_hidden_layers": "layers", "num_attention_heads": "heads",
    "num_key_value_heads": "kv_heads", "head_dim": "head_dim", "intermediate_size": "intermediate",
    "vocab_size": "vocab", "rms_norm_eps": "eps", "sliding_window": "window",
}
_DFLASH = {
    "target_layer_ids": "layer_ids", "mask_token_id": "mask_id", "conv_kernel_size": "taps",
    "conv_group_size": "group", "selector_rank": "rank", "selector_top_k": "top_k",
}
# 写し方の表だけで決まる固定値（vLLM 側の対応で決まり、config に無いもの）。
_ROPE_KEYS = ("rope_theta",)
# 検査だけに使う項目（形状には写さない）。値が期待と違えば BLOCK。
_EXPECTED_FIXED: dict[str, Any] = {
    "model_type": "qwen3", "architectures": ["DFlash2DraftModel"], "is_causal": False,
    "use_sliding_window": True, "hidden_act": "silu", "attention_bias": False,
    "tie_word_embeddings": False,
}
_IGNORED_TOP = frozenset({
    "dtype", "max_position_embeddings", "max_window_layers", "target_hidden_size", "layer_types",
    "rope_parameters", "architectures", "model_type", "hidden_act", "attention_bias", "tie_word_embeddings",
    "is_causal", "use_sliding_window",
})
_IGNORED_DFLASH = frozenset({"block_size"})  # engine の block は配布の既定 block（manifest 側）で決める。drafter の形状には写さない。


def shape_from_vllm_config(config: Mapping[str, Any], *, hidden: int) -> dict[str, Any]:
    """vLLM の config（dict）から Engine の drafter 形状（config.json の内容）を作る。

    既知の項目だけを写す。表に無い項目・欠落・固定値の不一致は BLOCK（推測で埋めない）。
    `hidden` は配布の hidden（Engine の本体）と一致しなければ BLOCK。
    """
    if not isinstance(config, Mapping):
        raise BlockError("BLOCK drafter vLLM config must be an object")
    dflash = config.get("dflash_config")
    if not isinstance(dflash, Mapping):
        raise BlockError("BLOCK drafter vLLM config has no dflash_config")
    known_top = set(_TOP_LEVEL) | _IGNORED_TOP | {"dflash_config"}
    unknown = sorted(set(config) - known_top)
    if unknown:
        raise BlockError(f"BLOCK drafter vLLM config has unknown keys: {unknown[:5]}")
    known_dflash = set(_DFLASH) | _IGNORED_DFLASH
    unknown_d = sorted(set(dflash) - known_dflash)
    if unknown_d:
        raise BlockError(f"BLOCK drafter vLLM dflash_config has unknown keys: {unknown_d[:5]}")
    for key, want in _EXPECTED_FIXED.items():
        if config.get(key) != want:
            raise BlockError(f"BLOCK drafter vLLM config {key} is {config.get(key)!r}, expected {want!r}")
    layer_types = config.get("layer_types")
    if not isinstance(layer_types, list) or any(t != "sliding_attention" for t in layer_types):
        raise BlockError("BLOCK drafter vLLM layer_types must be all sliding_attention (mixed layers are not mirrored)")
    rope = config.get("rope_parameters")
    if not isinstance(rope, Mapping) or rope.get("rope_type") != "default" or not isinstance(rope.get("rope_theta"), (int, float)):
        raise BlockError("BLOCK drafter vLLM rope_parameters must be default with a numeric rope_theta")
    out: dict[str, Any] = {}
    for src, dst in _TOP_LEVEL.items():
        if src not in config:
            raise BlockError(f"BLOCK drafter vLLM config missing: {src}")
        out[dst] = config[src]
    for src, dst in _DFLASH.items():
        if src not in dflash:
            raise BlockError(f"BLOCK drafter vLLM dflash_config missing: {src}")
        out[dst] = dflash[src]
    out["layer_ids"] = list(out["layer_ids"])
    out["rope_theta"] = float(rope["rope_theta"])
    out["eps"] = float(out["eps"])
    if out["hidden"] != hidden:
        raise BlockError(f"BLOCK drafter hidden {out['hidden']} does not match the distribution hidden {hidden}")
    if set(out) != set(DRAFTER_SHAPE_KEYS):
        raise BlockError(f"BLOCK drafter shape keys do not match: {sorted(set(out) ^ set(DRAFTER_SHAPE_KEYS))}")
    # drafter_shape_doc は layer_ids を tuple で返す。config.json へ書く形（list）は ここで決める。
    checked = drafter_shape_doc(out)
    checked["layer_ids"] = list(checked["layer_ids"])
    return checked


def _read_json(path: Path) -> dict[str, Any]:
    """JSON を読む（重複キー・非 object は既存の io.read_json の検査を通す）。"""
    from vtrino_engine.dist.io import read_json

    return read_json(path)


def repack_drafter(src: Path, out: Path, *, hidden: int, globals_in: Mapping[str, float]) -> dict[str, Any]:
    """vLLM 形式の artifact（src の config.json と model.safetensors）から、配布の 2 file を out に作る。

    globals_in は線形ごとの NVFP4 の FP32 global（論理名 → 値）。QDQ 済みの BF16 から global を推測しない
    （推測すると、同じ値を表す格子が外れ、詰めが戻らない。toy で 20 件中 5 件しか戻らない実測あり）。
    線形の全件に global が必要で、欠落・余剰・格子外は BLOCK。出力 file が既存なら BLOCK（上書きしない）。
    """
    import numpy as np
    import torch
    from safetensors import safe_open

    from vtrino_engine.backends.reference.drafter_nvfp4 import file_tensors_from_qdq
    from vtrino_engine.dist.contract import TensorSpec
    from vtrino_engine.dist.io import Tensor as DistTensor
    from vtrino_engine.dist.io import json_bytes as _json_bytes
    from vtrino_engine.dist.io import write_tensors

    config = _read_json(src / "config.json")
    shape_doc = shape_from_vllm_config(config, hidden=hidden)
    header = read_header(src / "model.safetensors")
    plan = match_header(header, shape_doc)  # 名前・dtype・shape を、vLLM の config から作った寸法の論理 layout と 1 対 1 に照合する
    if set(globals_in) != set(plan.linear):
        missing = sorted(set(plan.linear) - set(globals_in))
        extra = sorted(set(globals_in) - set(plan.linear))
        raise BlockError(f"BLOCK drafter repack global must be given for every linear (missing={missing[:3]} extra={extra[:3]})")
    for name, value in globals_in.items():
        if type(value) is not float or not math.isfinite(value) or value <= 0:
            raise BlockError(f"BLOCK drafter repack global must be a finite positive float: {name}")
    if (out / "model.safetensors").exists() or (out / "config.json").exists():
        raise BlockError("BLOCK drafter repack output already exists (not overwritten)")
    qdq: dict[str, torch.Tensor] = {}
    with safe_open(str(src / "model.safetensors"), framework="pt", device="cpu") as f:
        for name in plan.linear + plan.kept:
            qdq[name] = f.get_tensor(name).to(torch.bfloat16)
    globals_t = {name: torch.tensor(float(np.float32(globals_in[name])), dtype=torch.float32) for name in plan.linear}
    tensors = file_tensors_from_qdq({n: qdq[n] for n in plan.linear + plan.kept}, globals_t)
    expected = file_layout({n: tuple(v.shape) for n, v in qdq.items()})
    actual = {n: (dtype, tuple(t.shape)) for n, (dtype, t) in tensors.items()}
    if actual != expected:
        raise BlockError("BLOCK drafter repack output layout mismatch")
    out.mkdir(parents=True, exist_ok=True)
    dist_tensors: dict[str, DistTensor] = {}
    for name, (dtype, t) in tensors.items():
        raw = _raw_bytes(dtype, t)
        dist_tensors[name] = DistTensor(TensorSpec(dtype, tuple(t.shape)), _slicer(raw))
    write_tensors(out / "model.safetensors", dist_tensors, chunk_bytes=1 << 20)
    (out / "config.json").write_bytes(_json_bytes(shape_doc))
    return {"status": "REPACKED", "linear": len(plan.linear), "kept": len(plan.kept),
            "files": ["config.json", "model.safetensors"]}


def _raw_bytes(dtype: str, t: torch.Tensor) -> bytes:
    """配布の dtype 名で raw bytes を作る（BF16・U8・F8_E4M3 の raw code・F32）。"""
    import torch

    raw: bytes
    if dtype == "BF16":
        raw = t.to(torch.bfloat16).contiguous().view(torch.int16).numpy().tobytes()
    elif dtype in ("U8", "F8_E4M3"):
        raw = t.to(torch.uint8).contiguous().numpy().tobytes()
    elif dtype == "F32":
        raw = t.to(torch.float32).contiguous().numpy().tobytes()
    else:
        raise BlockError(f"BLOCK drafter repack unsupported dtype {dtype}")
    return raw


def _slicer(raw: bytes) -> Callable[[int, int], bytes]:
    """bytes の区間読み（DistTensor の reader）を作る。"""

    def read(offset: int, count: int) -> bytes:
        return raw[offset:offset + count]

    return read


__all__ = ["repack_drafter", "shape_from_vllm_config"]


def _is_linear_name(name: str) -> bool:
    """線形か（テストと CLI の表示用）。"""
    return is_linear(name)
