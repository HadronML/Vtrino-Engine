"""E-H15-4 段 4: drafter の再梱包（vLLM 形式の BF16 QDQ artifact → Engine の config.json＋NVFP4 の model.safetensors）の契約テスト（CPU・toy）。

- 出力の config.json は `dist.drafter_manifest.drafter_shape_doc` の検査を通す（キー集合は DRAFTER_SHAPE_KEYS と一致）。
- 出力の model.safetensors は `validate_drafter_payload` を通す（線形 36 本は NVFP4 3 tensor、残り 45 本は BF16）。
- 線形の NVFP4 の FP32 global は呼出側が与える（QDQ 済み BF16 から推測しない）。欠落・余剰・非有限は BLOCK。
- 与えた global で詰めて戻すと、入力の BF16（QDQ 値）と bit 一致する。格子に乗らない値は BLOCK（黙って丸めない）。
- vLLM の config から写せない項目・未知の項目・欠落・固定値の不一致は BLOCK（推測で埋めない）。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

from vtrino_engine.dist.drafter_convert import match_header, read_header
from vtrino_engine.dist.drafter_layout import PRODUCTION_DRAFTER_GEOMETRY, logical_shapes
from vtrino_engine.dist.drafter_manifest import drafter_shape_doc, validate_drafter_payload
from vtrino_engine.errors import BlockError

# toy 寸法（学習側と同じ項目・同じ規則。production 寸法の header 照合は別テストで見る）
TOY_GEOMETRY: dict[str, Any] = {
    "hidden": 128, "layers": 2, "heads": 2, "kv_heads": 1, "head_dim": 64, "intermediate": 128,
    "vocab": 32, "rank": 8, "taps": 2, "group": 16, "layer_ids": (1, 2), "mask_id": 5, "top_k": 4,
    "window": 4, "rope_theta": 10000.0, "eps": 1e-6,
}

VLLM_CONFIG: dict[str, Any] = {
    "architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "dtype": "bfloat16",
    "hidden_size": 128, "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1,
    "head_dim": 64, "intermediate_size": 128, "hidden_act": "silu", "rms_norm_eps": 1e-6,
    "max_position_embeddings": 4096, "attention_bias": False,
    "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
    "vocab_size": 32, "tie_word_embeddings": False, "target_hidden_size": 128, "is_causal": False,
    "layer_types": ["sliding_attention", "sliding_attention"], "sliding_window": 4, "use_sliding_window": True,
    "max_window_layers": 2,
    "dflash_config": {"block_size": 8, "target_layer_ids": [1, 2], "mask_token_id": 5,
                      "conv_kernel_size": 2, "conv_group_size": 16, "selector_rank": 8, "selector_top_k": 4},
}


def _toy_weights(seed: int = 0) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    """学習側の規則で、元の重み（F32）から NVFP4 の格子に乗せた QDQ 値（BF16）と、線形ごとの global を作る。

    global は元の重みの amax から決まる（学習側 `nvfp4_reference.quantize` と同じ）。戻り値の global は再梱包への入力。
    """
    from vtrino_engine.backends.reference.drafter_nvfp4 import nvfp4_global
    from vtrino_engine.backends.reference.ops import nvfp4_decode, nvfp4_encode
    from vtrino_engine.dist.drafter_layout import is_linear

    gen = torch.Generator().manual_seed(seed)
    out: dict[str, torch.Tensor] = {}
    globals_: dict[str, float] = {}
    for name, shape in logical_shapes(TOY_GEOMETRY).items():
        value = (torch.randn(shape, generator=gen) * 0.2).float()
        if is_linear(name):
            g = nvfp4_global(value)
            data, block = nvfp4_encode(value, g.reshape(()))
            value = nvfp4_decode(data, block, g.reshape(())).float()
            globals_[name] = float(g)
        out[name] = value.to(torch.bfloat16)
    return out, globals_


def write_vllm_artifact(root: Path, weights: dict[str, torch.Tensor] | None = None,
                        config: dict[str, Any] | None = None) -> Path:
    """vLLM 形式の artifact（config.json と BF16 の model.safetensors）を toy で作る。名前は論理名（backbone. を外した形）。"""
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(config if config is not None else VLLM_CONFIG))
    w = weights if weights is not None else _toy_weights()[0]
    save_file({k: v.contiguous() for k, v in w.items()}, str(root / "model.safetensors"), metadata={"format": "pt"})
    return root


def _linear_globals(globals_: dict[str, float]) -> dict[str, float]:
    """toy の線形（fc と各層の 7 本）の global をそのまま返す（テストの入力の形）。"""
    return dict(globals_)


def test_repack_writes_a_payload_that_the_engine_validator_accepts(tmp_path: Path) -> None:
    """出力の config.json と model.safetensors が Engine の validator（形式・size・有限性）を通る。"""
    from vtrino_engine.dist.drafter_repack import repack_drafter

    weights, globals_ = _toy_weights()
    src = write_vllm_artifact(tmp_path / "artifact", weights)
    out = tmp_path / "out"
    report = repack_drafter(src, out, hidden=TOY_GEOMETRY["hidden"], globals_in=_linear_globals(globals_))
    assert report["linear"] == 2 * 7 + 1
    assert report["kept"] == len(logical_shapes(TOY_GEOMETRY)) - report["linear"]
    shape = validate_drafter_payload(out, hidden=TOY_GEOMETRY["hidden"])
    assert tuple(shape["layer_ids"]) == (1, 2)


def test_repack_qdq_values_are_bit_exact_after_nvfp4_pack(tmp_path: Path) -> None:
    """再梱包した NVFP4 を戻した値が、入力の BF16（QDQ 値）と全 tensor で bit 一致する。"""
    from vtrino_engine.backends.reference.drafter_nvfp4 import dequant_reference
    from vtrino_engine.dist.drafter_repack import repack_drafter
    from vtrino_engine.dist.io import read_tensors

    weights, globals_ = _toy_weights(seed=3)
    src = write_vllm_artifact(tmp_path / "artifact", weights)
    out = tmp_path / "out"
    repack_drafter(src, out, hidden=TOY_GEOMETRY["hidden"], globals_in=_linear_globals(globals_))
    logical = logical_shapes(TOY_GEOMETRY)
    payload = read_tensors(out / "model.safetensors")
    tensors = {n: (t.spec.dtype, _as_torch(t)) for n, t in payload.items()}
    back = dequant_reference(logical, tensors)
    for name in logical:
        assert torch.equal(back[name].to(torch.bfloat16), weights[name].to(torch.bfloat16)), name


def _as_torch(t: Any) -> torch.Tensor:
    """配布の DistTensor（raw bytes）を torch の tensor に戻す（テストの比較用）。"""
    import numpy as np

    raw = t.read(0, t.spec.size)
    if t.spec.dtype == "BF16":
        arr = np.frombuffer(raw, dtype="<u2").reshape(t.spec.shape)
        return torch.from_numpy(arr.astype(np.int16)).view(torch.bfloat16)
    if t.spec.dtype in ("U8", "F8_E4M3"):
        return torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).reshape(t.spec.shape).copy())
    return torch.from_numpy(np.frombuffer(raw, dtype="<f4").reshape(t.spec.shape).copy())


def test_missing_global_is_blocked_not_guessed(tmp_path: Path) -> None:
    """線形の global が欠ければ BLOCK（QDQ 値から推測しない）。"""
    from vtrino_engine.dist.drafter_repack import repack_drafter

    weights, globals_ = _toy_weights()
    src = write_vllm_artifact(tmp_path / "artifact", weights)
    partial = {k: v for k, v in globals_.items() if k != "fc.weight"}
    with pytest.raises(BlockError, match="global must be given"):
        repack_drafter(src, tmp_path / "out", hidden=TOY_GEOMETRY["hidden"], globals_in=partial)


def test_off_grid_value_is_blocked_not_rounded(tmp_path: Path) -> None:
    """格子に乗らない線形の値は BLOCK（黙って丸めない）。"""
    from vtrino_engine.dist.drafter_repack import repack_drafter

    weights, globals_ = _toy_weights(seed=1)
    weights["fc.weight"] = (weights["fc.weight"].float() + 1e-3).to(torch.bfloat16)
    src = write_vllm_artifact(tmp_path / "artifact", weights)
    with pytest.raises(BlockError, match="NVFP4 pack"):
        repack_drafter(src, tmp_path / "out", hidden=TOY_GEOMETRY["hidden"], globals_in=_linear_globals(globals_))


def test_non_finite_global_is_blocked(tmp_path: Path) -> None:
    """global が非有限・非正なら BLOCK。"""
    from vtrino_engine.dist.drafter_repack import repack_drafter

    weights, globals_ = _toy_weights()
    src = write_vllm_artifact(tmp_path / "artifact", weights)
    bad = dict(globals_, **{"fc.weight": 0.0})
    with pytest.raises(BlockError, match="finite positive"):
        repack_drafter(src, tmp_path / "out", hidden=TOY_GEOMETRY["hidden"], globals_in=bad)


def test_existing_output_is_not_overwritten(tmp_path: Path) -> None:
    """出力 file が既にあれば BLOCK（上書きしない）。"""
    from vtrino_engine.dist.drafter_repack import repack_drafter

    weights, globals_ = _toy_weights()
    src = write_vllm_artifact(tmp_path / "artifact", weights)
    out = tmp_path / "out"
    repack_drafter(src, out, hidden=TOY_GEOMETRY["hidden"], globals_in=_linear_globals(globals_))
    with pytest.raises(BlockError, match="already exists"):
        repack_drafter(src, out, hidden=TOY_GEOMETRY["hidden"], globals_in=_linear_globals(globals_))


def test_missing_config_key_is_blocked_not_guessed(tmp_path: Path) -> None:
    """vLLM config に必要な項目が無ければ BLOCK（既定値で埋めない）。"""
    from vtrino_engine.dist.drafter_repack import repack_drafter

    config = json.loads(json.dumps(VLLM_CONFIG))
    del config["dflash_config"]["conv_group_size"]
    _, globals_ = _toy_weights()
    src = write_vllm_artifact(tmp_path / "artifact", config=config)
    with pytest.raises(BlockError, match="conv_group_size"):
        repack_drafter(src, tmp_path / "out", hidden=TOY_GEOMETRY["hidden"], globals_in=_linear_globals(globals_))


def test_unknown_config_key_is_blocked(tmp_path: Path) -> None:
    """vLLM config の未知の項目（写し方の表に無いもの）は BLOCK（推測変換しない）。"""
    from vtrino_engine.dist.drafter_repack import repack_drafter

    config = json.loads(json.dumps(VLLM_CONFIG))
    config["some_new_flag"] = True
    _, globals_ = _toy_weights()
    src = write_vllm_artifact(tmp_path / "artifact", config=config)
    with pytest.raises(BlockError, match="some_new_flag"):
        repack_drafter(src, tmp_path / "out", hidden=TOY_GEOMETRY["hidden"], globals_in=_linear_globals(globals_))


def test_mixed_layer_types_are_blocked(tmp_path: Path) -> None:
    """全層 sliding でない（mixed）config は BLOCK（学習側の前提と違う）。"""
    from vtrino_engine.dist.drafter_repack import repack_drafter

    config = json.loads(json.dumps(VLLM_CONFIG))
    config["layer_types"] = ["sliding_attention", "full_attention"]
    _, globals_ = _toy_weights()
    src = write_vllm_artifact(tmp_path / "artifact", config=config)
    with pytest.raises(BlockError, match="layer_types"):
        repack_drafter(src, tmp_path / "out", hidden=TOY_GEOMETRY["hidden"], globals_in=_linear_globals(globals_))


def test_config_writer_matches_the_engine_shape_document() -> None:
    """写した形状は drafter_shape_doc が要求するキー集合（DRAFTER_SHAPE_KEYS）と一致し、写した値が config の値と同じ。"""
    from vtrino_engine.dist.drafter_repack import shape_from_vllm_config

    doc = shape_from_vllm_config(VLLM_CONFIG, hidden=TOY_GEOMETRY["hidden"])
    checked = drafter_shape_doc(doc)
    assert checked["window"] == 4 and checked["taps"] == 2 and checked["top_k"] == 4
    assert checked["mask_id"] == 5 and checked["group"] == 16 and checked["rank"] == 8
    assert tuple(checked["layer_ids"]) == (1, 2)


def test_production_header_names_match_the_repack_plan() -> None:
    """production の寸法（81 tensor）の header 照合が通る（再梱包の入力の前提）。"""
    names = {n: ("BF16", list(s)) for n, s in logical_shapes(PRODUCTION_DRAFTER_GEOMETRY).items()}
    header = {"__metadata__": {"format": "pt"}} | {
        n: {"dtype": d, "shape": s, "data_offsets": [0, 0]} for n, (d, s) in names.items()}
    plan = match_header(header)
    assert len(plan.linear) == 36 and len(plan.kept) == 45
    assert read_header.__name__ == "read_header"
