"""E-H15-4 段 2c: drafter の変換（vLLM 形式の header → Engine の NVFP4 layout）の契約テスト（CPU のみ・toy）。

- 名前・dtype・shape は header から機械的に照合する。未知の名前・欠落・余剰・dtype/shape の不一致は BLOCK（推測変換しない）。
- 線形 36 本（fc と層ごとの q/k/v/o/gate/up/down）は NVFP4 の 3 tensor へ、残り 45 本は BF16 のまま。
- header だけを読む（重みのデータは読まない）。実 artifact の exact 検査（36 tensor の詰め・戻し）は host の CPU 段の script。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from vtrino_engine.dist.drafter_layout import PRODUCTION_DRAFTER_GEOMETRY, file_layout, logical_shapes
from vtrino_engine.errors import BlockError


def _header(entries: dict[str, tuple[str, list[int]]]) -> dict[str, object]:
    """safetensors の header（data_offsets は連続・size と一致）を toy で作る。"""
    import math

    from vtrino_engine.dist.contract import BYTES

    out: dict[str, object] = {"__metadata__": {"format": "pt"}}
    cursor = 0
    for name, (dtype, shape) in entries.items():
        size = math.prod(shape) * BYTES[dtype]
        out[name] = {"dtype": dtype, "shape": shape, "data_offsets": [cursor, cursor + size]}
        cursor += size
    return out


def _production_expected_entries() -> dict[str, tuple[str, list[int]]]:
    """学習側の production 寸法から、vLLM の header（BF16・論理名）の期待を作る。"""
    logical = logical_shapes(PRODUCTION_DRAFTER_GEOMETRY)
    return {name: ("BF16", list(shape)) for name, shape in logical.items()}


def test_production_header_names_and_shapes_match_the_logical_layout() -> None:
    """実 header（81 tensor）の名前・shape は Engine の論理 layout と 1 対 1（学習側の正本の寸法）。"""
    from vtrino_engine.dist.drafter_convert import match_header

    entries = _production_expected_entries()
    assert len(entries) == 81
    plan = match_header(_header(entries))
    assert len(plan.linear) == 36
    assert len(plan.kept) == 45
    assert all(name.endswith((".weight", "norm.weight", "base_kernel", "kernel_projection.weight"))
               or "codebook" in name or "selector" in name
               for name in plan.kept)


def test_unknown_tensor_name_is_blocked_not_guessed() -> None:
    """未知の名前は BLOCK（推測変換しない）。"""
    from vtrino_engine.dist.drafter_convert import match_header

    entries = _production_expected_entries()
    entries["backbone.layers.0.something_new.weight"] = ("BF16", [8, 8])
    with pytest.raises(BlockError, match="extra"):
        match_header(_header(entries))


def test_missing_tensor_is_blocked() -> None:
    """欠落は BLOCK。"""
    from vtrino_engine.dist.drafter_convert import match_header

    entries = _production_expected_entries()
    del entries["fc.weight"]
    with pytest.raises(BlockError, match="missing"):
        match_header(_header(entries))


def test_wrong_dtype_or_shape_is_blocked() -> None:
    """dtype・shape の不一致は BLOCK（黙って BF16 と見なさない）。"""
    from vtrino_engine.dist.drafter_convert import match_header

    entries = _production_expected_entries()
    entries["fc.weight"] = ("F32", list(entries["fc.weight"][1]))
    with pytest.raises(BlockError, match="fc.weight"):
        match_header(_header(entries))


def test_linear_mapping_is_the_nvfp4_three_tensor_layout() -> None:
    """線形の変換先は NVFP4 の 3 tensor（U8 packed・F8_E4M3 group16・F32 global）。Engine の file_layout と一致。"""
    from vtrino_engine.dist.drafter_convert import match_header

    plan = match_header(_header(_production_expected_entries()))
    expected = file_layout(logical_shapes(PRODUCTION_DRAFTER_GEOMETRY))
    for name in plan.linear:
        base = name.removesuffix(".weight")
        for suffix in (".weight", ".weight_scale", ".weight_scale_2"):
            assert base + suffix in expected


def test_toy_round_trip_pack_unpack_is_exact_for_a_qdq_matrix(tmp_path: Path) -> None:
    """toy: NVFP4 の格子に乗る行列（QDQ 済み）は詰めて戻すと BF16 と bit 一致する（学習側と同じ規則の toy）。

    code の一致は要求しない（同じ値を表す別 code、例: 負のゼロ、が存在しうる）。仕様は「戻した値が一致する」こと。
    """
    import numpy as np
    import torch

    from vtrino_engine.backends.reference.drafter_nvfp4 import nvfp4_pack_matrix, nvfp4_quantize_matrix
    from vtrino_engine.backends.reference.ops import nvfp4_decode

    rng = np.random.default_rng(0)
    w = torch.from_numpy(rng.standard_normal((16, 32)).astype(np.float32))
    data, block, global_ = nvfp4_quantize_matrix(w)
    qdq = nvfp4_decode(data, block, global_.reshape(()))
    packed, block2 = nvfp4_pack_matrix(qdq.to(torch.bfloat16), global_)
    back = nvfp4_decode(packed, block2, global_.reshape(()))
    assert torch.equal(back, qdq.to(torch.bfloat16))


def test_mapping_is_pure_and_reads_no_tensor_data(tmp_path: Path) -> None:
    """header だけを読む。JSON の header を file にして読むときもデータ部は読まない（形式の照合のみ）。"""
    from vtrino_engine.dist.drafter_convert import read_header

    header = _header(_production_expected_entries())
    raw = json.dumps(header).encode()
    import struct

    path = tmp_path / "model.safetensors"
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)  # データ部は 0 バイト（読まれないこと）
    got = read_header(path)
    assert set(got) == set(header) - {"__metadata__"}
