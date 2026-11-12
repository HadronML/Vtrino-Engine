"""TorchDeviceBackend の CPU 検査: device=cpu で ReferenceBackend・conformance の期待値と一致し、CUDA は生成時に BLOCK する。

GPU 固有の検査（TF32・転送・graph）は GPU でのみ行う（gpu-pending）。ここでは CPU で検査できる範囲を最大にする。
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from vtrino_engine.backends.base import Geometry
from vtrino_engine.backends.reference.conformance import tensors as conformance_tensors
from vtrino_engine.backends.reference.ops import ReferenceBackend
from vtrino_engine.backends.reference.synthetic import synthetic_model
from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
from vtrino_engine.errors import BlockError


def test_cpu_device_linear_matches_conformance_expectation() -> None:
    """device=cpu の linear（FP8 block128 の重み）は、conformance の期待値と bit 一致する（同じ数式の正本）。"""
    model = synthetic_model(Geometry.toy())
    expected = conformance_tensors(model)["linear_fp8_block128.output"]
    lin_in = conformance_tensors(model)["linear_fp8_block128.input"]
    got = TorchDeviceBackend("cpu").linear(lin_in, model.weights, "layers.0.mlp.shared_expert.gate_proj.weight")
    assert got.dtype == expected.dtype and torch.equal(got.view(torch.int16), expected.view(torch.int16))


def test_cpu_device_linear_equals_reference_linear() -> None:
    """同じ入力・重みで device=cpu と参照は一致する（CPU 不変）。"""
    model = synthetic_model(Geometry.toy())
    lin_in = conformance_tensors(model)["linear_fp8_block128.input"]
    name = "layers.0.mlp.shared_expert.gate_proj.weight"
    got = TorchDeviceBackend("cpu").linear(lin_in, model.weights, name)
    want = ReferenceBackend().linear(lin_in, model.weights, name)
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))


def test_cuda_device_is_blocked_at_construction_without_cuda() -> None:
    """CUDA が無い環境で cuda:N の backend を作ったら、生成時に BLOCK する（CPU へ黙って落とさない）。"""
    if torch.cuda.is_available():
        pytest.skip("この環境は CUDA が使える（CPU 検査の対象外）")
    with pytest.raises(BlockError, match="CUDA"):
        TorchDeviceBackend("cuda:0")


def test_geometry_is_the_toy_for_this_check() -> None:
    """検査に使う寸法（toy）の前提を明示する（hidden 16、FP8 の block 128 は 1 ブロック以上）。"""
    assert Geometry.toy().hidden == 16
