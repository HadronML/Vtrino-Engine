"""torch device 汎用 backend の device 指定と、CUDA 専用部分の生成時 BLOCK を検査する（CPU で実行する）。"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from vtrino_engine.backends.torch_device.device import DeviceSpec, parse_device
from vtrino_engine.errors import BlockError


def test_cpu_device_is_accepted_without_cuda() -> None:
    """cpu は CUDA の有無に関係なく受理される（CPU 検証の経路）。"""
    spec = parse_device("cpu")
    assert spec == DeviceSpec(kind="cpu", index=None)
    assert spec.torch_device == torch.device("cpu")


@pytest.mark.parametrize("text", ["", "gpu", "cuda", "cuda:", "cuda:-1", "cuda:x", "mps", "cpu:0", " cpu"])
def test_unknown_device_strings_are_blocked(text: str) -> None:
    """語彙外・曖昧な指定は黙って cpu へ落とさず BLOCK する。"""
    with pytest.raises(BlockError, match="device"):
        parse_device(text)


def test_cuda_device_is_blocked_when_cuda_is_unavailable() -> None:
    """CUDA が無い環境で cuda:N を指定したら、生成時に理由付きで BLOCK する（skip ではない）。"""
    if torch.cuda.is_available():
        pytest.skip("この環境は CUDA が使える（CPU 検査の対象外）")
    with pytest.raises(BlockError, match="CUDA"):
        parse_device("cuda:0")
