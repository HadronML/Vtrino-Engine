"""`vtrino serve --backend torch --device` の配線（引数検査。実モデルは起動しない）。

- backend=torch は --device（cpu か cuda:N）が必須。--device は torch のときだけ受理する。
- --backend reference の既存挙動は変えない。
- CUDA が無い環境で cuda:N を指定すると、起動前に BLOCK する（黙って CPU にしない）。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from vtrino_engine.cli import main


def test_serve_torch_requires_device(tmp_path: Path) -> None:
    """--backend torch は --device を必要とする（省略は非 0 で終わる。黙って既定を選ばない）。"""
    assert main(["serve", "--root", str(tmp_path), "--backend", "torch", "--manifest-sha256", "0" * 64]) != 0


def test_serve_device_requires_torch_backend(tmp_path: Path) -> None:
    """--device は --backend torch のときだけ使える（reference に付けたら拒否する）。"""
    assert main(["serve", "--root", str(tmp_path), "--backend", "reference", "--device", "cpu",
                 "--manifest-sha256", "0" * 64]) != 0


def test_serve_torch_cuda_without_cuda_is_blocked_before_loading(tmp_path: Path) -> None:
    """CUDA が無い環境の cuda:0 は、配布を読む前に BLOCK する（終了コードは非 0）。"""
    import torch

    if torch.cuda.is_available():
        pytest.skip("この環境は CUDA が使える（CPU 検査の対象外）")
    assert main(["serve", "--root", str(tmp_path), "--backend", "torch", "--device", "cuda:0",
                 "--manifest-sha256", "0" * 64]) != 0
