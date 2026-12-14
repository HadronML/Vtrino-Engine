"""ストリームI/Oの上限・byte保存・異常拒否を検査する。"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from vtrino_engine.dist.contract import TensorSpec
from vtrino_engine.dist.io import Tensor, concatenate, file_pin, read_tensors, safe_path, widen_bf16, write_tensors
from vtrino_engine.errors import BlockError


def test_stream_roundtrip(tmp_path: Path) -> None:
    """小さなbufferでもtensorを全体配列にせず連結・保存できる。"""
    spec = TensorSpec("U8", (100,))
    t = Tensor(spec, lambda offset, size: bytes(range(100))[offset:offset+size])
    path = tmp_path / "a.safetensors"
    write_tensors(path, {"a": t}, chunk_bytes=7)
    tensors = read_tensors(path)
    assert tensors["a"].read(0, 100) == bytes(range(100))
    joined = concatenate([tensors["a"], tensors["a"]], TensorSpec("U8", (200,)))
    assert joined.read(95, 10) == bytes([95, 96, 97, 98, 99, 0, 1, 2, 3, 4])
    write_tensors(tmp_path / "b.safetensors", {"b": joined}, chunk_bytes=7)
    assert read_tensors(tmp_path / "b.safetensors")["b"].read(0, 200) == bytes(range(100)) * 2
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(BlockError):
        tensors["a"].read(0, 1)


def test_bf16_widening_exact(tmp_path: Path) -> None:
    """scaleだけをF32へ厳密拡張する。"""
    raw = struct.pack("<HH", 0x3f80, 0x3e00)
    t = Tensor(TensorSpec("BF16", (2,)), lambda o, n: raw[o:o+n])
    wide = widen_bf16(t, (2,))
    write_tensors(tmp_path / "x.safetensors", {"x": wide}, chunk_bytes=5)
    assert read_tensors(tmp_path / "x.safetensors")["x"].read(0, 8) == struct.pack("<ff", 1.0, 0.125)


@pytest.mark.parametrize("name", ["../escape", "/absolute", ".env", "a/../escape", "a//b", "a\\b"])
def test_paths_fail_closed(tmp_path: Path, name: str) -> None:
    """非公開・相対脱出・正規化が必要なpathを受けない。"""
    with pytest.raises(BlockError):
        safe_path(tmp_path, name)


def test_symlink_and_header_corruption(tmp_path: Path) -> None:
    """symlinkと重複JSON key・dtype/shape/offset不正を拒否する。"""
    target = tmp_path / "real"
    target.mkdir()
    (tmp_path / "link").symlink_to(target, target_is_directory=True)
    with pytest.raises(BlockError):
        safe_path(tmp_path, "link/file")
    with pytest.raises(BlockError):
        file_pin(tmp_path / "link")
    path = tmp_path / "bad.safetensors"
    for header, payload in [('{"x":1,"x":2}', b''),
                            (json.dumps({"x": {"dtype": "U8", "shape": [2], "data_offsets": [0, 1]}}), b'a'),
                            (json.dumps({"x": {"dtype": "U8", "shape": [1], "data_offsets": [1, 2]}}), b'aa')]:
        data = header.encode()
        path.write_bytes(struct.pack("<Q", len(data)) + data + payload)
        with pytest.raises(BlockError):
            read_tensors(path)


def test_macos_nocache_on_file_pin_and_tensor_reader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """macOS では `file_pin(..., drop_cache=True)` と `read_tensors` の読出しに `F_NOCACHE` を立てる。"""
    import fcntl
    import sys

    spec = TensorSpec("U8", (16,))
    t = Tensor(spec, lambda offset, size: bytes(range(16))[offset:offset + size])
    path = tmp_path / "weights.safetensors"
    write_tensors(path, {"w": t}, chunk_bytes=8)

    calls: list[tuple[int, int]] = []
    real_fcntl = fcntl.fcntl
    expected_cmd = getattr(fcntl, "F_NOCACHE", 48)

    def spy_fcntl(fd: int, cmd: int, arg: int = 0) -> int:
        calls.append((cmd, arg))
        return real_fcntl(fd, cmd, arg)

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(fcntl, "fcntl", spy_fcntl)

    pin = file_pin(path, drop_cache=True)
    assert pin["size"] == path.stat().st_size
    assert (expected_cmd, 1) in calls

    calls.clear()
    tensors = read_tensors(path)
    assert tensors["w"].read(0, 16) == bytes(range(16))
    assert (expected_cmd, 1) in calls

