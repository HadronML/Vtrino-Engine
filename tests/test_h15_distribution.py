"""H15-2 配布builderとloaderで同じdrafter契約を使う正例と改変拒否。"""
from __future__ import annotations

from pathlib import Path

import pytest
from test_dist import materials, put_json

from tests.dflash2_dist_support import drafter_shape, random_weights, write_drafter_files
from vtrino_engine.dist import build, verify
from vtrino_engine.dist.io import file_pin, read_json
from vtrino_engine.errors import BlockError


def test_drafter_build_verify_and_common_payload(tmp_path: Path) -> None:
    """再梱包済みF32材料からbuild→verify→実loaderのdrafter読込みまで通す。"""
    from dataclasses import replace

    from vtrino_engine.backends.base import Geometry
    from vtrino_engine.backends.reference.loader import _load_drafter

    path, _ = materials(tmp_path / "inputs")
    value = read_json(path)
    shape = drafter_shape(hidden=128, vocab=32, layers=(0, 1))
    material = tmp_path / "draft-material"
    write_drafter_files(material, shape, random_weights(shape))
    root = material / "drafter"
    value["materials"]["drafter"] = {"root": str(root), "repo_id": "toy/draft", "revision": "b" * 40,
                                       "files": {p.name: file_pin(p) for p in root.iterdir()}}
    value["drafter"] = {"repo_id": "toy/draft", "revision": "b" * 40, "default_block": 8, "supported_blocks": [2, 4, 8]}
    put_json(path, value)
    out = tmp_path / "out"
    result = build(path, expected_sha256=file_pin(path)["sha256"], output=out)
    sha = file_pin(out / "vtrino-manifest.json")["sha256"]
    assert verify(out, manifest_sha256=sha) == result
    manifest = read_json(out / "vtrino-manifest.json")
    assert manifest["drafter"]["default_block"] == 8
    assert manifest["routing_policy"]["token_cap"] == 96
    # builderの2層toyはforward用のQSA間隔ではない。ここは同じhidden/vocabのdrafter consumer口を実行する。
    cfg = replace(Geometry.toy(), hidden=128, vocab=32)
    loaded = _load_drafter(out, manifest, manifest["files"], cfg)
    assert loaded is not None and loaded.block == 8
    (out / "drafter/model.safetensors").write_bytes(b"bad")
    with pytest.raises(BlockError, match="SHA|size"):
        verify(out, manifest_sha256=sha)
