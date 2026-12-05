"""E-H19（リリースの準備）: 配布の NOTICE・ライセンスは engine 同梱、README（model card）は manifest の外。

- build: NOTICE と licenses/Apache-2.0.txt を engine 同梱の file から書く。README.md・THIRD_PARTY_NOTICES は配布に入れない。
- verify・preflight: README.md・.gitattributes・.cache/huggingface/ 以下（Hub と huggingface_hub が置く file）は manifest の外として許す。
  それ以外の未知の file は従来どおり BLOCK。NOTICE・ライセンスが同梱の内容と違えば（manifest を作り直しても）BLOCK。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from tests.test_dist import materials
from vtrino_engine.dist import build, verify
from vtrino_engine.dist.assets import RELEASE_FILES
from vtrino_engine.dist.io import file_pin
from vtrino_engine.dist.preflight import preflight
from vtrino_engine.errors import BlockError


def _built(tmp_path: Path) -> tuple[Path, str]:
    plan, digest = materials(tmp_path / "inputs")
    out = tmp_path / "dist"
    build(plan, expected_sha256=digest, output=out)
    return out, file_pin(out / "vtrino-manifest.json")["sha256"]


def test_bundled_release_files_match_their_pins() -> None:
    for name, (path, sha) in RELEASE_FILES.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha, name


def test_build_writes_bundled_notice_and_licenses_and_no_readme(tmp_path: Path) -> None:
    out, _sha = _built(tmp_path)
    files = json.loads((out / "vtrino-manifest.json").read_text())["files"]
    assert {"NOTICE", "licenses/Apache-2.0.txt", "LICENSE"} <= set(files)
    assert "README.md" not in files and "THIRD_PARTY_NOTICES" not in files
    assert not (out / "README.md").exists() and not (out / "THIRD_PARTY_NOTICES").exists()
    for name, (path, _pin) in RELEASE_FILES.items():
        assert (out / name).read_bytes() == path.read_bytes()


def test_hub_files_are_allowed_outside_the_manifest(tmp_path: Path) -> None:
    out, sha = _built(tmp_path)
    (out / "README.md").write_text("# model card\n")
    (out / ".gitattributes").write_text("*.safetensors filter=lfs\n")
    (out / ".cache" / "huggingface" / "download").mkdir(parents=True)
    (out / ".cache" / "huggingface" / "download" / "config.json.metadata").write_text("x")
    verify(out, manifest_sha256=sha)
    preflight(out, manifest_sha256=sha)
    (out / "notes.txt").write_text("other")
    with pytest.raises(BlockError, match="missing or extra"):
        verify(out, manifest_sha256=sha)
    with pytest.raises(BlockError, match="missing or extra"):
        preflight(out, manifest_sha256=sha)


def test_changed_notice_is_blocked_even_with_a_rehashed_manifest(tmp_path: Path) -> None:
    out, _sha = _built(tmp_path)
    (out / "NOTICE").write_bytes((out / "NOTICE").read_bytes() + b"\nedited\n")
    manifest = json.loads((out / "vtrino-manifest.json").read_text())
    manifest["files"]["NOTICE"] = file_pin(out / "NOTICE")
    (out / "vtrino-manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(BlockError, match="NOTICE"):
        verify(out, manifest_sha256=file_pin(out / "vtrino-manifest.json")["sha256"])


def test_tokenizer_config_carries_the_distribution_chat_template(tmp_path: Path) -> None:
    """E-H19: 配布の tokenizer_config.json の chat_template は配布の chat_template.jinja と同じ（他の項目は変えない）。"""
    plan, digest = materials(tmp_path / "inputs")
    out = tmp_path / "dist"
    build(plan, expected_sha256=digest, output=out)
    doc = json.loads((out / "tokenizer_config.json").read_text())
    assert doc["chat_template"] == (out / "chat_template.jinja").read_text()
    source = json.loads((tmp_path / "inputs" / "assets" / "tokenizer_config.json").read_text())
    assert {k: v for k, v in doc.items() if k != "chat_template"} == {k: v for k, v in source.items() if k != "chat_template"}


def test_tokenizer_config_with_another_template_is_blocked(tmp_path: Path) -> None:
    out, _sha = _built(tmp_path)
    doc = json.loads((out / "tokenizer_config.json").read_text())
    doc["chat_template"] = "{{ messages }}"
    (out / "tokenizer_config.json").write_text(json.dumps(doc, indent=4) + "\n")
    manifest = json.loads((out / "vtrino-manifest.json").read_text())
    manifest["files"]["tokenizer_config.json"] = file_pin(out / "tokenizer_config.json")
    (out / "vtrino-manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(BlockError, match="chat_template"):
        verify(out, manifest_sha256=file_pin(out / "vtrino-manifest.json")["sha256"])


def test_card_images_under_assets_are_allowed_outside_the_manifest(tmp_path: Path) -> None:
    """model card の画像（assets/ 直下の画像）は manifest の外として許す。下の階層・画像以外・symlink は BLOCK。"""
    out, sha = _built(tmp_path)
    (out / "assets").mkdir()
    (out / "assets" / "card.png").write_bytes(b"\x89PNG")
    verify(out, manifest_sha256=sha)
    preflight(out, manifest_sha256=sha)
    for bad in ("assets/notes.txt", "assets/deep/card.png"):
        (out / bad).parent.mkdir(parents=True, exist_ok=True)
        (out / bad).write_bytes(b"x")
        with pytest.raises(BlockError):
            verify(out, manifest_sha256=sha)
        with pytest.raises(BlockError):
            preflight(out, manifest_sha256=sha)
        (out / bad).unlink()
    (out / "assets" / "deep").rmdir()
    (out / "assets" / "link.png").symlink_to(out / "NOTICE")
    with pytest.raises(BlockError):
        verify(out, manifest_sha256=sha)
