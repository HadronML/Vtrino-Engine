"""起動高速化（preflight 検証キャッシュ・重複 preflight 排除）の単体テスト。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from vtrino_engine.backends.base import Geometry
from vtrino_engine.dist import io as dist_io
from vtrino_engine.dist import preflight as preflight_mod
from vtrino_engine.engine import Engine, EngineConfig
from vtrino_engine.errors import BlockError


def test_preflight_cache_reuses_and_catches_tampering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """2 回目の preflight はキャッシュでフル SHA-256 を省略しつつ、改ざん・キャッシュ無効化を正しく検知する。"""
    from tests.test_reference_loader import _write_distribution

    dist_root = tmp_path / "dist"
    cache_dir = tmp_path / "cache"
    dist_root.mkdir()
    _, sha = _write_distribution(dist_root, Geometry.toy())
    monkeypatch.setenv("VTRINO_PREFLIGHT_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("VTRINO_PREFLIGHT_CACHE", "1")

    hashed: list[str] = []
    real_file_pin = dist_io.file_pin

    def spy_file_pin(path: Path, *, drop_cache: bool = False) -> dict[str, Any]:
        hashed.append(path.name)
        return real_file_pin(path, drop_cache=drop_cache)

    monkeypatch.setattr(preflight_mod, "file_pin", spy_file_pin)

    # 1 回目: キャッシュ未作成なので全ファイルがフル SHA-256 される
    v1 = preflight_mod.preflight(dist_root, manifest_sha256=sha, min_cache_bytes=1)
    assert v1.manifest_sha256 == sha
    first_count = len(hashed)
    assert first_count > 2

    # 2 回目: vtrino-manifest.json 以外のファイルはキャッシュヒットしフル SHA-256 を省略する
    hashed.clear()
    v2 = preflight_mod.preflight(dist_root, manifest_sha256=sha, min_cache_bytes=1)
    assert v2.manifest_sha256 == sha
    assert hashed == ["vtrino-manifest.json"]

    # VTRINO_PREFLIGHT_CACHE=0: 全ファイル再検証される
    hashed.clear()
    monkeypatch.setenv("VTRINO_PREFLIGHT_CACHE", "0")
    preflight_mod.preflight(dist_root, manifest_sha256=sha, min_cache_bytes=1)
    assert len(hashed) == first_count

    # キャッシュ有効のまま同サイズ 1 バイト改ざん: スポットハッシュ／inode 検査で確実に BLOCK される
    monkeypatch.setenv("VTRINO_PREFLIGHT_CACHE", "1")
    target = dist_root / "non-routed/global.safetensors"
    raw = bytearray(target.read_bytes())
    raw[0] ^= 0xFF
    target.write_bytes(bytes(raw))
    with pytest.raises(BlockError, match="SHA/size mismatch"):
        preflight_mod.preflight(dist_root, manifest_sha256=sha, min_cache_bytes=1)


def test_engine_from_distribution_reuses_verified(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Engine.from_distribution へ verified を渡せば preflight を 2 重実行せず、不一致は BLOCK する。"""
    from tests.test_reference_loader import _write_distribution
    from tests.test_routing_default import toy_geometry
    from vtrino_engine.serve import _resolve_distribution_config_with_verified

    _, sha = _write_distribution(tmp_path, toy_geometry())
    _settings, cfg, verified = _resolve_distribution_config_with_verified(
        tmp_path, manifest_sha256=sha, backend="reference", device=None, speculative=None,
    )

    def fail_preflight(*args: object, **kwargs: object) -> object:
        raise AssertionError("preflight must not be called again when verified is supplied")

    monkeypatch.setattr(preflight_mod, "preflight", fail_preflight)
    eng = Engine.from_distribution(tmp_path, manifest_sha256=sha, config=cfg, verified=verified)
    assert eng is not None

    with pytest.raises(BlockError, match="verified distribution"):
        Engine.from_distribution(tmp_path, manifest_sha256="0" * 64, config=EngineConfig(speculative=None), verified=verified)
