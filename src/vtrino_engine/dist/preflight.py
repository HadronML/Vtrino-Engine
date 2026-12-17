"""配布の外部pin・schema・全fileをpayload解釈より前に照合するCPU前段。"""
from __future__ import annotations

import concurrent.futures
import contextlib
import hashlib
import json
import os
import re
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from vtrino_engine.dist.io import _open, file_pin, identity, read_json, safe_path
from vtrino_engine.errors import BlockError

BASE_KEYS = frozenset({"schema_version", "format", "origin", "plan_sha256", "budget", "dense_fp8_components", "materials",
                       "transformations", "precision_changes", "files"})
OPTIONAL_KEYS = frozenset({"routing_policy", "drafter", "router_provenance", "routed_source"})
_CACHE_SCHEMA = "vtrino.preflight-cache.v1"
_CACHE_MIN_BYTES = 16 * 2**20  # 16 MiB 未満の小ファイル・テスト配布は常にフル SHA-256 照合する
_SPOT_BYTES = 64 * 2**10  # キャッシュ照合時の 3 点スポットハッシュ（先頭・中央・末尾 各 64 KiB）


def _cache_enabled(use_cache: bool) -> bool:
    if not use_cache:
        return False
    raw = os.environ.get("VTRINO_PREFLIGHT_CACHE", "1").strip().lower()
    return raw not in ("0", "false", "off", "no")


def _cache_paths(root: Path, manifest_sha256: str) -> tuple[Path, Path]:
    base_env = os.environ.get("VTRINO_PREFLIGHT_CACHE_DIR", "").strip()
    cache_dir = Path(base_env) if base_env else Path(tempfile.gettempdir()) / "vtrino_preflight_cache"
    key = hashlib.sha256(f"{root.resolve()}|{manifest_sha256}".encode()).hexdigest()[:32]
    return cache_dir / f"{key}.json", cache_dir / f"{key}.lock"


def _spot_digest(handle: BinaryIO, size: int) -> str:
    """大容量ファイルの先頭・中央・末尾（各 64 KiB）のスポット SHA-256 を返す。"""
    h = hashlib.sha256()
    offsets = (0, max(0, (size // 2) - (_SPOT_BYTES // 2)), max(0, size - _SPOT_BYTES))
    for off in offsets:
        handle.seek(off)
        h.update(handle.read(_SPOT_BYTES))
    return h.hexdigest()


def _load_cache(path: Path, *, root_key: str, manifest_sha256: str) -> dict[str, dict[str, Any]]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    if (not isinstance(raw, dict) or raw.get("schema") != _CACHE_SCHEMA
            or raw.get("root") != root_key or raw.get("manifest_sha256") != manifest_sha256):
        return {}
    entries = raw.get("files")
    if not isinstance(entries, dict):
        return {}
    return {k: v for k, v in entries.items() if isinstance(k, str) and isinstance(v, dict)}


def _save_cache(path: Path, *, root_key: str, manifest_sha256: str, entries: dict[str, dict[str, Any]]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {"schema": _CACHE_SCHEMA, "root": root_key, "manifest_sha256": manifest_sha256, "files": entries},
            separators=(",", ":"),
        )
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        return


def _try_cache_hit(fpath: Path, expected: dict[str, Any], cached: dict[str, Any] | None) -> bool:
    """(dev, ino, size, mtime_ns, ctime_ns) + 期待 pin + 3 点スポットハッシュの完全一致でのみキャッシュ採用。"""
    if not cached or cached.get("pin") != expected:
        return False
    want_id = cached.get("identity")
    want_spot = cached.get("spot")
    if not isinstance(want_id, list) or len(want_id) != 5 or not isinstance(want_spot, str):
        return False
    with _open(fpath) as f:
        before = identity(f)
        if list(before) != want_id or before[2] != expected["size"]:
            return False
        spot = _spot_digest(f, before[2])
        if identity(f) != before:
            return False
    return spot == want_spot


def _make_cache_entry(fpath: Path, pin: dict[str, Any]) -> dict[str, Any] | None:
    try:
        with _open(fpath) as f:
            before = identity(f)
            if before[2] != pin["size"]:
                return None
            spot = _spot_digest(f, before[2])
            if identity(f) != before:
                return None
        return {"identity": list(before), "pin": pin, "spot": spot}
    except (BlockError, OSError):
        return None


@contextlib.contextmanager
def _preflight_lock(lock_path: Path) -> Iterator[None]:
    """複数 GPU プロセス同時起動時の重複 SHA-256 を防ぐプロセス間ロック（POSIX flock）。"""
    try:
        import fcntl
    except ImportError:
        yield
        return
    fd: int | None = None
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX)
    except OSError:
        if fd is not None:
            with contextlib.suppress(OSError):
                os.close(fd)
        yield
        return
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
        with contextlib.suppress(OSError):
            os.close(fd)


@dataclass(frozen=True)
class VerifiedDistribution:
    """外部pinを検査済みの配布。manifestのpinとrootを取り違えない。"""

    root: Path
    manifest_sha256: str
    manifest: dict[str, Any]


def preflight(root: Path, *, manifest_sha256: str, use_cache: bool = True,
              min_cache_bytes: int = _CACHE_MIN_BYTES) -> VerifiedDistribution:
    """外部pin→schema→完全file集合/size/SHAを検査する。asset/payloadは呼出側がこの後読む。"""
    root = Path(root)
    if (re.fullmatch(r"[0-9a-f]{64}", manifest_sha256) is None
            or file_pin(safe_path(root, "vtrino-manifest.json"))["sha256"] != manifest_sha256):
        raise BlockError("BLOCK distribution manifest SHA does not match external pin")
    manifest = read_json(safe_path(root, "vtrino-manifest.json"))
    if (not BASE_KEYS <= set(manifest) or set(manifest) - BASE_KEYS - OPTIONAL_KEYS
            or type(manifest.get("schema_version")) is not int or manifest["schema_version"] not in (1, 2)
            or manifest.get("format") != "vtrino.dist.v2" or manifest.get("origin") not in ("toy", "production")
            or type(manifest.get("budget")) is not int or manifest["budget"] < 1):
        raise BlockError("BLOCK distribution manifest schema mismatch")
    if manifest["schema_version"] == 2 and "routing_policy" not in manifest:
        raise BlockError("BLOCK distribution routing policy missing from schema v2")
    from vtrino_engine.config.resolved import policy_from_document
    from vtrino_engine.dist import PINS, ROLES, Material, pinned_identity
    from vtrino_engine.dist.contract import normalize_components
    from vtrino_engine.dist.drafter_manifest import normalize_drafter_item

    if (not isinstance(manifest["plan_sha256"], str) or re.fullmatch(r"[0-9a-f]{64}", manifest["plan_sha256"]) is None
            or not isinstance(manifest["precision_changes"], dict) or not isinstance(manifest["materials"], dict)
            or not isinstance(manifest["transformations"], list)
            or any(not isinstance(v, str) for v in manifest["transformations"])):
        raise BlockError("BLOCK distribution manifest metadata schema mismatch")
    normalize_components(manifest["dense_fp8_components"])
    if "routing_policy" in manifest:
        policy_from_document(manifest["routing_policy"])
    if "drafter" in manifest:
        normalize_drafter_item(manifest["drafter"])
    materials = manifest["materials"]
    if manifest["origin"] == "production" and set(materials) != ROLES | ({"drafter"} if "drafter" in manifest else set()):
        raise BlockError("BLOCK production distribution material role mismatch")
    for role, material in materials.items():
        if not isinstance(material, dict) or set(material) != {"repo_id", "revision", "files"}:
            raise BlockError("BLOCK distribution material schema mismatch")
        Material.model_validate({**material, "root": "/not-used"})
        if (manifest["origin"] == "production" and role in PINS
                and (material["repo_id"], material["revision"]) != pinned_identity(role)):
            raise BlockError("BLOCK production distribution material identity mismatch")
    files = manifest["files"]
    if not isinstance(files, dict) or not files or len(files) > 4096 or "vtrino-manifest.json" in files:
        raise BlockError("BLOCK distribution file pin schema mismatch")
    from vtrino_engine.dist.assets import is_unpinned_hub_dir, is_unpinned_hub_file

    actual = set()
    for path in root.rglob("*"):
        name = path.relative_to(root).as_posix()
        # E-H19: model card・.gitattributes・huggingface_hub の metadata は manifest の外（通常の file・dir だけ）
        if (is_unpinned_hub_file(name) and path.is_file() and not path.is_symlink()) or (path.is_dir() and not path.is_symlink() and is_unpinned_hub_dir(name)):
            continue
        safe_path(root, name)
        if path.is_file():
            actual.add(name)
        elif not path.is_dir():
            raise BlockError("BLOCK distribution contains special files")
    if actual != set(files) | {"vtrino-manifest.json"}:
        raise BlockError("BLOCK distribution tree has missing or extra files")
    checks: list[tuple[str, Path, dict[str, Any]]] = []
    for name, pin in files.items():
        if (not isinstance(pin, dict) or set(pin) != {"size", "sha256"} or type(pin["size"]) is not int
                or pin["size"] < 0 or not isinstance(pin["sha256"], str)
                or re.fullmatch(r"[0-9a-f]{64}", pin["sha256"]) is None):
            raise BlockError(f"BLOCK distribution file pin schema mismatch: {name}")
        checks.append((name, safe_path(root, name), pin))

    def _run_full_checks(todo: list[tuple[str, Path, dict[str, Any]]]) -> None:
        if not todo:
            return
        # 最大ファイル（例: 47.7 GB の ngram.safetensors）を先頭で並列投入し、末尾の単一スレッド待ちを最小化する
        ordered = sorted(todo, key=lambda e: -e[2]["size"])
        workers = min(16, max(1, os.cpu_count() or 1), len(ordered))

        def _verify_one(entry: tuple[str, Path, dict[str, Any]]) -> str | None:
            fname, fpath, expected = entry
            drop = fname.startswith(("routed/", "non-routed/", "non-routed-nvfp4/", "drafter/"))
            return None if file_pin(fpath, drop_cache=drop) == expected else fname

        if workers > 1 and len(ordered) > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                for bad in pool.map(_verify_one, ordered):
                    if bad is not None:
                        raise BlockError(f"BLOCK distribution file SHA/size mismatch: {bad}")
        else:
            for entry in ordered:
                bad = _verify_one(entry)
                if bad is not None:
                    raise BlockError(f"BLOCK distribution file SHA/size mismatch: {bad}")

    use_disk_cache = _cache_enabled(use_cache) and any(pin["size"] >= min_cache_bytes for _, _, pin in checks)
    if use_disk_cache:
        root_key = str(root.resolve())
        cache_path, lock_path = _cache_paths(root, manifest_sha256)
        with _preflight_lock(lock_path):
            cached = _load_cache(cache_path, root_key=root_key, manifest_sha256=manifest_sha256)
            todo: list[tuple[str, Path, dict[str, Any]]] = []
            verified_entries: dict[str, dict[str, Any]] = {}
            for entry in checks:
                fname, fpath, expected = entry
                if expected["size"] >= min_cache_bytes and _try_cache_hit(fpath, expected, cached.get(fname)):
                    verified_entries[fname] = cached[fname]
                else:
                    todo.append(entry)
            _run_full_checks(todo)
            updated = False
            for fname, fpath, expected in todo:
                if expected["size"] >= min_cache_bytes:
                    ent = _make_cache_entry(fpath, expected)
                    if ent is not None:
                        verified_entries[fname] = ent
                        updated = True
            if updated:
                _save_cache(cache_path, root_key=root_key, manifest_sha256=manifest_sha256, entries=verified_entries)
    else:
        _run_full_checks(checks)
    from vtrino_engine.dist.drafter_manifest import check_drafter_item

    check_drafter_item(root, manifest, files)
    if manifest["schema_version"] == 2 and "vtrino_config.json" in files:
        config = read_json(safe_path(root, "vtrino_config.json"))
        if config.get("routing_policy") != manifest["routing_policy"] or config.get("budget") != manifest["budget"]:
            raise BlockError("BLOCK distribution policy/budget config mismatch")
    return VerifiedDistribution(root, manifest_sha256, manifest)
