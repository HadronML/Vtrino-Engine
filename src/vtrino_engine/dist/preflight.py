"""配布の外部pin・schema・全fileをpayload解釈より前に照合するCPU前段。"""
from __future__ import annotations

import concurrent.futures
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vtrino_engine.dist.io import file_pin, read_json, safe_path
from vtrino_engine.errors import BlockError

BASE_KEYS = frozenset({"schema_version", "format", "origin", "plan_sha256", "budget", "dense_fp8_components", "materials",
                       "transformations", "precision_changes", "files"})
OPTIONAL_KEYS = frozenset({"routing_policy", "drafter", "router_provenance", "routed_source"})


@dataclass(frozen=True)
class VerifiedDistribution:
    """外部pinを検査済みの配布。manifestのpinとrootを取り違えない。"""

    root: Path
    manifest_sha256: str
    manifest: dict[str, Any]


def preflight(root: Path, *, manifest_sha256: str) -> VerifiedDistribution:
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
    workers = min(16, max(1, os.cpu_count() or 1), max(1, len(checks)))
    if workers > 1 and len(checks) > 1:
        def _verify_one(entry: tuple[str, Path, dict[str, Any]]) -> str | None:
            fname, fpath, expected = entry
            return None if file_pin(fpath) == expected else fname

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for bad in pool.map(_verify_one, checks):
                if bad is not None:
                    raise BlockError(f"BLOCK distribution file SHA/size mismatch: {bad}")
    else:
        for name, fpath, pin in checks:
            if file_pin(fpath) != pin:
                raise BlockError(f"BLOCK distribution file SHA/size mismatch: {name}")
    from vtrino_engine.dist.drafter_manifest import check_drafter_item

    check_drafter_item(root, manifest, files)
    if manifest["schema_version"] == 2 and "vtrino_config.json" in files:
        config = read_json(safe_path(root, "vtrino_config.json"))
        if config.get("routing_policy") != manifest["routing_policy"] or config.get("budget") != manifest["budget"]:
            raise BlockError("BLOCK distribution policy/budget config mismatch")
    return VerifiedDistribution(root, manifest_sha256, manifest)
