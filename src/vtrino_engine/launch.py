"""User-friendly launch helpers: `vtrino run` (auto-configured API server) and `vtrino pull` (verified HF download).

`vtrino serve` remains the strict configurable interface for scripting, CI, and tuning experiments;
`vtrino run` wraps the exact same verified `Engine` + `Server` API path with hardware auto-detection,
pre-download capacity checks, official manifest SHA-256 pinning, automatic model download, and a clean ready banner.
"""

from __future__ import annotations

import argparse
import contextlib
import http.client
import importlib.util
import json
import os
import platform
import shutil
import socket
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vtrino_engine.chat.request import MODEL_NAME
from vtrino_engine.errors import BlockError

OFFICIAL_REPO_ID = "HadronML/Vtrino-V1-Flash"
OFFICIAL_MANIFEST_SHA256 = "7375acb9d7de93a80509629f91be10a29decae0d8896bd7df20440603f18bffc"
# Verified previous official release manifest SHA-256 pins (for safe offline / --no-download fallback).
PREVIOUS_OFFICIAL_MANIFEST_SHA256S: frozenset[str] = frozenset({
    "81b670ddc3798efb66a0b4f52d9a632bc5cd97ca2870cdbc6c5f1a4ef6d75b4f",
})
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
_SECOND_GPU_MIN_FREE_VRAM_BYTES = 11 * 2**30
_SECOND_GPU_MIN_FREE_RAM_BYTES = 20 * 2**30
_OFFLINE_EXC_NAMES = frozenset({
    "OfflineModeIsEnabled",
    "LocalEntryNotFoundError",
    "TransportError",
    "NetworkError",
    "ConnectError",
    "ConnectTimeout",
    "ReadTimeout",
    "WriteTimeout",
    "PoolTimeout",
    "TimeoutException",
    "ProxyError",
    "ConnectionError",
    "TimeoutError",
    "Timeout",
    "MaxRetryError",
    "NameResolutionError",
    "NewConnectionError",
    "gaierror",
})
_HTTP_RESPONSE_EXC_NAMES = frozenset({"HfHubHTTPError", "HTTPStatusError"})


class OfflineSyncError(BlockError):
    """Raised when syncing the model distribution from Hugging Face fails due to offline/network unavailability."""


def _is_network_unreachable(exc: BaseException) -> bool:
    """Return True if `exc` (or its cause chain) indicates offline/network unreachability rather than HTTP/disk errors."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    for _ in range(12):
        if cur is None or id(cur) in seen:
            break
        seen.add(id(cur))
        mro_names = {cls.__name__ for cls in type(cur).__mro__}
        if mro_names & _HTTP_RESPONSE_EXC_NAMES:
            return False
        if isinstance(cur, (ConnectionError, TimeoutError, socket.gaierror)) or (mro_names & _OFFLINE_EXC_NAMES):
            return True
        cur = cur.__cause__ if cur.__cause__ is not None else cur.__context__
    return False


@dataclass(frozen=True)
class CudaGpuInfo:
    """Snapshot of a single NVIDIA CUDA device's identity and current free/total VRAM."""

    index: int
    name: str
    free_bytes: int
    total_bytes: int


def list_cuda_gpus() -> list[CudaGpuInfo]:
    """Enumerate all visible CUDA GPUs with their current free and total VRAM (returns `[]` if CUDA unavailable)."""
    if importlib.util.find_spec("torch") is None:
        return []
    import torch

    if not torch.cuda.is_available():
        return []
    count = int(torch.cuda.device_count())
    gpus: list[CudaGpuInfo] = []
    for idx in range(count):
        props = torch.cuda.get_device_properties(idx)
        total_fallback = int(getattr(props, "total_memory", 0))
        try:
            free_b, total_b = torch.cuda.mem_get_info(idx)
            free_int, total_int = int(free_b), int(total_b)
        except RuntimeError:
            free_int, total_int = total_fallback, total_fallback
        gpus.append(CudaGpuInfo(index=idx, name=str(props.name), free_bytes=free_int, total_bytes=total_int))
    return gpus


def select_best_cuda_device(gpus: Sequence[CudaGpuInfo]) -> CudaGpuInfo:
    """Pick the CUDA GPU with the most free VRAM (tie-breaking on largest total VRAM, then lowest index)."""
    if not gpus:
        raise BlockError("BLOCK no CUDA GPU detected.")
    return max(gpus, key=lambda g: (g.free_bytes, g.total_bytes, -g.index))


def _display_host(host: str) -> str:
    return "127.0.0.1" if host in ("0.0.0.0", "::", "") else host


def _is_port_in_use(host: str, port: int) -> bool:
    """Return True if `(host, port)` cannot be bound (or already accepts TCP connections on loopback)."""
    if port <= 0:
        return False
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError:
        infos = [(socket.AF_INET, socket.SOCK_STREAM, 0, "", (host, port))]
    family, socktype, proto, _canon, sockaddr = infos[0]
    with socket.socket(family, socktype, proto) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(sockaddr)
        except OSError:
            return True
    if host in ("0.0.0.0", "::", ""):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.15):
                return True
        except OSError:
            pass
    return False


def find_free_port(host: str, start_port: int, *, attempts: int = 20, port_in_use: Any = None) -> int:
    """Find the first unused TCP port after `start_port` for actionable CLI suggestions."""
    checker = port_in_use or _is_port_in_use
    for candidate in range(start_port + 1, min(65536, start_port + 1 + attempts)):
        if not checker(host, candidate):
            return candidate
    return start_port + 1


def probe_vtrino_server(host: str, port: int, *, timeout: float = 0.5) -> dict[str, Any] | None:
    """Return server metadata if a Vtrino-Engine server is already responding on `(host, port)`, else `None`."""
    if port <= 0:
        return None
    target = _display_host(host)
    conn = http.client.HTTPConnection(target, port, timeout=timeout)
    try:
        conn.request("GET", "/health")
        resp = conn.getresponse()
        body = resp.read()
        if resp.status != 200:
            return None
        health = json.loads(body.decode("utf-8"))
        if not isinstance(health, dict) or health.get("status") != "ok":
            return None
        conn.request("GET", "/v1/models")
        resp2 = conn.getresponse()
        body2 = resp2.read()
        if resp2.status != 200:
            return None
        models_doc = json.loads(body2.decode("utf-8"))
        ids = [m.get("id") for m in models_doc.get("data", []) if isinstance(m, dict)] if isinstance(models_doc, dict) else []
        if MODEL_NAME not in ids:
            return None
        backend_name = "running"
        with contextlib.suppress(Exception):
            conn.request("GET", "/v1/vtrino/info")
            resp3 = conn.getresponse()
            body3 = resp3.read()
            if resp3.status == 200:
                info_doc = json.loads(body3.decode("utf-8"))
                if isinstance(info_doc, dict) and info_doc.get("backend"):
                    backend_name = str(info_doc["backend"])
                    if info_doc.get("fast_mode"):
                        backend_name = f"{backend_name} · fast"
                    if info_doc.get("non_routed_nvfp4"):
                        backend_name = f"{backend_name} · nvfp4"
        return {
            "base_url": f"http://{target}:{port}",
            "models": ids,
            "backend": backend_name,
        }
    except (OSError, http.client.HTTPException, ValueError, json.JSONDecodeError):
        return None
    finally:
        conn.close()


def suggest_second_gpu_instance(
    *,
    list_gpus: Any = None,
    host_avail: Any = None,
) -> tuple[CudaGpuInfo | None, int]:
    """Return `(best_available_gpu, total_gpu_count)` if a second CUDA instance can fit on another GPU + free RAM."""
    gpus: list[CudaGpuInfo] = list((list_gpus or list_cuda_gpus)())
    if len(gpus) < 2:
        return None, len(gpus)
    eligible = [g for g in gpus if g.free_bytes >= _SECOND_GPU_MIN_FREE_VRAM_BYTES]
    if not eligible:
        return None, len(gpus)
    if host_avail is None:
        from vtrino_engine.config.hardware import _host_available_bytes

        avail_ram = _host_available_bytes()
    else:
        avail_ram = host_avail()
    if avail_ram is not None and avail_ram < _SECOND_GPU_MIN_FREE_RAM_BYTES:
        return None, len(gpus)
    return select_best_cuda_device(eligible), len(gpus)


def check_port_available(
    host: str,
    port: int,
    *,
    command_name: str = "vtrino run",
    port_in_use: Any = None,
    probe: Any = None,
    list_gpus: Any = None,
    host_avail: Any = None,
) -> None:
    """Fail fast before model download/load if `(host, port)` is already occupied, with actionable guidance."""
    if port <= 0:
        return
    checker = port_in_use or _is_port_in_use
    if not checker(host, port):
        return
    next_port = find_free_port(host, port, port_in_use=checker)
    running = (probe or probe_vtrino_server)(host, port)
    if running is not None:
        lines = [
            f"BLOCK port {port} on {host} is already in use (Vtrino-Engine is already running at {running['base_url']}).",
            f"  - To chat with the running server:  vtrino chat --attach --port {port}",
            f"  - To inspect live stats:            vtrino top --port {port}",
        ]
        cand, gpu_count = suggest_second_gpu_instance(list_gpus=list_gpus, host_avail=host_avail)
        if cand is not None:
            free_gib = cand.free_bytes / (2**30)
            lines.append(
                f"  - Another GPU is available (cuda:{cand.index}: {cand.name}, {free_gib:.1f} GiB free). "
                "To launch a second instance:"
            )
            lines.append(f"      {command_name} --device cuda:{cand.index} --port {next_port}")
        elif gpu_count >= 2:
            lines.append(
                f"  - {gpu_count} CUDA GPUs detected, but none currently have enough free VRAM/RAM for an additional instance."
            )
        raise BlockError("\n".join(lines))
    raise BlockError(
        f"BLOCK port {port} on {host} is already in use by another process.\n"
        f"  - Pass `--port {next_port}` to listen on a different port (e.g. `{command_name} --port {next_port}`)."
    )


def default_model_dir() -> Path:
    """Default local directory for the downloaded Vtrino-V1-Flash distribution."""
    env = os.environ.get("VTRINO_MODEL_DIR", "").strip()
    if env:
        return Path(env).expanduser()
    return Path.home() / ".cache" / "vtrino" / "Vtrino-V1-Flash"


def detect_default_backend(*, list_gpus: Any = None) -> tuple[str, str | None, str]:
    """Auto-detect the best local compute backend (Apple Metal MLX or NVIDIA CUDA with max free VRAM)."""
    if sys.platform == "darwin" and platform.machine() == "arm64":
        if importlib.util.find_spec("mlx") is not None:
            import mlx.core as mx

            if mx.default_device().type == mx.DeviceType.gpu:
                info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
                name = str(info.get("device_name", "Apple Silicon"))
                return "mlx", None, f"MLX / Metal ({name})"
        raise BlockError(
            "BLOCK Apple Silicon detected, but MLX is not installed. "
            "Install it with `uv sync --extra mlx` (or pass `--backend reference` explicitly)."
        )
    gpus = list((list_gpus or list_cuda_gpus)())
    if gpus:
        best = select_best_cuda_device(gpus)
        if len(gpus) > 1:
            free_gib = best.free_bytes / (2**30)
            total_gib = best.total_bytes / (2**30)
            label = f"CUDA {best.name} (cuda:{best.index}, {free_gib:.1f}/{total_gib:.1f} GiB free; {len(gpus)} GPUs)"
        else:
            label = f"CUDA ({best.name})"
        return "torch", f"cuda:{best.index}", label
    raise BlockError(
        "BLOCK No supported GPU accelerator detected (NVIDIA CUDA or Apple Silicon MLX). "
        "Install CUDA extras (`uv sync --extra cuda`) or MLX extras (`uv sync --extra mlx`), "
        "or pass `--backend reference` explicitly."
    )


def auto_non_routed_nvfp4_for_cuda(
    device: str | None,
    *,
    list_gpus: Any = None,
) -> tuple[bool, str | None]:
    """Auto-enable `--non-routed-nvfp4` on 8 GB class discrete NVIDIA GPUs (`7.5 <= VRAM < 10.5 GiB`)."""
    if not isinstance(device, str) or not device.startswith("cuda"):
        return False, None
    from vtrino_engine.config.hardware import cuda_device_index
    from vtrino_engine.config.placement import EIGHT_GB_VRAM_MAX_BYTES, EIGHT_GB_VRAM_MIN_BYTES

    dev_idx = cuda_device_index(device)
    gpus = list((list_gpus or list_cuda_gpus)())
    matched = next((g for g in gpus if g.index == dev_idx), None)
    if matched is None:
        return False, None
    if EIGHT_GB_VRAM_MIN_BYTES <= matched.total_bytes < EIGHT_GB_VRAM_MAX_BYTES:
        return True, (
            f"WARNING: 8 GB GPU VRAM detected ({matched.name}, {matched.total_bytes / (2**30):.1f} GiB) -- "
            "automatically enabling --non-routed-nvfp4 (-1.45 GiB VRAM; may reduce output quality vs FP8; "
            "benchmark quality is unverified)."
        )
    return False, None


def _nearest_existing_dir(path: Path) -> Path:
    """Walk upward from `path` until an existing directory is found (for disk space checks before download)."""
    cur = path.expanduser().resolve()
    while not cur.exists():
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    return cur if cur.is_dir() else cur.parent


def _existing_dir_bytes(path: Path) -> int:
    """Total size of regular files already present in `path` (supports resuming a partial HF download)."""
    if not path.is_dir():
        return 0
    total = 0
    for item in path.rglob("*"):
        try:
            if item.is_file() and not item.is_symlink():
                total += item.stat().st_size
        except OSError:
            continue
    return total


def preflight_hardware_check(
    *,
    backend: str,
    device: str | None,
    root: Path,
    will_download: bool,
    kv_placement: str | None = None,
    gpu_slots: int | None = None,
    speculative: str = "auto",
    settings_path: Path | None = None,
    non_routed_nvfp4: bool = False,
    ignore_hardware_check: bool = False,
    detect: Any = None,
    disk_usage: Any = None,
) -> list[str]:
    """Validate RAM / VRAM / Metal working set and download disk space BEFORE pulling 120 GB or loading weights.

    Returns any non-blocking headroom warnings (also printed to stderr). Raises `BlockError` on insufficient
    hardware unless `ignore_hardware_check=True`, in which case a warning is printed and execution proceeds.
    """
    from vtrino_engine.config import _load_file, load_settings
    from vtrino_engine.config.hardware import GB, cuda_device_index, detect_hardware
    from vtrino_engine.config.memory import (
        GeometryError,
        adjust_plan_for_gpu_slots,
        compute_plan,
        geometry_from_config,
        hardware_warnings,
        require_fits,
        required_download_bytes,
        target_geometry,
    )
    from vtrino_engine.config.placement import auto_kv_placement, resolve_placement
    from vtrino_engine.config.resolved import ResolvedExecutionPlan
    from vtrino_engine.dist.io import read_json, safe_path

    geometry = target_geometry()
    if (root / "config.json").is_file():
        try:
            geometry = geometry_from_config(read_json(safe_path(root, "config.json")))
        except (BlockError, GeometryError, OSError, ValueError):
            geometry = target_geometry()

    is_mlx = backend == "mlx"
    is_cuda = backend == "torch" and isinstance(device, str) and device.startswith("cuda")
    warnings_out: list[str] = []

    try:
        if is_mlx or is_cuda:
            values: dict[str, Any] = {} if settings_path is None else dict(_load_file(settings_path))
            if is_mlx:
                values["backend"] = "mlx"
                values["device"] = None
                values.setdefault("pool_resident_all", True)
            else:
                values["backend"] = "torch"
                values["device"] = device
            if kv_placement is not None:
                values["kv_placement"] = kv_placement
            if speculative in ("off", "1"):
                values["speculative_block"] = 0
            elif speculative in ("4", "8"):
                values["speculative_block"] = int(speculative)
            settings = load_settings(None, values)
            execution = ResolvedExecutionPlan.from_settings(settings)
            if is_mlx:
                hw = (detect or detect_hardware)(backend="mlx")
                plan = compute_plan(settings, geometry, hw, execution=execution, non_routed_nvfp4=non_routed_nvfp4)
            else:
                dev_idx = cuda_device_index(device)
                hw = (detect or detect_hardware)(backend="cuda", device_index=dev_idx)
                settings, _ = auto_kv_placement(
                    settings, geometry, hw, execution=execution,
                    drafter_shared_head=True, qsa_triton_attention=True,
                    non_routed_nvfp4=non_routed_nvfp4,
                )
                eff_slots = (
                    gpu_slots if gpu_slots is not None else resolve_placement(
                        settings, geometry, hw, execution=execution, backend="cuda",
                        drafter_shared_head=True, qsa_triton_attention=True,
                        non_routed_nvfp4=non_routed_nvfp4,
                    ).gpu_slots
                )
                plan = adjust_plan_for_gpu_slots(
                    compute_plan(settings, geometry, hw, execution=execution, non_routed_nvfp4=non_routed_nvfp4),
                    eff_slots,
                )
            require_fits(plan)
            warnings_out.extend(hardware_warnings(plan))

        if will_download:
            needed = required_download_bytes(geometry)
            target_parent = _nearest_existing_dir(root)
            free = int((disk_usage or shutil.disk_usage)(target_parent).free)
            existing = _existing_dir_bytes(root)
            if free + existing < needed:
                extra_note = f" ({(free + existing) / GB:.1f} GB incl. partial files)" if existing > 0 else ""
                raise BlockError(
                    f"BLOCK insufficient disk space at {root}: "
                    f"{free / GB:.1f} GB free{extra_note}, ~{needed / GB:.1f} GB required to download {MODEL_NAME}. "
                    "Free up space or set --root / VTRINO_MODEL_DIR to another drive."
                )
    except BlockError as exc:
        if ignore_hardware_check:
            print(f"WARNING: --ignore-hardware-check bypassed hardware/disk preflight block:\n{exc}", file=sys.stderr)
            return []
        raise BlockError(f"{exc}\n  Pass --ignore-hardware-check to override this preflight check at your own risk.") from exc

    for msg in warnings_out:
        print(msg, file=sys.stderr)
    return warnings_out


def pull_model(
    *,
    repo_id: str = OFFICIAL_REPO_ID,
    target_dir: Path | None = None,
    manifest_sha256: str | None = OFFICIAL_MANIFEST_SHA256,
    force: bool = False,
) -> Path:
    """Download the model distribution from Hugging Face and verify its manifest SHA-256 pin."""
    from vtrino_engine.dist.io import file_pin, safe_path

    dest = (target_dir or default_model_dir()).expanduser().resolve()
    manifest_path = dest / "vtrino-manifest.json"
    if not force and manifest_path.is_file():
        actual = file_pin(safe_path(dest, "vtrino-manifest.json"))["sha256"]
        if manifest_sha256 is None or actual == manifest_sha256:
            print(f"vtrino pull: model already verified at {dest}", file=sys.stderr)
            return dest
        print(
            f"vtrino pull: local manifest SHA ({actual[:12]}...) differs from pin "
            f"({manifest_sha256[:12]}...); syncing from {repo_id}...",
            file=sys.stderr,
        )

    if os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes"):
        raise OfflineSyncError(f"BLOCK cannot sync {repo_id} while offline (HF_HUB_OFFLINE is enabled).")

    if importlib.util.find_spec("huggingface_hub") is None:
        raise BlockError(
            "BLOCK `huggingface_hub` is required to download models automatically. "
            "Install it with `uv pip install huggingface-hub` or download the model manually and pass `--root PATH`."
        )
    from huggingface_hub import snapshot_download

    dest.mkdir(parents=True, exist_ok=True)
    if repo_id == OFFICIAL_REPO_ID:
        from vtrino_engine.config.hardware import GB
        from vtrino_engine.config.memory import required_download_bytes, target_geometry

        needed = required_download_bytes(target_geometry())
        free = int(shutil.disk_usage(dest).free)
        existing = _existing_dir_bytes(dest)
        if free + existing < needed:
            print(
                f"WARNING: low free disk space at {dest}: {free / GB:.1f} GB free, "
                f"~{needed / GB:.1f} GB required for {repo_id}.",
                file=sys.stderr,
            )
    print(f"vtrino pull: downloading {repo_id} -> {dest}", file=sys.stderr)
    try:
        snapshot_download(repo_id=repo_id, local_dir=str(dest))
    except BlockError:
        raise
    except Exception as exc:
        if _is_network_unreachable(exc):
            raise OfflineSyncError(
                f"BLOCK cannot reach {repo_id} (offline or network unavailable): {exc}"
            ) from exc
        raise BlockError(f"BLOCK failed to download {repo_id}: {exc}") from exc
    if not manifest_path.is_file():
        raise BlockError(f"BLOCK downloaded directory is missing vtrino-manifest.json: {dest}")
    actual = file_pin(safe_path(dest, "vtrino-manifest.json"))["sha256"]
    if manifest_sha256 is not None and actual != manifest_sha256:
        raise BlockError(
            f"BLOCK downloaded manifest SHA ({actual}) does not match expected pin ({manifest_sha256})"
        )
    print(f"vtrino pull: verified {dest} (manifest {actual[:12]}...)", file=sys.stderr)
    return dest


def _has_nvfp4_overlay_files(root: Path) -> bool:
    overlay_dir = root / "non-routed-nvfp4"
    return overlay_dir.is_dir() and any(
        p.is_file() and p.name.startswith("layer-") and p.name.endswith(".safetensors")
        for p in overlay_dir.iterdir()
    )


def sync_model_for_launch(
    *,
    root: Path,
    repo_id: str,
    manifest_sha256: str,
    manifest_sha256_explicit: bool,
    no_download: bool,
    non_routed_nvfp4: bool,
    pull_fn: Callable[..., Path] | None = None,
) -> tuple[Path, str]:
    """Ensure `root` has a verified manifest matching `manifest_sha256`, syncing deltas when online.

    - Matching local manifest: zero network access.
    - Missing local manifest: downloads via `pull_model` (fails cleanly if offline).
    - Outdated local manifest: attempts delta sync via `pull_model`. If offline (or `--no-download`),
      safely falls back ONLY when the local manifest matches a verified previous official release pin
      and satisfies requested options (e.g. `--non-routed-nvfp4`); unknown/tampered manifests always BLOCK.
    """
    from vtrino_engine.dist.io import file_pin, safe_path

    pull = pull_fn or pull_model
    manifest_path = root / "vtrino-manifest.json"
    if not manifest_path.is_file():
        synced = pull(repo_id=repo_id, target_dir=root, manifest_sha256=manifest_sha256)
        return synced, manifest_sha256

    local_sha = file_pin(safe_path(root, "vtrino-manifest.json"))["sha256"]
    if local_sha == manifest_sha256:
        return root, manifest_sha256

    can_fallback_prev = (
        not manifest_sha256_explicit
        and manifest_sha256 == OFFICIAL_MANIFEST_SHA256
        and repo_id == OFFICIAL_REPO_ID
        and local_sha in PREVIOUS_OFFICIAL_MANIFEST_SHA256S
    )

    def _fallback_or_block(reason: str) -> tuple[Path, str]:
        if can_fallback_prev:
            if non_routed_nvfp4 and not _has_nvfp4_overlay_files(root):
                raise BlockError(
                    f"BLOCK {reason}: local model is verified previous release ({local_sha[:12]}...), "
                    "which does not include non-routed-nvfp4/ weights. "
                    "Reconnect and run `vtrino pull`, or omit `--non-routed-nvfp4` to run the existing FP8 weights offline."
                )
            print(
                f"WARNING: {reason}; continuing with verified previous official release ({local_sha[:12]}...). "
                f"Run `vtrino pull` when online to sync the latest release ({manifest_sha256[:12]}...).",
                file=sys.stderr,
            )
            return root, local_sha
        raise BlockError(
            f"BLOCK {reason}: local manifest SHA ({local_sha[:12]}...) does not match pinned SHA "
            f"({manifest_sha256[:12]}...). Run `vtrino pull` when online to sync, or pass "
            f"`--manifest-sha256 {local_sha}` if you intentionally want to run a custom local distribution."
        )

    if no_download:
        return _fallback_or_block("--no-download specified")

    try:
        synced = pull(repo_id=repo_id, target_dir=root, manifest_sha256=manifest_sha256)
    except OfflineSyncError:
        return _fallback_or_block(f"offline (cannot reach {repo_id})")
    return synced, manifest_sha256


def format_ready_banner(
    *,
    host: str,
    port: int,
    model: str = MODEL_NAME,
    backend_label: str = "",
) -> str:
    """Render a compact, readable terminal box once the HTTP server is ready."""
    display_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    base = f"http://{display_host}:{port}"
    header = f"Vtrino-Engine API ready  ·  {model}"
    if backend_label:
        header += f"  ({backend_label})"
    rows = [
        ("OpenAI API", f"{base}/v1"),
        ("Anthropic", base),
        ("Chat", f"vtrino chat --attach --port {port}"),
        ("Monitor", f"vtrino top --port {port}"),
        ("Connect", f"vtrino connect --port {port}"),
    ]
    width = max(len(header), *(12 + len(v) for _, v in rows)) + 4
    top = "┌" + "─" * width + "┐"
    mid = "├" + "─" * width + "┤"
    bot = "└" + "─" * width + "┘"
    lines = [top, f"│  {header:<{width - 4}}  │", mid]
    for k, v in rows:
        cell = f"{k:<11} {v}"
        lines.append(f"│  {cell:<{width - 4}}  │")
    lines.append(bot)
    return "\n".join(lines)


def main_pull(argv: list[str]) -> int:
    """CLI entrypoint for `vtrino pull`."""
    parser = argparse.ArgumentParser(
        prog="vtrino pull",
        description="Download and verify the official Vtrino-V1-Flash distribution from Hugging Face",
    )
    parser.add_argument("--dir", type=Path, default=None, help="target directory (default: $VTRINO_MODEL_DIR or ~/.cache/vtrino/Vtrino-V1-Flash)")
    parser.add_argument("--repo-id", default=OFFICIAL_REPO_ID, help=f"Hugging Face repo ID (default: {OFFICIAL_REPO_ID})")
    parser.add_argument("--manifest-sha256", default=OFFICIAL_MANIFEST_SHA256,
                        help="expected SHA-256 of vtrino-manifest.json (defaults to the official release pin)")
    parser.add_argument("--force", action="store_true", help="re-sync even if the local manifest already matches")
    args = parser.parse_args(argv)
    try:
        pull_model(
            repo_id=args.repo_id,
            target_dir=args.dir,
            manifest_sha256=args.manifest_sha256,
            force=args.force,
        )
    except (BlockError, OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


def main_run(argv: list[str]) -> int:
    """CLI entrypoint for `vtrino run`: auto-configured local API server (OpenAI + Anthropic)."""
    from vtrino_engine.cli import _speculative_option
    from vtrino_engine.routed.dynamic_types import parse_gpu_standin

    parser = argparse.ArgumentParser(
        prog="vtrino run",
        description="Start the local OpenAI/Anthropic API server with automatic hardware detection and optimization",
    )
    parser.add_argument("model_dir", nargs="?", type=Path, default=None,
                        help="local model directory (default: $VTRINO_MODEL_DIR or ~/.cache/vtrino/Vtrino-V1-Flash)")
    parser.add_argument("--root", type=Path, default=None, help="alias for model_dir")
    parser.add_argument("--manifest-sha256", default=None,
                        help="SHA-256 pin of vtrino-manifest.json (defaults to official Vtrino-V1-Flash release pin)")
    parser.add_argument("--repo-id", default=OFFICIAL_REPO_ID, help=f"Hugging Face repo for auto-download (default: {OFFICIAL_REPO_ID})")
    parser.add_argument("--no-download", action="store_true", help="do not access Hugging Face to download or sync updates")
    parser.add_argument("--backend", choices=["auto", "torch", "mlx", "reference"], default="auto",
                        help="compute backend (default: auto-detect NVIDIA CUDA or Apple Metal MLX)")
    parser.add_argument("--device", default=None, help="torch device (default: CUDA GPU with the most free VRAM)")
    parser.add_argument("--toy", action="store_true", help="launch the tiny synthetic model for instant API smoke testing")
    parser.add_argument("--host", default="127.0.0.1", help="listen host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=18085, help="listen port (default: 18085)")
    parser.add_argument("--allow-remote", action="store_true", help="explicitly allow listening on non-loopback interfaces")
    parser.add_argument("--speculative", default="auto", choices=["auto", "off", "1", "4", "8"],
                        help="speculative decoding block (default: auto)")
    parser.add_argument("--fast", action="store_true",
                        help="speed-priority P2PR preset (calibrated 0.025-0.055 per-layer thresholds, layer_cap=1, token_cap=48; "
                             "trades output quality for higher tok/s; benchmark quality unverified)")
    parser.add_argument("--non-routed-nvfp4", action="store_true",
                        help="load 4-bit NVFP4 non-routed layer weights from non-routed-nvfp4/ (lm_head stays FP8; "
                             "independent of --fast; may reduce output quality vs FP8, benchmark quality unverified)")
    parser.add_argument("--gpu-slots", type=int, default=None, help="CUDA GPU-tier expert slots override")
    parser.add_argument("--kv-placement", choices=["gpu", "ram_pinned", "unified"], default=None, help="KV cache placement override")
    parser.add_argument("--gpu-standin", type=str, default=None,
                        help="GPU-resident expert stand-in on CUDA (default: auto — 0/exact on 24GB+ [>=5000 slots], "
                             "balanced on 12-16GB with slight quality tradeoff; pass 0 for exact routing)")
    parser.add_argument("--direct-uva", action=argparse.BooleanOptionalAction, default=None,
                        help="CUDA Direct UVA toggle (default: auto)")
    parser.add_argument("--max-queue", type=int, default=4, help="queue limit (default: 4)")
    parser.add_argument("--request-timeout", type=float, default=0.0, help="per-request timeout seconds (0 = unlimited)")
    parser.add_argument("--config", type=Path, default=None, help="execution settings JSON/YAML")
    parser.add_argument("--ignore-hardware-check", action="store_true",
                        help="bypass pre-download and startup RAM/VRAM/Metal/disk capacity checks (unsafe; may OOM or swap heavily)")
    parser.add_argument("--verbose", action="store_true", help="show detailed internal backend diagnostics during startup")
    args = parser.parse_args(argv)

    if args.host not in LOOPBACK_HOSTS and not args.allow_remote:
        print(f"BLOCK {args.host} is not loopback. External listening requires explicit --allow-remote.", file=sys.stderr)
        return 2
    if args.request_timeout < 0:
        print("BLOCK --request-timeout must be >= 0 (0 = unlimited).", file=sys.stderr)
        return 2
    if args.toy and args.fast:
        print("BLOCK --fast cannot be combined with --toy.", file=sys.stderr)
        return 2
    if args.toy and args.non_routed_nvfp4:
        print("BLOCK --non-routed-nvfp4 cannot be combined with --toy.", file=sys.stderr)
        return 2
    request_timeout = None if args.request_timeout == 0 else args.request_timeout

    try:
        check_port_available(
            args.host,
            args.port,
            command_name="vtrino run --toy" if args.toy else "vtrino run",
        )
    except BlockError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    if args.toy:
        from vtrino_engine.serve import run_toy_server

        spec = None if args.speculative in ("auto", "off", "1") else _speculative_option(args.speculative)
        return run_toy_server(
            host=args.host,
            port=args.port,
            max_queue=args.max_queue,
            request_timeout=request_timeout,
            speculative=spec,
            show_banner=True,
            quiet_startup=not args.verbose,
        )

    if args.model_dir is not None and args.root is not None:
        print("BLOCK specify either positional model_dir or --root, not both.", file=sys.stderr)
        return 2
    root = (args.root or args.model_dir or default_model_dir()).expanduser().resolve()
    try:
        if args.backend == "auto":
            backend, device, hw_label = detect_default_backend()
            if args.device is not None:
                if backend != "torch":
                    raise BlockError("BLOCK --device can only be specified with --backend torch.")
                device = args.device
        else:
            backend = args.backend
            if backend == "torch":
                if args.device is not None:
                    device = args.device
                    hw_label = f"torch ({device})"
                else:
                    gpus = list_cuda_gpus()
                    if gpus:
                        best = select_best_cuda_device(gpus)
                        device = f"cuda:{best.index}"
                        hw_label = (
                            f"CUDA {best.name} ({device}, {best.free_bytes / (2**30):.1f}/{best.total_bytes / (2**30):.1f} GiB free; "
                            f"{len(gpus)} GPUs)"
                            if len(gpus) > 1
                            else f"CUDA ({best.name})"
                        )
                    else:
                        device = "cuda:0"
                        hw_label = "torch (cuda:0)"
            else:
                if args.device is not None:
                    raise BlockError("BLOCK --device can only be specified with --backend torch.")
                device = None
                hw_label = "MLX / Metal" if backend == "mlx" else "CPU reference"

        is_cuda = backend == "torch" and isinstance(device, str) and device.startswith("cuda")
        is_mlx = backend == "mlx"
        effective_nvfp4 = bool(args.non_routed_nvfp4)
        if is_cuda and not effective_nvfp4:
            auto_nv4, nv4_notice = auto_non_routed_nvfp4_for_cuda(device)
            if auto_nv4:
                effective_nvfp4 = True
                if nv4_notice:
                    print(nv4_notice, file=sys.stderr)

        manifest_sha256_explicit = args.manifest_sha256 is not None
        effective_sha = OFFICIAL_MANIFEST_SHA256 if args.manifest_sha256 is None else args.manifest_sha256

        has_manifest = (root / "vtrino-manifest.json").is_file()
        if not has_manifest and args.no_download:
            raise BlockError(
                f"BLOCK model directory does not contain vtrino-manifest.json: {root}. "
                "Run `vtrino pull` or omit `--no-download` to download automatically."
            )

        preflight_hardware_check(
            backend=backend,
            device=device,
            root=root,
            will_download=not has_manifest,
            kv_placement=args.kv_placement,
            gpu_slots=args.gpu_slots,
            speculative=args.speculative,
            settings_path=args.config,
            non_routed_nvfp4=effective_nvfp4,
            ignore_hardware_check=args.ignore_hardware_check,
        )

        root, effective_sha = sync_model_for_launch(
            root=root,
            repo_id=args.repo_id,
            manifest_sha256=effective_sha,
            manifest_sha256_explicit=manifest_sha256_explicit,
            no_download=args.no_download,
            non_routed_nvfp4=effective_nvfp4,
            pull_fn=pull_model,
        )

        from vtrino_engine.config.placement import is_auto_gpu_standin

        gpu_standin_raw = ("auto" if is_cuda else "0") if args.gpu_standin is None else args.gpu_standin
        if not is_auto_gpu_standin(gpu_standin_raw):
            parse_gpu_standin(gpu_standin_raw)
    except (BlockError, OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    display_label = f"{hw_label} · fast" if args.fast else hw_label
    if effective_nvfp4:
        display_label = f"{display_label} · nvfp4"
    print(f"Vtrino-Engine: loading {MODEL_NAME} on {display_label} from {root} ...", file=sys.stderr, flush=True)

    from vtrino_engine.serve import run_distribution_server

    spec_opt = _speculative_option(args.speculative)
    overrides: dict[str, Any] = {}
    if args.kv_placement is not None:
        overrides["kv_placement"] = args.kv_placement

    return run_distribution_server(
        root=str(root),
        manifest_sha256=effective_sha,
        host=args.host,
        port=args.port,
        max_queue=args.max_queue,
        request_timeout=request_timeout,
        backend=backend,
        device=device,
        speculative=spec_opt,
        speculative_explicit=args.speculative != "auto",
        gpu_slots=args.gpu_slots,
        settings_path=args.config,
        qsa_prefill_batched=is_cuda,
        malloc_policy="fixed-trim" if is_cuda else "default",
        fast_mode=args.fast,
        non_routed_nvfp4=effective_nvfp4,
        expert_prefetch=(is_cuda or (is_mlx and not args.fast)),
        mlx_dynamic_block=1,
        spec_state_capture=(is_cuda or is_mlx),
        qsa_triton_attention=is_cuda,
        routed_prefill_bf16=is_cuda,
        prefill_observe_gpu=is_cuda,
        gpu_standin=gpu_standin_raw,
        routed_int8=is_cuda,
        prefetch_rule=is_cuda,
        ram_handshake=is_cuda,
        ram_handshake_loads=is_cuda,
        direct_uva=args.direct_uva,
        verify_graph=(None if is_cuda else False),
        drafter_shared_head=is_cuda,
        mlx_fp8_kernel=True,
        mlx_gdn_kernel=True,
        mlx_routed_kernel=True,
        settings_overrides=overrides,
        show_banner=True,
        quiet_startup=not args.verbose,
        backend_label=display_label,
        ignore_hardware_check=args.ignore_hardware_check,
        emit_hardware_warnings=False,
    )


__all__ = [
    "OFFICIAL_MANIFEST_SHA256",
    "OFFICIAL_REPO_ID",
    "PREVIOUS_OFFICIAL_MANIFEST_SHA256S",
    "CudaGpuInfo",
    "OfflineSyncError",
    "auto_non_routed_nvfp4_for_cuda",
    "check_port_available",
    "default_model_dir",
    "detect_default_backend",
    "find_free_port",
    "format_ready_banner",
    "list_cuda_gpus",
    "main_pull",
    "main_run",
    "preflight_hardware_check",
    "probe_vtrino_server",
    "pull_model",
    "select_best_cuda_device",
    "suggest_second_gpu_instance",
    "sync_model_for_launch",
]
