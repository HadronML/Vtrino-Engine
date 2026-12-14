"""User-friendly launch helpers: `vtrino run` (one-command start) and `vtrino pull` (verified HF download).

`vtrino serve` remains the strict explicit interface for scripting and CI; `vtrino run` wraps the exact same
verified `Engine` + `Server` path with hardware auto-detection, official manifest SHA-256 pinning, automatic
model download, and a clean startup banner pointing to the built-in Web UI and APIs.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Any

from vtrino_engine.chat.request import MODEL_NAME
from vtrino_engine.errors import BlockError

OFFICIAL_REPO_ID = "HadronML/Vtrino-V1-Flash"
OFFICIAL_MANIFEST_SHA256 = "81b670ddc3798efb66a0b4f52d9a632bc5cd97ca2870cdbc6c5f1a4ef6d75b4f"
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


def default_model_dir() -> Path:
    """Default local directory for the downloaded Vtrino-V1-Flash distribution."""
    env = os.environ.get("VTRINO_MODEL_DIR", "").strip()
    if env:
        return Path(env).expanduser()
    return Path.home() / ".cache" / "vtrino" / "Vtrino-V1-Flash"


def detect_default_backend() -> tuple[str, str | None, str]:
    """Auto-detect the best local compute backend (Apple Metal MLX or NVIDIA CUDA)."""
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
    if importlib.util.find_spec("torch") is not None:
        import torch

        if torch.cuda.is_available():
            name = str(torch.cuda.get_device_name(0))
            return "torch", "cuda:0", f"CUDA ({name})"
    raise BlockError(
        "BLOCK No supported GPU accelerator detected (NVIDIA CUDA or Apple Silicon MLX). "
        "Install CUDA extras (`uv sync --extra cuda`) or MLX extras (`uv sync --extra mlx`), "
        "or pass `--backend reference` explicitly."
    )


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
    ignore_hardware_check: bool = False,
    detect: Any = None,
    disk_usage: Any = None,
) -> list[str]:
    """Validate RAM / VRAM / Metal working set and download disk space BEFORE pulling 120 GB or loading weights.

    Returns any non-blocking headroom warnings (also printed to stderr). Raises `BlockError` on insufficient
    hardware unless `ignore_hardware_check=True`, in which case a warning is printed and execution proceeds.
    """
    from vtrino_engine.config import _load_file, load_settings
    from vtrino_engine.config.hardware import GiB, cuda_device_index, detect_hardware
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
                plan = compute_plan(settings, geometry, hw, execution=execution)
            else:
                dev_idx = cuda_device_index(device)
                hw = (detect or detect_hardware)(backend="cuda", device_index=dev_idx)
                settings, _ = auto_kv_placement(
                    settings, geometry, hw, execution=execution,
                    drafter_shared_head=True, qsa_triton_attention=True,
                )
                eff_slots = (
                    gpu_slots if gpu_slots is not None else resolve_placement(
                        settings, geometry, hw, execution=execution, backend="cuda",
                        drafter_shared_head=True, qsa_triton_attention=True,
                    ).gpu_slots
                )
                plan = adjust_plan_for_gpu_slots(compute_plan(settings, geometry, hw, execution=execution), eff_slots)
            require_fits(plan)
            warnings_out.extend(hardware_warnings(plan))

        if will_download:
            needed = required_download_bytes(geometry)
            target_parent = _nearest_existing_dir(root)
            free = int((disk_usage or shutil.disk_usage)(target_parent).free)
            existing = _existing_dir_bytes(root)
            if free + existing < needed:
                extra_note = f" ({(free + existing) / GiB:.1f} GiB incl. partial files)" if existing > 0 else ""
                raise BlockError(
                    f"BLOCK insufficient disk space at {root}: "
                    f"{free / GiB:.1f} GiB free{extra_note}, ~{needed / GiB:.1f} GiB required to download {MODEL_NAME}. "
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

    if importlib.util.find_spec("huggingface_hub") is None:
        raise BlockError(
            "BLOCK `huggingface_hub` is required to download models automatically. "
            "Install it with `uv pip install huggingface-hub` or download the model manually and pass `--root PATH`."
        )
    from huggingface_hub import snapshot_download

    dest.mkdir(parents=True, exist_ok=True)
    if repo_id == OFFICIAL_REPO_ID:
        from vtrino_engine.config.hardware import GiB
        from vtrino_engine.config.memory import required_download_bytes, target_geometry

        needed = required_download_bytes(target_geometry())
        free = int(shutil.disk_usage(dest).free)
        existing = _existing_dir_bytes(dest)
        if free + existing < needed:
            print(
                f"WARNING: low free disk space at {dest}: {free / GiB:.1f} GiB free, "
                f"~{needed / GiB:.1f} GiB required for {repo_id}.",
                file=sys.stderr,
            )
    print(f"vtrino pull: downloading {repo_id} -> {dest}", file=sys.stderr)
    snapshot_download(repo_id=repo_id, local_dir=str(dest))
    if not manifest_path.is_file():
        raise BlockError(f"BLOCK downloaded directory is missing vtrino-manifest.json: {dest}")
    actual = file_pin(safe_path(dest, "vtrino-manifest.json"))["sha256"]
    if manifest_sha256 is not None and actual != manifest_sha256:
        raise BlockError(
            f"BLOCK downloaded manifest SHA ({actual}) does not match expected pin ({manifest_sha256})"
        )
    print(f"vtrino pull: verified {dest} (manifest {actual[:12]}...)", file=sys.stderr)
    return dest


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
    header = f"Vtrino-Engine ready  ·  {model}"
    if backend_label:
        header += f"  ({backend_label})"
    rows = [
        ("Web UI", f"{base}/"),
        ("OpenAI API", f"{base}/v1"),
        ("Anthropic", base),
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
    """CLI entrypoint for `vtrino run`: one-command launch with auto-detection, Web UI, and clean banner."""
    from vtrino_engine.cli import _speculative_option
    from vtrino_engine.routed.dynamic_types import parse_gpu_standin

    parser = argparse.ArgumentParser(
        prog="vtrino run",
        description="Start Vtrino-Engine with hardware auto-detection, built-in Web UI, and OpenAI/Anthropic APIs",
    )
    parser.add_argument("model_dir", nargs="?", type=Path, default=None,
                        help="local model directory (default: $VTRINO_MODEL_DIR or ~/.cache/vtrino/Vtrino-V1-Flash)")
    parser.add_argument("--root", type=Path, default=None, help="alias for model_dir")
    parser.add_argument("--manifest-sha256", default=OFFICIAL_MANIFEST_SHA256,
                        help="SHA-256 pin of vtrino-manifest.json (defaults to official Vtrino-V1-Flash release pin)")
    parser.add_argument("--repo-id", default=OFFICIAL_REPO_ID, help=f"Hugging Face repo for auto-download (default: {OFFICIAL_REPO_ID})")
    parser.add_argument("--no-download", action="store_true", help="fail instead of auto-downloading if model_dir is missing")
    parser.add_argument("--backend", choices=["auto", "torch", "mlx", "reference"], default="auto",
                        help="compute backend (default: auto-detect NVIDIA CUDA or Apple Metal MLX)")
    parser.add_argument("--device", default=None, help="torch device (default: cuda:0 when CUDA is detected)")
    parser.add_argument("--toy", action="store_true", help="launch the tiny synthetic model for instant Web UI / API smoke testing")
    parser.add_argument("--host", default="127.0.0.1", help="listen host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=18085, help="listen port (default: 18085)")
    parser.add_argument("--allow-remote", action="store_true", help="explicitly allow listening on non-loopback interfaces")
    parser.add_argument("--open", action="store_true", help="open the built-in Web UI in your default browser once ready")
    parser.add_argument("--speculative", default="auto", choices=["auto", "off", "1", "4", "8"],
                        help="speculative decoding block (default: auto)")
    parser.add_argument("--gpu-slots", type=int, default=None, help="CUDA GPU-tier expert slots override")
    parser.add_argument("--kv-placement", choices=["gpu", "ram_pinned", "unified"], default=None, help="KV cache placement override")
    parser.add_argument("--gpu-standin", type=str, default=None,
                        help="Strata-HotRod GPU stand-in on CUDA (default: balanced; use 0 for exact routing)")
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
    request_timeout = None if args.request_timeout == 0 else args.request_timeout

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
            open_browser=args.open,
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
                device = args.device or "cuda:0"
                hw_label = f"torch ({device})"
            else:
                if args.device is not None:
                    raise BlockError("BLOCK --device can only be specified with --backend torch.")
                device = None
                hw_label = "MLX / Metal" if backend == "mlx" else "CPU reference"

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
            ignore_hardware_check=args.ignore_hardware_check,
        )

        if not has_manifest:
            root = pull_model(
                repo_id=args.repo_id,
                target_dir=root,
                manifest_sha256=args.manifest_sha256,
            )

        is_cuda = backend == "torch" and isinstance(device, str) and device.startswith("cuda")
        is_mlx = backend == "mlx"
        gpu_standin_raw = ("balanced" if is_cuda else "0") if args.gpu_standin is None else args.gpu_standin
        parse_gpu_standin(gpu_standin_raw)
    except (BlockError, OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    print(f"Vtrino-Engine: loading {MODEL_NAME} on {hw_label} from {root} ...", file=sys.stderr, flush=True)

    from vtrino_engine.serve import run_distribution_server

    spec_opt = _speculative_option(args.speculative)
    overrides: dict[str, Any] = {}
    if args.kv_placement is not None:
        overrides["kv_placement"] = args.kv_placement

    return run_distribution_server(
        root=str(root),
        manifest_sha256=args.manifest_sha256,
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
        expert_prefetch=is_cuda,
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
        open_browser=args.open,
        backend_label=hw_label,
        ignore_hardware_check=args.ignore_hardware_check,
        emit_hardware_warnings=False,
    )


__all__ = [
    "OFFICIAL_MANIFEST_SHA256",
    "OFFICIAL_REPO_ID",
    "default_model_dir",
    "detect_default_backend",
    "format_ready_banner",
    "main_pull",
    "main_run",
    "preflight_hardware_check",
    "pull_model",
]
