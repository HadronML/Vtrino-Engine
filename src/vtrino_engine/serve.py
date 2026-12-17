"""`vtrino serve --toy` の起動経路。検査用の合成モデル（48層・512 expert）と合成 byte tokenizer で engine を作り、HTTP を開く。

実重み・実 tokenizer は範囲外（配布の tokenizer.json は読込口だけ契約として置く）。よって起動時に
「合成 tokenizer を使う」ことを標準エラーへ明示し、黙って本番経路を装わない。
"""

from __future__ import annotations

import dataclasses
import json
import sys
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from vtrino_engine.chat.template import ChatTemplate, ChatTokenizer, build_byte_tokenizer
from vtrino_engine.engine import Engine, EngineConfig, routing_log_line
from vtrino_engine.errors import BlockError
from vtrino_engine.server.app import ServerConfig, make_server

CHAT_TEMPLATE = Path(__file__).parent / "chat" / "assets" / "chat_template.jinja"


# E-H20: 適応の入替えの既定の値（window, swaps, decay）。h20 の routing の記録の比較で最も GPU 段の割合が高かった組（0.743）
GPU_TIER_ADAPTIVE: tuple[int, int, float] = (1, 32, 0.9)

def _run_http_server(server: Any, *, on_ready: Callable[[int], int] | None) -> int:
    """Serve indefinitely, or run `on_ready(port)` against a background loopback thread and shut down cleanly."""
    actual_port = int(server.server_address[1])
    if on_ready is None:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return 0
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        return int(on_ready(actual_port))
    finally:
        server.shutdown()
        thread.join(timeout=5.0)
        server.server_close()


def run_toy_server(*, host: str, port: int, max_queue: int, request_timeout: float | None = None, history_pool: str = "c",
                   p2t_mode: str = "dynamic", speculative: Any = None,
                   show_banner: bool = False, quiet_startup: bool = False,
                   on_ready: Callable[[int], int] | None = None) -> int:
    """合成モデルで engine を作り、serve_forever（または on_ready 対話）を回す。Ctrl-C で終了する。

    toy の既定の投機は、検査用の drafter（DFlash2 の toy 配布）が無いため `--speculative off` だけを受ける（既定の auto は理由付き BLOCK）。
    """
    if port > 0:
        from vtrino_engine.launch import check_port_available

        try:
            check_port_available(host, port, command_name="vtrino serve --toy")
        except BlockError as exc:
            print(f"{exc}", file=sys.stderr)
            return 2
    if not quiet_startup or on_ready is None:
        print(
            "vtrino serve --toy: starts with a synthetic tokenizer (byte-level, for checks only) and synthetic weights."
            "Responses are not from a real model.",
            file=sys.stderr,
        )
    with tempfile.TemporaryDirectory(prefix="vtrino-toy-") as tmp:
        tok_path = Path(tmp) / "tokenizer.json"
        build_byte_tokenizer(tok_path)
        tokenizer = ChatTokenizer(tok_path)
        template = ChatTemplate(CHAT_TEMPLATE.read_text(encoding="utf-8"))
        try:
            engine = Engine.toy(tokenizer=tokenizer, template=template,
                                config=EngineConfig(max_output_tokens=512, history_pool=history_pool, p2t_mode=p2t_mode, speculative=speculative))
        except BlockError as exc:
            print(f"{exc}", file=sys.stderr)
            return 2
        if not quiet_startup:
            print(f"vtrino serve --toy: {routing_log_line(engine.routing_receipt)}", file=sys.stderr)  # E-H12d
        server = make_server(engine, ServerConfig(host=host, port=port, max_queue=max_queue, request_timeout=request_timeout))
        actual_port = int(server.server_address[1])
        if on_ready is None:
            print(f"listening on http://{host}:{actual_port}", file=sys.stderr)
            if show_banner:
                from vtrino_engine.launch import format_ready_banner

                print(format_ready_banner(host=host, port=actual_port, backend_label="synthetic toy"), file=sys.stderr)
        return _run_http_server(server, on_ready=on_ready)


def _mlx_backend(*, dynamic_block: int = 1, fp8_kernel: bool = True, gdn_kernel: bool = True,
                 routed_kernel: bool = True, quiet: bool = False) -> object:
    """MLX backend を作る。mlx が無い・Metal GPU で無い環境は理由付きで BLOCK（CPU へ黙って落とさない）。"""
    import importlib.util

    from vtrino_engine.errors import BlockError

    if importlib.util.find_spec("mlx") is None:
        raise BlockError("BLOCK backend=mlx requires mlx (uv sync --extra mlx). Does not silently switch to CPU")
    from vtrino_engine.backends.mlx.backend import MLXBackend

    if not quiet:
        if dynamic_block != 32:
            print(f"vtrino serve: mlx_dynamic_block={dynamic_block} (zero-copy slot layout; prefill values may differ "
                  "from block 32)", file=sys.stderr)
        print(f"vtrino serve: mlx_fp8_kernel={'on' if fp8_kernel else 'off'} (1-8 row FP8 linears read FP8 directly; "
              "~0.1% of outputs differ by ~1 BF16 ulp from off)", file=sys.stderr)
        if gdn_kernel:
            print("vtrino serve: mlx_gdn_kernel=on (GDN decode recurrence as one Metal kernel; values differ "
                  "slightly from off)", file=sys.stderr)
        if routed_kernel and dynamic_block == 1:
            print("vtrino serve: mlx_routed_kernel=on (fused NVFP4 Metal kernel for block=1 decode/verify routed MoE; "
                  "~1 BF16 ulp summation order difference from off)", file=sys.stderr)
    return MLXBackend(dynamic_block=dynamic_block, fp8_kernel=fp8_kernel, gdn_kernel=gdn_kernel,
                      routed_kernel=routed_kernel)


def _torch_placement(*, root: Path, settings: Any, device: str, drafter_shared_head: bool = False,
                     qsa_triton_attention: bool = False, non_routed_nvfp4: bool = False) -> Any:
    """backend=torch の配置（GPU 段の slot 数の式）。CUDA の device だけ式を使い、CPU は None（従来の全 slot）。

    配布 config の寸法と実機の VRAM（torch.cuda.mem_get_info の total）で決める。読めなければ BLOCK（黙って 0 にしない）。
    """
    if not device.startswith("cuda"):
        return None
    from vtrino_engine.config.hardware import cuda_device_index, detect_hardware
    from vtrino_engine.config.memory import geometry_from_config
    from vtrino_engine.config.placement import resolve_placement
    from vtrino_engine.config.resolved import ResolvedExecutionPlan
    from vtrino_engine.dist.io import read_json, safe_path

    geometry = geometry_from_config(read_json(safe_path(root, "config.json")))
    hw = detect_hardware(nvme_dir=settings.nvme_dir, backend="cuda", device_index=cuda_device_index(device))
    execution = ResolvedExecutionPlan.from_settings(settings)
    return resolve_placement(settings, geometry, hw, execution=execution, backend="cuda",
                             drafter_shared_head=drafter_shared_head, qsa_triton_attention=qsa_triton_attention,
                             non_routed_nvfp4=non_routed_nvfp4)


def _auto_torch_kv(*, root: Path, settings: Any, device: str, drafter_shared_head: bool = False,
                   qsa_triton_attention: bool = False, non_routed_nvfp4: bool = False,
                   quiet: bool = False) -> Any:
    """E-H19: CUDA の構成から KV の置き場を選ぶ（明示の値は変えない。check と同じ規則）。CPU の torch はそのまま。"""
    if not device.startswith("cuda"):
        return settings
    from vtrino_engine.config.hardware import cuda_device_index, detect_hardware
    from vtrino_engine.config.memory import geometry_from_config
    from vtrino_engine.config.placement import auto_8gb_prefill_chunk, auto_kv_placement
    from vtrino_engine.config.resolved import ResolvedExecutionPlan
    from vtrino_engine.dist.io import read_json, safe_path

    geometry = geometry_from_config(read_json(safe_path(root, "config.json")))
    hw = detect_hardware(nvme_dir=settings.nvme_dir, backend="cuda", device_index=cuda_device_index(device))
    settings, chunk_reason = auto_8gb_prefill_chunk(settings, hw)
    if chunk_reason is not None and not quiet:
        print(f"vtrino serve: {chunk_reason}", file=sys.stderr)
    chosen, reason = auto_kv_placement(
        settings, geometry, hw, execution=ResolvedExecutionPlan.from_settings(settings),
        drafter_shared_head=drafter_shared_head, qsa_triton_attention=qsa_triton_attention,
        non_routed_nvfp4=non_routed_nvfp4,
    )
    if reason is not None and not quiet:
        print(f"vtrino serve: {reason}", file=sys.stderr)
    return chosen


def cuda_capacity_gate(
    root: Path,
    *,
    manifest_sha256: str,
    settings: Any,
    execution: Any,
    device: str = "cuda:0",
    gpu_slots: int | None = None,
    non_routed_nvfp4: bool = False,
    detect: Any = None,
) -> Any:
    """CUDA の起動前容量判定。配布 config の寸法と実機 VRAM / Host RAM で計算し、足りなければ BLOCK。

    manifest の SHA を外部 pin と照合してから config を読む（loader と同じ順序。pin 前に配布物を読まない）。
    GPU 段へ置かれる expert slot 分の Host RAM 解放（`release_host=True`）を反映したうえで判定する。
    """
    from vtrino_engine.config.hardware import cuda_device_index, detect_hardware
    from vtrino_engine.config.memory import adjust_plan_for_gpu_slots, compute_plan, geometry_from_config, require_fits
    from vtrino_engine.dist.io import file_pin, read_json, safe_path
    from vtrino_engine.errors import BlockError

    if file_pin(safe_path(Path(root), "vtrino-manifest.json"))["sha256"] != manifest_sha256:
        raise BlockError("BLOCK distribution manifest SHA does not match external pin")
    geometry = geometry_from_config(read_json(safe_path(Path(root), "config.json")))
    dev_idx = cuda_device_index(device)
    hw = (detect or detect_hardware)(nvme_dir=settings.nvme_dir, backend="cuda", device_index=dev_idx)
    plan = compute_plan(settings, geometry, hw, execution=execution, non_routed_nvfp4=non_routed_nvfp4)
    if gpu_slots is not None:
        plan = adjust_plan_for_gpu_slots(plan, gpu_slots)
    require_fits(plan)
    return plan


def _emit_hardware_warnings(plan: Any) -> None:
    """Emit user-facing hardware headroom warnings to stderr when a real MemoryPlan is returned."""
    from vtrino_engine.config.memory import MemoryPlan, hardware_warnings

    if not isinstance(plan, MemoryPlan):
        return
    for msg in hardware_warnings(plan):
        print(msg, file=sys.stderr)


def mlx_capacity_gate(root: Path, *, manifest_sha256: str, detect: Any = None,
                      settings: Any = None, execution: Any = None, non_routed_nvfp4: bool = False) -> Any:
    """MLX の起動前容量判定（方針 A: pool を全部常駐）。配布 config の寸法と実機の Metal 上限で計算し、足りなければ BLOCK。

    manifest の SHA を外部 pin と照合してから config を読む（loader と同じ順序。pin 前に配布物を読まない）。
    BLOCK の文面に、上限を上げる `sudo sysctl iogpu.wired_limit_mb=<値>` を示す（engine は自動で変えない）。
    """
    from vtrino_engine.config import load_settings
    from vtrino_engine.config.hardware import detect_hardware
    from vtrino_engine.config.memory import compute_plan, geometry_from_config, require_fits
    from vtrino_engine.dist.io import file_pin, read_json, safe_path
    from vtrino_engine.errors import BlockError

    if file_pin(safe_path(Path(root), "vtrino-manifest.json"))["sha256"] != manifest_sha256:
        raise BlockError("BLOCK distribution manifest SHA does not match external pin")
    settings = load_settings(None, {"backend": "mlx", "pool_resident_all": True}) if settings is None else settings
    geometry = geometry_from_config(read_json(safe_path(Path(root), "config.json")))
    hw = (detect or detect_hardware)(backend="mlx")
    plan = compute_plan(settings, geometry, hw, execution=execution, non_routed_nvfp4=non_routed_nvfp4)
    require_fits(plan)
    return plan


def _resolve_distribution_config_with_verified(
    root: Path, *, manifest_sha256: str, backend: str, device: str | None,
    speculative: Any, settings_path: Path | None = None,
    overrides: dict[str, Any] | None = None, history_pool: str = "c",
    p2t_mode: str = "dynamic", speculative_explicit: bool = True,
    policy_experiment: bool = False, fast_mode: bool = False,
) -> tuple[Any, EngineConfig, Any]:
    """配布pinを先に検査し、config/CLI/配布の値を共通planへ解決する（検証済み distribution も返す）。"""
    from dataclasses import asdict, replace

    from vtrino_engine.config import VtrinoSettings, _load_file, _normalize_p2pr_keys, load_settings
    from vtrino_engine.config.resolved import ResolvedExecutionPlan, distribution_policy
    from vtrino_engine.dist.drafter_manifest import normalize_drafter_item
    from vtrino_engine.dist.preflight import preflight
    from vtrino_engine.routed.dynamic_types import fast_mode_overrides
    from vtrino_engine.speculative import SpeculativeConfig

    verified = preflight(root, manifest_sha256=manifest_sha256)
    manifest = verified.manifest
    values = {} if settings_path is None else _load_file(settings_path)
    raw_overrides = {k: v for k, v in (overrides or {}).items() if v is not None}
    if raw_overrides:
        try:
            values.update(_normalize_p2pr_keys(raw_overrides))
        except ValueError as exc:
            raise BlockError(f"invalid config: {exc}") from exc
    if fast_mode:
        # Apply speed-priority defaults only for fields not explicitly overridden by config/CLI.
        # If the caller explicitly set p2t_threshold without p2t_layer_thresholds, keep layer table unset.
        explicit_uniform = "p2t_threshold" in values and "p2t_layer_thresholds" not in values
        for key, val in fast_mode_overrides().items():
            if key == "p2t_layer_thresholds" and explicit_uniform:
                continue
            values.setdefault(key, val)
    values.update(backend="mlx" if backend == "mlx" else "torch", device=device if backend == "torch" else ("cpu" if backend == "reference" else None))
    if backend == "mlx":
        values.setdefault("pool_resident_all", True)
    settings = load_settings(None, values)
    if backend == "mlx" and not settings.pool_resident_all:
        raise BlockError("BLOCK MLX serve partial residency is not wired; specify pool_resident_all=True explicitly")
    policy = distribution_policy(manifest, allow_legacy=settings.allow_legacy_policy)
    explicit = settings.model_fields_set
    fields = {"p2t_threshold": policy.threshold, "p2t_layer_thresholds": policy.layer_thresholds,
              "p2t_token_cap": policy.token_cap, "p2t_layer_cap": policy.layer_cap,
              "p2t_prefill_cap": policy.prefill_cap, "p2t_selection": policy.selection, "p2t_budget_slots": manifest["budget"]}
    # 明示で p2t_threshold だけを配布値から変えた時、未指定の p2t_layer_thresholds を配布の層別表で埋めると閾値変更が無効化されるため None に保つ
    if "p2t_threshold" in explicit and "p2t_layer_thresholds" not in explicit and settings.p2t_threshold != policy.threshold:
        fields["p2t_layer_thresholds"] = None
    defaults = {k: v for k, v in fields.items() if k not in explicit}
    # Preserve `model_fields_set` so unspecified fields (e.g. `kv_placement`, `os_reserve_bytes`, `p2t_gpu_slots`)
    # stay eligible for auto_kv_placement / effective_os_reserve / resolve_placement.
    settings = VtrinoSettings.model_validate({**settings.model_dump(include=set(explicit)), **defaults})
    if settings.p2t_budget_slots != manifest["budget"]:
        raise BlockError("BLOCK config policy/budget differs from the distribution")
    if settings.dynamic_policy != policy:
        # E-H18 の実験（既定 off）または opt-in の --fast: 明示した時だけ、配布と違う policy を許す。明示なしは従来どおり BLOCK
        if not (policy_experiment or fast_mode):
            raise BlockError("BLOCK config policy/budget differs from the distribution")
        if fast_mode and not policy_experiment:
            print(
                f"WARNING: --fast mode enabled (fast P2PR thresholds 0.025-0.055, layer_cap={settings.dynamic_policy.layer_cap}, "
                f"token_cap={settings.dynamic_policy.token_cap}) -- trades output quality for higher tok/s; "
                "benchmark quality is unverified.",
                file=sys.stderr,
            )
        else:
            print(f"vtrino serve: EXPERIMENT routing policy {asdict(settings.dynamic_policy)} differs from the distribution "
                  f"{asdict(policy)} (--p2pr-policy-experiment; quality is only qualified for the distribution policy)", file=sys.stderr)
    elif policy_experiment:
        raise BlockError("BLOCK --p2pr-policy-experiment needs a policy that differs from the distribution")
    if not speculative_explicit and "speculative_block" in explicit:
        block = settings.speculative_block
    elif speculative == "auto":
        if "drafter" not in manifest:
            raise BlockError("BLOCK distribution has no DFlash2 drafter; use --speculative off explicitly")
        block = normalize_drafter_item(manifest["drafter"])["block"]
    elif speculative is None:
        block = 0
    else:
        block = speculative.block
    if block not in (0, 1):
        SpeculativeConfig(block=block)  # B2 metadata is not runtime qualification
    settings = VtrinoSettings.model_validate(
        {**settings.model_dump(include=set(settings.model_fields_set)), "speculative_block": 0 if block == 1 else block}
    )
    plan = ResolvedExecutionPlan.from_settings(settings)
    d1 = manifest.get("materials", {}).get("decode_router", {})
    pin = manifest["files"].get("prouter/D1/model.safetensors", {})
    plan = replace(plan, d1_identity=tuple(sorted({"repo_id": d1.get("repo_id", "toy/D1"),
                                                  "revision": d1.get("revision", "toy"), "sha256": pin.get("sha256", "")}.items())))
    config = EngineConfig.from_execution_plan(plan, allow_legacy_policy=settings.allow_legacy_policy,
                                               history_pool=history_pool, p2t_mode=p2t_mode,
                                               policy_experiment=settings.dynamic_policy != policy)
    return settings, config, verified


def resolve_distribution_config(root: Path, *, manifest_sha256: str, backend: str, device: str | None,
                                speculative: Any, settings_path: Path | None = None,
                                overrides: dict[str, Any] | None = None, history_pool: str = "c",
                                p2t_mode: str = "dynamic", speculative_explicit: bool = True,
                                policy_experiment: bool = False, fast_mode: bool = False) -> tuple[Any, EngineConfig]:
    """配布pinを先に検査し、config/CLI/配布の値を共通planへ解決する。"""
    settings, config, _verified = _resolve_distribution_config_with_verified(
        root, manifest_sha256=manifest_sha256, backend=backend, device=device, speculative=speculative,
        settings_path=settings_path, overrides=overrides, history_pool=history_pool, p2t_mode=p2t_mode,
        speculative_explicit=speculative_explicit, policy_experiment=policy_experiment, fast_mode=fast_mode,
    )
    return settings, config


def run_distribution_server(*, root: str, manifest_sha256: str, host: str, port: int, max_queue: int,
                            request_timeout: float | None = None, history_pool: str = "c", expert_cache_bytes: int = 2**30,
                            backend: str = "reference", device: str | None = None, p2t_mode: str = "dynamic",
                            speculative: Any = None, gpu_slots: int | None = None,
                            settings_path: Path | None = None, settings_overrides: dict[str, Any] | None = None,
                            speculative_explicit: bool = True, qsa_prefill_batched: bool = False,
                            malloc_policy: str = "default", policy_experiment: bool = False, fast_mode: bool = False,
                            non_routed_nvfp4: bool = False,
                            expert_prefetch: bool = False,
                            mlx_dynamic_block: int = 1, mlx_fp8_kernel: bool = True,
                            mlx_gdn_kernel: bool = True, mlx_routed_kernel: bool = True,
                            spec_state_capture: bool = False,
                            qsa_triton_attention: bool = False, routed_prefill_bf16: bool = False,
                            prefill_observe_gpu: bool = False,
                            gpu_tier_adaptive: bool = False, ram_handshake: bool = False,
                            ram_handshake_loads: bool = False, direct_uva: bool | None = None,
                            drafter_shared_head: bool = False,
                            verify_graph: bool | None = False,
                            gpu_tier_policy: str = "lfu", gpu_tier_swaps: int | None = None, pcie_share: float = 0.0,
                            gpu_standin: int | str | tuple[int, ...] = 0,
                            routed_int8: bool = False,
                            prefetch_rule: bool = False, prefetch_top_k: int = 10, prefetch_max_rows: int = 0,
                            prefetch_scale: float = 1.0,
                            show_banner: bool = False, quiet_startup: bool = False,
                            backend_label: str = "",
                            ignore_hardware_check: bool = False, emit_hardware_warnings: bool = True,
                            on_ready: Callable[[int], int] | None = None) -> int:
    """配布物を読み、serve_forever を回す。backend=reference は CPU 参照、backend=torch は指定 device（既定なし）。

    speculative は既定の auto（配布の drafter で解決。drafter が無い配布は理由付き BLOCK）・None（`--speculative off`）・明示の block。
    gpu_slots（E-H10）は backend=torch の 2 段 cache の GPU 段の容量（None は従来の全 slot を device）。
    読込の失敗（pin・template・寸法・device・drafter の BLOCK）は起動しない。
    """
    from vtrino_engine.errors import BlockError

    def _info(msg: str) -> None:
        if not quiet_startup:
            print(msg, file=sys.stderr)

    if malloc_policy not in ("default", "fixed-trim"):
        print(f"BLOCK unknown malloc policy: {malloc_policy}", file=sys.stderr)
        return 2
    if port > 0:
        from vtrino_engine.launch import check_port_available

        try:
            check_port_available(host, port, command_name="vtrino serve")
        except BlockError as exc:
            print(f"{exc}", file=sys.stderr)
            return 2
    if malloc_policy == "fixed-trim":
        from vtrino_engine import runtime_malloc

        # E-H16a: 読込み前に固定する（読込み中の解放で閾値が動的に上がる前に）
        _info(f"vtrino serve: malloc fixed-trim {json.dumps(runtime_malloc.configure())}")
    try:
        settings, engine_config, verified = _resolve_distribution_config_with_verified(
            Path(root), manifest_sha256=manifest_sha256,
            backend=backend, device=device, speculative=speculative,
            settings_path=settings_path, overrides=settings_overrides,
            history_pool=history_pool, p2t_mode=p2t_mode,
            speculative_explicit=speculative_explicit,
            policy_experiment=policy_experiment,
            fast_mode=fast_mode,
        )
        if spec_state_capture:
            if backend not in ("torch", "mlx"):
                raise BlockError("BLOCK --spec-state-capture needs backend=torch or backend=mlx")
            engine_config = dataclasses.replace(engine_config, spec_state_capture=True)
            _info("vtrino serve: spec_state_capture=on (no re-forward after a partial accept; values may change "
                  "by rounding)")
        if drafter_shared_head:
            engine_config = dataclasses.replace(engine_config, drafter_shared_head=True)
            _info("vtrino serve: drafter_shared_head=on (drafter shares target lm_head linear, no BF16 copy; "
                  "drafts may change, greedy outputs do not)")
        if expert_prefetch:
            engine_config = dataclasses.replace(engine_config, expert_prefetch=True)
            _info("vtrino serve: expert_prefetch=on (read next-layer experts ahead; values unchanged)")
        if non_routed_nvfp4:
            engine_config = dataclasses.replace(engine_config, non_routed_nvfp4=True)
            print(
                "WARNING: --non-routed-nvfp4 enabled (4-bit NVFP4 dense layers; lm_head stays FP8) -- "
                "may reduce output quality vs default FP8; benchmark quality is unverified.",
                file=sys.stderr,
            )
        if gpu_slots is None and "p2t_gpu_slots" in settings.model_fields_set and settings.p2t_gpu_slots > 0:
            gpu_slots = settings.p2t_gpu_slots
        chosen: Any = None
        if not (0.0 <= pcie_share <= 1.0):
            raise BlockError(f"BLOCK --pcie-share must be within [0, 1] (got {pcie_share})")
        if pcie_share > 0.0 and backend != "torch":
            raise BlockError("BLOCK --pcie-share is only for backend=torch")
        from vtrino_engine.config.placement import AUTO_STANDIN_EXACT_SLOTS, default_gpu_standin, is_auto_gpu_standin
        from vtrino_engine.routed.dynamic_types import parse_gpu_standin

        standin_auto = is_auto_gpu_standin(gpu_standin)
        standin_rank, standin_layers = (0, None) if standin_auto else parse_gpu_standin(gpu_standin)
        if (standin_rank > 0 or standin_layers is not None) and backend != "torch":
            raise BlockError("BLOCK --gpu-standin is only for backend=torch")
        if routed_int8 and backend != "torch":
            raise BlockError("BLOCK --routed-int8 is only for backend=torch")
        if prefill_observe_gpu and backend != "torch":
            raise BlockError("BLOCK --prefill-observe-gpu is only for backend=torch")
        if gpu_tier_policy not in ("lfu", "lru"):
            raise BlockError(f"BLOCK --gpu-tier-policy must be 'lfu' or 'lru' (got {gpu_tier_policy!r})")
        if gpu_tier_swaps is not None and (not gpu_tier_adaptive or gpu_tier_swaps < 1):
            raise BlockError("BLOCK --gpu-tier-swaps requires --gpu-tier-adaptive and must be ≥ 1")
        if not (1 <= prefetch_top_k <= 10):
            raise BlockError(f"BLOCK --prefetch-top-k must be within [1, 10] (got {prefetch_top_k})")
        if prefetch_max_rows < 0:
            raise BlockError(f"BLOCK --prefetch-max-rows must be >= 0 (got {prefetch_max_rows})")
        if prefetch_scale <= 0.0:
            raise BlockError(f"BLOCK --prefetch-scale must be > 0 (got {prefetch_scale})")
        if (prefetch_rule or prefetch_max_rows > 0) and not (expert_prefetch and ram_handshake_loads and backend == "torch"):
            raise BlockError("BLOCK --prefetch-rule/--prefetch-max-rows need backend=torch, --expert-prefetch and --ram-handshake-loads")
        if gpu_slots is not None and backend != "torch":
            raise BlockError("BLOCK gpu_slots (two-tier cache) is only for backend=torch")
        if backend == "torch":
            from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend

            if device is None:
                raise BlockError("BLOCK backend=torch requires device")
            # 配置の GPU 段は明示で渡す（TorchDeviceBackend の既定 None に任せない。E-H15-3 段 2・案 1）。
            # 明示の gpu_slots（引数・設定）は式より優先し、無ければ CUDA の式の値、CPU の torch は 0 にしない（従来の全 slot）。
            settings = _auto_torch_kv(
                root=Path(root), settings=settings, device=device,
                drafter_shared_head=drafter_shared_head, qsa_triton_attention=qsa_triton_attention,
                non_routed_nvfp4=non_routed_nvfp4, quiet=quiet_startup,
            )
            if settings.prefill_chunk_tokens != engine_config.prefill_chunk_tokens:
                new_exec = (
                    dataclasses.replace(engine_config.execution_plan, prefill_chunk_tokens=settings.prefill_chunk_tokens)
                    if engine_config.execution_plan is not None
                    else None
                )
                engine_config = dataclasses.replace(
                    engine_config,
                    prefill_chunk_tokens=settings.prefill_chunk_tokens,
                    execution_plan=new_exec,
                )
            placement = _torch_placement(root=Path(root), settings=settings, device=device,
                                         drafter_shared_head=drafter_shared_head,
                                         qsa_triton_attention=qsa_triton_attention,
                                         non_routed_nvfp4=non_routed_nvfp4)
            explicit_slots = gpu_slots is not None
            if gpu_slots is None and placement is not None:
                gpu_slots = placement.gpu_slots
            if standin_auto:
                resolved_standin = default_gpu_standin(gpu_slots) if str(device).startswith("cuda") else "0"
                standin_rank, standin_layers = parse_gpu_standin(resolved_standin)
                gpu_standin = resolved_standin
                if resolved_standin == "0" and str(device).startswith("cuda") and (gpu_slots or 0) >= AUTO_STANDIN_EXACT_SLOTS:
                    _info(
                        f"vtrino serve: gpu_standin=0 (auto: exact routing for gpu_slots={gpu_slots} >= {AUTO_STANDIN_EXACT_SLOTS})"
                    )
            if placement is not None:
                # 明示の gpu_slots は式より優先する。表示にも実際に使う値と出所を出す（E-H15-4 §5-4: 式の値だけが出ていた）
                doc = {**placement.document(), "applied_gpu_slots": gpu_slots,
                       "applied_source": "explicit" if explicit_slots else "formula"}
                _info(f"vtrino serve: placement {doc}")
            if str(device).startswith("cuda"):
                try:
                    cuda_plan = cuda_capacity_gate(
                        Path(root), manifest_sha256=manifest_sha256,
                        settings=settings, execution=engine_config.execution_plan,
                        device=device, gpu_slots=gpu_slots,
                        non_routed_nvfp4=non_routed_nvfp4,
                    )
                except BlockError as exc:
                    if not ignore_hardware_check:
                        raise BlockError(f"{exc}\n  Pass --ignore-hardware-check to override this capacity check at your own risk.") from exc
                    print(f"WARNING: --ignore-hardware-check bypassed CUDA capacity block:\n{exc}", file=sys.stderr)
                else:
                    _info(
                        f"vtrino serve: CUDA capacity OK ({cuda_plan.hardware.device_name}, "
                        f"VRAM {cuda_plan.hardware.gpu_total_bytes / 2**30:.1f} GiB, "
                        f"RAM {cuda_plan.hardware.host_ram_bytes / 2**30:.1f} GiB)"
                    )
                    if emit_hardware_warnings:
                        _emit_hardware_warnings(cuda_plan)
            kv_host = settings.kv_placement == "ram_pinned"
            tier_cfg = (GPU_TIER_ADAPTIVE[0], gpu_tier_swaps if gpu_tier_swaps is not None else GPU_TIER_ADAPTIVE[1],
                        GPU_TIER_ADAPTIVE[2]) if gpu_tier_adaptive else None
            chosen = TorchDeviceBackend(device, gpu_slots=gpu_slots, qsa_prefill_batched=qsa_prefill_batched, kv_host=kv_host,
                                        qsa_triton_attention=qsa_triton_attention, routed_prefill_bf16=routed_prefill_bf16,
                                        tier_adaptive=tier_cfg,
                                        ram_handshake=ram_handshake, ram_handshake_loads=ram_handshake_loads)
            if gpu_tier_adaptive:
                chosen.tier_policy = gpu_tier_policy
            if prefetch_rule or prefetch_max_rows > 0:
                chosen.prefetch_rule = bool(prefetch_rule)
                chosen.prefetch_top_k = int(prefetch_top_k)
                chosen.prefetch_max_rows = int(prefetch_max_rows)
                chosen.prefetch_scale = float(prefetch_scale)
                _info(f"vtrino serve: prefetch_narrowing rule={prefetch_rule} top_k={prefetch_top_k} "
                      f"max_rows={prefetch_max_rows} scale={prefetch_scale:g} (values unchanged)")
            if pcie_share > 0.0:
                if not (ram_handshake and ram_handshake_loads and str(device).startswith("cuda")):
                    raise BlockError("BLOCK --pcie-share needs CUDA and --ram-handshake --ram-handshake-loads")
                chosen.pcie_share = float(pcie_share)
                _info(f"vtrino serve: pcie_share={pcie_share:g} (experimental: compute that share of RAM-tier experts on the "
                      "GPU via UVA from pinned host buffers; values change by rounding)")
            if standin_rank > 0 or standin_layers is not None:
                if not str(device).startswith("cuda"):
                    raise BlockError("BLOCK --gpu-standin needs CUDA")
                chosen.gpu_standin_rank = standin_rank
                chosen.gpu_standin_layers = standin_layers
                if standin_layers is not None:
                    avg_k = sum(standin_layers) / len(standin_layers)
                    print(
                        f"WARNING: --gpu-standin {gpu_standin} active (avg_K={avg_k:.2f}, per-layer GPU-resident expert "
                        "stand-in) -- slight quality tradeoff for higher tok/s on 8-16 GB GPUs "
                        "(pass --gpu-standin 0 for exact routing).",
                        file=sys.stderr,
                    )
                else:
                    print(
                        f"WARNING: --gpu-standin {standin_rank} active (keeps top-{standin_rank} ranks exact and "
                        "substitutes lower-rank VRAM misses with GPU-resident experts) -- slight quality tradeoff "
                        "for higher tok/s (pass --gpu-standin 0 for exact routing).",
                        file=sys.stderr,
                    )
            if routed_int8:
                if not str(device).startswith("cuda"):
                    raise BlockError("BLOCK --routed-int8 needs CUDA")
                chosen.routed_int8 = True
                _info("vtrino serve: routed_int8=on (q8_16 int8 activation x 2*E2M1 int8 integer dot products for "
                      "GPU routed MoE; values change by rounding)")
            verify_graph_effective = verify_graph
            if verify_graph_effective is None:
                # CUDA 既定 (auto): 前提（ram_handshake・ram_handshake_loads・spec_state_capture）が揃う構成で有効化（KV は gpu / ram_pinned 両対応）
                verify_graph_effective = bool(ram_handshake and ram_handshake_loads and spec_state_capture
                                              and str(device).startswith("cuda"))
            if verify_graph_effective:
                # E-H23: 明示指定時に前提が揃わない時は起動しない（検証ごとに黙って層ごとの経路へ戻さない）
                if not (ram_handshake and ram_handshake_loads and spec_state_capture and str(device).startswith("cuda")):
                    raise BlockError("BLOCK --verify-graph needs CUDA, --ram-handshake --ram-handshake-loads and --spec-state-capture")
                chosen.verify_graph = True
                chosen.drafter_graph = True
                _info("vtrino serve: verify_graph=on (whole verify forward captured as one CUDA graph; QSA score/attention "
                      "in static form, values change by rounding)")
            if ram_handshake:
                _info("vtrino serve: ram_handshake=on (RAM-tier experts via a C worker and pinned tables; values unchanged)")
            if ram_handshake_loads:
                _info("vtrino serve: ram_handshake_loads=on (worker also reads missing experts, no per-layer host sync in routing; "
                      "values unchanged)")
                if routed_int8 and str(device).startswith("cuda") and ((gpu_slots or 0) >= 3000 or direct_uva is True):
                    chosen.hs_gpu_loads = True
                    chosen.direct_uva = direct_uva
                    _info("vtrino serve: hs_gpu_loads=on (dynamic loads & RAM-tier experts staged via pinned UVA and computed on GPU "
                          "dp4a; zero CPU MoE compute)")
                elif direct_uva is True:
                    raise BlockError("BLOCK --direct-uva needs CUDA, --ram-handshake-loads and --routed-int8")
            elif direct_uva is True:
                raise BlockError("BLOCK --direct-uva needs --ram-handshake-loads")
            if gpu_tier_adaptive:
                _info(f"vtrino serve: gpu_tier_adaptive=on {tier_cfg} policy={gpu_tier_policy} (experimental: swap "
                      "GPU-tier experts by use within a turn; values may change by rounding)")
            if routed_prefill_bf16:
                _info("vtrino serve: routed_prefill_bf16=on (prefill routed MoE on BF16 tensor cores; values may "
                      "change by rounding)")
            if prefill_observe_gpu:
                chosen.prefill_observe_gpu = True
                _info("vtrino serve: prefill_observe_gpu=on (prefill P2PR observations aggregated to [1, E] FP64 on "
                      "device; 192KB D2H per chunk)")
            if qsa_triton_attention:
                _info("vtrino serve: qsa_triton_attention=on (prefill QSA attention in one Triton sparse kernel; "
                      "values may change by rounding)")
            if kv_host:
                _info("vtrino serve: kv_placement=ram_pinned (QSA KV in host RAM, selected rows sent to the GPU per layer)")
            if qsa_prefill_batched:
                _info("vtrino serve: qsa_prefill_batched=on (prefill QSA is batched; not bit-identical to the row-wise path)")
        elif backend == "mlx":
            import mlx.core as mx

            mx.set_cache_limit(256 * 2**20)
            chosen = _mlx_backend(dynamic_block=mlx_dynamic_block, fp8_kernel=mlx_fp8_kernel,
                                  gdn_kernel=mlx_gdn_kernel, routed_kernel=mlx_routed_kernel, quiet=quiet_startup)
            wired_b = int(getattr(chosen, "wired_limit_bytes", 0))
            if wired_b > 0:
                _info(f"vtrino serve: Metal wired_limit={wired_b / 2**30:.2f} GiB (prevents macOS weight compression/swap)")
            try:
                plan = mlx_capacity_gate(Path(root), manifest_sha256=manifest_sha256,
                                         settings=settings, execution=engine_config.execution_plan,
                                         non_routed_nvfp4=non_routed_nvfp4)
            except BlockError as exc:
                if not ignore_hardware_check:
                    if "BLOCK insufficient memory" in str(exc):
                        raise BlockError(f"{exc}\n  Pass --ignore-hardware-check to override this capacity check at your own risk.") from exc
                    raise
                print(f"WARNING: --ignore-hardware-check bypassed MLX capacity block:\n{exc}", file=sys.stderr)
            else:
                _info(f"vtrino serve: MLX capacity OK (pool {plan.resident_pool_slots} experts all resident, {plan.hardware.device_name})")
                if emit_hardware_warnings:
                    _emit_hardware_warnings(plan)
        engine = Engine.from_distribution(Path(root), manifest_sha256=manifest_sha256,
                                          config=engine_config,
                                          expert_cache_bytes=expert_cache_bytes, backend=chosen,
                                          verified=verified)
        if backend == "mlx":
            import mlx.core as mx

            mx.clear_cache()
    except (BlockError, OSError, ValueError) as exc:
        print(f"{exc}", file=sys.stderr)
        return 2
    label = {"reference": "CPU reference backend (slow; numerical reference for verification)", "mlx": "MLX backend (Metal; correctness version)"}.get(
        backend, f"torch backend (device={device})")
    _info(f"vtrino serve: {label}: loaded the distribution.")
    _info(f"vtrino serve: {routing_log_line(engine.routing_receipt)}")  # E-H12d: 選ばれた routing の経路
    import gc

    from vtrino_engine import runtime_malloc
    from vtrino_engine.diag.memory import memory_report

    # 起動時の重み読込み・検証で生じた一時ヒープ（glibc arena 空き約 4 GiB/プロセス）を OS へ返却し、PLE ページキャッシュ枠を確保する
    gc.collect()
    trim_info = runtime_malloc.trim()
    if trim_info.get("applied"):
        _info(f"vtrino serve: startup malloc_trim {json.dumps(trim_info)}")
    # E-H16a: 読込み後・request 前の host の memory（census なし。内訳は GET /v1/vtrino/memory）
    _info(f"vtrino serve: memory {json.dumps(memory_report(engine, census=False), ensure_ascii=False)}")
    server = make_server(engine, ServerConfig(host=host, port=port, max_queue=max_queue, request_timeout=request_timeout,
                                              trim_after_request=malloc_policy == "fixed-trim", exit_on_engine_failure=True))
    actual_port = int(server.server_address[1])
    if on_ready is None:
        print(f"listening on http://{host}:{actual_port}", file=sys.stderr)
        if show_banner:
            from vtrino_engine.launch import format_ready_banner

            banner_label = backend_label or label
            if fast_mode and "fast" not in banner_label.lower():
                banner_label = f"{banner_label} · fast"
            if non_routed_nvfp4 and "nvfp4" not in banner_label.lower():
                banner_label = f"{banner_label} · nvfp4"
            print(format_ready_banner(host=host, port=actual_port, backend_label=banner_label), file=sys.stderr)
    rc = _run_http_server(server, on_ready=on_ready)
    app = getattr(server, "vtrino_app", None)  # make_server の戻り値（検査の代役の server には無い）
    broken = None if app is None else app.scheduler.broken
    if broken is not None:
        # A30: engine が止まったら process も非 0 で終える（HTTP だけ 200 で生き残らない。監視・supervisor が気づける）
        print(f"BLOCK vtrino serve: engine failure, the server stopped: {broken}", file=sys.stderr)
        return 3
    return rc
