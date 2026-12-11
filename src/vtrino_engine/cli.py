"""専用engineのCLI。`check`（理論容量の検査）と `serve`（OpenAI 互換 API・検査用の toy 合成モデル）。

`serve --root` は配布物を CPU 参照 backend で読む（manifest の外部 SHA pin が必須）。`--toy` は検査用の
合成モデルで起動する明示の指定である。両方・どちらも無い指定は拒否する（黙って片方へ切り替えない）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


def main(argv: list[str] | None = None) -> int:
    """サブコマンドを振り分ける。未対応は非 0 で終わり、成功を装わない。"""
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] == "check":
        from vtrino_engine.check import main as check_main
        return check_main(arguments[1:])
    if arguments and arguments[0] == "serve":
        return _serve(arguments[1:])
    if arguments and arguments[0] == "top":
        from vtrino_engine.server.stats import main as top_main
        return top_main(arguments[1:])
    if arguments and arguments[0] == "connect":
        from vtrino_engine.connect import main as connect_main
        return connect_main(arguments[1:])
    parser = argparse.ArgumentParser(prog="vtrino", description="Vtrino-V1-Flash-only engine (in development)")
    parser.add_argument("command", choices=["check", "serve", "connect", "top"],
                        help="check: verify config and theoretical capacity / serve: OpenAI- and Anthropic-compatible API / "
                             "connect: check the running server and print connection settings / top: watch speed, cache, memory and requests")
    parser.parse_args(arguments)
    return 0


def _serve(arguments: list[str]) -> int:
    """serve の引数を検査して起動する（--root は配布物、--toy は検査用の合成モデル）。"""
    parser = argparse.ArgumentParser(prog="vtrino serve", description="Start the OpenAI-compatible API (loopback by default)")
    parser.add_argument("--config", type=Path, default=None, help="execution settings JSON/YAML; explicit CLI values take precedence")
    parser.add_argument("--allow-legacy-policy", action="store_true", default=None,
                        help="explicit compatibility mode for an old distribution policy (no silent fallback)")
    parser.add_argument("--p2t-threshold", type=float, default=None)
    parser.add_argument("--p2t-layer-thresholds", type=str, default=None,
                        help="E-H34: per-layer P2T load thresholds ('14' for 14 loads/tok preset, 'off', or 48 comma-separated floats)")
    parser.add_argument("--p2t-token-cap", type=int, default=None)
    parser.add_argument("--p2t-layer-cap", type=int, default=None)
    parser.add_argument("--p2t-prefill-cap", type=int, default=None)
    parser.add_argument("--p2t-selection", choices=["refill", "drop"], default=None)
    parser.add_argument("--p2t-policy-experiment", action="store_true",
                        help="experimental (E-H18): allow --p2t-* policy values that differ from the distribution's routing_policy "
                             "(for speed/load comparison; quality is only qualified for the distribution policy)")
    parser.add_argument("--p2t-budget-slots", type=int, default=None)
    parser.add_argument("--max-total-tokens", type=int, default=None)
    parser.add_argument("--max-output-tokens", type=int, default=None)
    parser.add_argument("--prefill-chunk-tokens", type=int, default=None)
    parser.add_argument("--root", help="distribution root (vtrino-engine distribution; an external pin via --manifest-sha256 is required)")
    parser.add_argument("--manifest-sha256", help="SHA-256 of the distribution vtrino-manifest.json (external pin; does not start on mismatch)")
    parser.add_argument("--expert-cache-bytes", type=int, default=2**30, help="CPU cache limit for routed experts (bytes)")
    parser.add_argument("--backend", choices=["reference", "torch", "mlx"], help="compute backend (reference: CPU reference; torch: generic torch on a device; mlx: MLX on Apple Metal)")
    parser.add_argument("--device", help="compute device for backend=torch (cpu or cuda:N); cannot be specified for other backends")
    parser.add_argument("--toy", action="store_true", help="start with a synthetic check model (48 layers, 512 experts, reduced width)")
    parser.add_argument("--host", default="127.0.0.1", help="listen host (default: loopback)")
    parser.add_argument("--port", type=int, default=18085, help="listen port")
    parser.add_argument("--allow-remote", action="store_true", help="explicitly allow binding to non-loopback addresses")
    parser.add_argument("--max-queue", type=int, default=4, help="queue limit (429 when exceeded)")
    parser.add_argument("--request-timeout", type=float, default=600.0, help="time limit per request (seconds)")
    parser.add_argument("--p2t-mode", choices=["dynamic", "fixed"], default="dynamic",
                        help="P2T selection mode (default: dynamic; fixed: comparison mode)")
    parser.add_argument("--history-pool", choices=["a", "b", "c"], default="c",
                        help="prefill pool for conversations without KV (a: reproduce own conversation; b: one pool for all; c: P pool per turn; default c)")
    parser.add_argument("--speculative", default=None, choices=["auto", "off", "1", "4", "8"],
                        help="speculative decoding (DFlash2). auto (default): the distribution's drafter block; "
                             "off/1: no speculation (comparison); 4 or 8: explicit block (must match the drafter)")
    parser.add_argument("--gpu-slots", type=int, default=None,
                        help="two-tier expert cache for backend=torch on CUDA: number of GPU-tier experts kept in VRAM "
                             "(e.g. 1040 for the 12GB target); the rest of the dynamic cache is the RAM tier computed on the CPU. "
                             "Default: every cache slot on the device")
    parser.add_argument("--malloc", choices=["default", "fixed-trim"], default="default",
                        help="glibc malloc policy (E-H16a): fixed-trim fixes the mmap threshold at start and calls malloc_trim(0) after "
                             "each request so that freed expert buffers return to the OS (default: leave glibc as is)")
    parser.add_argument("--qsa-prefill-batched", action="store_true",
                        help="experimental (E-H17, default off): compute the QSA indexer and attention of prefill forwards "
                             "(9 rows or more) in batches instead of row by row. Values are not bit-identical to the row-wise path")
    parser.add_argument("--prefill-bf16", action="store_true",
                        help="experimental (E-H19, default off, CUDA): run the fused routed MoE and the dense FP8 linear for prefill (9 or "
                             "more rows) on BF16 tensor cores with larger tiles. Values may change by rounding")
    parser.add_argument("--prefill-observe-gpu", action="store_true",
                        help="experimental (B8, default off, backend=torch): aggregate prefill P2T observations into [1, E] FP64 on device "
                             "(cuts 330MB D2H per chunk to 192KB). Summation order may differ slightly in FP64")
    parser.add_argument("--prefill-fast", action="store_true",
                        help="experimental (B8 preset, default off, CUDA): enable --qsa-prefill-batched, --qsa-triton-attention, "
                             "--prefill-bf16 and --prefill-observe-gpu together")
    parser.add_argument("--ram-handshake", action="store_true",
                        help="experimental (E-H21, default off, CUDA two-tier cache): compute RAM-tier experts of verify blocks in a C "
                             "worker that exchanges pinned tables with the GPU (values unchanged)")
    parser.add_argument("--drafter-shared-head", action="store_true",
                        help="experimental (E-H21, default off): the drafter uses the target lm_head linear instead of its own BF16 "
                             "copy (frees about 1.27GB of VRAM). Drafts may change; greedy outputs are decided by the target")
    parser.add_argument("--ram-handshake-loads", action="store_true",
                        help="experimental (E-H21 stage 2, default off, needs --ram-handshake): the worker also reads missing experts "
                             "so the routing has no per-layer host sync (values unchanged; deterministic on the RTX 3060)")
    parser.add_argument("--verify-graph", action="store_true",
                        help="experimental (E-H23, default off, CUDA; needs --ram-handshake-loads, --spec-state-capture and KV in RAM): "
                             "run the whole verify forward (48 layers, final norm, lm_head) as one CUDA graph. QSA score/attention "
                             "use a static form, so values change by rounding (judge by quality)")
    parser.add_argument("--gpu-tier-adaptive", action="store_true",
                        help="experimental (E-H20, default off, backend=torch two-tier cache): swap GPU-tier experts by recent use "
                             "within a turn (after each verify block). Values may change by rounding (RAM vs GPU kernels)")
    parser.add_argument("--gpu-tier-policy", choices=("lfu", "lru"), default="lfu",
                        help="experimental (E-H22c/E-H24 A, default lfu): eviction policy for --gpu-tier-adaptive")
    parser.add_argument("--gpu-tier-swaps", type=int, default=None,
                        help="experimental (E-H24 A, default 32): maximum GPU-tier expert swaps per adaptive step (requires --gpu-tier-adaptive)")
    parser.add_argument("--pcie-share", type=float, default=0.0,
                        help="experimental (E-H24 C, default 0.0, CUDA; needs --ram-handshake --ram-handshake-loads): fraction [0, 1] of "
                             "RAM-tier experts computed on the GPU via UVA from pinned host buffers. Values change by rounding")
    parser.add_argument("--gpu-standin", type=str, default="0",
                        help="experimental (E-H32/E-H37, default 0=off, CUDA two-tier): Strata-HotRod GPU stand-in rank K in [0, 9], "
                             "per-layer preset ('hiq', 'balanced', 'fast'), or 48 comma-separated ints in [0, 9]")
    parser.add_argument("--routed-int8", action="store_true",
                        help="experimental (B3, default off, CUDA): compute GPU-tier routed MoE with q8_16 int8 activation x 2*E2M1 int8 "
                             "integer dot products instead of elementwise BF16 dequant. Values change by rounding (judge by KL)")
    parser.add_argument("--qsa-triton-attention", action="store_true",
                        help="experimental (E-H19, default off, CUDA): compute the prefill QSA attention (9 or more rows) with one "
                             "Triton sparse-gather kernel instead of a per-row loop. Values may change by rounding")
    parser.add_argument("--spec-state-capture", action="store_true",
                        help="experimental (E-H21, default off, backend=torch): after a partial accept, switch to the per-position "
                             "state captured in the verify forward instead of re-running the accepted tokens. Values may change by "
                             "rounding (accepted positions use the verify forward's rows)")
    parser.add_argument("--expert-prefetch", action="store_true",
                        help="experimental (E-H18 D2, default off): predict the next layer's experts with its router on the current layer's "
                             "input and read them from the file ahead of time. Values are unchanged (prefetched bytes are used only when the "
                             "cache really reads the same expert)")
    parser.add_argument("--prefetch-rule", action="store_true",
                        help="B6 (default off, needs --expert-prefetch --ram-handshake-loads): narrow worker prefetch to the load rule "
                             "(non-resident, prob >= threshold * scale, per-row cap). Values unchanged")
    parser.add_argument("--prefetch-top-k", type=int, default=10,
                        help="B6 (default 10, range 1..10, needs --prefetch-rule): only prefetch within the top-K predicted ranks (e.g. 2 "
                             "for ranks 0..1). Values unchanged")
    parser.add_argument("--prefetch-max-rows", type=int, default=0,
                        help="B6 (default 0=all rows, needs --expert-prefetch --ram-handshake-loads): only prefetch for the first N rows "
                             "of a verify block to avoid wasted reads on rejected draft lanes. Values unchanged")
    parser.add_argument("--prefetch-scale", type=float, default=1.0,
                        help="B6 (default 1.0, >0, needs --prefetch-rule): multiplier on threshold for rule-based prefetch. Values unchanged")
    parser.add_argument("--mlx-dynamic-block", type=int, default=32,
                        help="experimental (E-H18, default 32): slots per block of the MLX dynamic expert store. 1 makes expert loads about "
                             "6x faster on M2, but prefill values may differ from 32 (MLX picks a different kernel). Only with --backend mlx")
    parser.add_argument("--mlx-fp8-kernel", choices=("on", "off"), default=None,
                        help="E-H18 B (default on): compute 1-8 row dense FP8 linears with a Metal kernel that reads FP8 directly "
                             "(4-12x faster on M2). 0.01-0.12%% of output elements differ by ~1 BF16 ulp from 'off' (summation order). "
                             "Only with --backend mlx")
    parser.add_argument("--mlx-gdn-kernel", choices=("on", "off"), default=None,
                        help="experimental (E-H18 B, default off): run the GDN recurrence of decode/verify blocks (1-15 rows) as one "
                             "Metal kernel. Values are not bit-identical to 'off' (summation order). Only with --backend mlx")
    args = parser.parse_args(arguments)
    speculative = _speculative_option(args.speculative or "auto")
    if args.mlx_dynamic_block != 32 and args.backend != "mlx":
        print("BLOCK --mlx-dynamic-block can only be specified with --backend mlx.", file=sys.stderr)
        return 2
    if args.mlx_gdn_kernel is not None and args.backend != "mlx":
        print("BLOCK --mlx-gdn-kernel can only be specified with --backend mlx.", file=sys.stderr)
        return 2
    if args.mlx_fp8_kernel is not None and args.backend != "mlx":
        print("BLOCK --mlx-fp8-kernel can only be specified with --backend mlx.", file=sys.stderr)
        return 2
    if args.mlx_dynamic_block < 1:
        print("BLOCK --mlx-dynamic-block must be ≥ 1.", file=sys.stderr)
        return 2
    if args.qsa_prefill_batched and args.backend != "torch":
        print("BLOCK --qsa-prefill-batched can only be specified with --backend torch.", file=sys.stderr)
        return 2
    if args.prefill_observe_gpu and args.backend != "torch":
        print("BLOCK --prefill-observe-gpu can only be specified with --backend torch.", file=sys.stderr)
        return 2
    if args.prefill_fast and args.backend != "torch":
        print("BLOCK --prefill-fast can only be specified with --backend torch.", file=sys.stderr)
        return 2
    if args.gpu_slots is not None and args.backend != "torch":
        print("BLOCK --gpu-slots can only be specified with --backend torch.", file=sys.stderr)
        return 2
    if not (0.0 <= args.pcie_share <= 1.0):
        print(f"BLOCK --pcie-share must be within [0, 1] (got {args.pcie_share}).", file=sys.stderr)
        return 2
    if args.pcie_share > 0.0 and args.backend != "torch":
        print("BLOCK --pcie-share can only be specified with --backend torch.", file=sys.stderr)
        return 2
    from vtrino_engine.errors import BlockError
    from vtrino_engine.routed.dynamic_types import parse_gpu_standin

    try:
        standin_rank, standin_layers = parse_gpu_standin(args.gpu_standin)
    except BlockError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if (standin_rank > 0 or standin_layers is not None) and args.backend != "torch":
        print("BLOCK --gpu-standin can only be specified with --backend torch.", file=sys.stderr)
        return 2
    if args.routed_int8 and args.backend != "torch":
        print("BLOCK --routed-int8 can only be specified with --backend torch.", file=sys.stderr)
        return 2
    if args.gpu_tier_swaps is not None and (not args.gpu_tier_adaptive or args.gpu_tier_swaps < 1):
        print("BLOCK --gpu-tier-swaps requires --gpu-tier-adaptive and must be ≥ 1.", file=sys.stderr)
        return 2
    if args.gpu_tier_policy != "lfu" and not args.gpu_tier_adaptive:
        print("BLOCK --gpu-tier-policy requires --gpu-tier-adaptive.", file=sys.stderr)
        return 2
    if args.prefetch_rule and not (args.expert_prefetch and args.ram_handshake_loads):
        print("BLOCK --prefetch-rule requires --expert-prefetch and --ram-handshake-loads.", file=sys.stderr)
        return 2
    if not (1 <= args.prefetch_top_k <= 10):
        print(f"BLOCK --prefetch-top-k must be within [1, 10] (got {args.prefetch_top_k}).", file=sys.stderr)
        return 2
    if args.prefetch_top_k != 10 and not args.prefetch_rule:
        print("BLOCK --prefetch-top-k requires --prefetch-rule.", file=sys.stderr)
        return 2
    if args.prefetch_max_rows < 0:
        print(f"BLOCK --prefetch-max-rows must be >= 0 (got {args.prefetch_max_rows}).", file=sys.stderr)
        return 2
    if args.prefetch_max_rows > 0 and not (args.expert_prefetch and args.ram_handshake_loads):
        print("BLOCK --prefetch-max-rows requires --expert-prefetch and --ram-handshake-loads.", file=sys.stderr)
        return 2
    if args.prefetch_scale <= 0.0:
        print(f"BLOCK --prefetch-scale must be > 0 (got {args.prefetch_scale}).", file=sys.stderr)
        return 2
    if args.prefetch_scale != 1.0 and not args.prefetch_rule:
        print("BLOCK --prefetch-scale requires --prefetch-rule.", file=sys.stderr)
        return 2
    if args.root is not None and args.toy:
        print("BLOCK --root and --toy cannot be specified together (the start mode must not be ambiguous).", file=sys.stderr)
        return 2
    if args.root is None and not args.toy:
        print("BLOCK serve requires --root (distribution) or --toy (synthetic check model).", file=sys.stderr)
        return 2
    if args.root is not None and not args.manifest_sha256:
        print("BLOCK --root requires --manifest-sha256 (external pin of the distribution manifest).", file=sys.stderr)
        return 2
    if args.backend is None:
        print("BLOCK --backend (reference, torch, or mlx) must be specified explicitly (no silent default).", file=sys.stderr)
        return 2
    if args.backend == "torch" and args.device is None:
        print("BLOCK --backend torch requires --device (cpu or cuda:N).", file=sys.stderr)
        return 2
    if args.backend == "mlx" and args.toy:
        print("BLOCK --backend mlx supports only --root (distribution); the --toy synthetic model is built as a CPU reference.", file=sys.stderr)
        return 2
    if args.backend != "torch" and args.device is not None:
        print("BLOCK --device can only be specified with --backend torch.", file=sys.stderr)
        return 2
    if args.toy and args.backend != "reference":
        print("BLOCK --toy supports only --backend reference (the synthetic check model is built as a CPU reference).", file=sys.stderr)
        return 2
    if args.host not in LOOPBACK_HOSTS and not args.allow_remote:
        print(f"BLOCK {args.host} is not loopback. External listening requires explicit --allow-remote.", file=sys.stderr)
        return 2
    if args.root is not None:
        from vtrino_engine.serve import run_distribution_server

        return run_distribution_server(root=args.root, manifest_sha256=args.manifest_sha256, host=args.host, port=args.port,
                                       max_queue=args.max_queue, request_timeout=args.request_timeout,
                                       history_pool=args.history_pool, expert_cache_bytes=args.expert_cache_bytes,
                                       backend=args.backend, device=args.device, p2t_mode=args.p2t_mode,
                                       speculative=speculative, speculative_explicit=args.speculative is not None,
                                       gpu_slots=args.gpu_slots, settings_path=args.config,
                                       qsa_prefill_batched=args.qsa_prefill_batched or args.prefill_fast,
                                       malloc_policy=args.malloc,
                                       expert_prefetch=args.expert_prefetch, mlx_dynamic_block=args.mlx_dynamic_block,
                                       spec_state_capture=args.spec_state_capture,
                                       qsa_triton_attention=args.qsa_triton_attention or args.prefill_fast,
                                       routed_prefill_bf16=args.prefill_bf16 or args.prefill_fast,
                                       prefill_observe_gpu=args.prefill_observe_gpu or args.prefill_fast,
                                       gpu_tier_adaptive=args.gpu_tier_adaptive,
                                       gpu_tier_policy=args.gpu_tier_policy,
                                       gpu_tier_swaps=args.gpu_tier_swaps,
                                       pcie_share=args.pcie_share,
                                       gpu_standin=args.gpu_standin,
                                       routed_int8=args.routed_int8,
                                       prefetch_rule=args.prefetch_rule,
                                       prefetch_top_k=args.prefetch_top_k,
                                       prefetch_max_rows=args.prefetch_max_rows,
                                       prefetch_scale=args.prefetch_scale,
                                       ram_handshake=args.ram_handshake,
                                       ram_handshake_loads=args.ram_handshake_loads,
                                       verify_graph=args.verify_graph,
                                       drafter_shared_head=args.drafter_shared_head,
                                       mlx_fp8_kernel=args.mlx_fp8_kernel != "off",
                                       mlx_gdn_kernel=args.mlx_gdn_kernel == "on",
                                       policy_experiment=args.p2t_policy_experiment,
                                       settings_overrides={name: getattr(args, name) for name in
                                                           ("p2t_threshold", "p2t_layer_thresholds", "p2t_token_cap",
                                                            "p2t_layer_cap", "p2t_prefill_cap",
                                                            "p2t_selection", "p2t_budget_slots", "max_total_tokens", "max_output_tokens",
                                                            "prefill_chunk_tokens", "allow_legacy_policy") if getattr(args, name) is not None})
    from vtrino_engine.serve import run_toy_server

    return run_toy_server(host=args.host, port=args.port, max_queue=args.max_queue, request_timeout=args.request_timeout,
                          history_pool=args.history_pool, p2t_mode=args.p2t_mode, speculative=speculative)


def _speculative_option(value: str) -> Any:
    """--speculative の値を EngineConfig の値にする: auto（既定、配布の drafter）・off（None）・4/8（明示の block）。"""
    from vtrino_engine.engine import SPECULATIVE_AUTO
    from vtrino_engine.speculative import SpeculativeConfig

    if value in ("off", "1"):
        return None
    if value == "auto":
        return SPECULATIVE_AUTO
    return SpeculativeConfig(block=int(value))
