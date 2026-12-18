"""専用engineのCLI。`check`（理論容量の検査）と `serve`（OpenAI 互換 API・検査用の toy 合成モデル）。

`serve --root` は配布物を CPU 参照 backend で読む（manifest の外部 SHA pin が必須）。`--toy` は検査用の
合成モデルで起動する明示の指定である。両方・どちらも無い指定は拒否する（黙って片方へ切り替えない）。
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


def main(argv: list[str] | None = None) -> int:
    """サブコマンドを振り分ける。未対応は非 0 で終わり、成功を装わない。"""
    if sys.platform == "linux":
        # Avoid CUDA caching allocator fragmentation across multi-chunk prefill + CUDA Graph capture (esp. 8-12 GB GPUs).
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] == "run":
        from vtrino_engine.launch import main_run
        return main_run(arguments[1:])
    if arguments and arguments[0] == "chat":
        from vtrino_engine.repl import main_chat
        return main_chat(arguments[1:])
    if arguments and arguments[0] == "pull":
        from vtrino_engine.launch import main_pull
        return main_pull(arguments[1:])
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
    parser = argparse.ArgumentParser(prog="vtrino", description="Local inference engine for Vtrino-V1-Flash (CUDA & Apple Silicon MLX)")
    parser.add_argument("command", choices=["run", "chat", "serve", "pull", "connect", "top", "check"],
                        help="run: auto-configured local API server (OpenAI + Anthropic) / "
                             "chat: interactive terminal chat (>>> REPL) / "
                             "serve: configurable explicit API server / "
                             "pull: download & verify model / "
                             "connect: print API & tool connection settings / "
                             "top: live terminal monitor / check: inspect local hardware & optimal settings")
    parser.parse_args(arguments)
    return 0


def _serve(arguments: list[str]) -> int:
    """serve の引数を検査して起動する（--root は配布物、--toy は検査用の合成モデル）。"""
    parser = argparse.ArgumentParser(prog="vtrino serve", description="Start the OpenAI-compatible API (loopback by default)")
    parser.add_argument("--config", type=Path, default=None, help="execution settings JSON/YAML; explicit CLI values take precedence")
    parser.add_argument("--allow-legacy-policy", action="store_true", default=None,
                        help="explicit compatibility mode for an old distribution policy (no silent fallback)")
    parser.add_argument("--p2pr-threshold", dest="p2t_threshold", metavar="P2PR_THRESHOLD", type=float, default=None,
                        help="P2PR uniform expert load threshold (overrides per-layer table when changed)")
    parser.add_argument("--p2t-threshold", dest="p2t_threshold", type=float, default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    parser.add_argument("--p2pr-layer-thresholds", dest="p2t_layer_thresholds", metavar="P2PR_LAYER_THRESHOLDS", type=str, default=None,
                        help="per-layer P2PR load thresholds ('14' for 14 loads/tok preset, 'fast' for calibrated 0.025-0.055 speed-priority preset, 'off', or 48 comma-separated floats)")
    parser.add_argument("--p2t-layer-thresholds", dest="p2t_layer_thresholds", type=str, default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    parser.add_argument("--p2pr-token-cap", dest="p2t_token_cap", metavar="P2PR_TOKEN_CAP", type=int, default=None,
                        help="P2PR max expert loads per token")
    parser.add_argument("--p2t-token-cap", dest="p2t_token_cap", type=int, default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    parser.add_argument("--p2pr-layer-cap", dest="p2t_layer_cap", metavar="P2PR_LAYER_CAP", type=int, default=None,
                        help="P2PR max expert loads per layer per token")
    parser.add_argument("--p2t-layer-cap", dest="p2t_layer_cap", type=int, default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    parser.add_argument("--p2pr-prefill-cap", dest="p2t_prefill_cap", metavar="P2PR_PREFILL_CAP", type=int, default=None,
                        help="P2PR max expert loads per layer during prefill")
    parser.add_argument("--p2t-prefill-cap", dest="p2t_prefill_cap", type=int, default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    parser.add_argument("--p2pr-selection", dest="p2t_selection", choices=["refill", "drop"], default=None,
                        help="P2PR overflow selection policy ('refill' or 'drop')")
    parser.add_argument("--p2t-selection", dest="p2t_selection", choices=["refill", "drop"], default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    parser.add_argument("--p2pr-policy-experiment", dest="p2t_policy_experiment", action="store_true",
                        help="experimental: allow --p2pr-* policy values that differ from the distribution's routing_policy "
                             "(for speed/load comparison; quality is only qualified for the distribution policy)")
    parser.add_argument("--p2t-policy-experiment", dest="p2t_policy_experiment", action="store_true",
                        default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    parser.add_argument("--fast", action="store_true",
                        help="speed-priority P2PR preset (calibrated 0.025-0.055 per-layer thresholds, layer_cap=1, token_cap=48; "
                             "trades output quality for higher tok/s; benchmark quality unverified)")
    parser.add_argument("--non-routed-nvfp4", action="store_true",
                        help="load 4-bit NVFP4 non-routed layer weights from non-routed-nvfp4/ (lm_head stays FP8; "
                             "independent of --fast; may reduce output quality vs FP8, benchmark quality unverified)")
    parser.add_argument("--p2pr-budget-slots", dest="p2t_budget_slots", metavar="P2PR_BUDGET_SLOTS", type=int, default=None,
                        help="P2PR logical expert pool budget in slots (default: 5500)")
    parser.add_argument("--p2t-budget-slots", dest="p2t_budget_slots", type=int, default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    parser.add_argument("--max-total-tokens", type=int, default=None)
    parser.add_argument("--max-output-tokens", type=int, default=None)
    parser.add_argument("--prefill-chunk-tokens", type=int, default=None)
    parser.add_argument("--root", help="distribution root (vtrino-engine distribution; defaults to the official manifest SHA-256 pin unless --manifest-sha256 is passed)")
    parser.add_argument("--manifest-sha256", default=None, help="SHA-256 of the distribution vtrino-manifest.json (defaults to the official Vtrino-V1-Flash pin; pass explicitly for custom distributions)")
    parser.add_argument("--expert-cache-bytes", type=int, default=2**30, help="CPU cache limit for routed experts (bytes)")
    parser.add_argument("--backend", choices=["reference", "torch", "mlx"], help="compute backend (reference: CPU reference; torch: generic torch on a device; mlx: MLX on Apple Metal)")
    parser.add_argument("--device", help="compute device for backend=torch (cpu or cuda:N); cannot be specified for other backends")
    parser.add_argument("--toy", action="store_true", help="start with a synthetic check model (48 layers, 512 experts, reduced width)")
    parser.add_argument("--host", default="127.0.0.1", help="listen host (default: loopback)")
    parser.add_argument("--port", type=int, default=18085, help="listen port")
    parser.add_argument("--allow-remote", action="store_true", help="explicitly allow binding to non-loopback addresses")
    parser.add_argument("--max-queue", type=int, default=4, help="queue limit (429 when exceeded)")
    parser.add_argument("--request-timeout", type=float, default=0.0,
                        help="time limit per request in seconds (default: 0 = unlimited; cancelled on client disconnect)")
    parser.add_argument("--kv-placement", choices=["gpu", "ram_pinned", "unified"], default=None,
                        help="KV cache placement override (CUDA auto-selects ram_pinned unless all pool slots + KV fit in VRAM)")
    parser.add_argument("--p2pr-mode", dest="p2t_mode", choices=["dynamic", "fixed"], default="dynamic",
                        help="P2PR selection mode (default: dynamic; fixed: comparison mode)")
    parser.add_argument("--p2t-mode", dest="p2t_mode", choices=["dynamic", "fixed"], default=argparse.SUPPRESS, help=argparse.SUPPRESS)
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
                        help="glibc malloc policy: fixed-trim fixes the mmap threshold at start and calls malloc_trim(0) after "
                             "each request so that freed expert buffers return to the OS (default: leave glibc as is)")
    parser.add_argument("--qsa-prefill-batched", action=argparse.BooleanOptionalAction, default=None,
                        help="prefill QSA indexer/attention batching (CUDA default: on; use --no-qsa-prefill-batched to disable)")
    parser.add_argument("--prefill-bf16", action=argparse.BooleanOptionalAction, default=None,
                        help="prefill routed MoE and dense FP8 linear on BF16 tensor cores (CUDA default: on; use --no-prefill-bf16 to disable)")
    parser.add_argument("--prefill-observe-gpu", action=argparse.BooleanOptionalAction, default=None,
                        help="aggregate prefill P2PR observations into [1, E] FP64 on device (CUDA default: on; use --no-prefill-observe-gpu to disable)")
    parser.add_argument("--prefill-fast", action=argparse.BooleanOptionalAction, default=None,
                        help="prefill fast-path preset enabling --qsa-prefill-batched, --qsa-triton-attention, --prefill-bf16, and "
                             "--prefill-observe-gpu together (CUDA default: on; use --no-prefill-fast to disable all four)")
    parser.add_argument("--ram-handshake", action=argparse.BooleanOptionalAction, default=None,
                        help="compute RAM-tier experts in a C worker exchanging pinned tables with the GPU (CUDA default: on; "
                             "use --no-ram-handshake to disable)")
    parser.add_argument("--drafter-shared-head", action=argparse.BooleanOptionalAction, default=None,
                        help="share the target lm_head linear with the drafter instead of keeping a BF16 copy (frees ~1.27GB VRAM; "
                             "CUDA default: on; use --no-drafter-shared-head to disable)")
    parser.add_argument("--ram-handshake-loads", action=argparse.BooleanOptionalAction, default=None,
                        help="read missing experts in the C worker without per-layer host sync (CUDA default: on with --ram-handshake; "
                             "use --no-ram-handshake-loads to disable)")
    parser.add_argument("--direct-uva", action=argparse.BooleanOptionalAction, default=None,
                        help="stage non-GPU experts directly from a shared pinned /dev/shm table via CUDA UVA without a C worker "
                             "(CUDA default: auto when hs_gpu_loads is on; use --no-direct-uva to disable)")
    parser.add_argument("--verify-graph", action=argparse.BooleanOptionalAction, default=None,
                        help="capture the verify forward and drafter as CUDA graphs (CUDA default: on when kv_placement=ram_pinned and "
                             "prerequisites are enabled; use --no-verify-graph to disable)")
    parser.add_argument("--gpu-tier-adaptive", action="store_true",
                        help="experimental (default off, backend=torch two-tier cache): swap GPU-tier experts by recent use "
                             "within a turn (after each verify block). Values may change by rounding (RAM vs GPU kernels)")
    parser.add_argument("--gpu-tier-policy", choices=("lfu", "lru"), default="lfu",
                        help="experimental (default lfu): eviction policy for --gpu-tier-adaptive")
    parser.add_argument("--gpu-tier-swaps", type=int, default=None,
                        help="experimental (default 32): maximum GPU-tier expert swaps per adaptive step (requires --gpu-tier-adaptive)")
    parser.add_argument("--pcie-share", type=float, default=0.0,
                        help="experimental (default 0.0, CUDA; needs --ram-handshake --ram-handshake-loads): fraction [0, 1] of "
                             "RAM-tier experts computed on the GPU via UVA from pinned host buffers. Values change by rounding")
    parser.add_argument("--gpu-standin", type=str, default=None,
                        help="GPU-resident expert stand-in on CUDA (default: auto — 0/exact for >=5000 GPU slots [24GB+], balanced for 12-16GB; "
                             "slight quality tradeoff for higher tok/s vs 0/exact): 'auto', 0/off, rank K in [0, 9], "
                             "per-layer preset ('hiq', 'balanced', 'fast'), or 48 comma-separated ints in [0, 9]")
    parser.add_argument("--routed-int8", action=argparse.BooleanOptionalAction, default=None,
                        help="compute GPU-tier routed MoE with q8_16 int8 dp4a integer dot products (CUDA default: on; "
                             "use --no-routed-int8 to disable)")
    parser.add_argument("--qsa-triton-attention", action=argparse.BooleanOptionalAction, default=None,
                        help="compute prefill QSA attention with a Triton sparse-gather kernel (CUDA default: on; "
                             "use --no-qsa-triton-attention to disable)")
    parser.add_argument("--spec-state-capture", action=argparse.BooleanOptionalAction, default=None,
                        help="switch to per-position verify state after partial accept without re-running accepted tokens "
                             "(CUDA default: on; use --no-spec-state-capture to disable)")
    parser.add_argument("--expert-prefetch", action=argparse.BooleanOptionalAction, default=None,
                        help="predict next-layer experts and read ahead from NVMe (values unchanged; CUDA default: on; "
                             "use --no-expert-prefetch to disable)")
    parser.add_argument("--prefetch-rule", action=argparse.BooleanOptionalAction, default=None,
                        help="narrow worker prefetch to the load rule and piggyback L+2 hints (values unchanged; "
                             "CUDA default: on with --expert-prefetch --ram-handshake-loads; use --no-prefetch-rule to disable)")
    parser.add_argument("--prefetch-top-k", type=int, default=10,
                        help="default 10 (range 1..10, needs --prefetch-rule): only prefetch within the top-K predicted ranks (e.g. 2 "
                             "for ranks 0..1). Values unchanged")
    parser.add_argument("--prefetch-max-rows", type=int, default=0,
                        help="default 0=all rows (needs --expert-prefetch --ram-handshake-loads): only prefetch for the first N rows "
                             "of a verify block to avoid wasted reads on rejected draft lanes. Values unchanged")
    parser.add_argument("--prefetch-scale", type=float, default=1.0,
                        help="default 1.0 (>0, needs --prefetch-rule): multiplier on threshold for rule-based prefetch. Values unchanged")
    parser.add_argument("--mlx-dynamic-block", type=int, default=None,
                        help="slots per block of the MLX dynamic expert store (MLX default: 1 = zero-copy slot updates; "
                             "use 32 for legacy block layout). Only with --backend mlx")
    parser.add_argument("--mlx-fp8-kernel", choices=("on", "off"), default=None,
                        help="default on: compute 1-8 row dense FP8 linears with a Metal kernel that reads FP8 directly. "
                             "0.01-0.12%% of output elements differ by ~1 BF16 ulp from 'off' (summation order). "
                             "Only with --backend mlx")
    parser.add_argument("--mlx-gdn-kernel", choices=("on", "off"), default=None,
                        help="run the GDN recurrence of decode/verify blocks (1-15 rows) as one Metal kernel (MLX default: on; "
                             "use 'off' for chunk path). Only with --backend mlx")
    parser.add_argument("--mlx-routed-kernel", choices=("on", "off"), default=None,
                        help="run block=1 NVFP4 routed MoE (1-8 rows) with fused gate+up+SiLU and down Metal kernels (MLX default: on; "
                             "use 'off' for gather_qmm). Only with --backend mlx")
    parser.add_argument("--ignore-hardware-check", action="store_true",
                        help="bypass startup RAM/VRAM/Metal capacity blocks (unsafe; may OOM or swap heavily)")
    args = parser.parse_args(arguments)
    speculative = _speculative_option(args.speculative or "auto")
    if args.mlx_dynamic_block is not None and args.backend != "mlx":
        print("BLOCK --mlx-dynamic-block can only be specified with --backend mlx.", file=sys.stderr)
        return 2
    if args.mlx_gdn_kernel is not None and args.backend != "mlx":
        print("BLOCK --mlx-gdn-kernel can only be specified with --backend mlx.", file=sys.stderr)
        return 2
    if args.mlx_routed_kernel is not None and args.backend != "mlx":
        print("BLOCK --mlx-routed-kernel can only be specified with --backend mlx.", file=sys.stderr)
        return 2
    if args.mlx_fp8_kernel is not None and args.backend != "mlx":
        print("BLOCK --mlx-fp8-kernel can only be specified with --backend mlx.", file=sys.stderr)
        return 2
    mlx_dynamic_block = 1 if args.mlx_dynamic_block is None else args.mlx_dynamic_block
    if mlx_dynamic_block < 1:
        print("BLOCK --mlx-dynamic-block must be ≥ 1.", file=sys.stderr)
        return 2
    if args.qsa_prefill_batched is True and args.backend != "torch":
        print("BLOCK --qsa-prefill-batched can only be specified with --backend torch.", file=sys.stderr)
        return 2
    if args.prefill_observe_gpu is True and args.backend != "torch":
        print("BLOCK --prefill-observe-gpu can only be specified with --backend torch.", file=sys.stderr)
        return 2
    if args.prefill_fast is True and args.backend != "torch":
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
    from vtrino_engine.config.placement import is_auto_gpu_standin
    from vtrino_engine.errors import BlockError
    from vtrino_engine.routed.dynamic_types import parse_gpu_standin

    is_cuda = args.backend == "torch" and isinstance(args.device, str) and args.device.startswith("cuda")
    is_mlx = args.backend == "mlx"
    gpu_standin_raw = ("auto" if is_cuda else "0") if args.gpu_standin is None else args.gpu_standin
    try:
        standin_rank, standin_layers = (0, None) if is_auto_gpu_standin(gpu_standin_raw) else parse_gpu_standin(gpu_standin_raw)
    except BlockError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if (standin_rank > 0 or standin_layers is not None) and args.backend != "torch":
        print("BLOCK --gpu-standin can only be specified with --backend torch.", file=sys.stderr)
        return 2
    if args.routed_int8 is True and args.backend != "torch":
        print("BLOCK --routed-int8 can only be specified with --backend torch.", file=sys.stderr)
        return 2
    if args.direct_uva is True and args.backend != "torch":
        print("BLOCK --direct-uva can only be specified with --backend torch.", file=sys.stderr)
        return 2
    # CUDA 実機実行時の既定高速経路（明示 --no-... で個別に無効化可能。reference / mlx / torch-cpu では既定 off）
    prefill_fast_default = is_cuda if args.prefill_fast is None else args.prefill_fast
    qsa_prefill_batched = prefill_fast_default if args.qsa_prefill_batched is None else args.qsa_prefill_batched
    qsa_triton_attention = prefill_fast_default if args.qsa_triton_attention is None else args.qsa_triton_attention
    routed_prefill_bf16 = prefill_fast_default if args.prefill_bf16 is None else args.prefill_bf16
    prefill_observe_gpu = prefill_fast_default if args.prefill_observe_gpu is None else args.prefill_observe_gpu
    ram_handshake = is_cuda if args.ram_handshake is None else args.ram_handshake
    ram_handshake_loads = (is_cuda and ram_handshake) if args.ram_handshake_loads is None else args.ram_handshake_loads
    spec_state_capture = (is_cuda or is_mlx) if args.spec_state_capture is None else args.spec_state_capture
    drafter_shared_head = is_cuda if args.drafter_shared_head is None else args.drafter_shared_head
    routed_int8 = is_cuda if args.routed_int8 is None else args.routed_int8
    # MLX は 1 回 mx.eval 融合＋非ブロッキング先読み＋ゼロコピー blob 再利用により高命中・低帯域負荷で高速化するため既定 on
    # ただし --fast 時は 94%+ の層で SSD 読込が発生せず先読みの ~80% が空振りして帯域を圧迫するため MLX では既定 off
    expert_prefetch = (is_cuda or (is_mlx and not args.fast)) if args.expert_prefetch is None else args.expert_prefetch
    prefetch_rule = (is_cuda and expert_prefetch and ram_handshake_loads) if args.prefetch_rule is None else args.prefetch_rule
    verify_graph_opt: bool | None = (None if is_cuda else False) if args.verify_graph is None else args.verify_graph
    if args.gpu_tier_swaps is not None and (not args.gpu_tier_adaptive or args.gpu_tier_swaps < 1):
        print("BLOCK --gpu-tier-swaps requires --gpu-tier-adaptive and must be ≥ 1.", file=sys.stderr)
        return 2
    if args.gpu_tier_policy != "lfu" and not args.gpu_tier_adaptive:
        print("BLOCK --gpu-tier-policy requires --gpu-tier-adaptive.", file=sys.stderr)
        return 2
    if prefetch_rule and not (expert_prefetch and ram_handshake_loads):
        print("BLOCK --prefetch-rule requires --expert-prefetch and --ram-handshake-loads.", file=sys.stderr)
        return 2
    if not (1 <= args.prefetch_top_k <= 10):
        print(f"BLOCK --prefetch-top-k must be within [1, 10] (got {args.prefetch_top_k}).", file=sys.stderr)
        return 2
    if args.prefetch_top_k != 10 and not prefetch_rule:
        print("BLOCK --prefetch-top-k requires --prefetch-rule.", file=sys.stderr)
        return 2
    if args.prefetch_max_rows < 0:
        print(f"BLOCK --prefetch-max-rows must be >= 0 (got {args.prefetch_max_rows}).", file=sys.stderr)
        return 2
    if args.prefetch_max_rows > 0 and not (expert_prefetch and ram_handshake_loads):
        print("BLOCK --prefetch-max-rows requires --expert-prefetch and --ram-handshake-loads.", file=sys.stderr)
        return 2
    if args.prefetch_scale <= 0.0:
        print(f"BLOCK --prefetch-scale must be > 0 (got {args.prefetch_scale}).", file=sys.stderr)
        return 2
    if args.prefetch_scale != 1.0 and not prefetch_rule:
        print("BLOCK --prefetch-scale requires --prefetch-rule.", file=sys.stderr)
        return 2
    if args.root is not None and args.toy:
        print("BLOCK --root and --toy cannot be specified together (the start mode must not be ambiguous).", file=sys.stderr)
        return 2
    if args.root is None and not args.toy:
        print("BLOCK serve requires --root (distribution) or --toy (synthetic check model).", file=sys.stderr)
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
    if args.fast and args.toy:
        print("BLOCK --fast cannot be combined with --toy (requires --root distribution).", file=sys.stderr)
        return 2
    if args.non_routed_nvfp4 and args.toy:
        print("BLOCK --non-routed-nvfp4 cannot be combined with --toy (requires --root distribution).", file=sys.stderr)
        return 2
    if args.host not in LOOPBACK_HOSTS and not args.allow_remote:
        print(f"BLOCK {args.host} is not loopback. External listening requires explicit --allow-remote.", file=sys.stderr)
        return 2
    if args.request_timeout < 0:
        print("BLOCK --request-timeout must be >= 0 (0 = unlimited).", file=sys.stderr)
        return 2
    request_timeout = None if args.request_timeout == 0 else args.request_timeout
    if args.root is not None:
        from vtrino_engine.launch import OFFICIAL_MANIFEST_SHA256
        from vtrino_engine.serve import run_distribution_server

        effective_manifest_sha256 = OFFICIAL_MANIFEST_SHA256 if args.manifest_sha256 is None else args.manifest_sha256
        return run_distribution_server(root=args.root, manifest_sha256=effective_manifest_sha256, host=args.host, port=args.port,
                                       max_queue=args.max_queue, request_timeout=request_timeout,
                                       history_pool=args.history_pool, expert_cache_bytes=args.expert_cache_bytes,
                                       backend=args.backend, device=args.device, p2t_mode=args.p2t_mode,
                                       speculative=speculative, speculative_explicit=args.speculative is not None,
                                       gpu_slots=args.gpu_slots, settings_path=args.config,
                                       qsa_prefill_batched=qsa_prefill_batched,
                                       malloc_policy=args.malloc,
                                       expert_prefetch=expert_prefetch, mlx_dynamic_block=mlx_dynamic_block,
                                       spec_state_capture=spec_state_capture,
                                       qsa_triton_attention=qsa_triton_attention,
                                       routed_prefill_bf16=routed_prefill_bf16,
                                       prefill_observe_gpu=prefill_observe_gpu,
                                       gpu_tier_adaptive=args.gpu_tier_adaptive,
                                       gpu_tier_policy=args.gpu_tier_policy,
                                       gpu_tier_swaps=args.gpu_tier_swaps,
                                       pcie_share=args.pcie_share,
                                       gpu_standin=gpu_standin_raw,
                                       routed_int8=routed_int8,
                                       prefetch_rule=prefetch_rule,
                                       prefetch_top_k=args.prefetch_top_k,
                                       prefetch_max_rows=args.prefetch_max_rows,
                                       prefetch_scale=args.prefetch_scale,
                                       ram_handshake=ram_handshake,
                                       ram_handshake_loads=ram_handshake_loads,
                                       direct_uva=args.direct_uva,
                                       verify_graph=verify_graph_opt,
                                       drafter_shared_head=drafter_shared_head,
                                       mlx_fp8_kernel=args.mlx_fp8_kernel != "off",
                                       mlx_gdn_kernel=args.mlx_gdn_kernel != "off",
                                       mlx_routed_kernel=args.mlx_routed_kernel != "off",
                                       policy_experiment=args.p2t_policy_experiment,
                                       fast_mode=args.fast,
                                       non_routed_nvfp4=args.non_routed_nvfp4,
                                       ignore_hardware_check=args.ignore_hardware_check,
                                       settings_overrides={name: getattr(args, name) for name in
                                                           ("p2t_threshold", "p2t_layer_thresholds", "p2t_token_cap",
                                                            "p2t_layer_cap", "p2t_prefill_cap",
                                                            "p2t_selection", "p2t_budget_slots", "max_total_tokens", "max_output_tokens",
                                                            "prefill_chunk_tokens", "allow_legacy_policy", "kv_placement")
                                                           if getattr(args, name) is not None})
    from vtrino_engine.serve import run_toy_server

    return run_toy_server(host=args.host, port=args.port, max_queue=args.max_queue, request_timeout=request_timeout,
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
