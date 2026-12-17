"""配置の既定（CUDA の 2 段 cache の GPU 段の slot 数）。純粋な式で決め、margin は仮値を明示する。

式（E-H15-3 段 2、設計 design-H15-3.md §2.2）:
    gpu_slots_default = clamp(floor((V − margin − G_fixed) / E), 0, cap)
  V: VRAM 総量（target は 12 GiB）。margin: allocator と作業領域の余裕（仮値 1 GiB。3060 で実測して決める）。
  G_fixed: GPU 段の slot を除く GPU 常駐（planner の GPU 項目の合計）。E: 1 expert の NVFP4 bytes。
  cap: 物理 slot の上限（C + R(B)）。

明示の gpu_slots は式より常に優先する（黙って縮めず、黙って広げない）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from vtrino_engine.config import VtrinoSettings
from vtrino_engine.config.hardware import GiB, HardwareInfo
from vtrino_engine.config.memory import Geometry, adjust_plan_for_gpu_slots, compute_plan
from vtrino_engine.config.resolved import ResolvedExecutionPlan
from vtrino_engine.errors import BlockError

DEFAULT_MARGIN_BYTES = GiB  # 仮値（判断 7）。12GB 帯の既定マージン。receipt・docs に仮値であることを残す。
MARGIN_NOTE = "provisional: 1 GiB is a design placeholder; measure on RTX 3060 before fixing"
EIGHT_GB_VRAM_MIN_BYTES = int(7.5 * GiB)  # 8 GB 帯下限（--non-routed-nvfp4 で動作可能な最小 VRAM）
EIGHT_GB_VRAM_MAX_BYTES = int(10.5 * GiB)  # 8 GB 帯上限（12 GB 未満は自動 --non-routed-nvfp4 対象）
EIGHT_GB_PREFILL_CHUNK_TOKENS = 1680  # 8 GB 帯既定の prefill chunk（2560→1680 で活性化 VRAM を約 256 MiB 削減し GPU 枠を拡大）
EIGHT_GB_COMPACT_RESERVE_BYTES = 256 * 2**20  # 8 GB 帯 (chunk <= 1680): +256 MiB 安全余裕（~635 slot、ゼロ OOM）
EIGHT_GB_EXTRA_RESERVE_BYTES = 512 * 2**20  # 8 GB 帯 (chunk > 1680): +512 MiB 安全余裕（~539 slot、ゼロ OOM）
MID_VRAM_THRESHOLD_BYTES = 15 * GiB  # 16 GB 帯（hs_gpu_loads >= 3000 開始帯）
HIGH_VRAM_THRESHOLD_BYTES = 20 * GiB  # 24 GB+ 帯（フル 262k + Direct-UVA 運用帯）
MID_VRAM_EXTRA_RESERVE_BYTES = 512 * 2**20  # 16 GB 帯の hs_gpu_loads / 長文余裕 (+512 MiB → ~3,040–3,196 slot)
HIGH_VRAM_EXTRA_RESERVE_BYTES = 768 * 2**20  # 24 GB+ 帯の Direct-UVA ステージ＋262k 断片化余裕 (+768 MiB → 24GB で ~5,347 slot)
AUTO_STANDIN_HIQ_MAX_SLOTS = 1000  # 8 GB 帯 (<1000 GPU slot) は hiq (avg_K=3.0) が balanced より高品質かつ高 tok/s
AUTO_STANDIN_EXACT_SLOTS = 5000  # GPU スロット >= 5000（24 GB+）は既定で厳密ルーティング（gpu_standin=0）


def should_auto_enable_non_routed_nvfp4(hw: HardwareInfo) -> bool:
    """Return True for discrete 8 GB VRAM GPUs (`7.5 <= VRAM < 10.5 GiB`) that require `--non-routed-nvfp4` to fit."""
    return not hw.unified and EIGHT_GB_VRAM_MIN_BYTES <= hw.gpu_total_bytes < EIGHT_GB_VRAM_MAX_BYTES


def auto_8gb_prefill_chunk(settings: VtrinoSettings, hw: HardwareInfo) -> tuple[VtrinoSettings, str | None]:
    """Use compact `prefill_chunk_tokens=1680` by default on 8 GB VRAM GPUs to reclaim ~256 MiB for extra GPU expert slots."""
    if (
        "prefill_chunk_tokens" in settings.model_fields_set
        or hw.unified
        or settings.backend == "mlx"
        or not should_auto_enable_non_routed_nvfp4(hw)
        or settings.prefill_chunk_tokens <= EIGHT_GB_PREFILL_CHUNK_TOKENS
    ):
        return settings, None
    chosen = settings.model_copy(update={"prefill_chunk_tokens": EIGHT_GB_PREFILL_CHUNK_TOKENS})
    return (
        chosen,
        f"prefill_chunk_tokens={EIGHT_GB_PREFILL_CHUNK_TOKENS} (auto: saves ~256 MiB prefill VRAM on 8 GB GPUs for extra GPU expert slots)",
    )


def is_auto_gpu_standin(value: object) -> bool:
    """Return True if `--gpu-standin` requests automatic selection (`'auto'`)."""
    return isinstance(value, str) and value.strip().lower() == "auto"


def default_gpu_standin(gpu_slots: int | None) -> str:
    """Select default CUDA Strata-HotRod stand-in from resolved `gpu_slots`.

    - `0` (exact) for `>= 5000` slots (24 GB+ VRAM) or `0` slots
    - `hiq` (`avg_K=3.0`) for `1..999` slots (8 GB VRAM, where fewer slots/layer make `hiq` both faster and lower-KL than `balanced`)
    - `balanced` (`avg_K=2.67`) for `1000..4999` slots (12–16 GB VRAM)
    """
    slots = gpu_slots or 0
    if slots <= 0 or slots >= AUTO_STANDIN_EXACT_SLOTS:
        return "0"
    if slots < AUTO_STANDIN_HIQ_MAX_SLOTS:
        return "hiq"
    return "balanced"


def default_gpu_slots(*, vram_bytes: int, fixed_gpu_bytes: int, expert_bytes: int, cap: int,
                      margin_bytes: int = DEFAULT_MARGIN_BYTES) -> int:
    """式の既定値。負の余裕は 0（全部 RAM 段）、上限は cap。寸法が不正なら BLOCK（推測で補わない）。"""
    for name, value in (("vram_bytes", vram_bytes), ("fixed_gpu_bytes", fixed_gpu_bytes), ("margin_bytes", margin_bytes)):
        if type(value) is not int or value < 0:
            raise BlockError(f"BLOCK placement {name} must be an integer ≥ 0")
    if type(expert_bytes) is not int or expert_bytes <= 0:
        raise BlockError("BLOCK placement expert_bytes must be a positive integer")
    if type(cap) is not int or cap < 0:
        raise BlockError("BLOCK placement cap must be an integer ≥ 0")
    free = vram_bytes - margin_bytes - fixed_gpu_bytes
    if free <= 0:
        return 0
    return min(cap, free // expert_bytes)


@dataclass(frozen=True)
class Placement:
    """起動時の配置の表示と接続の値。serve・Engine・receipt が同じ値を読む。

    gpu_slots は TorchDeviceBackend へ明示的に渡す値（None の既定に任せない）。
    """

    gpu_slots: int
    gpu_slots_source: Literal["formula", "explicit", "none"]
    formula_gpu_slots: int
    margin_bytes: int
    margin_provisional: bool
    cap: int
    fixed_gpu_bytes: int
    expert_bytes: int
    vram_bytes: int

    def document(self) -> dict[str, object]:
        """receipt・起動 log 用の表示（仮値を仮値と書く）。"""
        return {
            "gpu_slots": self.gpu_slots,
            "source": self.gpu_slots_source,
            "formula": self.formula_gpu_slots,
            "cap": self.cap,
            "vram_bytes": self.vram_bytes,
            "fixed_gpu_bytes": self.fixed_gpu_bytes,
            "expert_bytes": self.expert_bytes,
            "margin": {"bytes": self.margin_bytes, "provisional": self.margin_provisional, "note": MARGIN_NOTE},
        }


def _gpu_fits(settings: VtrinoSettings, geometry: Geometry, hw: HardwareInfo, execution: ResolvedExecutionPlan, *,
              non_routed_nvfp4: bool = False) -> bool:
    """GPU の項目の合計が VRAM（total×util）に収まるか（容量の判定と同じ式）。"""
    plan = compute_plan(settings, geometry, hw, execution=execution, non_routed_nvfp4=non_routed_nvfp4)
    used = sum(i.bytes for i in plan.items if i.location == "gpu")
    return used <= int(hw.gpu_total_bytes * settings.gpu_memory_utilization)


def _all_slots_fit_in_gpu(settings: VtrinoSettings, geometry: Geometry, hw: HardwareInfo,
                          execution: ResolvedExecutionPlan, *, non_routed_nvfp4: bool = False) -> bool:
    """全論理 pool＋予備 slot と GPU KV が同時に VRAM（total×util）へ収まるか。"""
    plan = compute_plan(settings, geometry, hw, execution=execution, non_routed_nvfp4=non_routed_nvfp4)
    fixed_gpu = sum(i.bytes for i in plan.items if i.location == "gpu" and i.name not in ("prompt_pool_gpu", "expert_cache"))
    all_slots_bytes = (execution.reserve_slots + 5500) * geometry.expert_nvfp4_bytes
    return fixed_gpu + all_slots_bytes <= int(hw.gpu_total_bytes * settings.gpu_memory_utilization)


def auto_kv_placement(settings: VtrinoSettings, geometry: Geometry, hw: HardwareInfo, *,
                      execution: ResolvedExecutionPlan, drafter_shared_head: bool = False,
                      qsa_triton_attention: bool = False,
                      non_routed_nvfp4: bool = False) -> tuple[VtrinoSettings, str | None]:
    """KV の置き場を構成から選ぶ（E-H19、値は bit 一致）。戻りは (使う設定, 自動で変えた理由 or None)。

    明示の kv_placement は変えない。NVIDIA（unified でない）で、全 pool slot＋GPU KV が VRAM に収まらない構成
    （8GB / 12GB / 16GB / 24GB など）では、host RAM に収まる限り `ram_pinned` を自動選択する
    （VRAM に 3.39+ GiB の空きを作って GPU expert slot を増やし、`verify_graph` も有効化する）。
    全 slot＋KV が VRAM に収まる構成（32GB+ 等）は `gpu` のまま維持する。
    """
    if "kv_placement" in settings.model_fields_set or hw.unified or settings.backend == "mlx":
        return settings, None
    if _all_slots_fit_in_gpu(settings, geometry, hw, execution, non_routed_nvfp4=non_routed_nvfp4):
        return settings, None
    host = settings.model_copy(update={"kv_placement": "ram_pinned"})
    host_plan = compute_plan(host, geometry, hw, execution=execution, non_routed_nvfp4=non_routed_nvfp4)
    if not host_plan.fits and settings.p2t_gpu_slots == 0:
        slots = resolve_placement(
            host, geometry, hw, execution=execution, backend="cuda",
            drafter_shared_head=drafter_shared_head, qsa_triton_attention=qsa_triton_attention,
            non_routed_nvfp4=non_routed_nvfp4,
        ).gpu_slots
        host_plan = adjust_plan_for_gpu_slots(host_plan, slots)
    if not host_plan.fits:
        return settings, None
    if not _gpu_fits(settings, geometry, hw, execution, non_routed_nvfp4=non_routed_nvfp4):
        return host, "kv_placement=ram_pinned (auto: the KV does not fit in VRAM; it fits in host RAM, selected rows go to the GPU)"
    return host, "kv_placement=ram_pinned (auto: frees VRAM for GPU expert slots and enables CUDA verify_graph; bit-identical to GPU KV)"


def resolve_placement(settings: VtrinoSettings, geometry: Geometry, hw: HardwareInfo, *,
                      execution: ResolvedExecutionPlan, backend: str, drafter_shared_head: bool = False,
                      qsa_triton_attention: bool = False, non_routed_nvfp4: bool = False) -> Placement:
    """設定と hardware から配置を決める（CUDA の 2 段 cache の GPU 段の既定を式で決める）。

    明示の p2t_gpu_slots（>0）は式より優先する。0 は「式で決める」ではなく、従来の既定（planner の全 slot RAM 扱い）。
    よって 8GB/12GB の既定は、p2t_gpu_slots を明示しない時だけ式の値になる。
    """
    plan = compute_plan(settings, geometry, hw, execution=execution, non_routed_nvfp4=non_routed_nvfp4)
    gpu_fixed = sum(i.bytes for i in plan.items if i.declared == "gpu" and i.name not in ("prompt_pool_gpu", "expert_cache"))
    if backend == "cuda" and hw.gpu_total_bytes < HIGH_VRAM_THRESHOLD_BYTES:
        if drafter_shared_head:
            # E-H21: drafter が target の lm_head を共有すると、CUDA の drafter が持っていた BF16 の head の複製（vocab × hidden × 2 byte、
            # 計上の外で実機の VRAM を使っていた）が無くなる。その分を GPU 段へ回す（3060 の実機: 1,290 slot で検証 forward 17% 減・OOM なし）
            gpu_fixed -= geometry.vocab_size * geometry.hidden * 2
        if qsa_triton_attention and settings.kv_placement == "ram_pinned":
            # E-H27/E-H29/E-H31/E-H39a: CUDA の drafter codebook CPU 退避（244 MiB）＋ QSA Triton 化による Prefill peak 削減（383 MiB）
            # ＋ Decode 時の未使用 Prefill staging 解放（127 MiB）＋ E-H39a Zero-Copy GDN Capture & PLE FP8 化（610 MiB のうち安全枠 296 MiB 還元）
            # ＝計 1,050 MiB 実測削減分を GPU 段へ還元（RTX 3060 12GB [実効 11.63 GiB] で約 1,695 slot、chunk=2560 Prefill でも余裕動作）
            gpu_fixed = max(0, gpu_fixed - 1050 * 2**20)
        if hw.gpu_total_bytes < EIGHT_GB_VRAM_MAX_BYTES:
            # 8 GB 帯: chunk <= 1680 は +256 MiB（~635 slot）、chunk > 1680 は +512 MiB（~539 slot）の安全余裕
            extra_8gb = (
                EIGHT_GB_COMPACT_RESERVE_BYTES
                if execution.prefill_chunk_tokens <= EIGHT_GB_PREFILL_CHUNK_TOKENS
                else EIGHT_GB_EXTRA_RESERVE_BYTES
            )
            gpu_fixed += extra_8gb
        elif hw.gpu_total_bytes >= MID_VRAM_THRESHOLD_BYTES:
            # 16 GB 帯: hs_gpu_loads (>= 3000 slot) と長文コンテキスト用の追加余裕を確保
            gpu_fixed += MID_VRAM_EXTRA_RESERVE_BYTES
    elif backend == "cuda":
        # 24 GB+ 帯: 12 GB 向けの攻めた差引きを行わず、計画上の固定 VRAM に Direct-UVA ステージ・262k 長文断片化余裕 (+768 MiB) を加える
        # （RTX 3090/A5000 24 GB 実測の 262k ゼロ OOM 上限 ~5,350 slot に収めつつ、32 GB+ は全 6,076 slot＋GPU KV を維持）
        gpu_fixed += HIGH_VRAM_EXTRA_RESERVE_BYTES
    cap = execution.reserve_slots + 5500
    expert = geometry.expert_nvfp4_bytes
    vram_budget = hw.gpu_total_bytes
    if backend == "cuda" and hw.gpu_total_bytes < EIGHT_GB_VRAM_MAX_BYTES and hw.gpu_free_bytes > 0:
        # On 8 GB desktop GPUs (e.g. Windows WDDM/WSL2), respect current free VRAM (+512 MiB driver reserve already inside gpu_fixed).
        vram_budget = min(hw.gpu_total_bytes, hw.gpu_free_bytes + 512 * 2**20)
    formula = default_gpu_slots(vram_bytes=vram_budget, fixed_gpu_bytes=gpu_fixed, expert_bytes=expert, cap=cap)
    explicit = "p2t_gpu_slots" in settings.model_fields_set and settings.p2t_gpu_slots > 0
    value: int
    source: Literal["formula", "explicit", "none"]
    if explicit:
        value, source = settings.p2t_gpu_slots, "explicit"
    elif backend == "cuda":
        value, source = formula, "formula"
    else:
        value, source = 0, "none"
    return Placement(gpu_slots=value, gpu_slots_source=source, formula_gpu_slots=formula, margin_bytes=DEFAULT_MARGIN_BYTES,
                     margin_provisional=True, cap=cap, fixed_gpu_bytes=gpu_fixed, expert_bytes=expert,
                     vram_bytes=vram_budget)
