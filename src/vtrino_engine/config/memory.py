"""配置別の理論メモリ計算。容量不足を理由付きで拒否し、設定を変更しない。

Geometryは既存の配布寸法式を再利用する。target_geometryは設計対象のmetadata寸法を
明示するだけで、丸めたGiB合計を保持しない。poolは論理許可集合と常駐枠を分離し、
unified属性だけを根拠にzero-copyやcache複製の省略を仮定しない。
作業領域・I/O・checkpoint枠は設計予約であり、実測peakやbackend実行資格とは別である。
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal

from vtrino_engine.config import PRODUCTION_DRAFTER_NVFP4_BYTES, VtrinoSettings
from vtrino_engine.config.hardware import GiB, HardwareInfo, unified_capacity
from vtrino_engine.config.resolved import ResolvedExecutionPlan
from vtrino_engine.errors import BlockError

Location = Literal["gpu", "cpu", "nvme", "unified"]

_KV_NVFP4_GLOBAL_BYTES = 4  # token/head あたりの V の FP32 global（phase0_kv_qdq.py:43-50）
_NVFP4_GROUP = 16
_NVFP4_GLOBAL_PER_TENSOR = 4  # PackedNVFP4.nbytes の +4（phase0.py:64）
_EXPERT_TENSORS = 3  # gate / up / down
_QSA_TYPES = frozenset({"full_attention", "qwen_sparse_attention"})
_GDN_TYPE = "linear_attention"
DRAFTER_TAP_LAYERS = (5, 15, 25, 35, 45)  # drafter が読む target の層（0 始まり。学習側 5/15/25/35/45）


class GeometryError(ValueError):
    """config の寸法が欠ける・型が違う・矛盾する場合。推測で補わない。"""


def _int(text: Mapping[str, Any], key: str) -> int:
    """正の整数（bool 除く）を取り出す。"""
    value = text.get(key)
    if type(value) is not int or value <= 0:
        raise GeometryError(f"config positive integer missing or invalid: {key}={value!r}")
    return value


def _primes_from(base: int, count: int) -> tuple[int, ...]:
    """base 以上の素数を昇順に count 個返す（ga2_group.ngram_head_sizes と同じ規則）。"""
    primes: list[int] = []
    candidate = base
    while len(primes) < count:
        if candidate >= 2 and all(candidate % d for d in range(2, int(candidate**0.5) + 1)):
            primes.append(candidate)
        candidate += 1
    return tuple(primes)


@dataclass(frozen=True)
class Geometry:
    """config から作った寸法。全て式の入力になる整数。"""

    hidden: int
    num_layers: int
    routed_experts: int
    top_k: int
    moe_intermediate: int
    shared_intermediate: int
    query_heads: int
    kv_heads: int
    head_dim: int
    layer_types: tuple[str, ...]
    gdn_key_heads: int
    gdn_value_heads: int
    gdn_key_dim: int
    gdn_value_dim: int
    gdn_conv_kernel: int
    indexer_heads: int
    indexer_head_dim: int
    indexer_compress_ratio: int
    hc_count: int
    hc_lowrank: int
    ngram_size: int
    heads_per_ngram: int
    ple_embed_dim: int
    ple_conv_kernel: int
    ple_layer_ids: tuple[int, ...]
    vocab_size: int
    ngram_base: int
    vocab_divisor: int

    def __post_init__(self) -> None:
        """整数除算でbytesが欠落しないよう、寸法と量子化groupの整合を検査する。"""
        from dataclasses import fields

        for field in fields(self):
            if field.name in {"layer_types", "ple_layer_ids"}:
                continue
            value = getattr(self, field.name)
            if type(value) is not int or value <= 0:
                raise GeometryError(f"geometry.{field.name} must be a positive integer")
        if len(self.layer_types) != self.num_layers or set(self.layer_types) - (_QSA_TYPES | {_GDN_TYPE}):
            raise GeometryError("geometry.layer_types does not match the layer count or types")
        if self.top_k > self.routed_experts:
            raise GeometryError("top_k must be ≤ routed_experts")
        if self.head_dim % _NVFP4_GROUP or (self.hidden * self.moe_intermediate) % _NVFP4_GROUP:
            raise GeometryError("NVFP4 dimensions must be divisible by group16")
        if self.ngram_size < 2 or self.ple_embed_dim % self.ngram_head_count:
            raise GeometryError("N-gram head count and PLE width are not divisible")
        if any(type(i) is not int or not 1 <= i <= self.num_layers for i in self.ple_layer_ids):
            raise GeometryError("ple_layer_ids must be 1-based layer numbers")
        if len(set(self.ple_layer_ids)) != len(self.ple_layer_ids):
            raise GeometryError("duplicate ple_layer_ids are not allowed")

    @property
    def qsa_layers(self) -> int:
        """QSA（full attention 系）の層数。"""
        return sum(1 for t in self.layer_types if t in _QSA_TYPES)

    @property
    def gdn_layers(self) -> int:
        """Gated DeltaNet 層数。"""
        return sum(1 for t in self.layer_types if t == _GDN_TYPE)

    @property
    def expert_params(self) -> int:
        """1 expert（gate/up/down）の parameter 数。census の 4,915,200 と一致する。"""
        return _EXPERT_TENSORS * self.hidden * self.moe_intermediate

    @property
    def expert_nvfp4_bytes(self) -> int:
        """1 expert の NVFP4 bytes: data（2 param/byte）＋ group16 ごとの FP8 scale ＋ テンソルごとの FP32 global。"""
        return self.expert_params // 2 + self.expert_params // _NVFP4_GROUP + _EXPERT_TENSORS * _NVFP4_GLOBAL_PER_TENSOR

    def kv_bytes_per_token(self, *, kv_mode: str) -> int:
        """QSA の KV 1 token の byte。k_fp8_v_nvfp4 は K FP8＋V NVFP4、bf16 は比較用。"""
        per_head: int
        if kv_mode == "k_fp8_v_nvfp4":
            per_head = self.head_dim + self.head_dim // 2 + self.head_dim // _NVFP4_GROUP + _KV_NVFP4_GLOBAL_BYTES
        elif kv_mode == "bf16":
            per_head = self.head_dim * 2 * 2
        else:
            raise GeometryError(f"unknown kv_mode: {kv_mode}")
        return self.qsa_layers * self.kv_heads * per_head

    def indexer_bytes_per_token(self) -> int:
        """QSA indexer の圧縮 key（BF16 と仮定、未確認）。compress_ratio 個の token で1 key。"""
        return self.qsa_layers * self.indexer_head_dim * 2 // self.indexer_compress_ratio

    def indexer_bytes(self, tokens: int) -> int:
        """圧縮keyを切上げ計上し、未完blockのBF16 keyも別途予約する。"""
        blocks = -(-tokens // self.indexer_compress_ratio)
        return self.qsa_layers * self.indexer_head_dim * 2 * (blocks + self.indexer_compress_ratio - 1)

    @property
    def embedding_bytes(self) -> int:
        """CPU へ置く embedding（BF16）の bytes。1 token あたり 1 行しか読まないため CPU に置く。

        lm_head（最終形式は FP8＋F32 scale、毎 token 全体を読む）は decode 速度のため GPU 側の non_routed に含める（2026-11-11）。
        """
        return 2 * self.vocab_size * self.hidden

    def gdn_state_bytes_per_request(self) -> int:
        """GDN 1 request の状態: recurrent FP32 ＋ conv（conv_kernel−1 の BF16、仮定）。"""
        channels = 2 * self.gdn_key_heads * self.gdn_key_dim + self.gdn_value_heads * self.gdn_value_dim
        recurrent = self.gdn_value_heads * self.gdn_key_dim * self.gdn_value_dim * 4
        conv = channels * (self.gdn_conv_kernel - 1) * 2
        return self.gdn_layers * (recurrent + conv)

    def conversation_boundary_gpu_bytes(self, *, speculative: bool, window: int) -> int:
        """会話 boundary 1 個分の GPU 側（設計 §5.2）: G（GDN 小状態）＋P（PLE 畳込み）＋I（indexer の最大 tail）＋T（投機時の tap 窓）。

        P = Lple×(Kple−1)×ngram_size×HC×H×2（PLE conv 状態の BF16）、I = Lq×(compress_ratio−1)×index_dim×2（最大 tail 行）。
        T = window×tap_layers×H×2（投機 ON のみ。tap 窓の独立 BF16 コピー）。KV 本体と完成 group は live 側の既存項目。
        """
        ple = len(self.ple_layer_ids) * (self.ple_conv_kernel - 1) * self.ngram_size * self.hc_count * self.hidden * 2
        tail = self.qsa_layers * (self.indexer_compress_ratio - 1) * self.indexer_head_dim * 2
        tap = window * len(DRAFTER_TAP_LAYERS) * self.hidden * 2 if speculative else 0
        return self.gdn_state_bytes_per_request() + ple + tail + tap

    def conversation_boundary_cpu_bytes(self) -> int:
        """会話 boundary 1 個分の CPU 側（設計 §5.2）: M（pool の FP64 mass）＋A（Python 構造の予約 2 MiB）。"""
        mass = 2 * self.num_layers * self.routed_experts * 8
        return mass + 2_097_152

    @property
    def ngram_head_count(self) -> int:
        """N-gram の head 数 = (ngram_size−1) × heads_per_ngram。"""
        return (self.ngram_size - 1) * self.heads_per_ngram

    @property
    def ngram_rows(self) -> int:
        """N-gram 表の行数（素数 head の和を vocab_divisor へ切上げ）。"""
        total = sum(_primes_from(self.ngram_base, self.ngram_head_count))
        return ((total + self.vocab_divisor - 1) // self.vocab_divisor) * self.vocab_divisor

    @property
    def ngram_bytes(self) -> int:
        """N-gram 表の bytes（FP8 格納、幅 = ple_embed_dim / head 数）。"""
        return self.ngram_rows * (self.ple_embed_dim // self.ngram_head_count)

    def non_routed_nvfp4_saved_bytes(self) -> int:
        """Exact byte reduction when layer-wise FP8 dense matrices use `non-routed-nvfp4/` (lm_head/embed/final_hc stay FP8/BF16)."""
        h, width = self.hidden, self.hidden * self.hc_count
        value = self.gdn_value_heads * self.gdn_value_dim
        channels = 2 * self.gdn_key_heads * self.gdn_key_dim + value
        q_width = self.query_heads * self.head_dim

        def fp8(rows: int, cols: int) -> int:
            return rows * cols + 4 * -(-rows // 128) * -(-cols // 128)

        def nv4(rows: int, cols: int) -> int:
            return rows * (cols // 2) + rows * (cols // 16) + 4

        def delta(rows: int, cols: int) -> int:
            return (fp8(rows, cols) - nv4(rows, cols)) if cols % 16 == 0 else 0

        saved = 0
        saved += self.num_layers * 2 * (delta(self.hc_lowrank, width) + delta(width, self.hc_lowrank))
        saved += self.num_layers * (2 * delta(self.shared_intermediate, h) + delta(h, self.shared_intermediate))
        for kind in self.layer_types:
            if kind == _GDN_TYPE:
                saved += delta(h, value) + delta(channels, h) + delta(value, h)
            else:
                saved += delta(2 * q_width, h) + 2 * delta(self.kv_heads * self.head_dim, h) + delta(h, q_width)
                saved += delta((self.indexer_heads + 1) * self.indexer_head_dim, h)
        return saved

    def non_routed_bytes(self, *, nvfp4: bool = False) -> int:
        """常駐 non-routed の配布 bytes（dist_contract の `output_specs(config, 全3成分)` の非routed・非N-gram と一致させる）。

        最終リリースの精度（2026-11-11 決定）: 基準表の FP8 行（GDN の in_proj_qkv・out_proj、attention 射影、
        shared expert）と、dense FP8 変種の3成分（lm_head・GDN in_proj_z・HC 低ランク）を FP8＋block128 scale で持つ。
        FP8 は 1 byte/param に ModelOpt 形の F32 scale（[ob,1,ib,1]、4 byte/block）を足す。
        embedding と hc_norm・gate・norm・PLE 投影などは BF16。routed・N-gram は含まない（別項目）。
        `nvfp4=True` は各層 FP8 行列を `non-routed-nvfp4/`（ModelOpt 2-level NVFP4）に置換した常駐サイズを返す。
        """
        h, width = self.hidden, self.hidden * self.hc_count
        value = self.gdn_value_heads * self.gdn_value_dim
        channels = 2 * self.gdn_key_heads * self.gdn_key_dim + value
        q_width = self.query_heads * self.head_dim
        total = 0

        def fp8(rows: int, cols: int) -> int:
            # 配布 output は ModelOpt 形の F32 scale（[ob,1,ib,1]）。runtime も F32 で読む。
            return rows * cols + 4 * -(-rows // 128) * -(-cols // 128)

        def bf16(*shape: int) -> int:
            n = 1
            for d in shape:
                n *= d
            return 2 * n

        # 常駐の embedding（BF16）・lm_head（変種で FP8）・最終 hyper connection（HC mixer の低ランクは FP8、hc_norm は BF16）。
        total += bf16(self.vocab_size, h) + fp8(self.vocab_size, h)
        total += bf16(width) + fp8(self.hc_lowrank, width) + fp8(width, self.hc_lowrank)
        # 全層の hyper connection（attn/mlp の2系統。低ランク down/up は FP8、他は BF16）と MoE の gate（BF16）・shared gate（BF16）。
        per_hc = bf16(width) + fp8(self.hc_lowrank, width) + fp8(width, self.hc_lowrank) + bf16(self.hc_count, width)
        total += self.num_layers * (2 * per_hc + bf16(self.routed_experts, h) + bf16(1, h))
        # shared expert（FP8）。
        total += self.num_layers * (2 * fp8(self.shared_intermediate, h) + fp8(h, self.shared_intermediate))
        for kind in self.layer_types:
            if kind == _GDN_TYPE:
                total += fp8(h, value)  # out_proj
                total += fp8(channels, h) + fp8(value, h)  # in_proj_qkv（FP8）・in_proj_z（変種で FP8）
                total += 2 * bf16(self.gdn_value_heads, h)  # in_proj_a/b（BF16）
                total += 2 * bf16(self.gdn_value_heads) + bf16(self.gdn_value_dim) + bf16(channels, 1, self.gdn_conv_kernel)
            else:
                total += fp8(2 * q_width, h) + 2 * fp8(self.kv_heads * self.head_dim, h) + fp8(h, q_width)
                total += fp8((self.indexer_heads + 1) * self.indexer_head_dim, h)
                total += 2 * bf16(self.head_dim) + 2 * bf16(self.indexer_head_dim)
        if self.ple_layer_ids:
            # PLE の投影・norm・conv（BF16）と I64 配列（layer_multipliers・ngram のhead番地 offsets/vocab_sizes）。
            total += bf16(width, self.ple_embed_dim) + bf16(h, self.ple_embed_dim) + 3 * bf16(width)
            total += bf16(width, 1, self.ple_conv_kernel)
            total += 8 * (self.ngram_size + 2 * self.ngram_head_count)
        return (total - self.non_routed_nvfp4_saved_bytes()) if nvfp4 else total


def geometry_from_config(config: Mapping[str, Any]) -> Geometry:
    """model config（top-level に model_type と text_config）から Geometry を作る。欠けた key は拒否する。"""
    if config.get("model_type") != "qwen4_exp":
        raise GeometryError("model_type is not qwen4_exp")
    text = config.get("text_config")
    if not isinstance(text, Mapping):
        raise GeometryError("text_config is missing")
    num_layers = _int(text, "num_hidden_layers")
    layer_types = text.get("layer_types")
    if not isinstance(layer_types, list) or len(layer_types) != num_layers or any(type(t) is not str for t in layer_types):
        raise GeometryError("layer_types does not match num_hidden_layers")
    unknown = {t for t in layer_types} - (_QSA_TYPES | {_GDN_TYPE})
    if unknown:
        raise GeometryError(f"unknown layer_type: {sorted(unknown)}")
    ple_ids = text.get("ple_layer_ids", [])
    if not isinstance(ple_ids, list) or any(type(x) is not int for x in ple_ids):
        raise GeometryError("invalid ple_layer_ids")
    rope = text.get("rope_parameters")
    if not isinstance(rope, Mapping):
        raise GeometryError("rope_parameters is missing")
    return Geometry(
        hidden=_int(text, "hidden_size"),
        num_layers=num_layers,
        routed_experts=_int(text, "num_experts"),
        top_k=_int(text, "num_experts_per_tok"),
        moe_intermediate=_int(text, "moe_intermediate_size"),
        shared_intermediate=_int(text, "shared_expert_intermediate_size"),
        query_heads=_int(text, "num_attention_heads"),
        kv_heads=_int(text, "num_key_value_heads"),
        head_dim=_int(text, "head_dim"),
        layer_types=tuple(layer_types),
        gdn_key_heads=_int(text, "linear_num_key_heads"),
        gdn_value_heads=_int(text, "linear_num_value_heads"),
        gdn_key_dim=_int(text, "linear_key_head_dim"),
        gdn_value_dim=_int(text, "linear_value_head_dim"),
        gdn_conv_kernel=_int(text, "linear_conv_kernel_dim"),
        indexer_heads=_int(text, "indexer_n_heads"),
        indexer_head_dim=_int(text, "indexer_head_dim"),
        indexer_compress_ratio=_int(text, "indexer_compress_ratio"),
        hc_count=_int(text, "hc_count"),
        hc_lowrank=_int(text, "hc_lowrank"),
        ngram_size=_int(text, "ngram_size"),
        heads_per_ngram=_int(text, "heads_per_ngram"),
        ple_embed_dim=_int(text, "ple_embed_dim"),
        ple_conv_kernel=_int(text, "ple_conv_kernel_size"),
        ple_layer_ids=tuple(ple_ids),
        vocab_size=_int(text, "vocab_size"),
        ngram_base=_int(text, "ngram_vocab_size_base"),
        vocab_divisor=_int(text, "make_ngram_vocab_size_divisible_by"),
    )


@dataclass(frozen=True)
class MemoryItem:
    """内訳の1行。declared は設定上の配置（gpu/cpu/nvme）、location はユニファイド時に unified へ写した先。"""

    name: str
    declared: Literal["gpu", "cpu", "nvme"]
    location: Location
    bytes: int
    alias_of: str | None = None


@dataclass(frozen=True)
class Constraint:
    """容量の検査1本。used が capacity を超えたら BLOCK。"""

    name: str
    used: int
    capacity: int

    @property
    def ok(self) -> bool:
        """使用量が容量以下か。"""
        return self.used <= self.capacity


@dataclass(frozen=True)
class MemoryPlan:
    """内訳・容量・判定。長さや配置は変更しない（入力の settings をそのまま使う）。"""

    settings: VtrinoSettings
    geometry: Geometry
    hardware: HardwareInfo
    items: tuple[MemoryItem, ...]
    constraints: tuple[Constraint, ...]
    warnings: tuple[str, ...]

    @property
    def logical_pool_bytes(self) -> int:
        """物理cacheとは独立した論理pool全体の配布bytes。"""
        return self.settings.p2t_budget_slots * self.geometry.expert_nvfp4_bytes

    @property
    def resident_pool_slots(self) -> int:
        """物理常駐枠に入る完全なexpert数。論理budgetは変更しない。"""
        size = next(i.bytes for i in self.items if i.name == "prompt_pool")
        return size // self.geometry.expert_nvfp4_bytes

    @property
    def nvme_required_bytes(self) -> int:
        """NVMe上の重みpayload最低必要量。配布の別copyやfilesystem余裕は別途必要。"""
        return sum(i.bytes for i in self.items if i.location == "nvme")

    @property
    def fits(self) -> bool:
        """全ての容量検査が通るか。"""
        return all(c.ok for c in self.constraints)


def _location(declared: Literal["gpu", "cpu", "nvme"], unified: bool) -> Location:
    """設定の配置を容量の場所へ写す。ユニファイドでは gpu/cpu とも同じ unified 容量になる。"""
    if unified and declared in ("gpu", "cpu"):
        return "unified"
    return declared


def target_geometry() -> Geometry:
    """配布metadataの固定対象寸法。重みやローカルconfigを読まず設計式の入力を返す。"""
    return Geometry(
        hidden=2560, num_layers=48, routed_experts=512, top_k=10, moe_intermediate=640, shared_intermediate=640,
        query_heads=24, kv_heads=2, head_dim=256,
        layer_types=tuple((["linear_attention"] * 3 + ["full_attention"]) * 12),
        gdn_key_heads=16, gdn_value_heads=48, gdn_key_dim=128, gdn_value_dim=128, gdn_conv_kernel=4,
        indexer_heads=4, indexer_head_dim=128, indexer_compress_ratio=4,
        hc_count=4, hc_lowrank=320, ngram_size=3, heads_per_ngram=8, ple_embed_dim=2560,
        ple_conv_kernel=4, ple_layer_ids=(2,), vocab_size=248320, ngram_base=20000000, vocab_divisor=128,
    )


def _capacity_constraints(
    settings: VtrinoSettings, hw: HardwareInfo, items: tuple[MemoryItem, ...],
) -> list[Constraint]:
    """搭載容量と現在の利用可能量を区別し、OS/driver reserveを二重に引かない。"""
    unified = hw.unified
    host_location = "unified" if unified else "cpu"
    host_used = sum(i.bytes for i in items if i.location == host_location)
    os_reserve = sum(i.bytes for i in items if i.name == "os_reserve")  # effective_os_reserve の値（E-H19 5）
    result = [Constraint("unified RAM (total)" if unified else "cpu RAM (total)", host_used,
                         unified_capacity(hw) if unified else hw.host_ram_bytes)]
    if hw.host_available_bytes is not None:
        result.append(Constraint("RAM available (excluding OS reserve)", max(0, host_used - os_reserve),
                                 hw.host_available_bytes))
    if unified:
        # 実行時free量が与えられた場合もOS予備枠と重ねて減算しない。
        result.append(Constraint("unified available (excluding OS reserve)", max(0, host_used - os_reserve),
                                 hw.gpu_free_bytes))
        metal_used = sum(i.bytes for i in items if i.declared == "gpu")
        if hw.metal_working_set_bytes is not None:
            result.append(Constraint("Metal recommended working set", metal_used, hw.metal_working_set_bytes))
        result.append(Constraint("GPU-side configured limit", metal_used,
                                 int(unified_capacity(hw) * settings.gpu_memory_utilization)))
    else:
        gpu_used = sum(i.bytes for i in items if i.location == "gpu")
        result.extend((Constraint("gpu VRAM (total×util)", gpu_used,
                                  int(hw.gpu_total_bytes * settings.gpu_memory_utilization)),
                       Constraint("gpu available (excluding driver reserve)", max(0, gpu_used - settings.driver_reserve_bytes),
                                  hw.gpu_free_bytes)))
    nvme_used = sum(i.bytes for i in items if i.location == "nvme")
    if nvme_used and hw.nvme_capacity_known:
        result.append(Constraint("nvme (free; minimum weight payload)", nvme_used, hw.nvme_free_bytes))
    return result


# E-H19 5: OS の分の目安（実機の照会が無い設計の target 用。2026-12 時点の一般的な値の推定で、実測ではない。測定の日に確かめる）。
OS_RESERVE_LINUX = 2 * GiB  # NVIDIA の構成（Linux のデスクトップ）
OS_RESERVE_MACOS = 4 * GiB  # Apple（macOS）
RUNTIME_RESERVE_MARGIN = 1 * GiB  # 実測の時に残す余裕


def effective_os_reserve(settings: VtrinoSettings, hw: HardwareInfo) -> int:
    """OS（と他のアプリ）の分。明示の設定 > 実機の「今使える RAM」から（installed − available ＋ 余裕）> OS ごとの目安。"""
    if "os_reserve_bytes" in settings.model_fields_set:
        return settings.os_reserve_bytes
    if hw.host_available_bytes is not None:
        installed = unified_capacity(hw) if hw.unified else hw.host_ram_bytes
        return max(0, installed - hw.host_available_bytes) + RUNTIME_RESERVE_MARGIN
    return OS_RESERVE_MACOS if hw.unified else OS_RESERVE_LINUX


def compute_plan(settings: VtrinoSettings, geometry: Geometry, hw: HardwareInfo, *,
                 execution: ResolvedExecutionPlan | None = None,
                 non_routed_nvfp4: bool = False) -> MemoryPlan:
    """配置別の理論peakを計算する。backend実行可否の検査や設定の縮小をしない。"""
    s, g = settings, geometry
    resolved = ResolvedExecutionPlan.from_settings(s) if execution is None else execution
    if (resolved.policy != s.dynamic_policy or resolved.budget != s.p2t_budget_slots
            or resolved.speculative_block != (0 if s.speculative_block == 1 else s.speculative_block) or resolved.max_total_tokens != s.max_total_tokens
            or resolved.max_output_tokens != s.max_output_tokens or resolved.prefill_chunk_tokens != s.prefill_chunk_tokens):
        raise BlockError("BLOCK capacity settings and resolved execution plan mismatch")
    apple = s.backend == "mlx"
    rows: list[MemoryItem] = []

    def add(name: str, declared: Literal["gpu", "cpu", "nvme"], size: int) -> None:
        """同じ物理容量へ配置を写し、aliasの仮定を入れずに計上する。"""
        rows.append(MemoryItem(name, declared, _location(declared, hw.unified), size))

    expert = g.expert_nvfp4_bytes
    logical = s.p2t_budget_slots * expert
    resident = s.pool_resident_bytes if s.pool_resident_bytes is not None else logical
    os_reserve = effective_os_reserve(s, hw)
    add("os_reserve", "cpu", os_reserve)
    # embedding は行だけ引く host の表で、loader が file の memmap で開く（E-H19）。RAM には引いた行の page cache だけが載り、
    # OS が回収できるので、容量は NVMe 側（file の payload）に数える。Metal の上限にも数えない。
    add("embedding (memmap)", "nvme", g.embedding_bytes)
    add("non_routed", "gpu", g.non_routed_bytes(nvfp4=non_routed_nvfp4) - g.embedding_bytes)
    pool_place: Literal["gpu", "cpu"] = "gpu" if s.prompt_pool in ("streamed", "gpu") else "cpu"
    if s.p2t_gpu_slots > 0:
        # 2 段 cache（E-H8）: GPU 段の slot は GPU、残り（RAM 段）は既存の置き場（prompt_pool）。合計は論理 slot 数。
        add("prompt_pool_gpu", "gpu", s.p2t_gpu_slots * expert)
        add("prompt_pool", pool_place, resident - s.p2t_gpu_slots * expert)
    else:
        add("prompt_pool", pool_place, resident)
    add("expert_cache", "gpu", s.pool_gpu_cache_bytes)
    add("routed_all", s.routed_all, g.num_layers * g.routed_experts * expert)
    add("ngram", s.ngram, g.ngram_bytes)
    kv_per_token = g.kv_bytes_per_token(kv_mode=s.kv_mode)
    kv_bytes = s.max_total_tokens * s.max_num_seqs * kv_per_token
    if s.kv_placement == "ram_pinned":
        gpu_tokens = min(s.max_total_tokens * s.max_num_seqs, s.kv_gpu_budget_bytes // kv_per_token) if kv_per_token else 0
        add("kv", "cpu", kv_bytes - gpu_tokens * kv_per_token)
        if gpu_tokens:
            add("kv_gpu", "gpu", gpu_tokens * kv_per_token)
    else:
        add("kv", "gpu", kv_bytes)
    add("kv_indexer", "gpu", s.max_num_seqs * g.indexer_bytes(s.max_total_tokens))
    add("gdn_state", "gpu", s.max_num_seqs * g.gdn_state_bytes_per_request())
    # 会話の boundary 1 個分（E-H15-3b 段c、設計 §5.2）: 長さ・小状態・tail のコピーだけ。KV の全量コピーは持たない。
    #   G（GDN 再帰・畳込み）＋P（PLE 畳込み）＋I（indexer の最大 tail）＋T（投機時の tap 窓）を GPU 側、M（pool mass）＋A（Python 構造）を CPU 側へ計上する。
    #   置き場は旧式と同じ規則（ram_pinned は RAM、その他は GPU・unified）。terminal は live の照合だけで payload を持たない。
    #   2 個ぶん（境界と終端）の旧式は廃止した。KV の live の塊は既存の kv / kv_indexer 項目で計上する。
    boundary_gpu = g.conversation_boundary_gpu_bytes(speculative=resolved.speculative_block > 0, window=s.drafter_window_rows)
    boundary_cpu = g.conversation_boundary_cpu_bytes()
    # E-H19 7: ram_pinned（kv_host）でも、boundary の小状態（GDN・PLE・indexer の tail・tap）は device に置く（KV の code だけが host）
    snap_place: Literal["gpu", "cpu"] = "gpu"
    add("conversation_boundary", snap_place, boundary_gpu)
    add("conversation_boundary_host", "cpu", boundary_cpu)
    add("router (P1s prefill + D1 decode)", "cpu", s.router_reserve_bytes)
    if apple:
        # MLX の drafter は線形を BF16 で常駐し、codebook を host に持つ（E-H19。NVFP4 の file の大きさとは違う）
        from vtrino_engine.dist.drafter_layout import production_drafter_mlx_bytes

        metal_bytes, host_bytes = production_drafter_mlx_bytes()
        add("drafter", "gpu", metal_bytes)
        add("drafter_codebooks", "cpu", host_bytes)
    else:
        add("drafter", "gpu", s.drafter_reserve_bytes)
    # DFlash2（E-F4）: 検証 block の予備の物理 slot（(token_cap + 48) × B 個の expert）と、drafter の tap 窓（window × 5 層 × hidden × BF16）。
    # offもdecodeの検証B1を使う。予備は容量Cとは別のNVFP4物理slot。
    # 予備は動的 cache と同じ物理 slot の集合から取る（E-F2c の対応表）ので、置き場は prompt_pool と同じ（RAM に cache を置く
    # 構成では予備も RAM）。GPU に固定すると 8GB 構成で過大に BLOCK する。
    # decodeも検証B1を通るためoffでも予備を計上する。実配置の資格は別gate。
    add("verify_reserve", pool_place, resolved.reserve_slots * expert)
    if resolved.speculative_block > 0:
        add("drafter_tap_window", "gpu", s.drafter_window_rows * len(DRAFTER_TAP_LAYERS) * g.hidden * 2)
    # NVMe cacheのpayload/metadata/gatherを分離し、設計枠を超える指定は独立制約で拒否する。
    ngram_required = 0
    if g.ple_layer_ids and s.ngram != "gpu":
        count = s.ngram_prefetch_tokens * g.ngram_head_count
        add("ngram_gpu_staging", "gpu", s.ngram_prefetch_tokens * g.ple_embed_dim + count * 8)
        if s.ngram == "nvme":
            width = g.ple_embed_dim // g.ngram_head_count
            host_staging = 4 * count * width + count * 256
            metadata = (s.ngram_cache_bytes // width) * 256
            ngram_required = s.ngram_cache_bytes + metadata + host_staging
            add("ngram_cache", "cpu", s.ngram_cache_bytes)
            add("ngram_cache_metadata", "cpu", metadata)
            add("ngram_host_staging", "cpu", host_staging)
            add("ngram_cache_headroom", "cpu", max(0, s.ngram_memory_budget_bytes - ngram_required))
            add("ngram_os_page_cache", "cpu", s.ngram_os_cache_reserve_bytes)
    add("io_pinned_staging", "gpu" if apple else "cpu", s.io_staging_bytes)
    add("cpu_tile", "cpu", s.cpu_tile_bytes)
    add("checkpoint_state", "gpu" if apple else "cpu", s.checkpoint_reserve_bytes)
    # 小さなN-gram gather bufferもworkspace枠内に予約する。二重計上はしない。
    staging = sum(i.bytes for i in rows if i.name == "ngram_gpu_staging")
    workspace = round(s.workspace_reserve_gib * GiB)
    add("workspace_graph", "gpu", max(0, workspace - staging))
    add("driver_reserve", "gpu", s.driver_reserve_bytes)
    add("repack_alignment", "gpu", s.repack_reserve_bytes)
    add("file_cache", "cpu", s.file_cache_reserve_bytes)
    add("extra_reserve", "cpu", s.extra_reserve_bytes)
    add("host_reserve", "cpu", round(s.host_reserve_gib * GiB))
    items = tuple(rows)
    constraints = _capacity_constraints(s, hw, items)
    constraints.extend((Constraint("N-gram bounded cache/metadata/staging", ngram_required, s.ngram_memory_budget_bytes),
                        Constraint("N-gram staging inside workspace", staging, workspace)))
    if s.prompt_pool != "streamed":
        constraints.append(Constraint("the resident pool holds the full logical pool (except streamed)", logical, resident))
    if s.kv_placement == "unified" and not hw.unified:
        constraints.append(Constraint("kv_placement=unified requires shared memory", 1, 0))
    if apple and not hw.unified:
        constraints.append(Constraint("MLX placement requires shared memory", 1, 0))
    warnings = [
        "theoretical capacity from metadata dimensions only. Workspace, repack, CPU tile, and MLX transient peak are not measured. Judged separately from backend executability",
        f"placement: routed_all={s.routed_all}, N-gram={s.ngram}. Page cache is managed by the OS; planned headroom is not a hard limit",
        f"KV uses kv_mode={s.kv_mode} storage formula; the indexer keeps compressed keys plus an incomplete block. Full raw key history or duplicating the whole cache is not allowed",
    ]
    if hw.host_available_bytes is None:
        warnings.append("RAM available not obtained. Theoretical judgment from installed capacity and OS reserve only")
    if apple and hw.metal_working_set_bytes is None:
        warnings.append("Metal recommended working set not obtained. Runtime limit query not yet done")
    if not hw.nvme_capacity_known:
        warnings.append("NVMe free space not specified. nvme_required_bytes is the minimum weight payload requirement and is excluded from the capacity PASS")
    return MemoryPlan(s, g, hw, items, tuple(constraints), tuple(warnings))


_RECOMMENDED_RAM_BYTES = 31 * 10**9
_RECOMMENDED_VRAM_BYTES = 11_800_000_000
_TIGHT_RAM_HEADROOM_BYTES = 4 * GiB
_TIGHT_VRAM_HEADROOM_BYTES = GiB
_TIGHT_METAL_HEADROOM_BYTES = int(1.5 * GiB)
_DOWNLOAD_MARGIN_BYTES = 5 * GiB  # ~5.4 GB headroom above the ~125.7 GB distribution (~131 GB total required)


def required_download_bytes(geometry: Geometry, *, router_reserve_bytes: int = 119_975_680 + 51_806_400) -> int:
    """Minimum free disk space required to download the full model distribution (+ staging headroom)."""
    routed = geometry.num_layers * geometry.routed_experts * geometry.expert_nvfp4_bytes
    payload = geometry.non_routed_bytes() + routed + geometry.ngram_bytes + PRODUCTION_DRAFTER_NVFP4_BYTES + router_reserve_bytes
    return payload + _DOWNLOAD_MARGIN_BYTES


def adjust_plan_for_gpu_slots(plan: MemoryPlan, gpu_slots: int) -> MemoryPlan:
    """Credit host RAM freed by GPU-resident expert slots (`DeviceSlotMirror(..., release_host=True)`).

    Discrete CUDA GPUs hold up to `gpu_slots` dynamic pool/reserve experts in VRAM instead of CPU RAM.
    GPU VRAM constraints stay at the conservative base plan (blocking <12 GB cards that cannot hold
    non-routed + runtime workspace), while CPU RAM constraints reflect the actual host-resident portion.
    """
    if plan.hardware.unified or gpu_slots <= plan.settings.p2t_gpu_slots:
        return plan
    expert = plan.geometry.expert_nvfp4_bytes
    reserve_bytes = sum(i.bytes for i in plan.items if i.name == "verify_reserve")
    total_slots = plan.settings.p2t_budget_slots + (reserve_bytes // expert if expert else 0)
    effective = min(gpu_slots, total_slots)
    extra = max(0, effective - plan.settings.p2t_gpu_slots)
    if extra == 0:
        return plan
    moved = extra * expert
    cpu_names = frozenset({"cpu RAM (total)", "RAM available (excluding OS reserve)"})
    adjusted = tuple(
        Constraint(c.name, max(0, c.used - moved), c.capacity) if c.name in cpu_names else c
        for c in plan.constraints
    )
    return replace(plan, constraints=adjusted)


def hardware_warnings(plan: MemoryPlan) -> tuple[str, ...]:
    """Return user-facing startup warnings when capacity passes with tight memory or below-recommended specs."""
    hw = plan.hardware
    msgs: list[str] = []
    if hw.unified:
        ram_constraints = [c for c in plan.constraints if c.name in ("unified RAM (total)", "RAM available (excluding OS reserve)")]
        ram_headroom = min((c.capacity - c.used for c in ram_constraints), default=None)
        metal = next((c for c in plan.constraints if c.name == "Metal recommended working set"), None)
        if hw.host_ram_bytes < _RECOMMENDED_RAM_BYTES:
            msgs.append(
                f"WARNING: unified memory is {hw.host_ram_bytes / GiB:.1f} GiB "
                "(32 GB+ recommended for Vtrino-V1-Flash). Heavy swapping or OOM is likely."
            )
        elif ram_headroom is not None and ram_headroom < _TIGHT_RAM_HEADROOM_BYTES:
            if hw.host_available_bytes is not None:
                avail_c = next((c for c in plan.constraints if c.name == "RAM available (excluding OS reserve)"), None)
                planned_gib = (avail_c.used / GiB) if avail_c is not None else 0.0
                msgs.append(
                    f"WARNING: tight unified memory headroom on {hw.host_ram_bytes / GiB:.0f} GiB Mac "
                    f"({hw.host_available_bytes / GiB:.1f} GiB available vs {planned_gib:.1f} GiB planned). "
                    "Close heavy applications to avoid macOS swap and slowdown."
                )
            else:
                msgs.append(
                    f"WARNING: tight unified memory headroom on {hw.host_ram_bytes / GiB:.0f} GiB Mac "
                    f"({ram_headroom / GiB:.1f} GiB remaining). Close heavy applications to avoid macOS swap."
                )
        elif metal is not None and (metal.capacity - metal.used) < _TIGHT_METAL_HEADROOM_BYTES:
            msgs.append(
                f"WARNING: Metal working set headroom is tight "
                f"({metal.used / GiB:.1f} / {metal.capacity / GiB:.1f} GiB). "
                "Close heavy GPU/browser apps to avoid memory pressure."
            )
        return tuple(msgs)

    ram_constraints = [c for c in plan.constraints if c.name in ("cpu RAM (total)", "RAM available (excluding OS reserve)")]
    ram_headroom = min((c.capacity - c.used for c in ram_constraints), default=None)
    if hw.host_ram_bytes < _RECOMMENDED_RAM_BYTES:
        msgs.append(
            f"WARNING: system RAM is {hw.host_ram_bytes / GiB:.1f} GiB "
            "(32 GB+ recommended for Vtrino-V1-Flash). Close heavy applications to avoid swapping "
            "or reduced N-gram/PLE caching."
        )
    elif ram_headroom is not None and ram_headroom < _TIGHT_RAM_HEADROOM_BYTES:
        msgs.append(
            f"WARNING: tight available system RAM ({ram_headroom / GiB:.1f} GiB headroom). "
            "Close heavy applications to avoid swapping during inference."
        )
    gpu_avail = next((c for c in plan.constraints if c.name == "gpu available (excluding driver reserve)"), None)
    if hw.gpu_total_bytes < _RECOMMENDED_VRAM_BYTES:
        msgs.append(
            f"WARNING: GPU VRAM is {hw.gpu_total_bytes / GiB:.1f} GiB "
            "(12 GB+ recommended for Vtrino-V1-Flash). Fewer experts will fit on GPU, reducing decode speed."
        )
    elif gpu_avail is not None and (gpu_avail.capacity - gpu_avail.used) < _TIGHT_VRAM_HEADROOM_BYTES:
        msgs.append(
            f"WARNING: tight free GPU VRAM ({(gpu_avail.capacity - gpu_avail.used) / GiB:.1f} GiB headroom). "
            "Close other GPU applications to prevent CUDA OOM."
        )
    return tuple(msgs)


def require_fits(plan: MemoryPlan) -> None:
    """容量を超えたら内訳付きで BLOCK する。長さ・配置は変えない。"""
    if plan.fits:
        return
    hw = plan.hardware
    lines = ["BLOCK insufficient memory at startup (configuration not changed)"]
    if hw.unified:
        ram_fail = any(
            not c.ok for c in plan.constraints
            if c.name in ("unified RAM (total)", "RAM available (excluding OS reserve)", "unified available (excluding OS reserve)")
        )
        if ram_fail and hw.host_ram_bytes < _RECOMMENDED_RAM_BYTES:
            lines.append(
                f"  Apple Silicon requires at least 32 GB unified memory for Vtrino-V1-Flash "
                f"(detected {hw.host_ram_bytes / GiB:.1f} GiB)."
            )
        elif ram_fail and hw.host_available_bytes is not None:
            lines.append(
                f"  Not enough available unified memory right now "
                f"({hw.host_available_bytes / GiB:.1f} GiB available out of {hw.host_ram_bytes / GiB:.1f} GiB installed). "
                "Close heavy applications and retry."
            )
    else:
        gpu_fail = any(
            not c.ok for c in plan.constraints
            if c.name in ("gpu VRAM (total×util)", "gpu available (excluding driver reserve)")
        )
        cpu_fail = any(
            not c.ok for c in plan.constraints
            if c.name in ("cpu RAM (total)", "RAM available (excluding OS reserve)")
        )
        if gpu_fail:
            lines.append(
                f"  NVIDIA CUDA requires at least 12 GB GPU VRAM for Vtrino-V1-Flash "
                f"(detected {hw.gpu_total_bytes / GiB:.1f} GiB total, {hw.gpu_free_bytes / GiB:.1f} GiB free)."
            )
            if hw.gpu_total_bytes >= int(7.5 * GiB):
                lines.append(
                    "  On 8 GB VRAM GPUs (with 32 GB+ system RAM), pass `--non-routed-nvfp4` "
                    "to reduce dense VRAM by ~1.45 GiB."
                )
        if cpu_fail:
            if hw.host_ram_bytes < _RECOMMENDED_RAM_BYTES:
                lines.append(
                    f"  Insufficient system RAM (detected {hw.host_ram_bytes / GiB:.1f} GiB total; "
                    "32 GB+ system RAM recommended with 12 GB+ VRAM)."
                )
            elif hw.host_available_bytes is not None:
                lines.append(
                    f"  Not enough available system RAM right now "
                    f"({hw.host_available_bytes / GiB:.1f} GiB available out of {hw.host_ram_bytes / GiB:.1f} GiB installed). "
                    "Close heavy applications and retry."
                )
    metal = next((c for c in plan.constraints if c.name == "Metal recommended working set"), None)
    if metal is not None and not metal.ok:
        need_mb = -(-(metal.used + GiB) // 2**20)  # 使用量＋1 GiB の余裕（MiB、切上げ）
        if need_mb * 2**20 < hw.host_ram_bytes:
            lines.append(
                f"  Metal limit is insufficient (used {metal.used / GiB:.2f} GiB / limit {metal.capacity / GiB:.2f} GiB). "
                f"To raise the limit manually: sudo sysctl iogpu.wired_limit_mb={need_mb} "
                "(reverts on reboot; reduces memory available to the OS and other apps. The engine does not change it automatically)"
            )
            if plan.settings.pool_resident_all:
                lines.append(
                    "  or stop keeping the whole pool resident "
                    "(pool_resident_all=false for partial residency; non-resident parts are read from NVMe)"
                )
    for c in plan.constraints:
        mark = "OK" if c.ok else "exceeds"
        lines.append(f"  [{mark}] {c.name}: used {c.used / GiB:.2f} GiB / capacity {c.capacity / GiB:.2f} GiB")
    for item in plan.items:
        alias = f" (shared with {item.alias_of})" if item.alias_of else ""
        lines.append(f"    - {item.name} ({item.location}): {item.bytes / GiB:.2f} GiB{alias}")
    raise BlockError("\n".join(lines))
