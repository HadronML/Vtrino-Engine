"""起動時メモリ計算（式で内訳を出し、容量を超えたら内訳付きで BLOCK する）。

入力は公開 config.json の text_config 相当の dict だけ。寸法は定数で持たず、dict から式で作る。
式と既存実装の対応（Vtrino-V1-Flash、参照のみ）:
- 層構成・GDN/QSA の寸法: `src/vtrino/train/gb2_real_config.py` の `_layer_config` と `expected_shapes`
  （census と exact 照合する per-layer の tensor 集合。norm の tensor は含まれない）。
- layer_types: 公開値は `full_attention` と `qwen_sparse_attention` の2表記が見える（`configs/base/qwen3.8-flash-next-fp8.yaml`
  は後者、`gb2_real_config.py:_layer_config` は前者）。QSA はどちらも QSA として扱う（未解決の食い違い、report に記載）。
- routed expert の NVFP4: `src/vtrino/analysis/phase0.py:54-64`（PackedNVFP4: data=n/2、scale=FP8 per group16、
  テンソルごとの FP32 global）。1 expert = gate/up/down の3テンソル。
- N-gram 表: `src/vtrino/train/ga2_group.py:229-240`（ngram_head_sizes: base 以上の素数を (ngram-1)*heads_per_ngram 個）と
  `scripts/vastai/ga/ga2_group_cpu.py:68-69`（rows を vocab_divisor へ切上げ、width = ple_embed_dim / heads）。
  実表 51,200,245,760 B（technical_note/archive の WP6b 記録）と一致する値を test で固定。
- KV: `src/vtrino/analysis/phase0_kv_qdq.py:43-50`（group16、token/head ごとの FP32 global）と
  `src/vtrino/train/k7_kv_qdq.py`（K は正規化 FP8、層別 scale、V は NVFP4）。token/head の byte は
  K 256 + V 128 + scale 16 + global 4 = 404。QSA 12 層 × kv_heads 2 × 404 = 9,696 B/token。
- GDN 状態: recurrent は FP32（`mamba_ssm_dtype=float32`、`src/vtrino/analysis/phase0.py:316`）、
  conv 状態は長さ (conv_kernel−1) の BF16 と仮定（未確認）。

ユニファイド時の配置（設計）:
- vLLM の `gpu_memory_utilization`（既定 0.92、`config/cache.py:103`）は vLLM が確保する GPU 側の上限。
  本計算は重みと KV を含む GPU 側の合計を `min(total×util, free)` と比べる。
- KV は vLLM に `kv_cache_memory_bytes` で明示して渡す（`v1/worker/gpu_worker.py:590-600`: この指定時は
  vLLM が KV の profiling を省略する）。したがって KV を vLLM の実測と二重に数えない。ここで計算した
  KV bytes をそのまま渡す（渡す処理は後段の部品。本部品は計算値を出すだけ）。
- ユニファイドでは GPU と CPU の配置が同じ物理メモリを指す。location を `unified` として合計し、
  容量は `unified_capacity`（min(gpu_total, host_ram)、保守的な下限。実測で修正する）。さらに GPU 側の合計は
  `unified_capacity × gpu_memory_utilization` 以下とする。
- 作業領域・CUDA graph は未実測のため既定 0 GiB。出力に「未計測（0 として計算）」の警告を必ず出す。
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from vtrino_vllm.config import VtrinoSettings
from vtrino_vllm.errors import BlockError
from vtrino_vllm.hardware import GiB, HardwareInfo, is_unified, unified_capacity

Location = Literal["gpu", "cpu", "nvme", "unified"]

_KV_NVFP4_GLOBAL_BYTES = 4  # token/head あたりの V の FP32 global（phase0_kv_qdq.py:43-50）
_NVFP4_GROUP = 16
_NVFP4_GLOBAL_PER_TENSOR = 4  # PackedNVFP4.nbytes の +4（phase0.py:64）
_EXPERT_TENSORS = 3  # gate / up / down
_QSA_TYPES = frozenset({"full_attention", "qwen_sparse_attention"})
_GDN_TYPE = "linear_attention"


class GeometryError(ValueError):
    """config の寸法が欠ける・型が違う・矛盾する場合。推測で補わない。"""


def _int(text: Mapping[str, Any], key: str) -> int:
    """正の整数（bool 除く）を取り出す。"""
    value = text.get(key)
    if type(value) is not int or value <= 0:
        raise GeometryError(f"config の正整数が欠けている・不正: {key}={value!r}")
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
            raise GeometryError(f"未知の kv_mode: {kv_mode}")
        return self.qsa_layers * self.kv_heads * per_head

    def indexer_bytes_per_token(self) -> int:
        """QSA indexer の圧縮 key（BF16 と仮定、未確認）。compress_ratio 個の token で1 key。"""
        return self.qsa_layers * self.indexer_head_dim * 2 // self.indexer_compress_ratio

    def gdn_state_bytes_per_request(self) -> int:
        """GDN 1 request の状態: recurrent FP32 ＋ conv（conv_kernel−1 の BF16、仮定）。"""
        channels = 2 * self.gdn_key_heads * self.gdn_key_dim + self.gdn_value_heads * self.gdn_value_dim
        recurrent = self.gdn_value_heads * self.gdn_key_dim * self.gdn_value_dim * 4
        conv = channels * (self.gdn_conv_kernel - 1) * 2
        return self.gdn_layers * (recurrent + conv)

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

    def non_routed_bytes(self) -> int:
        """常駐 non-routed の配布 bytes（dist_contract の出力集合と一致させる）。

        精度は vtrino `gb2_recovery_precision.precision` の表と同じ。FP8 行列は1 byte/param に
        128×128 block の BF16 scale（2 byte）を足す。GDN の in_proj_qkv は学習後評価と同じ厳密 BF16 QDQ で
        保存するため BF16（scale は無し）。routed・N-gram は含まない（別項目）。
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

        # 常駐の埋め込み・head・最終 hyper connection（BF16）。
        total += 2 * bf16(self.vocab_size, h) + bf16(width) + bf16(self.hc_lowrank, width) + bf16(width, self.hc_lowrank)
        # 全層の hyper connection（attn/mlp の2系統、BF16）と MoE の gate（BF16）・shared gate（BF16）。
        per_hc = bf16(width) + bf16(self.hc_lowrank, width) + bf16(width, self.hc_lowrank) + bf16(self.hc_count, width)
        total += self.num_layers * (2 * per_hc + bf16(self.routed_experts, h) + bf16(1, h))
        # shared expert（FP8）。
        total += self.num_layers * (2 * fp8(self.shared_intermediate, h) + fp8(h, self.shared_intermediate))
        for kind in self.layer_types:
            if kind == _GDN_TYPE:
                total += fp8(h, value)  # out_proj
                total += bf16(channels, h) + bf16(value, h) + 2 * bf16(self.gdn_value_heads, h)  # qkv(BF16 QDQ)/z/a/b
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
        return total


def geometry_from_config(config: Mapping[str, Any]) -> Geometry:
    """model config（top-level に model_type と text_config）から Geometry を作る。欠けた key は拒否する。"""
    if config.get("model_type") != "qwen4_exp":
        raise GeometryError("model_type が qwen4_exp ではない")
    text = config.get("text_config")
    if not isinstance(text, Mapping):
        raise GeometryError("text_config が無い")
    num_layers = _int(text, "num_hidden_layers")
    layer_types = text.get("layer_types")
    if not isinstance(layer_types, list) or len(layer_types) != num_layers or any(type(t) is not str for t in layer_types):
        raise GeometryError("layer_types が num_hidden_layers と一致しない")
    unknown = {t for t in layer_types} - (_QSA_TYPES | {_GDN_TYPE})
    if unknown:
        raise GeometryError(f"未知の layer_type: {sorted(unknown)}")
    ple_ids = text.get("ple_layer_ids", [])
    if not isinstance(ple_ids, list) or any(type(x) is not int for x in ple_ids):
        raise GeometryError("ple_layer_ids が不正")
    rope = text.get("rope_parameters")
    if not isinstance(rope, Mapping):
        raise GeometryError("rope_parameters が無い")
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
    def fits(self) -> bool:
        """全ての容量検査が通るか。"""
        return all(c.ok for c in self.constraints)


def _location(declared: Literal["gpu", "cpu", "nvme"], unified: bool) -> Location:
    """設定の配置を容量の場所へ写す。ユニファイドでは gpu/cpu とも同じ unified 容量になる。"""
    if unified and declared in ("gpu", "cpu"):
        return "unified"
    return declared


def compute_plan(settings: VtrinoSettings, geometry: Geometry, hw: HardwareInfo) -> MemoryPlan:
    """場所別の内訳と容量検査を作る。BLOCK は require_fits が出す。"""
    unified = is_unified(hw)
    seqs = settings.max_num_seqs
    tokens = settings.max_total_tokens
    expert = geometry.expert_nvfp4_bytes
    rows: tuple[tuple[str, Literal["gpu", "cpu", "nvme"], int], ...] = (
        ("non_routed", "gpu", geometry.non_routed_bytes()),
        ("prompt_pool", settings.prompt_pool, settings.p2t_budget_slots * expert),
        ("routed_all", settings.routed_all, geometry.num_layers * geometry.routed_experts * expert),
        ("ngram", settings.ngram, geometry.ngram_bytes),
        ("kv", "gpu", tokens * seqs * geometry.kv_bytes_per_token(kv_mode=settings.kv_mode)),
        ("kv_indexer", "gpu", tokens * seqs * geometry.indexer_bytes_per_token()),
        ("gdn_state", "gpu", seqs * geometry.gdn_state_bytes_per_request()),
        ("workspace_graph", "gpu", round(settings.workspace_reserve_gib * GiB)),
        ("host_reserve", "cpu", round(settings.host_reserve_gib * GiB)),
    )
    if geometry.ple_layer_ids and settings.ngram != "gpu":
        count = settings.ngram_prefetch_tokens * geometry.ngram_head_count
        # 標準 UVA の出力 buffer＋hash IDs。NVMe も gather 出力と ID に同じ上限を使う。
        rows += (("ngram_gpu_staging", "gpu", settings.ngram_prefetch_tokens * geometry.ple_embed_dim + count * 8),)
        if settings.ngram == "nvme":
            width = geometry.ple_embed_dim // geometry.ngram_head_count
            rows += (
                ("ngram_host_staging", "cpu", 4 * count * width + count * 256),
                ("ngram_cache", "cpu", settings.ngram_cache_bytes),
                ("ngram_cache_metadata", "cpu", (settings.ngram_cache_bytes // width) * 256),
                ("ngram_os_page_cache", "cpu", settings.ngram_os_cache_reserve_bytes),
            )
    # ユニファイドで routed 全部がメモリ上にあれば、pool は同じ物理メモリの部分集合を指せる（zero-copy、
    # slot へ複写しない）。別コピーとして足すと二重計上になる。GPU 実機（GB10 等）での zero-copy 実行は未検証。
    pool_aliased = unified and settings.routed_all == "cpu" and settings.prompt_pool in ("gpu", "cpu")
    items = tuple(
        MemoryItem(name, declared, _location(declared, unified), 0, "routed_all")
        if name == "prompt_pool" and pool_aliased
        else MemoryItem(name, declared, _location(declared, unified), size)
        for name, declared, size in rows
    )
    constraints: list[Constraint] = []
    if unified:
        shared = unified_capacity(hw)
        all_bytes = sum(i.bytes for i in items if i.location == "unified")
        gpu_side = sum(i.bytes for i in items if i.declared == "gpu")
        constraints.append(Constraint("unified（GPU と CPU の共有、保守的な下限）", all_bytes, shared))
        constraints.append(Constraint("gpu 側の上限（unified × gpu_memory_utilization）", gpu_side,
                                      int(shared * settings.gpu_memory_utilization)))
    else:
        gpu_used = sum(i.bytes for i in items if i.location == "gpu")
        cpu_used = sum(i.bytes for i in items if i.location == "cpu")
        nvme_used = sum(i.bytes for i in items if i.location == "nvme")
        gpu_cap = min(int(hw.gpu_total_bytes * settings.gpu_memory_utilization), hw.gpu_free_bytes)
        constraints.append(Constraint("gpu（min(total×util, free)）", gpu_used, gpu_cap))
        constraints.append(Constraint("cpu RAM（host_ram）", cpu_used, hw.host_ram_bytes))
    nvme_used = sum(i.bytes for i in items if i.location == "nvme")
    if nvme_used:
        constraints.append(Constraint("nvme（free）", nvme_used, hw.nvme_free_bytes))
    warnings = ["workspace_graph と host_reserve は未実測（0 として計算）。実測後に設定へ反映する"] if (
        settings.workspace_reserve_gib == 0 and settings.host_reserve_gib == 0) else []
    if settings.ngram == "nvme":
        warnings.append("N-gram: OS page cache は OS 管理で強制上限なし。計画余裕と実使用量は別。Python metadata は行あたり256Bの見積もり、実測待ち")
    if pool_aliased:
        warnings.append("ユニファイド: prompt_pool は routed_all と同じ物理メモリを指す zero-copy として 0 計上（GPU 実機で未検証）")
    return MemoryPlan(settings, geometry, hw, items, tuple(constraints), tuple(warnings))


def require_fits(plan: MemoryPlan) -> None:
    """容量を超えたら内訳付きで BLOCK する。長さ・配置は変えない。"""
    if plan.fits:
        return
    lines = ["BLOCK 起動時メモリ不足（設定は変更していない）"]
    for c in plan.constraints:
        mark = "OK" if c.ok else "超過"
        lines.append(f"  [{mark}] {c.name}: 使用 {c.used / GiB:.2f} GiB / 容量 {c.capacity / GiB:.2f} GiB")
    for item in plan.items:
        alias = f"（{item.alias_of} と共有）" if item.alias_of else ""
        lines.append(f"    - {item.name} ({item.location}): {item.bytes / GiB:.2f} GiB{alias}")
    raise BlockError("\n".join(lines))
