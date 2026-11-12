"""vLLM 0.31.0 Qwen4Exp の構築式からcheckpoint集合を導出する。

最終リリースの配布形式は「回復学習 step 155（identity なし）の LoRA マージ＋dense FP8 変種」（2026-11-11 決定）。
精度の正本は Vtrino-V1-Flash `gb2_recovery_precision.precision`（基準表）と `gb2_dense_fp8_variant`（変種）。
配布は評価 snapshot と同じ FP8 code・BF16 scale をそのまま保存し、復元値が評価値（exact BF16）と bit 一致する。
"""
from __future__ import annotations

import copy
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from vtrino_engine.errors import BlockError

BYTES = {"BF16": 2, "F8_E4M3": 1, "F32": 4, "F64": 8, "I64": 8, "U8": 1}
PREFIX = "model.language_model."
# dense FP8 変種の成分（正本 `gb2_dense_fp8_variant.COMPONENTS` と同じ集合）。
DENSE_FP8_COMPONENTS: tuple[str, ...] = ("lm_head", "in_proj_z", "hc_low_rank")
# 128 整列の検査（ModelOpt block-FP8 の入力幅）を免除する engine 専用 FP8。vLLM の linear ではない（HC mixer）。
ENGINE_ONLY_COMPONENTS = frozenset({"hc_low_rank"})
_LAYER = re.compile(r"model\.language_model\.layers\.\d+\.(.+)")
_HC_LOW_RANK = re.compile(r"(attn|mlp)_hyper_connection\.(input_mix_weight_down|input_mix_weight_up)\.weight")
_TOP_HC_LOW_RANK = ("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
                    "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight")


@dataclass(frozen=True)
class TensorSpec:
    """pickle非依存の物理tensor契約。"""

    dtype: str
    shape: tuple[int, ...]

    @property
    def size(self) -> int:
        """保存payloadのbyte数を返す。"""
        return math.prod(self.shape) * BYTES[self.dtype]


def positive(t: dict[str, Any], key: str) -> int:
    """欠測とboolを含む不正寸法を拒否する。"""
    v = t.get(key)
    if type(v) is not int or not 0 < v <= 2**40:
        raise BlockError(f"invalid positive-integer dimension in config: {key}")
    return v


def text(config: dict[str, Any]) -> dict[str, Any]:
    """実装が扱えるtext-only構造だけを受け付ける。"""
    t = config.get("text_config")
    if config.get("model_type") != "qwen4_exp" or not isinstance(t, dict):
        raise BlockError("Qwen4Exp text_config is required")
    n = positive(t, "num_hidden_layers")
    if (n > 1024 or not isinstance(t.get("layer_types"), list) or len(t["layer_types"]) != n
            or any(v not in ("full_attention", "linear_attention") for v in t["layer_types"])):
        raise BlockError("layer_types missing, extra, or unknown structure")
    if (t.get("attention_bias") is not False or t.get("output_gate_type") != "sigmoid"
            or t.get("decoder_sparse_step", 1) != 1 or t.get("mlp_only_layers", []) != []
            or t.get("tie_word_embeddings", False) is not False or config.get("tie_word_embeddings", False) is not False
            or t.get("indexer_kv_heads") != 1):
        raise BlockError("unsupported bias/gate/sparse/tied/indexer structure")
    ids = t.get("ple_layer_ids")
    if not isinstance(ids, list) or len(ids) != 1 or type(ids[0]) is not int or not 1 <= ids[0] <= n:
        raise BlockError("PLE is specified with 1-based indexing for exactly one layer")
    if (positive(t, "num_experts") > 65536 or positive(t, "num_experts_per_tok") > t["num_experts"]
            or n * t["num_experts"] > 32768):
        raise BlockError("invalid expert count, top-k, or metadata limit")
    return t


def _prime(n: int) -> bool:
    """64bit整数の素数を決定的Miller–Rabinで判定する。"""
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        x = pow(a % n, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def ngram_heads(config: dict[str, Any]) -> tuple[list[int], list[int]]:
    """vLLM同様base以上の連続した素数とprefix和を作る。"""
    t = text(config)
    count = (positive(t, "ngram_size") - 1) * positive(t, "heads_per_ngram")
    if not 0 < count <= 1024:
        raise BlockError("N-gram head count out of range")
    candidate = positive(t, "ngram_vocab_size_base")
    sizes: list[int] = []
    offsets: list[int] = []
    for _ in range(count):
        while not _prime(candidate):
            candidate += 1
        offsets.append(sum(sizes))
        sizes.append(candidate)
        candidate += 1
    return sizes, offsets


def ngram_geometry(config: dict[str, Any]) -> tuple[str, int, int, int]:
    """実configの行数・幅・分割数・完全名を導出する。"""
    t = text(config)
    sizes, _ = ngram_heads(config)
    div = positive(t, "make_ngram_vocab_size_divisible_by")
    rows = (sum(sizes) + div - 1) // div * div
    dim = positive(t, "ple_embed_dim")
    parts = positive(t, "split_ngram_parts")
    if dim % len(sizes) or parts > rows:
        raise BlockError("invalid N-gram width or split count")
    key = f"{PREFIX}layers.{t['ple_layer_ids'][0] - 1}.ple.ple_embedding.ngram_embedding.weight"
    return key, rows, dim // len(sizes), parts


def _base(config: dict[str, Any]) -> dict[str, TensorSpec]:
    """融合前HF名のgeometryを構築する（visual/MTPは配布対象外）。"""
    t = text(config)
    h, c, r = (positive(t, k) for k in ("hidden_size", "hc_count", "hc_lowrank"))
    e, mid, shared = (positive(t, k) for k in ("num_experts", "moe_intermediate_size", "shared_expert_intermediate_size"))
    q, kv, d = (positive(t, k) for k in ("num_attention_heads", "num_key_value_heads", "head_dim"))
    out: dict[str, TensorSpec] = {}

    def add(name: str, shape: tuple[int, ...], dtype: str = "BF16") -> None:
        out[name] = TensorSpec(dtype, shape)

    for name in (PREFIX + "embed_tokens.weight", "lm_head.weight"):
        add(name, (positive(t, "vocab_size"), h))
    for name, shape in {"hc_norm.weight": (c*h,), "input_mix_weight_down.weight": (r, c*h),
                        "input_mix_weight_up.weight": (c*h, r)}.items():
        add(PREFIX + "hyper_connection_mixer." + name, shape)
    for layer, kind in enumerate(t["layer_types"]):
        p = f"{PREFIX}layers.{layer}."
        for hc in ("attn_hyper_connection", "mlp_hyper_connection"):
            for name, shape in {"hc_norm.weight": (c*h,), "input_mix_weight_down.weight": (r, c*h),
                                "input_mix_weight_up.weight": (c*h, r), "block_inject_weight.weight": (c, c*h)}.items():
                add(p + hc + "." + name, shape)
        add(p + "mlp.gate.weight", (e, h))
        add(p + "mlp.shared_expert_gate.weight", (1, h))
        for stem, size in [("mlp.shared_expert", shared)] + [(f"mlp.experts.{j}", mid) for j in range(e)]:
            for proj in ("gate", "up", "down"):
                add(p + f"{stem}.{proj}_proj.weight", (h, size) if proj == "down" else (size, h))
        if kind == "linear_attention":
            k = positive(t, "linear_num_key_heads") * positive(t, "linear_key_head_dim")
            v = positive(t, "linear_num_value_heads") * positive(t, "linear_value_head_dim")
            shapes = {"A_log": (t["linear_num_value_heads"],), "dt_bias": (t["linear_num_value_heads"],),
                      "norm.weight": (t["linear_value_head_dim"],), "conv1d.weight": (2*k+v, 1, positive(t, "linear_conv_kernel_dim")),
                      "in_proj_qkv.weight": (2*k+v, h), "in_proj_z.weight": (v, h),
                      "in_proj_a.weight": (t["linear_num_value_heads"], h),
                      "in_proj_b.weight": (t["linear_num_value_heads"], h), "out_proj.weight": (h, v)}
            for name, shape in shapes.items():
                add(p + "linear_attn." + name, shape)
        else:
            ix = positive(t, "indexer_head_dim")
            shapes = {"q_proj.weight": (2*q*d, h), "k_proj.weight": (kv*d, h), "v_proj.weight": (kv*d, h),
                      "o_proj.weight": (h, q*d), "q_norm.weight": (d,), "k_norm.weight": (d,),
                      "indexer.index_qk_proj.weight": ((positive(t, "indexer_n_heads") + 1)*ix, h),
                      "indexer.q_layernorm.weight": (ix,), "indexer.k_layernorm.weight": (ix,)}
            for name, shape in shapes.items():
                add(p + "self_attn." + name, shape)
    key, rows, width, parts = ngram_geometry(config)
    pre = key.removesuffix("ngram_embedding.weight")
    ple = pre.removesuffix("ple_embedding.")
    for name, shape in {"key_proj.weight": (c*h, t["ple_embed_dim"]), "value_proj.weight": (h, t["ple_embed_dim"]),
                        "norm_key.weight": (c*h,), "norm_query.weight": (c*h,), "norm_conv.weight": (c*h,),
                        "conv1d.weight": (c*h, 1, positive(t, "ple_conv_kernel_size"))}.items():
        add(ple + name, shape)
    for name, shape in {"layer_multipliers": (t["ngram_size"],), "ngram_heads_offsets": (len(ngram_heads(config)[0]),),
                        "ngram_heads_vocab_sizes": (len(ngram_heads(config)[0]),)}.items():
        add(pre + name, shape, "I64")
    add(pre + "ngram_embedding.weight_scale", (1,))
    chunk = (rows + parts - 1) // parts
    for part in range(parts):
        add(pre + f"ngram_embedding.shard_{part}.weight", (min(chunk, rows-part*chunk), width), "F8_E4M3")
    return out


def source_specs(config: dict[str, Any]) -> dict[str, TensorSpec]:
    """元FP8 checkpointのtext期待集合をconfigの除外表から求める。"""
    out = _base(config)
    qc = config.get("quantization_config", {})
    exclusions = qc.get("modules_to_not_convert")
    if exclusions is None:
        # toyでも量子化の既定を捏造せず、routedだけの明示的source契約を使う。
        exclusions = [n.removesuffix(".weight") for n in out if ".mlp.experts." not in n]
    if not isinstance(exclusions, list) or any(not isinstance(n, str) for n in exclusions):
        raise BlockError("invalid source quantization exclusion table")
    for name, spec in list(out.items()):
        if (spec.dtype == "BF16" and len(spec.shape) == 2 and name.endswith(".weight")
                and name.removesuffix(".weight") not in exclusions):
            out[name] = TensorSpec("F8_E4M3", spec.shape)
            out[name.removesuffix(".weight") + ".weight_scale_inv"] = TensorSpec("BF16", tuple((d+127)//128 for d in spec.shape))
    return out


def _fp8(name: str) -> bool:
    """基準の Recovery 公開物で FP8 の射影（精度表の FP8 行）を既知の名前から判定する。"""
    return any(name.endswith(v + ".weight") for v in (
        "linear_attn.in_proj_qkv", "linear_attn.out_proj", "self_attn.q_proj", "self_attn.k_proj",
        "self_attn.v_proj", "self_attn.o_proj", "self_attn.indexer.index_qk_proj",
        "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj"))


def normalize_components(values: Iterable[str]) -> tuple[str, ...]:
    """dense FP8 成分を既知・重複なし・昇順の tuple にする。空（変種なし）は許す。未知・重複・非文字列は BLOCK。"""
    items = list(values)
    if not all(isinstance(v, str) for v in items) or len(set(items)) != len(items) or set(items) - set(DENSE_FP8_COMPONENTS):
        raise BlockError("dense FP8 components must be a known set without duplicates")
    return tuple(sorted(items))


def dense_component(name: str) -> str | None:
    """tensor名を dense FP8 変種の成分へ対応づける（正本 `_component_of` と同じ規則）。対象外は None。"""
    if name == "lm_head.weight":
        return "lm_head"
    if name in _TOP_HC_LOW_RANK:
        return "hc_low_rank"
    match = _LAYER.fullmatch(name)
    if match is None:
        return None
    tail = match[1]
    if tail == "linear_attn.in_proj_z.weight":
        return "in_proj_z"
    if _HC_LOW_RANK.fullmatch(tail):
        return "hc_low_rank"
    return None


def is_fp8(name: str, components: tuple[str, ...] = ()) -> bool:
    """公開物で FP8（block128・BF16 scale）の tensor か。基準表の FP8 行か、指定した変種成分に属する。"""
    return _fp8(name) or dense_component(name) in components


def recovery_specs(config: dict[str, Any], components: tuple[str, ...] = ()) -> dict[str, TensorSpec]:
    """Recovery 公開物（入力）の期待集合。指定した変種成分は BF16 ではなく FP8＋BF16 scale。"""
    out = {n: s for n, s in _base(config).items() if ".mlp.experts." not in n and ".ngram" not in n}
    for name, spec in list(out.items()):
        if is_fp8(name, components):
            out[name] = TensorSpec("F8_E4M3", spec.shape)
            out[name.removesuffix(".weight") + ".weight_scale_inv"] = TensorSpec("BF16", tuple((d+127)//128 for d in spec.shape))
    return out


def routed_specs(config: dict[str, Any]) -> dict[str, TensorSpec]:
    """cache v2と同じNVFP4の3tensor/projectionを生成する。"""
    out: dict[str, TensorSpec] = {}
    for name, spec in _base(config).items():
        if ".mlp.experts." not in name:
            continue
        r, c = spec.shape
        if c % 16:
            raise BlockError("NVFP4 input width must be aligned to group16")
        out[name] = TensorSpec("U8", (r, c//2))
        out[name.removesuffix("weight") + "weight_scale"] = TensorSpec("F8_E4M3", (r, c//16))
        out[name.removesuffix("weight") + "weight_scale_2"] = TensorSpec("F32", (1,))
    return out


def _non_routed_output(config: dict[str, Any], components: tuple[str, ...]) -> dict[str, TensorSpec]:
    """routed・N-gram以外の配布出力。FP8 の scale は BF16 から ModelOpt 形の F32 へ厳密拡張する（値は変えない）。"""
    out: dict[str, TensorSpec] = {}
    for name, spec in recovery_specs(config, components).items():
        if name.endswith(".weight_scale_inv"):
            a, b = spec.shape
            out[name.removesuffix("_inv")] = TensorSpec("F32", (a, 1, b, 1))
        else:
            out[name] = spec
    return out


def output_specs(config: dict[str, Any], components: tuple[str, ...] = ()) -> dict[str, TensorSpec]:
    """配布形式の完全集合。runtime可否は別の必須gate（require_runtime）とする。"""
    out = _non_routed_output(config, components)
    out.update(routed_specs(config))
    key, rows, width, _ = ngram_geometry(config)
    out[key] = TensorSpec("F8_E4M3", (rows, width))
    out[key.removesuffix("weight") + "weight_scale"] = TensorSpec("F32", (1,))
    for name, spec in _base(config).items():
        if name.endswith(("ngram_heads_offsets", "ngram_heads_vocab_sizes")):
            out[name] = spec
    return out


# vLLM 0.31.0 の packed_modules_mapping（融合 group）は融合後の単一 parameter の dtype 統一を要求する。
# 自前 engine（vtrino-engine）では融合を使わないため、この検査は「既存 vLLM 互換を残す場合」の制約として残す。
def _fused_groups(config: dict[str, Any]) -> list[tuple[str, ...]]:
    """vLLM 0.31.0 の packed_modules_mapping（qwen4_exp/qwen3_5）が1 parameterへ融合する重み群。

    出典: `models/qwen4_exp/nvidia/model.py:644-656`、`model_executor/models/qwen3_5.py:224-227`。
    各 group の要素は同じ接頭辞を付けた完全名（`.weight` 付き）。
    """
    t = text(config)
    groups: list[tuple[str, ...]] = []
    for layer, kind in enumerate(t["layer_types"]):
        p = f"{PREFIX}layers.{layer}."
        if kind == "linear_attention":
            groups.append(tuple(p + "linear_attn." + m + ".weight" for m in ("in_proj_qkv", "in_proj_z")))
            groups.append(tuple(p + "linear_attn." + m + ".weight" for m in ("in_proj_b", "in_proj_a")))
        else:
            groups.append(tuple(p + "self_attn." + m + ".weight" for m in ("q_proj", "k_proj", "v_proj")))
        groups.append(tuple(p + "mlp.shared_expert." + m + ".weight" for m in ("gate_proj", "up_proj")))
    ple = f"{PREFIX}layers.{t['ple_layer_ids'][0] - 1}.ple."
    groups.append(tuple(ple + m + ".weight" for m in ("key_proj", "value_proj")))
    return groups


def precision_changes(config: dict[str, Any], components: tuple[str, ...] = ()) -> dict[str, Any]:
    """Recovery 公開物から配布出力への精度・形式の変更記録（manifest と verify の照合に使う）。

    値は変えない（FP8 code と BF16 scale の厳密な写し）。変わるのは scale の表現（BF16→F32、ModelOpt 形の4D）だけ。
    """
    rec = recovery_specs(config, components)
    out = _non_routed_output(config, components)
    fp8 = sorted(n for n, s in rec.items() if s.dtype == "F8_E4M3")
    before = sum(s.size for s in rec.values())
    after = sum(s.size for s in out.values())
    return {"recipe": "publication-fp8-passthrough-exact-bf16-v1", "dense_fp8_components": list(components),
            "fp8_tensors": fp8, "input_bytes": before, "output_bytes": after, "delta_bytes": after - before}


def check_fused_groups(out: dict[str, TensorSpec], config: dict[str, Any]) -> None:
    """出力集合の融合 group を検査する。欠け・dtype 混在は BLOCK（標準vLLMは単一 parameter）。"""
    for group in _fused_groups(config):
        present = [out.get(name) for name in group]
        if any(s is None for s in present):
            raise BlockError(f"missing member of fused group: {group[0]}")
        dtypes = sorted({s.dtype for s in present if s is not None})
        if len(dtypes) != 1:
            raise BlockError(f"mixed dtypes in fused group (standard vLLM uses a single parameter): {group[0]} {dtypes}")


def require_runtime(config: dict[str, Any], components: tuple[str, ...] = ()) -> None:
    """配布形式の互換制約を検査する。engine の実行資格ではない。

    - 融合 group の dtype 統一（vLLM 互換を残す場合の制約。engine 直読みでは必須ではない）。
    - ModelOpt block-FP8 の入力幅 128 整列（HC mixer は engine 専用 FP8のため免除、`ENGINE_ONLY_COMPONENTS`）。
    """
    check_fused_groups(output_specs(config, components), config)
    for name, spec in recovery_specs(config, components).items():
        if spec.dtype == "F8_E4M3" and spec.shape[1] % 128 and dense_component(name) not in ENGINE_ONLY_COMPONENTS:
            raise BlockError(f"ModelOpt block-FP8 input width not aligned to 128: {name}")


def runtime_config(config: dict[str, Any], components: tuple[str, ...] = ()) -> dict[str, Any]:
    """既存F形式のModelOpt来歴metadataとtext-only構成を返す。

    量子化対象は配布の FP8 射影（engine 専用の HC mixer を除く）。BF16 の線形層は quantized_layers に載せない。
    """
    require_runtime(config, components)
    out = copy.deepcopy(config)
    out["architectures"] = ["Qwen4ExpForCausalLM"]
    out["language_model_only"] = True
    out["text_config"]["ple_embedding_dtype"] = "float8_e4m3fn"
    layers: dict[str, Any] = {}
    for name, spec in _non_routed_output(config, components).items():
        if spec.dtype == "F8_E4M3" and dense_component(name) not in ENGINE_ONLY_COMPONENTS:
            layers[name.removesuffix(".weight")] = {"quant_algo": "FP8_PB_WO"}
    for name in routed_specs(config):
        if name.endswith(".weight"):
            layers[name.removesuffix(".weight")] = {"quant_algo": "W4A16_NVFP4", "group_size": 16}
    out["quantization_config"] = {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION",
                                  "group_size": 16, "kv_cache_quant_algo": None,
                                  "ignore": [], "quantized_layers": layers}
    return out
