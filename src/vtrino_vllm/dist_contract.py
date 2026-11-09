"""vLLM 0.31.0 Qwen4Exp の構築式からcheckpoint集合を導出する。"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

from vtrino_vllm.errors import BlockError

BYTES = {"BF16": 2, "F8_E4M3": 1, "F32": 4, "F64": 8, "I64": 8, "U8": 1}
PREFIX = "model.language_model."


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
        raise BlockError(f"configの正整数寸法が不正: {key}")
    return v


def text(config: dict[str, Any]) -> dict[str, Any]:
    """実装が扱えるtext-only構造だけを受け付ける。"""
    t = config.get("text_config")
    if config.get("model_type") != "qwen4_exp" or not isinstance(t, dict):
        raise BlockError("Qwen4Exp text_configが必要")
    n = positive(t, "num_hidden_layers")
    if (n > 1024 or not isinstance(t.get("layer_types"), list) or len(t["layer_types"]) != n
            or any(v not in ("full_attention", "linear_attention") for v in t["layer_types"])):
        raise BlockError("layer_typesの欠け・余り・未知構造")
    if (t.get("attention_bias") is not False or t.get("output_gate_type") != "sigmoid"
            or t.get("decoder_sparse_step", 1) != 1 or t.get("mlp_only_layers", []) != []
            or t.get("tie_word_embeddings", False) is not False or config.get("tie_word_embeddings", False) is not False
            or t.get("indexer_kv_heads") != 1):
        raise BlockError("未対応のbias/gate/sparse/tied/indexer構造")
    ids = t.get("ple_layer_ids")
    if not isinstance(ids, list) or len(ids) != 1 or type(ids[0]) is not int or not 1 <= ids[0] <= n:
        raise BlockError("PLEは1-basedで1層だけ指定する")
    if (positive(t, "num_experts") > 65536 or positive(t, "num_experts_per_tok") > t["num_experts"]
            or n * t["num_experts"] > 32768):
        raise BlockError("expert数/top-k/metadata上限が不正")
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
        raise BlockError("N-gram head数が範囲外")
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
        raise BlockError("N-gram幅/分割数が不正")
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
        raise BlockError("source量子化除外表が不正")
    for name, spec in list(out.items()):
        if (spec.dtype == "BF16" and len(spec.shape) == 2 and name.endswith(".weight")
                and name.removesuffix(".weight") not in exclusions):
            out[name] = TensorSpec("F8_E4M3", spec.shape)
            out[name.removesuffix(".weight") + ".weight_scale_inv"] = TensorSpec("BF16", tuple((d+127)//128 for d in spec.shape))
    return out


def _fp8(name: str) -> bool:
    """Recoveryの276対象policyを既知の射影名から判定する。"""
    return any(name.endswith(v + ".weight") for v in (
        "linear_attn.in_proj_qkv", "linear_attn.out_proj", "self_attn.q_proj", "self_attn.k_proj",
        "self_attn.v_proj", "self_attn.o_proj", "self_attn.indexer.index_qk_proj",
        "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj"))


def recovery_specs(config: dict[str, Any]) -> dict[str, TensorSpec]:
    """マージ済みRecoveryの既知precision policyを適用する。"""
    out = {n: s for n, s in _base(config).items() if ".mlp.experts." not in n and ".ngram" not in n}
    for name, spec in list(out.items()):
        if _fp8(name):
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
            raise BlockError("NVFP4の入力幅はgroup16整列が必要")
        out[name] = TensorSpec("U8", (r, c//2))
        out[name.removesuffix("weight") + "weight_scale"] = TensorSpec("F8_E4M3", (r, c//16))
        out[name.removesuffix("weight") + "weight_scale_2"] = TensorSpec("F32", (1,))
    return out


def output_specs(config: dict[str, Any]) -> dict[str, TensorSpec]:
    """候補配布形式の完全集合。runtime可否は別の必須gateとする。"""
    out: dict[str, TensorSpec] = {}
    for name, spec in recovery_specs(config).items():
        if name.endswith(".weight_scale_inv"):
            a, b = spec.shape
            out[name.removesuffix("_inv")] = TensorSpec("F32", (a, 1, b, 1))
        else:
            out[name] = spec
    out.update(routed_specs(config))
    key, rows, width, _ = ngram_geometry(config)
    out[key] = TensorSpec("F8_E4M3", (rows, width))
    out[key.removesuffix("weight") + "weight_scale"] = TensorSpec("F32", (1,))
    for name, spec in _base(config).items():
        if name.endswith(("ngram_heads_offsets", "ngram_heads_vocab_sizes")):
            out[name] = spec
    return out


def require_runtime(config: dict[str, Any]) -> None:
    """標準vLLMの融合で数値を壊す候補を、出力作成より前に拒否する。"""
    t = text(config)
    if "linear_attention" in t["layer_types"]:
        raise BlockError("GDN QKV/ZのFP8/BF16融合は未対応。精度変更または非融合runtimeの明示決定が必要")
    for name, spec in recovery_specs(config).items():
        if spec.dtype == "F8_E4M3" and spec.shape[1] % 128:
            raise BlockError(f"ModelOpt block-FP8入力幅が128非整列: {name}")


def runtime_config(config: dict[str, Any]) -> dict[str, Any]:
    """標準ModelOpt混合設定と明示的text-only構成を返す。"""
    require_runtime(config)
    out = copy.deepcopy(config)
    out["architectures"] = ["Qwen4ExpForCausalLM"]
    out["language_model_only"] = True
    out["text_config"]["ple_embedding_dtype"] = "float8_e4m3fn"
    layers: dict[str, Any] = {}
    for name, spec in recovery_specs(config).items():
        if spec.dtype == "F8_E4M3":
            layers[name.removesuffix(".weight")] = {"quant_algo": "FP8_PB_WO"}
    for name in routed_specs(config):
        if name.endswith(".weight"):
            layers[name.removesuffix(".weight")] = {"quant_algo": "W4A16_NVFP4", "group_size": 16}
    out["quantization_config"] = {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION",
                                  "group_size": 16, "kv_cache_quant_algo": None,
                                  "ignore": [], "quantized_layers": layers}
    return out
