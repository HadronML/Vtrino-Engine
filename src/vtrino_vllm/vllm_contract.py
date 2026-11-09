"""B4 が接続する vLLM 0.31.0 の接続点の宣言と、その AST 検査（vLLM 非依存）。

各 `Site` は、本実装が依存する実ソース上の名前（クラス・関数・属性・引数の並び）を記録する。
検査は `ast` で行い、vLLM を import しない。実ソースが無い環境では `check_sites` を呼ばない
（テストは実ソースがあるときだけ実行し、無ければ skip する）。

根拠（vLLM 0.31.0 の実ソース。行は `ga-v2/vllm-0.31.0-src/vllm/` 基準）:
- GPUModelRunner.load_model: `v1/worker/gpu/model_runner.py:367`、self.model 代入 :379
- MoERunner._apply_quant_method: `model_executor/layers/fused_moe/runner/moe_runner.py:595`
- MoERunner.routed_experts 代入 :272、layer_id :945
- RoutedExperts.quant_method 代入 `routed_experts.py:145`、forward_modular :1250
- ModelOptNvFp4FusedMoE: `model_executor/layers/quantization/modelopt.py:819`（create_weights :857、
  process_weights_after_loading :973、_build_moe_kernel :1030、get_fused_moe_quant_config :1053、apply :1097）
- ModelOptNvFp4Config.FusedMoEMethodCls: `modelopt.py:1123`
- NvFp4MoeBackend.MARLIN: `oracle/nvfp4.py:50`
- nvfp4_w4a16_moe_quant_config: `config.py:839`
- FusedMoEKernel.apply: `modular_kernel.py:1718`
- MarlinExpertsBase.apply: `experts/marlin_moe.py:718`（fused_marlin_moe :224 を呼ぶ）
- gptq_marlin_repack: `_custom_ops.py:1091`
- Qwen4ExpForCausalLM.load_weights: `models/qwen4_exp/nvidia/model.py:865`、
  Qwen4ExpForConditionalGeneration.load_weights :1059
"""

from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass
from pathlib import Path

from vtrino_vllm.errors import BlockError

VLLM_VERSION = "0.31.0"

MODEL_RUNNER = "v1/worker/gpu/model_runner.py"
MOE_RUNNER = "model_executor/layers/fused_moe/runner/moe_runner.py"
ROUTED_EXPERTS = "model_executor/layers/fused_moe/routed_experts.py"
MODELOPT = "model_executor/layers/quantization/modelopt.py"
NVFP4_ORACLE = "model_executor/layers/fused_moe/oracle/nvfp4.py"
QUANT_CONFIG = "model_executor/layers/fused_moe/config.py"
MODULAR_KERNEL = "model_executor/layers/fused_moe/modular_kernel.py"
MARLIN_MOE = "model_executor/layers/fused_moe/experts/marlin_moe.py"
CUSTOM_OPS = "_custom_ops.py"
QWEN4_NVIDIA = "models/qwen4_exp/nvidia/model.py"
SCALAR_TYPE = "scalar_type.py"
MODELS_UTILS = "model_executor/models/utils.py"

# 各ファイルの SHA-256（実ソース 0.31.0 で計測。`verify_patch_targets` が起動時に検査する）。
FILE_SHA256: dict[str, str] = {
    SCALAR_TYPE: "ec6d100d6604dd7909e60589e8c43b236972f25b81273a1ab9d945cd12ce3e5e",
    MODELS_UTILS: "7171b6347b3cbab213df299fa317094ac6c9b2b397daf6a2ec93ff3a152b0e75",
    MODEL_RUNNER: "725c47114e148ade3a26b4cc9c5f7295588fdd387afc3cb5fdb2d16513a1bb5c",
    MOE_RUNNER: "2c6e1fffba1f4fd2e4c5d3981c4d26f7c0de802fc9c35865748b113c30235da5",
    ROUTED_EXPERTS: "78bff37911f17cb4cf77a09861dd11fc9bdbf59e7dadb422b4f3fe9e9d526812",
    MODELOPT: "ee775557913fbc790388138f64ef595fa61f16c79e10901c4a924a71214a12d0",
    NVFP4_ORACLE: "4077a93f46c913d663de4483866ea477cf10f760f0b248d463b5993202a7871f",
    QUANT_CONFIG: "034e5c705d81a37b78911162d3e80e4c3dbbfe57b651f040694942c9e12f44c4",
    MODULAR_KERNEL: "b8dce8f9af0545c080d8d761bd12a60b607ed84eafbaf89a6f8020040df7d6ce",
    MARLIN_MOE: "e048731e130ecc3100be0ab4a168777a7697131b41538f9d9b6a73c4f66e14ff",
    CUSTOM_OPS: "0232f889f5645c0e17bd368e480dc84a7e711e7436183653684803575b91076b",
    QWEN4_NVIDIA: "b90aa88d8a0969f3f69c6da7a21bb089fc65a715bc872694c646ab9651855e84",
}

_ALL_PARAMS_MOE_KERNEL = (
    "self",
    "hidden_states",
    "w1",
    "w2",
    "topk_weights",
    "topk_ids",
    "activation",
    "global_num_experts",
    "expert_map",
    "apply_router_weight_on_input",
    "shared_experts",
    "shared_experts_input",
)


@dataclass(frozen=True)
class Site:
    """実ソース上の1つの接続点。kind は def（関数・引数の並び）、attr（self.<name> 代入）、
    class_attr（クラス本体の代入）、module_attr（`Owner.<name> = ...` の代入）のいずれか。"""

    relpath: str
    owner: str | None
    name: str
    kind: str
    params: tuple[str, ...] | None = None


SITES: tuple[Site, ...] = (
    Site(CUSTOM_OPS, None, "gptq_marlin_repack", "def", ("b_q_weight", "size_k", "size_n", "num_bits", "is_a_8bit")),
    Site(MODEL_RUNNER, "GPUModelRunner", "load_model", "def", ("self", "load_dummy_weights", "*args", "**kwargs")),
    Site(MODEL_RUNNER, "GPUModelRunner", "model", "attr"),
    Site(MODEL_RUNNER, "GPUModelRunner", "device", "attr"),
    Site(MODEL_RUNNER, "GPUModelRunner", "max_num_tokens", "attr"),
    Site(
        MOE_RUNNER,
        "MoERunner",
        "_apply_quant_method",
        "def",
        ("self", "hidden_states", "router_logits", "shared_experts_input", "input_ids", "shared_experts_overlapping"),
    ),
    Site(MOE_RUNNER, "MoERunner", "layer_id", "def", ("self",)),
    Site(MOE_RUNNER, "MoERunner", "routed_experts", "attr"),
    Site(ROUTED_EXPERTS, "RoutedExperts", "quant_method", "attr"),
    Site(ROUTED_EXPERTS, "RoutedExperts", "layer_name", "attr"),
    Site(
        ROUTED_EXPERTS,
        "RoutedExperts",
        "forward_modular",
        "def",
        ("self", "x", "topk_weights", "topk_ids", "shared_experts", "shared_experts_input"),
    ),
    Site(MODELOPT, "ModelOptNvFp4Config", "FusedMoEMethodCls", "module_attr"),
    Site(
        MODELOPT,
        "ModelOptNvFp4FusedMoE",
        "create_weights",
        "def",
        ("self", "layer", "num_experts", "hidden_size", "intermediate_size_per_partition", "params_dtype", "**extra_weight_attrs"),
    ),
    Site(MODELOPT, "ModelOptNvFp4FusedMoE", "process_weights_after_loading", "def", ("self", "layer")),
    Site(MODELOPT, "ModelOptNvFp4FusedMoE", "_build_moe_kernel", "def", ("self", "layer")),
    Site(MODELOPT, "ModelOptNvFp4FusedMoE", "get_fused_moe_quant_config", "def", ("self", "layer")),
    Site(
        MODELOPT,
        "ModelOptNvFp4FusedMoE",
        "apply",
        "def",
        ("self", "layer", "x", "topk_weights", "topk_ids", "shared_experts", "shared_experts_input"),
    ),
    Site(MODELOPT, "ModelOptNvFp4FusedMoE", "quant_config", "attr"),
    Site(MODELOPT, "ModelOptNvFp4FusedMoE", "nvfp4_backend", "attr"),
    Site(MODELOPT, "ModelOptNvFp4FusedMoE", "moe_kernel", "attr"),
    Site(NVFP4_ORACLE, "NvFp4MoeBackend", "MARLIN", "class_attr"),
    Site(
        QUANT_CONFIG,
        None,
        "nvfp4_w4a16_moe_quant_config",
        "def",
        ("g1_alphas", "g2_alphas", "w1_scale", "w2_scale", "gemm1_alpha", "gemm1_beta", "gemm1_clamp_limit"),
    ),
    Site(MODULAR_KERNEL, "FusedMoEKernel", "apply", "def", _ALL_PARAMS_MOE_KERNEL),
    Site(
        MARLIN_MOE,
        "MarlinExperts",
        "apply",
        "def",
        (
            "self",
            "output",
            "hidden_states",
            "w1",
            "w2",
            "topk_weights",
            "topk_ids",
            "activation",
            "global_num_experts",
            "expert_map",
            "a1q_scale",
            "a2_scale",
            "workspace13",
            "workspace2",
            "expert_tokens_meta",
            "apply_router_weight_on_input",
        ),
    ),
    Site(SCALAR_TYPE, "ScalarType", "id", "def", ("self",)),
    Site(SCALAR_TYPE, "scalar_types", "float4_e2m1f", "class_attr"),
    Site(MODELS_UTILS, None, "extract_layer_index", "def", ("layer_name", "num_attn_module")),
    Site(QWEN4_NVIDIA, "Qwen4ExpForCausalLM", "load_weights", "def", ("self", "weights")),
    Site(QWEN4_NVIDIA, "Qwen4ExpForConditionalGeneration", "load_weights", "def", ("self", "weights")),
)


def sha256_file(path: Path) -> str:
    """ファイルの SHA-256（小文字16進）。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _param_names(node: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[str, ...]:
    """引数名の並びを返す。可変長は `*name` / `**name` で表す（検査で形を固定する）。"""
    args = node.args
    names = [a.arg for a in (*args.posonlyargs, *args.args)]
    if args.vararg is not None:
        names.append(f"*{args.vararg.arg}")
    names.extend(a.arg for a in args.kwonlyargs)
    if args.kwarg is not None:
        names.append(f"**{args.kwarg.arg}")
    return tuple(names)


def _class_body(tree: ast.Module, owner: str | None) -> list[ast.stmt]:
    """owner のクラス本体（None ならモジュール直下）。見つからなければ BLOCK。"""
    if owner is None:
        return list(tree.body)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == owner:
            return list(node.body)
    raise BlockError(f"接続先のクラスが無い: {owner}")


def _targets_self_attr(node: ast.AST, name: str) -> bool:
    """`self.<name>` への代入（単独・タプル展開の両方）を含むか。"""
    if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            for sub in ast.walk(target):
                if isinstance(sub, ast.Attribute) and sub.attr == name and isinstance(sub.value, ast.Name) and sub.value.id == "self":
                    return True
    return False


def check_site(site: Site, tree: ast.Module) -> str | None:
    """1つの接続点を AST で検査する。不一致なら理由の文字列、一致なら None。"""
    body = _class_body(tree, site.owner)
    if site.kind == "def":
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == site.name:
                if site.params is not None and _param_names(node) != site.params:
                    return f"引数が期待と不一致: {site.name} 期待 {site.params} 実際 {_param_names(node)}"
                return None
        return f"関数が無い: {site.owner}.{site.name}" if site.owner else f"関数が無い: {site.name}"
    if site.kind == "attr":
        found = any(_targets_self_attr(sub, site.name) for node in body for sub in ast.walk(node))
        return None if found else f"self 属性の代入が無い: {site.owner}.{site.name}"
    if site.kind == "class_attr":
        for node in body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == site.name for t in node.targets):
                return None
        return f"クラス属性が無い: {site.owner}.{site.name}"
    if site.kind == "module_attr":
        for node in tree.body:
            if not isinstance(node, ast.Assign):
                continue
            for target in node.targets:
                if (
                    isinstance(target, ast.Attribute)
                    and target.attr == site.name
                    and isinstance(target.value, ast.Name)
                    and target.value.id == site.owner
                ):
                    return None
        return f"モジュール直下の代入が無い: {site.owner}.{site.name}"
    raise BlockError(f"接続点の kind が不正: {site.kind}")


def check_sites(root: Path, sites: tuple[Site, ...] = SITES) -> None:
    """vLLM の root に対して全接続点を AST で検査する。1つでも外れたら BLOCK（理由を全件出す）。"""
    failures: list[str] = []
    cache: dict[str, ast.Module] = {}
    for site in sites:
        if site.relpath not in cache:
            path = root / site.relpath
            if not path.is_file():
                failures.append(f"ファイルが無い: {site.relpath}")
                continue
            cache[site.relpath] = ast.parse(path.read_text(encoding="utf-8"), filename=site.relpath)
        if site.relpath not in cache:
            continue
        try:
            reason = check_site(site, cache[site.relpath])
        except BlockError as exc:
            reason = str(exc)
        if reason is not None:
            failures.append(f"{site.relpath}: {reason}")
    if failures:
        raise BlockError("BLOCK vLLM 接続点の不一致（" + str(len(failures)) + "件）: " + " / ".join(failures))
