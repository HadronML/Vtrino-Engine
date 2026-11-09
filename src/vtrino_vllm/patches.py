"""上書き差し込み対象ファイルの SHA 検査。

vLLM の正式な拡張点で足りない箇所（V2 runner の prepare_inputs・initialize_kv_cache・QSA kernel など、
spec 2節）だけ、対象ファイルの SHA-256 が固定値と一致する場合に限って差し込む。
不一致・欠落・vLLM root の外を指す path は BLOCK する（黙って差し込まない）。
対象一覧は現時点では空（部品0は仕組みとテストだけ）。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from vtrino_vllm.errors import BlockError


@dataclass(frozen=True)
class PatchTarget:
    """差し込み先の vLLM 内の相対 path と、期待する SHA-256（小文字16進）。"""

    relpath: str
    sha256: str


# 差し込み対象の一覧。部品ごとに追加する。
# 部品B2: MoE runner の P2T mask・観測の差し込み（`moe_hook.MoeRunnerHook`）。SHA 検査は起動時に行う（plugin.register）。
# 部品B4: routed の接続点（vllm_contract.FILE_SHA256）。load 後段・Marlin 差し替え・routed の確保の差し替えが触るファイル。
PATCH_TARGETS: tuple[PatchTarget, ...] = (
    PatchTarget("model_executor/layers/fused_moe/runner/moe_runner.py", "2c6e1fffba1f4fd2e4c5d3981c4d26f7c0de802fc9c35865748b113c30235da5"),
    PatchTarget("v1/worker/gpu/model_runner.py", "725c47114e148ade3a26b4cc9c5f7295588fdd387afc3cb5fdb2d16513a1bb5c"),
    PatchTarget("model_executor/layers/fused_moe/routed_experts.py", "78bff37911f17cb4cf77a09861dd11fc9bdbf59e7dadb422b4f3fe9e9d526812"),
    PatchTarget("model_executor/layers/quantization/modelopt.py", "ee775557913fbc790388138f64ef595fa61f16c79e10901c4a924a71214a12d0"),
    PatchTarget("model_executor/layers/fused_moe/oracle/nvfp4.py", "4077a93f46c913d663de4483866ea477cf10f760f0b248d463b5993202a7871f"),
    PatchTarget("model_executor/layers/fused_moe/config.py", "034e5c705d81a37b78911162d3e80e4c3dbbfe57b651f040694942c9e12f44c4"),
    PatchTarget("model_executor/layers/fused_moe/modular_kernel.py", "b8dce8f9af0545c080d8d761bd12a60b607ed84eafbaf89a6f8020040df7d6ce"),
    PatchTarget(
        "model_executor/layers/fused_moe/experts/marlin_moe.py", "e048731e130ecc3100be0ab4a168777a7697131b41538f9d9b6a73c4f66e14ff"
    ),
    PatchTarget("_custom_ops.py", "0232f889f5645c0e17bd368e480dc84a7e711e7436183653684803575b91076b"),
    PatchTarget("models/qwen4_exp/nvidia/model.py", "b90aa88d8a0969f3f69c6da7a21bb089fc65a715bc872694c646ab9651855e84"),
    PatchTarget("scalar_type.py", "ec6d100d6604dd7909e60589e8c43b236972f25b81273a1ab9d945cd12ce3e5e"),
    PatchTarget("model_executor/models/utils.py", "7171b6347b3cbab213df299fa317094ac6c9b2b397daf6a2ec93ff3a152b0e75"),
)

# 部品A（P2T pool mask）の差し込み先の候補（vLLM 0.31.0）。実差し込み（上書き本体）は GPU 検証の部品で行うため、
# ここでは SHA の固定値だけを記録する。登録（PATCH_TARGETS への追加）は差し込み実装と同時に行う。
PART_A_CANDIDATE_TARGETS: tuple[PatchTarget, ...] = (
    PatchTarget("model_executor/layers/fused_moe/runner/moe_runner.py", "2c6e1fffba1f4fd2e4c5d3981c4d26f7c0de802fc9c35865748b113c30235da5"),
)


# 部品D（KV の K FP8＋V NVFP4 格納）の差し込み候補（vLLM 0.31.0）。実差し込み（QSA の backend の
# customize_spec・do_kv_cache_update の override、ops/qsa.py の K/V 読出しの置換）は GPU 検証の部品で行うため、
# ここでは SHA の固定値だけを記録する。登録（PATCH_TARGETS への追加）は差し込み実装と同時に行う。
PART_D_CANDIDATE_TARGETS: tuple[PatchTarget, ...] = (
    PatchTarget("models/qwen4_exp/nvidia/qsa.py", "b05df87a20a31e7f3d3374631967a39540407efb55ad4ed31580a3bd10ce4ddc"),
    PatchTarget("models/qwen4_exp/nvidia/ops/qsa.py", "6a41ab3e8af9f6579dd64c7c5b08364f2df558061a1d2a57cef74cb5c2ea18bb"),
)


def _safe_join(root: Path, relpath: str) -> Path:
    """root の下に収まる path だけを返す。絶対 path と .. を拒否する。"""
    rel = Path(relpath)
    if rel.is_absolute() or ".." in rel.parts or not relpath:
        raise BlockError(f"差し込み対象の path が不正（root の外を指す）: {relpath}")
    return root / rel


def verify_patch_targets(vllm_root: Path, targets: tuple[PatchTarget, ...] = PATCH_TARGETS) -> None:
    """全対象の存在と SHA を検査する。1つでも不一致なら BLOCK する。"""
    for target in targets:
        path = _safe_join(vllm_root, target.relpath)
        if not path.is_file():
            raise BlockError(f"差し込み対象が無い: {target.relpath}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != target.sha256:
            raise BlockError(f"差し込み対象の SHA 不一致（vLLM 版が違う可能性）: {target.relpath} 期待 {target.sha256} 実測 {actual}")
