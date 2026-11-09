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
PATCH_TARGETS: tuple[PatchTarget, ...] = (
    PatchTarget("model_executor/layers/fused_moe/runner/moe_runner.py",
                "2c6e1fffba1f4fd2e4c5d3981c4d26f7c0de802fc9c35865748b113c30235da5"),
)

# 部品A（P2T pool mask）の差し込み先の候補（vLLM 0.31.0）。実差し込み（上書き本体）は GPU 検証の部品で行うため、
# ここでは SHA の固定値だけを記録する。登録（PATCH_TARGETS への追加）は差し込み実装と同時に行う。
PART_A_CANDIDATE_TARGETS: tuple[PatchTarget, ...] = (
    PatchTarget("model_executor/layers/fused_moe/runner/moe_runner.py",
                "2c6e1fffba1f4fd2e4c5d3981c4d26f7c0de802fc9c35865748b113c30235da5"),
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
            raise BlockError(f"差し込み対象の SHA 不一致（vLLM 版が違う可能性）: {target.relpath} "
                             f"期待 {target.sha256} 実測 {actual}")
