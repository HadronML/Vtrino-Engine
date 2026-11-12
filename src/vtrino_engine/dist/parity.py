"""配布物と評価 snapshot の non-routed 全 tensor の復元値を、tensor ごとの streaming で bit 比較する（CPU のみ）。

比較の定義（正本 `gb2_recovery_export.verify_eval` と同じ意味）:
- 配布の FP8 tensor（F8_E4M3 の code＋F32 の scale）は、BF16 scale 相当（F32 の上位16bit）から QDQ して BF16 bit を作る。
  評価 snapshot の同名 tensor（BF16）の bit と一致しなければ BLOCK。
- 配布の非FP8（BF16・F32 の非 scale）は、評価 snapshot の同名 tensor の raw bytes と一致しなければ BLOCK。
- 名前集合（評価 snapshot の non-routed・非 N-gram・非 routed の全集合）が一致しなければ BLOCK。

メモリ: tensor を1つずつ読み、1行列の BF16 bit だけを保持する（全重みを RAM に載せない）。ピーク RSS を記録する。
"""
from __future__ import annotations

import resource
import sys
from pathlib import Path
from typing import Any

import numpy as np

from vtrino_engine.dist.contract import TensorSpec
from vtrino_engine.dist.io import Tensor, file_pin, read_json, read_tensors, safe_path
from vtrino_engine.dist.precision import qdq_bf16_bits, scale_bits_exact
from vtrino_engine.errors import BlockError

# 評価 snapshot の対象外（routed expert と N-gram 表は別経路・別件）。visual/MTP は配布対象外。
_EXCLUDED_PREFIXES = ("model.visual.", "mtp.")
_NGRAM_MARK = ".ngram"


def outside_evaluation(name: str) -> bool:
    """比較対象外（routed expert・N-gram・配布外の tower）か。"""
    return ".mlp.experts." in name or _NGRAM_MARK in name or name.startswith(_EXCLUDED_PREFIXES)


def _is_scale(name: str, tensors: dict[str, Tensor]) -> bool:
    """FP8 weight の scale 名か。配布（F32 ModelOpt 形）では `.weight_scale`、対応する weight が FP8 のときだけ真。"""
    if not name.endswith(".weight_scale"):
        return False
    weight = tensors.get(name.removesuffix(".weight_scale") + ".weight")
    return weight is not None and weight.spec.dtype == "F8_E4M3"


def _peak_rss_bytes() -> int:
    """このプロセスの最大常駐メモリ（macOS は byte、Linux は KiB 単位のため換算する）。"""
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value) if sys.platform == "darwin" else int(value) * 1024


def _tensor_map(root: Path, manifest_name: str) -> dict[str, Tensor]:
    """index と全 header を読み、tensor 名→Tensor の表を作る（payload は読まない）。"""
    index = read_json(safe_path(root, "model.safetensors.index.json"))["weight_map"]
    out: dict[str, Tensor] = {}
    for shard in sorted(set(index.values())):
        for name, tensor in read_tensors(safe_path(root, shard)).items():
            if index.get(name) != shard:
                raise BlockError(f"index and header mismatch: {name}")
            out[name] = tensor
    return out


def _restored_bf16(codes: Tensor, scale: Tensor) -> bytes:
    """配布の FP8 code と F32 scale から BF16 bit（<u2 bytes）を復元する。1 tensor 分だけ保持する。"""
    rows, cols = codes.spec.shape
    raw = np.frombuffer(codes.read(0, codes.spec.size), np.uint8).reshape(rows, cols)
    bits = qdq_bf16_bits(raw, scale_bits_exact(scale))
    return bits.astype("<u2").tobytes()


def compare(dist: Path, *, dist_manifest_sha256: str, evaluation: Path, eval_manifest_sha256: str,
            manifest_name: str = "vtrino-manifest.json") -> dict[str, Any]:
    """配布物と評価 snapshot を、外部 SHA で束縛して non-routed 全 tensor を bit 比較する。

    戻り値は照合結果（PASS/BLOCK 相当の status は例外で表す）。ピーク RSS を含む。
    """
    _pin(dist / manifest_name, dist_manifest_sha256, "distribution manifest")
    _pin(evaluation / "eval-manifest.json", eval_manifest_sha256, "evaluation manifest")
    dist_map = {n: t for n, t in _tensor_map(dist, manifest_name).items() if not outside_evaluation(n)}
    eval_map = {n: t for n, t in _tensor_map(evaluation, "eval-manifest.json").items() if not outside_evaluation(n)}
    # 配布の FP8 scale は復元の入力であり、評価 snapshot の対象 tensor ではない（評価は BF16 の weight だけを持つ）。
    dist_names = {n for n in dist_map if not _is_scale(n, dist_map)}
    eval_names = {n for n in eval_map if not _is_scale(n, eval_map)}
    if dist_names != eval_names:
        raise BlockError("evaluation and distribution non-routed tensor sets do not match (missing or extra)")
    fp8_restored = 0
    raw_compared = 0
    for name in sorted(dist_names):
        tensor = dist_map[name]
        expected = eval_map[name]
        if tensor.spec.dtype == "F8_E4M3":
            scale = dist_map[name.removesuffix(".weight") + ".weight_scale"]
            if expected.spec != TensorSpec("BF16", tensor.spec.shape):
                raise BlockError(f"evaluation tensor dtype/shape does not match the FP8 restoration: {name}")
            actual = _restored_bf16(tensor, scale)
            fp8_restored += 1
        else:
            if expected.spec != tensor.spec:
                raise BlockError(f"evaluation and distribution dtype/shape mismatch: {name}")
            actual = tensor.read(0, tensor.spec.size)
            raw_compared += 1
        if actual != expected.read(0, expected.spec.size):
            raise BlockError(f"evaluation value and distribution restored value differ (bit difference): {name}")
    return {"status": "PASS", "tensors_compared": len(dist_names), "fp8_restored": fp8_restored,
            "raw_compared": raw_compared, "peak_rss_bytes": _peak_rss_bytes(),
            "dist_manifest_sha256": dist_manifest_sha256, "eval_manifest_sha256": eval_manifest_sha256,
            "gpu_verified": False}


def _pin(path: Path, expected: str, label: str) -> None:
    """外部に保持した SHA と一致する file だけを受理する。"""
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise BlockError(f"{label} external SHA is invalid")
    if file_pin(path)["sha256"] != expected:
        raise BlockError(f"{label} external SHA mismatch")
