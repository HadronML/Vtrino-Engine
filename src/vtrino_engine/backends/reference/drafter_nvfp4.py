"""DFlash2 drafter の NVFP4 量子化（配布の作成・詰め・検査の torch 版）。E-H15-3 段 2a。

- 量子化の規則は学習側 `Vtrino-V1-Flash/src/vtrino/analysis/nvfp4_reference.py`（quantize・unpack）と同じ:
  global = 上方丸めした amax/(6×448)（FP32）、block scale = E4M3FN（RNE）、E2M1 は RNE（同点は偶数 code）。
- 符号化・復号は既存の `backends/reference/ops.py` の `nvfp4_encode`・`nvfp4_decode` を使い回す（新しい量子化器を作らない）。
- 詰め（`nvfp4_pack_matrix`）は QDQ 済みの BF16 値を固定の global で詰め、戻して bit 一致することを確かめる。
  格子に乗らない値は詰めずに BLOCK する（黙って丸めない）。
- 学習側の実物（`drafter_nvfp4_qdq`・weights `99319143…`）との照合は別段（親の追記 2 の 2）。

torch を使うため backends/reference（torch 版の backend）に置く。コア（dist・config）は torch を読まないので import しない。
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import torch
from torch import Tensor

from vtrino_engine.backends.reference.ops import nvfp4_decode, nvfp4_encode
from vtrino_engine.dist.drafter_layout import GROUP_FP4, file_layout, is_linear
from vtrino_engine.errors import BlockError

E4M3_MAX = 448.0
E2M1_MAX = 6.0


def nvfp4_global(w: Tensor) -> Tensor:
    """学習側の規則の FP32 global（amax/(6×448) を FP32 へ上方向に丸める。ゼロ行列は 1）。"""
    amax = float(w.abs().max()) if w.numel() else 0.0
    target = amax / (E2M1_MAX * E4M3_MAX) if amax else 1.0
    value = np.float32(target)
    if float(value) < target:
        value = np.nextafter(value, np.float32(np.inf))
    return torch.tensor(float(value), dtype=torch.float32)


def nvfp4_quantize_matrix(w: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """F32 の行列を学習側の規則で量子化する。戻り: (packed U8 [r, c/2], block scale の raw code U8 [r, c/16], global F32 [1])。"""
    if w.ndim != 2 or w.shape[1] % GROUP_FP4:
        raise BlockError("BLOCK NVFP4 linear needs a 2-D weight with cols % 16 == 0")
    x = w.float()
    global_ = nvfp4_global(x)
    data, block = nvfp4_encode(x, global_)
    return data, block, global_.reshape(1)


def nvfp4_pack_matrix(qdq: Tensor, global_: Tensor) -> tuple[Tensor, Tensor]:
    """QDQ 済みの BF16 行列を、固定 global の NVFP4（data・block）へ詰める。

    詰めた値を戻して BF16 と bit 一致しなければ BLOCK する（格子に乗らない値を黙って丸めない）。
    """
    if qdq.ndim != 2 or qdq.shape[1] % GROUP_FP4:
        raise BlockError("BLOCK NVFP4 pack needs a 2-D matrix with cols % 16 == 0")
    x = qdq.to(torch.bfloat16)
    data, block = nvfp4_encode(x.float(), global_.reshape(()))
    if not torch.equal(nvfp4_decode(data, block, global_.reshape(())), x):
        raise BlockError("BLOCK NVFP4 pack does not reproduce the QDQ BF16 values (values off the NVFP4 grid)")
    return data, block


def file_tensors(logical: Mapping[str, Tensor]) -> dict[str, tuple[str, Tensor]]:
    """論理名の F32 重み → 配布 file の (dtype 名, tensor)。線形は NVFP4 の 3 tensor、残りは BF16（bit は丸めの値）。"""
    out: dict[str, tuple[str, Tensor]] = {}
    for name, value in logical.items():
        if not is_linear(name):
            out[name] = ("BF16", value.float().to(torch.bfloat16).contiguous())
            continue
        data, block, global_ = nvfp4_quantize_matrix(value)
        base = name.removesuffix(".weight")
        out[base + ".weight"] = ("U8", data.contiguous())
        out[base + ".weight_scale"] = ("F8_E4M3", block.contiguous())
        out[base + ".weight_scale_2"] = ("F32", global_.contiguous())
    return out


def file_tensors_from_qdq(logical_qdq: Mapping[str, Tensor], globals_: Mapping[str, Tensor]) -> dict[str, tuple[str, Tensor]]:
    """QDQ 済みの論理重み（線形は BF16 の QDQ 値）と、学習側の global から配布 file の tensor を作る（詰めの検査つき）。"""
    out: dict[str, tuple[str, Tensor]] = {}
    for name, value in logical_qdq.items():
        if not is_linear(name):
            out[name] = ("BF16", value.float().to(torch.bfloat16).contiguous())
            continue
        data, block = nvfp4_pack_matrix(value, globals_[name])
        base = name.removesuffix(".weight")
        out[base + ".weight"] = ("U8", data.contiguous())
        out[base + ".weight_scale"] = ("F8_E4M3", block.contiguous())
        out[base + ".weight_scale_2"] = ("F32", globals_[name].reshape(1).contiguous())
    return out


def dequant_reference(logical_shapes: Mapping[str, tuple[int, ...]], tensors: Mapping[str, tuple[str, Tensor]]) -> dict[str, Tensor]:
    """配布 file の tensor から論理名の BF16 参照値を作る（テストの oracle 用。実行経路では使わない）。"""
    expected = file_layout(logical_shapes)
    if set(expected) != set(tensors):
        raise BlockError("BLOCK drafter tensor names do not match the layout")
    out: dict[str, Tensor] = {}
    for name in logical_shapes:
        if not is_linear(name):
            out[name] = tensors[name][1].to(torch.bfloat16)
            continue
        base = name.removesuffix(".weight")
        data = tensors[base + ".weight"][1]
        block = tensors[base + ".weight_scale"][1]
        global_ = tensors[base + ".weight_scale_2"][1].reshape(())
        out[name] = nvfp4_decode(data, block, global_)
    return out


__all__ = ["dequant_reference", "file_tensors", "file_tensors_from_qdq", "nvfp4_global", "nvfp4_pack_matrix", "nvfp4_quantize_matrix"]
