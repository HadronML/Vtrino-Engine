"""routed の 1 expert 単位の Marlin 変換（部品B3）。CPU・torch（既存依存）。CUDA の repack op は注入する。

vLLM の一括変換（`marlin_utils_fp4.prepare_nvfp4_moe_layer_for_marlin`、vLLM 0.31.0）を expert 単位に分けた mirror。
- scale の factor は weight ごとに作る（w13 は gate/up の max、w2 は down の max。`permute_scales` を2回呼ぶため）。
  max は param dtype（bf16）へ丸めた scale で取る。factor は層の全 expert で共通。
- expert 単位の変換は、層の一括変換と byte 一致する（テストで固定）。
- repack（`ops.gptq_marlin_repack`）は CUDA の op。注入された関数を呼ぶ。GPU では vLLM の実 op と、この mirror の出力を byte 比較する（B2 §7-9）。

既定の形（Qwen3.8 Flash Next）: hidden 2560、moe_intermediate 640。640 % 64 == 0 のため padded_N == N。
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import torch

from vtrino_engine.errors import BlockError

GROUP_SIZE = 16
# kernel 形式 1 expert の byte 数。内訳: w13 weight 1,638,400 + w2 weight 819,200 + w13 scale 204,800
# + w2 scale 102,400 + global 2 個×4 B = 2,764,808。配布形式 F の 1 expert（2,764,812 B = weight+scale 2,764,800 + global 3×4）
# より 4 B 少ない（gate と up の global は kernel 形式で w13 の1個にまとまる。vLLM は gate の global だけを使う）。
KERNEL_EXPERT_BYTES = 2_764_808
_S0E5M3_HEADROOM = 448 * 128  # FP8 e4m3 の最大 448 に 2^7 を掛けた上限（vLLM と同じ定数）
_PARAM_DTYPE = torch.bfloat16

RepackFn = Callable[[str, torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class LayerFactors:
    """層の scale factor（weight ごと。2 冪・1 以上）。w13 は gate/up、w2 は down から作る。"""

    w13: float
    w2: float


def _combined_factor(scales: torch.Tensor) -> float:
    """vLLM の `_nvfp4_compute_scale_factor`（bf16 の scale、非 0 の max×2^7 が 448×2^7 未満のとき 2 冪を返す）。"""
    ws = scales.to(_PARAM_DTYPE).float() * 128.0
    nonzero = ws > 0
    if not bool(nonzero.any()):
        return 1.0
    largest = float(ws[nonzero].max())
    if largest >= _S0E5M3_HEADROOM:
        return 1.0
    return float(2.0 ** math.floor(math.log2(_S0E5M3_HEADROOM / largest)))


def layer_factors(experts: Sequence[Mapping[str, torch.Tensor]]) -> LayerFactors:
    """層全体の factor を scale tensor だけから作る（重み tensor は読まない）。空の層は BLOCK。"""
    if not experts:
        raise BlockError("BLOCK an empty layer cannot be converted (cannot build factor)")
    w13 = torch.cat(
        [torch.stack([e["gate_scale"] for e in experts]).reshape(-1), torch.stack([e["up_scale"] for e in experts]).reshape(-1)]
    )
    w2 = torch.stack([e["down_scale"] for e in experts]).reshape(-1)
    return LayerFactors(w13=_combined_factor(w13), w2=_combined_factor(w2))


def _check_factor(factor: float) -> None:
    """factor は正の 2 冪でなければ BLOCK する（global scale の割算を壊さないため）。"""
    if not (factor > 0.0 and math.log2(factor).is_integer()):
        raise BlockError(f"BLOCK factor must be a positive power of 2: {factor}")


_KEYS = frozenset(
    {"gate_weight", "up_weight", "down_weight", "gate_scale", "up_scale", "down_scale", "gate_scale_2", "up_scale_2", "down_scale_2"}
)


def _check_expert(expert: Mapping[str, torch.Tensor]) -> tuple[int, int]:
    """1 expert の入力 tensor の集合と形を検査する。(mid, hidden) を返す（黙って切り詰めない）。"""
    if set(expert) != _KEYS:
        raise BlockError("BLOCK expert input tensor set mismatch")
    mid, half = expert["gate_weight"].shape
    hidden = 2 * half
    if expert["up_weight"].shape != (mid, half) or expert["down_weight"].shape != (hidden, mid // 2):
        raise BlockError("BLOCK expert weight shape does not match (mid×hidden/2, hidden×mid/2)")
    if expert["gate_scale"].shape != (mid, hidden // GROUP_SIZE) or expert["up_scale"].shape != (mid, hidden // GROUP_SIZE):
        raise BlockError("BLOCK expert gate/up scale shape mismatch")
    if expert["down_scale"].shape != (hidden, mid // GROUP_SIZE):
        raise BlockError("BLOCK expert down scale shape mismatch")
    return int(mid), int(hidden)


def padded_mid(mid: int, hidden: int) -> int:
    """vLLM の padded_N（`prepare_nvfp4_moe_layer_for_marlin`）。K%128==0 なら 64 の倍数、それ以外は 128 の倍数。"""
    if hidden % 128 == 0:
        return -(-mid // 64) * 64
    if hidden % 64 != 0:
        raise BlockError("BLOCK hidden must be a multiple of 64 (Marlin tile)")
    return -(-mid // 128) * 128


def _pad_rows(x: torch.Tensor, rows: int) -> torch.Tensor:
    """行方向を rows まで0埋めする（gate/up の shard ごと）。"""
    return x if rows == x.shape[0] else torch.nn.functional.pad(x, (0, 0, 0, rows - x.shape[0]))


def _pad_last(x: torch.Tensor, cols: int) -> torch.Tensor:
    """最後の次元を cols まで0埋めする（down の packed N）。"""
    return x if cols == x.shape[-1] else torch.nn.functional.pad(x, (0, cols - x.shape[-1]))


def _permute_scales(s: torch.Tensor, size_n: int) -> torch.Tensor:
    """vLLM の `marlin_permute_scales`（group_size=16 < K の分岐）。s は (K/16 × N) の転置済み scale。"""
    scale_perm: list[int] = []
    for i in range(8):
        scale_perm.extend([i + 8 * j for j in range(8)])
    return s.reshape(-1, len(scale_perm))[:, torch.tensor(scale_perm)].reshape(-1, size_n).contiguous()


def _to_s0e5m3(marlin_scales: torch.Tensor, factor: float) -> torch.Tensor:
    """vLLM の `nvfp4_marlin_process_scales`: half へ変換し、[0,2,1,3] 並べ、factor を掛け、×2^7、2 未満は 0、<<1、e4m3。"""
    x = marlin_scales.to(torch.half).reshape(-1, 4)[:, [0, 2, 1, 3]].reshape(marlin_scales.shape[0], -1)
    if factor > 1.0:
        x = (x.float() * factor).to(torch.half)
    x = x * (2**7)
    x[x < 2] = 0
    x = x.view(torch.int16) << 1
    x = x.view(torch.float8_e4m3fn)
    return x[:, 1::2].contiguous()


def _global_scale(g: torch.Tensor, factor: float) -> torch.Tensor:
    """vLLM の `nvfp4_marlin_process_global_scale`（bf16: ×2^119）の後に、layer factor で割る。"""
    return (g.to(torch.float32) * float(2.0 ** (126 - 7))) / factor


@dataclass(frozen=True)
class ConvertedExpert:
    """1 expert の kernel 形式の6 tensor（w13/w2 の weight・scale・global）。"""

    expert: int
    tensors: dict[str, torch.Tensor] = field(repr=False)

    @property
    def nbytes(self) -> int:
        """全 tensor の byte 数の合計。"""
        return int(sum(value.numel() * value.element_size() for value in self.tensors.values()))

    def check_bytes(self, expected: int) -> None:
        """byte 数が期待と一致することを検査する（寸法の取り違えを止める）。"""
        if self.nbytes != expected:
            raise BlockError(f"BLOCK kernel-format byte count per expert mismatch: {self.nbytes} != {expected}")


def convert_expert(
    expert: Mapping[str, torch.Tensor], *, factors: LayerFactors, repack: RepackFn, expert_index: int = 0
) -> ConvertedExpert:
    """1 expert を kernel 形式へ変換する（vLLM の一括変換と同じ式）。factors は層全体で共通。"""
    _check_factor(factors.w13)
    _check_factor(factors.w2)
    mid, hidden = _check_expert(expert)
    padded = padded_mid(mid, hidden)
    w13_w = torch.cat([_pad_rows(expert["gate_weight"], padded), _pad_rows(expert["up_weight"], padded)], dim=0)
    w13_s = torch.cat([_pad_rows(expert["gate_scale"], padded), _pad_rows(expert["up_scale"], padded)], dim=0).to(_PARAM_DTYPE)
    w2_w = _pad_last(expert["down_weight"], padded // 2)
    w2_s = _pad_last(expert["down_scale"], padded // GROUP_SIZE).to(_PARAM_DTYPE)
    # vLLM: scales.T → permute → process（factor は weight ごと）。
    w13_scale = _to_s0e5m3(_permute_scales(w13_s.t(), 2 * padded), factors.w13)
    w2_scale = _to_s0e5m3(_permute_scales(w2_s.t(), hidden), factors.w2)
    return ConvertedExpert(
        expert=expert_index,
        tensors={
            "w13_weight": repack("w13", w13_w),
            "w13_scale": w13_scale,
            "w13_scale_2": _global_scale(expert["gate_scale_2"], factors.w13).reshape(1),
            "w2_weight": repack("w2", w2_w),
            "w2_scale": w2_scale,
            "w2_scale_2": _global_scale(expert["down_scale_2"], factors.w2).reshape(1),
        },
    )


@dataclass(frozen=True)
class LayerKernel:
    """層の kernel 形式（expert 番号順）。tensors は expert 軸を先頭に積んだ tensor。"""

    experts: tuple[int, ...]
    tensors: dict[str, torch.Tensor] = field(repr=False)


def stack_layer(units: Sequence[ConvertedExpert]) -> LayerKernel:
    """expert 単位の変換結果を expert 番号の順に積む。番号が 0.. の連続でなければ BLOCK する。"""
    if not units:
        raise BlockError("BLOCK an empty layer cannot be reordered")
    ordered = sorted(units, key=lambda unit: unit.expert)
    if [unit.expert for unit in ordered] != list(range(len(ordered))):
        raise BlockError("BLOCK expert numbers are not contiguous from 0 (missing or duplicate)")
    keys = list(ordered[0].tensors)
    stacked = {key: torch.stack([unit.tensors[key] for unit in ordered], dim=0) for key in keys}
    return LayerKernel(experts=tuple(unit.expert for unit in ordered), tensors=stacked)


def convert_layer(experts: Sequence[Mapping[str, torch.Tensor]], *, repack: RepackFn) -> LayerKernel:
    """層全体の一括変換（検査の基準）。factor は scale から作り、expert 番号は入力の順。"""
    factors = layer_factors(experts)
    return stack_layer([convert_expert(e, factors=factors, repack=repack, expert_index=i) for i, e in enumerate(experts)])
