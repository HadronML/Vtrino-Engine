"""合成 toy 重み。numpy.random.default_rng(seed)（PCG64）から決定的に作り、ファイルには保存しない。

PCG64 は numpy 同一版で全 OS 同一のビット列を出すため、MLX/CUDA 側も同じ乱数を再生成できる。
各重みは「名前の順に、この順序で」引く。乱数列を変える変更は fixture の再生成が必要になる。
toy の構造: 4 層、層 0〜2 が GDN、層 3 が QSA、層 1 だけ PLE、全層が routed 12 expert と shared を持つ。
FP8 は shared gate_proj だけに使い、scale は 2 冪（BF16 で厳密に復元できる）。
routed は NVFP4 canonical（E2M1・group16 の E4M3・行列 global）で量子化する。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from vtrino_engine.backends.base import Geometry
from vtrino_engine.backends.ngram_math import ngram_sizes
from vtrino_engine.backends.reference.ops import e4m3_encode, nvfp4_encode

BF = torch.bfloat16
SEED = 20261110


@dataclass(frozen=True)
class SyntheticModel:
    """実行器へ渡す重み一式。routed は層→expert→{proj, proj.scale, proj.global}。"""

    cfg: Geometry
    weights: dict[str, Tensor]
    experts: dict[int, dict[int, dict[str, Tensor]]]
    kv_scale: dict[int, float]


def _normal(rng: np.random.Generator, shape: tuple[int, ...], scale: float, dtype: torch.dtype = BF) -> Tensor:
    """正規乱数を FP32 で作り、格納 dtype へ一回だけ丸める。"""
    arr = rng.standard_normal(shape, dtype=np.float32) * np.float32(scale)
    return torch.from_numpy(arr).to(dtype)


def _fp8_block(rng: np.random.Generator, shape: tuple[int, int], scale: float) -> tuple[Tensor, Tensor]:
    """E4M3 block128 の重みと、2 冪の BF16 block scale。"""
    rows, cols = shape
    w = rng.standard_normal(shape, dtype=np.float32) * np.float32(scale)
    grid = np.array([[2.0 ** (-((r + c) % 3) - 2) for c in range(math.ceil(cols / 128))]
                     for r in range(math.ceil(rows / 128))], dtype=np.float32)
    expanded = np.repeat(np.repeat(grid, 128, axis=0)[:rows], 128, axis=1)[:, :cols]
    codes = e4m3_encode(torch.from_numpy(w / expanded))
    return codes, torch.from_numpy(grid).to(BF)


def _routed(rng: np.random.Generator, out: int, inp: int) -> tuple[Tensor, Tensor, Tensor]:
    """NVFP4 canonical の1射影。global は行列の amax/2688。"""
    w = torch.from_numpy(rng.standard_normal((out, inp), dtype=np.float32) * np.float32(0.1))
    global_ = (w.abs().amax() / 2688.0).to(torch.float32)
    data, block = nvfp4_encode(w, global_)
    return data, block, global_


def synthetic_model(cfg: Geometry | None = None, seed: int = SEED, *, with_experts: bool = True,
                    fan_in_scaled: bool = False) -> SyntheticModel:
    """toy（既定）の重み・routed・KV scale を作る。重みの作成順は固定（乱数列の互換性）。

    with_experts=False は routed の expert を作らず、その乱数も引かない（手続き生成の配布用。実寸法 48×512 の expert は
    約 68GB で RAM に載らず、生成に約 2 時間かかる）。このとき後続の層の非 routed の値は with_experts=True と一致しない
    （乱数の並びが変わる）。比較は同じ配布を読む reference と device の間で行うので、検査の公平さは保たれる。
    fan_in_scaled=True（E-H8b の実寸法の検査用）は、非 routed の線形の std を 1/sqrt(fan_in) にする。既定の 0.1 固定は
    hidden 2560 で層ごとに約 5 倍に膨らみ、残差が発散するため。乱数列は変えず、掛ける係数だけを変える。
    """
    cfg = cfg or Geometry.toy()
    rng = np.random.default_rng(seed)
    h, c, width = cfg.hidden, cfg.streams, cfg.streams * cfg.hidden
    head_width = cfg.value_heads * cfg.value_dim
    channels = 2 * cfg.key_heads * cfg.key_dim + head_width

    def lin(shape: tuple[int, ...], base: float) -> Tensor:
        """線形の重み（[out, in]）。fan_in_scaled の時は std を 1/sqrt(in)（最後の軸）にする。既定は従来の base のまま。"""
        std = base if not fan_in_scaled else 1.0 / math.sqrt(shape[-1])
        return _normal(rng, shape, std)
    w: dict[str, Tensor] = {
        "embed.weight": _normal(rng, (cfg.vocab, h), 0.5),
        "lm_head.weight": lin((cfg.vocab, h), 0.1),
        "final_hc.norm": _normal(rng, (width,), 0.1),
        "final_hc.down": lin((cfg.lowrank, width), 0.05),
        "final_hc.up": lin((width, cfg.lowrank), 0.05),
    }
    experts: dict[int, dict[int, dict[str, Tensor]]] = {}
    kv_scale: dict[int, float] = {}
    for layer in range(cfg.layers):
        p = f"layers.{layer}."
        for hc in ("attn_hc.", "mlp_hc."):
            w[p + hc + "norm"] = _normal(rng, (width,), 0.1)
            w[p + hc + "down"] = lin((cfg.lowrank, width), 0.05)
            w[p + hc + "up"] = lin((width, cfg.lowrank), 0.05)
            w[p + hc + "inject"] = lin((c, width), 0.05)
        if cfg.is_qsa(layer):
            q = p + "self_attn."
            w[q + "q_proj.weight"] = lin((2 * cfg.query_heads * cfg.head_dim, h), 0.1)
            w[q + "k_proj.weight"] = lin((cfg.kv_heads * cfg.head_dim, h), 0.1)
            w[q + "v_proj.weight"] = lin((cfg.kv_heads * cfg.head_dim, h), 0.1)
            w[q + "o_proj.weight"] = lin((h, cfg.query_heads * cfg.head_dim), 0.1)
            w[q + "q_norm.weight"] = _normal(rng, (cfg.head_dim,), 0.1)
            w[q + "k_norm.weight"] = _normal(rng, (cfg.head_dim,), 0.1)
            w[q + "indexer.index_qk_proj.weight"] = lin(((cfg.index_heads + 1) * cfg.index_dim, h), 0.1)
            w[q + "indexer.q_layernorm.weight"] = _normal(rng, (cfg.index_dim,), 0.1)
            w[q + "indexer.k_layernorm.weight"] = _normal(rng, (cfg.index_dim,), 0.1)
            kv_scale[layer] = 0.0625
        else:
            g = p + "linear_attn."
            w[g + "in_proj_qkv.weight"] = lin((channels, h), 0.1)
            w[g + "in_proj_z.weight"] = lin((head_width, h), 0.1)
            w[g + "in_proj_a.weight"] = lin((cfg.value_heads, h), 0.1)
            w[g + "in_proj_b.weight"] = lin((cfg.value_heads, h), 0.1)
            w[g + "out_proj.weight"] = lin((h, head_width), 0.1)
            w[g + "conv1d.weight"] = _normal(rng, (channels, cfg.conv_width), 0.5)
            w[g + "norm.weight"] = _normal(rng, (cfg.value_dim,), 0.1)
            # log は float64 で計算して float32 へ丸める（float32 の np.log は SIMD 実装で環境ごとに末尾 bit が違い、
            # Linux x86 と macOS arm で toy 重みの SHA が割れた。float64 の結果を丸めた値は両環境で一致する）。
            w[g + "A_log"] = torch.from_numpy(
                np.log((0.5 + rng.random(cfg.value_heads, dtype=np.float32)).astype(np.float64)).astype(np.float32))
            w[g + "dt_bias"] = _normal(rng, (cfg.value_heads,), 0.1, torch.float32)
        m = p + "mlp."
        w[m + "gate.weight"] = lin((cfg.experts, h), 0.5)
        codes, scales = _fp8_block(rng, (cfg.shared_intermediate, h), 0.1)
        w[m + "shared_expert.gate_proj.weight"] = codes
        w[m + "shared_expert.gate_proj.weight.scale"] = scales
        w[m + "shared_expert.up_proj.weight"] = lin((cfg.shared_intermediate, h), 0.1)
        w[m + "shared_expert.down_proj.weight"] = lin((h, cfg.shared_intermediate), 0.1)
        w[m + "shared_expert_gate.weight"] = lin((1, h), 0.1)
        if layer in cfg.ple_layers:
            heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram
            total = sum(ngram_sizes(cfg.ngram_base, heads))
            rows = -(-total // cfg.vocab_divisor) * cfg.vocab_divisor
            e = p + "ple."
            w[e + "table"] = e4m3_encode(torch.from_numpy(rng.standard_normal((rows, cfg.ple_dim // heads), dtype=np.float32) * np.float32(0.5)))
            w[e + "table.global"] = torch.tensor(0.25, dtype=torch.float32)
            w[e + "key_proj"] = lin((width, cfg.ple_dim), 0.1)
            w[e + "value_proj"] = lin((h, cfg.ple_dim), 0.1)
            w[e + "norm_key"] = _normal(rng, (width,), 0.05) + 1.0
            w[e + "norm_query"] = _normal(rng, (width,), 0.05) + 1.0
            w[e + "norm_conv"] = _normal(rng, (width,), 0.05) + 1.0
            w[e + "conv1d.weight"] = _normal(rng, (width, cfg.ple_conv), 0.2)
        layer_experts: dict[int, dict[str, Tensor]] = {}
        for e_id in range(cfg.experts if with_experts else 0):
            item: dict[str, Tensor] = {}
            for proj, shape in (("gate", (cfg.intermediate, h)), ("up", (cfg.intermediate, h)), ("down", (h, cfg.intermediate))):
                data, block, global_ = _routed(rng, *shape)
                item[proj], item[proj + ".scale"], item[proj + ".global"] = data, block, global_
            layer_experts[e_id] = item
        experts[layer] = layer_experts
    return SyntheticModel(cfg, w, experts, kv_scale)
