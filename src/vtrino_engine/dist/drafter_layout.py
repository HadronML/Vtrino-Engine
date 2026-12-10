"""DFlash2 drafter の配布形式（NVFP4 の線形 36 tensor＋残りの元 dtype）。torch を読まない（dist・reference・MLX が共有する）。

形式（E-H15-3 段 2a。親の追記 2 の 2 に従い、modelopt の名前規則を使う。根拠 `dist/__init__.py:264,280`・`routed/procedural.py:104`）:
- 量子化する線形（学習側 QDQ recipe の対象 36 本: fc 1 本＋層ごとの attention 4 本・MLP 3 本）は、
  `<pre>.weight`（U8・packed E2M1 の行列 [rows, cols/2]）・`<pre>.weight_scale`（F8_E4M3・group16 の [rows, cols/16]）・
  `<pre>.weight_scale_2`（F32・[1]・FP32 global）の 3 tensor。`<pre>` は論理名から `.weight` を除いたもの。
- 残り（conv の kernel_projection・base_kernel、norm、selector の projection と codebook）は学習側で量子化しない。元の dtype（BF16）のまま。
- 値の正本は学習側 `analysis/nvfp4_reference.py`（E2M1・E4M3 group16・FP32 global）。学習側の変換物との対応は実物の変換段で確認する（未確認）。
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

LINEAR_TAILS: tuple[str, ...] = (
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
)
GROUP_FP4 = 16


def logical_shapes(geom: Mapping[str, Any]) -> dict[str, tuple[int, ...]]:
    """学習側 checkpoint と同じ論理名・形状の表（backbone. を外した名前）。geom は drafter の形状の項目。

    必要な項目: hidden・layers・heads・kv_heads・head_dim・intermediate・vocab・rank・taps・group・layer_ids。
    """
    h = int(geom["hidden"])
    layers = int(geom["layers"])
    heads, kv_heads = int(geom["heads"]), int(geom["kv_heads"])
    head_dim, inter = int(geom["head_dim"]), int(geom["intermediate"])
    vocab, rank, taps = int(geom["vocab"]), int(geom["rank"]), int(geom["taps"])
    group = int(geom["group"])
    context = len(geom["layer_ids"]) * h
    groups = h // group
    q_out, kv_out = heads * head_dim, kv_heads * head_dim
    shapes: dict[str, tuple[int, ...]] = {
        "fc.weight": (h, context),
        "hidden_norm.weight": (h,),
        "norm.weight": (h,),
        "candidate_selector.hidden_projection.weight": (rank, h),
        "candidate_selector.predecessor_codebook": (vocab, rank),
        "candidate_selector.successor_codebook": (vocab, rank),
    }
    for i in range(layers):
        p = f"layers.{i}."
        shapes.update({
            p + "input_layernorm.weight": (h,),
            p + "post_attention_layernorm.weight": (h,),
            p + "self_attn.q_proj.weight": (q_out, h),
            p + "self_attn.k_proj.weight": (kv_out, h),
            p + "self_attn.v_proj.weight": (kv_out, h),
            p + "self_attn.o_proj.weight": (h, q_out),
            p + "self_attn.q_norm.weight": (head_dim,),
            p + "self_attn.k_norm.weight": (head_dim,),
            p + "mlp.gate_proj.weight": (inter, h),
            p + "mlp.up_proj.weight": (inter, h),
            p + "mlp.down_proj.weight": (h, inter),
        })
        for conv in ("attention_conv", "mlp_conv"):
            shapes[p + conv + ".base_kernel"] = (2, taps, h)
            shapes[p + conv + ".kernel_projection.weight"] = (2 * taps * groups, h)
    return shapes


def is_linear(name: str) -> bool:
    """NVFP4 で量子化する線形か（fc と層ごとの 7 本）。"""
    return name == "fc.weight" or (name.startswith("layers.") and name.endswith(LINEAR_TAILS))


def file_layout(logical: Mapping[str, tuple[int, ...]]) -> dict[str, tuple[str, tuple[int, ...]]]:
    """論理名・形状から、配布 file の tensor 名 → (dtype, shape) を作る。線形は NVFP4 の 3 tensor に分かれる。

    線形の入力幅（cols）は 16 の倍数でなければ BLOCK する（group16 の前提）。
    """
    out: dict[str, tuple[str, tuple[int, ...]]] = {}
    for name, dims in logical.items():
        if not is_linear(name):
            out[name] = ("BF16", dims)
            continue
        if len(dims) != 2 or dims[1] % GROUP_FP4:
            raise ValueError(f"BLOCK NVFP4 linear needs a 2-D shape with cols % 16 == 0: {name} {dims}")
        rows, cols = dims
        base = name.removesuffix(".weight")
        out[base + ".weight"] = ("U8", (rows, cols // 2))
        out[base + ".weight_scale"] = ("F8_E4M3", (rows, cols // GROUP_FP4))
        out[base + ".weight_scale_2"] = ("F32", (1,))
    return out


def check_file_form(expected: Mapping[str, tuple[str, tuple[int, ...]]],
                    actual: Mapping[str, tuple[str, tuple[int, ...]]]) -> None:
    """配布 file の (dtype 名, shape) を期待の形式と 1 対 1 に照合する。欠落・余剰・dtype・形状の不一致は BLOCK。"""
    from vtrino_engine.errors import BlockError

    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    if missing or extra:
        raise BlockError(f"BLOCK drafter tensor names missing={missing[:3]} extra={extra[:3]}")
    for name, want in expected.items():
        if actual[name] != want:
            raise BlockError(f"BLOCK drafter tensor {name} is {actual[name]}, expected NVFP4/BF16 form {want}")


def file_bytes(layout: Mapping[str, tuple[str, tuple[int, ...]]]) -> int:
    """配布 file の tensor の実 bytes（header を除く）。"""
    sizes = {"BF16": 2, "U8": 1, "F8_E4M3": 1, "F32": 4}
    return sum(math.prod(shape) * sizes[dtype] for dtype, shape in layout.values())


def file_nvfp4_bytes(logical: Mapping[str, tuple[int, ...]]) -> int:
    """論理形状から、NVFP4 化した配布 file の実 bytes を作る（容量式の入力）。"""
    return file_bytes(file_layout(logical))


# 学習側の production drafter の寸法（tests/fixtures/gb2_dflash2/config.json）。taps は畳み込みの幅 2（conv_kernel_size）。
PRODUCTION_DRAFTER_GEOMETRY: dict[str, object] = {
    "hidden": 2560, "layers": 5, "heads": 32, "kv_heads": 8, "head_dim": 128, "intermediate": 7680,
    "vocab": 248320, "rank": 256, "taps": 2, "group": 16, "layer_ids": (5, 15, 25, 35, 45),
}


def production_drafter_mlx_bytes() -> tuple[int, int]:
    """MLX の drafter の常駐 bytes（E-H28）: (Metal 側, host 側)。

    Metal 側は線形 36 本を NVFP4 のまま常駐（`MLXPackedWeights`、0.273 GiB）＋残りの FP32、host 側は selector の
    codebook 2 本（BF16 raw `uint16` numpy、0.237 GiB）。embed・lm_head は target を共有するので含まない。
    """
    import math

    shapes = logical_shapes(PRODUCTION_DRAFTER_GEOMETRY)
    linear_shapes = {k: v for k, v in shapes.items() if is_linear(k)}
    linear_nvfp4 = file_bytes(file_layout(linear_shapes))
    codebook = sum(math.prod(v) for k, v in shapes.items() if k.endswith("_codebook"))
    rest = sum(math.prod(v) for k, v in shapes.items() if not is_linear(k) and not k.endswith("_codebook"))
    return linear_nvfp4 + rest * 4, codebook * 2


def production_drafter_nvfp4_bytes() -> int:
    """production drafter（学習側の寸法）を NVFP4 化した実 bytes（0.509 GiB 付近）。容量式の既定の drafter 項目。"""
    return file_nvfp4_bytes(logical_shapes(PRODUCTION_DRAFTER_GEOMETRY))


