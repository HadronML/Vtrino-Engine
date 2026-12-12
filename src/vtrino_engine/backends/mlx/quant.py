"""MLX 上の量子化部品: E4M3・E2M1・NVFP4 の復元と格納、routed expert の lossless な並べ替え。

出典と式:
- 式の正本は `backends/reference/ops.py`（e4m3_*・e2m1_*・pack/unpack・nvfp4_*・block_dequant）。ここでは同じ定義を
  MLX の演算で書く。E2M1 の表・丸め（RNE・同点は偶数 code）・E4M3 の飽和 ±448 は参照と同じ。
- routed expert の MLX 形式は `mx.gather_qmm(mode="nvfp4", global_scale=...)` が読む packed 形（U32・little-endian の
  nibble 順）。配布の E2M1 nibble・E4M3 block scale の生 byte を書き換えずに並べ替えるだけで、再量子化はしない。
- MLX の nvfp4 の global は `value = e2m1 × e4m3 × (global_scale / 2688)` と読まれる（reference の `global` と
  `global × 2688` を渡すと一致）。2688 は参照の NVFP4_GLOBAL_DIVISOR と同じ値で、ここでは乗算して渡す。

本モジュールは mlx だけに依存し、torch を読まない。
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np

F32 = mx.float32
BF16 = mx.bfloat16
U8 = mx.uint8
E4M3_MAX = 448.0
NVFP4_GLOBAL_DIVISOR = 2688.0
BLOCK_FP8 = 128
GROUP_FP4 = 16
# 参照 ops.py の E2M1_TABLE と同じ値（テストで一致を検査する）。
E2M1_TABLE: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _lut() -> mx.array:
    """E2M1 の大きさの表（FP32）。"""
    return mx.array(E2M1_TABLE, dtype=F32)


def bf(x: mx.array) -> mx.array:
    """BF16 格納境界（RNE。MLX の astype は round-to-nearest-even で、参照の torch.bfloat16 と一致する）。"""
    return x.astype(BF16)


def e4m3_encode(x: mx.array) -> mx.array:
    """FP32 を E4M3FN の code（uint8）へ RNE で量子化する。±448 に飽和する（NaN は呼出し側で拒否済み）。"""
    return mx.to_fp8(mx.clip(x.astype(F32), -E4M3_MAX, E4M3_MAX))


def e4m3_decode(code: mx.array) -> mx.array:
    """E4M3FN の code を FP32 へ復元する。NaN code は拒否する（参照と同じ）。"""
    if code.dtype != U8:
        raise ValueError("E4M3 code must be uint8")
    if bool(mx.any((code & 127) == 127).item()):
        raise ValueError("E4M3 NaN code rejected")
    return mx.from_fp8(code, dtype=F32)


def e2m1_decode(code: mx.array) -> mx.array:
    """E2M1 の 4bit code を FP32 へ復元する（符号は bit3）。"""
    c = code.astype(mx.int32)
    mag = mx.take(_lut(), c & 7)
    return mx.where((c & 8) != 0, -mag, mag)


def e2m1_encode(x: mx.array) -> mx.array:
    """正規化済みの値を E2M1 の 4bit code（uint8）へ RNE で量子化する（参照 e2m1_encode と同じ判定）。"""
    lut = _lut()
    mag = mx.clip(mx.abs(x.astype(F32)), 0.0, 6.0)
    hi = mx.sum((lut < mag[..., None]).astype(mx.int32), axis=-1)  # searchsorted(left) と同じ: 表の値 < mag の個数
    hi = mx.clip(hi, 1, 7)
    lo = hi - 1
    dl = mag - mx.take(lut, lo)
    dh = mx.take(lut, hi) - mag
    pick_hi = (dh < dl) | ((dh == dl) & (hi % 2 == 0))
    code = mx.where(pick_hi, hi, lo) | ((x < 0).astype(mx.int32) << 3)
    return code.astype(U8)


def pack_nibbles(codes: mx.array) -> mx.array:
    """偶数要素を低 nibble、奇数要素を高 nibble に詰める（参照 pack_nibbles と同じ）。"""
    shape = codes.shape
    c = codes.astype(U8).reshape(*shape[:-1], shape[-1] // 2, 2)
    return (c[..., 0] | (c[..., 1] << 4)).astype(U8)


def unpack_nibbles(data: mx.array) -> mx.array:
    """pack_nibbles の逆。"""
    d = data.astype(U8)
    stacked = mx.stack([d & 15, d >> 4], axis=-1)
    return stacked.reshape(*d.shape[:-1], d.shape[-1] * 2)


def nvfp4_encode(v: mx.array, global_: mx.array) -> tuple[mx.array, mx.array]:
    """group16 の E4M3 block scale と E2M1 data に量子化する（KV の V 用。参照 nvfp4_encode と同じ式）。"""
    shape = v.shape
    groups = v.astype(F32).reshape(*shape[:-1], shape[-1] // GROUP_FP4, GROUP_FP4)
    raw = mx.clip(mx.max(mx.abs(groups), axis=-1) / (6.0 * global_), 0.0, E4M3_MAX)
    block = e4m3_encode(raw)
    mult = e4m3_decode(block) * global_
    safe = mx.where(mult > 0, mult, 1.0)
    codes = e2m1_encode(groups / safe[..., None]).reshape(shape)
    return pack_nibbles(codes), block


def nvfp4_encode_trusted(v: mx.array, global_: mx.array) -> tuple[mx.array, mx.array]:
    """`nvfp4_encode` と同じ式（bit 一致）。`block` 復元の NaN host 同期を省き、`@mx.compile` 内で 12 層の QSA 同期を排除する。"""
    shape = v.shape
    groups = v.astype(F32).reshape(*shape[:-1], shape[-1] // GROUP_FP4, GROUP_FP4)
    raw = mx.clip(mx.max(mx.abs(groups), axis=-1) / (6.0 * global_), 0.0, E4M3_MAX)
    block = e4m3_encode(raw)
    mult = mx.from_fp8(block, dtype=F32) * global_
    safe = mx.where(mult > 0, mult, 1.0)
    codes = e2m1_encode(groups / safe[..., None]).reshape(shape)
    return pack_nibbles(codes), block


def nvfp4_decode(data: mx.array, block: mx.array, global_: mx.array) -> mx.array:
    """E2M1 × (E4M3 × global) を FP32 で掛けて BF16 へ丸める（参照 nvfp4_decode と同じ）。global は末尾軸に broadcast する。"""
    values = e2m1_decode(unpack_nibbles(data))
    values = values.reshape(*data.shape[:-1], -1, GROUP_FP4)
    mult = e4m3_decode(block) * global_
    return bf((values * mult[..., None]).reshape(*data.shape[:-1], -1))


def nvfp4_decode_trusted(data: mx.array, block: mx.array, global_: mx.array) -> mx.array:
    """`nvfp4_decode` と同じ式を、NaN 検査（host 同期）なしで行う。

    呼出し側が「code は nvfp4_encode が作ったものだけ」と保証する場合に限る（KV の V 行の gather）。
    NaN code は格納境界（kv_append の入力検査）で既に拒否されている。値は `nvfp4_decode` と bit 一致する。
    """
    values = e2m1_decode(unpack_nibbles(data))
    values = values.reshape(*data.shape[:-1], -1, GROUP_FP4)
    mult = mx.from_fp8(block, dtype=F32) * global_
    return bf((values * mult[..., None]).reshape(*data.shape[:-1], -1))


def e4m3_decode_trusted(code: mx.array) -> mx.array:
    """`e4m3_decode` と同じ値を、NaN 検査なしで返す（格納時に encode が作った code だけに使う）。"""
    return mx.from_fp8(code, dtype=F32)


def _dequant_bf16_trusted(codes: mx.array, scale: mx.array) -> mx.array:
    """検査済みの E4M3 block128 を BF16 へ復元する（`bf(block_dequant(..., trusted=True))` と同じ式）。"""
    return bf(block_dequant(codes, scale, trusted=True))


# E-H18 B 段 2: 上の式を mx.compile で 1 つの kernel にまとめる（FP32 の中間配列を書き出さない）。
# M2・実寸の HC（4×2560・低ランク 320）で hc_mix 1 回 4.05→2.9ms、出力は eager と bit 一致（`tests/test_eh18_mlx_host.py`）。
dequant_bf16_trusted = mx.compile(_dequant_bf16_trusted)


def block_dequant(codes: mx.array, scale: mx.array, *, trusted: bool = False) -> mx.array:
    """E4M3 block128 を FP32 へ復元する（scale は BF16 の [ceil(R/128), ceil(C/128)]、参照 block_dequant と同じ格子）。

    R・C が 128 の倍数なら、scale を格子の軸に broadcast して掛ける（scale を要素数分に広げた配列を作らない。
    値は `repeat` で広げた形と bit 一致する）。端数のある形は従来の repeat で広げて切る。
    trusted（E-H18 B）: 同じ配列を検査済み（NaN code が無い）と呼出側が記録している時だけ True。復元は同じ `mx.from_fp8` で、
    NaN の検査（全要素の走査と GPU との同期）だけを省く。
    """
    decode = e4m3_decode_trusted if trusted else e4m3_decode
    rows, cols = codes.shape
    if rows % BLOCK_FP8 == 0 and cols % BLOCK_FP8 == 0 and tuple(scale.shape) == (rows // BLOCK_FP8, cols // BLOCK_FP8):
        v = decode(codes).reshape(rows // BLOCK_FP8, BLOCK_FP8, cols // BLOCK_FP8, BLOCK_FP8)
        return (v * scale.astype(F32)[:, None, :, None]).reshape(rows, cols)
    s = scale.astype(F32)
    s = mx.repeat(s, BLOCK_FP8, axis=0)[:rows]
    s = mx.repeat(s, BLOCK_FP8, axis=1)[:, :cols]
    return decode(codes) * s


def routed_projection(data: np.ndarray, block: np.ndarray, global_: float) -> tuple[mx.array, mx.array, mx.array]:
    """配布 NVFP4 の1射影（data [O, I/2] の E2M1 nibble・block [O, I/16] の E4M3 生 byte・FP32 global）を MLX の形へ並べる。

    - data の byte を little-endian の U32 として読み直す（nibble の順序と bit 配置は変えない）。
    - block は生 byte のまま。global は参照の `global × 2688` を FP32 で渡す（gather_qmm の global_scale）。
    戻り値は (W U32 [O, I/8], S U8 [O, I/16], G FP32 [1])。I/2 が 4 の倍数でない形は拒否する（黙って詰めない）。
    """
    if data.dtype != np.uint8 or block.dtype != np.uint8 or data.ndim != 2 or block.ndim != 2:
        raise ValueError("routed data/block must be 2-D uint8")
    out, half = data.shape
    if half % 4 != 0 or block.shape != (out, half * 2 // GROUP_FP4):
        raise ValueError("routed shape does not match U32 packing (I/2 a multiple of 4) and group16")
    words = np.ascontiguousarray(data).view(np.uint32)
    scale = np.float32(global_) * np.float32(NVFP4_GLOBAL_DIVISOR)
    return mx.array(words), mx.array(np.ascontiguousarray(block)), mx.array(np.array([scale], dtype=np.float32))


__all__ = [
    "BLOCK_FP8",
    "E2M1_TABLE",
    "E4M3_MAX",
    "GROUP_FP4",
    "NVFP4_GLOBAL_DIVISOR",
    "bf",
    "block_dequant",
    "e2m1_decode",
    "e2m1_encode",
    "e4m3_decode",
    "e4m3_decode_trusted",
    "e4m3_encode",
    "nvfp4_decode",
    "nvfp4_decode_trusted",
    "nvfp4_encode",
    "nvfp4_encode_trusted",
    "pack_nibbles",
    "routed_projection",
    "unpack_nibbles",
]
