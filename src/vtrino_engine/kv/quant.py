"""部品D: KV cache の格納 layout と、K FP8（層別 scale）・V NVFP4 の量子化・復元の CPU 参照実装。

数値の正本は Vtrino-V1-Flash の `scripts/vastai/phase0/m5b_patch.torch_qdq`（学習・評価の QDQ）と
`src/vtrino/analysis/phase0.py`（E4M3・E2M1・NVFP4 の byte 規則）。本モジュールは numpy だけで同じ規則を
書き直したもので、正本との一致は tests/test_kv_quant.py で確かめる。

格納 layout（1 token・1 head あたり、QSA 層ごと。仕様 2節 D と memory.py の式と一致）:
- K: 256 B。E4M3（FP8）の code 列。値は clamp(K/scale, ±448) を最近傍・偶数丸めした code。
  層別 scale（float32）は cache の外（層の定数。KVPolicy の k_scale）。復元は dec(code) × scale。
- V: 128 B の E2M1 対（2要素/byte、低 nibble が偶数要素）＋ 16 B の group16 の E4M3 scale ＋ 4 B の
  token/head の FP32 global。global = amax(head)/2688（0 なら 1）、group の block scale =
  clamp(amax_group/(6×global), 0, 448) を E4M3 化。復元は E2M1 × dec(block scale) × global。
合計 404 B/token/head（memory.py の `kv_bytes_per_token` の式 K 256＋V 128＋16＋4 と一致）。

ここでは外部依存を使わない（numpy のみ）。torch・vLLM・CUDA は入れない。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

HEAD_DIM = 256
GROUP = 16
E4M3_MAX = 448.0
E2M1_MAX = 6.0
# 正本 torch_qdq の V の global 除数（6×448）。amax/2688 = amax/(6×448)。
NVFP4_GLOBAL_DIVISOR = 2688.0
K_BYTES = HEAD_DIM  # FP8: 1 byte/要素
V_DATA_BYTES = HEAD_DIM // 2  # NVFP4: 2 要素/byte
V_SCALE_BYTES = HEAD_DIM // GROUP  # group16 の E4M3 scale
V_GLOBAL_BYTES = 4  # token/head の FP32 global
KV_BYTES_PER_HEAD = K_BYTES + V_DATA_BYTES + V_SCALE_BYTES + V_GLOBAL_BYTES  # 404

# E2M1 の値表（非負の 8 値）。正本 phase0.E2M1 と同じ。
_E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)


def _e4m3_decode(codes: np.ndarray) -> np.ndarray:
    """E4M3FN の byte を float64 に復号する（NaN code は拒否）。正本 phase0.e4m3_decode と同じ式。"""
    if codes.dtype != np.uint8:
        raise ValueError("E4M3 storage must be uint8")
    mag = codes & 127
    if np.any(mag == 127):
        raise ValueError("E4M3 NaN code")
    exp = (mag >> 3).astype(np.int32)
    frac = (mag & 7).astype(np.float64)
    value = np.where(exp == 0, frac * 2.0**-9, (1.0 + frac / 8.0) * np.exp2(exp - 7))
    return np.where(codes & 128, -value, value)


_E4M3_POSITIVE_TABLE = _e4m3_decode(np.arange(127, dtype=np.uint8))


def _e4m3_encode(value: np.ndarray) -> np.ndarray:
    """値を E4M3FN の byte へ最近傍・偶数丸め（RNE）で量子化する。飽和は ±448。

    正本の torch.float8_e4m3fn 変換と、200,000 点の乱数で全件一致することを確認済み（2026-11-10）。
    """
    x = np.asarray(value, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("E4M3 encode accepts finite values only")
    a = np.minimum(np.abs(x), E4M3_MAX)
    table = _E4M3_POSITIVE_TABLE
    hi = np.clip(np.searchsorted(table, a), 1, 126)
    lo = hi - 1
    dl, dh = a - table[lo], table[hi] - a
    code = np.where((dh < dl) | ((dh == dl) & (hi % 2 == 0)), hi, lo).astype(np.uint8)
    return code | ((x < 0).astype(np.uint8) << 7)


def _e2m1_encode(value: np.ndarray) -> np.ndarray:
    """正規化済みの値（±6 に飽和）を E2M1 の 4bit code へ RNE で量子化する（符号は bit3）。

    正本 torch_qdq と同じ float32 の演算で判定する。float64 では中点付近で隣接 code が変わることを確認済み。
    """
    x = np.asarray(value, dtype=np.float32)
    mag = np.clip(np.abs(x), 0.0, E2M1_MAX).astype(np.float32)
    table = _E2M1.astype(np.float32)
    hi = np.clip(np.searchsorted(table, mag), 1, 7)
    lo = hi - 1
    dl, dh = mag - table[lo], table[hi] - mag
    code = np.where((dh < dl) | ((dh == dl) & (hi % 2 == 0)), hi, lo).astype(np.uint8)
    return code | ((x < 0).astype(np.uint8) << 3)


def _e2m1_decode(codes: np.ndarray) -> np.ndarray:
    """E2M1 の 4bit code を float64 に復号する。"""
    mag = _E2M1[codes & 7]
    return np.where(codes & 8, -mag, mag)


def encode_k_fp8(k: np.ndarray, scale: float) -> np.ndarray:
    """K（HEAD_DIM の float）を層別 scale で正規化し、E4M3 の code 列にする。

    正本 `torch_qdq(fp8, normalized_k=True)` と同じ: 飽和 ±448 の後に E4M3 へ丸める。
    scale は正の有限 float32 値（正本の `c.positive(scale)` と同じ検査）。
    """
    if not math.isfinite(scale) or scale <= 0 or float(np.float32(scale)) != scale:
        raise ValueError("K scale must be a positive finite float32 value")
    x = np.asarray(k, dtype=np.float64)
    if x.shape != (HEAD_DIM,) or not np.isfinite(x).all():
        raise ValueError(f"K must have a finite shape {(HEAD_DIM,)} only (received {x.shape})")
    normalized = np.clip(x / scale, -E4M3_MAX, E4M3_MAX)
    return _e4m3_encode(normalized)


def decode_k_fp8(code: np.ndarray, scale: float) -> np.ndarray:
    """K の E4M3 code を、層別 scale を掛けて float32 に戻す。"""
    return (_e4m3_decode(code) * np.float64(scale)).astype(np.float32)


@dataclass(frozen=True)
class NVFP4Head:
    """1 token・1 head の V の NVFP4 格納（HEAD_DIM 要素）。

    data: E2M1 の code を 2 要素ずつ詰めた 128 B（低 nibble が偶数要素）。
    block_scale: group16 ごとの E4M3 code（16 個）。
    global_scale: token/head の FP32 global（復元の乗数）。
    """

    data: np.ndarray
    block_scale: np.ndarray
    global_scale: float


def encode_v_nvfp4(v: np.ndarray) -> NVFP4Head:
    """V（HEAD_DIM の float）を NVFP4 に量子化する。正本 `torch_qdq(nvfp4)` と同じ規則。

    global = amax(head)/2688（0 なら 1、float32 に丸める）。group の raw scale = amax_group/(6×global)
    を [0, 448] に飽和して E4M3 化。正規化は x/(dec(bs)×global)、E2M1 は RNE（±6 飽和）。
    """
    x = np.asarray(v, dtype=np.float32)
    if x.shape != (HEAD_DIM,) or not np.isfinite(x).all():
        raise ValueError(f"V must have a finite shape {(HEAD_DIM,)} only (received {x.shape})")
    # 正本 torch_qdq と同じ float32 の演算順序（float64 だと中点付近で E2M1 の code が変わる）。
    amax = np.float32(np.max(np.abs(x)))
    global_scale = np.float32(amax / np.float32(NVFP4_GLOBAL_DIVISOR)) if amax > 0 else np.float32(1.0)
    if not math.isfinite(float(global_scale)) or global_scale <= 0:
        raise ValueError("NVFP4 global is non-finite or non-positive")
    groups = x.reshape(-1, GROUP)
    raw = np.clip(np.max(np.abs(groups), axis=-1) / (np.float32(E2M1_MAX) * global_scale), 0.0, E4M3_MAX)
    block_scale = _e4m3_encode(raw)
    multiplier = (_e4m3_decode(block_scale).astype(np.float32) * global_scale).astype(np.float32)
    safe = np.where(multiplier > 0, multiplier, np.float32(1.0)).astype(np.float32)
    normalized = (groups / safe[:, None]).astype(np.float32)
    codes = _e2m1_encode(normalized).reshape(-1)
    data = (codes[0::2] | (codes[1::2] << 4)).astype(np.uint8)
    return NVFP4Head(data=data, block_scale=block_scale, global_scale=float(global_scale))


def decode_v_nvfp4(enc: NVFP4Head) -> np.ndarray:
    """NVFP4 の格納から V を float32 に戻す（E2M1 × dec(block scale) × global）。"""
    if enc.data.dtype != np.uint8 or enc.data.shape != (V_DATA_BYTES,):
        raise ValueError("NVFP4 data must be uint8 of length HEAD_DIM/2")
    if enc.block_scale.dtype != np.uint8 or enc.block_scale.shape != (V_SCALE_BYTES,):
        raise ValueError("NVFP4 block scale must be uint8, one per group")
    if not math.isfinite(enc.global_scale) or enc.global_scale <= 0:
        raise ValueError("NVFP4 global is non-finite or non-positive")
    codes = np.empty(HEAD_DIM, dtype=np.uint8)
    codes[0::2] = enc.data & 15
    codes[1::2] = enc.data >> 4
    values = _e2m1_decode(codes).reshape(-1, GROUP)
    scales = _e4m3_decode(enc.block_scale)
    # 正本 torch_qdq の復元（block scale × global を float32 で掛けてから E2M1 を乗じる）と同じ順序。
    multiplier = (scales.astype(np.float32) * np.float32(enc.global_scale)).astype(np.float32)
    out: np.ndarray = (values.astype(np.float32) * multiplier[:, None]).reshape(-1).astype(np.float32)
    return out


def pack_kv_token_head(k_code: np.ndarray, v: NVFP4Head) -> np.ndarray:
    """1 token・1 head の byte 列（404 B）を作る。順序は K(256)・V data(128)・V scale(16)・V global(4, FP32 LE)。"""
    if k_code.dtype != np.uint8 or k_code.shape != (K_BYTES,):
        raise ValueError("K code must be uint8 of length HEAD_DIM")
    global_bytes = np.frombuffer(np.float32(v.global_scale).tobytes(), dtype=np.uint8)
    blob: np.ndarray = np.concatenate([k_code, v.data, v.block_scale, global_bytes]).astype(np.uint8)
    if blob.shape != (KV_BYTES_PER_HEAD,):
        raise AssertionError("layout byte count does not equal 404")
    return blob


def unpack_kv_token_head(blob: np.ndarray) -> tuple[np.ndarray, NVFP4Head]:
    """pack_kv_token_head の逆。byte 数を検査してから分解する（fail-closed）。"""
    if blob.dtype != np.uint8 or blob.shape != (KV_BYTES_PER_HEAD,):
        raise ValueError(f"layout must be {KV_BYTES_PER_HEAD} uint8 B only")
    k = blob[:K_BYTES].copy()
    o = K_BYTES
    data = blob[o : o + V_DATA_BYTES].copy()
    o += V_DATA_BYTES
    scales = blob[o : o + V_SCALE_BYTES].copy()
    o += V_SCALE_BYTES
    global_scale = float(np.frombuffer(blob[o : o + V_GLOBAL_BYTES].tobytes(), dtype="<f4")[0])
    return k, NVFP4Head(data=data, block_scale=scales, global_scale=global_scale)


def page_state_content_bytes() -> int:
    """vLLM の AttentionSpec.state_content_bytes に渡す 1（head slot, state）あたりの byte 数。

    QSA の page は head ごとに 404 B（K 256＋V 128＋scale 16＋global 4）の1セル。customize_spec で
    state_content_bytes にこの値を入れると、page_size_bytes = num_kv_heads × block_size × 404 になる
    （v1/kv_cache_interface.py の AttentionSpec.unpadded_page_size_bytes）。
    """
    return KV_BYTES_PER_HEAD


__all__ = [
    "HEAD_DIM",
    "KV_BYTES_PER_HEAD",
    "NVFP4Head",
    "decode_k_fp8",
    "decode_v_nvfp4",
    "encode_k_fp8",
    "encode_v_nvfp4",
    "pack_kv_token_head",
    "page_state_content_bytes",
    "unpack_kv_token_head",
]
