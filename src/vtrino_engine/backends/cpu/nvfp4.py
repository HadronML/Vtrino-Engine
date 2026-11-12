"""CPU の NVFP4 W4A16（routed MoE）。numba で重みを展開せずに復元しながら積和する（optional extra `cpu`）。

数値は参照 backend（`backends/reference/ops.py` の `nvfp4_decode`・`packed_linear`・`routed_moe`）と同じ定義:
- 重み: BF16(E2M1 × (E4M3 block scale × FP32 global))。group16 ごとに m = E4M3×global（FP32）を作り、
  bf16(m)=b1 と bf16(1.5·m)=b15 の 2 つだけを丸める。E2M1 の 8 値 {0, .5, 1, 1.5, 2, 3, 4, 6} は 1 か 1.5 の 2 冪倍なので、
  bf16(c·2^e·m) = 2^e·bf16(c·m)（2 冪倍は丸めを変えない。3m・6m も f32 で 2 冪倍に一致）で参照と同じ値になる。
  内積は group ごとに b1·Σ(c1·x)＋b15·Σ(c15·x)（c1・c15 は nibble の表、±{.5,1,2,4}）として分岐なしで計算する。
- 積和は FP32、gate・up・silu・mixed・down の各段で BF16 へ丸め、expert は logical ID 昇順に FP32 で加算して最後に BF16。
- 参照との差は FP32 の積和順だけ（許容差は backend fixture の bf16 基準）。
packed code・block scale は常駐 pool の置き場を copy なしで読む（torch tensor の `.numpy()` は view）。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numba
import numpy as np


def _e4m3_table() -> np.ndarray:
    """E4M3（FN、bias 7、NaN は 0x7F/0xFF）の 256 値。参照 `e4m3_decode` と同じ値（検査で照合）。"""
    out = np.zeros(256, np.float32)
    for code in range(256):
        sign = -1.0 if code & 0x80 else 1.0
        exp, man = (code >> 3) & 0xF, code & 7
        if exp == 0xF and man == 7:
            out[code] = np.nan
        elif exp == 0:
            out[code] = sign * (man / 8.0) * 2.0 ** -6
        else:
            out[code] = sign * (1.0 + man / 8.0) * 2.0 ** (exp - 7)
    return out


E4M3 = _e4m3_table()
E4M3_NB = E4M3  # numba の大域定数（読取り専用の配列として埋め込む）


@numba.njit(cache=True, inline="always")
def _bf16(value: np.float32, fbuf: np.ndarray, ubuf: np.ndarray) -> np.float32:
    """FP32 → BF16（RNE）を FP32 で返す。fbuf と ubuf は同じ 4 byte の view。"""
    fbuf[0] = value
    u = ubuf[0]
    ubuf[0] = (u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return np.float32(fbuf[0])


def _coef_tables() -> tuple[np.ndarray, np.ndarray]:
    """nibble（符号 bit3）→ (b1 の係数, b15 の係数)。|code| 1..7 は .5,1,1.5,2,3,4,6 = c1·b1 か c15·b15。"""
    c1, c15 = np.zeros(16, np.float32), np.zeros(16, np.float32)
    for code, (a, b) in enumerate(((0, 0), (.5, 0), (1, 0), (0, 1), (2, 0), (0, 2), (4, 0), (0, 4))):
        c1[code], c15[code], c1[code + 8], c15[code + 8] = a, b, -a, -b
    return c1, c15


C1, C15 = _coef_tables()


@numba.njit(cache=True, inline="always")
def _dot_row(x: np.ndarray, codes: np.ndarray, scales: np.ndarray, row: int, glob: np.float32, e4m3: np.ndarray,
             fbuf: np.ndarray, ubuf: np.ndarray) -> np.float32:
    """x[K]（FP32）と NVFP4 の1行の内積（FP32）。group ごとに b1·Σ(c1·x)＋b15·Σ(c15·x)（分岐なし、重みの値は参照と同じ）。"""
    acc = np.float32(0.0)
    for g in range(scales.shape[1]):
        m = np.float32(e4m3[scales[row, g]]) * glob
        b1 = _bf16(m, fbuf, ubuf)
        b15 = _bf16(np.float32(1.5) * m, fbuf, ubuf)
        s1 = np.float32(0.0)
        s15 = np.float32(0.0)
        base = g * 8
        for j in range(8):
            byte = codes[row, base + j]
            lo = byte & np.uint8(15)
            hi = byte >> np.uint8(4)
            k = (base + j) * 2
            s1 += x[k] * C1[lo] + x[k + 1] * C1[hi]
            s15 += x[k] * C15[lo] + x[k + 1] * C15[hi]
        acc += b1 * s1 + b15 * s15
    return acc


@numba.njit(cache=True, parallel=True)
def expert_rows(x: np.ndarray, gate_c: np.ndarray, gate_s: np.ndarray, up_c: np.ndarray, up_s: np.ndarray,
                down_c: np.ndarray, down_s: np.ndarray, globals_: np.ndarray) -> np.ndarray:
    """1 expert を x[R,H]（BF16 値の FP32）に掛け、down 出力 [R,H]（BF16 値の FP32）を返す。"""
    rows, hidden = x.shape
    inter = gate_c.shape[0]
    out = np.empty((rows, hidden), np.float32)
    mixed = np.empty((rows, inter), np.float32)
    for r in range(rows):
        xr = x[r]
        for i in numba.prange(inter):
            fbuf = np.empty(1, np.float32)
            ubuf = fbuf.view(np.uint32)
            g = _bf16(_dot_row(xr, gate_c, gate_s, i, globals_[0], E4M3_NB, fbuf, ubuf), fbuf, ubuf)
            u = _bf16(_dot_row(xr, up_c, up_s, i, globals_[1], E4M3_NB, fbuf, ubuf), fbuf, ubuf)
            act = _bf16(g / (np.float32(1.0) + np.exp(-g)), fbuf, ubuf)
            mixed[r, i] = _bf16(act * u, fbuf, ubuf)
        mr = mixed[r]
        for h in numba.prange(hidden):
            fbuf = np.empty(1, np.float32)
            ubuf = fbuf.view(np.uint32)
            out[r, h] = _bf16(_dot_row(mr, down_c, down_s, h, globals_[2], E4M3_NB, fbuf, ubuf), fbuf, ubuf)
    return out



def weight_table_exact(codes: np.ndarray, scales: np.ndarray, glob: float) -> np.ndarray:
    """検査用: kernel と同じ表で行列全体を FP32（BF16 値）に復元する（参照 `nvfp4_decode` と全要素一致を検査）。"""
    rows, half = codes.shape
    out = np.empty((rows, half * 2), np.float32)
    fbuf = np.empty(1, np.float32)
    ubuf = fbuf.view(np.uint32)
    tab = np.empty(8, np.float32)
    g32 = np.float32(glob)
    for r in range(rows):
        for g in range(scales.shape[1]):
            m = np.float32(E4M3[scales[r, g]]) * g32
            fbuf[0] = m
            u = int(ubuf[0])
            b1 = np.frombuffer(np.uint32((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).tobytes(), np.float32)[0]
            fbuf[0] = np.float32(1.5) * m
            u = int(ubuf[0])
            b15 = np.frombuffer(np.uint32((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).tobytes(), np.float32)[0]
            tab[:] = [0.0, 0.5 * b1, b1, b15, 2 * b1, 2 * b15, 4 * b1, 4 * b15]
            for j in range(8):
                byte = int(codes[r, g * 8 + j])
                for k, code in enumerate((byte & 15, byte >> 4)):
                    w = tab[code & 7]
                    out[r, (g * 8 + j) * 2 + k] = -w if code & 8 else w
    return out


def routed_moe_cpu(x: Any, route: Any, experts: Mapping[int, Mapping[str, Any]], expert_map: Mapping[int, int]) -> Any:
    """参照 `routed_moe` と同じ入出力（torch BF16）。選ばれた expert を logical ID 昇順に計算・加算する。"""
    import torch

    a = x.float().numpy()
    ids = route.ids.numpy()
    rw = route.weights.numpy()
    n, hidden = a.shape
    out = np.zeros((n, hidden), np.float32)
    for e in sorted({int(v) for v in ids.reshape(-1)}):
        if e not in expert_map or expert_map[e] not in experts:
            raise ValueError("expert_map/slot が欠測")
        mask = ids == e
        rows = np.flatnonzero(mask.any(axis=1))
        weight = (rw * mask.astype(np.float32)).sum(axis=1)[rows]
        w = experts[expert_map[e]]
        globals_ = np.array([float(w["gate.global"].reshape(())), float(w["up.global"].reshape(())),
                             float(w["down.global"].reshape(()))], np.float32)
        down = expert_rows(np.ascontiguousarray(a[rows]), w["gate"].numpy(), w["gate.scale"].numpy(), w["up"].numpy(),
                           w["up.scale"].numpy(), w["down"].numpy(), w["down.scale"].numpy(), globals_)
        out[rows] = out[rows] + down * weight[:, None]
    return torch.from_numpy(out).to(torch.bfloat16)
