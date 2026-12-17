"""CPU 参照 backend の演算。数値 policy v1（A16）の正本として、全操作を torch CPU で実装する。

式の出典（学習側・vLLM の順序と同じ）:
- GDN: Vtrino-V1-Flash/src/vtrino/train/gb2_gdn_torch.py（TorchCPUCore・GDNModule.forward）
- QSA: Vtrino-V1-Flash/src/vtrino/train/ga2_qsa.py・analysis/qsa_attention_reference.py
- indexer: Vtrino-V1-Flash/src/vtrino/analysis/qsa_indexer_reference.py
- HC/PLE/N-gram: Vtrino-V1-Flash/src/vtrino/train/ga2_group.py・gb2_hc_ple_torch.py
- NVFP4/KV: vtrino_engine/kv/quant.py（既存 CPU 参照）・dist/precision.py（BF16 厳密 QDQ）
- routing: vtrino_engine/p2t/routing_observe.py
vLLM 0.31.0 qwen4_exp の model.py・hyperconnection.py・ops/hc.py の演算順序も参照した。

丸め: 各 BF16 境界で RNE。積和は FP32。GEMV は行ごとに計算し N に依存させない。
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, cast

import numpy as np
import torch
from torch import Tensor

from vtrino_engine.backends.base import Capabilities, Geometry, Route, Sampling
from vtrino_engine.backends.handles import StateHandle, TensorHandle

# GAMMA・MASK64・ngram_multipliers・ngram_sizes は既存の公開名（loader・tests が import）として再 export する。
from vtrino_engine.backends.ngram_math import GAMMA, MASK64, ngram_multipliers, ngram_row_ids, ngram_sizes  # noqa: F401
from vtrino_engine.backends.reference.state import RefState, check_state, check_tensor, clone_data, state_nbytes
from vtrino_engine.errors import BlockError

BF = torch.bfloat16
F32 = torch.float32
E4M3_MAX = 448.0
NVFP4_GLOBAL_DIVISOR = 2688.0
BLOCK_FP8 = 128
GROUP_FP4 = 16
def bf(x: Tensor) -> Tensor:
    """BF16 格納境界（RNE）。"""
    return x.to(BF)


def e4m3_encode(x: Tensor) -> Tensor:
    """FP32 を E4M3FN へ RNE で量子化する。±448 に飽和する（NaN は呼出し側で拒否済み）。"""
    return x.float().clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).view(torch.uint8)


def e4m3_decode(code: Tensor) -> Tensor:
    """E4M3FN の code を FP32 へ復元する。NaN code は拒否する。"""
    if code.dtype != torch.uint8:
        raise ValueError("E4M3 code must be uint8")
    if bool(((code & 127) == 127).any()):
        raise ValueError("E4M3 NaN code rejected")
    return code.view(torch.float8_e4m3fn).float()


def e4m3_decode_unchecked(code: Tensor) -> Tensor:
    """E4M3FN の復元（NaN の検査なし）。NaN の検査は読込み時（重みを準備する時）に 1 回だけ行う前提。

    device 経路の計算専用。呼出し側が NaN code を含まないことを保証しなければならない（参照の e4m3_decode は拒否する）。
    """
    return code.view(torch.float8_e4m3fn).float()


def nvfp4_global_checked(global_: Tensor) -> Tensor:
    """NVFP4 の global（FP32 の正のスカラ）を検査して返す。読込み時に 1 回だけ呼ぶ（計算の呼出しでは検査しない）。"""
    if global_.dtype != F32 or global_.numel() != 1 or float(global_) <= 0:
        raise ValueError("NVFP4 global must be a positive FP32 scalar")
    return global_


E2M1_TABLE = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_CACHE: dict[torch.device, Tensor] = {}
_ROPE_CACHE: dict[tuple[float, int, torch.device], Tensor] = {}


def _e2m1_table(device: torch.device) -> Tensor:
    """E2M1 の table（device ごとに 1 回だけ作る）。"""
    table = _E2M1_CACHE.get(device)
    if table is None:
        table = torch.tensor(E2M1_TABLE, dtype=F32, device=device)
        _E2M1_CACHE[device] = table
    return table


def _rope_inv_freq(theta: float, rotary: int, device: torch.device) -> Tensor:
    """RoPE の逆周波数（(theta, rotary, device) ごとに 1 回だけ作る。値は従来と同じ式）。"""
    key = (theta, rotary, device)
    inv = _ROPE_CACHE.get(key)
    if inv is None:
        inv = torch.tensor(theta, dtype=F32, device=device) ** (-torch.arange(0, rotary, 2, dtype=F32, device=device) / rotary)
        _ROPE_CACHE[key] = inv
    return inv


def e2m1_encode(x: Tensor) -> Tensor:
    """正規化済みの値を E2M1 の 4bit code へ RNE で量子化する（kv/quant.py と同じ判定）。"""
    table = torch.tensor(E2M1_TABLE, dtype=F32, device=x.device)
    mag = x.float().abs().clamp(0.0, 6.0)
    hi = torch.searchsorted(table, mag).clamp(1, 7)
    lo = hi - 1
    dl, dh = mag - table[lo], table[hi] - mag
    pick_hi = (dh < dl) | ((dh == dl) & (hi % 2 == 0))
    code = torch.where(pick_hi, hi, lo).to(torch.uint8)
    return code | ((x < 0).to(torch.uint8) << 3)


def e2m1_decode(code: Tensor) -> Tensor:
    """E2M1 の 4bit code を FP32 へ復元する（符号は bit3）。table は device ごとに 1 回だけ作る。"""
    table = _e2m1_table(code.device)
    mag = table[(code & 7).long()]
    return torch.where((code & 8) != 0, -mag, mag)


def pack_nibbles(codes: Tensor) -> Tensor:
    """偶数要素を低 nibble、奇数要素を高 nibble に詰める。"""
    return codes[..., 0::2] | (codes[..., 1::2] << 4)


def unpack_nibbles(data: Tensor) -> Tensor:
    """pack_nibbles の逆。"""
    lo, hi = data & 15, data >> 4
    return torch.stack((lo, hi), dim=-1).reshape(*data.shape[:-1], data.shape[-1] * 2)


def nvfp4_encode(v: Tensor, global_: Tensor) -> tuple[Tensor, Tensor]:
    """group16 の E4M3 block scale と E2M1 data に量子化する。global は v に broadcast 可能な FP32。"""
    groups = v.float().reshape(*v.shape[:-1], v.shape[-1] // GROUP_FP4, GROUP_FP4)
    raw = (groups.abs().amax(dim=-1) / (6.0 * global_)).clamp(0.0, E4M3_MAX)
    block = e4m3_encode(raw)
    mult = e4m3_decode(block) * global_
    safe = torch.where(mult > 0, mult, torch.ones_like(mult))
    codes = e2m1_encode(groups / safe[..., None]).reshape(v.shape)
    return pack_nibbles(codes), block


def nvfp4_decode(data: Tensor, block: Tensor, global_: Tensor) -> Tensor:
    """E2M1 × (E4M3 × global) を FP32 で掛けて BF16 へ丸める。"""
    values = e2m1_decode(unpack_nibbles(data)).reshape(*data.shape[:-1], -1, GROUP_FP4)
    mult = e4m3_decode(block) * global_
    return bf((values * mult[..., None]).reshape(*data.shape[:-1], -1))


def matmul_rows(x: Tensor, w: Tensor) -> Tensor:
    """各 token の内積を独立に FP32 で計算する（行の数に依らず同じ加算順）。"""
    return torch.stack([torch.mv(w, row) for row in x]) if len(x) else torch.empty(0, w.shape[0], device=w.device)


def gemma_norm(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    """Gemma RMSNorm（1+w）。最後の軸で FP32 計算し BF16 へ丸める。"""
    xf = x.float()
    return bf(xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps) * (1.0 + weight.float()))


def group_rms(x: Tensor, weight: Tensor, group: int, eps: float) -> Tensor:
    """group 単位の Gemma RMSNorm。x は [N, groups*group]。"""
    n = x.shape[0]
    grouped = x.float().reshape(n, -1, group)
    scaled = grouped * torch.rsqrt(grouped.square().mean(dim=-1, keepdim=True) + eps)
    return bf(scaled.reshape(n, -1) * (1.0 + weight.float()))


def neox_rope(x: Tensor, positions: tuple[int, ...], rotary: int, theta: float) -> Tensor:
    """x[N,H,D] の先頭 rotary 幅に NeoX partial RoPE を掛け BF16 へ丸める（text は3軸同位置）。"""
    inv = _rope_inv_freq(theta, rotary, x.device)
    pos = torch.tensor(positions, dtype=F32, device=x.device)
    angles = pos[:, None] * inv[None, :]
    cos, sin = torch.cos(angles)[:, None, :], torch.sin(angles)[:, None, :]
    xf = x.float().clone()
    half = rotary // 2
    first, second = xf[..., :half], xf[..., half:rotary]
    out = xf.clone()
    out[..., :half] = first * cos - second * sin
    out[..., half:rotary] = second * cos + first * sin
    return bf(out)


def l2_rows(x: Tensor, eps: float) -> Tensor:
    """最後の軸の L2 正規化（FP32 計算、BF16 格納）。"""
    xf = x.float()
    return bf(xf * torch.rsqrt(xf.square().sum(dim=-1, keepdim=True) + eps))


class ReferenceBackend:
    """CPU 参照 backend。全操作を同じ数値 policy で実装する。性能・実機資格は主張しない。"""

    def __init__(self, device: torch.device | str = "cpu") -> None:
        """計算 device（既定 CPU）。全生成・検査はこの device 上で行う。"""
        self.device = torch.device(device)

    def capabilities(self) -> Capabilities:
        """CPU の A16 参照であることを申告する。"""
        return Capabilities("cpu-reference", ("bf16", "fp8-block128", "nvfp4-group16", "kv-k-fp8-v-nvfp4"),
                            "A16-fp32-accumulate-rne-bf16", 262144)

    def materialize(self, data: bytes, dtype: str, shape: tuple[int, ...]) -> Tensor:
        """検査済みの生 bytes を元 dtype/shape へ写す。byte 数の不一致は拒否する。"""
        table = {"BF16": BF, "F32": F32, "U8": torch.uint8, "I64": torch.int64}
        if dtype not in table or any(type(d) is not int or d < 1 for d in shape):
            raise ValueError("unsupported materialize dtype/shape")
        count = math.prod(shape)
        size = torch.empty(0, dtype=table[dtype]).element_size()
        if len(data) != count * size:
            raise ValueError("materialize byte count does not match shape")
        buf = bytearray(data)
        return torch.frombuffer(buf, dtype=table[dtype]).reshape(shape).clone().to(self.device)

    def embedding(self, tokens: tuple[int, ...], weight: TensorHandle) -> Tensor:
        """BF16 の行 lookup。範囲外 token は拒否する。"""
        if not isinstance(weight, Tensor):
            raise TypeError("embedding: tensor handle is required")
        w = weight
        if w.dtype != BF or w.ndim != 2 or not tokens or any(type(t) is not int or not 0 <= t < w.shape[0] for t in tokens):
            raise ValueError("invalid embedding token/dtype/shape")
        return self.host_rows(w, torch.tensor(tokens, dtype=torch.int64), "embedding").clone()

    def host_rows(self, table: TensorHandle, ids: Tensor, name: str) -> Tensor:
        """表（embedding・PLE の N-gram 表）から行を引き、backend の device で返す。参照は表も同じ device にある。"""
        return check_tensor(table, name, self.device)[ids.to(self.device)]

    def linear(self, x: TensorHandle, weights: Mapping[str, TensorHandle], name: str) -> Tensor:
        """BF16 重み、または E4M3 block128（scale は BF16）。FP8 は厳密 BF16 に復元できる時だけ受理する。"""
        a = self._finite(x, "linear input")
        if a.dtype != BF or a.ndim != 2:
            raise ValueError("linear input must be BF16[N,I]")
        wf = dense_matrix(weights, name, self.device)
        if a.shape[1] != wf.shape[1]:
            raise ValueError("linear inner dimensions do not match")
        return bf(matmul_rows(a.float(), wf))

    def _finite(self, x: TensorHandle, name: str) -> Tensor:
        """有限検査の口。CPU 参照は即時に検査する（`check_tensor`）。device 経路の backend は遅延（FiniteGuard）へ差し替える。"""
        return check_tensor(x, name, self.device)

    def _dense(self, weights: Mapping[str, TensorHandle], name: str) -> Tensor:
        """行列として読む重みの FP32（`dense_matrix`）。CPU 参照は呼出しごとに復元・検査する。device 経路は読込み後の 1 回へ差し替える。"""
        return dense_matrix(weights, name, self.device)

    def _table_decode(self, rows: Tensor) -> Tensor:
        """host 常駐の表（N-gram）から引いた E4M3 行の復元。CPU 参照は NaN の code を毎回拒否する。"""
        return e4m3_decode(rows)

    def _state(self, st: RefState, key: str, shape: tuple[int, ...], dtype: torch.dtype) -> Tensor:
        """state の再帰・context の tensor（無ければ 0）。CPU 参照は即時に有限検査する。"""
        return _state_tensor(st, key, shape, dtype, self.device)

    def finite_flush(self) -> None:
        """forward の終わりに、遅延した有限検査をまとめて判定する。CPU 参照は即時のため何もしない。"""

    def rows(self, x: TensorHandle, indices: tuple[int, ...]) -> Tensor:
        """指定行の取り出し。"""
        a = self._finite(x, "rows")
        if not indices or any(type(i) is not int or not 0 <= i < len(a) for i in indices):
            raise ValueError("rows index out of range")
        if all(indices[k + 1] == indices[k] + 1 for k in range(len(indices) - 1)):
            # E-H20: 連続した行は slice で取る（device へ index を送る同期をしない。値は同じ）
            return a[indices[0]:indices[-1] + 1].clone()
        return a[torch.tensor(indices, dtype=torch.int64, device=self.device)].clone()

    def hc_expand(self, x: TensorHandle, cfg: Geometry) -> Tensor:
        """embedding を C 本の stream に同値複製する（stream 主順）。"""
        a = self._finite(x, "hc_expand")
        if a.shape[1] != cfg.hidden:
            raise ValueError("hc_expand width does not match hidden")
        return a.repeat(1, cfg.streams)

    def hc_mix(self, x: TensorHandle, weights: Mapping[str, TensorHandle], cfg: Geometry, prefix: str,
               *, final: bool = False) -> tuple[Tensor, Tensor | None]:
        """HC の mix。norm → down/C → SiLU → up → sigmoid → stream 平均。final は注入 logit を返さない。"""
        s = self._finite(x, "hc_mix")
        width = cfg.streams * cfg.hidden
        if s.dtype != BF or s.shape[1] != width:
            raise ValueError("hc_mix input must be BF16[N,C*H]")
        normed = group_rms(s, self._finite(weights[prefix + "norm"], "norm"), cfg.hidden, cfg.eps)
        down = dense_matrix(weights, prefix + "down", self.device)
        up = dense_matrix(weights, prefix + "up", self.device)
        z = bf(matmul_rows(normed.float(), down) / cfg.streams)
        s1 = bf(torch.nn.functional.silu(z.float()))
        mix_pre = bf(matmul_rows(s1.float(), up))
        mix = bf(torch.sigmoid(mix_pre.float())).reshape(len(s), cfg.streams, cfg.hidden)
        mixed = bf((mix.float() * normed.float().reshape(len(s), cfg.streams, cfg.hidden)).mean(dim=1))
        if final:
            return mixed, None
        inject = dense_matrix(weights, prefix + "inject", self.device)
        logits = bf(matmul_rows(normed.float(), inject) / cfg.streams)
        injection = bf(2.0 * torch.sigmoid(logits.float()))
        return mixed, injection

    def hc_combine(self, stream: TensorHandle, sub: TensorHandle, injection: TensorHandle | None, cfg: Geometry) -> Tensor:
        """stream + sub ⊗ injection（injection が無い時は係数 1）。FP32 加算後 BF16。"""
        s, y = self._finite(stream, "stream"), self._finite(sub, "sub")
        n = len(s)
        if s.shape != (n, cfg.streams * cfg.hidden) or y.shape != (n, cfg.hidden):
            raise ValueError("invalid hc_combine shape")
        coef = torch.ones(n, cfg.streams, dtype=F32, device=self.device) if injection is None else self._finite(injection, "injection").float()
        if coef.shape != (n, cfg.streams):
            raise ValueError("invalid injection shape")
        out = s.float().reshape(n, cfg.streams, cfg.hidden) + y.float()[:, None, :] * coef[:, :, None]
        return bf(out.reshape(n, -1))

    def hc_mean(self, stream: TensorHandle, cfg: Geometry) -> Tensor:
        """stream の平均（FP32）→ BF16。読取りのみで状態を変えない。"""
        s = self._finite(stream, "hc_mean")
        return bf(s.float().reshape(len(s), cfg.streams, cfg.hidden).mean(dim=1))

    def add(self, x: TensorHandle, y: TensorHandle) -> Tensor:
        """同 shape BF16 の和。"""
        a, b = self._finite(x, "add"), self._finite(y, "add")
        if a.shape != b.shape or a.dtype != BF or b.dtype != BF:
            raise ValueError("add shape/dtype mismatch")
        return bf(a.float() + b.float())

    def gdn(self, x: TensorHandle, weights: Mapping[str, TensorHandle], state: StateHandle, layer: int, cfg: Geometry) -> Tensor:
        """GDN 層の1 forward（chunk 可）。conv context・再帰 S を state に保持する。"""
        st = check_state(state)
        a = self._finite(x, "gdn input")
        p = f"layers.{layer}.linear_attn."
        n, kh, kd, vh, vd = len(a), cfg.key_heads, cfg.key_dim, cfg.value_heads, cfg.value_dim
        channels = 2 * kh * kd + vh * vd
        conv_ctx = _state_tensor(st, f"gdn.{layer}.ctx", (channels, cfg.conv_width - 1), BF, self.device)
        recur = _state_tensor(st, f"gdn.{layer}.S", (vh, kd, vd), F32, self.device)
        proj = self.linear(a, weights, p + "in_proj_qkv.weight")
        hist = torch.cat((conv_ctx.float().T, proj.float()), dim=0)
        conv_w = self._finite(weights[p + "conv1d.weight"], "conv1d").float()
        raw = torch.zeros(n, channels, dtype=F32, device=self.device)
        for j in range(cfg.conv_width):
            raw = raw + hist[j:j + n] * conv_w[:, j]
        conv = bf(torch.nn.functional.silu(raw))
        new_ctx = bf(hist[-(cfg.conv_width - 1):].T)
        split = kh * kd
        q = l2_rows(conv[:, :split].reshape(n, kh, kd), cfg.eps)
        k = l2_rows(conv[:, split:2 * split].reshape(n, kh, kd), cfg.eps)
        v = conv[:, 2 * split:].reshape(n, vh, vd)
        head_map = torch.arange(vh, device=self.device) // (vh // kh)
        q, k = q[:, head_map].float() * kd ** -0.5, k[:, head_map].float()
        a_proj = self.linear(a, weights, p + "in_proj_a.weight").float()
        b_proj = self.linear(a, weights, p + "in_proj_b.weight").float()
        z = self.linear(a, weights, p + "in_proj_z.weight").float().reshape(n, vh, vd)
        a_log = self._finite(weights[p + "A_log"], "A_log").float()
        dt_bias = self._finite(weights[p + "dt_bias"], "dt_bias").float()
        g = -torch.exp(a_log) * torch.nn.functional.softplus(a_proj + dt_bias)
        beta = torch.sigmoid(b_proj)
        state_s = recur.clone()
        outs = []
        for t in range(n):
            decayed = torch.exp(g[t])[:, None, None] * state_s
            pred = torch.einsum("hk,hkv->hv", k[t], decayed)
            delta = beta[t][:, None] * (v[t].float() - pred)
            state_s = decayed + k[t][:, :, None] * delta[:, None, :]
            outs.append(torch.einsum("hk,hkv->hv", q[t], state_s))
        u = bf(torch.stack(outs))
        uf = u.float()
        norm_w = self._finite(weights[p + "norm.weight"], "gdn norm").float()
        y = bf(uf * torch.rsqrt(uf.square().mean(dim=-1, keepdim=True) + cfg.eps) * norm_w * torch.sigmoid(z))
        st.conversation_writes += 1
        st.data[f"gdn.{layer}.ctx"] = new_ctx
        st.data[f"gdn.{layer}.S"] = state_s.clone()
        return self.linear(y.reshape(n, vh * vd), weights, p + "out_proj.weight")

    def qsa_project(self, x: TensorHandle, weights: Mapping[str, TensorHandle], layer: int,
                    positions: tuple[int, ...], cfg: Geometry) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Q/gate・K・V の射影と、Q/K の Gemma norm・RoPE。"""
        a = self._finite(x, "qsa input")
        p = f"layers.{layer}.self_attn."
        n, qh, kvh, d = len(a), cfg.query_heads, cfg.kv_heads, cfg.head_dim
        pairs = self.linear(a, weights, p + "q_proj.weight").reshape(n, qh, 2, d)
        raw_q, gate = pairs[:, :, 0], pairs[:, :, 1]
        raw_k = self.linear(a, weights, p + "k_proj.weight").reshape(n, kvh, d)
        v = self.linear(a, weights, p + "v_proj.weight").reshape(n, kvh, d)
        q_norm = self._finite(weights[p + "q_norm.weight"], "q_norm")
        k_norm = self._finite(weights[p + "k_norm.weight"], "k_norm")
        q = neox_rope(gemma_norm(raw_q, q_norm, cfg.eps), positions, cfg.rotary_dim, cfg.theta)
        k = neox_rope(gemma_norm(raw_k, k_norm, cfg.eps), positions, cfg.rotary_dim, cfg.theta)
        return q, k, v, bf(gate)

    def qsa_index(self, x: TensorHandle, weights: Mapping[str, TensorHandle], state: StateHandle, layer: int,
                  positions: tuple[int, ...], cfg: Geometry) -> Tensor:
        """決定的 indexer。圧縮 key と未完 tail だけを state に保持し、packed の選択 ID を返す。"""
        st = check_state(state)
        a = self._finite(x, "indexer input")
        p = f"layers.{layer}.self_attn.indexer."
        ih, idim, budget = cfg.index_heads, cfg.index_dim, cfg.block_budget
        proj_w = dense_matrix(weights, p + "index_qk_proj.weight", self.device)
        q_norm = self._finite(weights[p + "q_layernorm.weight"], "index q norm")
        k_norm = self._finite(weights[p + "k_layernorm.weight"], "index k norm")
        width = budget * 4 + 4
        key = f"idx.{layer}"
        raw_state = st.data.get(key)
        if raw_state is None:
            if positions and positions[0] != 0:
                raise ValueError("no indexer state except for the first chunk")
            raw_state = {"groups": torch.empty(0, idim, dtype=BF, device=self.device), "tail": torch.empty(0, idim, dtype=BF, device=self.device), "tail_pos": ()}
        groups_t = cast(Tensor, cast(dict[str, object], raw_state)["groups"])
        tail_t = cast(Tensor, cast(dict[str, object], raw_state)["tail"])
        tail_pos = list(cast(tuple[int, ...], cast(dict[str, object], raw_state)["tail_pos"]))
        groups: list[Tensor] = list(groups_t)
        tail: list[Tensor] = list(tail_t)
        packed = torch.full((len(a), width), -1, dtype=torch.int32, device=self.device)
        packed[:, -1] = 0
        for row, pos in enumerate(positions):
            proj = bf(matmul_rows(a[row:row + 1].float(), proj_w)[0])
            raw_q = proj[: ih * idim].reshape(1, ih, idim)
            q = neox_rope(gemma_norm(raw_q, q_norm, cfg.eps), (pos,), cfg.rotary_dim, cfg.theta)[0]
            tail.append(proj[-idim:])
            tail_pos.append(pos)
            if len(tail) == 4:
                pooled = bf(torch.stack(tail).float().mean(dim=0))
                normed = gemma_norm(pooled[None, None, :], k_norm, cfg.eps)[0, 0]
                groups.append(neox_rope(normed[None, None, :], (tail_pos[0],), cfg.rotary_dim, cfg.theta)[0, 0])
                tail, tail_pos = [], []
            keys = torch.stack(groups).float() if groups else torch.empty(0, idim, device=self.device)
            if len(keys):
                score = torch.relu(keys @ q.float().T).sum(dim=1)
                order = torch.argsort(-score, stable=True)[:budget].tolist()
            else:
                order = []
            tokens = [4 * g + j for g in order for j in range(4)]
            tokens.extend(range(4 * len(groups), pos + 1))
            if len(tokens) > width - 1:
                raise ValueError("selected token count exceeds packed width")
            packed[row, : len(tokens)] = torch.tensor(tokens, dtype=torch.int32, device=self.device)
            packed[row, -1] = len(tokens)
        st.conversation_writes += 1
        st.data[key] = {
            "groups": torch.stack(groups) if groups else torch.empty(0, idim, dtype=BF, device=self.device),
            "tail": torch.stack(tail) if tail else torch.empty(0, idim, dtype=BF, device=self.device),
            "tail_pos": tuple(tail_pos),
        }
        return packed

    def kv_append(self, state: StateHandle, layer: int, k: TensorHandle, v: TensorHandle, *, k_scale: float) -> None:
        """K は層別 scale の E4M3、V は token/head ごとの global と group16 の E2M1 で末尾へ追加する。"""
        st = check_state(state)
        kt, vt = self._finite(k, "K"), self._finite(v, "V")
        c = st.cfg
        if kt.shape != vt.shape or kt.ndim != 3 or kt.shape[1:] != (c.kv_heads, c.head_dim) or kt.dtype != BF or vt.dtype != BF:
            raise ValueError("invalid KV append shape/dtype")
        if not math.isfinite(k_scale) or k_scale <= 0 or float(np.float32(k_scale)) != k_scale:
            raise ValueError("K scale must be a positive finite FP32 value")
        key = f"kv.{layer}"
        old_scale = st.data.get(key + ".scale", k_scale)
        if old_scale != k_scale:
            raise ValueError("K scale of the layer changed")
        length = _kv_length(st, key)
        if length + len(kt) > c.max_tokens:
            raise ValueError("exceeds the maximum KV length")
        scaled = kt.float() / k_scale
        k_code = e4m3_encode(scaled)
        vf = vt.float()
        amax = vf.abs().amax(dim=-1, keepdim=True)
        global_ = torch.where(amax > 0, amax / NVFP4_GLOBAL_DIVISOR, torch.ones_like(amax))
        v_data, v_block = nvfp4_encode(vf, global_)
        st.conversation_writes += 1
        _append(st, key + ".k", k_code)
        _append(st, key + ".v", v_data)
        _append(st, key + ".vs", v_block)
        _append(st, key + ".vg", global_.float())
        st.data[key + ".scale"] = k_scale

    def kv_gather(self, state: StateHandle, layer: int, ids: tuple[int, ...]) -> tuple[Tensor, Tensor]:
        """選択 token だけを BF16 に戻す。存在しない位置は拒否する。"""
        st = check_state(state)
        key = f"kv.{layer}"
        length = _kv_length(st, key)
        if not ids or any(type(i) is not int or not 0 <= i < length for i in ids):
            raise ValueError("KV gather ID out of range")
        index = torch.tensor(ids, dtype=torch.int64, device=self.device)
        scale = cast(float, st.data[key + ".scale"])
        k = bf(e4m3_decode(_get(st, key + ".k")[index]) * scale)
        v = nvfp4_decode(_get(st, key + ".v")[index], _get(st, key + ".vs")[index], _get(st, key + ".vg")[index])
        return k, v

    def kv_truncate(self, state: StateHandle, layer: int, length: int) -> None:
        """有効長を縮める。伸長は拒否。"""
        st = check_state(state)
        if st.frozen or type(length) is not int or not 0 <= length <= _kv_length(st, f"kv.{layer}"):
            raise ValueError("invalid KV truncate length")
        st.retire_conversation()
        for suffix in ("k", "v", "vs", "vg"):
            key = f"kv.{layer}.{suffix}"
            if key in st.data:
                st.data[key] = _get(st, key)[:length].clone()

    def concat_rows(self, parts: list[TensorHandle]) -> Tensor:
        """行の連結（E-H21: 検証 forward の位置ごとの計算を 1 つの行列へ戻す）。"""
        if not parts:
            raise ValueError("concat_rows needs at least one part")
        return torch.cat([self._finite(p, "concat_rows") for p in parts], dim=0)

    def capture_state(self, state: StateHandle, keys: tuple[str, ...]) -> dict[str, object]:
        """state の指定 key の値の独立な写し（E-H21: 検証 forward の位置ごとの状態。tensor は clone、list は複製、無ければ None）。"""
        st = check_state(state)
        out: dict[str, object] = {}
        for key in keys:
            value = st.data.get(key)
            out[key] = value.detach().clone() if isinstance(value, Tensor) else (list(value) if isinstance(value, list) else value)
        return out

    def install_state(self, state: StateHandle, values: Mapping[str, object]) -> None:
        """`capture_state` の写しを state へ戻す（E-H21: 採用 k の位置の状態にする。None は key を消す）。"""
        st = check_state(state)
        if st.frozen:
            raise ValueError("cannot install into a frozen state")
        # 会話の boundary は小状態を写しで持つので、live の小状態を替えても失効させない（書込みの回数だけ進める）
        st.conversation_writes += 1
        for key, value in values.items():
            if value is None:
                st.data.pop(key, None)
            else:
                st.data[key] = value.detach().clone() if isinstance(value, Tensor) else (list(value) if isinstance(value, list) else value)

    def qsa_truncate(self, state: StateHandle, layer: int, length: int) -> None:
        """QSA の KV と indexer の長さを縮める（E-H21）。参照の indexer は完成した group を戻せないので、常駐 QSA の backend だけ。"""
        del state, layer, length
        raise BlockError("BLOCK spec_state_capture needs the resident QSA (indexer ring); this backend cannot truncate the indexer")

    def describe(self, value: TensorHandle) -> tuple[str, tuple[int, ...]]:
        """CPU tensor の dtype 名と shape。"""
        t = check_tensor(value, "describe", self.device)
        names = {torch.bfloat16: "BF16", torch.float32: "F32", torch.uint8: "U8", torch.int64: "I64", torch.int32: "I32"}
        if t.dtype not in names:
            raise ValueError("unsupported dtype")
        return names[t.dtype], tuple(t.shape)

    def qsa_attention(self, q: TensorHandle, gate: TensorHandle, selection: TensorHandle, state: StateHandle,
                      layer: int, positions: tuple[int, ...], cfg: Geometry) -> Tensor:
        """選択 ID の KV だけ復元して attention。確率は BF16 に丸めてから PV を FP32 で行う。"""
        st = check_state(state)
        qt, gt, sel = self._finite(q, "q"), self._finite(gate, "gate"), self._finite(selection, "selection")
        n = len(qt)
        if len(positions) != n:
            raise ValueError("positions must match the number of queries")
        out = torch.zeros(n, cfg.query_heads, cfg.head_dim, dtype=F32, device=self.device)
        width = cfg.block_budget * 4 + 4
        if sel.dtype != torch.int32 or sel.shape != (n, width):
            raise ValueError("selection must be int32[N, width]")
        group = cfg.query_heads // cfg.kv_heads
        for row in range(n):
            count = int(sel[row, -1])
            ids = tuple(int(i) for i in sel[row, :count].tolist())
            if count < 1 or len(set(ids)) != len(ids) or any(i > positions[row] for i in ids):
                raise ValueError("invalid selection: empty, duplicate, or future reference")
            keys, values = self.kv_gather(st, layer, ids)
            for head in range(cfg.query_heads):
                kv = head // group
                logits = (keys[:, kv].float() @ qt[row, head].float()) * cfg.head_dim ** -0.5
                prob = bf(torch.softmax(logits, dim=0))
                u = bf(prob.float() @ values[:, kv].float())
                out[row, head] = u.float()
        gated = bf(out * torch.sigmoid(gt.float()))
        return gated.reshape(n, cfg.query_heads * cfg.head_dim)

    def ple(self, x: TensorHandle, tokens: tuple[int, ...], weights: Mapping[str, TensorHandle], state: StateHandle,
            layer: int, cfg: Geometry) -> Tensor:
        """PLE の残差加算。N-gram 行は FP8 から必要行だけ復元し、token 履歴と conv context を state に保持する。"""
        st = check_state(state)
        h = self._finite(x, "ple input")
        p = f"layers.{layer}.ple."
        n = len(h)
        if len(tokens) != n or any(type(t) is not int or not 0 <= t < cfg.vocab for t in tokens):
            raise ValueError("invalid PLE token")
        # 行 ID は CPU で作る（表は host 常駐なので、引く行 ID を device から読み戻さない）。global は device 上の 0 次元 tensor（float() の同期を避ける。値は同じ）。
        ids: Tensor = ngram_rows(cfg, tokens, st, layer, torch.device("cpu"))
        table_rows = self.host_rows(weights[p + "table"], ids.reshape(-1), "ple table")
        span = (cfg.ple_conv - 1) * cfg.ngram_size
        ctx = self._state(st, f"ple.{layer}.conv", (span, cfg.streams * cfg.hidden), BF)
        out, new_ctx = self.ple_core(h, table_rows, ctx, weights, layer, cfg)
        st.conversation_writes += 1
        st.data[f"ple.{layer}.conv"] = new_ctx.clone()
        return out

    def ple_core(self, h: Tensor, table_rows: Tensor, ctx: Tensor, weights: Mapping[str, TensorHandle], layer: int,
                 cfg: Geometry) -> tuple[Tensor, Tensor]:
        """PLE の device の計算（E-H23 で `ple` から切り出し。式は同じ）。table_rows は引いた N-gram の行（n×heads 行）、ctx は conv の文脈。

        戻りは (残差を足した出力, 次の conv の文脈)。host の表の参照・履歴・state の書込みはしない（graph に入れられる）。
        """
        p = f"layers.{layer}.ple."
        n = len(h)
        table_global = self._finite(weights[p + "table.global"], "ple global").float()
        emb = (self._table_decode(table_rows) * table_global).reshape(n, -1)
        if emb.shape[1] != cfg.ple_dim:
            raise ValueError("PLE embedding width does not match ple_dim")
        emb_b = bf(emb)
        kw, vw = self._dense(weights, p + "key_proj"), self._dense(weights, p + "value_proj")
        if emb_b.device.type == "cuda":
            key = group_rms(bf(torch.nn.functional.linear(emb_b.float(), kw)),
                            self._finite(weights[p + "norm_key"], "norm_key"), cfg.hidden, cfg.eps)
            value = bf(torch.nn.functional.linear(emb_b.float(), vw))
        else:
            key = group_rms(bf(matmul_rows(emb_b.float(), kw)),
                            self._finite(weights[p + "norm_key"], "norm_key"), cfg.hidden, cfg.eps)
            value = bf(matmul_rows(emb_b.float(), vw))
        query = group_rms(h, self._finite(weights[p + "norm_query"], "norm_query"), cfg.hidden, cfg.eps)
        key3 = key.float().reshape(n, cfg.streams, cfg.hidden)
        query3 = query.float().reshape(n, cfg.streams, cfg.hidden)
        gate_raw = bf((key3 * query3).sum(dim=-1) / math.sqrt(cfg.hidden))
        gate = bf(torch.sqrt(gate_raw.float().abs().clamp(min=1e-6)) * torch.sign(gate_raw.float()))
        sg = bf(torch.sigmoid(gate.float()))
        gated = bf(sg.float()[:, :, None] * value.float()[:, None, :]).reshape(n, cfg.streams * cfg.hidden)
        normed = group_rms(gated, self._finite(weights[p + "norm_conv"], "norm_conv"), cfg.hidden, cfg.eps)
        span = (cfg.ple_conv - 1) * cfg.ngram_size
        padded = torch.cat((ctx.float(), normed.float()), dim=0)
        conv_w = self._finite(weights[p + "conv1d.weight"], "conv1d").float()
        raw = torch.zeros(n, cfg.streams * cfg.hidden, dtype=F32, device=self.device)
        for j in range(cfg.ple_conv):
            raw = raw + padded[j * cfg.ngram_size:j * cfg.ngram_size + n] * conv_w[:, j]
        conv = bf(raw)
        out = bf(gated.float() + torch.nn.functional.silu(conv.float()))
        return bf(h.float() + out.float()), bf(padded[-span:])

    def observe(self, logits: TensorHandle) -> tuple[tuple[float, ...], ...]:
        """mask 前の logit の上位 10（同点は ID 昇順）だけを FP64 softmax して token ごとの質量にする。"""
        return tuple(tuple(float(v) for v in row) for row in self.observe_mass(logits).tolist())

    def observe_mass(self, logits: TensorHandle) -> Tensor:
        """observe の質量を device 上の FP64 tensor [N,E] で返す（host へ取り出さない。forward の終わりに 1 回だけ取り出す用）。

        式は `observe` と同じ（上位 10 だけの softmax）。値は同じで、同期だけが無い。
        """
        a = self._finite(logits, "observe").double()
        if a.ndim != 2 or a.shape[1] < 10:
            raise ValueError("observe requires [N,E] with E>=10")
        top = torch.argsort(-a, dim=-1, stable=True)[:, :10]
        return torch.zeros_like(a).scatter(1, top, torch.softmax(a.gather(1, top), dim=-1))

    def logits_stack_host(self, logits: list[Tensor]) -> list[np.ndarray]:
        """層ごとの router の logits を 1 回で host の FP32 の numpy にする（E-H20。BF16 → FP32 は厳密で、層ごとの .cpu() と同じ値）。"""
        if not logits:
            return []
        stacked = torch.stack([lg.float() for lg in logits]).detach().to("cpu")
        return list(stacked.numpy())

    def observe_stack_host(self, masses: list[Tensor]) -> list[np.ndarray]:
        """層ごとの observe_mass を 1 回の取り出しで host の numpy 配列 [N, E] にする（値は observe の tuple 版と同じ）。

        stack して 1 回で host へ移す（層ごとの同期を作らない）。E-H18 実機: Python の tuple にすると prefill の 1 chunk
        （48 層 × 1,680 行 × 512）で約 4,100 万個の float を作り 2.7 秒かかった。pool は FP64 で行を足すだけなので、numpy の
        配列のまま渡す（FP32 の値を FP64 にする変換と行の和は tuple 版と同じで、和は bit 一致）。
        """
        if not masses:
            return []
        stacked = torch.stack(masses).detach().to("cpu")  # [L, N, E]
        return list(stacked.numpy())

    def route(self, logits: TensorHandle, allowed: tuple[int, ...]) -> Route:
        """許可集合の中から上位 10（同点は ID 昇順）を選び、その 10 個だけで softmax する。"""
        a = check_tensor(logits, "route", self.device).float()
        if a.ndim != 2 or len(set(allowed)) != len(allowed) or len(allowed) < 10:
            raise ValueError("allowed set must have 10 or more unique entries")
        if any(type(i) is not int or not 0 <= i < a.shape[1] for i in allowed):
            raise ValueError("allowed set ID out of range")
        order = torch.tensor(sorted(allowed), dtype=torch.int64, device=self.device)
        sub = a[:, order]
        pick = torch.argsort(-sub, dim=-1, stable=True)[:, :10]
        ids = order[pick]
        weights = torch.softmax(a.gather(1, ids), dim=-1)
        return Route(ids, weights)

    def routed_moe(self, x: TensorHandle, route: Route, experts: Mapping[int, Mapping[str, TensorHandle]],
                   expert_map: Mapping[int, int]) -> Tensor:
        """logical ID を slot へ写して、選ばれた expert だけを NVFP4 W4A16 で計算し、logical ID 昇順に加算する。"""
        a = check_tensor(x, "routed input", self.device)
        ids, rw = check_tensor(route.ids, "route ids", self.device), check_tensor(route.weights, "route weights", self.device)
        n = len(a)
        if ids.dtype != torch.int64 or ids.shape != (n, 10) or rw.shape != ids.shape or rw.dtype != F32:
            raise ValueError("invalid route dtype/shape")
        if bool((rw < 0).any()) or not torch.allclose(rw.sum(-1), torch.ones(n, device=self.device), atol=1e-6, rtol=0):
            raise ValueError("route weights are not normalized")
        chosen = sorted({int(v) for v in ids.flatten().tolist()})
        for e in chosen:
            if e not in expert_map or expert_map[e] not in experts or expert_map[e] < 0:
                raise ValueError("expert_map/slot missing")
        if len({expert_map[e] for e in chosen}) != len(chosen):
            raise ValueError("slot alias")
        out = torch.zeros(n, a.shape[1], dtype=F32, device=self.device)
        for e in chosen:
            mask = ids == e
            rows = torch.nonzero(mask.any(dim=1)).flatten()
            weight = (rw * mask.float()).sum(dim=1)[rows]
            w = experts[expert_map[e]]
            xr = a[rows]
            gate = packed_linear(xr, w, "gate")
            up = packed_linear(xr, w, "up")
            mixed = bf(bf(torch.nn.functional.silu(gate.float())).float() * up.float())
            down = packed_linear(mixed, w, "down")
            out[rows] = out[rows] + down.float() * weight[:, None]
        return bf(out)

    def shared_expert(self, x: TensorHandle, weights: Mapping[str, TensorHandle], prefix: str) -> Tensor:
        """shared SwiGLU と scalar sigmoid gate（shared_expert_gate は BF16 の [1,H]）。"""
        a = self._finite(x, "shared input")
        gate = self.linear(a, weights, prefix + "shared_expert.gate_proj.weight")
        up = self.linear(a, weights, prefix + "shared_expert.up_proj.weight")
        mixed = bf(bf(torch.nn.functional.silu(gate.float())).float() * up.float())
        down = self.linear(mixed, weights, prefix + "shared_expert.down_proj.weight")
        scalar_gate = self.linear(a, weights, prefix + "shared_expert_gate.weight").float()
        return bf(down.float() * torch.sigmoid(scalar_gate))

    def new_state(self, cfg: Geometry, identity: str) -> RefState:
        """空の単一 sequence 状態。identity は空でない必要がある。"""
        if not identity:
            raise ValueError("state identity is empty")
        return RefState(cfg, identity)

    def _conversation_state(self, state: StateHandle) -> RefState:
        """長期印の対応は派生が宣言する（reference と torch_device の QSA 経路）。未宣言の派生は BLOCK する。"""
        if type(self) is not ReferenceBackend and not getattr(type(self), "conversation_supported", False):
            raise BlockError("BLOCK conversation checkpoint is not declared for this backend (not implemented)")
        return check_state(state)

    def snapshot_conversation(self, state: StateHandle, position: int) -> Any:
        """会話boundaryの長さと小状態だけを捕捉する（fullへのfallback無し）。"""
        from vtrino_engine.backends.reference.conversation import capture

        return capture(self._conversation_state(state), position)

    def validate_conversation(self, state: StateHandle, mark: object, position: int) -> None:
        """LRUのI/Oより前に境界印とlive全層のschemaを照合する。"""
        from vtrino_engine.backends.reference.conversation import validate

        validate(self._conversation_state(state), mark, position)

    def restore_conversation(self, state: StateHandle, mark: Any, position: int) -> None:
        """同じlive storeのprefixをsliceし、上書きされる小状態だけを戻す。"""
        from vtrino_engine.backends.reference.conversation import restore

        restore(self._conversation_state(state), mark, position)

    def conversation_revision(self, state: StateHandle, position: int) -> tuple[object, ...]:
        """terminalはliveの照合だけ。tensor/pool/LRUのコピーを作らない。"""
        from vtrino_engine.backends.reference.conversation import layout

        st = self._conversation_state(state)
        layout(st, position)
        return st.conversation_epoch, st.conversation_writes, st.owner, st.cfg, st.identity

    def discard_conversation(self, state: StateHandle, *, release: bool = True) -> None:
        """長期印を失効する。referenceに共有holderは無く、release=Falseも同じ印消費。"""
        check_state(state).retire_conversation()

    def snapshot_draft_conversation(self, source: object, position: int, layers: tuple[int, ...], hidden: int) -> object:
        """drafter boundaryをbackend固有のcompact storageへ保存する。"""
        from vtrino_engine.backends.reference.draft_source import compact_snapshot

        return compact_snapshot(source, position, layers, hidden)

    def validate_draft_conversation(self, source: object, saved: object, position: int, layers: tuple[int, ...], hidden: int) -> None:
        """tapのschemaをstate/LRUの変更より前に照合する。"""
        from vtrino_engine.backends.reference.draft_source import validate_compact

        validate_compact(source, saved, position, layers, hidden)

    def restore_draft_conversation(self, source: object, saved: Any) -> None:
        """検査済みcompact tapから既存drafterへ戻す。"""
        from vtrino_engine.backends.reference.draft_source import restore_compact

        restore_compact(source, saved)

    def draft_conversation_position(self, source: object) -> tuple[int, int, int] | None:
        """terminalのtapはliveの観測数・revision・ownerだけ。snapshot/配列コピーを作らない。"""
        target = getattr(source, "inner", source)
        observed = getattr(target, "observed", None)
        revision = getattr(target, "_conversation_revision", None)
        return (observed, revision, id(target)) if type(observed) is int and type(revision) is int else None

    def snapshot(self, state: StateHandle) -> RefState:
        """独立した不変コピー（CPU 参照の小ケース専用。本番は有効長＋小状態だけを保存する）。"""
        st = check_state(state)
        return RefState(st.cfg, st.identity, st.owner, clone_data(st.data), frozen=True)

    def restore(self, state: StateHandle, checkpoint: StateHandle) -> None:
        """同じ owner・identity・geometry の checkpoint だけを戻す。"""
        st, ck = check_state(state), check_state(checkpoint)
        if st.frozen or not ck.frozen or st.owner is not ck.owner or st.identity != ck.identity or st.cfg != ck.cfg:
            raise ValueError("checkpoint binding mismatch")
        if ck.light is not None:
            raise BlockError("BLOCK a light checkpoint must be restored with restore_light")
        st.retire_conversation()
        st.data = clone_data(ck.data)

    def snapshot_light(self, state: StateHandle) -> RefState:
        """E-H12c: 次の 1 forward だけを戻すための軽い checkpoint（値を複製しない。dict の浅い写しと、常駐 buffer の面の印）。

        前提: forward は状態の値を置き換える（KV は torch.cat で新しい tensor、GDN の参照の式・FLA の eager は新しい tensor、
        indexer・PLE の conv・N-gram の履歴も新しい値）。その場で書き換えるのは graph の GDN の常駐 buffer だけで、これは 2 面に
        して書く面を読む面と分けた（torch_device）。印の面がその後に書かれていれば restore_light は BLOCK（黙って壊れた値に戻さない）。
        """
        st = check_state(state)
        return RefState(st.cfg, st.identity, st.owner, dict(st.data), frozen=True, light=self._light_guards(st))

    def restore_light(self, state: StateHandle, checkpoint: StateHandle) -> None:
        """軽い checkpoint を戻す（同じ owner・identity・geometry、指している面が書かれていないこと）。"""
        st, ck = check_state(state), check_state(checkpoint)
        if st.frozen or not ck.frozen or st.owner is not ck.owner or st.identity != ck.identity or st.cfg != ck.cfg:
            raise ValueError("checkpoint binding mismatch")
        if ck.light is None:
            raise BlockError("BLOCK restore_light needs a light checkpoint (snapshot_light)")
        if self._light_stale(ck.light):
            raise BlockError("BLOCK the light checkpoint is stale (its resident GDN buffer was overwritten by a later forward)")
        st.conversation_writes += 1
        st.data = dict(ck.data)

    def _light_guards(self, st: RefState) -> tuple[tuple[object, int, int], ...]:
        """軽い checkpoint が指す常駐 buffer の面（CPU 参照はその場で書き換える状態を持たないので無い）。"""
        del st
        return ()

    def _light_stale(self, guards: tuple[tuple[Any, int, int], ...]) -> bool:
        """軽い checkpoint の指す面が後から書かれたか（CPU 参照は印を作らないので、印があれば戻せない扱いにする）。"""
        return bool(guards)

    def state_bytes(self, state: StateHandle) -> int:
        """保持している tensor payload の byte 数。"""
        return state_nbytes(check_state(state).data)

    def synchronize(self) -> None:
        """CPU 参照は各呼出しが同期的に完了する。"""

    def sample(self, logits: TensorHandle, policy: Sampling, history: tuple[int, ...], *, uniform: float) -> int:
        """繰返し・presence/frequency・temperature・top-k・min-p・top-p を順に掛け、注入 uniform で抽選する。"""
        a = check_tensor(logits, "sample", self.device).double().clone()
        if a.ndim != 1 or a.numel() < 1 or not 0.0 <= uniform < 1.0:
            raise ValueError("invalid sample logits/uniform")
        if policy.temperature < 0 or not 0 < policy.top_p <= 1 or not 0 <= policy.min_p <= 1 or policy.repetition <= 0:
            raise ValueError("invalid sampling policy")
        if type(policy.top_k) is not int or policy.top_k < 0:
            raise ValueError("top_k must be an integer ≥ 0")
        if any(type(t) is not int or not 0 <= t < a.numel() for t in history):
            raise ValueError("history token ID out of range")
        counts = torch.bincount(torch.tensor(history, dtype=torch.int64, device=self.device), minlength=a.numel()) if history else torch.zeros(a.numel(), dtype=torch.int64, device=self.device)
        seen = counts > 0
        penal = torch.where(a > 0, a / policy.repetition, a * policy.repetition)
        a = torch.where(seen, penal, a)
        a = a - policy.presence * seen.double() - policy.frequency * counts.double()
        if policy.temperature == 0:
            best = a.max()
            return int(torch.nonzero(a == best)[0, 0])
        a = a / policy.temperature
        order = torch.argsort(-a, stable=True)
        if policy.top_k:
            order = order[: policy.top_k]
        probs = torch.softmax(a[order], dim=0)
        keep = probs >= probs[0] * policy.min_p
        order, probs = order[keep], probs[keep]
        cum = probs.cumsum(0)
        keep_top_p = (cum - probs) < policy.top_p
        order, probs = order[keep_top_p], probs[keep_top_p]
        probs = probs / probs.sum()
        index = int(torch.searchsorted(probs.cumsum(0), torch.tensor(uniform, dtype=torch.float64, device=self.device), right=True))
        return int(order[min(index, len(order) - 1)])


def dense_matrix(weights: Mapping[str, TensorHandle], name: str, device: torch.device | None = None) -> Tensor:
    """行列として読む重みを FP32 で返す。BF16 はそのまま、E4M3 code は name+'.scale'（BF16 block128）で復元する。

    FP8 の復元値が BF16 で厳密に表せない時・scale が無い時・BF16 に scale が混入した時は拒否する
    （code の値をそのまま掛ける誤りを黙って通さない）。linear・HC・indexer・PLE の射影が共通に使う。
    """
    w = check_tensor(weights[name], name, device)
    if w.dtype == BF:
        if name + ".scale" in weights:
            raise ValueError(f"{name}: scale mixed into BF16 weight")
        return w.float()
    if w.dtype == torch.uint8:
        if name + ".scale" not in weights:
            raise ValueError(f"{name}: FP8 code has no block scale")
        scale = check_tensor(weights[name + ".scale"], name + ".scale", w.device)
        if name + ".global" in weights:
            global_ = check_tensor(weights[name + ".global"], name + ".global", w.device)
            if scale.dtype != torch.uint8 or global_.dtype != F32:
                raise ValueError(f"{name}: NVFP4 block scale must be U8 and global scale must be F32")
            return nvfp4_decode(w, scale, global_).float()
        if scale.dtype != BF:
            raise ValueError(f"{name}: FP8 block scale must be BF16")
        wf = block_dequant(w, scale)
        if not torch.equal(bf(wf).float(), wf):
            raise ValueError(f"{name}: FP8 restored value cannot be represented exactly in BF16 (rounding would be involved; BLOCK)")
        return wf
    raise ValueError(f"{name}: unsupported weight dtype {w.dtype}")


def block_dequant(codes: Tensor, scale: Tensor) -> Tensor:
    """E4M3 block128 を FP32 へ復元（scale は BF16、128×128 の格子）。"""
    rows, cols = codes.shape
    expanded = scale.float().repeat_interleave(BLOCK_FP8, dim=0)[:rows].repeat_interleave(BLOCK_FP8, dim=1)[:, :cols]
    return e4m3_decode(codes) * expanded


def packed_linear(x: Tensor, w: Mapping[str, TensorHandle], proj: str) -> Tensor:
    """canonical NVFP4 の1射影を復元して BF16 で積和する（復元は計算直前だけ）。

    global の正値検査は読込み時（nvfp4_global_checked）へ移し、ここでは同期しない（float() を呼ばない）。
    """
    data = check_tensor(w[proj], proj, x.device)
    block = check_tensor(w[proj + ".scale"], proj + ".scale", x.device)
    global_ = check_tensor(w[proj + ".global"], proj + ".global", x.device)  # 正値の検査は読込み時（nvfp4_global_checked）
    weight = nvfp4_decode(data, block, global_)
    return bf(matmul_rows(x.float(), weight.float()))


def ngram_rows(cfg: Geometry, tokens: tuple[int, ...], st: RefState, layer: int, device: torch.device) -> Tensor:
    """N-gram の全体行 ID を、token 履歴の状態付きで求める（式は ngram_math.ngram_row_ids が正本）。"""
    key = f"ngram.{layer}.history"
    history: list[int] = list(cast(list[int], st.data.get(key, [cfg.eos] * (cfg.ngram_size - 1))))
    rows, history = ngram_row_ids(cfg, tokens, history)
    st.conversation_writes += 1
    st.data[key] = history
    heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram
    return torch.tensor(rows, dtype=torch.int64, device=device).reshape(len(tokens), heads)


def _state_tensor(st: RefState, key: str, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> Tensor:
    """未作成の recurrent/context だけを明示的にゼロ初期化する（上流の数学的ゼロ初期状態）。"""
    value = st.data.get(key)
    if value is None:
        return torch.zeros(shape, dtype=dtype, device=device)
    if not isinstance(value, Tensor):
        raise TypeError(f"{key}: state must be a tensor")
    if tuple(value.shape) != shape or value.dtype != dtype:
        raise ValueError(f"{key}: state shape/dtype mismatch")
    return check_tensor(value, key, device)


def _get(st: RefState, key: str) -> Tensor:
    """KV の内部 tensor。"""
    value = st.data.get(key)
    if value is None:
        raise ValueError(f"{key} is missing")
    if not isinstance(value, Tensor):
        raise TypeError(f"{key} must be a tensor")
    return value


def _append(st: RefState, key: str, value: Tensor) -> None:
    """末尾へ連結する。"""
    old = st.data.get(key)
    st.data[key] = value.clone() if old is None else torch.cat((cast(Tensor, old), value), dim=0)


def _kv_length(st: RefState, key: str) -> int:
    """層の有効長（K の行数）。未作成は0。"""
    value = st.data.get(key + ".k")
    return 0 if value is None else len(cast(Tensor, value))
