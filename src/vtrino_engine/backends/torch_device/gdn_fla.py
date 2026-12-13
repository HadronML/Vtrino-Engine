"""E-H9: GDN の FLA（fla-core 0.5.2、MIT）経路。式は参照 `ReferenceBackend.gdn`（backends/reference/ops.py）と同じ。

再利用（V1-Flash の学習側と同じ kernel 構成にする）:
- binding: Vtrino-V1-Flash/src/vtrino/analysis/gdn_fla_binding.py の BINDING_ID（17 行）・REQUIRED_ENV（18-23 行）・
  source manifest（gdn_fla_source_manifest.json を byte 一致で写した。全 314 member の SHA）・dispatch の無効化の検査（208-225 行）。
- 呼出しの引数: gdn_fla_adapter.py:248-256（chunk_size=64、state_v_first=False、use_qk_l2norm_in_kernel=False、
  use_gate_in_kernel=False、use_beta_sigmoid_in_kernel=False、allow_neg_eigval=False）。外部 L2 は FLA の l2norm（eps 1e-6、
  BF16 出力、gdn_fla_adapter.py:420-423）。g（log 空間）・beta は FP32 で外で作る（gdn_fla_adapter.py:427-429）。
- 違い: V1-Flash の初回 binding は SM120 限定（学習の資格）。Engine は推論の経路として sm_80 以上（3060 の sm_86 を含む）を受ける。
  decode（1 token）は fused_recurrent（同じ数式の逐次 kernel）、prefill・検証 block（複数 token）は chunk（chunk64）。

形（FLA 0.5.2 の source で確認）: q・k は [1, T, H, K]（head 展開しない。GVA は kernel が i_h = i_hv // (HV//H) で割り当てる。
参照の head_map = arange(vh) // (vh // kh) と同じ）、v は [1, T, HV, V]、g・beta は [1, T, HV] の FP32、状態は [1, HV, K, V] の FP32
（参照の [vh, kd, vd] に先頭の 1 を足しただけ。転置しない）。出力 o は v の dtype（BF16）。

FLA は CUDA の経路でだけ遅延 import する（CPU・Mac の import を軽く保つ）。import 前に REQUIRED_ENV を固定する必要がある
（FLA は import 時に読む）。既に import 済みの FLA は flags を証明できないため BLOCK する。
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from importlib import metadata
from pathlib import Path
from typing import Any, Protocol

import torch
from torch import Tensor

from vtrino_engine.backends.base import Geometry
from vtrino_engine.backends.handles import StateHandle, TensorHandle
from vtrino_engine.backends.reference.ops import BF, F32, bf
from vtrino_engine.backends.reference.state import check_handle, check_state
from vtrino_engine.errors import BlockError

BINDING_ID = "fla-core-0.5.2.triton.gdn.chunk64.gva16x48.external-l2-fp32-gbeta.kv-state"
REQUIRED_ENV: dict[str, str] = {
    "FLA_DISABLE_BACKEND_DISPATCH": "1",
    "FLA_USE_FAST_OPS": "0",
    "FLA_CACHE_MODE": "disabled",
    "FLA_USE_TMA": "0",
}
FLA_VERSION = "0.5.2"
SDIST_SHA256 = "9360fc412f784c1c8f05c320ec2902d5d968764178c9b8a92efc919e17a39680"
SOURCE_MANIFEST_SHA256 = "0a9f38389990ec3b1ad1fef66ce0f86fb8b02b2c72311b5b4fb6e8bfa40d9143"  # V1-Flash の manifest と byte 一致
CHUNK_SIZE = 64
MIN_SM = (8, 0)
# decode（1 token）と検証 block（最大 8 token）は fused_recurrent（FP32 の状態で逐次、参照と同じ順）。それより長い prefill は chunk64。
# E-H9 の実測（tf_parity_real、3060）: chunk は状態を BF16 に丸めて w·h・q·h を取るため、大きい初期状態からの短い block で
# 予測の差（v − k·S）の打消しに誤差が拡大し、検証 block B=4 で層出力の相対 L2 が 0.051（受入れ基準 a' の 3e-2 を超える）。
# fused_recurrent は B=4・8 でも 1 token ずつ同じ FP32 の式を回すので、検証 block と decode の GDN の値が一致する。
RECURRENT_MAX_TOKENS = 8


class GDNKernels(Protocol):
    """FLA の 3 つの口（外部 L2・decode の逐次・複数 token の chunk）。CUDA は FLA、検査は同じ数式の CPU 代用を渡す。"""

    eps: float

    def check(self) -> None:
        """binding の検査（graph の再生の前に呼ぶ。FLA の Python 側を通らない再生でも差替えを検出する）。"""
        ...

    def l2norm(self, x: Tensor) -> Tensor:
        """[1, T, H, K] の BF16 を最後の軸で L2 正規化し BF16 で返す。"""
        ...

    def recurrent(self, q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor, scale: float, h0: Tensor) -> tuple[Tensor, Tensor]:
        """1 token の逐次（o [1,T,HV,V] BF16、最終状態 [1,HV,K,V] FP32）。"""
        ...

    def chunk(self, q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor, scale: float, h0: Tensor) -> tuple[Tensor, Tensor]:
        """複数 token の chunk64（形は recurrent と同じ）。"""
        ...


def _manifest_path() -> Path:
    """写した source manifest の場所（package の data）。"""
    return Path(__file__).with_name("gdn_fla_source_manifest.json")


def source_manifest() -> dict[str, Any]:
    """V1-Flash と同じ source manifest を読み、bytes の SHA・schema・版・sdist の SHA を検査する。改変は BLOCK。"""
    raw = _manifest_path().read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_MANIFEST_SHA256:
        raise BlockError("BLOCK FLA source manifest bytes differ from the pinned copy of the V1-Flash manifest")
    result: dict[str, Any] = json.loads(raw.decode("utf-8"))
    if result.get("schema") != "vtrino.train.gdn.fla-source.v1" or result.get("version") != FLA_VERSION:
        raise BlockError("BLOCK unknown FLA source manifest schema/version")
    if result.get("sdist_sha256") != SDIST_SHA256:
        raise BlockError("BLOCK FLA sdist binding mismatch")
    return result


def verify_source_files(root: Path, expected: Mapping[str, str]) -> dict[str, str]:
    """root の中の実ファイルだけを固定 hash と照合する（V1-Flash の verify_source_files と同じ規則。source は実行しない）。"""
    if not expected:
        raise BlockError("BLOCK empty FLA source set")
    root = root.resolve(strict=True)
    actual: dict[str, str] = {}
    for name, digest in expected.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or len(digest) != 64:
            raise BlockError(f"BLOCK invalid FLA source path/hash: {name}")
        path = root / relative
        try:
            real = path.resolve(strict=True)
            if not real.is_relative_to(root) or path.is_symlink():
                raise BlockError(f"BLOCK FLA source is a symlink or outside the root: {name}")
            actual[name] = hashlib.sha256(real.read_bytes()).hexdigest()
        except OSError as exc:
            raise BlockError(f"BLOCK cannot read FLA source: {name}") from exc
        if actual[name] != digest:
            raise BlockError(f"BLOCK FLA source hash mismatch: {name}")
    return actual


def validate_environment() -> None:
    """REQUIRED_ENV（非秘密の flags）だけを読む。不足・不一致は BLOCK（環境は変えない）。"""
    for name, expected in REQUIRED_ENV.items():
        if os.environ.get(name) != expected:
            raise BlockError(f"BLOCK set {name}={expected} before importing FLA (the FLA binding reads it at import)")


def pin_environment() -> None:
    """FLA を import する前なら、未設定の REQUIRED_ENV を固定値で入れる（E-H10、CUDA の既定の経路で FLA を使うため）。

    既に別の値が設定されていれば変えない（`validate_environment` が BLOCK する）。FLA が既に import 済みなら何もしない
    （import 時の flags は変えられない。`load_runtime` の検査に任せる）。flags は非秘密の動作指定だけ。
    """
    if any(n == "fla" or n.startswith("fla.") for n in sys.modules):
        return
    for name, expected in REQUIRED_ENV.items():
        os.environ.setdefault(name, expected)


def _loaded_sources(root: Path, expected: Mapping[str, str]) -> None:
    """実際に import された FLA の module の path・hash を照合する（固定の root の外・未固定の source は BLOCK）。"""
    for name, module in tuple(sys.modules.items()):
        if name != "fla" and not name.startswith("fla."):
            continue
        path = getattr(module, "__file__", None)
        if path is None:
            raise BlockError(f"BLOCK FLA module has no file: {name}")
        real = Path(path).resolve()
        if not real.is_relative_to(root):
            raise BlockError(f"BLOCK FLA module is outside the pinned root: {name}")
        relative = str(real.relative_to(root))
        if expected.get(relative) != hashlib.sha256(real.read_bytes()).hexdigest():
            raise BlockError(f"BLOCK imported FLA source is not pinned or differs: {name}")


@dataclass(frozen=True)
class FLARuntime:
    """読込み時に検査した FLA の公開 callable と記録。呼出しごとに軽い検査（環境・callable の同一性・dispatch）をする。"""

    chunk_fn: Any
    recurrent_fn: Any
    l2norm_fn: Any
    record: dict[str, Any]

    def check(self) -> None:
        """環境・公開 callable の差替え・dispatch の有効化・autocast を検出する（黙って別経路を使わない）。"""
        validate_environment()
        public = sys.modules["fla.ops.gated_delta_rule"]
        if (self.chunk_fn is not public.chunk_gated_delta_rule or self.recurrent_fn is not public.fused_recurrent_gated_delta_rule
                or self.l2norm_fn is not sys.modules["fla.modules.l2norm"].l2norm):
            raise BlockError("BLOCK FLA public callables changed after binding")
        if getattr(sys.modules["fla.ops.backends"], "_DISPATCH_DISABLED", None) is not True:
            raise BlockError("BLOCK FLA backend dispatch is not disabled")
        if torch.is_autocast_enabled("cuda"):
            raise BlockError("BLOCK autocast is not allowed on the FLA path (implicit dtype conversion)")


@lru_cache(maxsize=1)
def load_runtime() -> FLARuntime:
    """CUDA の FLA を 1 回だけ import して検査する（版・sdist・全 source の hash・dispatch・TMA・cache・sm）。fallback はしない。"""
    validate_environment()
    if any(n == "fla" or n.startswith("fla.") for n in sys.modules):
        raise BlockError("BLOCK FLA is already imported; its import-time flags cannot be proven (a new process is required)")
    try:
        dist = metadata.distribution("fla-core")
        importlib.import_module("triton")
    except (ImportError, metadata.PackageNotFoundError) as exc:
        raise BlockError("BLOCK fla-core 0.5.2 and triton are required for the FLA GDN path (no CPU fallback)") from exc
    if dist.version != FLA_VERSION:
        raise BlockError(f"BLOCK fla-core version mismatch: {dist.version}")
    manifest = source_manifest()
    root = Path(str(dist.locate_file(""))).resolve()
    expected: dict[str, str] = manifest["files"]
    verify_source_files(root, expected)
    if not torch.cuda.is_available() or torch.version.cuda is None:
        raise BlockError("BLOCK the FLA GDN path needs CUDA torch")
    index = torch.cuda.current_device()
    sm = tuple(torch.cuda.get_device_capability(index))
    if sm < MIN_SM:
        raise BlockError(f"BLOCK the FLA GDN path needs sm_80 or newer: sm_{sm[0]}{sm[1]}")
    public = importlib.import_module("fla.ops.gated_delta_rule")
    norm = importlib.import_module("fla.modules.l2norm")
    if getattr(sys.modules["fla"], "__version__", None) != FLA_VERSION:
        raise BlockError("BLOCK imported FLA version mismatch")
    _loaded_sources(root, expected)
    device_config = sys.modules["fla.utils._device"]
    cache_config = sys.modules["fla.ops.utils.cache"]
    if device_config.IS_TMA_SUPPORTED or cache_config.FLA_CACHE_MODE.value != "disabled":
        raise BlockError("BLOCK FLA TMA/cache settings differ from the pinned values")
    record = {"binding_id": BINDING_ID, "fla_core": dist.version, "sm": list(sm), "device_index": index,
              "chunk_size": CHUNK_SIZE, "state_v_first": False, "flags": dict(REQUIRED_ENV), "source_root": str(root)}
    runtime = FLARuntime(public.chunk_gated_delta_rule, public.fused_recurrent_gated_delta_rule, norm.l2norm, record)
    runtime.check()
    return runtime


class FLAKernels:
    """FLA の 3 つの口（V1-Flash の binding と同じ引数）。呼出しごとに `FLARuntime.check` を通す。"""

    def __init__(self, runtime: FLARuntime, eps: float) -> None:
        """runtime（読込み時に検査済み）と、外部 L2 の eps（V1-Flash と同じ 1e-6 だけを受ける）。"""
        if eps != 1e-6:
            raise BlockError(f"BLOCK the FLA binding uses L2 eps 1e-6: {eps}")
        self.rt = runtime
        self.eps = eps

    def check(self) -> None:
        """binding の検査（`FLARuntime.check`）。"""
        self.rt.check()

    def l2norm(self, x: Tensor) -> Tensor:
        """FLA の外部 L2（FP32 で x / sqrt(Σx²+eps)、BF16 出力）。"""
        out: Tensor = self.rt.l2norm_fn(x, eps=self.eps, output_dtype=BF)
        return out

    def _kwargs(self, scale: float, h0: Tensor) -> dict[str, Any]:
        return {"scale": scale, "initial_state": h0, "output_final_state": True, "use_qk_l2norm_in_kernel": False,
                "use_gate_in_kernel": False, "use_beta_sigmoid_in_kernel": False, "allow_neg_eigval": False,
                "state_v_first": False, "cu_seqlens": None}

    def recurrent(self, q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor, scale: float, h0: Tensor) -> tuple[Tensor, Tensor]:
        """decode（1 token）の fused_recurrent。"""
        self.rt.check()
        o, ht = self.rt.recurrent_fn(q=q, k=k, v=v, g=g, beta=beta, **self._kwargs(scale, h0))
        return o, ht

    def chunk(self, q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor, scale: float, h0: Tensor) -> tuple[Tensor, Tensor]:
        """prefill・検証 block（複数 token）の chunk64（V1-Flash の adapter と同じ引数）。"""
        self.rt.check()
        o, ht = self.rt.chunk_fn(q=q, k=k, v=v, g=g, beta=beta, cu_seqlens_cpu=None, cp_context=None, A_log=None, dt_bias=None,
                                 chunk_size=CHUNK_SIZE, **self._kwargs(scale, h0))
        return o, ht


def _state_value(backend: Any, st: Any, key: str, shape: tuple[int, ...], dtype: torch.dtype, *, skip_finite: bool = False) -> Tensor:
    """state の値（未作成は数学的ゼロ）。形・dtype は即時に検査し、有限検査は backend の `_finite`（CUDA は forward 末）。"""
    value = st.data.get(key)
    if value is None:
        return torch.zeros(shape, dtype=dtype, device=backend.device)
    if not isinstance(value, Tensor) or tuple(value.shape) != shape or value.dtype != dtype:
        raise ValueError(f"{key}: state shape/dtype mismatch")
    checked = check_handle(value, key, backend.device)
    if skip_finite:
        return checked
    out: Tensor = backend._finite(checked, key)
    return out


def gdn_core(backend: Any, kernels: GDNKernels, a: Tensor, weights: Mapping[str, TensorHandle], conv_ctx: Tensor, recur: Tensor,
             layer: int, cfg: Geometry) -> tuple[Tensor, Tensor, Tensor]:
    """GDN 1 層の計算（状態を書かない純粋な形）。戻りは（出力 BF16[N,H], 新しい conv context BF16[C,w-1], 新しい再帰 FP32[vh,kd,vd]）。

    参照（ops.py の gdn）と同じ式・同じ丸めの位置。違いは、L2 と再帰を `kernels`（FLA）で行い、q・k を head 展開せずに渡すことだけ。
    """
    from vtrino_engine.backends.torch_device.fused_routed_int8 import (
        gdn_conv1d_silu_capture_cuda,
        gdn_gate_beta_cuda,
        gdn_norm_gate_cuda,
    )

    p = f"layers.{layer}.linear_attn."
    n, kh, kd, vh, vd = len(a), cfg.key_heads, cfg.key_dim, cfg.value_heads, cfg.value_dim
    channels = 2 * kh * kd + vh * vd
    proj = backend.linear(a, weights, p + "in_proj_qkv.weight")
    conv_w_t = backend._finite(weights[p + "conv1d.weight"], "conv1d")
    fused_conv = gdn_conv1d_silu_capture_cuda(conv_ctx, proj, conv_w_t, capture_all=False)
    if fused_conv is not None:
        conv, new_ctx = fused_conv
    else:
        hist = torch.cat((conv_ctx.float().T, proj.float()), dim=0)
        conv_w = conv_w_t.float()
        raw = torch.zeros(n, channels, dtype=F32, device=a.device)
        for j in range(cfg.conv_width):
            raw = raw + hist[j:j + n] * conv_w[:, j]
        conv = bf(torch.nn.functional.silu(raw))
        new_ctx = bf(hist[-(cfg.conv_width - 1):].T)
    split = kh * kd
    q = kernels.l2norm(conv[:, :split].reshape(1, n, kh, kd))
    k = kernels.l2norm(conv[:, split:2 * split].reshape(1, n, kh, kd))
    v = conv[:, 2 * split:].reshape(1, n, vh, vd)
    a_proj_bf = backend.linear(a, weights, p + "in_proj_a.weight")
    b_proj_bf = backend.linear(a, weights, p + "in_proj_b.weight")
    z_bf = backend.linear(a, weights, p + "in_proj_z.weight").reshape(n, vh, vd)
    a_log_t = backend._finite(weights[p + "A_log"], "A_log")
    dt_bias_t = backend._finite(weights[p + "dt_bias"], "dt_bias")
    fused_gb = gdn_gate_beta_cuda(a_proj_bf, b_proj_bf, a_log_t, dt_bias_t)
    if fused_gb is not None:
        g, beta = fused_gb
    else:
        g = (-torch.exp(a_log_t.float()) * torch.nn.functional.softplus(a_proj_bf.float() + dt_bias_t.float())).reshape(1, n, vh)
        beta = torch.sigmoid(b_proj_bf.float()).reshape(1, n, vh)
    scan = kernels.recurrent if n <= RECURRENT_MAX_TOKENS else kernels.chunk
    u, final = scan(q, k, v, g, beta, kd ** -0.5, recur.reshape(1, vh, kd, vd))
    if u.dtype != BF or tuple(u.shape) != (1, n, vh, vd) or final.dtype != F32 or tuple(final.shape) != (1, vh, kd, vd):
        raise BlockError("BLOCK GDN kernel returned an unexpected output/state shape or dtype")
    norm_w_t = backend._finite(weights[p + "norm.weight"], "gdn norm")
    y_flat = gdn_norm_gate_cuda(u[0], z_bf, norm_w_t, cfg.eps)
    if y_flat is None:
        uf = u[0].float()
        y_flat = bf(uf * torch.rsqrt(uf.square().mean(dim=-1, keepdim=True) + cfg.eps) * norm_w_t.float() * torch.sigmoid(z_bf.float())).reshape(n, vh * vd)
    out = backend.linear(y_flat, weights, p + "out_proj.weight")
    return out, new_ctx, final[0]


def gdn_core_capture(backend: Any, kernels: GDNKernels, a: Tensor, weights: Mapping[str, TensorHandle], conv_ctx: Tensor,
                     recur: Tensor, layer: int, cfg: Geometry, *,
                     ctx_out: Tensor | None = None, s_out: Tensor | None = None) -> tuple[Tensor, list[tuple[Tensor, Tensor]]]:
    """E-H20: 検証 block の GDN を、行ごとの状態を取りながら計算する（投機の状態の切替え E-H21 の行ごとの経路の代わり）。

    射影・conv・L2・g・beta・出力の norm と射影は全行で 1 回（どれも行ごとに独立）。再帰だけを 1 token ずつ
    `kernels.recurrent`（T=1、行ごとの経路と同じ呼出し）で回し、各 token の後の (conv context, 再帰状態) を返す。
    行ごとの経路との違いは、行列の積を複数行で 1 回にすることだけ（CUDA の linear が行ごとに独立なら bit 一致。実機で検査する）。
    """
    from vtrino_engine.backends.torch_device.fused_routed_int8 import (
        gdn_conv1d_silu_capture_cuda,
        gdn_gate_beta_cuda,
        gdn_norm_gate_cuda,
        gdn_recur_capture_cuda,
    )

    p = f"layers.{layer}.linear_attn."
    n, kh, kd, vh, vd = len(a), cfg.key_heads, cfg.key_dim, cfg.value_heads, cfg.value_dim
    channels = 2 * kh * kd + vh * vd
    w = cfg.conv_width
    proj = backend.linear(a, weights, p + "in_proj_qkv.weight")
    conv_w_t = backend._finite(weights[p + "conv1d.weight"], "conv1d")
    fused_conv = gdn_conv1d_silu_capture_cuda(conv_ctx, proj, conv_w_t, capture_all=True, ctx_out=ctx_out)
    ctx_all: Tensor | None = None
    hist: Tensor | None = None
    if fused_conv is not None:
        conv, ctx_all = fused_conv
    else:
        hist = torch.cat((conv_ctx.float().T, proj.float()), dim=0)
        conv_w = conv_w_t.float()
        raw = torch.zeros(n, channels, dtype=F32, device=a.device)
        for j in range(w):
            raw = raw + hist[j:j + n] * conv_w[:, j]
        conv = bf(torch.nn.functional.silu(raw))
        if ctx_out is not None:
            for j in range(n):
                ctx_out[j].copy_(bf(hist[j + 1:j + w].T))
            ctx_all = ctx_out
    split = kh * kd
    q = kernels.l2norm(conv[:, :split].reshape(1, n, kh, kd))
    k = kernels.l2norm(conv[:, split:2 * split].reshape(1, n, kh, kd))
    v = conv[:, 2 * split:].reshape(1, n, vh, vd)
    a_proj_bf = backend.linear(a, weights, p + "in_proj_a.weight")
    b_proj_bf = backend.linear(a, weights, p + "in_proj_b.weight")
    z_bf = backend.linear(a, weights, p + "in_proj_z.weight").reshape(n, vh, vd)
    a_log_t = backend._finite(weights[p + "A_log"], "A_log")
    dt_bias_t = backend._finite(weights[p + "dt_bias"], "dt_bias")
    fused_gb = gdn_gate_beta_cuda(a_proj_bf, b_proj_bf, a_log_t, dt_bias_t)
    if fused_gb is not None:
        g, beta = fused_gb
    else:
        g = (-torch.exp(a_log_t.float()) * torch.nn.functional.softplus(a_proj_bf.float() + dt_bias_t.float())).reshape(1, n, vh)
        beta = torch.sigmoid(b_proj_bf.float()).reshape(1, n, vh)

    fused = gdn_recur_capture_cuda(q, k, v, g, beta, recur, kd ** -0.5, s_out=s_out)
    if fused is not None:
        u_bf, s_all = fused
        if ctx_all is not None:
            states = [(ctx_all[j], s_all[j]) for j in range(n)]
        else:
            assert hist is not None
            states = [(bf(hist[j + 1:j + w].T), s_all[j]) for j in range(n)]
    else:
        state = recur.reshape(1, vh, kd, vd)
        outs: list[Tensor] = []
        states = []
        for j in range(n):
            # 1 行の経路と同じ連続した配置で渡す（view のままだと stride が変わり、kernel の積和の順が変わり得る）
            u_j, state = kernels.recurrent(q[:, j:j + 1].contiguous(), k[:, j:j + 1].contiguous(), v[:, j:j + 1].contiguous(),
                                           g[:, j:j + 1].contiguous(), beta[:, j:j + 1].contiguous(), kd ** -0.5, state)
            if u_j.dtype != BF or tuple(u_j.shape) != (1, 1, vh, vd) or state.dtype != F32 or tuple(state.shape) != (1, vh, kd, vd):
                raise BlockError("BLOCK GDN kernel returned an unexpected output/state shape or dtype")
            outs.append(u_j)
            s_j = state[0]
            if s_out is not None:
                s_out[j].copy_(s_j)
                s_j = s_out[j]
            if ctx_all is not None:
                states.append((ctx_all[j], s_j))
            else:
                assert hist is not None
                states.append((bf(hist[j + 1:j + w].T), s_j))
        u_bf = torch.cat(outs, dim=1)[0]
    norm_w_t = backend._finite(weights[p + "norm.weight"], "gdn norm")
    y_flat = gdn_norm_gate_cuda(u_bf, z_bf, norm_w_t, cfg.eps)
    if y_flat is None:
        uf = u_bf.float()
        y_flat = bf(uf * torch.rsqrt(uf.square().mean(dim=-1, keepdim=True) + cfg.eps) * norm_w_t.float() * torch.sigmoid(z_bf.float())).reshape(n, vh * vd)
    out = backend.linear(y_flat, weights, p + "out_proj.weight")
    return out, states


def gdn_forward_capture(backend: Any, kernels: GDNKernels, x: TensorHandle, weights: Mapping[str, TensorHandle], state: StateHandle,
                        layer: int, cfg: Geometry) -> tuple[Tensor, list[dict[str, object]]]:
    """E-H20: `gdn_core_capture` の forward。state へ最後の行の後の状態を書き、行ごとの状態の写し（capture_state と同じ key）を返す。"""
    st = check_state(state)
    a = backend._finite(x, "gdn input")
    channels = 2 * cfg.key_heads * cfg.key_dim + cfg.value_heads * cfg.value_dim
    ctx_key, s_key = f"gdn.{layer}.ctx", f"gdn.{layer}.S"
    conv_ctx = _state_value(backend, st, ctx_key, (channels, cfg.conv_width - 1), BF)
    recur = _state_value(backend, st, s_key, (cfg.value_heads, cfg.key_dim, cfg.value_dim), F32)
    out, states = gdn_core_capture(backend, kernels, a, weights, conv_ctx, recur, layer, cfg)
    st.data[ctx_key] = states[-1][0].clone()
    st.data[s_key] = states[-1][1].clone()
    return out, [{ctx_key: c, s_key: s} for c, s in states]


def gdn_forward(backend: Any, kernels: GDNKernels, x: TensorHandle, weights: Mapping[str, TensorHandle], state: StateHandle,
                layer: int, cfg: Geometry) -> Tensor:
    """GDN 1 層の forward（参照 `ReferenceBackend.gdn` と同じ口）。conv context と再帰状態を state に保持する。"""
    st = check_state(state)
    a = backend._finite(x, "gdn input")
    channels = 2 * cfg.key_heads * cfg.key_dim + cfg.value_heads * cfg.value_dim
    conv_ctx = _state_value(backend, st, f"gdn.{layer}.ctx", (channels, cfg.conv_width - 1), BF)
    recur = _state_value(backend, st, f"gdn.{layer}.S", (cfg.value_heads, cfg.key_dim, cfg.value_dim), F32)
    out, new_ctx, new_s = gdn_core(backend, kernels, a, weights, conv_ctx, recur, layer, cfg)
    st.data[f"gdn.{layer}.ctx"] = new_ctx
    st.data[f"gdn.{layer}.S"] = new_s  # kernel の出力（新しい tensor の view。他と共有しない）
    return out


__all__ = ["BINDING_ID", "CHUNK_SIZE", "REQUIRED_ENV", "SDIST_SHA256", "SOURCE_MANIFEST_SHA256", "FLAKernels", "FLARuntime",
           "GDNKernels", "gdn_core", "gdn_core_capture", "gdn_forward", "gdn_forward_capture", "load_runtime", "pin_environment", "source_manifest", "validate_environment",
           "verify_source_files"]
