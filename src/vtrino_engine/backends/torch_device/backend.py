"""device 汎用の torch backend（`ReferenceBackend` を指定 device で使い、routed MoE を hybrid にする）。

- 式は `ReferenceBackend`（backends/reference/ops.py）と module 関数（nvfp4_decode・packed_linear 等）の正本を使う。
  ここでは device の解決、GPU 固有の設定（TF32 の無効化）、経路の選択と記録、staging の tile 分割だけを持つ。
- routed MoE の hybrid:
  - decode（token 数 < しきい値）: CPU 経路 `cpu_routed_moe`（常駐 pool の slot を `NativeMoE` が直接読む）。
  - prefill（token 数 ≥ しきい値）: device 経路。使う expert を logical ID 昇順の tile に分け、各 tile の packed bytes を
    device へ送って NVFP4 を復元し BF16 で積和する。出力は logical ID 昇順の FP32 加算（参照と同じ順）。
- どちらの経路を使ったかは `RoutedResult.route` に記録する（silent fallback 禁止）。
"""

from __future__ import annotations

import weakref
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from vtrino_engine.backends.base import Capabilities, Geometry, Route
from vtrino_engine.backends.cpu.native import NativeMoE
from vtrino_engine.backends.cuda.staging import Stage, open_stage
from vtrino_engine.backends.handles import StateHandle, TensorHandle
from vtrino_engine.backends.reference.loader import expert_pieces
from vtrino_engine.backends.reference.ops import BF, ReferenceBackend, bf, dense_matrix, group_rms, matmul_rows, packed_linear
from vtrino_engine.backends.reference.state import FiniteGuard, check_handle, check_state, check_tensor
from vtrino_engine.backends.torch_device.cpu_route import cpu_routed_moe
from vtrino_engine.backends.torch_device.device import parse_device
from vtrino_engine.backends.torch_device.device_slots import DeviceSlotMirror, open_device_slots, resolve_device_slots
from vtrino_engine.backends.torch_device.fp8_linear import FP8Weight, linear_cuda, prepare_fp8_weights
from vtrino_engine.backends.torch_device.fused_routed_triton import fused_routed_cuda
from vtrino_engine.backends.torch_device.hooks import KernelHooks
from vtrino_engine.backends.torch_device.hybrid import HybridPolicy, select_route
from vtrino_engine.backends.torch_device.hybrid import Route as RouteKind
from vtrino_engine.backends.torch_device.op_graphs import OpGraphs
from vtrino_engine.backends.torch_device.routed_fused import Layout, layout_from_pieces, plan_routed
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.dynamic import SourceDynamicResident
from vtrino_engine.routed.resident import ResidentPool

# device 経路の staging 上限（tile あたりの expert 数）。§2.2 の 48 expert 二重 buffer（約 253MiB）を目安にする。
DEVICE_TILE_EXPERTS = 48


def _globals_of(row: Tensor, layout: Layout) -> Tensor:
    """expert の bytes 行から、gate・up・down の global（FP32[3]）を取り出す（bytes の整列しない位置は 4 byte ずつ読む）。"""
    parts = [row[p.glob:p.glob + 4].clone().view(torch.float32).reshape(()) for p in (layout.gate, layout.up, layout.down)]
    return torch.stack(parts)


def _globals_of_rows(rows: Tensor, layout: Layout) -> Tensor:
    """集めた expert の行（[D, bytes] の uint8）から global を一括で取り出す（FP32[D, 3]、`_globals_of` と bit 一致）。

    expert ごとに読むと 1 expert あたり 4〜5 回の kernel の起動になる（D=75・48 層の検証 block で約 1.4 万回、E-H8c）。
    ここは射影ごとに 4 byte の列を 1 回で写して FP32 として読む（3 射影で数回の起動）。
    """
    cols = [rows[:, p.glob:p.glob + 4].clone().view(torch.float32) for p in (layout.gate, layout.up, layout.down)]
    return torch.cat(cols, dim=1)


@dataclass(frozen=True)
class RoutedResult:
    """routed MoE の結果と、選んだ経路（観測・検査用。silent fallback を見えるようにする）。"""

    output: Tensor
    route: RouteKind


@dataclass
class _GDNBuffers:
    """graph の GDN の層ごとの常駐状態（conv context BF16・再帰 FP32）と、今それを値として持つ state（弱参照）。"""

    ctx: Tensor
    recur: Tensor
    holder: Any = field(default=None)


def expert_tiles(experts: list[int], *, tile: int) -> list[list[int]]:
    """expert ID を昇順に並べ、tile 個ずつに分ける（決定的）。空・tile<1 は BLOCK する。"""
    if type(tile) is not int or tile < 1:
        raise BlockError("BLOCK tile must be a positive integer")
    ordered = sorted(set(experts))
    return [ordered[i:i + tile] for i in range(0, len(ordered), tile)]


# host（CPU RAM）に置いたまま行だけ引く表。embedding（32GB＋8GB 構成の配置、design §2.2）と PLE の N-gram 表（memmap、約 51GB）。
HOST_RESIDENT_SUFFIXES: tuple[str, ...] = ("embed.weight", ".ple.table")


class TorchDeviceBackend(ReferenceBackend):
    """指定 device 上で `ReferenceBackend` の全操作を実行する。routed MoE は hybrid（経路を記録する）。"""

    def __init__(self, device: str = "cpu", *, policy: HybridPolicy | None = None, device_slots: bool | None = None,
                 stage_factory: Any = None, fused_routed: bool | None = None, dense_prec: int = 1,
                 gdn_kernel: str = "reference", hc_kernel: str = "torch", cuda_graphs: bool = False) -> None:
        """device を解析して保持する。CUDA が使えなければ生成時に BLOCK する（黙って CPU にしない）。

        device_slots は動的 cache の device slot（読込みを device へ発行する鏡）の on/off。None は既定（CUDA の時だけ on）。
        stage_factory は検査用の注入口（偽 lane）。None なら `open_device_slots`（実 lane）を使う。
        fused_routed は device 経路の融合 kernel（E-H4）の on/off。None は既定（off）。CUDA 以外での on は BLOCK する。
        gdn_kernel（E-H9）: "reference"（既定、参照の式の torch 演算）か "fla"（FLA 0.5.2。CUDA のみ。`gdn_fla` hook に登録）。
        hc_kernel（E-H9）: "torch"（既定、E-H8c の W8A16 の torch 経路）か "triton"（HC の mix・combine の融合。CUDA のみ）。
        cuda_graphs（E-H9）: decode・検証 block（token 数 ≤ 8）の演算を CUDA graph で再生する（CUDA のみ。既定 off）。
        """
        spec = parse_device(device)
        super().__init__(spec.torch_device)
        self.spec = spec
        if fused_routed is not None and type(fused_routed) is not bool:
            raise BlockError("BLOCK fused_routed must be a bool or None")
        if dense_prec not in (0, 1) or type(dense_prec) is not int:
            raise BlockError("BLOCK dense_prec must be 0 (ieee, default) or 1 (tf32)")
        if gdn_kernel not in ("reference", "fla"):
            raise BlockError(f"BLOCK gdn_kernel must be 'reference' or 'fla': {gdn_kernel!r}")
        if hc_kernel not in ("torch", "triton"):
            raise BlockError(f"BLOCK hc_kernel must be 'torch' or 'triton': {hc_kernel!r}")
        if type(cuda_graphs) is not bool:
            raise BlockError("BLOCK cuda_graphs must be a bool")
        if spec.kind != "cuda" and (gdn_kernel != "reference" or hc_kernel != "torch" or cuda_graphs):
            raise BlockError("BLOCK the FLA GDN, the fused HC and CUDA graphs require a CUDA device (the CPU path is the reference)")
        self.gdn_kernel = gdn_kernel
        self.hc_kernel = hc_kernel
        self.cuda_graphs = cuda_graphs
        self.dense_prec = dense_prec  # dense の tl.dot の精度（既定 1: tf32、E-H8 の親の決定。0 は ieee の比較用）
        if fused_routed and spec.kind != "cuda":
            raise BlockError("BLOCK fused routed kernel requires a CUDA device (the CPU path is the reference)")
        self.fused_routed = bool(fused_routed)

        self.policy = HybridPolicy() if policy is None else policy
        self._resident: ResidentPool | SourceDynamicResident | None = None
        self._cpu_moe: NativeMoE | None = None
        self._stage: Stage | None = None  # device 経路の常駐 staging（初回の device 経路で確保）
        self._guards: list[Any] = []  # slot ごとに、直前の計算の完了 event（次の copy の guard）
        self.device_slots = resolve_device_slots(cuda=spec.kind == "cuda", explicit=device_slots)
        self._stage_factory = stage_factory
        self._transfers: DeviceSlotMirror | None = None  # 動的 cache の device slot（attach_residency で作る）
        self.route_counts: dict[str, int] = {"cpu": 0, "device": 0}  # 経路の観測（検査用。どちらを何回使ったか）
        # expert 単位の読みの観測（request の dynamic_cache に出す）。device_slot_reads は device slot を直接読んだ件数、
        # host_staged_reads は host の bytes を staging し直して device へ送った件数、cpu_host_reads は CPU 経路が host を読んだ件数。
        self.read_counts: dict[str, int] = {"device_slot_reads": 0, "host_staged_reads": 0, "cpu_host_reads": 0}
        self.hooks = KernelHooks()  # 高速 kernel の差し込み口（未登録は参照）
        self._fp8: dict[str, FP8Weight] = {}  # 読込み時に検査済みの FP8 重み（CUDA の W8A16 kernel が使う）
        self._layout: Layout | None = None  # 融合 kernel の expert の layout（初回の融合呼出しで 1 回作る）
        self._pinned_rows: Tensor | None = None  # host 行の pinned 常駐 buffer（同じ stream の copy は順に完了する前提で再利用する）
        self._host_checked: dict[int, Tensor] = {}  # 配置時に有限検査済みの host 常駐の表（id → 表。参照を持つので id は再利用されない）
        self._weights_checked: dict[int, Tensor] = {}  # 有限検査を積んだ device の重み（E-H9 の融合 HC。id → 重み）
        self._guard: FiniteGuard | None = FiniteGuard() if spec.kind == "cuda" else None  # device 経路の有限検査（遅延）
        # E-H9: FLA の GDN の口（gdn_kernel="fla"）、演算ごとの CUDA graph（cuda_graphs）、graph の GDN の状態 buffer（層ごと）
        self._gdn_kernels: Any = None
        self._graphs: OpGraphs | None = OpGraphs(self.device, self._guard) if cuda_graphs else None
        self._gdn_bufs: dict[int, _GDNBuffers] = {}
        if gdn_kernel == "fla":
            self._register_fla_gdn()
        if spec.kind == "cuda":
            # FP32 積和の定義を保つ（TF32 は仮数を削るため参照と違う数値になる）。
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

    def _finite(self, x: TensorHandle, name: str) -> Tensor:
        """CUDA は有限検査を forward 末の 1 回の flush へ遅らせる（同期を計算の途中で起こさない）。CPU は即時（参照と同じ）。"""
        if self._guard is None:
            return super()._finite(x, name)
        return self._guard.check(check_handle(x, name, self.device), name)

    def finite_flush(self) -> None:
        """forward の終わりに、積んだ有限検査を 1 回で判定する（非有限なら BLOCK、検査点名つき）。CPU は no-op。"""
        if self._guard is not None:
            self._guard.flush()

    def capabilities(self) -> Capabilities:
        """実行 device を申告する。数値 policy は参照と同じ。"""
        base = super().capabilities()
        return Capabilities(str(self.device), base.formats, base.compute, base.max_tokens)

    def linear(self, x: TensorHandle, weights: Mapping[str, TensorHandle], name: str) -> Tensor:
        """dense 線形。CUDA で読込み時に検査済みの FP8 重みは W8A16 kernel、それ以外は参照（super）を使う。

        CPU は従来どおり参照（bit 一致を保つ）。登録済みの Marlin hook があれば最優先で使う。
        cuda_graphs（E-H9）は router の gate（`mlp.gate.weight`、層ごとに 1 回）だけを単独の graph で再生する（他の線形は、
        graph に入れる演算（GDN・shared expert）の中で一緒に記録されるか、QSA の経路で eager）。
        """
        if self._graphs is not None and name.endswith("mlp.gate.weight") and isinstance(x, Tensor):
            gate: Tensor = self._graphs.run(("gate", name), lambda a: self._linear_eager(a, weights, name), (x,))
            return gate
        return self._linear_eager(x, weights, name)

    def _linear_eager(self, x: TensorHandle, weights: Mapping[str, TensorHandle], name: str) -> Tensor:
        """linear の本体（graph の外の 1 回の計算）。"""
        if self.hooks.resolve("linear_fp8_marlin") == "registered":
            out: Tensor = self.hooks.call("linear_fp8_marlin", x, weights, name)
            return out
        prepared = self._fp8.get(name)
        if prepared is not None and self.device.type == "cuda":
            a = self._finite(x, "linear input")  # CUDA は forward 末の 1 回（E-H8c: 呼出しごとの同期をやめる。H2c の linear と同じ規則）
            if a.dtype != BF or a.ndim != 2 or a.shape[1] != prepared.codes.shape[1]:
                raise ValueError("linear input must be BF16[N,I] matching the weight")
            return linear_cuda(a, prepared, prec=self.dense_prec)
        w = weights.get(name)
        if self.device.type == "cuda" and isinstance(w, Tensor) and w.dtype == BF and name + ".scale" not in weights:
            # BF16 の重み（router の gate・in_proj_a/b・shared_expert_gate 等）: 参照（dense_matrix の BF16 → w.float()）と同じ式。
            # 重みと入力の有限検査は forward 末の 1 回（呼出しごとの同期をしない）。
            a = self._finite(x, "linear input")
            if a.dtype != BF or a.ndim != 2 or a.shape[1] != w.shape[1]:
                raise ValueError("linear input must be BF16[N,I] matching the weight")
            return bf(matmul_rows(a.float(), self._finite(w, name).float()))
        return super().linear(x, weights, name)

    def _hc_dense_f32(self, x: Tensor, weights: Mapping[str, TensorHandle], name: str) -> Tensor:
        """HC の射影の FP32 積和（丸め前）。FP8 で準備済みなら W8A16 kernel、BF16 は重みをそのまま FP32 にして行ごとの mv。

        参照（`dense_matrix` → `matmul_rows`）と同じ式。違いは、FP8 の展開と BF16 厳密性の検査を呼出しごとにしないこと
        （読込み時の 1 回で済んでいる）と、有限検査を `_finite`（CUDA は forward 末の 1 回）に回すことだけ。
        """
        prepared = self._fp8.get(name)
        if prepared is not None:
            return linear_cuda(x, prepared, prec=self.dense_prec, out_f32=True)
        w = weights[name]
        if isinstance(w, Tensor) and w.dtype == BF and name + ".scale" not in weights:
            return matmul_rows(x.float(), self._finite(w, name).float())
        return matmul_rows(x.float(), dense_matrix(weights, name, self.device))

    def hc_mix(self, x: TensorHandle, weights: Mapping[str, TensorHandle], cfg: Geometry, prefix: str,
               *, final: bool = False) -> tuple[Tensor, Tensor | None]:
        """HC の mix（参照 `ReferenceBackend.hc_mix` と同じ式・同じ丸めの位置: FP32 の積和 → streams で割る → BF16）。

        射影は `_hc_dense_f32`（FP8 は読込み時に検査済みの W8A16 kernel）。参照は呼出しごとに dense_matrix で FP8 を
        FP32 へ展開し BF16 厳密性を検査・同期していた（実寸法の decode で 1 回 4 ms、E-H8c の実測）。
        有限検査は `_finite`（CUDA は forward 末の 1 回、CPU は即時）。
        hc_kernel="triton"（E-H9）は融合 kernel（`_hc_mix_fused`）を使う。cuda_graphs（E-H9）は呼出し点（prefix）ごとの graph で再生する。
        """
        if self._graphs is not None and isinstance(x, Tensor):
            out: tuple[Tensor, Tensor | None] = self._graphs.run(
                ("hc_mix", prefix, final), lambda s: self._hc_mix_eager(s, weights, cfg, prefix, final=final), (x,))
            return out
        return self._hc_mix_eager(x, weights, cfg, prefix, final=final)

    def _hc_mix_eager(self, x: TensorHandle, weights: Mapping[str, TensorHandle], cfg: Geometry, prefix: str,
                      *, final: bool) -> tuple[Tensor, Tensor | None]:
        """hc_mix の本体（graph の外の 1 回の計算。融合か torch 経路）。"""
        if self.hc_kernel == "triton":
            return self._hc_mix_fused(x, weights, cfg, prefix, final=final)
        s = self._finite(x, "hc_mix")
        width = cfg.streams * cfg.hidden
        if s.dtype != BF or s.ndim != 2 or s.shape[1] != width:
            raise ValueError("hc_mix input must be BF16[N,C*H]")
        n = len(s)
        normed = group_rms(s, self._finite(weights[prefix + "norm"], "norm"), cfg.hidden, cfg.eps)
        z = bf(self._hc_dense_f32(normed, weights, prefix + "down") / cfg.streams)
        s1 = bf(torch.nn.functional.silu(z.float()))
        mix_pre = bf(self._hc_dense_f32(s1, weights, prefix + "up"))
        mix = bf(torch.sigmoid(mix_pre.float())).reshape(n, cfg.streams, cfg.hidden)
        mixed = bf((mix.float() * normed.float().reshape(n, cfg.streams, cfg.hidden)).mean(dim=1))
        if final:
            return mixed, None
        logits = bf(self._hc_dense_f32(normed, weights, prefix + "inject") / cfg.streams)
        return mixed, bf(2.0 * torch.sigmoid(logits.float()))

    def _weight_once(self, w: TensorHandle, name: str) -> Tensor:
        """重み（不変）の有限検査を初回の 1 回だけ積む（E-H9。毎回の呼出しで重み全体を走査しない）。"""
        t = check_handle(w, name, self.device)
        if self._weights_checked.get(id(t)) is not t:
            self._weights_checked[id(t)] = t
            return self._finite(t, name)
        return t

    def _hc_mix_fused(self, x: TensorHandle, weights: Mapping[str, TensorHandle], cfg: Geometry, prefix: str,
                      *, final: bool) -> tuple[Tensor, Tensor | None]:
        """HC の mix の融合（E-H9、`hc_triton`）。式・丸めの位置は参照 `hc_mix` と同じ（down・up は E-H8c と同じ W8A16）。

        起動は 5 回（norm と BF16 inject・down・silu・up・mix の出力）。inject が FP8 の時だけ inject を W8A16 で別に計算する。
        入力の有限検査は kernel の中（`check_flags`）、重みは初回の 1 回。
        """
        from vtrino_engine.backends.torch_device import hc_triton

        if self._guard is None:
            raise BlockError("BLOCK the fused HC kernel runs on CUDA only")
        s = check_handle(x, "hc_mix", self.device)
        if s.dtype != BF or s.ndim != 2 or s.shape[1] != cfg.streams * cfg.hidden:
            raise ValueError("hc_mix input must be BF16[N,C*H]")
        norm_w = self._weight_once(weights[prefix + "norm"], prefix + "norm")
        inj_name = prefix + "inject"
        inj_bf16: Tensor | None = None
        if not final:
            w = weights[inj_name]
            if isinstance(w, Tensor) and w.dtype == BF and inj_name + ".scale" not in weights:
                inj_bf16 = self._weight_once(w, inj_name)
        normed, injection, flags = hc_triton.norm_inject(s, norm_w, inj_bf16, hidden=cfg.hidden, streams=cfg.streams, eps=cfg.eps)
        self._guard.check_flags(flags, "hc_mix")
        s1 = hc_triton.silu_lowrank(self._hc_dense_f32(normed, weights, prefix + "down"), streams=cfg.streams)
        mixed = hc_triton.mix_out(self._hc_dense_f32(s1, weights, prefix + "up"), normed, hidden=cfg.hidden, streams=cfg.streams)
        if final:
            return mixed, None
        if injection is None:
            logits = bf(self._hc_dense_f32(normed, weights, inj_name) / cfg.streams)
            injection = bf(2.0 * torch.sigmoid(logits.float()))
        return mixed, injection

    def hc_combine(self, stream: TensorHandle, sub: TensorHandle, injection: TensorHandle | None, cfg: Geometry) -> Tensor:
        """stream + sub ⊗ injection。hc_kernel="triton"（E-H9）は 1 回の融合 kernel（式・丸めは参照と同じ）、それ以外は参照。"""
        if self.hc_kernel != "triton":
            return super().hc_combine(stream, sub, injection, cfg)
        from vtrino_engine.backends.torch_device import hc_triton

        if self._guard is None:
            raise BlockError("BLOCK the fused HC kernel runs on CUDA only")
        s, y = check_handle(stream, "stream", self.device), check_handle(sub, "sub", self.device)
        inj = None if injection is None else check_handle(injection, "injection", self.device)
        out, flags = hc_triton.combine(s, y, inj, hidden=cfg.hidden, streams=cfg.streams)
        self._guard.check_flags(flags, "hc_combine")
        return out

    def _register_fla_gdn(self) -> None:
        """FLA の GDN を `gdn_fla` hook に登録する（E-H9）。FLA の読込み・検査は生成時に 1 回（失敗は BLOCK、参照へ戻さない）。"""
        from vtrino_engine.backends.torch_device import gdn_fla

        self._gdn_kernels = gdn_fla.FLAKernels(gdn_fla.load_runtime(), eps=1e-6)
        self.hooks.register("gdn_fla", self._gdn_fla)

    def _gdn_fla(self, x: TensorHandle, weights: Mapping[str, TensorHandle], state: StateHandle, layer: int, cfg: Geometry) -> Tensor:
        """FLA の GDN（E-H9）。cuda_graphs で token 数が上限以下なら層ごとの graph（状態は層ごとの常駐 buffer）、それ以外は eager。"""
        from vtrino_engine.backends.torch_device import gdn_fla

        kernels = self._gdn_kernels
        if kernels is None:
            raise BlockError("BLOCK the FLA GDN kernels are not bound")
        if cfg.eps != kernels.eps:
            raise BlockError(f"BLOCK the FLA binding uses eps {kernels.eps}: {cfg.eps}")
        graphs = self._graphs
        if graphs is None or not isinstance(x, Tensor) or len(x) > graphs.max_tokens:
            return gdn_fla.gdn_forward(self, kernels, x, weights, state, layer, cfg)
        return self._gdn_graphed(graphs, kernels, x, weights, state, layer, cfg)

    def _gdn_graphed(self, graphs: OpGraphs, kernels: Any, x: Tensor, weights: Mapping[str, TensorHandle], state: StateHandle,
                     layer: int, cfg: Geometry) -> Tensor:
        """GDN の graph の経路（E-H9）。conv context と再帰状態は層ごとの常駐 buffer に置き、graph の中で上書きする。

        - state（RefState）の値が buffer でなければ（初回・snapshot の restore 後・別の会話）、buffer へ写してから再生する。
        - buffer を別の state が持っていた時は、先にその state の値を buffer の写しへ替える（同じ buffer を 2 つの state で共有しない）。
        - 再生の後は state の値を buffer にする（snapshot は値を複製するので、buffer の上書きは snapshot に及ばない）。
        式は eager の `gdn_fla.gdn_core` と同じ（graph はその計算を記録したもの）。
        """
        from vtrino_engine.backends.torch_device import gdn_fla

        st = check_state(state)
        ctx_key, s_key = f"gdn.{layer}.ctx", f"gdn.{layer}.S"
        channels = 2 * cfg.key_heads * cfg.key_dim + cfg.value_heads * cfg.value_dim
        shapes = {ctx_key: ((channels, cfg.conv_width - 1), BF), s_key: ((cfg.value_heads, cfg.key_dim, cfg.value_dim), torch.float32)}
        bufs = self._gdn_bufs.get(layer)
        if bufs is None:
            bufs = _GDNBuffers(torch.zeros(shapes[ctx_key][0], dtype=BF, device=self.device),
                               torch.zeros(shapes[s_key][0], dtype=torch.float32, device=self.device))
            self._gdn_bufs[layer] = bufs
        pairs = ((ctx_key, bufs.ctx), (s_key, bufs.recur))
        holder = bufs.holder() if bufs.holder is not None else None
        if holder is not None and holder is not st:
            for key, buf in pairs:
                if holder.data.get(key) is buf:
                    holder.data[key] = buf.clone()  # 前の持ち主の値を写しへ（buffer は次の state が使う）
        for key, buf in pairs:
            cur = st.data.get(key)
            if cur is None:
                buf.zero_()  # 上流の数学的ゼロ初期状態
            elif cur is not buf:
                if not isinstance(cur, Tensor) or (tuple(cur.shape), cur.dtype) != shapes[key]:
                    raise ValueError(f"{key}: state shape/dtype mismatch")
                buf.copy_(check_handle(cur, key, self.device))

        def body(a: Tensor) -> Tensor:
            a = self._finite(a, "gdn input")
            self._finite(bufs.ctx, ctx_key)
            self._finite(bufs.recur, s_key)
            out, new_ctx, new_s = gdn_fla.gdn_core(self, kernels, a, weights, bufs.ctx, bufs.recur, layer, cfg)
            bufs.ctx.copy_(new_ctx)
            bufs.recur.copy_(new_s)
            return out

        kernels.check()  # binding の検査（graph の再生では FLA の Python 側を通らないため、ここで毎回）
        result: Tensor = graphs.run(("gdn", layer), body, (x,))
        st.data[ctx_key] = bufs.ctx
        st.data[s_key] = bufs.recur
        bufs.holder = weakref.ref(st)
        return result

    def shared_expert(self, x: TensorHandle, weights: Mapping[str, TensorHandle], prefix: str) -> Tensor:
        """shared expert（参照と同じ式）。cuda_graphs（E-H9）は呼出し点（prefix）ごとの graph で再生する。"""
        if self._graphs is not None and isinstance(x, Tensor):
            out: Tensor = self._graphs.run(("shared", prefix), lambda a: super(TorchDeviceBackend, self).shared_expert(a, weights, prefix),
                                           (x,))
            return out
        return super().shared_expert(x, weights, prefix)

    def add(self, x: TensorHandle, y: TensorHandle) -> Tensor:
        """同 shape BF16 の和（参照と同じ式）。cuda_graphs（E-H9）は token 数ごとの graph（出力は次の add の再生で上書きされる。
        executor は add の出力を直後の hc_combine で使い終える）。"""
        if self._graphs is not None and isinstance(x, Tensor) and isinstance(y, Tensor):
            out: Tensor = self._graphs.run(("add",), lambda a, b: super(TorchDeviceBackend, self).add(a, b), (x, y))
            return out
        return super().add(x, y)

    def gdn(self, x: TensorHandle, weights: Mapping[str, TensorHandle], state: StateHandle, layer: int,
            cfg: Geometry) -> Tensor:
        """GDN。登録済みの FLA hook があれば使い、無ければ参照（super）を使う。"""
        if self.hooks.resolve("gdn_fla") == "registered":
            out: Tensor = self.hooks.call("gdn_fla", x, weights, state, layer, cfg)
            return out
        return super().gdn(x, weights, state, layer, cfg)

    def qsa_attention(self, q: TensorHandle, gate: TensorHandle, selection: TensorHandle, state: StateHandle,
                      layer: int, positions: tuple[int, ...], cfg: Geometry) -> Tensor:
        """QSA の attention。登録済みの Triton hook があれば使い、無ければ参照（super）を使う。"""
        if self.hooks.resolve("qsa_triton") == "registered":
            out: Tensor = self.hooks.call("qsa_triton", q, gate, selection, state, layer, positions, cfg)
            return out
        if self.device.type == "cuda":
            return self.qsa_attention_heads(q, gate, selection, state, layer, positions, cfg)
        return super().qsa_attention(q, gate, selection, state, layer, positions, cfg)

    def qsa_attention_heads(self, q: TensorHandle, gate: TensorHandle, selection: TensorHandle, state: StateHandle,
                            layer: int, positions: tuple[int, ...], cfg: Geometry) -> Tensor:
        """QSA の attention を head について束ねて計算する（参照 `ReferenceBackend.qsa_attention` と同じ式・同じ丸めの位置）。

        参照は行ごと・head ごとに mv・softmax・mv を回す（実寸法の decode で 1 層 15 ms、24 head × 約 8 kernel、E-H8c の実測）。
        ここは行ごとに、kv head ごとの group（query head h → kv head h // group）を bmm でまとめる:
        logits = (K·q) × d^-0.5（FP32）→ softmax を BF16 に丸める → P·V（FP32）を BF16 に丸める → gate の sigmoid を掛けて BF16。
        違いは内積の加算順だけ（GPU の kernel の選び方）。選択 ID の検査（空・重複・未来参照）と KV の復元は参照と同じ。
        """
        st = check_state(state)
        qt, gt, sel = self._finite(q, "q"), self._finite(gate, "gate"), self._finite(selection, "selection")
        n = len(qt)
        if len(positions) != n:
            raise ValueError("positions must match the number of queries")
        width = cfg.block_budget * 4 + 4
        if sel.dtype != torch.int32 or sel.shape != (n, width):
            raise ValueError("selection must be int32[N, width]")
        group = cfg.query_heads // cfg.kv_heads
        rows: list[Tensor] = []
        for row in range(n):
            count = int(sel[row, -1])
            ids = tuple(int(i) for i in sel[row, :count].tolist())
            if count < 1 or len(set(ids)) != len(ids) or any(i > positions[row] for i in ids):
                raise ValueError("invalid selection: empty, duplicate, or future reference")
            keys, values = self.kv_gather(st, layer, ids)  # [S, kv, d] の BF16
            kq = keys.float().permute(1, 0, 2)  # [kv, S, d]
            vv = values.float().permute(1, 0, 2)  # [kv, S, d]
            qq = qt[row].float().reshape(cfg.kv_heads, group, cfg.head_dim)  # [kv, group, d]（head = kv*group + g）
            logits = torch.bmm(qq, kq.transpose(1, 2)) * cfg.head_dim ** -0.5  # [kv, group, S]
            prob = bf(torch.softmax(logits, dim=-1))
            u = bf(torch.bmm(prob.float(), vv))  # [kv, group, d]
            rows.append(u.float().reshape(cfg.query_heads, cfg.head_dim))
        out = torch.stack(rows)
        gated = bf(out * torch.sigmoid(gt.float()))
        return gated.reshape(n, cfg.query_heads * cfg.head_dim)

    def place_weights(self, weights: Mapping[str, Tensor]) -> tuple[dict[str, Tensor], list[str]]:
        """non-routed の重みを device へ置く。host 常駐の表（HOST_RESIDENT_SUFFIXES）は CPU のまま（行だけ引く）。

        loader は全部を CPU に読むため、cuda では呼出し側（`Engine.from_distribution`）がこれを必ず通す。
        戻り値は（置いた後の重み, host に残した名前）。
        """
        placed: dict[str, Tensor] = {}
        kept: list[str] = []
        for name, value in weights.items():
            if name.endswith(HOST_RESIDENT_SUFFIXES):
                placed[name] = value
                kept.append(name)
                # 有限検査は配置時に 1 回だけ（表は不変）。lookup では表全体を走査しない（E-H8c: 実寸法の embedding で 0.9 秒/token）。
                self._host_checked[id(value)] = check_tensor(value, name, torch.device("cpu"))
            else:
                placed[name] = value if value.device == self.device else value.to(self.device)
        if self.device.type == "cuda":
            # 読込み時の BF16 厳密性・NaN の検査を 1 回だけ行い、検査済みの FP8 重みを保持する（以後は検査しない）。
            self._fp8 = prepare_fp8_weights(placed, device=self.device)
        return placed, kept

    def host_rows(self, table: TensorHandle, ids: Tensor, name: str) -> Tensor:
        """host 常駐の表なら CPU で行を引いてから device へ送る（値は同じ）。device にある表は参照と同じ。

        配置時に検査済みの表（`place_weights` の host 常駐）は表全体の有限検査をやり直さず、引いた行だけを検査する。
        配置を通らない表は従来どおり lookup のたびに表全体を検査する。
        """
        if isinstance(table, Tensor) and table.device.type == "cpu":
            if self._host_checked.get(id(table)) is table:
                rows = check_tensor(check_handle(table, name, torch.device("cpu"))[ids.to("cpu")], name, torch.device("cpu"))
            elif self.device.type != "cpu":
                rows = check_tensor(table, name, torch.device("cpu"))[ids.to("cpu")]
            else:
                return check_tensor(table, name, self.device)[ids.to(self.device)]
            if self.device.type == "cpu":
                return rows
            # ids が CPU なら同期は起きない（呼出側が CPU の ID を渡す）。引いた行は pinned の常駐 buffer へ詰め、非同期に送る（値は同じ）。
            staged = self._pinned_for(rows)
            staged.copy_(rows)
            return staged.to(self.device, non_blocking=True)
        return super().host_rows(table, ids, name)

    def _pinned_for(self, rows: Tensor) -> Tensor:
        """行の形に合う pinned の常駐 buffer を返す（形・dtype が同じなら再利用し、違えば作り直す）。"""
        cached = self._pinned_rows
        if cached is None or cached.shape != rows.shape or cached.dtype != rows.dtype:
            cached = torch.empty(rows.shape, dtype=rows.dtype, pin_memory=True)
            self._pinned_rows = cached
        return cached

    def attach_residency(self, resident: ResidentPool | SourceDynamicResident, cpu_moe: NativeMoE | None = None) -> None:
        """decode の CPU 経路が読む常駐 pool を結び付ける。cpu_moe は省略時に共有 instance を使う。

        staging は pool の expert bytes で作るので、結び直すと破棄して次の device 経路で作り直す。
        device_slots が on の動的 cache（SourceDynamicResident）は、device の slot と発行の鏡（DeviceSlotMirror）を作る。
        固定 pool（比較用）に device slot を付けるのは BLOCK する（黙って固定 pool を使わない）。
        """
        self._resident = resident
        self._cpu_moe = cpu_moe
        self._stage = None
        self._guards = []
        self._transfers = None
        if not self.device_slots:
            return
        if not isinstance(resident, SourceDynamicResident):
            raise BlockError("BLOCK device slots are attached to the dynamic cache only (a fixed pool is comparison-only)")
        stage = (self._stage_factory(resident) if self._stage_factory is not None
                 else open_device_slots(self.device, resident))
        self._transfers = DeviceSlotMirror(resident, stage)

    def dynamic_transfers(self) -> DeviceSlotMirror | None:
        """動的 cache の device slot（発行の鏡）。device slot が無い（CPU・既定）なら None。"""
        return self._transfers

    def dynamic_read_counts(self) -> dict[str, int]:
        """expert 単位の読みの累計（コピー）。request ごとの差分は呼出側（DynamicRouting）が取る。"""
        return dict(self.read_counts)

    def routed_moe(self, x: TensorHandle, route: Route, experts: Mapping[int, Mapping[str, TensorHandle]],
                   expert_map: Mapping[int, int]) -> Tensor:
        """Protocol の routed_moe。layer は expert 群（RoutedExperts）が持つ値を使い、hybrid の経路で計算する。

        expert_map は全 expert の恒等写像（`Executor` が渡す）。hybrid は常駐 pool の slot を直接読むため、
        pool の外の expert・恒等でない写像は BLOCK する（黙って別の expert を読まない）。
        """
        layer = getattr(experts, "layer", None)
        if type(layer) is not int:
            raise BlockError("BLOCK hybrid routed requires RoutedExperts (expert groups with layers)")
        if any(expert_map.get(e) != e for e in experts):
            raise BlockError("BLOCK hybrid routed supports only the identity expert_map (no silent slot remapping)")
        return self.routed_moe_hybrid(x, route, layer=layer).output

    def routed_moe_hybrid(self, x: TensorHandle, route: Route, *, layer: int) -> RoutedResult:
        """token 数で経路を選び、routed MoE を計算する。経路は結果に記録する。

        CPU 経路は常駐 pool が必須（無ければ BLOCK）。device 経路は pool の bytes を CPU から読んで device へ送る。
        """
        if self._resident is None:
            raise BlockError("BLOCK attach_residency (resident pool) is required before hybrid routed")
        xt = check_tensor(x, "routed input", self.device)
        ids = check_tensor(route.ids, "route ids", self.device)
        rw = check_tensor(route.weights, "route weights", self.device)
        kind = select_route(int(xt.shape[0]), self.policy)
        self.route_counts[kind] += 1
        if kind == "cpu":
            self.read_counts["cpu_host_reads"] += len({int(e) for e in ids.reshape(-1).tolist()})
            moe = self._cpu_moe if self._cpu_moe is not None else NativeMoE.shared(threads=None)
            out = cpu_routed_moe(moe, xt.to("cpu"), Route(ids.to("cpu"), rw.to("cpu")), self._resident, layer=layer,
                                 hidden=int(xt.shape[1]), inter=self._inter())
            return RoutedResult(out.to(self.device), "cpu")
        return RoutedResult(self._device_routed(xt, ids, rw, layer=layer), "device")

    def _inter(self) -> int:
        """中間幅（常駐 pool の layout から決める）。pool が無ければ BLOCK。"""
        if self._resident is None:
            raise BlockError("BLOCK no resident pool determines the intermediate width")
        record = self._resident.source.record(0, 0)
        for entry in record.tensors:
            if entry.name.endswith("gate_proj.weight"):
                return int(entry.shape[0])
        raise BlockError("BLOCK gate_proj is not in the distribution position table")

    def _device_routed(self, x: Tensor, ids: Tensor, rw: Tensor, *, layer: int) -> Tensor:
        """device 経路の入口。device slot を使う設定なら slot を直接読む。使わない設定だけ host の bytes を staging し直す（比較用）。"""
        if self._transfers is not None:
            return self._device_routed_slots(x, ids, rw, layer=layer)
        return self._device_routed_staged(x, ids, rw, layer=layer)

    def _device_routed_slots(self, x: Tensor, ids: Tensor, rw: Tensor, *, layer: int) -> Tensor:
        """device slot 版の device 経路: route の expert を slot 番号に引き、device の slot の bytes を直接読んで計算する。

        読むのは `DeviceSlotMirror.read`（完了を待った後だけ。未完了は BLOCK）。読んだ計算の完了を `mark_guard` で記録し、
        その slot を追い出した後の copy がその後に走るようにする。host の bytes は staging し直さない（host_staged_reads は 0）。
        加算順は logical ID 昇順（host staging 版と同じ）なので、出力は bit 一致する。
        fused_routed が有効な時（CUDA のみ）は、使う expert の行を 1 つの配列に集めて融合 kernel（E-H4）で計算する。
        """
        assert self._resident is not None and self._transfers is not None
        mirror = self._transfers
        if self.fused_routed:
            return self._device_routed_fused(x, ids, rw, layer=layer)
        n = int(x.shape[0])
        ids = ids.to(self.device)
        rw = rw.to(self.device)
        xd = x.to(self.device)
        out = torch.zeros(n, int(x.shape[1]), dtype=torch.float32, device=self.device)
        for e in sorted({int(v) for v in ids.reshape(-1).tolist()}):
            slot = mirror.resident.slot_of((layer, e))  # 対応表は動的 cache（DynamicResident）が正本
            row = mirror.read(slot)  # 完了済みの slot だけ読む（未完了なら BLOCK）
            self.read_counts["device_slot_reads"] += 1
            w = self._device_pieces(layer, e, row)
            mask = ids == e
            rows = torch.nonzero(mask.any(dim=1)).flatten()
            weight = (rw * mask.float()).sum(dim=1)[rows]
            xr = xd[rows]
            gate = packed_linear(xr, w, "gate")
            up = packed_linear(xr, w, "up")
            mixed = bf(bf(torch.nn.functional.silu(gate.float())).float() * up.float())
            down = packed_linear(mixed, w, "down")
            out[rows] = out[rows] + down.float() * weight[:, None]
            mirror.mark_guard(slot)  # この slot を読み終えた印（追い出し後の copy はこの後に走る）
        return bf(out)

    def _device_routed_fused(self, x: Tensor, ids: Tensor, rw: Tensor, *, layer: int) -> Tensor:
        """融合 kernel の device slot 経路（E-H4）: 使う expert の slot 行（完了済み）を plan の順（expert ID 昇順）に集め、1 回の融合で計算する。

        slot の完了検査（DeviceSlotMirror.read）と、読んだ計算の完了の記録（mark_guard）は既存の経路と同じ。
        global（FP32）は bytes の外の小さい配列として作り、kernel へ渡す。
        """
        assert self._resident is not None and self._transfers is not None
        mirror = self._transfers
        ids_cpu = ids.to("cpu")  # 計画（整数）は host で作る（expert の集合の決定）
        rw_cpu = rw.to("cpu")
        plan = plan_routed(ids_cpu.tolist(), rw_cpu.tolist())  # 動的 route は重複 lane を畳む（重み 0 の filler を含む）
        layout = self._fused_layout()
        slots = [mirror.resident.slot_of((layer, e)) for e in plan.experts]
        rows_list = []
        for slot in slots:
            row = mirror.read(slot)  # 完了済みの slot だけ読む（未完了なら BLOCK）
            self.read_counts["device_slot_reads"] += 1
            rows_list.append(row)
        rows = torch.stack(rows_list)
        globals_t = _globals_of_rows(rows, layout)  # 集めた行から一括で読む（expert ごとの起動をしない。値は同じ）
        out = fused_routed_cuda(x.to(self.device), plan, layout, rows, globals_t, rw.to(self.device))
        for slot in slots:
            mirror.mark_guard(slot)  # 読み終えた印（追い出し後の copy はこの後に走る）
        return out

    def _fused_layout(self) -> Layout:
        """融合 kernel の expert の layout（常駐 pool の寸法と、9 tensor の位置から作る。1 回だけ作る）。"""
        if self._layout is None:
            if self._resident is None:
                raise BlockError("BLOCK attach_residency (resident pool) is required before the fused path")
            record = self._resident.source.record(0, 0)
            pieces = expert_pieces(0, 0, record)
            self._layout = layout_from_pieces(pieces, nbytes=self._resident.expert_bytes)
        return self._layout


    def _device_routed_staged(self, x: Tensor, ids: Tensor, rw: Tensor, *, layer: int) -> Tensor:
        """device 経路: expert を tile に分け、tile ごとに復元して BF16 で積和する（logical ID 昇順の FP32 加算）。

        expert の packed bytes は常駐 staging（ring）の行を経由して device の slot へ送る。slot ごとに直前の計算の完了を
        guard にして copy を発行するので、次の expert を詰める copy と、前の expert の計算が重なる。
        数式は参照 routed_moe と同じ（packed_linear・nvfp4_decode の正本）。ここでは staging の単位と、加算順の固定だけを持つ。
        device slot を使わない設定（比較用）だけがこの経路を通る。
        """
        assert self._resident is not None
        n = int(x.shape[0])
        ids = ids.to(self.device)
        rw = rw.to(self.device)
        stage = self._device_stage()
        xd = x.to(self.device)
        out = torch.zeros(n, int(x.shape[1]), dtype=torch.float32, device=self.device)
        chosen = sorted({int(e) for e in ids.reshape(-1).tolist()})
        for tile in expert_tiles(chosen, tile=DEVICE_TILE_EXPERTS):
            copies: list[Any] = [None] * len(tile)
            copies[0] = self._submit_expert(stage, layer, tile[0], slot=0)
            for i, e in enumerate(tile):
                if i + 1 < len(tile):
                    copies[i + 1] = self._submit_expert(stage, layer, tile[i + 1], slot=i + 1)  # 次を詰めながら今を計算する
                stage.lane.wait_for_copy(copies[i])
                w = self._device_pieces(layer, e, stage.buffer[i])
                mask = ids == e
                rows = torch.nonzero(mask.any(dim=1)).flatten()
                weight = (rw * mask.float()).sum(dim=1)[rows]
                xr = xd[rows]
                gate = packed_linear(xr, w, "gate")
                up = packed_linear(xr, w, "up")
                mixed = bf(bf(torch.nn.functional.silu(gate.float())).float() * up.float())
                down = packed_linear(mixed, w, "down")
                out[rows] = out[rows] + down.float() * weight[:, None]
                self._guards[i] = stage.lane.mark_compute()  # slot i はこの計算が読み終えてから次に上書きする
        stage.ring.drain()
        return bf(out)

    def _device_stage(self) -> Stage:
        """device 経路の常駐 staging（slot 48 個・1 expert 分の bytes）。初回に1回だけ確保する。"""
        if self._stage is None:
            if self._resident is None:
                raise BlockError("BLOCK attach_residency (resident pool) is required before the device path")
            self._stage = open_stage(self.device, slots=DEVICE_TILE_EXPERTS, payload_bytes=self._resident.expert_bytes)
            self._guards = [None] * DEVICE_TILE_EXPERTS
        return self._stage

    def _submit_expert(self, stage: Stage, layer: int, expert: int, *, slot: int) -> Any:
        """expert の packed bytes（常駐 pool の行）を staging へ詰め、device の slot へ copy を発行する。

        動的 cache では、検証 block 中の予備 slot の bytes も読む（`get`）。
        """
        assert self._resident is not None
        if isinstance(self._resident, SourceDynamicResident):
            raw = self._resident.get(layer, expert)
        else:
            raw = self._resident.raw(layer, expert)
            if raw is None:
                raise BlockError(f"BLOCK expert is outside the resident pool (layer={layer} expert={expert}). The device path also does not read from a file")
        self.read_counts["host_staged_reads"] += 1
        return stage.ring.submit(slot, raw, after=self._guards[slot])

    def _device_pieces(self, layer: int, expert: int, row: Tensor) -> dict[str, Tensor]:
        """device の slot 行（expert の連続 bytes）を、参照 packed_linear が読む9 tensor に切る（code・scale はコピーしない view）。"""
        assert self._resident is not None
        from vtrino_engine.backends.reference.loader import expert_pieces

        out: dict[str, Tensor] = {}
        for p in expert_pieces(layer, expert, self._resident.source.record(layer, expert)):
            chunk = row[p.begin:p.begin + p.size]
            if p.dtype == "F32":
                out[p.key] = chunk.clone().view(torch.float32).reshape(p.shape)  # 整列のためコピーしてから読む（小さい）
            else:
                out[p.key] = chunk.reshape(p.shape)
        return out


__all__ = ["DEVICE_TILE_EXPERTS", "HOST_RESIDENT_SUFFIXES", "RoutedResult", "TorchDeviceBackend", "expert_tiles"]
