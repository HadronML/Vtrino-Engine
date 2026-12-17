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

import math
import sys
import time
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Any, Literal, cast

import numpy as np
import torch
from torch import Tensor

from vtrino_engine.backends.base import Capabilities, Geometry, Route, Sampling
from vtrino_engine.backends.cpu.native import NativeMoE
from vtrino_engine.backends.cuda.staging import Stage, open_stage
from vtrino_engine.backends.handles import StateHandle, TensorHandle
from vtrino_engine.backends.ngram_math import ngram_row_ids
from vtrino_engine.backends.reference.loader import expert_pieces
from vtrino_engine.backends.reference.ops import (
    BF,
    ReferenceBackend,
    bf,
    dense_matrix,
    e4m3_decode_unchecked,
    group_rms,
    matmul_rows,
    nvfp4_decode,
    packed_linear,
)
from vtrino_engine.backends.reference.state import FiniteGuard, RefState, check_handle, check_state, check_tensor
from vtrino_engine.backends.torch_device.cpu_route import cpu_routed_moe
from vtrino_engine.backends.torch_device.device import parse_device
from vtrino_engine.backends.torch_device.device_slots import DeviceSlotMirror, open_device_slots, resolve_device_slots
from vtrino_engine.backends.torch_device.fp8_linear import FP8Weight, linear_cuda, prepare_fp8_weights
from vtrino_engine.backends.torch_device.fused_routed_triton import combine_cuda, fused_pairs_cuda, fused_routed_cuda, make_device_index
from vtrino_engine.backends.torch_device.hooks import KernelHooks
from vtrino_engine.backends.torch_device.hybrid import HybridPolicy, select_route
from vtrino_engine.backends.torch_device.op_graphs import OpGraphs
from vtrino_engine.backends.torch_device.qsa_resident import CAPACITY_STEP as QSA_CAPACITY_STEP
from vtrino_engine.backends.torch_device.qsa_resident import KV_HOST_CAPACITY_STEP as QSA_KV_HOST_CAPACITY_STEP
from vtrino_engine.backends.torch_device.qsa_resident import QSALight, QSAView, ResidentQSA
from vtrino_engine.backends.torch_device.routed_fused import (
    BM as PLAN_BM,
)
from vtrino_engine.backends.torch_device.routed_fused import (
    TOP_K,
    Layout,
    Plan,
    assignments_of,
    combine_pairs,
    emulate_pairs,
    layout_from_pieces,
    native_layout,
    plan_routed,
    subset_plan,
)
from vtrino_engine.backends.torch_device.speculative import decide_round_cuda, is_cuda_tensor
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.dynamic import SourceDynamicResident
from vtrino_engine.routed.gpu_segment import GpuSegment, SegmentPolicy, TopUtilityPolicy
from vtrino_engine.routed.resident import ResidentPool
from vtrino_engine.speculative import RoundDecision, SparseDist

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


RoutedKind = Literal["cpu", "device", "two_tier", "two_tier_staged"]
# 2 段 cache の RAM 段を C kernel で計算する token 数の上限（既定）。これを超える呼出し（prefill の chunk）は、RAM 段の bytes を
# device の staging へ送って融合 kernel で計算する（C kernel は token 数に比例して遅い。host の 6 コアで 312 token は分単位）。
RAM_TIER_CPU_MAX_TOKENS = 16


@dataclass(frozen=True)
class RoutedResult:
    """routed MoE の結果と、選んだ経路（観測・検査用。silent fallback を見えるようにする）。

    route は hybrid の "cpu"・"device"、2 段 cache（E-H10）の "two_tier"（RAM 段は C kernel）・"two_tier_staged"
    （RAM 段の bytes を device へ staging して融合 kernel、prefill 等の多 token）。
    """

    output: Tensor
    route: RoutedKind


@dataclass
class _GDNBuffers:
    """graph の GDN の層ごとの常駐状態（conv context BF16・再帰 FP32）の 2 面と、今その面を値として持つ state（弱参照）。

    E-H12c: 状態の二重化。graph は読む面（state が今指している面）から読み、もう一方の面へ書く（面ごとに別の graph）。
    書いた後は state の値を書いた面にする。読んだ面は次の forward まで上書きされないので、forward の前の軽い checkpoint
    （`snapshot_light`、値を複製しない）はその面を指すだけで戻せる。gen は面ごとの書込みの回数（軽い checkpoint の鮮度の検査）。
    """

    ctx: tuple[Tensor, Tensor]
    recur: tuple[Tensor, Tensor]
    gen: list[int] = field(default_factory=lambda: [0, 0])
    holder: Any = field(default=None)


ROUTING_REQUESTS: tuple[str, ...] = ("host", "check", "optimistic")  # device_routing の明示の語彙（None は既定）


@dataclass
class _UvaTables:
    """E-H24 C: PCIe share の表（device は address 固定で graph に焼ける。host は pinned の書き場）。

    key は (層×512＋expert) → 自分の番号（GPU が読む expert）か −1、off は基準 tensor（base）の先頭からの byte の差（既定 0 は
    base 自身を指す。読み飛ばす行の読みが安全な先頭になる）、glob は gate・up・down の global（FP32）。
    """

    registry: Any
    base: Tensor
    key_dev: Tensor
    off_dev: Tensor
    glob_dev: Tensor
    key_host: Tensor
    off_host: Tensor
    glob_host: Tensor
    glob_cache: dict[int, tuple[float, float, float]]
    stage_glob: Tensor | None = None
    stage_blk_row: Tensor | None = None
    host_by_layer: dict[int, dict[int, tuple[np.ndarray, tuple[float, float, float]]]] = field(default_factory=dict)
    selected: int = 0
    blocks: int = 0
    dma_calls: int = 0
    dma_experts: int = 0


@dataclass(frozen=True)
class WholeVerify:
    """E-H23: 検証 forward 全体の graph の結果（logits・tap・層の順の観測 (層, mass, logits)・投機の採用で使う行ごとの状態）。"""

    logits: Tensor
    taps: dict[int, Tensor]
    observe: list[tuple[int, Tensor, Tensor]]
    captures: dict[tuple[str, int], list[dict[str, object]]]


@dataclass(frozen=True)
class RoutingChoice:
    """動的 P2T の検証 block（decode を含む）の routing の経路（E-H12d）。起動の receipt・log に出す。

    routing: "host"（reference の `DynamicRouting`）・"device_check"・"device_optimistic"（`DeviceDynamicRouting`）。
    source: "explicit"（device_routing の明示）か "default"（構成から決まる既定）。
    graphs: device routing の層の routing を CUDA graph で再生するか（host は False）。reason: 決まった理由（英語、利用者向け）。
    """

    routing: str
    source: str
    graphs: bool
    reason: str

    @property
    def mode(self) -> str | None:
        """`DeviceDynamicRouting` の miss_mode（"check"・"optimistic"）。host routing は None。"""
        return None if self.routing == "host" else self.routing.removeprefix("device_")

    def document(self) -> dict[str, Any]:
        """receipt の形（JSON にできる dict）。"""
        return {"routing": self.routing, "source": self.source, "graphs": self.graphs, "reason": self.reason}


def resolve_routing(requested: str | None, *, cuda_graphs: bool, two_tier: bool) -> RoutingChoice:
    """routing の経路を決める（E-H12d、親の決定・ユーザー承認 2026-11-21）。

    既定（requested=None）: CUDA graph が有効なら device routing の check（graph で再生）、無ければ host routing（eager の device
    routing は host より遅いので既定にしない）。E-H13 (2): 2 段 cache（gpu_slots）も同じ規則（3060 で一致と速さを確かめた。全て GPU 段の
    層は graph の計画、RAM 段のある層は E-H10 の host の計画）。明示（"host"・"check"・"optimistic"）はそのまま使う。2 段 cache と
    optimistic は BLOCK。語彙外は BLOCK。
    """
    if requested is not None and (type(requested) is not str or requested not in ROUTING_REQUESTS):
        raise BlockError(f"BLOCK device_routing must be None (default), 'host', 'check' or 'optimistic': {requested!r}")
    if requested is None:
        if cuda_graphs and two_tier:
            return RoutingChoice("device_check", "default", True,
                                 "CUDA graphs are on: device routing (check) is the default "
                                 "(two-tier cache: RAM-tier layers use the host plan)")
        if cuda_graphs:
            return RoutingChoice("device_check", "default", True, "CUDA graphs are on: device routing (check) is the default")
        return RoutingChoice("host", "default", False,
                             "CUDA graphs are off: host routing is the default (eager device routing is explicit only)")
    if requested == "host":
        return RoutingChoice("host", "explicit", False, "device_routing='host' was requested")
    if two_tier and requested == "optimistic":
        raise BlockError("BLOCK optimistic device routing is not wired for the two-tier cache "
                         "(RAM-tier experts need the host every layer); use device_routing='check'")
    eager = "" if cuda_graphs else " (eager: CUDA graphs are off)"
    tier = " (two-tier cache: RAM-tier layers use the host plan)" if two_tier else ""
    return RoutingChoice(f"device_{requested}", "explicit", cuda_graphs, f"device_routing={requested!r} was requested{eager}{tier}")


def expert_tiles(experts: list[int], *, tile: int) -> list[list[int]]:
    """expert ID を昇順に並べ、tile 個ずつに分ける（決定的）。空・tile<1 は BLOCK する。"""
    if type(tile) is not int or tile < 1:
        raise BlockError("BLOCK tile must be a positive integer")
    ordered = sorted(set(experts))
    return [ordered[i:i + tile] for i in range(0, len(ordered), tile)]


# host（CPU RAM）に置いたまま行だけ引く表。embedding（32GB＋8GB 構成の配置、design §2.2）と PLE の N-gram 表（memmap、約 51GB）。
HOST_RESIDENT_SUFFIXES: tuple[str, ...] = ("embed.weight", ".ple.table")


ROUTED_BF16_MIN_ROWS = 9  # E-H19: BF16 の tensor core の分割を使う最小の行数（decode・検証 block は従来）
_GATHER_PARALLEL_MIN_ROWS = 4096  # これ以上の行を引く時だけ thread で分ける（decode の少ない行は従来どおり 1 回）
_GATHER_THREADS = 16


_GATHER_SMALL_MIN_ROWS = 8  # 大きい表（SSD の memmap）は、この行数から thread で分ける（decode・検証 block の N-gram の行）
_GATHER_SMALL_TABLE_BYTES = 4 << 30  # 「大きい表」の下限（N-gram の表は約 51GB。RAM にある小さい表は 1 回で引く）
_GATHER_POOL: Any = None
_PLE_PREFETCH_POOL: Any = None


def _ple_prefetch_pool() -> Any:
    """B4: PLE N-gram の草案時先読み用の常駐 thread 群（2 本）。`_GATHER_POOL` と別に持ち、先読みが並列 gather を塞がないようにする。"""
    global _PLE_PREFETCH_POOL
    if _PLE_PREFETCH_POOL is None:
        from concurrent.futures import ThreadPoolExecutor

        _PLE_PREFETCH_POOL = ThreadPoolExecutor(2, thread_name_prefix="vt-ple-pf")
    return _PLE_PREFETCH_POOL


def _gather_pool() -> Any:
    """行を引く thread 群（process に 1 つ。呼出しごとに作らない: 16 本の起動だけで約 1ms かかる）。"""
    global _GATHER_POOL
    if _GATHER_POOL is None:
        from concurrent.futures import ThreadPoolExecutor

        _GATHER_POOL = ThreadPoolExecutor(_GATHER_THREADS, thread_name_prefix="vt-gather")
    return _GATHER_POOL


def _advise_random(table: Tensor) -> bool:
    """大きい host の表（SSD の mmap の N-gram）の先読みを切る（`madvise(MADV_RANDOM)`）。戻りは助言が通ったか。

    E-H22 実機（3060、overlay の SSD）: 表の乱数位置の 1 行は、`pread` なら 4KB で 123 µs、mmap の page fault では先読みが付いて
    約 420 µs だった（16 行で 6.7 ms）。行の位置は hash で散っているので先読みは当たらない。値は変わらない（読み方の助言だけ）。
    """
    import ctypes
    import mmap
    import sys

    if sys.platform not in ("linux", "darwin") or table.device.type != "cpu":
        return False
    page = mmap.PAGESIZE
    addr = int(table.data_ptr())
    start = addr & ~(page - 1)
    length = addr + table.numel() * table.element_size() - start
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        libc.madvise.restype = ctypes.c_int
        return int(libc.madvise(ctypes.c_void_p(start), ctypes.c_size_t(length), 1)) == 0  # 1 = MADV_RANDOM（Linux・macOS）
    except (OSError, AttributeError):
        return False


def _gather_rows(table: Tensor, ids: Tensor, *, split_small: bool = True) -> Tensor:
    """host の表（N-gram の memmap 等）から行を引く。thread で区間に分けて引く（値と順序は `table[ids]` と同じ）。

    E-H18 実機: prefill の 1 chunk で N-gram の表（48GB、SSD の memmap）の行を引くのに 465ms。行ごとの page fault が
    1 本ずつ SSD を読むため。区間に分けて並行に引くと、SSD の並行読み（4 本以上で約 1.8GB/s）が使える。
    E-H22 実機（3060）: decode・検証 block の PLE も、1 token（約 32 行）を 1 本ずつの page fault で引いて 1 回 4.6ms、
    検証 forward 1 回で約 23ms を forward の先頭（GPU が待つ区間）で使っていた。大きい表は 8 行から分ける。
    Direct-UVA（大容量 RAM 常駐）では `split_small=False` で 128 行以下の 16 スレッド分割の競合を省く。
    """
    n = int(ids.numel())
    big = split_small and (table.numel() * table.element_size() >= _GATHER_SMALL_TABLE_BYTES)
    if ids.ndim != 1 or n < (_GATHER_SMALL_MIN_ROWS if big else _GATHER_PARALLEL_MIN_ROWS):
        return table[ids]
    out = torch.empty((n, *table.shape[1:]), dtype=table.dtype)
    step = -(-n // _GATHER_THREADS)

    def one(start: int) -> None:
        torch.index_select(table, 0, ids[start:start + step], out=out[start:start + step])

    list(_gather_pool().map(one, range(0, n, step)))
    return out


class TorchDeviceBackend(ReferenceBackend):
    """指定 device 上で `ReferenceBackend` の全操作を実行する。routed MoE は hybrid（経路を記録する）。"""

    conversation_supported = True  # 段b: 長期会話印を QSA 経路（resident/非resident）と GDN graph の対応として宣言する

    def __init__(self, device: str = "cpu", *, policy: HybridPolicy | None = None, device_slots: bool | None = None,
                 stage_factory: Any = None, fused_routed: bool | None = None, dense_prec: int = 1,
                 gdn_kernel: str | None = None, hc_kernel: str | None = None, cuda_graphs: bool | None = None,
                 gpu_slots: int | None = None, segment_policy: SegmentPolicy | None = None, ram_tier_kernel: str = "native",
                 ram_tier_cpu_max_tokens: int = RAM_TIER_CPU_MAX_TOKENS, device_routing: str | None = None,
                 qsa_resident: bool | None = None, qsa_capacity_step: int | None = None,
                 qsa_prefill_batched: bool = False, kv_host: bool = False, qsa_triton_attention: bool = False,
                 routed_prefill_bf16: bool = False, tier_adaptive: tuple[int, int, float] | None = None,
                 ram_handshake: bool = False, ram_handshake_loads: bool = False) -> None:
        """device を解析して保持する。CUDA が使えなければ生成時に BLOCK する（黙って CPU にしない）。

        既定（E-H10）: CUDA は GDN を FLA・HC を融合・CUDA graph on・融合 routed on・routed は全 token を device 経路。
        CPU は従来どおり参照の経路（routed は CPU 経路）。FLA が読めない CUDA 環境は理由付き BLOCK（参照へ黙って戻さない）。
        device_slots は動的 cache の device slot（読込みを device へ発行する鏡）の on/off。None は既定（CUDA の時だけ on）。
        stage_factory は検査用の注入口（偽 lane）。None なら `open_device_slots`（実 lane）を使う。
        fused_routed は device 経路の融合 kernel（E-H4）の on/off。None は既定（CUDA は on）。CUDA 以外での on は BLOCK する。
        gdn_kernel（E-H9）: "reference"（参照の式の torch 演算）か "fla"（FLA 0.5.2。CUDA のみ。`gdn_fla` hook に登録）。
        hc_kernel（E-H9）: "torch"（E-H8c の W8A16 の torch 経路）か "triton"（HC の mix・combine の融合。CUDA のみ）。
        cuda_graphs（E-H9）: decode・検証 block（token 数 ≤ 8）の演算を CUDA graph で再生する（CUDA のみ）。
        gpu_slots（E-H10）: 2 段 cache の GPU 段の容量（device の row 数）。None は従来（物理 slot の全部が device）。
        int を与えると、GPU 段は `GpuSegment`（segment_policy、既定は D1 上位）で turn の始まりに選び、RAM 段の expert は
        ram_tier_kernel（"native" は C kernel、"torch" は同じ式の torch の模倣）で計算する。両段の pair の down 出力を
        1 つの pair 表に集め、expert ID 昇順の combine で BF16 へ 1 回だけ丸める。ram_tier_cpu_max_tokens を超える
        token 数（prefill）は RAM 段の bytes を device の staging へ送って融合 kernel で計算する。
        device_routing（E-H12）: 検証 block（decode を含む）の routing と LRU の touch を device で行う（Engine が
        `DeviceDynamicRouting` を作る）。"optimistic" は forward の途中で host へ読み出さず、読込みが要れば token をやり直す。
        "check" は層ごとに読込みの数を読む。"host" は従来の host の routing。
        E-H12d: None は構成から決まる既定（`resolve_routing`）: CUDA graph が有効なら "check"（graph で再生）、cuda_graphs off・
        CPU は host の routing（E-H13 (2): 2 段 cache も同じ規則。2 段 cache と "optimistic" は BLOCK）。決まった経路は
        `routing_choice`（receipt）に残す。
        qsa_resident（E-H14 P1）: QSA の KV・圧縮 key を層ごとの常駐 buffer に置き、indexer・選択・attention を device だけで行う
        （今の経路と bit 一致、forward の途中の host 同期なし）。None は既定（CUDA だけ on、CPU は明示の時だけ。親の決定 2026-11-21）。
        qsa_capacity_step は KV の容量の単位（token、None は GPU KV 8,192・CUDA ram_pinned KV 32,768。検査用に小さくできる）。
        tier_adaptive（E-H20、実験・既定 None）: 2 段 cache の GPU 段を turn の途中でも使われ方で入れ替える (window, swaps, decay)。
        decode・検証 block（8 行以下）の routing で (層, expert) の使用回数を device で数え（forward ごとに decay 倍）、window 回の
        検証 block ごと（block を閉じた後）に、GPU 段の外で回数の多いものと中で少ないものを最大 swaps 個入れ替える（`retier`）。
        expert を計算する段が変わるので、値は静的な選び方と bit 一致しない（RAM 段の C kernel と GPU の kernel の丸めの差）。
        qsa_prefill_batched（E-H17、実験・既定 off）: prefill（9 行以上の forward）の QSA indexer の射影・q の norm・group の平均・score を
        行ごとでなく束ねて計算する。値は行ごとの計算と bit 一致しない（選択の順位が近い同点で入れ替わり得る）。decode・検証 block は変えない。
        """
        spec = parse_device(device)
        super().__init__(spec.torch_device)
        self.spec = spec
        cuda = spec.kind == "cuda"
        if fused_routed is not None and type(fused_routed) is not bool:
            raise BlockError("BLOCK fused_routed must be a bool or None")
        if dense_prec not in (0, 1) or type(dense_prec) is not int:
            raise BlockError("BLOCK dense_prec must be 0 (ieee, default) or 1 (tf32)")
        gdn_kernel = ("fla" if cuda else "reference") if gdn_kernel is None else gdn_kernel
        hc_kernel = ("triton" if cuda else "torch") if hc_kernel is None else hc_kernel
        cuda_graphs = cuda if cuda_graphs is None else cuda_graphs
        if gdn_kernel not in ("reference", "fla"):
            raise BlockError(f"BLOCK gdn_kernel must be 'reference' or 'fla': {gdn_kernel!r}")
        if hc_kernel not in ("torch", "triton"):
            raise BlockError(f"BLOCK hc_kernel must be 'torch' or 'triton': {hc_kernel!r}")
        if type(cuda_graphs) is not bool:
            raise BlockError("BLOCK cuda_graphs must be a bool")
        if not cuda and (gdn_kernel != "reference" or hc_kernel != "torch" or cuda_graphs):
            raise BlockError("BLOCK the FLA GDN, the fused HC and CUDA graphs require a CUDA device (the CPU path is the reference)")
        self.gdn_kernel = gdn_kernel
        self.hc_kernel = hc_kernel
        self.cuda_graphs = cuda_graphs
        self.dense_prec = dense_prec  # dense の tl.dot の精度（既定 1: tf32、E-H8 の親の決定。0 は ieee の比較用）
        if fused_routed and not cuda:
            raise BlockError("BLOCK fused routed kernel requires a CUDA device (the CPU path is the reference)")
        self.fused_routed = cuda if fused_routed is None else fused_routed
        if gpu_slots is not None and (type(gpu_slots) is not int or gpu_slots < 0):
            raise BlockError("BLOCK gpu_slots must be a non-negative integer or None")
        if ram_tier_kernel not in ("native", "torch"):
            raise BlockError(f"BLOCK ram_tier_kernel must be 'native' or 'torch': {ram_tier_kernel!r}")
        if type(ram_tier_cpu_max_tokens) is not int or ram_tier_cpu_max_tokens < 1:
            raise BlockError("BLOCK ram_tier_cpu_max_tokens must be a positive integer")
        # E-H12d: 経路の既定は構成から決める（CUDA graph あり → device の check、無し → host。E-H13 (2) で 2 段 cache も同じ）。明示はそのまま。
        self.routing_choice = resolve_routing(device_routing, cuda_graphs=cuda_graphs, two_tier=gpu_slots is not None)
        self.device_routing = self.routing_choice.mode  # Engine が DeviceDynamicRouting を作る方式（host routing は None）
        self._dev_routing: Any = None  # E-H12: Engine が結ぶ DeviceDynamicRouting（融合 routed の計画を device で作る）
        self.planned_routed_calls = 0  # device の計画で計算した routed の呼出し数（観測）
        self.graph_planned_calls = 0  # そのうち、層の routing の graph が作った計画を使った呼出し数（E-H12c、観測）
        self.gpu_slots = gpu_slots
        self.ram_tier_kernel = ram_tier_kernel
        self.ram_tier_cpu_max_tokens = ram_tier_cpu_max_tokens
        self._explicit_segment_policy = segment_policy is not None
        self._segment_policy: SegmentPolicy = TopUtilityPolicy() if segment_policy is None else segment_policy
        self._segment: GpuSegment | None = None  # 2 段 cache の GPU 段（attach_residency で作る）

        # routed の経路: CUDA の既定は全 token を device（device slot ＋ 融合 kernel）。CPU の既定は CPU 経路（C kernel）。
        self.policy = (HybridPolicy(device_min_tokens=1) if cuda else HybridPolicy()) if policy is None else policy
        self._resident: ResidentPool | SourceDynamicResident | None = None
        self._cpu_moe: NativeMoE | None = None
        self._stage: Stage | None = None  # device 経路の常駐 staging（初回の device 経路で確保）
        self._guards: list[Any] = []  # slot ごとに、直前の計算の完了 event（次の copy の guard）
        self.device_slots = resolve_device_slots(cuda=spec.kind == "cuda", explicit=device_slots)
        if gpu_slots is not None and not self.device_slots:
            raise BlockError("BLOCK the two-tier cache (gpu_slots) needs device slots (device_slots=True; the CUDA default)")
        self._stage_factory = stage_factory
        self._transfers: DeviceSlotMirror | None = None  # 動的 cache の device slot（attach_residency で作る）
        # 経路の観測（検査用。どれを何回使ったか）。2 段 cache は two_tier（RAM 段は C kernel）・two_tier_staged（prefill）。
        self.route_counts: dict[str, int] = {"cpu": 0, "device": 0, "two_tier": 0, "two_tier_staged": 0}
        # 2 段 cache の段ごとの expert の計算件数（累計、E-H10）。gpu は GPU 段（device の row）、ram は RAM 段（host の bytes）。
        self.tier_counts: dict[str, int] = {"gpu": 0, "ram": 0}
        # E-H18 M2・M3（観測だけ、値は不変）: 2 段 cache の層の呼出しを行数（1・2〜8・9 以上）で分け、GPU 段・RAM 段の expert 数と
        # 位置（行）の数を数える（g = gpu / (gpu + ram)、u = (gpu + ram) / (10 × positions)）。RAM 段の C kernel の bytes と時間も数える。
        self.tier_by_rows: dict[str, dict[str, int]] = {k: {"calls": 0, "positions": 0, "gpu": 0, "ram": 0} for k in ("1", "2-8", "9+")}
        self.ram_tier_kernel_stats: dict[str, float] = {"calls": 0, "experts": 0, "bytes": 0, "seconds": 0.0}
        self.tier_moves: dict[str, int] = {"turns": 0, "promoted": 0, "demoted": 0, "adaptive_steps": 0, "adaptive_swaps": 0}
        # E-H13 (2): device routing の検証 block の中の 2 段 cache の層を、graph の計画（device）と E-H10 の host の計画のどちらで
        # 計算したかの累計（host routing では数えない）
        self.two_tier_plans: dict[str, int] = {"device": 0, "host": 0}
        self._ram_pinned: Tensor | None = None  # RAM 段の pair 出力を device へ送る pinned buffer（再利用）
        self._ram_event: Any = None  # 上の buffer の直前の copy の完了 event（上書きの前に待つ）
        # expert 単位の読みの観測（request の dynamic_cache に出す）。device_slot_reads は device slot を直接読んだ件数、
        # host_staged_reads は host の bytes を staging し直して device へ送った件数、cpu_host_reads は CPU 経路が host を読んだ件数。
        self.read_counts: dict[str, int] = {"device_slot_reads": 0, "host_staged_reads": 0, "cpu_host_reads": 0}
        self.hooks = KernelHooks()  # 高速 kernel の差し込み口（未登録は参照）
        self._fp8: dict[str, FP8Weight] = {}  # 読込み時に検査済みの FP8 重み（CUDA の W8A16 kernel が使う）
        self._nvfp4: dict[str, tuple[Tensor, Tensor, Tensor]] = {}  # 読込み時に検査済みの非ルーテッド NVFP4 重み（CUDA 融合 GEMV/展開用）
        self._layout: Layout | None = None  # 融合 kernel の expert の layout（初回の融合呼出しで 1 回作る）
        self._host_checked: dict[int, Tensor] = {}  # 配置時に有限検査済みの host 常駐の表（id → 表。参照を持つので id は再利用されない）
        self._weights_checked: dict[int, Tensor] = {}  # 有限検査を積んだ device の重み（E-H9 の融合 HC。id → 重み）
        self._guard: FiniteGuard | None = FiniteGuard() if spec.kind == "cuda" else None  # device 経路の有限検査（遅延）
        # E-H9: FLA の GDN の口（gdn_kernel="fla"）、演算ごとの CUDA graph（cuda_graphs）、graph の GDN の状態 buffer（層ごと）
        self._gdn_kernels: Any = None
        self._graphs: OpGraphs | None = OpGraphs(self.device, self._guard) if cuda_graphs else None
        self._gdn_bufs: dict[int, _GDNBuffers] = {}
        # E-H39a: verify_whole 向けのキャッシュ済み slot_globals・ダミー tier_counts・Zero-copy GDN capture バッファ
        self._slot_globals_buf: Tensor | None = None
        self._slot_globals_ver: tuple[int, int, int] = (-1, -1, -1)
        self._dummy_tiers: Tensor | None = None
        self._gdn_cap_bufs: dict[int, tuple[Tensor, Tensor]] = {}
        self._gdn_cap_rows: dict[tuple[int, int], list[dict[str, object]]] = {}
        self._gdn_cap_ver = 0
        self._gdn_cap_storages: set[int] = set()
        self._whole_replay_cache: dict[tuple[Any, ...], tuple[Any, ...]] = {}
        if qsa_resident is not None and type(qsa_resident) is not bool:
            raise BlockError("BLOCK qsa_resident must be a bool or None")
        self.qsa_resident = cuda if qsa_resident is None else qsa_resident
        if type(qsa_prefill_batched) is not bool:
            raise BlockError("BLOCK qsa_prefill_batched must be a bool")
        self.qsa_prefill_batched = qsa_prefill_batched  # E-H17（実験、既定 off）: prefill の QSA indexer を行ごとでなく束ねて計算する
        effective_qsa_step = (
            (QSA_KV_HOST_CAPACITY_STEP if (kv_host and cuda) else QSA_CAPACITY_STEP)
            if qsa_capacity_step is None else qsa_capacity_step
        )
        self._qsa: ResidentQSA | None = (ResidentQSA(self, capacity_step=effective_qsa_step, batched_prefill=qsa_prefill_batched,
                                                     kv_host=kv_host, triton_attention=qsa_triton_attention)
                                         if self.qsa_resident else None)
        if kv_host and self._qsa is None:
            raise BlockError("BLOCK kv_host (kv_placement=ram_pinned) needs the resident QSA path (qsa_resident)")
        self.kv_host = kv_host  # E-H19 7: KV の code を host の RAM に置く（選んだ行だけを device へ）
        self.routed_prefill_bf16 = routed_prefill_bf16
        # E-H20: 状態の切替え（spec_state_capture）の検証 block の GDN を、射影は全行で 1 回・再帰だけ行ごとにする（gdn_rows_capture）。
        # 3060 で行ごとの経路（graph）と出力・各行の状態が bit 一致（tests/test_eh20_gdn_rows_capture.py）なので既定 on
        self.gdn_rows_batched = True
        self.routed_gemv_max_tokens = 1  # E-H21（実験）: GEMV 形を使う最大の token 数（1 は従来の FORM_AUTO と同じ）
        self.gdn_rows_graph = False  # E-H21（実験）: 行ごとの GDN を層ごとの graph で（A/B のため）
        self.region_graphs = False  # E-H22（実験）: 検証 block の層の区間を 1 つの graph で再生する（ffn_region）
        # E-H23（既定 off）: 検証 forward 全体（48 層・final・lm_head）を 1 つの CUDA graph で再生する（`verify_whole`）。QSA の score と
        # attention は static な形（値は bit 一致しない。品質で判定）
        self.verify_graph = False
        # E-H24 C（既定 0）: PCIe share。RAM 段の常駐の expert のうち、(層, expert) の hash で選んだ割合を GPU で計算する
        # （worker は計算しない）。既定 `pcie_share_dma=True` は既存の 48 slot staging へ cudaMemcpyAsync DMA（10.8 GB/s）してから
        # VRAM 上で計算する（UVA 直接読み 0.5〜4.0 GB/s の 2.7〜20 倍速）。CUDA graph capture 中は自動で固定 address の UVA 経路を使う
        self.pcie_share = 0.0
        self.pcie_share_dma = True
        self._uva: _UvaTables | None = None
        self._uva_active = False
        # B3（実験・既定 off）: GPU 段の routed MoE を q8_16 活性 × 2×E2M1 重みの整数積和 kernel で計算する
        self.routed_int8 = False
        # B8（実験・既定 off）: prefill（9 行以上）の P2T 観測を device 上で [1, E] FP64 へ集計する（330MB D2H 削減）
        self.prefill_observe_gpu = False
        # B6（先読みの絞込み。値は不変）: `attach_handshake` で RamHandshake へ引き継ぐ
        self.prefetch_rule = False
        self.prefetch_top_k = 10
        self.prefetch_max_rows = 0
        self.prefetch_scale = 1.0
        # B4（PLE N-gram の草案時先読み。値は不変）: (table_id, row_ids) → (Future[Tensor], start, end)
        self._ple_prefetch: dict[tuple[int, tuple[int, ...]], tuple[Any, int, int]] = {}
        self.ple_prefetch_submitted = 0
        self.ple_prefetch_hits = 0
        self.verify_whole_calls = 0
        self.verify_whole_misses = 0  # flag が on なのに条件が合わず層ごとの経路を使った検証 forward の数
        self._whole_storage: tuple[int, ...] | None = None
        self.region_calls = 0
        self.expert_mmap = False  # E-H22b（実験・既定 off）: worker が非常駐の expert を file の mmap から直接計算する（page cache を写さない）
        self._qsa_region_storage: dict[int, int] = {}  # 層 → QSA の区間の graph が焼き込んだ buffer の世代
        if tier_adaptive is not None:
            w_, s_, d_ = tier_adaptive
            if type(w_) is not int or w_ < 1 or type(s_) is not int or s_ < 1 or not 0.0 < float(d_) <= 1.0:
                raise BlockError("BLOCK tier_adaptive must be (window>=1, swaps>=1, 0<decay<=1)")
            if gpu_slots is None:
                raise BlockError("BLOCK tier_adaptive needs the two-tier cache (gpu_slots)")
        self.tier_adaptive = tier_adaptive
        self.drafter_graph = False  # E-H22c（既定 off）: 草案の device の計算を CUDA graph で再生する（Engine の構築前に設定する）
        self.ple_warm = True  # E-H22c: 検証 block の N-gram の行をまとめて先に読む（値は同じ。A/B の比較用に切れる）
        # E-H21 段 1（実験・既定 off）: 2 段 cache の検証 block の RAM 段を、pinned の表で受け渡す C の worker で計算する（host の同期・
        # Python の計画をなくす。値は今の経路と bit 一致の想定、実機で token 列を比べてから既定を決める）
        if ram_handshake and (spec.kind != "cuda" or gpu_slots is None):
            raise BlockError("BLOCK ram_handshake needs CUDA and the two-tier cache (gpu_slots)")
        self.ram_handshake = ram_handshake
        # E-H21 段 2（実験・既定 off）: 読込みも worker に任せ、routing の層ごとの読出しをなくす。非決定性の原因（host_rows の pinned の
        # 使い回し）は 400a671 で直し、3060（h21）で新しい process の 2 回が一致・段 1 と同じ token 列（値は不変）を確かめた
        if ram_handshake_loads and not ram_handshake:
            raise BlockError("BLOCK ram_handshake_loads needs ram_handshake")
        self.ram_handshake_loads = ram_handshake_loads
        # 16GB/24GB+ GPU 向け高速化: 動的ロード・RAM 段 expert を CPU で計算せず pinned slab → VRAM staging 経由で GPU 計算する
        self.hs_gpu_loads = False
        # Direct-UVA（None=auto, True=必須, False=無効）: `/dev/shm` 共有 pinned 表から GPU 直接計画＋UVA コピーし C ワーカーを排除
        self.direct_uva: bool | None = None
        self._handshake: Any = None
        self._hs_stream: torch.cuda.Stream | None = None  # HS_FLAG_GPU_LOADS の wait+UVA stage 並列化用専用 CUDA stream
        self._hs_block: Any = None  # E-H21: address の表を書いた block（block ごとに 1 回）
        self.handshake_calls = 0
        # E-H30: prefill の RAM 段 expert を cudaHostRegister でピン留めし、CPU memcpy なしの直接 H2D DMA で staging へ送る
        self._stage_uva: Any = None
        self._stage_uva_disabled = False
        self.direct_h2d_copies = 0
        # E-H32 (Strata-HotRod GPU stand-in, 実験・既定 0=off): Decode 検証で上位 K 順位のみ RAM/SSD を許可し下位を GPU 常駐で代用
        self.gpu_standin_rank: int = 0
        self.gpu_standin_layers: tuple[int, ...] | None = None
        self._tier_score: Tensor | None = None  # E-H20: (層 × expert) の使用回数（device、tier_adaptive の時だけ）
        # E-H22c（実験・既定 "lfu"＝従来）: 入替えの選び方。"lru" は直前の検証 block で使った GPU 段の外の key を、最も昔に使った
        # 中の key と入れ替える（routing の記録の再生で、3060 の 1,290 slot の GPU 段の pair の割合が lfu 32 個の 0.566 に対し
        # lru 128 個で 0.653。`rental/h22/tier_replay.py`）。値は lfu と同じく静的な選び方と bit 一致しない
        self.tier_policy = "lfu"
        self._tier_last: Tensor | None = None  # E-H22c: (層 × expert) を最後に使った検証 block の番号（device、-1 は未使用）
        self._tier_forwards = 0
        self._tier_now: Tensor | None = None  # E-H24: 今の block の番号（device。lru の記録を graph の中で書く）
        self.tier_async_copy = True  # E-H24 A: 入替えの copy を UVA の kernel で非同期に（CUDA・worker の読込みの時）
        self._dense_cache: dict[str, tuple[Any, Tensor]] = {}  # E-H19: CUDA の dense_matrix の結果（重みの object ごと）
        # E-H20（観測・既定 None）: 2 段 cache の routing の記録（turn の始まりの D1 の有用度と、層ごとの routing の ID）。
        # GPU 段の選び方（静的・適応）を記録で比べるため。list を与えた時だけ追記する
        self.route_trace: list[Any] | None = None  # E-H19（実験・既定 off）: prefill の融合 routed を BF16 の tensor core で
        if qsa_prefill_batched and self._qsa is None:
            raise BlockError("BLOCK qsa_prefill_batched needs the resident QSA path (qsa_resident)")
        self.qsa_path = "resident" if self.qsa_resident else "reference"  # E-H14: QSA の経路（観測・receipt 用）
        if gdn_kernel == "fla":
            self._register_fla_gdn()
        if spec.kind == "cuda":
            # FP32 積和の定義を保つ（TF32 は仮数を削るため参照と違う数値になる）。
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

    @contextmanager
    def suspend_graphs(self) -> Iterator[None]:
        """E-H38a: prefill 中（会話境界の 2 token chunk 等）は OpGraphs の capture/replay を抑止し eager で実行する。"""
        graphs = self._graphs
        if graphs is None or graphs.suspended:
            yield
            return
        graphs.suspended = True
        try:
            yield
        finally:
            graphs.suspended = False

    def _finite(self, x: TensorHandle, name: str) -> Tensor:
        """CUDA は有限検査を forward 末の 1 回の flush へ遅らせる（同期を計算の途中で起こさない）。CPU は即時（参照と同じ）。"""
        if self._guard is None:
            return super()._finite(x, name)
        return self._guard.check(check_handle(x, name, self.device), name)

    def finite_flush(self) -> None:
        """forward の終わりに、積んだ有限検査を 1 回で判定する（非有限なら BLOCK、検査点名つき）。CPU は no-op。"""
        if self._guard is not None:
            self._guard.flush()

    def finite_flush_with(self, extra: Tensor) -> list[int]:
        """有限検査の flush と同じ 1 回の読出しに、device の値（E-H12 の routing の印）を載せて返す。

        CUDA は FiniteGuard の取り出しに連結する（forward 末の読出しは増えない）。CPU は有限検査が即時なので印だけを読む。
        """
        if self._guard is not None:
            return self._guard.flush(extra)
        return [int(v) for v in extra.to("cpu").tolist()]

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
            prec = 2 if self.routed_prefill_bf16 and a.shape[0] >= ROUTED_BF16_MIN_ROWS else self.dense_prec
            return linear_cuda(a, prepared, prec=prec)
        nv4 = self._nvfp4.get(name) if self.device.type == "cuda" else None
        if nv4 is None and self.device.type == "cuda":
            w = weights.get(name)
            if isinstance(w, Tensor) and w.dtype == torch.uint8 and (name + ".scale") in weights and (name + ".global") in weights:
                nv4 = (
                    self._finite(w, name),
                    self._finite(weights[name + ".scale"], name + ".scale"),
                    self._finite(weights[name + ".global"], name + ".global"),
                )
        if nv4 is not None:
            a = self._finite(x, "linear input")
            w_data, w_block, w_glob = nv4
            if a.dtype != BF or a.ndim != 2 or a.shape[1] != w_data.shape[1] * 2:
                raise ValueError("linear input must be BF16[N,I] matching the NVFP4 weight")
            if int(a.shape[0]) <= 8:
                from vtrino_engine.backends.torch_device.fused_routed_int8 import nvfp4_gemv_cuda

                fast = nvfp4_gemv_cuda(a, w_data, w_block, w_glob, out_f32=False)
                if fast is not None:
                    return fast
            from vtrino_engine.backends.torch_device.fused_routed_int8 import nvfp4_dequant_dense_bf16_cuda

            wf_bf = nvfp4_dequant_dense_bf16_cuda(w_data, w_block, w_glob)
            if wf_bf is None:
                wf_bf = nvfp4_decode(w_data, w_block, w_glob)
            if self.routed_prefill_bf16 and int(a.shape[0]) >= ROUTED_BF16_MIN_ROWS:
                return torch.nn.functional.linear(a, wf_bf)
            return bf(torch.nn.functional.linear(a.float(), wf_bf.float()))
        if self.device.type == "cuda" and isinstance(w, Tensor) and w.dtype == BF and name + ".scale" not in weights:
            # E-H35e: M<=8 は BF16→FP32 積和の直接 GEMV で `w.float()` 一時確保＋SGEMM を完全排除する。
            a = self._finite(x, "linear input")
            if a.dtype != BF or a.ndim != 2 or a.shape[1] != w.shape[1]:
                raise ValueError("linear input must be BF16[N,I] matching the weight")
            wf_t = self._finite(w, name)
            if int(a.shape[0]) <= 8:
                from vtrino_engine.backends.torch_device.fused_routed_int8 import bf16_gemv_cuda

                fast = bf16_gemv_cuda(a, wf_t, out_f32=False)
                if fast is not None:
                    return fast
            if self.routed_prefill_bf16 and int(a.shape[0]) >= ROUTED_BF16_MIN_ROWS:
                # E-H40e: Prefill 大行列の BF16 線形は FP32 変換＋SGEMM ではなく BF16 Tensor Core（FP32 累算）で直接計算する
                return torch.nn.functional.linear(a, wf_t)
            return bf(torch.nn.functional.linear(a.float(), wf_t.float()))
        return super().linear(x, weights, name)

    def _hc_dense_f32(self, x: Tensor, weights: Mapping[str, TensorHandle], name: str, *, out_f32: bool = True) -> Tensor:
        """HC の射影の積和（丸め前）。FP8 で準備済みなら W8A16 kernel、BF16 は CUDA なら直接 GEMV / cuBLAS GEMM。"""
        prefill_tc = self.device.type == "cuda" and self.routed_prefill_bf16 and int(x.shape[0]) >= ROUTED_BF16_MIN_ROWS
        prepared = self._fp8.get(name)
        if prepared is not None:
            prec = 2 if prefill_tc else self.dense_prec
            return linear_cuda(x, prepared, prec=prec, out_f32=out_f32)
        nv4 = self._nvfp4.get(name) if self.device.type == "cuda" else None
        if nv4 is None and self.device.type == "cuda":
            w = weights.get(name)
            if isinstance(w, Tensor) and w.dtype == torch.uint8 and (name + ".scale") in weights and (name + ".global") in weights:
                nv4 = (
                    self._finite(w, name),
                    self._finite(weights[name + ".scale"], name + ".scale"),
                    self._finite(weights[name + ".global"], name + ".global"),
                )
        if nv4 is not None:
            w_data, w_block, w_glob = nv4
            if x.dtype == BF and x.ndim == 2 and int(x.shape[0]) <= 8:
                from vtrino_engine.backends.torch_device.fused_routed_int8 import nvfp4_gemv_cuda

                fast = nvfp4_gemv_cuda(x, w_data, w_block, w_glob, out_f32=out_f32)
                if fast is not None:
                    return fast
            from vtrino_engine.backends.torch_device.fused_routed_int8 import nvfp4_dequant_dense_bf16_cuda

            wf_bf = nvfp4_dequant_dense_bf16_cuda(w_data, w_block, w_glob)
            if wf_bf is None:
                wf_bf = nvfp4_decode(w_data, w_block, w_glob)
            if prefill_tc and not out_f32:
                return torch.nn.functional.linear(x, wf_bf)
            y_f32 = torch.nn.functional.linear(x.float(), wf_bf.float())
            return y_f32 if out_f32 else bf(y_f32)
        w = weights[name]
        if isinstance(w, Tensor) and w.dtype == BF and name + ".scale" not in weights:
            wt = self._finite(w, name)
            if self.device.type == "cuda" and x.dtype == BF and x.ndim == 2 and int(x.shape[0]) <= 8:
                from vtrino_engine.backends.torch_device.fused_routed_int8 import bf16_gemv_cuda

                fast = bf16_gemv_cuda(x, wt, out_f32=out_f32)
                if fast is not None:
                    return fast
            if prefill_tc and x.dtype == BF:
                # E-H40e: Prefill の HC down/up は BF16 Tensor Core（FP32 累算）で計算し、up は BF16 のまま mix_out へ渡す
                y = torch.nn.functional.linear(x, wt)
                return y.float() if out_f32 else y
            wf = wt.float()
            out_t = torch.nn.functional.linear(x.float(), wf) if self.device.type == "cuda" else matmul_rows(x.float(), wf)
            return out_t if out_f32 else bf(out_t)
        dm = dense_matrix(weights, name, self.device)
        out_t = torch.nn.functional.linear(x.float(), dm) if self.device.type == "cuda" else matmul_rows(x.float(), dm)
        return out_t if out_f32 else bf(out_t)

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
        up_out_f32 = not (self.routed_prefill_bf16 and int(s.shape[0]) >= ROUTED_BF16_MIN_ROWS)
        mixed = hc_triton.mix_out(self._hc_dense_f32(s1, weights, prefix + "up", out_f32=up_out_f32), normed,
                                  hidden=cfg.hidden, streams=cfg.streams)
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
        """FLA の GDN を `gdn_fla` hook に登録する（E-H9）。FLA の読込み・検査は生成時に 1 回（失敗は BLOCK、参照へ戻さない）。

        E-H10（CUDA の既定化）: FLA の import 前に要る固定の flags（REQUIRED_ENV）が未設定なら固定値を入れる
        （`gdn_fla.pin_environment`。別の値が設定済みなら BLOCK）。FLA が入っていない・版・source の hash が違う環境は BLOCK。
        """
        from vtrino_engine.backends.torch_device import gdn_fla

        gdn_fla.pin_environment()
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
            result = gdn_fla.gdn_forward(self, kernels, x, weights, state, layer, cfg)
            check_state(state).conversation_writes += 1
            return result
        return self._gdn_graphed(graphs, kernels, x, weights, state, layer, cfg)

    def gdn_rows_capture(self, x: TensorHandle, weights: Mapping[str, TensorHandle], state: StateHandle, layer: int,
                         cfg: Geometry) -> tuple[Tensor, list[dict[str, object]]] | None:
        """E-H20: 検証 block の GDN を行ごとの状態つきで 1 回で計算する（`gdn_fla.gdn_forward_capture`）。

        FLA の GDN（`gdn_fla` hook）が無い構成は None（executor は従来の行ごとの経路を使う。計算の式は同じ）。
        """
        from vtrino_engine.backends.torch_device import gdn_fla

        kernels = self._gdn_kernels
        if kernels is None or self.hooks.resolve("gdn_fla") != "registered" or not self.gdn_rows_batched:
            return None
        if cfg.eps != kernels.eps:
            raise BlockError(f"BLOCK the FLA binding uses eps {kernels.eps}: {cfg.eps}")
        graphs = self._graphs
        if not self.gdn_rows_graph or graphs is None or not isinstance(x, Tensor) or len(x) > graphs.max_tokens:
            out, states = gdn_fla.gdn_forward_capture(self, kernels, x, weights, state, layer, cfg)
            check_state(state).conversation_writes += 1
            return out, states
        # E-H21（実験・既定 off）: 層ごとの graph で再生する（式は eager の gdn_core_capture と同じ）。状態は graph の static な入力へ写し、
        # 行ごとの状態は static な出力（同じ層の次の再生で上書きされる。投機の採用で写してから次の forward に入る）。state へ書く最後の
        # 状態は写しにする
        st = check_state(state)
        channels = 2 * cfg.key_heads * cfg.key_dim + cfg.value_heads * cfg.value_dim
        ctx_key, s_key = f"gdn.{layer}.ctx", f"gdn.{layer}.S"
        conv_ctx = gdn_fla._state_value(self, st, ctx_key, (channels, cfg.conv_width - 1), BF)
        recur = gdn_fla._state_value(self, st, s_key, (cfg.value_heads, cfg.key_dim, cfg.value_dim), torch.float32)
        n = len(x)

        def body(a: Tensor, c: Tensor, r: Tensor) -> tuple[Tensor, ...]:
            a = self._finite(a, "gdn input")
            o, rows = gdn_fla.gdn_core_capture(self, kernels, a, weights, c, r, layer, cfg)
            return (o, *[cs for cs, _ in rows], *[ss for _, ss in rows])

        kernels.check()  # binding の検査（graph の再生では FLA の Python 側を通らないため、ここで毎回）
        got = graphs.run(("gdn_rows_capture", layer), body, (x, conv_ctx, recur))
        out_t, ctxs, ss = got[0], got[1:1 + n], got[1 + n:1 + 2 * n]
        st.data[ctx_key] = ctxs[-1].clone()
        st.data[s_key] = ss[-1].clone()
        st.conversation_writes += 1
        return out_t, [{ctx_key: c, s_key: r} for c, r in zip(ctxs, ss, strict=True)]

    def _gdn_graphed(self, graphs: OpGraphs, kernels: Any, x: Tensor, weights: Mapping[str, TensorHandle], state: StateHandle,
                     layer: int, cfg: Geometry) -> Tensor:
        """GDN の graph の経路（E-H9、E-H12c で状態を二重化）。conv context と再帰状態は層ごとの常駐 buffer の 2 面に置く。

        - state の値が片方の面なら、その面を読み、もう一方の面へ書く（面ごとに別の graph。複製しない）。
        - state の値が面でなければ（初回・snapshot の restore 後・別の会話）、面 0 へ写してから面 0 を読む。
        - 面を別の state が持っていた時は、先にその state の値を面の写しへ替える（同じ面を 2 つの state で共有しない）。
        - 再生の後は state の値を書いた面にする（full の snapshot は値を複製するので、面の上書きは snapshot に及ばない）。
        式は eager の `gdn_fla.gdn_core` と同じ（graph はその計算を記録したもの）。
        """
        from vtrino_engine.backends.torch_device import gdn_fla

        st = check_state(state)
        ctx_key, s_key = f"gdn.{layer}.ctx", f"gdn.{layer}.S"
        channels = 2 * cfg.key_heads * cfg.key_dim + cfg.value_heads * cfg.value_dim
        shapes = {ctx_key: ((channels, cfg.conv_width - 1), BF), s_key: ((cfg.value_heads, cfg.key_dim, cfg.value_dim), torch.float32)}
        bufs = self._gdn_bufs.get(layer)
        if bufs is None:
            bufs = _GDNBuffers((torch.zeros(shapes[ctx_key][0], dtype=BF, device=self.device),
                                torch.zeros(shapes[ctx_key][0], dtype=BF, device=self.device)),
                               (torch.zeros(shapes[s_key][0], dtype=torch.float32, device=self.device),
                                torch.zeros(shapes[s_key][0], dtype=torch.float32, device=self.device)))
            self._gdn_bufs[layer] = bufs
        holder = bufs.holder() if bufs.holder is not None else None
        if holder is not None and holder is not st:
            holder.retire_conversation()
            for side in (0, 1):
                for key, buf in ((ctx_key, bufs.ctx[side]), (s_key, bufs.recur[side])):
                    if holder.data.get(key) is buf:
                        holder.data[key] = buf.clone()  # 前の持ち主の値を写しへ（面は次の state が使う）
        read = next((side for side in (0, 1) if st.data.get(ctx_key) is bufs.ctx[side] and st.data.get(s_key) is bufs.recur[side]),
                    None)
        if read is None:
            read = 0
            for key, buf in ((ctx_key, bufs.ctx[0]), (s_key, bufs.recur[0])):
                cur = st.data.get(key)
                if cur is None:
                    buf.zero_()  # 上流の数学的ゼロ初期状態
                elif cur is not buf:
                    if not isinstance(cur, Tensor) or (tuple(cur.shape), cur.dtype) != shapes[key]:
                        raise ValueError(f"{key}: state shape/dtype mismatch")
                    buf.copy_(check_handle(cur, key, self.device))
            bufs.gen[0] += 1
        write = 1 - read
        src_ctx, src_s, dst_ctx, dst_s = bufs.ctx[read], bufs.recur[read], bufs.ctx[write], bufs.recur[write]

        def body(a: Tensor) -> Tensor:
            a = self._finite(a, "gdn input")
            self._finite(src_ctx, ctx_key)
            self._finite(src_s, s_key)
            out, new_ctx, new_s = gdn_fla.gdn_core(self, kernels, a, weights, src_ctx, src_s, layer, cfg)
            dst_ctx.copy_(new_ctx)
            dst_s.copy_(new_s)
            return out

        kernels.check()  # binding の検査（graph の再生では FLA の Python 側を通らないため、ここで毎回）
        result: Tensor = graphs.run(("gdn", layer, read), body, (x,))
        bufs.gen[write] += 1
        st.conversation_writes += 1
        st.data[ctx_key] = dst_ctx
        st.data[s_key] = dst_s
        bufs.holder = weakref.ref(st)
        return result

    def _light_guards(self, st: RefState) -> tuple[tuple[Any, int, int], ...]:
        """E-H12c: 軽い checkpoint が指す GDN の面と、その時点の書込みの回数（restore_light で上書きされていないことを確かめる）。

        E-H14 P1: QSA の常駐 buffer の view も印にする（`QSALight`、長さ・書込みの通し番号）。
        """
        guards: list[tuple[Any, int, int]] = []
        for layer, bufs in self._gdn_bufs.items():
            for side in (0, 1):
                if st.data.get(f"gdn.{layer}.ctx") is bufs.ctx[side] or st.data.get(f"gdn.{layer}.S") is bufs.recur[side]:
                    guards.append((bufs, side, bufs.gen[side]))
        if self._qsa is not None:
            guards.extend(self._qsa.light_guards(st))
        return tuple(guards)

    def _light_stale(self, guards: tuple[tuple[Any, int, int], ...]) -> bool:
        """軽い checkpoint の指す面が、その後に書かれたか（書かれていれば戻せない）。QSA は開いた group の ring・長さ未満の書き直し。"""
        return any(bufs.stale() if isinstance(bufs, QSALight) else bufs.gen[side] != gen for bufs, side, gen in guards)

    # --- E-H14 P1: QSA の常駐 buffer の経路（qsa_resident）。off なら今の経路（参照の式） -----------------------

    def qsa_project(self, x: TensorHandle, weights: Mapping[str, TensorHandle], layer: int,
                    positions: tuple[int, ...], cfg: Geometry) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Q/gate・K・V の射影と norm・RoPE（参照と同じ式）。qsa_resident は RoPE の位置を device の tensor にする（同期なし）。"""
        if self._qsa is not None:
            return self._qsa.qsa_project(x, weights, layer, positions, cfg)
        return super().qsa_project(x, weights, layer, positions, cfg)

    def kv_append(self, state: StateHandle, layer: int, k: TensorHandle, v: TensorHandle, *, k_scale: float) -> None:
        """KV の追記（参照と同じ code）。qsa_resident は常駐 buffer の行へ書く（torch.cat をしない）。"""
        if self._qsa is not None:
            self._qsa.kv_append(state, layer, k, v, k_scale=k_scale)
            return
        super().kv_append(state, layer, k, v, k_scale=k_scale)

    def qsa_index(self, x: TensorHandle, weights: Mapping[str, TensorHandle], state: StateHandle, layer: int,
                  positions: tuple[int, ...], cfg: Geometry) -> Tensor:
        """決定的 indexer（参照と同じ式）。qsa_resident は圧縮 key を常駐 buffer に置き、選択 ID を device で組む（host へ読まない）。"""
        if self._qsa is not None:
            return self._qsa.qsa_index(x, weights, state, layer, positions, cfg)
        return super().qsa_index(x, weights, state, layer, positions, cfg)

    def kv_gather(self, state: StateHandle, layer: int, ids: tuple[int, ...]) -> tuple[Tensor, Tensor]:
        """選択 token の KV を BF16 に戻す（参照と同じ式）。qsa_resident は常駐 buffer から引く。"""
        if self._qsa is not None:
            return self._qsa.kv_gather(state, layer, ids)
        return super().kv_gather(state, layer, ids)

    def kv_truncate(self, state: StateHandle, layer: int, length: int) -> None:
        """KV の有効長を縮める。qsa_resident は view の長さを縮める（書き直しは軽い checkpoint を古くする）。"""
        if self._qsa is not None:
            self._qsa.kv_truncate(state, layer, length)
            return
        super().kv_truncate(state, layer, length)

    def qsa_truncate(self, state: StateHandle, layer: int, length: int) -> None:
        """QSA の KV と indexer の長さを縮める（E-H21）。常駐 QSA だけ（参照の経路は BLOCK）。"""
        if self._qsa is None:
            super().qsa_truncate(state, layer, length)
            return
        self._qsa.spec_truncate(state, layer, length)

    def snapshot_conversation(self, state: StateHandle, position: int) -> Any:
        """両QSA経路のboundary。graphのGDNも独立smallへ保存し、fullへはfallbackしない。"""
        from vtrino_engine.backends.reference import conversation as ref
        from vtrino_engine.backends.torch_device import conversation as resident

        st = check_state(state)
        return ref.capture(st, position, self.device) if self._qsa is None else resident.capture(st, position, self._qsa)

    def validate_conversation(self, state: StateHandle, mark: object, position: int) -> None:
        """residentの通知と共通schemaを、LRU変更前に検査する。"""
        from vtrino_engine.backends.reference import conversation as ref
        from vtrino_engine.backends.torch_device import conversation as resident

        st = check_state(state)
        if self._qsa is None:
            ref.validate(st, mark, position, self.device)
        else:
            resident.validate(st, mark, position, self._qsa)

    def restore_conversation(self, state: StateHandle, mark: Any, position: int) -> None:
        """長さとsmallだけを戻す。GDNは独立値から既存の面0ロード経路へ渡す。"""
        from vtrino_engine.backends.reference import conversation as ref
        from vtrino_engine.backends.torch_device import conversation as resident

        st = check_state(state)
        if self._qsa is None:
            ref.restore(st, mark, position, self.device)
        else:
            resident.restore(st, mark, position, self._qsa)

    def conversation_revision(self, state: StateHandle, position: int) -> tuple[object, ...]:
        """terminalはliveのowner/長さ/書込み世代だけ。保存payloadを作らない。"""
        from vtrino_engine.backends.reference import conversation as ref
        from vtrino_engine.backends.torch_device import conversation as resident

        st = check_state(state)
        if self._qsa is None:
            ref.layout(st, position, self.device)
            version: tuple[object, ...] = (st.conversation_epoch, st.conversation_writes, st.owner, st.cfg, st.identity)
        else:
            version = resident.revision(st, position, self._qsa)
        graphs = tuple((layer, tuple(b.gen)) for layer, b in self._gdn_bufs.items()
                       if b.holder is not None and b.holder() is st)
        return (*version, graphs)

    def discard_conversation(self, state: StateHandle, *, release: bool = True) -> None:
        """旧holderを明示解放し、別stateへの切替えで全KV/小状態の退避を起こさない。"""
        st = check_state(state)
        st.retire_conversation()
        if self._qsa is not None:
            self._qsa.discard(st, release=release)
        if release:
            for bufs in self._gdn_bufs.values():
                if bufs.holder is not None and bufs.holder() is st:
                    bufs.holder = None
                    bufs.gen[0] += 1
                    bufs.gen[1] += 1
            st.data.clear()

    def snapshot(self, state: StateHandle) -> RefState:
        """full の snapshot。qsa_resident は常駐 buffer の生きている行だけを参照の形で写す（容量の全体を deepcopy しない）。"""
        if self._qsa is not None:
            return self._qsa.snapshot(check_state(state))
        return super().snapshot(state)

    def state_bytes(self, state: StateHandle) -> int:
        """保持している tensor payload の byte 数。qsa_resident の view は生きている行（length 比例）を数える。"""
        if self._qsa is not None:
            return self._qsa.state_bytes(check_state(state))
        return super().state_bytes(state)

    def _shared_expert_eager(self, x: TensorHandle, weights: Mapping[str, TensorHandle], prefix: str) -> Tensor:
        """shared expert の本体。CUDA は E-H35c の融合 FP8 `gate_up+SiLU`・`silu_mul`・`mul_sigmoid` を使う（式は参照と同じ）。"""
        if self.device.type != "cuda":
            return super().shared_expert(x, weights, prefix)
        from vtrino_engine.backends.torch_device.fused_routed_int8 import (
            fp8_gate_up_silu_cuda,
            mul_sigmoid_bf16_cuda,
            nvfp4_gate_up_silu_cuda,
            silu_mul_bf16_cuda,
        )

        a = self._finite(x, "shared input")
        g_name = prefix + "shared_expert.gate_proj.weight"
        u_name = prefix + "shared_expert.up_proj.weight"
        mixed: Tensor | None = None
        if self.hooks.resolve("linear_fp8_marlin") != "registered":
            gp, up_p = self._fp8.get(g_name), self._fp8.get(u_name)
            if gp is not None and up_p is not None and a.dtype == BF and a.ndim == 2 and a.shape[1] == gp.codes.shape[1]:
                mixed = fp8_gate_up_silu_cuda(a, gp.codes, gp.scale, up_p.codes, up_p.scale)
            elif a.dtype == BF and a.ndim == 2 and int(a.shape[0]) <= 8:
                gn, un = self._nvfp4.get(g_name), self._nvfp4.get(u_name)
                if gn is not None and un is not None and a.shape[1] == gn[0].shape[1] * 2:
                    mixed = nvfp4_gate_up_silu_cuda(a, gn[0], gn[1], gn[2], un[0], un[1], un[2])
        if mixed is None:
            gate = self.linear(a, weights, g_name)
            up = self.linear(a, weights, u_name)
            mixed = silu_mul_bf16_cuda(gate, up)
            if mixed is None:
                mixed = bf(bf(torch.nn.functional.silu(gate.float())).float() * up.float())
        down = self.linear(mixed, weights, prefix + "shared_expert.down_proj.weight")
        scalar_gate = self.linear(a, weights, prefix + "shared_expert_gate.weight").float()
        out = mul_sigmoid_bf16_cuda(down, scalar_gate)
        if out is None:
            return bf(down.float() * torch.sigmoid(scalar_gate))
        return out

    def shared_expert(self, x: TensorHandle, weights: Mapping[str, TensorHandle], prefix: str) -> Tensor:
        """shared expert（参照と同じ式）。cuda_graphs（E-H9）は呼出し点（prefix）ごとの graph で再生する。"""
        if self._graphs is not None and isinstance(x, Tensor):
            out: Tensor = self._graphs.run(("shared", prefix), lambda a: self._shared_expert_eager(a, weights, prefix),
                                           (x,))
            return out
        return self._shared_expert_eager(x, weights, prefix)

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
        if self._qsa is not None:
            info = self._qsa.issued(selection, layer, positions)
            if info is not None:  # E-H14 P1: backend が出した選択（count は host の値、ID は device のまま）
                return self._qsa.qsa_attention(q, gate, selection, state, layer, positions, cfg, info)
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

    def _prepare_nvfp4_weights(self, placed: Mapping[str, Tensor]) -> dict[str, tuple[Tensor, Tensor, Tensor]]:
        """Validate non-routed NVFP4 dense weight triplets once at load time (zero runtime finite-check overhead)."""
        prepared: dict[str, tuple[Tensor, Tensor, Tensor]] = {}
        for name, w in placed.items():
            if w.dtype != torch.uint8 or w.ndim != 2:
                continue
            s_name, g_name = name + ".scale", name + ".global"
            if s_name not in placed or g_name not in placed:
                continue
            scale = placed[s_name]
            glob = placed[g_name]
            o_dim, k_half = int(w.shape[0]), int(w.shape[1])
            k_dim = k_half * 2
            if scale.dtype != torch.uint8 or k_dim % 16 != 0 or tuple(scale.shape) != (o_dim, k_dim // 16):
                raise BlockError(f"BLOCK invalid NVFP4 dense block scale shape/dtype: {s_name}")
            if glob.dtype != torch.float32 or glob.numel() != 1:
                raise BlockError(f"BLOCK invalid NVFP4 dense global scale shape/dtype: {g_name}")
            if bool(((scale & 0x7F) == 0x7F).any().item()) or bool((scale & 0x80).any().item()):
                raise BlockError(f"BLOCK NVFP4 dense block scale contains NaN or sign bit: {s_name}")
            g_val = float(glob.reshape(()).item())
            if not (math.isfinite(g_val) and g_val > 0.0):
                raise BlockError(f"BLOCK NVFP4 dense global scale must be finite and positive: {g_name}")
            prepared[name] = (
                w.contiguous(),
                scale.contiguous(),
                glob.reshape(1).to(device=self.device, dtype=torch.float32).contiguous(),
            )
        return prepared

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
                if value.numel() * value.element_size() >= _GATHER_SMALL_TABLE_BYTES:
                    _advise_random(value)  # 検査（全体の走査）の後で先読みを切る。以後は行の乱数読みだけ
            else:
                placed[name] = value if value.device == self.device else value.to(self.device)
        if self.device.type == "cuda":
            # 読込み時の BF16 厳密性・NaN の検査を 1 回だけ行い、検査済みの FP8 / NVFP4 重みを保持する（以後は検査しない）。
            self._fp8 = prepare_fp8_weights(placed, device=self.device)
            self._nvfp4 = self._prepare_nvfp4_weights(placed)
        if self._qsa is not None:
            # E-H14 P1: indexer の射影の行列（FP32、層あたり 640×2,560×4 B = 6.55 MB）を配置時に 1 回だけ作る（親の決定: FP32 で常駐）
            for name in placed:
                if name.endswith(".self_attn.indexer.index_qk_proj.weight"):
                    self._qsa.matrix(placed, name)
        return placed, kept

    def _ple_core_impl(self, h: Tensor, table_rows: Tensor, ctx: Tensor, weights: Mapping[str, TensorHandle], layer: int,
                       cfg: Geometry, *, capture_all: bool) -> tuple[Tensor, list[Tensor]]:
        """E-H39a: PLE の共通実装。CUDA では `self.linear`（FP8 W8A16 / BF16 TC）を使い FP32 157MB 常駐と逐次 GEMV を排除する。"""
        p = f"layers.{layer}.ple."
        n = len(h)
        table_global = self._finite(weights[p + "table.global"], "ple global").float()
        emb = (self._table_decode(table_rows) * table_global).reshape(n, -1)
        if emb.shape[1] != cfg.ple_dim:
            raise ValueError("PLE embedding width does not match ple_dim")
        emb_b = bf(emb)
        if self.device.type == "cuda":
            key_lin = self.linear(emb_b, weights, p + "key_proj")
            value = self.linear(emb_b, weights, p + "value_proj")
        else:
            kw, vw = self._dense(weights, p + "key_proj"), self._dense(weights, p + "value_proj")
            key_lin = bf(matmul_rows(emb_b.float(), kw))
            value = bf(matmul_rows(emb_b.float(), vw))
        key = group_rms(key_lin, self._finite(weights[p + "norm_key"], "norm_key"), cfg.hidden, cfg.eps)
        query = group_rms(h, self._finite(weights[p + "norm_query"], "norm_query"), cfg.hidden, cfg.eps)
        key3 = key.float().reshape(n, cfg.streams, cfg.hidden)
        query3 = query.float().reshape(n, cfg.streams, cfg.hidden)
        gate_raw = bf((key3 * query3).sum(dim=-1) / math.sqrt(cfg.hidden))
        del key, query, key3, query3
        gate = bf(torch.sqrt(gate_raw.float().abs().clamp(min=1e-6)) * torch.sign(gate_raw.float()))
        sg = bf(torch.sigmoid(gate.float()))
        gated = bf(sg.float()[:, :, None] * value.float()[:, None, :]).reshape(n, cfg.streams * cfg.hidden)
        del gate_raw, gate, sg, value
        normed = group_rms(gated, self._finite(weights[p + "norm_conv"], "norm_conv"), cfg.hidden, cfg.eps)
        span = (cfg.ple_conv - 1) * cfg.ngram_size
        padded_bf = torch.cat((ctx, normed), dim=0)
        del normed
        padded = padded_bf.float()
        conv_w = self._finite(weights[p + "conv1d.weight"], "conv1d").float()
        raw = torch.zeros(n, cfg.streams * cfg.hidden, dtype=torch.float32, device=self.device)
        for j in range(cfg.ple_conv):
            raw.addcmul_(padded[j * cfg.ngram_size:j * cfg.ngram_size + n], conv_w[:, j])
        del padded
        conv = bf(raw)
        del raw
        out = bf(gated.float() + torch.nn.functional.silu(conv.float()))
        del gated, conv
        h_out = bf(h.float() + out.float())
        if capture_all:
            return h_out, [padded_bf[j + 1:j + 1 + span] for j in range(n)]
        return h_out, [padded_bf[-span:]]

    def ple_core(self, h: Tensor, table_rows: Tensor, ctx: Tensor, weights: Mapping[str, TensorHandle], layer: int,
                 cfg: Geometry) -> tuple[Tensor, Tensor]:
        """E-H39a: CUDA では FP8 W8A16 / BF16 TC の `self.linear` で PLE を計算し FP32 重み 157MB 展開を回避する。"""
        if self.device.type != "cuda":
            return super().ple_core(h, table_rows, ctx, weights, layer, cfg)
        out, ctxs = self._ple_core_impl(h, table_rows, ctx, weights, layer, cfg, capture_all=False)
        return out, ctxs[0]

    def ple_core_capture(self, h: Tensor, table_rows: Tensor, ctx: Tensor, weights: Mapping[str, TensorHandle], layer: int,
                         cfg: Geometry) -> tuple[Tensor, list[Tensor]]:
        """E-H39a: 検証 block 全 n token の PLE を 1 回の batched linear で計算し、各 token 後の conv 文脈を返す。"""
        return self._ple_core_impl(h, table_rows, ctx, weights, layer, cfg, capture_all=True)

    def install_state(self, state: StateHandle, values: Mapping[str, object]) -> None:
        """E-H39a: Zero-copy GDN capture バッファ由来の Tensor は clone を省き（113MB/step DtoD 削減）、次 verify 入口で保護する。"""
        if not self._gdn_cap_storages:
            super().install_state(state, values)
            return
        st = check_state(state)
        if st.frozen:
            raise ValueError("cannot install into a frozen state")
        st.conversation_writes += 1
        ptrs = self._gdn_cap_storages
        for key, value in values.items():
            if value is None:
                st.data.pop(key, None)
            elif isinstance(value, Tensor):
                st.data[key] = value.detach() if int(value.untyped_storage().data_ptr()) in ptrs else value.detach().clone()
            else:
                st.data[key] = list(value) if isinstance(value, list) else value

    def _refresh_slot_globals(self) -> Tensor:
        """E-H39a: GPU 段 buffer の global（FP32[S, 3]）を graph の外で 1 回だけ抽出し、固定アドレスのバッファへキャッシュする。"""
        from vtrino_engine.backends.torch_device.device_plan import slot_globals

        assert self._transfers is not None
        mirror = self._transfers
        ver = (mirror.issued, mirror.promoted, mirror.demoted)
        if self._slot_globals_buf is None or self._slot_globals_ver != ver:
            layout = self._fused_layout()
            fresh = slot_globals(mirror.buffer, (layout.gate.glob, layout.up.glob, layout.down.glob))
            if (self._slot_globals_buf is None or self._slot_globals_buf.shape != fresh.shape
                    or self._slot_globals_buf.device != fresh.device):
                self._slot_globals_buf = fresh.contiguous()
            else:
                self._slot_globals_buf.copy_(fresh)
            self._slot_globals_ver = ver
        return self._slot_globals_buf

    def _gdn_cap_buffer(self, layer: int, n: int, channels: int, w: int, vh: int, kd: int, vd: int) -> tuple[Tensor, Tensor]:
        """E-H39a: verify_whole 用の固定アドレス GDN capture 出力バッファ（層ごと 1 組）を取得・必要時のみ拡張する。"""
        buf = self._gdn_cap_bufs.get(layer)
        if buf is None or int(buf[0].shape[0]) < n or tuple(buf[0].shape[1:]) != (channels, w - 1) or tuple(buf[1].shape[1:]) != (vh, kd, vd):
            cap = max(n, 4)
            ctx_buf = torch.empty((cap, channels, w - 1), dtype=BF, device=self.device)
            s_buf = torch.empty((cap, vh, kd, vd), dtype=torch.float32, device=self.device)
            self._gdn_cap_bufs[layer] = (ctx_buf, s_buf)
            self._gdn_cap_storages.add(int(ctx_buf.untyped_storage().data_ptr()))
            self._gdn_cap_storages.add(int(s_buf.untyped_storage().data_ptr()))
            for k in [key for key in self._gdn_cap_rows if key[0] == layer]:
                del self._gdn_cap_rows[k]
            self._gdn_cap_ver += 1
            buf = (ctx_buf, s_buf)
        return buf[0][:n], buf[1][:n]

    def _gdn_cap_row_views(self, layer: int, n: int, ctx_buf: Tensor, s_buf: Tensor) -> list[dict[str, object]]:
        """E-H39a: GDN zero-copy 出力の行ごとの dict ビューを `(layer, n)` 単位でキャッシュして毎ステップ再確保を省く。"""
        key = (layer, n)
        rows = self._gdn_cap_rows.get(key)
        if rows is None:
            ctx_key, s_key = f"gdn.{layer}.ctx", f"gdn.{layer}.S"
            rows = [{ctx_key: ctx_buf[j], s_key: s_buf[j]} for j in range(n)]
            self._gdn_cap_rows[key] = rows
        return rows

    def _dense(self, weights: Mapping[str, TensorHandle], name: str) -> Tensor:
        """E-H19: CUDA は `dense_matrix`（FP8 の行列全体の復元・BF16 厳密性の検査・有限検査、毎回 host と同期）を重みごとに
        1 回だけ行い、結果を持つ（PLE の key・value の射影が毎 forward で呼んでいた）。値は同じ。CPU は従来どおり毎回。"""
        if self.device.type != "cuda":
            return super()._dense(weights, name)
        w = weights[name]
        cached = self._dense_cache.get(name)
        if cached is not None and cached[0] is w:
            return cached[1]
        value = super()._dense(weights, name)
        self._dense_cache[name] = (w, value)
        return value

    def _table_decode(self, rows: Tensor) -> Tensor:
        """E-H19: 配置時に検査済みの表（host 常駐、NaN の code は読込み時に拒否済み）の行は検査なしで復元する（同期しない）。"""
        if self.device.type != "cuda":
            return super()._table_decode(rows)
        return e4m3_decode_unchecked(rows)

    def _state(self, st: Any, key: str, shape: tuple[int, ...], dtype: torch.dtype) -> Tensor:
        """E-H19: CUDA は state の有限検査を forward 末の 1 回（FiniteGuard）へ回す（毎回 host と同期しない）。形の検査は同じ。"""
        if self.device.type != "cuda":
            return super()._state(st, key, shape, dtype)
        value = st.data.get(key)
        if value is None:
            return torch.zeros(shape, dtype=dtype, device=self.device)
        if not isinstance(value, Tensor):
            raise TypeError(f"{key}: state must be a tensor")
        if tuple(value.shape) != shape or value.dtype != dtype:
            raise ValueError(f"{key}: state shape/dtype mismatch")
        return self._finite(check_handle(value, key, self.device), key)

    def embedding(self, tokens: tuple[int, ...], weight: TensorHandle) -> Tensor:
        """CUDA で配置時に有限検査済みの CPU embedding 表は余分な `.clone()` を省く（`host_rows` が独立 GPU テンソルを返す）。"""
        if (self.device.type == "cuda" and isinstance(weight, Tensor) and weight.device.type == "cpu"
                and self._host_checked.get(id(weight)) is weight):
            if weight.dtype != BF or weight.ndim != 2 or not tokens or any(type(t) is not int or not 0 <= t < weight.shape[0] for t in tokens):
                raise ValueError("invalid embedding token/dtype/shape")
            return self.host_rows(weight, torch.tensor(tokens, dtype=torch.int64), "embedding")
        return super().embedding(tokens, weight)

    def host_rows(self, table: TensorHandle, ids: Tensor, name: str) -> Tensor:
        """host 常駐の表なら CPU で行を引いてから device へ送る（値は同じ）。device にある表は参照と同じ。

        配置時に検査済みの表（`place_weights` の host 常駐）は不変かつ全要素有限検証済みのため、
        引いた行の再走査を省く。配置を通らない表は従来どおり lookup のたびに表全体を検査する。
        """
        if isinstance(table, Tensor) and table.device.type == "cpu":
            if self._host_checked.get(id(table)) is table:
                host_ids = ids if ids.device.type == "cpu" else ids.to("cpu")
                prefetched = self._take_ple_prefetch(table, host_ids) if name == "ple table" and self._ple_prefetch else None
                split_small = not bool(getattr(self._handshake, "direct_uva", False))
                rows = prefetched if prefetched is not None else _gather_rows(table, host_ids, split_small=split_small)
            elif self.device.type != "cpu":
                rows = check_tensor(table, name, torch.device("cpu"))[ids.to("cpu")]
            else:
                return check_tensor(table, name, self.device)[ids.to(self.device)]
            if self.device.type == "cpu":
                return rows
            # ids が CPU なら同期は起きない（呼出側が CPU の ID を渡す）。引いた行は pinned へ写して非同期に送る（値は同じ）。
            # E-H21: 呼出しごとに caching host allocator の pinned を使う（copy の完了まで block を再利用しない）。以前は 1 つの常駐
            # buffer を使い回し、host の書込み（CPU で即時）が前の非同期の転送より先に走ると前の行を上書きした。層ごとの同期が
            # あった間は表に出ず、--ram-handshake-loads（同期なし）で生成が非決定的になった（3060、2026-12-07）
            # E-H41c: 小さい lookup（embed / PLE 8 層 = 計 9 回/block、≤512KB）は再利用 event 保護付き 32-slot pinned リングで
            # cudaHostAlloc/Free・Event 再生成・verify_whole 入口での同期ストールを完全排除する
            nbytes = int(rows.numel()) * int(rows.element_size())
            if self.device.type == "cuda" and 0 < nbytes <= 524_288:
                hring: tuple[list[Tensor], list[Any], list[bool], int] | None = getattr(self, "_host_rows_ring", None)
                if hring is None:
                    hring = (
                        [torch.empty((524_288,), dtype=torch.uint8, pin_memory=True) for _ in range(32)],
                        [torch.cuda.Event() for _ in range(32)],  # type: ignore[no-untyped-call]
                        [False] * 32,
                        0,
                    )
                    self._host_rows_ring = hring
                bufs, evs, armed, idx_r = hring
                if armed[idx_r] and not evs[idx_r].query():
                    evs[idx_r].synchronize()
                pin_t = bufs[idx_r][:nbytes].view(rows.dtype).view(rows.shape)
                pin_t.copy_(rows)
                out_dev = pin_t.to(self.device, non_blocking=True)
                evs[idx_r].record(torch.cuda.current_stream(self.device))
                armed[idx_r] = True
                self._host_rows_ring = (bufs, evs, armed, (idx_r + 1) & 31)
                return out_dev
            return rows.pin_memory().to(self.device, non_blocking=True)
        return super().host_rows(table, ids, name)

    def warm_ple_rows(self, tokens: tuple[int, ...], weights: Mapping[str, TensorHandle], state: StateHandle, layer: int,
                      cfg: Geometry) -> int:
        """E-H22c: 検証 block の全 token の N-gram の行を、PLE の前に 1 回の並行読みで page cache へ載せる（値・state は変えない）。

        検証 block の PLE は token ごとに呼ばれ、token ごとの約 16 行を SSD の memmap から引く（3060 で 1 token 約 3ms × 4、forward の
        先頭で GPU が待つ区間）。block の token は forward の始まりに全部分かっているので、全 token の行 ID を履歴の写しで先に求め、
        thread でまとめて引く（結果は捨てる。後の token ごとの lookup は cache に当たる）。Strata は草案の token ごとに同じ行の先読みを
        出す（`src/core/mtp.cpp` の `prefetch_ple`）。戻りは先に引いた行の数（host 常駐の大きい表でなければ 0）。
        """
        table = weights.get(f"layers.{layer}.ple.table")
        if (not self.ple_warm or not isinstance(table, Tensor) or table.device.type != "cpu" or self._host_checked.get(id(table)) is not table
                or table.numel() * table.element_size() < _GATHER_SMALL_TABLE_BYTES or len(tokens) < 2):
            return 0
        st = check_state(state)
        history = list(cast(list[int], st.data.get(f"ngram.{layer}.history", [cfg.eos] * (cfg.ngram_size - 1))))
        rows, _ = ngram_row_ids(cfg, tokens, history)  # 履歴は写し（state は書かない）
        ids = torch.tensor(rows, dtype=torch.int64).reshape(-1)
        _gather_rows(table, ids)
        return int(ids.numel())

    def _take_ple_prefetch(self, table: Tensor, host_ids: Tensor) -> Tensor | None:
        """B4: 草案時に先読みした PLE 行が一致すれば、その Future を待って再利用する（失敗時は None で通常経路へ）。"""
        if host_ids.numel() > 256:
            return None
        key = (id(table), tuple(int(v) for v in host_ids.reshape(-1).tolist()))
        entry = self._ple_prefetch.pop(key, None)
        if entry is None:
            return None
        fut, start, end = entry
        try:
            gathered = cast(Tensor, fut.result())
        except Exception:  # noqa: BLE001  先読みの失敗は通常経路の gather・検査へ任せる
            return None
        self.ple_prefetch_hits += 1
        return gathered[start:end] if (start != 0 or end != int(gathered.shape[0])) else gathered

    def prefetch_ple_rows(self, tokens: tuple[int, ...], weights: Mapping[str, TensorHandle], state: StateHandle,
                          cfg: Geometry) -> int:
        """B4: 草案の生成中・直後に、次の検証 block の PLE N-gram 行を背景 thread で先に集めて控える（値・state は不変）。

        1 回の `_gather_rows` の結果（Future）を、block 全体（`verify_whole` 用）と token ごとの slice（`_rowwise` 用）の両方の
        key で引けるように登録する。次の `host_rows(..., "ple table")` がそのまま再利用するため、二重の gather と GPU の待ちを省く。
        """
        if not self.ple_warm or not tokens:
            return 0
        st = check_state(state)
        submitted = 0
        # 古い round の未消費 entry が溜まらないよう、新しい block の先読み前に整理する
        if len(self._ple_prefetch) > 16:
            self._ple_prefetch.clear()
        pool = _ple_prefetch_pool()
        for layer in cfg.ple_layers:
            table = weights.get(f"layers.{layer}.ple.table")
            if (not isinstance(table, Tensor) or table.device.type != "cpu"
                    or self._host_checked.get(id(table)) is not table):
                continue
            history = list(cast(list[int], st.data.get(f"ngram.{layer}.history", [cfg.eos] * (cfg.ngram_size - 1))))
            per_tok: list[tuple[int, ...]] = []
            all_ids_list: list[int] = []
            for t in tokens:
                rows_t, history = ngram_row_ids(cfg, (t,), history)
                flat_t = tuple(int(v) for row in rows_t for v in row)
                per_tok.append(flat_t)
                all_ids_list.extend(flat_t)
            all_key = (id(table), tuple(all_ids_list))
            if all_key in self._ple_prefetch:
                continue
            ids_t = torch.tensor(all_ids_list, dtype=torch.int64)
            fut = pool.submit(_gather_rows, table, ids_t)
            total = len(all_ids_list)
            self._ple_prefetch[all_key] = (fut, 0, total)
            if len(tokens) > 1:
                cursor = 0
                for flat_t in per_tok:
                    step = len(flat_t)
                    sub_key = (id(table), flat_t)
                    self._ple_prefetch.setdefault(sub_key, (fut, cursor, cursor + step))
                    cursor += step
            self.ple_prefetch_submitted += 1
            submitted += total
        return submitted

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
        self._segment = None
        if not self.device_slots:
            return
        if not isinstance(resident, SourceDynamicResident):
            raise BlockError("BLOCK device slots are attached to the dynamic cache only (a fixed pool is comparison-only)")
        if self.gpu_slots is not None:
            # 2 段 cache（E-H10）: device の row は GPU 段の容量だけ。段は GpuSegment（turn の始まりに選ぶ）。
            # `--gpu-standin` 有効かつ 48×10=480 枠以上ある構成（8 GB/12 GB/16 GB）では、全層に最低 10 GPU 枠を
            # 保証しないと偏った層で `s_gpu_cnt < 10` となり stand-in が無効化されるため min_per_layer=10 を使う。
            standin_active = self.gpu_standin_rank > 0 or self.gpu_standin_layers is not None
            seg_policy = self._segment_policy
            if not self._explicit_segment_policy and standin_active and self.gpu_slots >= resident.layers * 10:
                seg_policy = TopUtilityPolicy(min_per_layer=10)
            segment = GpuSegment(layers=resident.layers, experts=resident.experts, capacity=self.gpu_slots, policy=seg_policy)
            stage = (self._stage_factory(resident) if self._stage_factory is not None
                     else open_device_slots(self.device, resident, rows=self.gpu_slots))
            self._transfers = DeviceSlotMirror(resident, stage, segment=segment, release_host=True)
            self._segment = segment
            return
        stage = (self._stage_factory(resident) if self._stage_factory is not None
                 else open_device_slots(self.device, resident))
        self._transfers = DeviceSlotMirror(resident, stage)

    def gpu_segment(self) -> GpuSegment | None:
        """2 段 cache の GPU 段（無い構成は None）。"""
        return self._segment

    def begin_gpu_turn(self, utility: Any) -> dict[str, int] | None:
        """turn の始まり（decode pool を決めた時、D1 の有用度）に GPU 段を選び、常駐の expert の段を入れ替える（E-H10）。

        GPU 段の選び方は `GpuSegment`（既定は D1 上位、turn の途中は入れ替えない＝同じ turn の再選択は BLOCK）。
        入替えは `DeviceSlotMirror.retier`（外れたものは host へ読み戻し、入ったものは発行）。動的 cache の状態は変えない。
        2 段 cache でない構成は何もしない（None）。
        """
        if self._segment is None or self._transfers is None:
            return None
        if self.route_trace is not None:
            self.route_trace.append(("turn", np.asarray(utility, dtype=np.float32).copy()))
        self._segment.begin_turn(np.asarray(utility, dtype=np.float64))
        moved = self._transfers.retier(uva=self._retier_uva())
        self.tier_moves["turns"] += 1
        self.tier_moves["promoted"] += moved["promoted"]
        self.tier_moves["demoted"] += moved["demoted"]
        # Decode で pcie_share を使わない場合は Prefill 用の 48 slot staging（約 127 MiB）と作業領域を解放して VRAM 余裕を広げる
        if self.device.type == "cuda":
            from vtrino_engine.backends.torch_device.fused_routed_int8 import release_prefill_scratch

            release_prefill_scratch()
            if self.pcie_share == 0.0 and not self.hs_gpu_loads and self._stage is not None:
                self._stage = None
                self._guards = []
        return moved

    def _tier_buffers(self) -> None:
        """E-H20/E-H24: 使用回数・最後に使った block の番号・今の番号の device の buffer（graph の外で 1 回確保。address 固定）。"""
        assert self._segment is not None
        layers, experts = self._segment.shape
        if self._tier_score is None:
            self._tier_score = torch.zeros(layers * experts, dtype=torch.float32, device=self.device)
        if self._tier_last is None:
            self._tier_last = torch.full((layers * experts,), -1, dtype=torch.int64, device=self.device)
        if self._tier_now is None:
            self._tier_now = torch.full((), self._tier_forwards, dtype=torch.int64, device=self.device)

    def _retier_uva(self) -> Any:
        """E-H24 A: GPU 段の入替えを UVA の copy kernel で非同期にする口（CUDA・worker の読込みの時。それ以外は None で従来の経路）。"""
        if (self.device.type != "cuda" or self._handshake is None or not self._handshake.loads_enabled
                or not self.tier_async_copy or (self.hs_gpu_loads and self.pcie_share == 0.0)):
            return None
        return self._uva_tables()

    def _tier_count(self, ids: Tensor, layer: int) -> None:
        """E-H20: 層の routing の ID を (層, expert) の使用回数へ足す（device の index_add。host と同期しない。graph の中でもよい）。"""
        assert self._segment is not None
        experts = self._segment.shape[1]
        self._tier_buffers()
        assert self._tier_score is not None and self._tier_last is not None and self._tier_now is not None
        keys = ids.reshape(-1).to(torch.int64) + layer * experts
        self._tier_score.index_add_(0, keys, torch.ones(keys.shape, dtype=torch.float32, device=self.device))
        if self.tier_policy == "lru":
            # E-H24: `index_fill_(..., Tensor)` は CUDA で `.item()` の host 同期になり graph capture で落ちるため `scatter_` で書く
            self._tier_last.scatter_(0, keys, self._tier_now.expand_as(keys))

    def tier_step(self) -> dict[str, int] | None:
        """E-H20: 検証 block を閉じた後（executor の commit_verify）に呼ぶ。tier_adaptive でなければ何もしない。

        回数を decay 倍し、window 回ごとに GPU 段の外で回数の多い key と中で少ない key を、多い方が厳密に大きい間だけ最大 swaps 個
        入れ替える（同点は key の昇順で決める。決定的）。入替えは `DeviceSlotMirror.retier`（常駐の expert だけが動く）。
        """
        if self.tier_adaptive is None or self._segment is None or self._transfers is None or self._tier_score is None:
            return None
        window, swaps, decay = self.tier_adaptive
        if self.tier_policy not in ("lfu", "lru"):
            raise BlockError(f"BLOCK tier_policy must be 'lfu' or 'lru' (got {self.tier_policy!r})")
        self._tier_forwards += 1
        if self._tier_now is not None:
            self._tier_now.fill_(self._tier_forwards)
        self._tier_score.mul_(float(decay))
        if self._tier_forwards % window or not self._segment.in_turn or self._transfers.resident.reserve_open():
            return None
        experts = self._segment.shape[1]
        score = self._tier_score.to("cpu").numpy()
        inside = np.array(sorted(layer * experts + e for layer, e in self._segment.gpu_keys), dtype=np.int64)
        mask = np.zeros(score.size, bool)
        mask[inside] = True
        add: set[tuple[int, int]] = set()
        remove: set[tuple[int, int]] = set()
        if self.tier_policy == "lru" and self._tier_last is not None:
            # 直前の block（番号 now）で使った外の key を回数の多い順に最大 swaps 個。外す方は now より前に最後に使った中の key を、
            # 古い順（同点は回数の少ない順・key の昇順。決定的）に同じ数だけ
            last = self._tier_last.to("cpu").numpy()
            now = self._tier_forwards - 1
            want = np.flatnonzero(~mask & (last == now))
            want = want[np.lexsort((want, -score[want]))][:swaps]
            if not want.size or not inside.size:
                return None
            old = inside[last[inside] < now]
            victims = old[np.lexsort((old, score[old], last[old]))][:want.size]
            for o_, i_ in zip(want, victims, strict=False):
                add.add((int(o_) // experts, int(o_) % experts))
                remove.add((int(i_) // experts, int(i_) % experts))
        else:
            outside = np.flatnonzero(~mask & (score > 0))
            if not outside.size or not inside.size:
                return None
            best_out = outside[np.lexsort((outside, -score[outside]))[:swaps]]
            worst_in = inside[np.lexsort((inside, score[inside]))[:swaps]]
            for o_, i_ in zip(best_out, worst_in, strict=False):
                if score[o_] <= score[i_]:
                    break
                add.add((int(o_) // experts, int(o_) % experts))
                remove.add((int(i_) // experts, int(i_) % experts))
        if not add:
            return None
        self._segment.adjust(frozenset(add), frozenset(remove))
        moved = self._transfers.retier(uva=self._retier_uva())
        self.tier_moves["adaptive_steps"] += 1
        self.tier_moves["adaptive_swaps"] += len(add)
        self.tier_moves["promoted"] += moved["promoted"]
        self.tier_moves["demoted"] += moved["demoted"]
        return moved

    def end_gpu_turn(self) -> None:
        """turn の終わり（次の turn の始まりの前）。次の begin_gpu_turn で選び直せるようにする。2 段 cache でなければ何もしない。"""
        if self._transfers is not None and self._transfers.has_pending:
            self._transfers.await_all(host=True)
        if self._segment is not None:
            self._segment.end_turn()

    def dynamic_transfers(self) -> DeviceSlotMirror | None:
        """動的 cache の device slot（発行の鏡）。device slot が無い（CPU・既定）なら None。"""
        return self._transfers

    def bind_device_routing(self, routing: Any) -> None:
        """E-H12: device routing（`DeviceDynamicRouting`）を結ぶ。CUDA の融合 routed は、token 数 ≤ 16 の呼出し（decode・検証
        block）の計画を device で作り（`device_plan`）、slot の表は routing の device の写しを使う。device_routing の指定が無ければ BLOCK。

        E-H12c: cuda_graphs の時は、層の routing（＋融合 routed の計画）を backend の graph の表（`OpGraphs`、token 数ごとの graph）で
        再生させる。計画は融合 routed の device slot 経路（CUDA）の時だけ同じ graph の中で作る（`_graph_plan`）。
        """
        if self.device_routing is None:
            raise BlockError("BLOCK bind_device_routing needs TorchDeviceBackend(device_routing=...)")
        self._dev_routing = routing
        attach = getattr(routing, "attach", None)
        if callable(attach):
            plan_fn = self._graph_plan if (self.fused_routed and self._transfers is not None) else None
            if self._segment is not None and plan_fn is not None:
                attach(graphs=self._graphs, plan_fn=plan_fn, tiers=True)  # E-H13 (2): 段の数を check の読出しに載せる
            else:
                attach(graphs=self._graphs, plan_fn=plan_fn)
        if self.ram_handshake and self._segment is not None and isinstance(self._resident, SourceDynamicResident):
            self.attach_handshake()  # E-H21: 最初の block の前に（block の途中で方式を替えない）
        if (self.gpu_standin_rank > 0 or self.gpu_standin_layers is not None) and self._transfers is not None and self._transfers.row_table is not None:
            set_standin = getattr(routing, "set_gpu_standin", None)
            if callable(set_standin):
                set_standin(rank=self.gpu_standin_rank, row_table=self._transfers.row_table, layers=self.gpu_standin_layers)

    def _graph_plan(self, ids: Tensor, weights: Tensor, slots: Tensor) -> tuple[Tensor, ...]:
        """E-H12c / E-H39a: 層の routing の graph の中で作る融合 routed の計画（`device_plan` の index・畳んだ重み）と、slot の buffer 全体の
        global（`slot_globals`）。戻りの順は `_device_routed_planned` が読む順（index の 6 個・重み・global）。

        E-H13 (2): 2 段 cache は slot の表を row の表で引き直し（`tier_rows`、buffer の行は GPU 段の row）、末尾に段の数
        （`tier_counts`、[n_ram, n_gpu]）を足す（`DeviceDynamicRouting` が check の読出しに載せて外す）。
        E-H39a: handshake (`defer_loads`) ＋ CUDA ＋ 2 段 cache では `device_plan_v2` 1 カーネルへ融合し、キャッシュ済み
        `_slot_globals_buf` とダミー `_dummy_tiers` を返して約 960 カーネル/step を削減する。"""
        from vtrino_engine.backends.torch_device.device_plan import device_plan, slot_globals, tier_counts, tier_rows

        assert self._transfers is not None
        table = self._transfers.row_table
        defer = self._dev_routing is not None and getattr(self._dev_routing, "defer_loads", None) is not None
        if defer and self.device.type == "cuda" and table is not None:
            from vtrino_engine.backends.torch_device.fused_routed_int8 import device_plan_cuda

            fast = device_plan_cuda(ids, weights.float(), slots, row_table=table, gpu_only=True)
            if fast is not None:
                blk_row, blk_tok, blk_pair, slot_index, pair_tok, pair_row, folded, _nb, _exps = fast
                globals_ = self._slot_globals_buf if self._slot_globals_buf is not None else self._refresh_slot_globals()
                if self._dummy_tiers is None or self._dummy_tiers.device != self.device:
                    self._dummy_tiers = torch.zeros(2, dtype=torch.int64, device=self.device)
                return (blk_row, blk_tok, blk_pair, slot_index, pair_tok, pair_row, folded, globals_, self._dummy_tiers)
        rows = slots if table is None else tier_rows(slots, table)
        plan = device_plan(ids, weights.float(), rows)
        layout = self._fused_layout()
        globals_ = slot_globals(self._transfers.buffer, (layout.gate.glob, layout.up.glob, layout.down.glob))
        i = plan.index
        if defer:
            # E-H21: handshake（読込みも worker）の構成は、RAM 段の block を graph の中で無効にした index を返す（`gpu_only`、
            # `_two_tier_handshake` の eager の計算と同じ式）。GPU 段の融合 kernel はこの index で RAM 段を飛ばす
            from vtrino_engine.backends.torch_device.device_plan import gpu_only

            i = gpu_only(plan, rows)
        out = (i.blk_row, i.blk_tok, i.blk_pair, i.slot_index, i.pair_tok, i.pair_row, plan.weights, globals_)
        return out if table is None else (*out, tier_counts(plan.experts, rows))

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
        from vtrino_engine.model.executor import IdentityMap

        # E-H19: executor の恒等写像（IdentityMap）は作った時に恒等なので、呼出しごとの 512 個の検査を省く
        if not isinstance(expert_map, IdentityMap) and any(expert_map.get(e) != e for e in experts):
            raise BlockError("BLOCK hybrid routed supports only the identity expert_map (no silent slot remapping)")
        return self.routed_moe_hybrid(x, route, layer=layer).output

    def routed_moe_hybrid(self, x: TensorHandle, route: Route, *, layer: int) -> RoutedResult:
        """token 数で経路を選び、routed MoE を計算する。経路は結果に記録する。

        CPU 経路は常駐 pool が必須（無ければ BLOCK）。device 経路は pool の bytes を CPU から読んで device へ送る。
        E-H12c: CUDA の device 経路（2 段 cache を除く）は、入力と重みの有限検査を forward 末の 1 回の flush（`FiniteGuard`）へ
        遅らせる（層ごとの host 同期 2 回を除く。他の CUDA の演算の有限検査と同じ扱い、非有限は forward 末で検査点名つきの BLOCK）。
        CPU 経路・2 段 cache（どちらも x を host へ読む）と CPU の backend は従来どおり即時に検査する。
        """
        if self._resident is None:
            raise BlockError("BLOCK attach_residency (resident pool) is required before hybrid routed")
        xt = check_handle(x, "routed input", self.device)
        ids = check_tensor(route.ids, "route ids", self.device)
        rw = check_handle(route.weights, "route weights", self.device)
        guard = self._guard
        # E-H13 (2): 2 段 cache の層で、層の routing の graph が計画を作った（全て GPU 段・読込みなし）なら device の計画で計算する
        defer = (self._handshake is not None and self._dev_routing is not None and self._dev_routing.defer_loads is not None
                 and int(xt.shape[0]) <= 8)
        two_planned = self._segment is not None and not defer and self._two_tier_graph_plan(int(xt.shape[0]), ids, layer)
        deferred = two_planned or (self._segment is None and select_route(int(xt.shape[0]), self.policy) == "device")
        if guard is not None and (deferred or self._segment is not None):
            # E-H20: 2 段 cache も有限検査を forward 末の 1 回へ（従来はここで 2 回の同期。非有限は forward 末に検査点名つきの BLOCK）
            guard.check(xt, "routed input")
            guard.check(rw, "route weights")
        else:
            check_tensor(xt, "routed input", self.device)
            check_tensor(rw, "route weights", self.device)
        if self._segment is not None:
            # 遅延中の非同期 H2D DMA があれば、非 verify 経路の読出し前に完了を待つ
            if self._transfers is not None and self._transfers.has_pending:
                self._transfers.await_all(host=False)
            # 2 段 cache（E-H10）: 段の割当は GpuSegment。hybrid の policy は使わない（GPU 段の bytes は host に無い）。
            staged = int(xt.shape[0]) > self.ram_tier_cpu_max_tokens
            two: RoutedKind = "two_tier_staged" if staged else "two_tier"
            self.route_counts[two] += 1
            rows_n = int(xt.shape[0])
            if self.tier_adaptive is not None and rows_n <= 8:
                self._tier_count(ids, layer)
            bucket = self.tier_by_rows["1" if rows_n == 1 else ("2-8" if rows_n <= 8 else "9+")]
            bucket["calls"] += 1
            bucket["positions"] += rows_n
            if two_planned:
                tiers = self._dev_routing.layer_tiers
                bucket["gpu"] += int(tiers[2])
                self.tier_counts["gpu"] += tiers[2]
                self.read_counts["device_slot_reads"] += tiers[2]  # host の計画の経路と同じ数え方（GPU 段の expert の行の読み）
                self.two_tier_plans["device"] += 1
                if self.route_trace is not None:  # E-H20: 観測だけ（記録する時だけ ID を host へ読む）
                    self.route_trace.append(("route", layer, ids.to("cpu").numpy().astype(np.int16).copy()))
                return RoutedResult(self._device_routed_planned(xt, ids, rw, layer=layer), two)
            if self._dev_routing is not None and self._dev_routing.block_open:
                self.two_tier_plans["host"] += 1
            if (self.ram_handshake and not staged and rows_n <= 8 and self._dev_routing is not None
                    and self.device.type == "cuda"):
                self.two_tier_plans["handshake"] = self.two_tier_plans.get("handshake", 0) + 1
                if self.route_trace is not None:  # E-H20: 観測だけ（記録する時だけ ID を host へ読む。handshake の経路も記録する）
                    self.route_trace.append(("route", layer, ids.to("cpu").numpy().astype(np.int16).copy()))
                return RoutedResult(self._two_tier_handshake(xt, ids, rw, layer=layer), two)
            before = (self.tier_counts["gpu"], self.tier_counts["ram"])
            out_two = self._two_tier_routed(xt, ids, rw, layer=layer, staged=staged)
            bucket["gpu"] += self.tier_counts["gpu"] - before[0]
            bucket["ram"] += self.tier_counts["ram"] - before[1]
            return RoutedResult(out_two, two)
        kind = select_route(int(xt.shape[0]), self.policy)
        self.route_counts[kind] += 1
        if kind == "cpu":
            self.read_counts["cpu_host_reads"] += len({int(e) for e in ids.reshape(-1).tolist()})
            moe = self._cpu_moe if self._cpu_moe is not None else NativeMoE.shared(threads=None)
            out = cpu_routed_moe(moe, xt.to("cpu"), Route(ids.to("cpu"), rw.to("cpu")), self._resident, layer=layer,
                                 hidden=int(xt.shape[1]), inter=self._inter())
            return RoutedResult(out.to(self.device), "cpu")
        return RoutedResult(self._device_routed(xt, ids, rw, layer=layer), "device")

    def _two_tier_graph_plan(self, n: int, ids: Tensor, layer: int) -> bool:
        """E-H13 (2): 2 段 cache の層を device の計画で計算できるか（融合あり・検証 block の中・token 数 ≤ PLAN_BM・層の routing の
        graph がこの ids の計画を返し、check の読出しで RAM 段も読込みも無かった層）。それ以外は E-H10 の host の計画。"""
        routing = self._dev_routing
        if not (self.fused_routed and routing is not None and routing.block_open and n <= PLAN_BM):
            return False
        if routing.planned_for(layer, ids) is None:
            return False
        tiers = getattr(routing, "layer_tiers", None)
        if tiers is None or tiers[0] != layer or tiers[1] != 0:
            raise BlockError(f"BLOCK two-tier device plan for layer {layer} has no tier count from the check read")
        return True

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
            if self._dev_routing is not None and self._dev_routing.block_open and int(x.shape[0]) <= PLAN_BM:
                # device の slot の表は検証 block の中だけ最新（prefill・再 forward は host の計画、E-H12b）
                return self._device_routed_planned(x, ids, rw, layer=layer)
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

    def _device_routed_planned(self, x: Tensor, ids: Tensor, rw: Tensor, *, layer: int) -> Tensor:
        """融合 routed の device の計画の経路（E-H12）: host への読出しなしで計画を作り、slot の buffer 全体を行として融合 kernel へ渡す。

        slot の表は device routing の写し（`DeviceLRU.slot`、予備の slot を含む）。使う expert の bytes を集めて複製しない。
        slot の完了は routing の側（check の方式は層ごとに await、optimistic は読込みの要る層の後の計算を捨てる）が保証する。
        読み終えた印は `mark_guard_all`（全 row の guard、以後の copy はこの後）。式は `_device_routed_fused` と同じ kernel。
        """
        from vtrino_engine.backends.torch_device.device_plan import device_plan, slot_globals
        from vtrino_engine.backends.torch_device.fused_routed_triton import DeviceIndex

        assert self._transfers is not None and self._dev_routing is not None
        mirror = self._transfers
        n = int(x.shape[0])
        pre = self._dev_routing.planned_for(layer, ids)
        if pre is not None:
            # E-H12c: 層の routing の graph が同じ ids から作った計画（slot の表は graph の再生の時点の値＝読込みの無い層）
            blk_row, blk_tok, blk_pair, slot_index, pair_tok, pair_row, folded, globals_ = pre
            index = DeviceIndex(blk_row=blk_row, blk_tok=blk_tok, blk_pair=blk_pair, slot_index=slot_index,
                                pair_tok=pair_tok, pair_row=pair_row)
            blocks = int(blk_row.shape[0])
            self.graph_planned_calls += 1
        else:
            if self._segment is not None:
                # E-H13 (2): 2 段 cache の buffer の行は GPU 段の row（slot ではない）。slot の表で引くと別の行を読むので止める
                raise BlockError("BLOCK the two-tier cache uses the device plan only from the routing graph (rows are not slots)")
            experts = int(self._dev_routing.lru.experts)
            slots = self._dev_routing.lru.slot[layer * experts:(layer + 1) * experts]
            plan = device_plan(ids.to(self.device), rw.to(self.device).float(), slots)
            layout = self._fused_layout()
            globals_ = slot_globals(mirror.buffer, (layout.gate.glob, layout.up.glob, layout.down.glob))
            index, folded, blocks = plan.index, plan.weights, plan.blocks
        layout = self._fused_layout()
        pairs = fused_pairs_cuda(x.to(self.device), None, layout, mirror.buffer, globals_, index, self._routed_tiling(n),
                                 shape=(blocks, n))
        out = combine_cuda(pairs, None, index, folded)
        mirror.mark_guard_all()
        self.planned_routed_calls += 1
        return out

    def _two_tier_routed(self, x: Tensor, ids: Tensor, rw: Tensor, *, layer: int, staged: bool) -> Tensor:
        """2 段 cache の routed（E-H10、report-H8b 段 4 の設計）。

        1. 計画（plan_routed、動的 route の重複 lane は畳む）を host で作り、expert を段で分ける（`DeviceSlotMirror.is_gpu`）。
        2. GPU 段: device の row（完了済み）を集め、融合 kernel の pair 出力の口（`fused_pairs_cuda`）で pair 表へ書く（非同期）。
        3. RAM 段: staged でなければ C kernel の pair 出力の口（host の bytes、`routed_pairs_raw`）で計算する。GPU の kernel は
           発行済みなので、CPU と GPU は並行に動く。結果（bf16 の値）は pinned 経由で pair 表の同じ行へ送る。
           staged（多 token の prefill）は RAM 段の bytes を device の staging へ送り、融合 kernel で pair 表へ書く。
        4. 1 つの加算器: pair 表を expert ID 昇順の combine（FP32 の acc + v·w）で足し、BF16 へ 1 回だけ丸める。
        段ごとの部分和は作らないので、段の割当が加算順・丸めを変えない（違いは pair の値を作る kernel の積和順だけ）。
        CPU（代用 device）は GPU 段も同じ式の torch の模倣（`emulate_pairs`・`combine_pairs`）で計算する。
        """
        assert self._transfers is not None and isinstance(self._resident, SourceDynamicResident)
        mirror = self._transfers
        resident = self._resident
        n = int(x.shape[0])
        cuda = self.device.type == "cuda"
        xd = x.to(self.device)
        # E-H20（実機の同期の監査）: ids・rw・（RAM 段の C kernel の）x を pinned へ非同期に読み、1 回だけ待つ（従来は 3 回の同期）。
        # RAM 段の有無は計画の後で分かるので、x は staged でない時に一緒に読んでおく（使わなければ捨てる。値は同じ）。
        if cuda:
            k_cols = int(ids.shape[1])
            pin_ids = getattr(self, "_pin_route_ids", None)
            if pin_ids is None or int(pin_ids.shape[0]) < n or int(pin_ids.shape[1]) != k_cols or pin_ids.dtype != ids.dtype:
                cap_r = max(n, 2560)
                pin_ids = torch.empty((cap_r, k_cols), dtype=ids.dtype, pin_memory=True)
                self._pin_route_ids = pin_ids
            pin_rw = getattr(self, "_pin_route_rw", None)
            if pin_rw is None or int(pin_rw.shape[0]) < n or int(pin_rw.shape[1]) != k_cols or pin_rw.dtype != rw.dtype:
                cap_r = max(n, 2560)
                pin_rw = torch.empty((cap_r, k_cols), dtype=rw.dtype, pin_memory=True)
                self._pin_route_rw = pin_rw
            ids_cpu = pin_ids[:n]
            rw_cpu = pin_rw[:n]
            ids_cpu.copy_(ids, non_blocking=True)
            rw_cpu.copy_(rw, non_blocking=True)
            x_pre: Tensor | None = None
            if not staged:
                x_pre = torch.empty(xd.shape, dtype=xd.dtype, pin_memory=True)
                x_pre.copy_(xd, non_blocking=True)
            done = getattr(self, "_route_done_ev", None)
            if done is None:
                done = torch.cuda.Event()  # type: ignore[no-untyped-call]
                self._route_done_ev = done
            done.record(torch.cuda.current_stream(self.device))
            done.synchronize()
        else:
            ids_cpu = ids.to("cpu")
            rw_cpu = rw.to("cpu")
            x_pre = None
        if self.route_trace is not None:  # E-H20: 観測だけ（層・行数・routing の ID。値は変えない）
            self.route_trace.append(("route", layer, ids_cpu.numpy().astype(np.int16).copy()))
        if staged and cuda and self.routed_prefill_bf16 and n >= ROUTED_BF16_MIN_ROWS:
            fast = self._two_tier_prefill_bf16(xd, ids_cpu, rw_cpu, layer=layer)
            if fast is not None:
                return fast
        if self._dev_routing is not None:
            self._dev_routing.finish_deferred_admit()
        plan = plan_routed(ids_cpu.tolist(), rw_cpu.tolist())
        layout = self._fused_layout()
        slots = {e: resident.slot_of((layer, e)) for e in plan.experts}
        gpu = [e for e in plan.experts if mirror.is_gpu(slots[e])]
        ram = [e for e in plan.experts if not mirror.is_gpu(slots[e])]
        # RAM 段の C kernel の入力（host）。CUDA は上で読んだ pinned の写し、CPU はそのまま
        x_host = (x_pre if cuda else xd.to("cpu")) if (ram and not staged) else None
        pairs = torch.zeros((n * TOP_K, layout.hidden), dtype=BF, device=self.device)
        if gpu:
            sub = subset_plan(plan, gpu)
            rows = torch.stack([mirror.read(slots[e]) for e in sub.experts])  # 完了済みの row だけ読む（未完了は BLOCK）
            self.read_counts["device_slot_reads"] += len(gpu)
            self._pairs_into(pairs, xd, sub, layout, rows)
        if ram:
            if staged:
                self._staged_ram_pairs(pairs, xd, plan, layout, ram, layer=layer)
            else:
                assert x_host is not None
                self._cpu_ram_pairs(pairs, x_host, plan, layout, ram, layer=layer)
        if cuda:
            out = combine_cuda(pairs, plan, make_device_index(plan, self.device), rw.to(self.device))
        else:
            out = combine_pairs(plan, pairs, rw_cpu)
        for e in gpu:
            mirror.mark_guard(slots[e])  # 読み終えた印（row の再利用の copy はこの後に走る）
        self.tier_counts["gpu"] += len(gpu)
        self.tier_counts["ram"] += len(ram)
        return out

    def supports_deferred_prefill_admit(self, x: TensorHandle) -> bool:
        """E-H42b: Prefill の背景 NVMe 読込を常駐 routed_moe 計算の裏側へ遅延完了できるか判定する。"""
        return (
            self.device.type == "cuda"
            and self.routed_prefill_bf16
            and self._transfers is not None
            and self._dev_routing is not None
            and isinstance(self._resident, SourceDynamicResident)
            and isinstance(x, Tensor)
            and int(x.shape[0]) >= ROUTED_BF16_MIN_ROWS
        )

    def _two_tier_prefill_bf16(self, xd: Tensor, ids_cpu: Tensor, rw_cpu: Tensor, *, layer: int) -> Tensor | None:
        """E-H38b: Prefill 向け 2 段 cache 高速経路。

        - `plan_routed` / `subset_plan` の Python ループを廃し、NumPy 一括グルーピングで直接タイル計画を作る。
        - RAM 段タイル 0 の H2D DMA を GPU 段計算より先に発行し、GPU 段計算と PCIe 転送を重ねる。
        - GPU 段は `torch.stack` 複製を廃し `mirror.buffer` + `row_indices` を直接 C++/cuBLAS タイルカーネルへ渡す。
        """
        from vtrino_engine.backends.torch_device.fused_routed_int8 import has_prefill_tile_cuda, prefill_routed_tile_cuda
        from vtrino_engine.backends.torch_device.fused_routed_triton import DeviceIndex

        assert self._transfers is not None and isinstance(self._resident, SourceDynamicResident)
        mirror = self._transfers
        resident = self._resident
        layout = self._fused_layout()
        if (layout.hidden & 15) != 0 or (layout.inter & 15) != 0 or not has_prefill_tile_cuda(self.device):
            return None
        ids_np = np.asarray(ids_cpu.numpy(), dtype=np.int64)
        n = int(ids_np.shape[0])
        slot_index_np = np.argsort(ids_np, axis=1, kind="stable").astype(np.int32)
        sorted_row_ids = np.take_along_axis(ids_np, slot_index_np, axis=1)
        has_dup = bool((sorted_row_ids[:, 1:] == sorted_row_ids[:, :-1]).any()) if TOP_K > 1 else False
        if not has_dup:
            # E-H40e: 重複なし（全常駐層）は 2385×10×10 の FP64 展開を省いて直接フラット整列する（bit 一致）
            folded_np = np.asarray(rw_cpu.numpy(), dtype=np.float32)
            live_pairs = np.arange(n * TOP_K, dtype=np.int64)
            live_experts = ids_np.reshape(-1)
        else:
            rw_np = np.asarray(rw_cpu.numpy(), dtype=np.float64)
            eq = ids_np[:, :, None] == ids_np[:, None, :]
            live = ~np.tril(eq, k=-1).any(axis=2)
            folded_np = np.where(live, (eq * rw_np[:, None, :]).sum(axis=2), 0.0).astype(np.float32)
            live_pairs = np.nonzero(live.reshape(-1))[0]
            live_experts = ids_np.reshape(-1)[live_pairs]
        # 計算に使う pair を expert 昇順へ 1 回だけ整列
        order = np.argsort(live_experts, kind="stable")
        sorted_exp = live_experts[order]
        sorted_pairs = live_pairs[order]
        uniq, first, counts = np.unique(sorted_exp, return_index=True, return_counts=True)
        uniq_list = uniq.tolist()
        exp_span: dict[int, tuple[int, int]] = {
            e: (int(f), int(c)) for e, f, c in zip(uniq_list, first.tolist(), counts.tolist(), strict=True)
        }
        pending_exps = self._dev_routing.pending_prefill_loads(layer) if self._dev_routing is not None else frozenset()
        ready_exps = [e for e in uniq_list if e not in pending_exps] if pending_exps else uniq_list
        late_exps = [e for e in uniq_list if e in pending_exps] if pending_exps else []
        slots = {e: resident.slot_of((layer, e)) for e in ready_exps}
        gpu = [e for e in ready_exps if mirror.is_gpu(slots[e])]
        ram = [e for e in ready_exps if not mirror.is_gpu(slots[e])]
        # E-H42a: 重複なし層は全 pair 行を上書きするため torch.empty でゼロ埋め 5.85GB/chunk を省く
        pairs = (
            torch.empty((n * TOP_K, layout.hidden), dtype=BF, device=self.device)
            if not has_dup
            else torch.zeros((n * TOP_K, layout.hidden), dtype=BF, device=self.device)
        )
        # E-H42a: 48-slot stage を 4 バンク×12 expert のリングで運用し、開始・終了バブルを半減（VRAM 増ゼロ）
        n_banks = 4 if DEVICE_TILE_EXPERTS >= 4 else 2
        bank_sz = max(1, DEVICE_TILE_EXPERTS // n_banks)
        tiles = expert_tiles(ram, tile=bank_sz) if ram else []
        stage = self._device_stage() if (tiles or late_exps) else None

        def _pack_tile(exps: list[int], row_ids: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            total = sum(exp_span[e][1] for e in exps)
            p_out = np.empty(total, dtype=np.int64)
            offs_arr = np.empty(len(exps), dtype=np.int32)
            ms_arr = np.empty(len(exps), dtype=np.int32)
            pos = 0
            for idx_e, e in enumerate(exps):
                f_i, cnt = exp_span[e]
                p_out[pos:pos + cnt] = sorted_pairs[f_i:f_i + cnt]
                offs_arr[idx_e] = pos
                ms_arr[idx_e] = cnt
                pos += cnt
            return np.asarray(row_ids, dtype=np.int32), p_out, offs_arr, ms_arr

        # E-H42a: 全タイルの pair 添字＋slot_index＋folded を、RAM 重み H2D 投入「前」に一括で GPU へ転送する。
        # これによりタイルループ中の計算ストリーム上 H2D を 0 回にし、単一 H2D Copy Engine の直列化を完全に解消する。
        gpu_pack: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        if gpu:
            gpu_rows = [mirror.read_row_index(slots[e]) for e in gpu]
            self.read_counts["device_slot_reads"] += len(gpu)
            gpu_pack = _pack_tile(gpu, gpu_rows)
        tile_packs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = [
            _pack_tile(tile, [(idx_t % n_banks) * bank_sz + i for i in range(len(tile))])
            for idx_t, tile in enumerate(tiles)
        ]
        total_pairs_n = (int(gpu_pack[1].size) if gpu_pack is not None else 0) + sum(int(tp[1].size) for tp in tile_packs)
        comb_ev = getattr(self, "_prefill_comb_ev", None)
        if comb_ev is not None:
            comb_ev.synchronize()
        pin_all_p = getattr(self, "_pin_all_p", None)
        if pin_all_p is None or int(pin_all_p.shape[0]) < max(1, total_pairs_n):
            cap_p = max(total_pairs_n, 32768)
            pin_all_p = torch.empty((cap_p,), dtype=torch.int64, pin_memory=True)
            self._pin_all_p = pin_all_p
        pin_all_np = pin_all_p.numpy()
        p_cursor = 0
        gpu_span: tuple[int, int] = (0, 0)
        if gpu_pack is not None:
            g_cnt = int(gpu_pack[1].size)
            pin_all_np[p_cursor:p_cursor + g_cnt] = gpu_pack[1]
            gpu_span = (p_cursor, p_cursor + g_cnt)
            p_cursor += g_cnt
        tile_spans: list[tuple[int, int]] = []
        for tp in tile_packs:
            t_cnt = int(tp[1].size)
            pin_all_np[p_cursor:p_cursor + t_cnt] = tp[1]
            tile_spans.append((p_cursor, p_cursor + t_cnt))
            p_cursor += t_cnt
        all_p_dev = pin_all_p[:total_pairs_n].to(self.device, non_blocking=True) if total_pairs_n > 0 else torch.empty(
            0, dtype=torch.int64, device=self.device
        )
        pin_si = getattr(self, "_pin_slot_idx", None)
        if pin_si is None or int(pin_si.shape[0]) < n or int(pin_si.shape[1]) != TOP_K:
            cap_c = max(n, 2560)
            pin_si = torch.empty((cap_c, TOP_K), dtype=torch.int32, pin_memory=True)
            self._pin_slot_idx = pin_si
        pin_fo = getattr(self, "_pin_folded", None)
        if pin_fo is None or int(pin_fo.shape[0]) < n or int(pin_fo.shape[1]) != TOP_K:
            cap_c = max(n, 2560)
            pin_fo = torch.empty((cap_c, TOP_K), dtype=torch.float32, pin_memory=True)
            self._pin_folded = pin_fo
        si_v = pin_si[:n]
        fo_v = pin_fo[:n]
        si_v.numpy()[:] = slot_index_np
        fo_v.numpy()[:] = folded_np
        slot_idx_dev = si_v.to(self.device, non_blocking=True)
        folded_dev = fo_v.to(self.device, non_blocking=True)
        if comb_ev is None:
            comb_ev = torch.cuda.Event()  # type: ignore[no-untyped-call]
            self._prefill_comb_ev = comb_ev
        comb_ev.record(torch.cuda.current_stream(self.device))

        prefetch_ahead = min(2, n_banks - 1) if n_banks >= 3 else 1
        last_copy: Any = None

        def _run_ram_ring(
            ram_tiles: list[list[int]],
            ram_packs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
            ram_spans: list[tuple[int, int]],
            p_dev: Tensor,
            *,
            bank_start: int,
            gpu_tile_pack: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
            gpu_tile_span: tuple[int, int],
        ) -> bool:
            nonlocal last_copy
            pending_copies: dict[int, list[Any]] = {}
            if stage is not None and ram_tiles:
                for pre_i in range(min(prefetch_ahead, len(ram_tiles))):
                    b_off = ((bank_start + pre_i) % n_banks) * bank_sz
                    evs_t = [self._submit_expert(stage, layer, e, slot=b_off + i) for i, e in enumerate(ram_tiles[pre_i])]
                    pending_copies[pre_i] = evs_t
                    if evs_t:
                        last_copy = evs_t[-1]
            if gpu_tile_pack is not None:
                r_a, p_a, o_a, m_a = gpu_tile_pack
                g0, g1 = gpu_tile_span
                if not prefill_routed_tile_cuda(xd, mirror.buffer, r_a, p_a, o_a, m_a, layout, pairs,
                                                all_pairs_dev=p_dev[g0:g1]):
                    return False
            if stage is not None and ram_tiles:
                is_async_lane = bool(getattr(stage.lane, "is_async", False))
                for idx_t, tile in enumerate(ram_tiles):
                    cur_copies = pending_copies.pop(idx_t, [])
                    if cur_copies:
                        if is_async_lane:
                            stage.lane.wait_for_copy(cur_copies[-1])
                        else:
                            for event in cur_copies:
                                stage.lane.wait_for_copy(event)
                    nxt = idx_t + prefetch_ahead
                    if nxt < len(ram_tiles):
                        n_off = ((bank_start + nxt) % n_banks) * bank_sz
                        n_evs = [self._submit_expert(stage, layer, e, slot=n_off + i) for i, e in enumerate(ram_tiles[nxt])]
                        pending_copies[nxt] = n_evs
                        if n_evs:
                            last_copy = n_evs[-1]
                    r_a, p_a, o_a, m_a = ram_packs[idx_t]
                    t0_i, t1_i = ram_spans[idx_t]
                    if not prefill_routed_tile_cuda(xd, stage.buffer, r_a, p_a, o_a, m_a, layout, pairs,
                                                    all_pairs_dev=p_dev[t0_i:t1_i]):
                        return False
                    mark = stage.lane.mark_compute()
                    cur_off = ((bank_start + idx_t) % n_banks) * bank_sz
                    for i in range(len(tile)):
                        self._guards[cur_off + i] = mark
            return True

        if not _run_ram_ring(tiles, tile_packs, tile_spans, all_p_dev, bank_start=0,
                             gpu_tile_pack=gpu_pack, gpu_tile_span=gpu_span):
            return None
        for e in gpu:
            mirror.mark_guard(slots[e])
        self.tier_counts["gpu"] += len(gpu)
        self.tier_counts["ram"] += len(ram)

        # E-H42b: 常駐分の GPU/RAM 計算の裏側で完了した背景 NVMe 読込を回収し、残り（新規読込分）を最終タイルで計算する
        if self._dev_routing is not None and pending_exps:
            self._dev_routing.finish_deferred_admit()
            if late_exps:
                late_slots = {e: resident.slot_of((layer, e)) for e in late_exps}
                late_gpu = [e for e in late_exps if mirror.is_gpu(late_slots[e])]
                late_ram = [e for e in late_exps if not mirror.is_gpu(late_slots[e])]
                late_gpu_pack: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
                if late_gpu:
                    lg_rows = [mirror.read_row_index(late_slots[e]) for e in late_gpu]
                    self.read_counts["device_slot_reads"] += len(late_gpu)
                    late_gpu_pack = _pack_tile(late_gpu, lg_rows)
                bank_start = len(tiles)
                late_tiles = expert_tiles(late_ram, tile=bank_sz) if late_ram else []
                late_packs = [
                    _pack_tile(tile, [((bank_start + idx_t) % n_banks) * bank_sz + i for i in range(len(tile))])
                    for idx_t, tile in enumerate(late_tiles)
                ]
                late_tot = (int(late_gpu_pack[1].size) if late_gpu_pack is not None else 0) + sum(
                    int(tp[1].size) for tp in late_packs
                )
                comb_ev.synchronize()
                if int(pin_all_p.shape[0]) < max(1, late_tot):
                    pin_all_p = torch.empty((max(late_tot, 32768),), dtype=torch.int64, pin_memory=True)
                    self._pin_all_p = pin_all_p
                    pin_all_np = pin_all_p.numpy()
                lc = 0
                lg_span: tuple[int, int] = (0, 0)
                if late_gpu_pack is not None:
                    lg_n = int(late_gpu_pack[1].size)
                    pin_all_np[lc:lc + lg_n] = late_gpu_pack[1]
                    lg_span = (lc, lc + lg_n)
                    lc += lg_n
                lt_spans: list[tuple[int, int]] = []
                for tp in late_packs:
                    lt_n = int(tp[1].size)
                    pin_all_np[lc:lc + lt_n] = tp[1]
                    lt_spans.append((lc, lc + lt_n))
                    lc += lt_n
                late_p_dev = pin_all_p[:late_tot].to(self.device, non_blocking=True) if late_tot > 0 else torch.empty(
                    0, dtype=torch.int64, device=self.device
                )
                comb_ev.record(torch.cuda.current_stream(self.device))
                if not _run_ram_ring(late_tiles, late_packs, lt_spans, late_p_dev, bank_start=bank_start,
                                     gpu_tile_pack=late_gpu_pack, gpu_tile_span=lg_span):
                    return None
                for e in late_gpu:
                    mirror.mark_guard(late_slots[e])
                self.tier_counts["gpu"] += len(late_gpu)
                self.tier_counts["ram"] += len(late_ram)

        if stage is not None and any(ev is not None for ev in stage.ring._row_event):
            if last_copy is not None:
                stage.lane.wait(last_copy)
            stage.ring.drain()
        empty_i64 = torch.empty(0, dtype=torch.int64, device=self.device)
        empty_i32 = torch.empty(0, dtype=torch.int32, device=self.device)
        c_idx = DeviceIndex(blk_row=empty_i64, blk_tok=empty_i32, blk_pair=empty_i64, slot_index=slot_idx_dev,
                            pair_tok=empty_i32, pair_row=empty_i64)
        return combine_cuda(pairs, None, c_idx, folded_dev)

    def _two_tier_handshake(self, x: Tensor, ids: Tensor, rw: Tensor, *, layer: int) -> Tensor:
        """E-H21 段 1: 2 段 cache の routed を host と同期せずに計算する（検証 block、CUDA）。

        計画は device（`device_plan`、行は GPU 段の row、RAM 段は −1）。RAM 段の pair は C の worker（`RamHandshake`）が pinned の表で
        受けて計算し、GPU の kernel が待って pair 表へ写す。GPU 段は融合 kernel（RAM 段の block を飛ばす `gpu_only`）。combine は今と同じ。
        RAM 段の expert の host の先頭は、層の常駐・予備の key から作る（block の途中は常駐が変わらない）。
        host の準備（`_handshake_prepare`）・device の計算（`_handshake_device`）・host の記帳（`_handshake_account`）に分けてある
        （E-H22 の区間の graph が device の計算だけを capture する）。
        """
        assert self._dev_routing is not None
        self._handshake_prepare(layer)
        pre = self._dev_routing.planned_for(layer, ids)
        planned = pre is not None and self._dev_routing.defer_loads is not None
        out = self._handshake_device(x, ids, rw, pre[:8] if planned and pre is not None else None, layer=layer)
        self._handshake_account(planned)
        return out

    def _handshake_prepare(self, layer: int) -> Any:
        """handshake の host の準備: worker の表（RAM 段の expert の host の先頭・GPU 段の印）を、block の始まりに 48 層分まとめて書く。"""
        assert self._transfers is not None and self._dev_routing is not None and isinstance(self._resident, SourceDynamicResident)
        mirror, resident = self._transfers, self._resident
        mirror.settle_retier()  # E-H24 A: 入替えの copy の完了（外した expert の host の bytes を worker が読む前）
        if self.device.type == "cuda" and mirror.row_table is not None:
            self._refresh_slot_globals()  # E-H39a: retier/issue 後の GPU 段 global を graph の外で 1 回だけ更新
        if self._handshake is None:
            self.attach_handshake()
        hs = self._handshake
        experts = int(self._dev_routing.lru.experts)
        block = self._dev_routing._block
        if getattr(hs, "direct_uva", False):
            # Direct-UVA は GPU 上の `lru.slot` + `row_table` を直接参照するため、24,576 件の CPU address 表を一切構築しない
            if block is None:
                self._hs_block = None
                self._uva_active = False
                self._dev_routing._push_if_changed()
            elif self._hs_block is not block:
                self._hs_block = block
            return hs
        if block is None:
            # 検証 block の外（8 行以下の prefill の chunk）: 常駐は層ごとに変わり得るので、この層の表をフラット配列から一括生成
            self._hs_block = None
            self._uva_active = False  # E-H24: PCIe share は検証 block の中だけ（表は block の始めに作る）
            base = layer * experts
            slots_l = resident._flat_slot[base:base + experts]
            on_gpu = np.zeros(len(resident._values), dtype=np.bool_)
            rows_gpu = mirror.gpu_slots_host()
            if len(rows_gpu):
                on_gpu[rows_gpu] = True
            present = slots_l >= 0
            safe_slots = np.where(present, slots_l, 0)
            is_gpu_l = present & on_gpu[safe_slots]
            addr = np.where(present & ~is_gpu_l, resident._values.addr[safe_slots], np.uint64(0))
            gpu = is_gpu_l.astype(np.uint8)
            hs.set_layer_addresses(layer, addr)
            if hs.loads_enabled:
                hs.set_layer_gpu(layer, gpu)
        elif self._hs_block is not block:
            # E-H21 / E-H39c: 検証 block の始まりに 48 層分の address・GPU 段の印をフラット配列から一括生成（22,000 件の Python 走査を排除）
            self._hs_block = block
            total_k = hs.layers * experts
            slots_all = resident._flat_slot[:total_k]
            on_gpu = mirror.on_gpu_mask(len(resident._values))
            present = slots_all >= 0
            safe_slots = np.where(present, slots_all, 0)
            is_gpu_all = present & on_gpu[safe_slots]
            addr_all = np.where(present & ~is_gpu_all, resident._values.addr[safe_slots], np.uint64(0))
            gpu_all = is_gpu_all.astype(np.uint8)
            if self.pcie_share > 0:
                flat = np.flatnonzero(present).astype(np.int64)
                slots = slots_all[flat]
                is_gpu = is_gpu_all[flat]
                self._uva_select(flat, slots, is_gpu, gpu_all, experts)
                addr_all[gpu_all == 2] = 0
            hs.addr[:] = addr_all
            if hs.loads_enabled:
                hs.gpu_of[:] = gpu_all
        for key, slot in resident.reserved_items():
            if key[0] != layer:
                continue
            # 段 1（読込みは host）で block の途中に予備へ入った expert は、その層の計算の前に表へ足す
            value = resident._values[slot]
            if mirror.is_gpu(slot):
                hs.gpu_of[layer * experts + key[1]] = 1
            elif isinstance(value, np.ndarray):
                hs.addr[layer * experts + key[1]] = value.ctypes.data
        return hs

    def _handshake_device(self, x: Tensor, ids: Tensor, rw: Tensor, pre: tuple[Tensor, ...] | None, *, layer: int) -> Tensor:
        """handshake の device の計算（publish → GPU 段の融合 pair → worker の待ちと写し → combine）。host と同期しない。

        pre は層の routing の graph が作った計画（index の 6 個・畳んだ重み・global）。None は device の計画をここで作る。
        """
        return self._handshake_end(*self._handshake_begin(x, ids, rw, pre, layer=layer))

    def _handshake_begin(self, x: Tensor, ids: Tensor, rw: Tensor, pre: tuple[Tensor, ...] | None, *,
                         layer: int, after_publish: Callable[[], None] | None = None) -> tuple[Tensor, Any, Tensor, Tensor, Any, Any]:
        """handshake の前半: worker へ要求を出し（publish）、GPU 段の融合 pair を計算する。戻りは (pair 表, index, 畳んだ重み, x, stage完了event, direct_ctx)。

        HS_FLAG_GPU_LOADS 時は `hs.publish` 直後に専用 CUDA stream（`_hs_stream`）へ fork し、
        `k_hs_wait_sys` + `k_hs_gpu_stage_copy` を先読み hint・GPU 常駐 dp4a・shared_expert と並列実行する（CUDA Graph 対応）。
        Direct-UVA 時は `hs.publish` / C ワーカー / 先読みを完全排除し、`_hs_stream` 上で `k_direct_uva_plan` + `k_direct_uva_copy` を並列実行する。
        """
        from vtrino_engine.backends.torch_device.device_plan import device_plan, gpu_only, slot_globals, tier_rows

        assert self._transfers is not None and self._dev_routing is not None and self._handshake is not None
        mirror, hs = self._transfers, self._handshake
        layout = self._fused_layout()
        n = int(x.shape[0])
        is_direct = bool(getattr(hs, "direct_uva", False))
        stage_ev: Any = None
        direct_ctx: Any = None
        if is_direct:
            hs.calls += 1
            experts = int(self._dev_routing.lru.experts)
            slots_l = self._dev_routing.lru.slot[layer * experts:(layer + 1) * experts]
            record_loads = self._dev_routing._block is not None
            stage_buf = self._device_stage().buffer
            if hs.can_async_stage(n * TOP_K, stage_buf):
                if self._hs_stream is None:
                    lo_prio, hi_prio = torch.cuda.current_stream(self.device).priority_range()
                    del lo_prio
                    self._hs_stream = torch.cuda.Stream(device=self.device, priority=int(hi_prio))  # type: ignore[no-untyped-call]
                cur_stream = torch.cuda.current_stream(self.device)
                ev_pub = torch.cuda.Event()  # type: ignore[no-untyped-call]
                ev_pub.record(cur_stream)
                self._hs_stream.wait_event(ev_pub)
                hs.stage_async(
                    n * TOP_K,
                    ids=ids,
                    slots_l=slots_l,
                    row_table=mirror.row_table,
                    layer=layer,
                    record_loads=record_loads,
                    stage_buf=stage_buf,
                    stream=self._hs_stream,
                )
                stage_ev = torch.cuda.Event()  # type: ignore[no-untyped-call]
                stage_ev.record(self._hs_stream)
            else:
                direct_ctx = (ids, slots_l, mirror.row_table, layer, record_loads)
        else:
            hs.publish(layer, ids, x)
            if hs.gpu_loads and self.device.type == "cuda":
                stage_buf = self._device_stage().buffer
                if hs.can_async_stage(n * TOP_K, stage_buf):
                    if self._hs_stream is None:
                        # 最高優先度 CUDA stream にし、main stream の大規模 dp4a 波に遮られず wait+PCIe UVA ステージを先行実行する
                        lo_prio, hi_prio = torch.cuda.current_stream(self.device).priority_range()
                        del lo_prio
                        self._hs_stream = torch.cuda.Stream(device=self.device, priority=int(hi_prio))  # type: ignore[no-untyped-call]
                    cur_stream = torch.cuda.current_stream(self.device)
                    ev_pub = torch.cuda.Event()  # type: ignore[no-untyped-call]
                    ev_pub.record(cur_stream)
                    self._hs_stream.wait_event(ev_pub)
                    hs.stage_async(n * TOP_K, stage_buf=stage_buf, stream=self._hs_stream)
                    stage_ev = torch.cuda.Event()  # type: ignore[no-untyped-call]
                    stage_ev.record(self._hs_stream)
        if after_publish is not None:
            after_publish()
        pairs = torch.zeros((n * TOP_K, layout.hidden), dtype=BF, device=self.device)
        if pre is not None:
            # E-H21: 層の routing の graph が作った計画（RAM 段の block は無効にした index・畳んだ重み・global）をそのまま使う
            from vtrino_engine.backends.torch_device.fused_routed_triton import DeviceIndex

            blk_row, blk_tok, blk_pair, slot_index, pair_tok, pair_row, folded, globals_ = pre[:8]
            gpu_index = DeviceIndex(blk_row=blk_row, blk_tok=blk_tok, blk_pair=blk_pair, slot_index=slot_index, pair_tok=pair_tok,
                                    pair_row=pair_row)
            self._pairs_fn()(x, None, layout, mirror.buffer, globals_, gpu_index, self._routed_tiling(n), out=pairs,
                             shape=(int(blk_row.shape[0]), n))
            self._uva_pairs(x, ids, rw, layer, pairs)
            return pairs, gpu_index, folded, x, stage_ev, direct_ctx
        experts = int(self._dev_routing.lru.experts)
        slots = self._dev_routing.lru.slot[layer * experts:(layer + 1) * experts]
        table = mirror.row_table
        if self.device.type == "cuda" and table is not None:
            from vtrino_engine.backends.torch_device.fused_routed_int8 import device_plan_cuda
            from vtrino_engine.backends.torch_device.fused_routed_triton import DeviceIndex

            fast = device_plan_cuda(ids, rw.float(), slots, row_table=table, gpu_only=True)
            if fast is not None:
                blk_row, blk_tok, blk_pair, slot_index, pair_tok, pair_row, folded, _nb, _exps = fast
                globals_ = self._slot_globals_buf if self._slot_globals_buf is not None else self._refresh_slot_globals()
                gpu_index = DeviceIndex(blk_row=blk_row, blk_tok=blk_tok, blk_pair=blk_pair,
                                        slot_index=slot_index, pair_tok=pair_tok, pair_row=pair_row)
                self._pairs_fn()(x, None, layout, mirror.buffer, globals_, gpu_index, self._routed_tiling(n), out=pairs,
                                 shape=(int(blk_row.shape[0]), n))
                self._uva_pairs(x, ids, rw, layer, pairs)
                return pairs, gpu_index, folded, x, stage_ev, direct_ctx
        rows = slots if table is None else tier_rows(slots, table)
        plan = device_plan(ids, rw.float(), rows)
        globals_ = slot_globals(mirror.buffer, (layout.gate.glob, layout.up.glob, layout.down.glob))
        self._pairs_fn()(x, None, layout, mirror.buffer, globals_, gpu_only(plan, rows), self._routed_tiling(n), out=pairs,
                         shape=(plan.blocks, n))
        self._uva_pairs(x, ids, rw, layer, pairs)
        return pairs, plan.index, plan.weights, x, stage_ev, direct_ctx

    def _pairs_fn(self) -> Any:
        """B3: `routed_int8` が on なら整数積和 kernel、off なら従来の BF16 復元 kernel を返す。"""
        if self.routed_int8:
            from vtrino_engine.backends.torch_device.fused_routed_int8 import fused_pairs_int8_cuda

            return fused_pairs_int8_cuda
        return fused_pairs_cuda

    def _uva_tables(self) -> _UvaTables:
        """E-H24 C: PCIe share の表を作る（1 回。登録の口と UVA の読みの自己検査を含む。CUDA と worker の読込みが前提）。"""
        if self._uva is not None:
            return self._uva
        from vtrino_engine.backends.torch_device.uva_host import UvaRegistry, self_test

        if self.device.type != "cuda" or self._handshake is None or not self._handshake.loads_enabled:
            raise BlockError("BLOCK pcie_share needs CUDA and the RAM handshake with worker loads (--ram-handshake-loads)")
        assert isinstance(self._resident, SourceDynamicResident)
        layers = int(self._handshake.layers)
        keys = layers * 512
        registry = self._stage_uva if self._stage_uva is not None else UvaRegistry()
        self._stage_uva = registry
        base = torch.zeros((1, int(self._resident.expert_bytes)), dtype=torch.uint8, pin_memory=True)
        self_test(self.device, registry, base)
        dev = self.device
        self._uva = _UvaTables(
            registry=registry, base=base,
            key_dev=torch.full((keys,), -1, dtype=torch.int64, device=dev),
            off_dev=torch.zeros(keys, dtype=torch.int64, device=dev),
            glob_dev=torch.zeros((keys, 3), dtype=torch.float32, device=dev),
            key_host=torch.full((keys,), -1, dtype=torch.int64, pin_memory=True),
            off_host=torch.zeros(keys, dtype=torch.int64, pin_memory=True),
            glob_host=torch.zeros((keys, 3), dtype=torch.float32, pin_memory=True),
            glob_cache={},
            stage_glob=torch.zeros((DEVICE_TILE_EXPERTS, 3), dtype=torch.float32, device=dev),
            stage_blk_row=torch.zeros((DEVICE_TILE_EXPERTS,), dtype=torch.int64, device=dev))
        return self._uva

    def _uva_select(self, flat: np.ndarray, slots: np.ndarray, is_gpu: np.ndarray, gpu_all: np.ndarray, experts: int) -> None:
        """E-H24 C: 検証 block の始めに、RAM 段の常駐の expert から PCIe share の分を選び、worker の表（gpu_of=2）と device の表を書く。

        選んだ expert の host の buffer は pinned に登録する（未登録の分だけ）。表は host の pinned へ書いて 1 回ずつ非同期に送る
        （前の block の graph の再生は forward 末の同期で終わっている）。
        """
        from vtrino_engine.backends.torch_device.uva_host import pcie_select

        del experts
        assert isinstance(self._resident, SourceDynamicResident)
        uva = self._uva_tables()
        resident = self._resident
        values = resident._values
        ram = ~is_gpu & (values.addr[slots] != 0)
        pick = ram & pcie_select(flat, float(self.pcie_share))
        sel_flat, sel_slots = flat[pick], slots[pick]
        arrays = [values[int(s)] for s in sel_slots]
        uva.registry.ensure(arrays)
        base_addr = int(uva.base.data_ptr())
        key_h, off_h, glob_h = uva.key_host.numpy(), uva.off_host.numpy(), uva.glob_host.numpy()
        key_h.fill(-1)
        off_h.fill(0)
        layout = self._fused_layout()
        offs = (layout.gate.glob, layout.up.glob, layout.down.glob)
        cache = uva.glob_cache
        if len(cache) > 50_000:
            cache.clear()
        by_layer = uva.host_by_layer
        by_layer.clear()
        for k, arr in zip(sel_flat.tolist(), arrays, strict=True):
            addr = int(arr.ctypes.data)
            ck = addr * 32768 + k  # buffer は使い回されるので (address, 番号) で控える
            g = cache.get(ck)
            if g is None:
                g = (float(arr[offs[0]:offs[0] + 4].view(np.float32)[0]), float(arr[offs[1]:offs[1] + 4].view(np.float32)[0]),
                     float(arr[offs[2]:offs[2] + 4].view(np.float32)[0]))
                cache[ck] = g
            key_h[k] = k
            off_h[k] = addr - base_addr
            glob_h[k] = g
            by_layer.setdefault(k // 512, {})[k % 512] = (arr, g)
        gpu_all[sel_flat] = 2  # worker は 0 以外を計算しない（vt_nvfp4_moe.c の hs の計算の分岐）
        uva.key_dev.copy_(uva.key_host, non_blocking=True)
        uva.off_dev.copy_(uva.off_host, non_blocking=True)
        uva.glob_dev.copy_(uva.glob_host, non_blocking=True)
        uva.selected = int(sel_flat.size)
        uva.blocks += 1
        self._uva_active = True

    def _uva_pairs(self, x: Tensor, ids: Tensor, rw: Tensor, layer: int, pairs: Tensor) -> None:
        """E-H24 C: PCIe share の expert の pair を GPU で計算して pair 表へ書く。

        graph capture の外かつ `pcie_share_dma=True`（既定）は、既存 staging へ `cudaMemcpyAsync` DMA（10.8 GB/s）してから
        VRAM 上で計算する（UVA 直接読み 0.5〜4.0 GB/s より高速・VRAM 増なし）。graph capture 中は固定 address の UVA 経路を使う。
        """
        if not (self.pcie_share > 0 and self._uva_active and self._uva is not None):
            return
        capturing = self.device.type == "cuda" and torch.cuda.is_current_stream_capturing()
        if self.pcie_share_dma and not capturing:
            self._dma_pcie_pairs(x, ids, rw, layer, pairs)
            return
        from vtrino_engine.backends.torch_device.device_plan import device_plan, gpu_only
        from vtrino_engine.backends.torch_device.fused_routed_int8 import device_plan_cuda, uva_stage_copy_cuda
        from vtrino_engine.backends.torch_device.fused_routed_triton import DEFAULT_TILING, DeviceIndex

        uva = self._uva
        n = int(x.shape[0])
        keys = uva.key_dev[layer * 512:(layer + 1) * 512]
        fast_uva = device_plan_cuda(ids, rw.float(), keys, gpu_only=True) if self.device.type == "cuda" else None
        if fast_uva is not None:
            blk_row, blk_tok, blk_pair, slot_index, pair_tok, pair_row, _folded, _nb, _exps = fast_uva
            idx = DeviceIndex(blk_row=blk_row, blk_tok=blk_tok, blk_pair=blk_pair,
                              slot_index=slot_index, pair_tok=pair_tok, pair_row=pair_row)
            plan_blocks = int(blk_row.shape[0])
        else:
            plan = device_plan(ids, rw.float(), keys)
            idx = gpu_only(plan, keys)
            plan_blocks = plan.blocks
        if self.pcie_share_dma and uva.stage_glob is not None and uva.stage_blk_row is not None:
            stage = self._device_stage()
            cap = int(stage.buffer.shape[0])
            layout = self._fused_layout()
            tiling = self._routed_tiling(n)
            fn = self._pairs_fn()
            bm = int(idx.blk_tok.shape[1])
            staged = True
            for off in range(0, plan_blocks, cap):
                cnt = min(cap, plan_blocks - off)
                if not uva_stage_copy_cuda(
                    uva.base, uva.off_dev, uva.glob_dev,
                    idx.blk_row[off:off + cnt], idx.blk_tok[off:off + cnt],
                    stage.buffer[:cnt], uva.stage_glob[:cnt], uva.stage_blk_row[:cnt],
                ):
                    staged = False
                    break
                sub_idx = DeviceIndex(
                    blk_row=uva.stage_blk_row[:cnt],
                    blk_tok=idx.blk_tok[off:off + cnt],
                    blk_pair=idx.blk_pair[off * bm:(off + cnt) * bm],
                    slot_index=idx.slot_index,
                    pair_tok=idx.pair_tok,
                    pair_row=idx.pair_row,
                )
                fn(x, None, layout, stage.buffer[:cnt], uva.stage_glob[:cnt], sub_idx, tiling, out=pairs, shape=(cnt, n))
            if staged:
                return
        self._pairs_fn()(x, None, self._fused_layout(), uva.base, uva.glob_dev, idx, DEFAULT_TILING, out=pairs,
                         shape=(plan_blocks, n), addr=uva.off_dev)

    def _dma_pcie_pairs(self, x: Tensor, ids: Tensor, rw: Tensor, layer: int, pairs: Tensor) -> None:
        """E-H24 C (DMA staging): 層で実際に選ばれた PCIe share の expert だけを pinned host → staging（VRAM）へ非同期 DMA 転送し、
        VRAM 上の融合 kernel（`__dp4a` 等）で計算する。既存 48 slot staging を再利用するため VRAM 増なし。
        """
        assert self._uva is not None
        uva = self._uva
        layer_map = uva.host_by_layer.get(layer)
        if not layer_map:
            return
        ids_list = ids.detach().to("cpu").tolist()
        active = sorted({int(e) for row in ids_list for e in row if int(e) in layer_map})
        if not active:
            return
        rw_list = rw.detach().float().to("cpu").tolist()
        full_plan = plan_routed(ids_list, rw_list)
        stage = self._device_stage()
        layout = self._fused_layout()
        n = int(x.shape[0])
        tiling = self._routed_tiling(n)
        fn = self._pairs_fn()
        for tile in expert_tiles(active, tile=DEVICE_TILE_EXPERTS):
            globs_list: list[tuple[float, float, float]] = []
            for i, e in enumerate(tile):
                arr, g = layer_map[e]
                stage.buffer[i].copy_(torch.from_numpy(arr), non_blocking=True)
                globs_list.append(g)
            globs_dev = torch.tensor(globs_list, dtype=torch.float32, device=self.device)
            sub_plan = subset_plan(full_plan, tile)
            fn(x, sub_plan, layout, stage.buffer[:len(tile)], globs_dev, make_device_index(sub_plan, self.device),
               tiling=tiling, out=pairs)
        uva.dma_calls += 1
        uva.dma_experts += len(active)

    def _handshake_end(self, pairs: Tensor, index: Any, folded: Tensor, x: Tensor, stage_ev: Any = None,
                       direct_ctx: Any = None) -> Tensor:
        """handshake の後半: worker の応答を待って RAM 段・動的ロードの pair を反映し、expert ID 昇順で combine する。"""
        assert self._handshake is not None
        hs = self._handshake
        if getattr(hs, "direct_uva", False):
            if stage_ev is not None:
                torch.cuda.current_stream(self.device).wait_event(stage_ev)
                hs.compute_staged(
                    pairs,
                    x=x,
                    layout=self._fused_layout(),
                    stage_buf=self._device_stage().buffer,
                    pairs_fn=self._pairs_fn(),
                    tiling=self._routed_tiling(int(x.shape[0])),
                )
            else:
                assert direct_ctx is not None
                ids_d, slots_d, rt_d, layer_d, rec_d = direct_ctx
                hs.collect(
                    pairs,
                    ids=ids_d,
                    slots_l=slots_d,
                    row_table=rt_d,
                    layer=layer_d,
                    record_loads=rec_d,
                    x=x,
                    layout=self._fused_layout(),
                    stage_buf=self._device_stage().buffer,
                    pairs_fn=self._pairs_fn(),
                    tiling=self._routed_tiling(int(x.shape[0])),
                )
        elif hs.gpu_loads:
            if stage_ev is not None:
                torch.cuda.current_stream(self.device).wait_event(stage_ev)
                hs.compute_staged(
                    pairs,
                    x=x,
                    layout=self._fused_layout(),
                    stage_buf=self._device_stage().buffer,
                    pairs_fn=self._pairs_fn(),
                    tiling=self._routed_tiling(int(x.shape[0])),
                )
            else:
                hs.collect(
                    pairs,
                    x=x,
                    layout=self._fused_layout(),
                    stage_buf=self._device_stage().buffer,
                    pairs_fn=self._pairs_fn(),
                    tiling=self._routed_tiling(int(x.shape[0])),
                )
        else:
            hs.collect(pairs)
        out = combine_cuda(pairs, None, index, folded)
        flag = hs.error_flag()
        if self._guard is not None and flag is not None:
            self._guard.check_flags(flag, "direct uva" if getattr(hs, "direct_uva", False) else "ram handshake")
        return out

    def _handshake_account(self, planned: bool, *, mark_guard: bool = True) -> None:
        """handshake の host の記帳（slot の guard の印・回数）。graph の再生の回も wrapper から呼ぶ。"""
        assert self._transfers is not None
        if mark_guard:
            self._transfers.mark_guard_all()
        if planned:
            self.graph_planned_calls += 1
        self.handshake_calls += 1

    def _ffn_parts(self, n: int, weights: Mapping[str, TensorHandle], cfg: Geometry, layer: int, *,
                   prefetch: bool, ahead: bool = False,
                   ) -> tuple[Callable[[Tensor], tuple[Tensor, Tensor, Tensor]], tuple[Any, ...], Callable[[bool], None]] | None:
        """E-H22: 検証 block の 1 層の FFN 側を区間の graph に入れるための 3 点（device の関数・graph の key・host の記帳）。

        関数は HC の mix → router の gate → 観測の mass → 層の routing（＋融合 routed の計画）→ worker への要求と GPU 段の融合 pair
        → 次の層の先読みの予測 → shared expert → worker の応答と combine → add → HC の combine。今の経路と同じ関数・同じ入力で値は同じ
        （worker の計算と重ねるため、routed に依らない計算を要求と応答の間に置く）。戻りは (h', logits, mass)。
        記帳（block の層の順・統計・slot の guard の印）は graph の外で、どの回（eager・capture・再生）も同じに行う（引数は
        「再生だけの回か」。再生の回は関数の中の host の数えが走らないので、ここで合わせる）。条件が合わなければ None。
        ahead（E-H23）: 検証 forward 全体の graph のために、全層の準備を先に行う（`verify_graph` の時）。
        """
        routing, graphs = self._dev_routing, self._graphs
        if (not (self.verify_graph if ahead else self.region_graphs) or graphs is None or routing is None or self.device.type != "cuda" or self._segment is None
                or not self.ram_handshake or self.route_trace is not None):
            return None
        if n > min(8, graphs.max_tokens, self.ram_tier_cpu_max_tokens):
            return None
        region_step = getattr(routing, "region_step", None)
        step = region_step(layer, ahead=ahead) if callable(region_step) else None
        if step is None:
            return None
        fn_route, layer_t, route_key = step
        hs = self._handshake_prepare(layer)
        guard = self._guard
        p = f"layers.{layer}."
        is_direct_uva = bool(getattr(hs, "direct_uva", False))
        hint = bool(prefetch) and layer + 1 < cfg.layers and bool(hs.loads_enabled) and not is_direct_uva
        tiered = bool(route_key[-1])
        # 先読みを読込みの規則と同じ形で選ぶ時（`RamHandshake.prefetch_rule`）に使う、次の層の常駐の印（device）と規則の値
        lru_resident = self._dev_routing.lru.resident
        pf_policy = self._dev_routing.policy
        pf_thr_raw = pf_policy.threshold_for(layer + 1) if layer + 1 < cfg.layers else pf_policy.threshold
        pf_threshold, pf_cap = float(np.float32(pf_thr_raw)), int(pf_policy.layer_cap)
        # E-H35a: prefetch_rule 有効時は L+1 に加えて L+2 の先読みも 1 回の hint へ相乗りさせ、NVMe 読込み遅れ（late）を圧縮する
        hint2 = hint and bool(self.prefetch_rule) and (layer + 2 < cfg.layers)
        pf_threshold2 = float(np.float32(pf_policy.threshold_for(layer + 2))) if hint2 else 0.0
        tier = self.tier_adaptive is not None and self._segment is not None
        if tier:
            self._tier_buffers()  # graph の外で確保（E-H24: 使用回数を graph の中で数える）
        if self.pcie_share > 0 and self.pcie_share_dma:
            self._device_stage()  # graph の外で既存 staging を確保（capture 内の確保を避ける）

        def body(a: Tensor) -> tuple[Tensor, Tensor, Tensor]:
            mixed_m, inj_m = self.hc_mix(a, weights, cfg, p + "mlp_hc.")
            logits = self.linear(mixed_m, weights, p + "mlp.gate.weight")
            out = fn_route(logits, layer_t)
            ids, rw = out[0], out[1]
            if tier:
                self._tier_count(ids, layer)
            plan = tuple(out[2:-1]) if tiered else tuple(out[2:])
            if guard is not None:
                guard.check(mixed_m, "routed input")
                guard.check(rw, "route weights")
            # worker への要求を先に出し、専用 stream での wait+UVA 転送と並行して
            # 先読み hint（L+1/L+2）・GPU 常駐 dp4a・observe_mass・shared expert を進める
            def _emit_hint() -> None:
                if hint:
                    extra_h = ([(layer + 2, self.linear(mixed_m, weights, f"layers.{layer + 2}.mlp.gate.weight"),
                                 lru_resident[layer + 2], pf_threshold2)] if hint2 else None)
                    hs.hint_next(layer + 1, self.linear(mixed_m, weights, f"layers.{layer + 1}.mlp.gate.weight"),
                                 resident=lru_resident[layer + 1], threshold=pf_threshold, cap=pf_cap, extra=extra_h)

            begun = self._handshake_begin(mixed_m, ids, rw, plan[:8], layer=layer, after_publish=_emit_hint if hint else None)
            mass = self.observe_mass(logits)
            shared = self.shared_expert(mixed_m, weights, p + "mlp.")
            moe = self.add(self._handshake_end(*begun), shared)
            return self.hc_combine(a, moe, inj_m, cfg), logits, mass

        def done(replayed: bool) -> None:
            if replayed:
                hs.calls += 1
                if hint:
                    hs.hints += 1
            routing.region_done(layer)
            self._handshake_account(True, mark_guard=not ahead)
            self.route_counts["two_tier"] += 1
            bucket = self.tier_by_rows["1" if n == 1 else "2-8"]
            bucket["calls"] += 1
            bucket["positions"] += n
            self.two_tier_plans["handshake"] = self.two_tier_plans.get("handshake", 0) + 1
            self.region_calls += 1

        return body, (route_key, hint, self.routed_gemv_max_tokens, bool(hs.prefetch_rule), float(hs.prefetch_scale),
                      int(hs.prefetch_top_k), int(hs.prefetch_max_rows), float(self.pcie_share), bool(self.routed_int8),
                      tier, self.tier_policy, is_direct_uva), done

    def _region_run(self, key: tuple[Any, ...], body: Callable[..., Any], inputs: tuple[Tensor, ...], *,
                    alias: tuple[int, ...] = (0,)) -> tuple[Any, bool]:
        """区間の graph を走らせ、(出力, 再生だけの回か) を返す（1 回目は eager、2 回目は capture）。

        alias の番号の入力（既定は先頭の residual stream。前の区間の出力か、その forward で使い終わる一時の値）は写しを作らない。
        """
        graphs = self._graphs
        assert graphs is not None
        replayed = graphs.captured(key, inputs)
        return graphs.run(key, body, inputs, alias=alias), replayed

    def ffn_region(self, h: TensorHandle, weights: Mapping[str, TensorHandle], cfg: Geometry, layer: int, *,
                   prefetch: bool) -> tuple[Tensor, Tensor, Tensor] | None:
        """E-H22（実験・既定 off、`region_graphs`）: 検証 block の 1 層の FFN 側を 1 つの graph で再生する（`_ffn_parts`）。

        層ごとの Python の発行（約 70 回）が graph の再生 1 回になる。戻りは (h', router の logits, 観測の mass)。条件が合わなければ
        None（executor は今の経路を使う）。
        """
        if not isinstance(h, Tensor):
            return None
        parts = self._ffn_parts(int(h.shape[0]), weights, cfg, layer, prefetch=prefetch)
        if parts is None:
            return None
        body, key, done = parts
        out, replayed = self._region_run(("ffn_region", layer, key), body, (h,))
        done(replayed)
        return out[0], out[1], out[2]

    def _gdn_parts(self, n: int, weights: Mapping[str, TensorHandle], state: StateHandle, cfg: Geometry, layer: int, *,
                   prefetch: bool, ahead: bool = False) -> tuple[Callable[..., tuple[Tensor, ...]], tuple[Tensor, Tensor], tuple[Any, ...],
                                                                 Callable[[tuple[Tensor, ...], bool], list[dict[str, object]]]] | None:
        """E-H22/E-H23: GDN の層の検証 block の 4 点（device の関数・状態の入力・key・記帳）。区間の graph と検証全体の graph で共用する。

        関数は (h, conv の文脈, 再帰の S) → (h', logits, mass, 行ごとの conv の文脈 n 個, 行ごとの S n 個)。記帳は関数の出力と
        「再生だけの回か」を受け、state を最後の行の状態にして、行ごとの状態（投機の採用で使う）を返す。条件が合わなければ None。
        """
        from vtrino_engine.backends.torch_device import gdn_fla

        kernels = self._gdn_kernels
        if kernels is None or self.hooks.resolve("gdn_fla") != "registered" or not self.gdn_rows_batched or cfg.eps != kernels.eps:
            return None
        parts = self._ffn_parts(n, weights, cfg, layer, prefetch=prefetch, ahead=ahead)
        if parts is None:
            return None
        ffn, key, done = parts
        st = check_state(state)
        channels = 2 * cfg.key_heads * cfg.key_dim + cfg.value_heads * cfg.value_dim
        ctx_key, s_key = f"gdn.{layer}.ctx", f"gdn.{layer}.S"
        cap_ptrs = self._gdn_cap_storages
        ctx_cur = st.data.get(ctx_key)
        s_cur = st.data.get(s_key)
        skip_ctx = ahead and isinstance(ctx_cur, Tensor) and int(ctx_cur.untyped_storage().data_ptr()) in cap_ptrs
        skip_s = ahead and isinstance(s_cur, Tensor) and int(s_cur.untyped_storage().data_ptr()) in cap_ptrs
        conv_ctx = gdn_fla._state_value(self, st, ctx_key, (channels, cfg.conv_width - 1), BF, skip_finite=skip_ctx)
        recur = gdn_fla._state_value(self, st, s_key, (cfg.value_heads, cfg.key_dim, cfg.value_dim), torch.float32, skip_finite=skip_s)
        p = f"layers.{layer}."
        zero_copy = (ahead and self.device.type == "cuda" and cfg.key_dim == 128
                     and cfg.value_dim % 32 == 0 and 1 <= n <= 16)
        if zero_copy:
            ctx_buf, s_buf = self._gdn_cap_buffer(
                layer, n, channels, cfg.conv_width, cfg.value_heads, cfg.key_dim, cfg.value_dim
            )
            cap_rows = self._gdn_cap_row_views(layer, n, ctx_buf, s_buf)
            key = (*key, int(ctx_buf.data_ptr()), int(s_buf.data_ptr()))

            def body(a: Tensor, c: Tensor, r: Tensor) -> tuple[Tensor, ...]:
                mixed_a, inj_a = self.hc_mix(a, weights, cfg, p + "attn_hc.")
                o, _rows = gdn_fla.gdn_core_capture(
                    self, kernels, self._finite(mixed_a, "gdn input"), weights, c, r, layer, cfg,
                    ctx_out=ctx_buf, s_out=s_buf,
                )
                h2, logits, mass = ffn(self.hc_combine(a, o, inj_a, cfg))
                return (h2, logits, mass)

            def finish(got: tuple[Tensor, ...], replayed: bool) -> list[dict[str, object]]:
                del got
                done(replayed)
                st.data[ctx_key] = ctx_buf[-1]
                st.data[s_key] = s_buf[-1]
                st.conversation_writes += 1
                return cap_rows

            setattr(finish, "_zero_copy", True)  # noqa: B010
        else:
            def body(a: Tensor, c: Tensor, r: Tensor) -> tuple[Tensor, ...]:
                mixed_a, inj_a = self.hc_mix(a, weights, cfg, p + "attn_hc.")
                o, rows = gdn_fla.gdn_core_capture(self, kernels, self._finite(mixed_a, "gdn input"), weights, c, r, layer, cfg)
                h2, logits, mass = ffn(self.hc_combine(a, o, inj_a, cfg))
                return (h2, logits, mass, *[cs for cs, _ in rows], *[ss for _, ss in rows])

            def finish(got: tuple[Tensor, ...], replayed: bool) -> list[dict[str, object]]:
                done(replayed)
                ctxs, ss = got[3:3 + n], got[3 + n:3 + 2 * n]
                st.data[ctx_key] = ctxs[-1].clone()
                st.data[s_key] = ss[-1].clone()
                st.conversation_writes += 1
                return [{ctx_key: c, s_key: r} for c, r in zip(ctxs, ss, strict=True)]

        kernels.check()  # binding の検査（graph の再生では FLA の Python 側を通らないため、ここで毎回）
        return body, (conv_ctx, recur), key, finish

    def gdn_layer_region(self, h: TensorHandle, weights: Mapping[str, TensorHandle], state: StateHandle, cfg: Geometry, layer: int, *,
                         prefetch: bool) -> tuple[Tensor, Tensor, Tensor, list[dict[str, object]]] | None:
        """E-H22（実験・既定 off、`region_graphs`）: GDN の層の検証 block（状態の切替えつき）を 1 つの graph で再生する。

        区間は HC の mix → 行ごとの GDN（`gdn_core_capture`、`gdn_rows_capture` の graph の経路と同じ式）→ HC の combine → FFN 側
        （`_ffn_parts`）。状態（conv の文脈・再帰の S）は graph の入力へ写し、行ごとの状態は static な出力（投機の採用で写してから次の
        forward に入る。`gdn_rows_capture` と同じ扱い）。戻りは (h', logits, mass, 行ごとの状態)。条件が合わなければ None。
        """
        if not isinstance(h, Tensor):
            return None
        parts = self._gdn_parts(int(h.shape[0]), weights, state, cfg, layer, prefetch=prefetch)
        if parts is None:
            return None
        body, (conv_ctx, recur), key, finish = parts
        got, replayed = self._region_run(("gdn_layer_region", layer, key), body, (h, conv_ctx, recur))
        rows = finish(got, replayed)
        return got[0], got[1], got[2], rows

    def qsa_layer_region(self, h: TensorHandle, weights: Mapping[str, TensorHandle], state: StateHandle, cfg: Geometry, layer: int,
                         positions: tuple[int, ...], *, k_scale: float, prefetch: bool) -> tuple[Tensor, Tensor, Tensor] | None:
        """E-H22（実験・既定 off、`region_graphs`）: QSA の層の検証 block を 2 つの graph と、その間の indexer の score で計算する。

        前半の graph: HC の mix → 射影・KV の追記・indexer の射影と norm・group と ring の書込み（`QSARegion.pre`）。
        graph の外: indexer の score と並べ替え（行数が位置で変わる行列の積。今の経路と同じ形で、値を変えない）。
        後半の graph: 選択 ID の組立て・KV の gather・attention（`QSARegion.post`）→ o_proj → HC の combine → FFN 側（`_ffn_parts`）。
        graph の key は start の位相（mod 4）と KV の buffer の世代。buffer を伸ばした時は古い graph を捨てる。
        戻りは (h', logits, mass)。条件が合わなければ None（文脈が短く選択の数が位置で変わる間は今の経路）。
        """
        qsa, graphs = self._qsa, self._graphs
        if qsa is None or graphs is None or not isinstance(h, Tensor) or self.hooks.resolve("qsa_triton") == "registered":
            return None
        parts = self._ffn_parts(int(h.shape[0]), weights, cfg, layer, prefetch=prefetch)
        if parts is None:
            return None
        plan = qsa.region_plan(state, layer, positions, cfg, k_scale=k_scale)
        if plan is None:
            return None
        ffn, key, done = parts
        p = f"layers.{layer}."
        if self._qsa_region_storage.get(layer) != plan.storage:
            graphs.drop(lambda k: isinstance(k, tuple) and len(k) > 1 and k[0] in ("qsa_pre", "qsa_post") and k[1] == layer)
            self._qsa_region_storage[layer] = plan.storage

        def body_pre(a: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
            mixed_a, inj_a = self.hc_mix(a, weights, cfg, p + "attn_hc.")
            return (*plan.pre(mixed_a, weights), inj_a)

        def body_post(a: Tensor, q: Tensor, gate: Tensor, order: Tensor, inj_a: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
            out = self.linear(plan.post(q, gate, order), weights, p + "self_attn.o_proj.weight")
            return ffn(self.hc_combine(a, out, inj_a, cfg))

        (q, gate, q32, inj), _ = self._region_run(("qsa_pre", layer, plan.key_pre), body_pre, (h,))
        order = plan.score(q32)
        inputs = (h, q, gate, order) if inj is None else (h, q, gate, order, inj)
        got, replayed = self._region_run(("qsa_post", layer, plan.key_post, key), body_post, inputs, alias=tuple(range(len(inputs))))
        plan.done()
        done(replayed)
        return got[0], got[1], got[2]

    def verify_whole(self, h0: TensorHandle, tokens: tuple[int, ...], positions: tuple[int, ...], weights: Mapping[str, TensorHandle],
                     state: StateHandle, cfg: Geometry, *, prefetch: bool, taps: tuple[int, ...], last_only: bool,
                     k_scales: Mapping[int, float]) -> WholeVerify | None:
        """E-H23: `_verify_whole` を呼び、flag が on なのに使えなかった回を数える（`verify_whole_misses`。黙って戻さない記録）。"""
        got = self._verify_whole(h0, tokens, positions, weights, state, cfg, prefetch=prefetch, taps=taps, last_only=last_only,
                                 k_scales=k_scales)
        if got is None and self.verify_graph:
            self.verify_whole_misses += 1
        return got

    def _whole_replay_meta(self, n: int, last_only: bool, tap_set: tuple[int, ...], prefetch: bool,
                           weights: Mapping[str, TensorHandle], cfg: Geometry, storages: tuple[int, ...],
                           k_scales: Mapping[int, float]) -> tuple[Any, ...] | None:
        """Direct-UVA 時の `verify_whole` 高速再生キャッシュの照合キーを O(1) で組み立てる。"""
        hs = self._handshake
        routing = self._dev_routing
        transfers = self._transfers
        if (hs is None or not getattr(hs, "direct_uva", False) or routing is None or transfers is None
                or routing._block is None or routing._dblock is None or not self.ram_handshake
                or self._segment is None or self.route_trace is not None):
            return None
        db = routing._dblock
        standin_ptr = int(routing._gpu_standin_layers.data_ptr()) if routing._gpu_standin_layers is not None else 0
        route_key = (
            db.size, db.semantics, db.count_forced_in_used, routing._tiers,
            routing._gpu_standin_rank, standin_ptr,
        )
        tier = self.tier_adaptive is not None and self._segment is not None
        qsa_scales = tuple(k_scales[lay] for lay in range(cfg.layers) if cfg.is_qsa(lay) and lay in k_scales)
        return (
            n, last_only, tap_set, bool(prefetch), id(weights), id(hs), id(transfers), cfg, route_key,
            self.routed_gemv_max_tokens, bool(hs.prefetch_rule), float(hs.prefetch_scale),
            int(hs.prefetch_top_k), int(hs.prefetch_max_rows), float(self.pcie_share), bool(self.routed_int8),
            tier, self.tier_policy, self._gdn_cap_ver, storages, qsa_scales,
        )

    def _try_verify_whole_fast(self, h0: Tensor, tokens: tuple[int, ...], positions: tuple[int, ...],
                               weights: Mapping[str, TensorHandle], st: RefState, cfg: Geometry, *,
                               prefetch: bool, tap_set: tuple[int, ...], last_only: bool,
                               k_scales: Mapping[int, float]) -> WholeVerify | None:
        """Direct-UVA ＋ capture 済み `verify_whole` の高速再生経路。

        48 層分の `_ffn_parts` / `region_step` / `_gdn_parts` / `qsa.region_plan` のクロージャ生成と
        重複検査（`settle_retier`・`_refresh_slot_globals`・`kernels.check`・`_region_ctx`）を
        block あたり 1 回へ集約し、約 12〜14 ms/step の CPU 準備時間を削減する（未一致時は通常経路へフォールバック）。
        """
        graphs = self._graphs
        qsa = self._qsa
        routing = self._dev_routing
        transfers = self._transfers
        hs = self._handshake
        kernels = self._gdn_kernels
        n = len(tokens)
        if (graphs is None or qsa is None or routing is None or transfers is None or hs is None or kernels is None
                or not getattr(hs, "direct_uva", False) or graphs._capturing or graphs.suspended
                or not self.ram_handshake or self._segment is None or self.route_trace is not None
                or not self.gdn_rows_batched or self.hooks.resolve("gdn_fla") != "registered"
                or cfg.eps != kernels.eps or qsa.batched_decode or n > min(8, graphs.max_tokens, self.ram_tier_cpu_max_tokens)
                or cfg.key_dim != 128 or cfg.value_dim % 32 != 0 or not 1 <= n <= 16):
            return None
        block, db = routing._block, routing._dblock
        if (block is None or db is None or routing.defer_loads is None or routing._plan_fn is None
                or routing.optimistic_now or routing._pending or block.layers_done != 0):
            return None
        start = positions[0]
        c = st.cfg
        if positions != tuple(range(start, start + n)) or start + n > c.max_tokens:
            return None
        if any(type(t) is not int or not 0 <= t < cfg.vocab for t in tokens):
            raise ValueError("invalid PLE token")

        transfers.settle_retier()
        if transfers.row_table is not None:
            self._refresh_slot_globals()
        if self._hs_block is not block:
            self._hs_block = block

        qsa_info: list[tuple[int, Any, Any, float]] = []
        storages_list: list[int] = []
        for layer in range(cfg.layers):
            if not cfg.is_qsa(layer):
                continue
            ks = k_scales.get(layer)
            if ks is None:
                return None
            view = qsa.view(st, layer, c)
            if view.kv_len != start or view.idx_len != start or view.scale != ks:
                return None
            bufs = qsa._ensure(layer, c, start + n, view)
            if int(bufs.groups.shape[0]) - 1 < cfg.block_budget:
                return None
            qsa_info.append((layer, view, bufs, ks))
            storages_list.append(bufs.storage)
        storages = tuple(storages_list)
        if self._whole_storage != storages:
            return None

        meta_sig = self._whole_replay_meta(n, last_only, tap_set, prefetch, weights, cfg, storages, k_scales)
        if meta_sig is None:
            return None
        graph_key = self._whole_replay_cache.get(meta_sig)
        if graph_key is None:
            return None

        span = (cfg.ple_conv - 1) * cfg.ngram_size
        channels = 2 * cfg.key_heads * cfg.key_dim + cfg.value_heads * cfg.value_dim
        ctx_shape = (channels, cfg.conv_width - 1)
        s_shape = (cfg.value_heads, cfg.key_dim, cfg.value_dim)
        ple_shape = (span, cfg.streams * cfg.hidden)
        dev = self.device
        cap_ptrs = self._gdn_cap_storages
        inputs: list[Tensor] = [h0]
        ple_records: list[tuple[int, list[list[int]], str, str]] = []
        gdn_layers: list[int] = []
        for layer in range(cfg.layers):
            if layer in cfg.ple_layers:
                table = weights[f"layers.{layer}.ple.table"]
                hist_key, conv_key = f"ngram.{layer}.history", f"ple.{layer}.conv"
                history = list(cast(list[int], st.data.get(hist_key, [cfg.eos] * (cfg.ngram_size - 1))))
                ids_rows: list[list[int]] = []
                hists: list[list[int]] = []
                for t in tokens:
                    rows_t, history = ngram_row_ids(cfg, (t,), history)
                    ids_rows.extend(rows_t)
                    hists.append(list(history))
                rows_dev = self.host_rows(table, torch.tensor(ids_rows, dtype=torch.int64).reshape(-1), "ple table")
                ctx = self._state(st, conv_key, ple_shape, BF)
                inputs.extend((rows_dev, ctx))
                ple_records.append((layer, hists, hist_key, conv_key))
            if not cfg.is_qsa(layer):
                ctx_key, s_key = f"gdn.{layer}.ctx", f"gdn.{layer}.S"
                c_val = st.data.get(ctx_key)
                r_val = st.data.get(s_key)
                if (not isinstance(c_val, Tensor) or not isinstance(r_val, Tensor)
                        or tuple(c_val.shape) != ctx_shape or c_val.dtype != BF or c_val.device != dev
                        or tuple(r_val.shape) != s_shape or r_val.dtype != torch.float32 or r_val.device != dev
                        or layer not in self._gdn_cap_bufs):
                    return None
                if int(c_val.untyped_storage().data_ptr()) not in cap_ptrs:
                    c_val = self._finite(c_val, ctx_key)
                if int(r_val.untyped_storage().data_ptr()) not in cap_ptrs:
                    r_val = self._finite(r_val, s_key)
                inputs.extend((c_val, r_val))
                gdn_layers.append(layer)

        ins = tuple(inputs)
        if not graphs.captured(graph_key, ins):
            self._whole_replay_cache.pop(meta_sig, None)
            return None

        qsa._region_ctx(positions, cfg.block_budget)
        kernels.check()

        def _unexpected(*_args: Tensor) -> tuple[Tensor, ...]:
            raise BlockError("BLOCK verify_whole fast replay unexpectedly invoked capture body")

        got = graphs.run(graph_key, _unexpected, ins, alias=(0,), share=("verify_whole", n, last_only, tap_set))
        self.verify_whole_calls += 1

        logits_final = got[0].clone()
        at = 1
        tap_map: dict[int, Tensor] = {}
        for layer in tap_set:
            tap_map[layer] = got[at].clone()
            at += 1
        layer_out = got[at:at + 2 * cfg.layers]
        extra = got[at + 2 * cfg.layers:]

        captures: dict[tuple[str, int], list[dict[str, object]]] = {}
        ei = 0
        for layer, hists, hist_key, conv_key in ple_records:
            ctxs = extra[ei:ei + n]
            ei += n
            st.data[hist_key] = list(hists[-1])
            st.data[conv_key] = ctxs[-1].clone()
            st.conversation_writes += 2
            captures[("ple", layer)] = [{conv_key: ct, hist_key: list(hh)} for ct, hh in zip(ctxs, hists, strict=True)]

        for layer, view, bufs, ks in qsa_info:
            bufs.record("kv", start, start + n)
            bufs.record("idx", start, start + n)
            st.data[f"qsa.{layer}"] = QSAView(bufs, view.epoch, start + n, start + n, ks, True, True)

        for layer in gdn_layers:
            ctx_buf, s_buf = self._gdn_cap_bufs[layer]
            st.data[f"gdn.{layer}.ctx"] = ctx_buf[n - 1]
            st.data[f"gdn.{layer}.S"] = s_buf[n - 1]
            st.conversation_writes += 1
            captures[("gdn", layer)] = self._gdn_cap_row_views(layer, n, ctx_buf[:n], s_buf[:n])

        observe = [(layer, layer_out[2 * layer + 1], layer_out[2 * layer]) for layer in range(cfg.layers)]

        n_layers = cfg.layers
        hs.calls += n_layers
        block.layers_done += n_layers
        routing._plan = None
        routing.layer_tiers = None
        routing.route_steps["graph"] += n_layers
        db.host_loads = True
        self.graph_planned_calls += n_layers
        self.handshake_calls += n_layers
        self.route_counts["two_tier"] += n_layers
        bucket = self.tier_by_rows["1" if n == 1 else "2-8"]
        bucket["calls"] += n_layers
        bucket["positions"] += n * n_layers
        self.two_tier_plans["handshake"] = self.two_tier_plans.get("handshake", 0) + n_layers
        self.region_calls += n_layers
        self.region_calls_fast = getattr(self, "region_calls_fast", 0) + 1
        transfers.mark_guard_all()
        return WholeVerify(logits=logits_final, taps=tap_map, observe=observe, captures=captures)

    def _verify_whole(self, h0: TensorHandle, tokens: tuple[int, ...], positions: tuple[int, ...], weights: Mapping[str, TensorHandle],
                      state: StateHandle, cfg: Geometry, *, prefetch: bool, taps: tuple[int, ...], last_only: bool,
                      k_scales: Mapping[int, float]) -> WholeVerify | None:
        """E-H23（既定 off、`verify_graph`）: 検証 forward 全体（48 層・final の HC・lm_head）を 1 つの CUDA graph で再生する。

        手順は「全層の host の準備 → graph の再生 1 回 → 全層の host の記帳（層の順）」。層の中身は区間の経路と同じ部品
        （PLE は `ple_core`、GDN は `_gdn_parts`、QSA は `region_plan(static=True)`、FFN 側は `_ffn_parts`）。QSA の score と
        attention は static な形で、値は区間の経路と bit 一致しない（2026-12-07 のユーザー決定で品質で判定する）。
        h0 は HC の展開まで済んだ入力（embedding は host の token を引くので graph の外）。戻りの観測・状態は層の順。
        条件が合わなければ None（何も記帳していない。executor は今の経路を使う）。
        """
        graphs = self._graphs
        n = len(tokens)
        if (not self.verify_graph or graphs is None or not isinstance(h0, Tensor) or self.device.type != "cuda"
                or not 2 <= n <= graphs.max_tokens or len(positions) != n):
            return None
        qsa = self._qsa
        if qsa is None or self.hooks.resolve("qsa_triton") == "registered":
            return None
        st = check_state(state)
        tap_set = tuple(sorted(taps))
        if self._whole_replay_cache:
            fast = self._try_verify_whole_fast(
                h0, tokens, positions, weights, st, cfg,
                prefetch=prefetch, tap_set=tap_set, last_only=last_only, k_scales=k_scales,
            )
            if fast is not None:
                return fast
        span = (cfg.ple_conv - 1) * cfg.ngram_size
        steps: list[tuple[str, int, Any]] = []
        inputs: list[Tensor] = [h0]
        keys: list[Any] = []
        storages: list[int] = []
        # --- 1. 全層の準備（host）。どれかの層が条件に合わなければ、記帳せずに None
        for layer in range(cfg.layers):
            if layer in cfg.ple_layers:
                table = weights[f"layers.{layer}.ple.table"]
                if any(type(t) is not int or not 0 <= t < cfg.vocab for t in tokens):
                    raise ValueError("invalid PLE token")
                hist_key, conv_key = f"ngram.{layer}.history", f"ple.{layer}.conv"
                history = list(cast(list[int], st.data.get(hist_key, [cfg.eos] * (cfg.ngram_size - 1))))
                ids_rows: list[list[int]] = []
                hists: list[list[int]] = []
                for t in tokens:
                    rows_t, history = ngram_row_ids(cfg, (t,), history)
                    ids_rows.extend(rows_t)
                    hists.append(list(history))
                heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram
                rows_dev = self.host_rows(table, torch.tensor(ids_rows, dtype=torch.int64).reshape(-1), "ple table")
                ctx = self._state(st, conv_key, (span, cfg.streams * cfg.hidden), BF)
                steps.append(("ple", layer, (len(inputs), heads, hists, hist_key, conv_key)))
                inputs.extend((rows_dev, ctx))
                keys.append(("ple", layer))
            if cfg.is_qsa(layer):
                if layer not in k_scales:
                    return None
                plan = qsa.region_plan(state, layer, positions, cfg, k_scale=k_scales[layer], static=True)
                if plan is None:
                    return None
                ffn_parts = self._ffn_parts(n, weights, cfg, layer, prefetch=prefetch, ahead=True)
                if ffn_parts is None:
                    return None
                steps.append(("qsa", layer, (plan, ffn_parts)))
                keys.append(("qsa", layer, plan.key_pre, ffn_parts[1]))
                storages.append(plan.storage)
            else:
                gdn = self._gdn_parts(n, weights, state, cfg, layer, prefetch=prefetch, ahead=True)
                if gdn is None:
                    return None
                steps.append(("gdn", layer, (gdn, len(inputs))))
                inputs.extend(gdn[1])
                keys.append(("gdn", layer, gdn[2]))
        # KV の容量を伸ばした（buffer の address が変わった）時は、古い address を焼き込んだ graph を捨てる
        if self._whole_storage != tuple(storages):
            graphs.drop(lambda k: isinstance(k, tuple) and len(k) > 0 and k[0] == "verify_whole")
            self._whole_replay_cache.clear()
            self._whole_storage = tuple(storages)

        def body(*xs: Tensor) -> tuple[Tensor, ...]:
            h = self._finite(xs[0], "verify_whole input")
            outs_layers: list[Tensor] = []
            extra: list[Tensor] = []
            tap_out: list[Tensor] = []
            # E-H33: verify_whole 内の約 1,200 回の中間 check を出入口＋kernel 内 check_flags（hc_triton・router・handshake）
            # へ集約し、CUDA graph 内の微小 kernel を削減する（数値・有限検査の保証は同じ）。
            guard = self._guard
            with guard.defer_checks() if guard is not None else nullcontext():
                for kind, layer, info in steps:
                    if kind == "ple":
                        at, _heads, _hists, _hk, _ck = info
                        rows_all, c = xs[at], xs[at + 1]
                        h, ple_ctxs = self.ple_core_capture(h, rows_all, c, weights, layer, cfg)
                        extra.extend(ple_ctxs)
                        continue
                    if kind == "qsa":
                        plan, (ffn, _key, _done) = info
                        p = f"layers.{layer}."
                        mixed_a, inj_a = self.hc_mix(h, weights, cfg, p + "attn_hc.")
                        q, gate, q32 = plan.pre(mixed_a, weights)
                        order = plan.score(q32)
                        attn = self.linear(plan.post(q, gate, order), weights, p + "self_attn.o_proj.weight")
                        h, logits, mass = ffn(self.hc_combine(h, attn, inj_a, cfg))
                    else:
                        (gbody, _ins, _key, _finish), at = info
                        got = gbody(h, xs[at], xs[at + 1])
                        h, logits, mass = got[0], got[1], got[2]
                        if len(got) > 3:
                            extra.extend(got[3:])
                    outs_layers.extend((logits, mass))
                    if layer in tap_set:
                        tap_out.append(self.hc_mean(h, cfg))
                final, _ = self.hc_mix(h, weights, cfg, "final_hc.", final=True)
                if last_only:
                    final = final[n - 1:n]
                logits_out = self.linear(final, weights, "lm_head.weight")
            self._finite(h, "verify_whole h")
            self._finite(logits_out, "verify_whole logits")
            return (logits_out, *tap_out, *outs_layers, *extra)

        key = ("verify_whole", n, last_only, tap_set, tuple(keys), tuple(storages))
        ins = tuple(inputs)
        replayed = graphs.captured(key, ins)
        got = graphs.run(key, body, ins, alias=(0,), share=("verify_whole", n, last_only, tap_set))
        self.verify_whole_calls += 1
        if (graphs.captured(key, ins)
                and all(getattr(info[0][3], "_zero_copy", False) for kind, _l, info in steps if kind == "gdn")):
            meta_sig = self._whole_replay_meta(n, last_only, tap_set, prefetch, weights, cfg, tuple(storages), k_scales)
            if meta_sig is not None:
                self._whole_replay_cache[meta_sig] = key
        # --- 3. 記帳（層の順）。出力は同じ share の次の再生で上書きされるので、状態は写す（install_state も clone する）
        # logits と tap は forward の後も使われうる（SpecRound・草案）ので、同じ share の次の再生で上書きされないよう写す（約 2MB）
        logits_final = got[0].clone()
        at = 1
        tap_map: dict[int, Tensor] = {}
        for layer in tap_set:
            tap_map[layer] = got[at].clone()
            at += 1
        layer_out = got[at:at + 2 * sum(1 for kind, _l, _i in steps if kind != "ple")]
        extra = got[at + len(layer_out):]
        observe: list[tuple[int, Tensor, Tensor]] = []
        captures: dict[tuple[str, int], list[dict[str, object]]] = {}
        li = 0
        ei = 0
        for kind, layer, info in steps:
            if kind == "ple":
                _at, _heads, hists, hist_key, conv_key = info
                ctxs = extra[ei:ei + n]
                ei += n
                st.data[hist_key] = list(hists[-1])
                st.data[conv_key] = ctxs[-1].clone()
                st.conversation_writes += 2
                captures[("ple", layer)] = [{conv_key: c, hist_key: list(hh)} for c, hh in zip(ctxs, hists, strict=True)]
                continue
            logits, mass = layer_out[li], layer_out[li + 1]
            li += 2
            if kind == "qsa":
                plan, (_ffn, _key, done) = info
                plan.done()
                done(replayed)
            else:
                (_gbody, _ins, _key, finish), _at = info
                if getattr(finish, "_zero_copy", False):
                    rows = finish((h0, logits, mass), replayed)
                else:
                    rows = finish((h0, logits, mass, *extra[ei:ei + 2 * n]), replayed)  # 先頭 3 つは finish が読まない（h' の位置）
                    ei += 2 * n
                captures[("gdn", layer)] = rows
            observe.append((layer, mass, logits))
        if self._transfers is not None:
            self._transfers.mark_guard_all()
        return WholeVerify(logits=logits_final, taps=tap_map, observe=observe, captures=captures)

    def attach_handshake(self) -> None:
        """E-H21: handshake の worker を作る（ram_handshake の時。読込みも worker が行い、device routing の層ごとの読出しをなくす）。"""
        from vtrino_engine.backends.torch_device.ram_handshake import RamHandshake

        if not self.ram_handshake or self._handshake is not None:
            return
        if self._segment is None or self._dev_routing is None or not isinstance(self._resident, SourceDynamicResident):
            raise BlockError("BLOCK ram_handshake needs the two-tier cache, device routing and file-backed experts")
        resident = self._resident
        layout = self._fused_layout()
        loads = self.ram_handshake_loads
        use_gpu_loads = bool(self.hs_gpu_loads and loads and self.device.type == "cuda" and not self.expert_mmap)
        if use_gpu_loads:
            # CUDA Graph capture 前に VRAM staging バッファを確保しておく
            self._device_stage()
        if self.direct_uva is True:
            if not use_gpu_loads:
                raise BlockError("BLOCK --direct-uva needs CUDA, --ram-handshake-loads, --routed-int8 and hs_gpu_loads")
            if self.pcie_share > 0.0:
                raise BlockError("BLOCK --direct-uva cannot be combined with --pcie-share")
        want_direct = (self.direct_uva is True) or (self.direct_uva is None and use_gpu_loads and self.pcie_share == 0.0)
        if want_direct:
            from vtrino_engine.backends.torch_device.direct_uva import DirectUvaHandshake, DirectUvaUnavailable

            try:
                self._handshake = DirectUvaHandshake.open(
                    self.device,
                    layers=self._segment.shape[0],
                    layout=layout,
                    source=resident.source,
                    pool_size=resident.reserve_slots,
                    expert_bytes=resident.expert_bytes,
                    max_rows=8,
                )
                if self._transfers is not None:
                    self._transfers._direct_ptr_fn = self._handshake.shared.host_ptr
                resident._direct_view_fn = self._handshake.shared.view
            except DirectUvaUnavailable as exc:
                if self.direct_uva is True:
                    raise BlockError(f"BLOCK direct_uva unavailable: {exc}") from exc
                print(f"vtrino serve: direct_uva unavailable ({exc}); falling back to RamHandshake", file=sys.stderr)
                self._handshake = None
        if self._handshake is None:
            self._handshake = RamHandshake(self.device, layers=self._segment.shape[0], layout=native_layout(layout), max_rows=8,
                                           moe=self._cpu_moe, source=resident.source if loads else None,
                                           pool_size=resident.reserve_slots if loads else 0,
                                           expert_bytes=resident.expert_bytes if loads else 0,
                                           expert_mmap=bool(loads and self.expert_mmap),
                                           gpu_loads=use_gpu_loads)
            self._handshake.prefetch_rule = bool(self.prefetch_rule)
            self._handshake.prefetch_top_k = int(self.prefetch_top_k)
            self._handshake.prefetch_max_rows = int(self.prefetch_max_rows)
            self._handshake.prefetch_scale = float(self.prefetch_scale)
            self._handshake.moe.set_int8(bool(self.routed_int8))
        if loads:
            self._dev_routing.defer_loads = self._handshake

    def _routed_tiling(self, n: int) -> Any:
        """融合 routed kernel の分割と精度。既定は従来（FP32 の ieee、decode 向けの BN=16）。

        E-H19（実験・既定 off、`routed_prefill_bf16`）: ROUTED_BF16_MIN_ROWS 行以上（prefill）は BF16 の tensor core（tl.dot の
        被演算子は BF16 で厳密、FP32 で加算）と大きい tile。加算の順だけが変わり、値は bit 一致しない。
        """
        from vtrino_engine.backends.torch_device.fused_routed_triton import DEFAULT_TILING, FORM_DOT, PREC_BF16, Tiling

        if self.routed_prefill_bf16 and n >= ROUTED_BF16_MIN_ROWS:
            return Tiling(bn=64, bk=64, warps=4, prec=PREC_BF16, form=FORM_DOT)
        if n <= self.routed_gemv_max_tokens:
            # E-H21（実験・既定 1＝従来）: 少ない token 数は pair 単位の GEMV 形（3060 で 4 token 1.6 倍。加算の順が違うので値は bit 一致しない）
            from vtrino_engine.backends.torch_device.fused_routed_triton import FORM_GEMV

            return Tiling(form=FORM_GEMV)
        return DEFAULT_TILING

    def _pairs_into(self, pairs: Tensor, x: Tensor, sub: Plan, layout: Layout, rows: Tensor) -> None:
        """部分計画（一方の段）の pair の down 出力を pair 表の同じ行へ書く。CUDA は融合 kernel、CPU は同じ式の torch の模倣。"""
        if self.device.type == "cuda":
            if self.routed_prefill_bf16 and int(x.shape[0]) >= ROUTED_BF16_MIN_ROWS:
                from vtrino_engine.backends.torch_device.fused_routed_int8 import prefill_routed_cublas_cuda

                if prefill_routed_cublas_cuda(x, sub, layout, rows, pairs):
                    return
            fused_pairs_cuda(x, sub, layout, rows, _globals_of_rows(rows, layout), make_device_index(sub, self.device),
                             self._routed_tiling(int(x.shape[0])), out=pairs)
            return
        got = emulate_pairs(x, sub, layout, rows, self.device)
        live = torch.tensor([p for p in sub.row_pair if p >= 0], dtype=torch.int64, device=self.device)
        pairs[live] = got[live]

    def _host_bytes(self, layer: int, expert: int) -> np.ndarray:
        """RAM 段の expert の host の bytes（常駐か予備）。host に無い（GPU 段）なら BLOCK（黙ってゼロを読まない）。"""
        assert isinstance(self._resident, SourceDynamicResident)
        raw = self._resident.get(layer, expert)
        if not isinstance(raw, np.ndarray):
            raise BlockError(f"BLOCK RAM-tier expert bytes are not on the host (layer={layer} expert={expert})")
        return raw

    def _cpu_ram_pairs(self, pairs: Tensor, x_host: Tensor, plan: Plan, layout: Layout, ram: list[int], *, layer: int) -> None:
        """RAM 段の pair の down 出力を CPU で計算し、pair 表へ送る（C kernel か、同じ式の torch の模倣）。"""
        n = len(plan.token_slots)
        start, tok, pair = assignments_of(plan, ram)
        if self.ram_tier_kernel == "native":
            moe = self._cpu_moe if self._cpu_moe is not None else NativeMoE.shared(threads=None)
            moe.set_int8(bool(self.routed_int8))
            raws = [self._host_bytes(layer, e) for e in ram]  # 計算の間、bytes を生かしておく
            bases = np.array([r.ctypes.data for r in raws], dtype=np.uint64)
            t0 = time.perf_counter()
            host = moe.routed_pairs_raw(x_host, bases, start, tok, pair, native_layout(layout), pairs=n * TOP_K)
            stats = self.ram_tier_kernel_stats
            stats["calls"] += 1
            stats["experts"] += len(ram)
            stats["bytes"] += sum(int(r.nbytes) for r in raws)
            stats["seconds"] += time.perf_counter() - t0
            values = torch.from_numpy(host[pair]).to(BF)  # bf16 の値（C kernel が丸め済み。変換は厳密）
            del raws
        else:
            sub = subset_plan(plan, ram)
            rows = torch.stack([torch.from_numpy(self._host_bytes(layer, e)) for e in sub.experts])
            values = emulate_pairs(x_host, sub, layout, rows, torch.device("cpu"))[torch.from_numpy(pair.astype(np.int64))]
        self.read_counts["cpu_host_reads"] += len(ram)
        index = torch.from_numpy(pair.astype(np.int64))
        if self.device.type == "cuda":
            staged = self._pinned_ram(values)
            index_d = index.to(self.device, non_blocking=True)
            pairs.index_copy_(0, index_d, staged.to(self.device, non_blocking=True))
            event = torch.cuda.Event()  # type: ignore[no-untyped-call]
            event.record(torch.cuda.current_stream(self.device))
            self._ram_event = event
        else:
            pairs[index] = values

    def _pinned_ram(self, values: Tensor) -> Tensor:
        """RAM 段の pair の値を pinned の常駐 buffer へ詰める（直前の copy の完了を待ってから上書きする）。"""
        if self._ram_event is not None:
            self._ram_event.synchronize()
        cached = self._ram_pinned
        need = int(values.shape[0])
        if cached is None or cached.shape[0] < need or cached.shape[1] != values.shape[1]:
            cached = torch.empty((max(need, TOP_K * 8), int(values.shape[1])), dtype=BF, pin_memory=True)
            self._ram_pinned = cached
        view = cached[:need]
        view.copy_(values)
        return view

    def observe_mass(self, logits: TensorHandle) -> Tensor:
        """D2 / E-H39f: CUDA の E=512 (1<=N<=16) は 1 カーネル融合、大 E (>=64) は FP32 top-10 + FP64 softmax で高速化。"""
        a = self._finite(logits, "observe")
        if a.device.type == "cuda" and a.ndim == 2:
            if a.dtype == BF and int(a.shape[1]) == 512 and 1 <= int(a.shape[0]) <= 16:
                from vtrino_engine.backends.torch_device.fused_routed_int8 import observe_mass_e512_cuda

                fast = observe_mass_e512_cuda(a)
                if fast is not None:
                    return fast
            if int(a.shape[1]) >= 64:
                top_vals, top = torch.topk(a.float(), k=10, dim=-1, largest=True, sorted=True)
                out = torch.zeros((int(a.shape[0]), int(a.shape[1])), dtype=torch.float64, device=a.device)
                return out.scatter(1, top, torch.softmax(top_vals.double(), dim=-1))
        return super().observe_mass(logits)

    def observe_stack_host_array(self, masses: list[Tensor]) -> np.ndarray:
        """E-H36b: 全層分の observe_mass `[L, N, E]` (FP64) を pinned staging 経由で 1 回の連続 numpy 配列として取り出す。"""
        if not masses:
            return np.empty((0, 0, 0), dtype=np.float64)
        stacked = torch.stack(masses).detach()
        if self.device.type == "cuda":
            shape = tuple(int(x) for x in stacked.shape)
            pin = getattr(self, "_obs_pin", None)
            if pin is None or tuple(int(x) for x in pin.shape) != shape:
                pin = torch.empty(shape, dtype=torch.float64, pin_memory=True)
                self._obs_pin = pin
            pin.copy_(stacked)
            arr: np.ndarray = pin.numpy()
            return arr
        out_arr: np.ndarray = stacked.to("cpu").numpy()
        return out_arr

    def observe_mass_sum(self, logits: TensorHandle) -> Tensor:
        """B8: P2T の観測を device 上で [1, E] の FP64 へ集計する（prefill の 330MB D2H と 512 列 FP64 argsort をなくす）。

        上位 10 の softmax（FP64）を `[1, E]` の FP64 配列へ `index_add_` で直接合算する（`[N, E]` の中間を作らず、
        forward 末の D2H は 48 層 × 512 × 8B = 192KB だけ）。加算順と同点時の順序が `observe_mass` とわずかに異なり得る。
        """
        a = self._finite(logits, "observe")
        if a.ndim != 2 or a.shape[1] < 10:
            raise ValueError("observe requires [N,E] with E>=10")
        top_vals, top_idx = torch.topk(a.float(), k=10, dim=-1, largest=True, sorted=True)
        probs = torch.softmax(top_vals.double(), dim=-1)
        out = torch.zeros((1, int(a.shape[1])), dtype=torch.float64, device=a.device)
        out[0].index_add_(0, top_idx.reshape(-1), probs.reshape(-1))
        return out

    def _staged_ram_pairs(self, pairs: Tensor, x: Tensor, plan: Plan, layout: Layout, ram: list[int], *, layer: int) -> None:
        """RAM 段の expert を device の staging へ送り、融合 kernel で pair 表へ書く（多 token の prefill）。

        B8: 48 slot の staging を前後 24 slot ずつの 2 面（ping-pong）に分け、今の面を GPU で計算している間に次の面の
        H2D copy を先行投入して PCIe と計算を重ねる（VRAM 増なし・値は bit 一致）。
        """
        stage = self._device_stage()
        half = max(1, DEVICE_TILE_EXPERTS // 2)
        tiles = expert_tiles(ram, tile=half)
        if not tiles:
            return
        cur_off = 0
        cur_copies = [self._submit_expert(stage, layer, e, slot=cur_off + i) for i, e in enumerate(tiles[0])]
        last_copy: Any = cur_copies[-1] if cur_copies else None
        for idx, tile in enumerate(tiles):
            for event in cur_copies:
                stage.lane.wait_for_copy(event)
            next_off = half - cur_off
            next_copies = (
                [self._submit_expert(stage, layer, e, slot=next_off + i) for i, e in enumerate(tiles[idx + 1])]
                if idx + 1 < len(tiles)
                else []
            )
            if next_copies:
                last_copy = next_copies[-1]
            rows = stage.buffer[cur_off:cur_off + len(tile)]
            self._pairs_into(pairs, x, subset_plan(plan, tile), layout, rows)
            mark = stage.lane.mark_compute()
            for i in range(len(tile)):
                self._guards[cur_off + i] = mark  # slot (cur_off + i) はこの計算が読み終えてから次に上書きする
            cur_off, cur_copies = next_off, next_copies
        # E-H30: 直接 H2D DMA は stage.ring._row_event を経由しないため、次層の追い出しで raw buffer が上書きされる前に DMA 完了を保証する
        if last_copy is not None:
            wait_fn = getattr(stage.lane, "wait", None)
            if callable(wait_fn):
                wait_fn(last_copy)
        stage.ring.drain()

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

    def _ensure_stage_pinned(self, raw: np.ndarray) -> bool:
        """E-H30: RAM 段 expert の ndarray を cudaHostRegister でピン留めする（未登録分のみ、失敗時は staging ring へ安全にフォールバック）。"""
        if self._stage_uva_disabled or self.device.type != "cuda":
            return False
        if not (raw.dtype == np.uint8 and raw.ndim == 1 and raw.flags.c_contiguous and raw.flags.writeable):
            return False
        reg = self._uva.registry if self._uva is not None else self._stage_uva
        if reg is None:
            try:
                from vtrino_engine.backends.torch_device.uva_host import UvaRegistry

                reg = UvaRegistry()
                self._stage_uva = reg
            except BlockError:
                self._stage_uva_disabled = True
                return False
        try:
            reg.ensure((raw,))
            return True
        except BlockError:
            self._stage_uva_disabled = True
            return False

    def _submit_expert(self, stage: Stage, layer: int, expert: int, *, slot: int) -> Any:
        """expert の packed bytes（常駐 pool の行）を staging へ詰め、device の slot へ copy を発行する。

        動的 cache では、検証 block 中の予備 slot の bytes も読む（`get`）。
        E-H30: CUDA の CudaLane かつ raw が pinned 登録済みの ndarray なら CPU memcpy なしの直接非同期 H2D DMA を使う。
        """
        assert self._resident is not None
        if isinstance(self._resident, SourceDynamicResident):
            raw = self._resident.get(layer, expert)
        else:
            raw = self._resident.raw(layer, expert)
            if raw is None:
                raise BlockError(f"BLOCK expert is outside the resident pool (layer={layer} expert={expert}). The device path also does not read from a file")
        self.read_counts["host_staged_reads"] += 1
        direct_fn = getattr(stage.lane, "enqueue_direct_h2d", None)
        if direct_fn is not None and getattr(self._handshake, "direct_uva", False):
            ev = direct_fn(
                src_ptr=self._handshake.shared.host_ptr(layer, expert),
                nbytes=int(self._handshake.expert_bytes),
                dst_slot=slot,
                after=self._guards[slot],
            )
            if ev is not None:
                self.direct_h2d_copies += 1
                return ev
        if direct_fn is not None and isinstance(raw, np.ndarray) and self._ensure_stage_pinned(raw):
            ev = direct_fn(src_ptr=int(raw.ctypes.data), nbytes=int(raw.nbytes), dst_slot=slot, after=self._guards[slot])
            if ev is not None:
                self.direct_h2d_copies += 1
                return ev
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

    def decide_speculative_round(self, logits: TensorHandle, drafts: tuple[int, ...], *, policy: Sampling,
                                 histories: list[tuple[int, ...]], rng: Any,
                                 draft_q: Sequence[Any] | None = None) -> RoundDecision | None:
        """CUDA 上で temperature > 0 の speculative sampling を実行する（非 CUDA・密 draft_q は None で CPU 経路へ）。"""
        if not (policy.temperature > 0 and is_cuda_tensor(logits)):
            return None
        sparse_q: list[SparseDist] | None = None
        if draft_q is not None:
            if not all(isinstance(q, SparseDist) for q in draft_q):
                return None
            sparse_q = [q for q in draft_q if isinstance(q, SparseDist)]
        return decide_round_cuda(logits, drafts, policy=policy, histories=histories, rng=rng, draft_q=sparse_q)


__all__ = ["DEVICE_TILE_EXPERTS", "HOST_RESIDENT_SUFFIXES", "ROUTING_REQUESTS", "RoutedResult", "RoutingChoice", "TorchDeviceBackend", "WholeVerify",
           "expert_tiles", "resolve_routing"]
