"""E-H14 P1: QSA（indexer・選択・KV・rope）を層ごとの常駐 buffer と device だけの演算で行う経路（今の経路と bit 一致）。

設計は `design-H14.md`（engine-impl/e-h、親が 2026-11-21 に承認）の §3.1・§3.2。

- 状態: KV の code（K E4M3・V E2M1・V の block scale・V の global）と圧縮 key（BF16）を、層ごとの常駐 buffer（`QSABuffers`、
  容量は `capacity_step` token 単位で伸ばす）に置く。未完の group の k 射影は ring（容量 `RING`=12、位置 mod 12）に置く。
  state の値は `qsa.{layer}` の `QSAView`（不変。buffer・持ち主の世代・KV の長さ・indexer の長さ・K の scale）。
  full の snapshot は参照の形（`kv.{l}.k/.v/.vs/.vg/.scale`・`idx.{l}`）で生きている行だけを写す。参照の形の状態は、
  次の QSA の演算で buffer へ読み込む（今の経路が作った状態もそのまま引き継げる）。
- 値: 今の経路（参照の `qsa_index`・`kv_append`・`kv_gather` と `qsa_attention_heads`）と同じ kernel を、同じ shape・同じ入力の値で
  呼ぶ。変わるのは置き場・host の検査の device 化・前計算（indexer の行列・E2M1 の table・位置の tensor）・同期の除去だけ。
  - shape を決める整数（行ごとの group 数 G=(p+1)//4、選択数 4·min(G,budget)+(p+1−4G)）は位置から host で数える。
  - score の keys は forward ごとに 1 回 FP32 にした連続 tensor の先頭 [:G]（今の `torch.stack(groups).float()` と同じ値・shape）。
  - KV の復元は NaN 検査なし（code は kv_append だけが作る。非有限の K・V は FiniteGuard が forward 末で BLOCK）。
- 選択の検査: backend が出した選択は、構成上の不変条件（相異なる group の置換と、交わらない tail の範囲）で空・重複・未来参照が
  起きない。後から壊された時のために、ID の範囲（0 以上・位置以下）を device で比べる印を積む（CUDA は forward 末の flush、
  CPU は即時に BLOCK）。gather は範囲内に留める（device の assert で context を壊さない）。外から渡された選択は今の検査のまま。
- 軽い checkpoint（`snapshot_light`）は view を指すだけで値を写さない。KV と圧縮 key は追記だけなので長さを戻せば巻き戻る。
  ring の開いた行（≤3）は、その後の書込みの位置で上書きを判定する（`QSALight.stale`）。上書き・持ち主の交代・長さ未満の
  書き直しがあれば restore_light は BLOCK。
"""

from __future__ import annotations

import weakref
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from vtrino_engine.backends.base import Geometry
from vtrino_engine.backends.handles import StateHandle, TensorHandle
from vtrino_engine.backends.reference.ops import (
    BF,
    E4M3_MAX,
    F32,
    GROUP_FP4,
    NVFP4_GLOBAL_DIVISOR,
    _e2m1_table,
    _rope_inv_freq,
    bf,
    dense_matrix,
    e2m1_decode,
    e4m3_decode_unchecked,
    e4m3_encode,
    gemma_norm,
    pack_nibbles,
    unpack_nibbles,
)
from vtrino_engine.backends.reference.state import RefState, check_state, state_nbytes
from vtrino_engine.backends.torch_device.kv_uva import UVA_MAX_IDS, gather_rows_uva, kv_rows_fp32_uva, scatter_rows_uva
from vtrino_engine.errors import BlockError

RING = 12  # 未完の group の ring の容量（4＋検証 block の上限 8。学生 engine の QSA の ring と同じ容量）
CAPACITY_STEP = 8192  # KV の容量の単位（token、親の決定 2026-11-21）
KV_HOST_CAPACITY_STEP = 32768  # CUDA ram_pinned KV の既定容量単位（32k で 317MB pinned RAM＋25MB VRAM、8k/16k/24k での graph 再 capture を排除）
BATCHED_MIN_ROWS = 9  # E-H17: 束ねた indexer を使う最小の行数（decode 1・検証 block ≤ 8 は従来の行ごとの計算のまま）
BATCHED_ATTN_ROWS = 32  # 束ねた attention の 1 回の行数（[32, 2,052, 2, 256] の FP32 の K・V で各 134MB）
BATCHED_SCORE_ROWS = 64  # 束ねた score の 1 回の行数（[G, 64×heads] の FP32 の一時領域を抑える。G=65,536 で 64MiB）
LOG_LIMIT = 256  # 軽い checkpoint の鮮度の判定に使う書込みの記録の数
TRITON_MIN_ROWS = 9  # E-H19: Triton の sparse attention を使う最小の行数（decode・検証 block は従来の経路）
KV_HOST_TRITON_CONTIG_ROWS = 16384  # E-H29: kv_host 時、有効長がこの行数以下なら先頭連続 slice を 1 回 DMA 転送して Triton sparse kernel で計算（16,384 行 ≒ 13.2 MB）
ATTN_ROWS = 8  # attention の KV の gather・復元を束ねる行の数（B=8 の decode は 1 束。prefill は 8 行ずつで一時領域を抑える）


# --- 今の式と同じ値の部品（同期を起こさない版） -----------------------------------------------------------


def rope_at(x: Tensor, pos: Tensor, rotary: int, theta: float) -> Tensor:
    """`ops.neox_rope` と同じ式。位置は device の FP32 tensor [N]（host の tuple から作らない）。"""
    inv = _rope_inv_freq(theta, rotary, x.device)
    angles = pos[:, None] * inv[None, :]
    cos, sin = torch.cos(angles)[:, None, :], torch.sin(angles)[:, None, :]
    xf = x.float().clone()
    half = rotary // 2
    first, second = xf[..., :half], xf[..., half:rotary]
    out = xf.clone()
    out[..., :half] = first * cos - second * sin
    out[..., half:rotary] = second * cos + first * sin
    return bf(out)


def _e2m1_encode(x: Tensor) -> Tensor:
    """`ops.e2m1_encode` と同じ判定。table は device ごとに 1 回だけ作ったもの（毎回の host→device の写しをしない）。"""
    table = _e2m1_table(x.device)
    mag = x.float().abs().clamp(0.0, 6.0)
    hi = torch.searchsorted(table, mag).clamp(1, 7)
    lo = hi - 1
    dl, dh = mag - table[lo], table[hi] - mag
    pick_hi = (dh < dl) | ((dh == dl) & (hi % 2 == 0))
    code = torch.where(pick_hi, hi, lo).to(torch.uint8)
    return code | ((x < 0).to(torch.uint8) << 3)


def _norm_w1(x: Tensor, w1: Tensor, eps: float) -> Tensor:
    """`ops.gemma_norm` と同じ式（(1 + w) の FP32 は前計算したもの）。CUDA は融合カーネルを使用。"""
    if x.device.type == "cuda" and x.dtype == BF and w1.dtype == torch.float32:
        from vtrino_engine.backends.torch_device.fused_routed_int8 import rms_norm_w1_bf16_cuda

        got = rms_norm_w1_bf16_cuda(x, w1, eps)
        if got is not None:
            return got
    xf = x.float()
    return bf(xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps) * w1)


def nvfp4_encode_trusted(v: Tensor, global_: Tensor) -> tuple[Tensor, Tensor]:
    """`ops.nvfp4_encode` と同じ式。block scale の復元の NaN 検査（host 同期）をしない（入力の有限検査は FiniteGuard）。"""
    groups = v.float().reshape(*v.shape[:-1], v.shape[-1] // GROUP_FP4, GROUP_FP4)
    raw = (groups.abs().amax(dim=-1) / (6.0 * global_)).clamp(0.0, E4M3_MAX)
    block = e4m3_encode(raw)
    mult = e4m3_decode_unchecked(block) * global_
    safe = torch.where(mult > 0, mult, torch.ones_like(mult))
    codes = _e2m1_encode(groups / safe[..., None]).reshape(v.shape)
    return pack_nibbles(codes), block


def nvfp4_decode_trusted(data: Tensor, block: Tensor, global_: Tensor) -> Tensor:
    """`ops.nvfp4_decode` と同じ式。KV の code は kv_append だけが作る（NaN code を含まない）ので検査しない。"""
    values = e2m1_decode(unpack_nibbles(data)).reshape(*data.shape[:-1], -1, GROUP_FP4)
    mult = e4m3_decode_unchecked(block) * global_
    return bf((values * mult[..., None]).reshape(*data.shape[:-1], -1))


# --- 常駐 buffer と view ---------------------------------------------------------------------------------


@dataclass(eq=False)
class QSAConversationGuard:
    """長期印の鮮度だけ。buffer/tensor/stateへの強参照を持たない。"""

    position: int
    buffer_id: int = 0  # full復元の参照形では次のadoptまで未束縛
    epoch: int = -1
    stale_reason: str | None = None


@dataclass
class QSABuffers:
    """1 つの QSA 層の常駐 buffer。容量 capacity token。groups の最後の 1 行は P2 の graph の無効な書き先。"""

    k: Tensor  # uint8 [C, kvh, d]
    v: Tensor  # uint8 [C, kvh, d/2]
    vs: Tensor  # uint8 [C, kvh, d/16]
    vg: Tensor  # float32 [C, kvh, 1]
    groups: Tensor  # BF16 [ceil(C/4)+1, idim]
    ring: Tensor  # BF16 [RING, idim]
    capacity: int
    epoch: int = 0  # 持ち主が替わる（buffer の中身が別の state のものになる）たびに進む
    storage: int = 0  # 容量を伸ばす（tensor のアドレスが変わる）たびに進む（P2 の graph の key）
    holder: Any = None  # 今の持ち主の state（弱参照）
    seq: int = 0  # 書込みの通し番号
    log: deque[tuple[int, str, int, int]] = field(default_factory=lambda: deque(maxlen=LOG_LIMIT))
    conversation_guards: list[weakref.ReferenceType[QSAConversationGuard]] = field(default_factory=list, repr=False)

    def watch_conversation(self, guard: QSAConversationGuard) -> None:
        """層ごと最大2印。logの寿命と独立に通知する。"""
        self.conversation_guards = [ref for ref in self.conversation_guards
                                    if (g := ref()) is not None and g.stale_reason is None]
        if len(self.conversation_guards) >= 2:
            raise BlockError("BLOCK more than two QSA conversation guards")
        guard.buffer_id, guard.epoch = id(self), self.epoch
        self.conversation_guards.append(weakref.ref(guard))

    def retire_conversation(self, reason: str) -> None:
        """owner交代・破棄で長期通知を失効する。短期lightのlogは変えない。"""
        for ref in self.conversation_guards:
            if (guard := ref()) is not None:
                guard.stale_reason = reason
        self.conversation_guards.clear()

    def nbytes(self) -> int:
        """確保している bytes（容量の全体）。"""
        return sum(t.numel() * t.element_size() for t in (self.k, self.v, self.vs, self.vg, self.groups, self.ring))

    def record(self, kind: str, start: int, end: int, *, preserved: QSAConversationGuard | None = None) -> None:
        """短期logを従来どおり記録し、長期prefixの書直しを即時通知する。"""
        self.seq += 1
        self.log.append((self.seq, kind, start, end))
        if self.holder is not None and (holder := self.holder()) is not None:
            holder.conversation_writes += 1
        for ref in self.conversation_guards:
            guard = ref()
            if guard is not None and guard is not preserved and end > start and start < guard.position:
                guard.stale_reason = f"saved {kind} prefix overwritten"


@dataclass(frozen=True)
class QSAView:
    """state の値（不変）。kv_len は KV の行数、idx_len は indexer が処理した位置の数（group 数は idx_len//4）。"""

    bufs: QSABuffers
    epoch: int
    kv_len: int
    idx_len: int
    scale: float | None
    has_kv: bool
    has_idx: bool

    def live_bytes(self) -> int:
        """生きている行の bytes（length 比例。receipt の bytes）。"""
        b = self.bufs
        per_kv = sum(t[0].numel() * t.element_size() for t in (b.k, b.v, b.vs, b.vg))
        g, tail = self.idx_len // 4, self.idx_len % 4
        return self.kv_len * per_kv + (g + tail) * b.groups.shape[1] * b.groups.element_size()


@dataclass(frozen=True)
class QSALight:
    """軽い checkpoint の QSA の印（`RefState.light` の要素の第 1 項）。"""

    bufs: QSABuffers
    epoch: int
    seq: int
    kv_len: int
    idx_len: int

    def stale(self) -> bool:
        """checkpoint の後に、戻す先の値が書き換えられたか（持ち主の交代・長さ未満の書き直し・開いた group の ring の上書き）。"""
        b = self.bufs
        if b.epoch != self.epoch:
            return True
        if b.seq > self.seq and (not b.log or b.log[0][0] > self.seq + 1):
            return True  # 記録が切れた（安全側）
        tail = self.idx_len % 4
        for seq, kind, start, end in b.log:
            if seq <= self.seq:
                continue
            if kind == "kv" and start < self.kv_len:
                return True
            if kind == "idx" and (start < self.idx_len or (tail and end - 1 >= self.idx_len - tail + RING)):
                return True
        return False


@dataclass
class _Issued:
    """backend が出した選択（packed）の控え。count は host の値。"""

    ref: Any  # packed の弱参照
    layer: int
    positions: tuple[int, ...]
    counts: tuple[int, ...]
    counts_dev: Tensor  # count の device の int64 [N]（選択の count 列が壊されていないかの印に使う）


@dataclass(frozen=True)
class QSARegion:
    """E-H22: QSA の層の attention 側を区間の graph に入れるための部品（`ResidentQSA.region_plan`）。

    pre（graph）: HC の mix の出力と重み → (q, gate, indexer の q の FP32)。score（graph の外）: indexer の q → 選んだ group の番号。
    post（graph）: (q, gate, group の番号) → gate を掛けた attention の出力。done: host の記帳（KV・indexer の長さ）。
    """

    pre: Callable[[Tensor, Mapping[str, TensorHandle]], tuple[Tensor, Tensor, Tensor]]
    score: Callable[[Tensor], Tensor]
    post: Callable[[Tensor, Tensor, Tensor], Tensor]
    done: Callable[[], None]
    key_pre: tuple[Any, ...]
    key_post: tuple[Any, ...]
    storage: int


class ResidentQSA:
    """常駐 buffer の経路の本体（`TorchDeviceBackend` が 1 つ持つ）。"""

    def __init__(self, backend: Any, *, capacity_step: int = CAPACITY_STEP, batched_prefill: bool = False,
                 kv_host: bool = False, triton_attention: bool = False) -> None:
        """backend は有限検査（`_finite`）・linear・遅延の検査（`_guard`）を借りる。capacity_step は容量の単位（検査用に小さくできる）。

        batched_prefill（E-H17、実験・既定 off）: BATCHED_MIN_ROWS 行以上の qsa_index を束ねて計算する（`_index_batched`）。
        kv_host（E-H19 7、`kv_placement=ram_pinned`）: KV の code（K・V・V の scale・V の global）を host の RAM（CUDA は pinned）に置き、
        attention が選んだ行だけを device へ送る。圧縮 key（indexer）と ring は device のまま。値は device に置く場合と同じ
        （同じ行を同じ式で復元する。違うのは置き場と転送だけ）。選んだ行の ID を host へ読むので、QSA の層ごとに 1 回の同期が入る。
        """
        if type(capacity_step) is not int or capacity_step < 1:
            raise BlockError("BLOCK qsa_capacity_step must be a positive integer")
        if type(kv_host) is not bool:
            raise BlockError("BLOCK kv_host must be a bool")
        self.b = backend
        self.device: torch.device = backend.device
        self.kv_host = kv_host
        # E-H19/E-H29: prefill（TRITON_MIN_ROWS 行以上）の attention を Triton の sparse kernel で 1 回に計算する
        # kv_host=True でも有効長（または unique 行）だけを 1 回 device へ転送して Triton kernel を回せる（重複 gather を排除）
        self.triton_attention = triton_attention and self.device.type == "cuda"
        # KV の code の置き場（会話の boundary の検査が使う）。圧縮 key・ring・小状態は device のまま
        self.kv_device: torch.device = torch.device("cpu") if kv_host else self.device
        self.capacity_step = capacity_step
        self.batched_prefill = batched_prefill
        # E-H21（実験・既定 off）: 検証 block（2 行以上）の indexer・attention も束ねた経路で計算する（Python の発行を減らす。値は
        # 束ね方で bit 一致しない＝batched_prefill と同じ扱い）
        self.batched_decode = False
        self.bufs: dict[int, QSABuffers] = {}
        self._issued: dict[int, _Issued] = {}
        self._mats: dict[str, tuple[Tensor, Tensor]] = {}  # indexer の射影の行列（名前 → (元の重み, FP32)）
        self._pos: tuple[tuple[int, ...], Tensor] | None = None  # 直前の位置の tuple と device の FP32
        self._norms: dict[str, tuple[Tensor, Tensor]] = {}  # norm の重み名 → (元の重み, 1 + w の FP32)
        self._cols: dict[int, Tensor] = {}  # 幅 → arange
        self._meta: tuple[tuple[tuple[int, ...], int], Tensor, tuple[int, ...]] | None = None  # 直前の forward の選択の数
        self._flat: dict[tuple[Any, ...], Tensor] = {}  # 直前の forward の選択の flat な位置（行の束ごと）
        self.stats: dict[str, int] = {"grow": 0, "adopt": 0, "release": 0}
        # E-H22: 区間の graph（`region_plan`）が読む、forward ごとの値の置き場（行数 → static な buffer）と、位相ごとの定数
        self._rctx: dict[int, dict[str, Tensor]] = {}
        self._qsa_sc_buf: dict[tuple[int, int], Tensor] = {}
        self._qsa_post_ws: dict[tuple[int, int, int], tuple[Tensor, Tensor, Tensor]] = {}
        self._rctx_key: tuple[int, ...] | None = None
        self._rconst: dict[tuple[int, int, int], tuple[Tensor, Tensor, tuple[int, ...]]] = {}
        self._rorder: dict[int, Tensor] = {}  # 行数 → 選んだ group の番号の常駐 buffer（後半の graph の入力）
        self._rwork: dict[int, tuple[Tensor, Tensor]] = {}  # 行数 → 選択した行の K・V の FP32 の作業領域（区間の graph が共有）
        self.fused_kv_decode = True  # CUDA の行ごとの attention で、KV の gather と復元を 1 つの kernel にする（値は同じ。False は従来の約 11 個）

    # --- 前計算 -----------------------------------------------------------------------------------------

    def _host_to_device(self, values: tuple[int, ...] | list[int], dtype: torch.dtype) -> Tensor:
        """host の整数列を device へ（CUDA は pinned から非同期。caching host allocator が copy の完了まで block を再利用しない）。"""
        t = torch.tensor(values, dtype=dtype)
        if self.device.type == "cuda":
            return t.pin_memory().to(self.device, non_blocking=True)
        return t.to(self.device)

    def positions(self, positions: tuple[int, ...]) -> Tensor:
        """位置の device の FP32 [N]（同じ tuple なら作り直さない。同じ forward の 12 層・4 演算で使い回す）。"""
        cached = self._pos
        if cached is not None and cached[0] == positions:
            return cached[1]
        pos = self._host_to_device(positions, F32)
        self._pos = (positions, pos)
        return pos

    def matrix(self, weights: Mapping[str, TensorHandle], name: str) -> Tensor:
        """indexer の射影の FP32 行列（FP8 の展開と BF16 厳密性の検査は 1 回だけ。重みの object が替われば作り直す）。"""
        w = weights[name]
        cached = self._mats.get(name)
        if cached is not None and cached[0] is w:
            return cached[1]
        mat = dense_matrix(weights, name, self.device)
        self._mats[name] = (w, mat)  # type: ignore[assignment]
        return mat

    # --- 持ち主・容量 -----------------------------------------------------------------------------------

    def _alloc(self, cfg: Geometry, capacity: int) -> dict[str, Tensor]:
        kvh, d, idim, dev = cfg.kv_heads, cfg.head_dim, cfg.index_dim, self.device
        kv_dev = torch.device("cpu") if self.kv_host else dev
        if self.device.type == "cuda":
            kv_need = 0 if self.kv_host else capacity * kvh * (d + d // 2 + d // GROUP_FP4 + 4)
            need = kv_need + (-(-capacity // 4) + 1) * idim * 2
            free, _total = torch.cuda.mem_get_info(self.device)
            cached = torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)
            if need > free + cached:
                raise BlockError(f"BLOCK QSA KV capacity cannot grow to {capacity} tokens: needs {need} bytes on {self.device}, "
                                 f"free {free + cached} bytes (lower max_total_tokens or use a larger GPU)")
        pin = self.kv_host and self.device.type == "cuda"  # host の KV は pinned（device への非同期の転送のため）

        def host(t: Tensor) -> Tensor:
            return t.pin_memory() if pin else t

        return {"k": host(torch.zeros(capacity, kvh, d, dtype=torch.uint8, device=kv_dev)),
                "v": host(torch.zeros(capacity, kvh, d // 2, dtype=torch.uint8, device=kv_dev)),
                "vs": host(torch.zeros(capacity, kvh, d // GROUP_FP4, dtype=torch.uint8, device=kv_dev)),
                "vg": host(torch.ones(capacity, kvh, 1, dtype=F32, device=kv_dev)),
                "groups": torch.zeros(-(-capacity // 4) + 1, idim, dtype=BF, device=dev)}

    def _rounded(self, cfg: Geometry, need: int) -> int:
        step = self.capacity_step
        return max(need, min(-(-need // step) * step, cfg.max_tokens))

    def _ensure(self, layer: int, cfg: Geometry, need: int, view: QSAView | None) -> QSABuffers:
        """層の buffer を、need token を置ける容量にする（足りなければ容量の単位で伸ばし、生きている行を写す）。"""
        bufs = self.bufs.get(layer)
        if bufs is None:
            t = self._alloc(cfg, self._rounded(cfg, max(need, 1)))
            bufs = QSABuffers(t["k"], t["v"], t["vs"], t["vg"], t["groups"],
                              torch.zeros(RING, cfg.index_dim, dtype=BF, device=self.device), int(t["k"].shape[0]))
            self.bufs[layer] = bufs
            return bufs
        if need <= bufs.capacity:
            return bufs
        cap = self._rounded(cfg, need)
        old = {"k": bufs.k, "v": bufs.v, "vs": bufs.vs, "vg": bufs.vg, "groups": bufs.groups}
        # 古い tensor を手放してから確保すると、伸長の間の peak は 1 層ぶんの旧 buffer だけになる
        new = self._alloc(cfg, cap)
        rows = 0 if view is None else view.kv_len
        groups = 0 if view is None else -(-view.idx_len // 4)
        for name in ("k", "v", "vs", "vg"):
            new[name][:rows].copy_(old[name][:rows])
        new["groups"][:groups].copy_(old["groups"][:groups])
        bufs.k, bufs.v, bufs.vs, bufs.vg, bufs.groups = new["k"], new["v"], new["vs"], new["vg"], new["groups"]
        bufs.capacity = cap
        bufs.storage += 1
        self.stats["grow"] += 1
        return bufs

    def release_entries(self, view: QSAView, layer: int) -> dict[str, object]:
        """view の生きている行を参照の形（`kv.{l}.*`・`idx.{l}`）の新しい tensor にする（今の経路の状態と同じ形・値）。"""
        b = view.bufs
        out: dict[str, object] = {}
        key = f"kv.{layer}"
        if view.has_kv:
            n = view.kv_len
            out[key + ".k"] = b.k[:n].clone()
            out[key + ".v"] = b.v[:n].clone()
            out[key + ".vs"] = b.vs[:n].clone()
            out[key + ".vg"] = b.vg[:n].clone()
        if view.scale is not None:
            out[key + ".scale"] = view.scale
        if view.has_idx:
            g = view.idx_len // 4
            tail_pos = tuple(range(4 * g, view.idx_len))
            idim = b.groups.shape[1]
            out[f"idx.{layer}"] = {
                "groups": b.groups[:g].clone() if g else torch.empty(0, idim, dtype=BF, device=self.device),
                "tail": torch.stack([b.ring[p % RING] for p in tail_pos]) if tail_pos else torch.empty(0, idim, dtype=BF, device=self.device),
                "tail_pos": tail_pos,
            }
        return out

    def view(self, st: RefState, layer: int, cfg: Geometry, *, need: int = 0) -> QSAView:
        """state の層の view（無ければ参照の形の値を buffer へ読み込んで作る。持ち主が別の state なら、その値を写して返す）。"""
        key = f"qsa.{layer}"
        cur = st.data.get(key)
        bufs = self.bufs.get(layer)
        if isinstance(cur, QSAView):
            if bufs is None or cur.bufs is not bufs or cur.epoch != bufs.epoch or bufs.holder is None or bufs.holder() is not st:
                raise BlockError("BLOCK the QSA state no longer owns its resident buffer (restored from a stale light checkpoint?)")
            if need > bufs.capacity:
                self._ensure(layer, cfg, need, cur)
            return cur
        if cur is not None:
            raise BlockError(f"BLOCK {key}: unexpected state value {type(cur).__name__}")
        kv_key = f"kv.{layer}"
        k = st.data.get(kv_key + ".k")
        idx = st.data.get(f"idx.{layer}")
        kv_len = 0 if k is None else int(_tensor(k, kv_key + ".k").shape[0])
        g = 0
        tail_pos: tuple[int, ...] = ()
        if idx is not None:
            if not isinstance(idx, dict):
                raise BlockError(f"BLOCK idx.{layer}: indexer state must be a dict")
            g = int(_tensor(idx["groups"], "groups").shape[0])
            tail_pos = tuple(idx["tail_pos"])
            if tail_pos != tuple(range(4 * g, 4 * g + len(tail_pos))) or len(tail_pos) > 3:
                raise BlockError(f"BLOCK idx.{layer}: the open group positions are not contiguous from 4·groups")
        idx_len = 4 * g + len(tail_pos)
        holder = None if bufs is None or bufs.holder is None else bufs.holder()
        if holder is not None and holder is not st:
            holder.retire_conversation()
            hv = holder.data.get(key)
            if isinstance(hv, QSAView):
                holder.data.update(self.release_entries(hv, layer))
                del holder.data[key]
                self.stats["release"] += 1
        bufs = self._ensure(layer, cfg, max(need, kv_len, idx_len), None)
        if k is not None:
            for suffix in ("k", "v", "vs", "vg"):
                src = _tensor(st.data[f"{kv_key}.{suffix}"], f"{kv_key}.{suffix}")
                getattr(bufs, suffix)[:kv_len].copy_(src)
        if idx is not None:
            if g:
                bufs.groups[:g].copy_(_tensor(idx["groups"], "groups"))
            tail = _tensor(idx["tail"], "tail")
            for row, p in enumerate(tail_pos):
                bufs.ring[p % RING].copy_(tail[row])
        scale = st.data.get(kv_key + ".scale")
        for suffix in ("k", "v", "vs", "vg", "scale"):
            st.data.pop(f"{kv_key}.{suffix}", None)
        st.data.pop(f"idx.{layer}", None)
        bufs.retire_conversation("resident owner/representation changed")
        bufs.epoch += 1
        bufs.holder = weakref.ref(st)
        view = QSAView(bufs, bufs.epoch, kv_len, idx_len, None if scale is None else float(scale),  # type: ignore[arg-type]
                       k is not None, idx is not None)
        st.data[key] = view
        st.conversation_writes += 1
        if st.conversation_marks:
            from vtrino_engine.backends.torch_device.conversation import bind_pending

            bind_pending(st, layer, bufs)
        self.stats["adopt"] += 1
        return view

    # --- 演算 ------------------------------------------------------------------------------------------

    def qsa_project(self, x: TensorHandle, weights: Mapping[str, TensorHandle], layer: int,
                    positions: tuple[int, ...], cfg: Geometry) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """参照の `qsa_project` と同じ式（rope の位置だけを device の tensor にする）。"""
        b = self.b
        a = b._finite(x, "qsa input")
        p = f"layers.{layer}.self_attn."
        n, qh, kvh, d = len(a), cfg.query_heads, cfg.kv_heads, cfg.head_dim
        if len(positions) != n:
            raise ValueError("qsa_project positions must match the number of rows")
        pairs = b.linear(a, weights, p + "q_proj.weight").reshape(n, qh, 2, d)
        raw_q, gate = pairs[:, :, 0], pairs[:, :, 1]
        raw_k = b.linear(a, weights, p + "k_proj.weight").reshape(n, kvh, d)
        v = b.linear(a, weights, p + "v_proj.weight").reshape(n, kvh, d)
        q_norm = b._finite(weights[p + "q_norm.weight"], "q_norm")
        k_norm = b._finite(weights[p + "k_norm.weight"], "k_norm")
        pos = self.positions(positions)
        q = rope_at(gemma_norm(raw_q, q_norm, cfg.eps), pos, cfg.rotary_dim, cfg.theta)
        k = rope_at(gemma_norm(raw_k, k_norm, cfg.eps), pos, cfg.rotary_dim, cfg.theta)
        return q, k, v, bf(gate)

    def kv_append(self, state: StateHandle, layer: int, k: TensorHandle, v: TensorHandle, *, k_scale: float) -> None:
        """参照の `kv_append` と同じ code を、常駐 buffer の行 [kv_len, kv_len+N) へ書く（torch.cat をしない）。"""
        import math

        import numpy as np

        st = check_state(state)
        b = self.b
        kt, vt = b._finite(k, "K"), b._finite(v, "V")
        c = st.cfg
        if kt.shape != vt.shape or kt.ndim != 3 or kt.shape[1:] != (c.kv_heads, c.head_dim) or kt.dtype != BF or vt.dtype != BF:
            raise ValueError("invalid KV append shape/dtype")
        if not math.isfinite(k_scale) or k_scale <= 0 or float(np.float32(k_scale)) != k_scale:
            raise ValueError("K scale must be a positive finite FP32 value")
        view = self.view(st, layer, c)
        if view.scale is not None and view.scale != k_scale:
            raise ValueError("K scale of the layer changed")
        n = len(kt)
        start = view.kv_len
        if start + n > c.max_tokens:
            raise ValueError("exceeds the maximum KV length")
        bufs = self._ensure(layer, c, start + n, view)
        k_code, v_data, v_block, v_global = self._kv_codes(kt, vt, k_scale)
        if self.kv_host and self.device.type == "cuda":
            # E-H21: device → pinned の host への非同期の書出し（同じ stream。後の UVA の gather はこの書出しの後に走る。host の CPU が
            # KV を読むのは forward の後の境界だけで、その前に同期がある）。従来の代入は同期の copy で、層ごとに GPU の完了を待った
            bufs.k[start:start + n].copy_(k_code, non_blocking=True)
            bufs.v[start:start + n].copy_(v_data, non_blocking=True)
            bufs.vs[start:start + n].copy_(v_block, non_blocking=True)
            bufs.vg[start:start + n].copy_(v_global, non_blocking=True)
        else:
            bufs.k[start:start + n] = k_code
            bufs.v[start:start + n] = v_data
            bufs.vs[start:start + n] = v_block
            bufs.vg[start:start + n] = v_global
        bufs.record("kv", start, start + n)
        st.data[f"qsa.{layer}"] = QSAView(bufs, view.epoch, start + n, view.idx_len, k_scale, True, view.has_idx)

    @staticmethod
    def _kv_codes(kt: Tensor, vt: Tensor, k_scale: float) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """追記する行の code（K の E4M3、V の NVFP4 の data・block scale・global の FP32）。参照の `kv_append` と同じ式。"""
        scaled = kt.float() / k_scale
        k_code = e4m3_encode(scaled)
        vf = vt.float()
        amax = vf.abs().amax(dim=-1, keepdim=True)
        global_ = torch.where(amax > 0, amax / NVFP4_GLOBAL_DIVISOR, torch.ones_like(amax))
        v_data, v_block = nvfp4_encode_trusted(vf, global_)
        return k_code, v_data, v_block, global_.float()

    # --- E-H22: 区間の graph（位置で形が変わらない形に組んだ QSA の attention 側） -------------------------------

    def _region_ctx(self, positions: tuple[int, ...], budget: int) -> dict[str, Tensor]:
        """forward ごとの値（位置・group 数・書き先・選択の数）を、行数ごとの static な buffer へ 1 回で送る（12 層で使い回す）。

        buffer の address は変わらない（graph が焼き込む）。中身だけを forward ごとに書き換える。
        """
        n = len(positions)
        got = self._rctx.get(n)
        if got is None:
            ints = torch.zeros(8 * n + 4, dtype=torch.int64, device=self.device)
            got = {"ints": ints, "pos_long": ints[0:n], "g_row": ints[n:2 * n], "kv_idx": ints[2 * n:3 * n], "gidx": ints[3 * n:4 * n],
                   "meta": ints[4 * n:7 * n].view(3, n), "kv_max": ints[7 * n:7 * n + 1],
                   "ring_rd": ints[7 * n + 1:7 * n + 4], "ring_wr": ints[7 * n + 4:8 * n + 4],
                   "pos": torch.zeros(n, dtype=F32, device=self.device)}
            self._rctx[n] = got
            self._rctx_key = None
        start = positions[0]
        g_row = [(ps + 1) // 4 for ps in positions]
        m4 = [4 * min(g, budget) for g in g_row]
        base = [4 * g for g in g_row]
        cnt = [m + (ps + 1 - b) for m, ps, b in zip(m4, positions, base, strict=True)]
        if self._rctx_key != positions:
            done = [ps // 4 for ps in positions if ps % 4 == 3]  # この forward で完成する group の番号（start の位相で数が決まる）
            # ring の読み先（位置 start−3..start−1 の slot）と書き先（この forward の行の slot）。位置 mod 12 を device の値で渡す
            ring_rd = [(start - 3 + j) % RING for j in range(3)]
            ring_wr = [(start + row) % RING for row in range(n)]
            values = (list(positions) + g_row + list(positions) + done + [0] * (n - len(done)) + m4 + base + cnt + [start + n - 1]
                      + ring_rd + ring_wr)
            got["ints"].copy_(self._host_to_device(values, torch.int64))
            got["pos"].copy_(got["pos_long"])  # 整数 → FP32（2^24 未満は厳密。host で作る FP32 と同じ値）
            self._rctx_key = positions
        # 既存の関数（qsa_project の RoPE・選択 ID の組立て）が読む控えを、毎回 static な buffer に向ける（capture が一時の tensor を
        # 焼き込まないように。間に別の位置の呼出しが控えを替えていても戻す）
        self._pos = (positions, got["pos"])
        self._meta = ((positions, budget), got["meta"], tuple(cnt))
        self._flat.clear()
        return got

    def _region_const(self, n: int, phase: int, width: int, budget: int) -> tuple[Tensor, Tensor, tuple[int, ...]]:
        """位相ごとの定数: 選択の flat な位置（row·width + j、j < count）・その行の番号（int64 [T]）・行ごとの選択の数。

        group 数が budget 以上の位置では、選択の数は 4·budget + (位置 + 1) mod 4 で、start の位相だけで決まる。
        """
        key = (n, phase % 4, width)
        got = self._rconst.get(key)
        if got is None:
            counts = tuple(4 * budget + (phase + row + 1) % 4 for row in range(n))
            flat: list[int] = []
            rows: list[int] = []
            for row, c in enumerate(counts):
                flat.extend(range(row * width, row * width + c))
                rows.extend([row] * c)
            got = (self._host_to_device(flat, torch.int64), self._host_to_device(rows, torch.int64), counts)
            self._rconst[key] = got
        return got

    def region_plan(self, state: StateHandle, layer: int, positions: tuple[int, ...], cfg: Geometry, *,
                    k_scale: float, static: bool = False) -> QSARegion | None:
        """E-H22: QSA の層の attention 側（射影・KV の追記・indexer・attention）を区間の graph に入れるための部品（`QSARegion`）。

        式・演算の形は今の経路（`qsa_project`・`kv_append`・`qsa_index`・`qsa_attention`）と同じで、値は同じ。違いは、位置で変わる
        値（書き先の行・位置・選択の数の表）を device の値で受けることだけ:
        - 前半（graph）: 射影、KV の追記（同じ code を device の番号の行へ書く）、indexer の射影・norm、完成した group と ring の書込み。
        - score と並べ替え（graph の外、行ごと）: 圧縮 key の先頭 G 行との行列の積は、G が位置で変わる。行数を変えると cuBLAS の
          加算の順が変わり値が変わる（3060 の検査: 全行で計算して先頭 G 行を取る形は 1,424 例中 630 例で不一致）ので、今と同じ形で残す。
        - 後半（graph）: 選択 ID の組立て、KV の gather・復元、行ごとの attention。選択の数は start の位相（mod 4）で決まる。
        使えるのは、KV が host（UVA）・CUDA・8 行以下・位置が連続で、最初の行の group 数が budget 以上の時だけ（それ以外は None。文脈が
        短く選択の数が位置ごとに変わる間は今の経路）。

        static（E-H23、検証 forward 全体の graph）: score も graph に入れる形。圧縮 key の全容量の行との積を 1 回で計算し、
        各行の group 数より後ろの行を −inf にして安定 sort する（今の「先頭 G 行」とは積の形が違い、値は bit 一致しない）。post は
        位相の定数を使わず、幅いっぱい（4·budget+3）の選択を mask つきの attention で計算する（選択の数が位置で変わる短い文脈でも使える）。
        """
        import math

        import numpy as np

        n = len(positions)
        budget = cfg.block_budget
        if (self.device.type != "cuda" or self.batched_decode or not 1 <= n <= ATTN_ROWS
                or (not static and (positions[0] + 1) // 4 < budget) or (self.kv_host and n * (4 * budget + 3) > UVA_MAX_IDS)):
            return None
        st = check_state(state)
        c = st.cfg
        view = self.view(st, layer, c)
        start = positions[0]
        if positions != tuple(range(start, start + n)) or view.kv_len != start or view.idx_len != start or view.scale != k_scale:
            return None
        if not math.isfinite(k_scale) or k_scale <= 0 or float(np.float32(k_scale)) != k_scale:
            raise ValueError("K scale must be a positive finite FP32 value")
        if start + n > c.max_tokens:
            raise ValueError("exceeds the maximum KV length")
        bufs = self._ensure(layer, c, start + n, view)
        cap = int(bufs.groups.shape[0]) - 1  # 最後の 1 行は無効な書き先
        if static and cap < budget:
            return None
        ctx = self._region_ctx(positions, budget)
        phase = start % 4  # 完成する group の行・選択の数は start mod 4 で決まる（ring の slot は device の値で受ける）
        width = budget * 4 + 4
        flat, flat_row, counts = self._region_const(n, phase, width, budget) if not static else (None, None, ())
        order = self._rorder.get(n)
        if order is None:
            order = torch.zeros(n, budget, dtype=torch.int64, device=self.device)
            self._rorder[n] = order
        ih, idim = cfg.index_heads, cfg.index_dim
        qh, kvh, d = cfg.query_heads, cfg.kv_heads, cfg.head_dim
        group = qh // kvh
        use_fused_static = bool(static and self.device.type == "cuda" and d == 256 and 1 <= n <= 8 and group <= 16)
        work = self._rwork.get(n)
        if work is None and not use_fused_static:
            # 選択した行の K・V の FP32 の作業領域（全層・全位相の graph が使い回す。graph ごとの private pool に置かない）
            # 大きさは n·(4·budget+3)·kvh·d·4 byte × 2（実寸法の n=4 で 33.6MB、n=8 で 67.2MB）
            shape = (n * (4 * budget + 3), cfg.kv_heads, cfg.head_dim)
            work = (torch.zeros(shape, dtype=F32, device=self.device), torch.zeros(shape, dtype=F32, device=self.device))
            self._rwork[n] = work
        qsa_sc_buf: Tensor | None = None
        qsa_post_ws: tuple[Tensor, Tensor, Tensor] | None = None
        if static and self.device.type == "cuda" and ih == 4 and idim == 128 and 1 <= n <= 8:
            qsa_sc_buf = self._qsa_sc_buf.get((n, cap))
            if qsa_sc_buf is None:
                qsa_sc_buf = torch.empty((n, cap), dtype=F32, device=self.device)
                self._qsa_sc_buf[(n, cap)] = qsa_sc_buf
        if use_fused_static:
            qsa_post_ws = self._qsa_post_ws.get((n, kvh, group))
            if qsa_post_ws is None:
                # GPU KV 配置時は HBM ランダム gather の並列度を上げるため split 数を 24 に拡大（384 CTA、作業領域 ~2.3MB）
                split_k = 8 if self.kv_host else 24
                qsa_post_ws = (
                    torch.empty((n, kvh, split_k, group), dtype=F32, device=self.device),
                    torch.empty((n, kvh, split_k, group), dtype=F32, device=self.device),
                    torch.empty((n, kvh, split_k, group, d), dtype=F32, device=self.device),
                )
                self._qsa_post_ws[(n, kvh, group)] = qsa_post_ws
        b = self.b
        p = f"layers.{layer}.self_attn."
        r0 = (3 - start) % 4
        done_rows = tuple(range(r0, n, 4))
        ng = len(done_rows)
        # 完成する group の 4 行の出どころ: この forward の行（row）か、前の forward までの行（ring の読み先の 0〜2 番目）
        sources = tuple(tuple(("row", r - 3 + j) if r - 3 + j >= 0 else ("ring", r + j) for j in range(4)) for r in done_rows)
        g_end = (start + n) // 4
        view_now = QSAView(bufs, view.epoch, start + n, start + n, k_scale, True, True)

        def pre(a_in: Tensor, weights: Mapping[str, TensorHandle]) -> tuple[Tensor, Tensor, Tensor]:
            q, k, v, gate = self.qsa_project(a_in, weights, layer, positions, cfg)
            # --- KV の追記（同じ code、書き先は device の番号）
            kt, vt = b._finite(k, "K"), b._finite(v, "V")
            bad = torch.zeros(1, dtype=torch.int32, device=self.device)
            for dst, rows in zip((bufs.k, bufs.v, bufs.vs, bufs.vg), self._kv_codes(kt, vt, k_scale), strict=True):
                scatter_rows_uva(dst, ctx["kv_idx"], rows, bad)
            self._selection_flags([bad[0] != 0], layer)
            # --- indexer の射影・norm・完成した group・ring（`qsa_index` の 1〜4 と同じ順）
            a = b._finite(a_in, "indexer input")
            proj_w = self.matrix(weights, p + "indexer.index_qk_proj.weight")
            q_w1 = self.norm_weight(weights, p + "indexer.q_layernorm.weight", "index q norm")
            k_w1 = self.norm_weight(weights, p + "indexer.k_layernorm.weight", "index k norm")
            pos = ctx["pos"]
            a32 = a.float()
            if self.device.type == "cuda":
                proj32 = torch.nn.functional.linear(a32, proj_w)
            else:
                proj32 = torch.empty(n, proj_w.shape[0], dtype=F32, device=self.device)
                for row in range(n):
                    torch.mv(proj_w, a32[row], out=proj32[row])
            proj = bf(proj32)
            qn = _norm_w1(proj[:, : ih * idim].reshape(n, ih, idim), q_w1, cfg.eps) if self.device.type == "cuda" else torch.cat(
                [_norm_w1(proj[row, : ih * idim].reshape(1, ih, idim), q_w1, cfg.eps) for row in range(n)])
            q32 = rope_at(qn, pos, cfg.rotary_dim, cfg.theta).float()
            if ng:
                lead = bufs.ring.index_select(0, ctx["ring_rd"])  # 位置 start−3..start−1 の行（書込みの前に読む）
                normed: list[Tensor] = []
                for src in sources:
                    parts = [proj[i, -idim:] if kind == "row" else lead[i] for kind, i in src]
                    pooled = bf(torch.stack(parts).float().mean(dim=0))
                    normed.append(_norm_w1(pooled[None, None, :], k_w1, cfg.eps))
                new_keys = rope_at(torch.cat(normed), pos[r0::4] - 3.0, cfg.rotary_dim, cfg.theta)[:, 0]
                bufs.groups.index_copy_(0, ctx["gidx"][:ng], new_keys)
            bufs.ring.index_copy_(0, ctx["ring_wr"], proj[:, -idim:])  # n ≤ 8 < 12 なので slot は重ならない
            return q, bf(gate), q32

        def score(q32: Tensor) -> Tensor:
            # `qsa_index` の 5 と同じ形（先頭 G 行との積、行ごと）。graph の外（G が位置で変わる）
            keys32 = bufs.groups[:g_end].float()
            for row, ps in enumerate(positions):
                g = (ps + 1) // 4
                sc = torch.relu(keys32[:g] @ q32[row].T).sum(dim=1)
                order[row].copy_(torch.argsort(-sc, stable=True)[:budget])
            return order

        def post(q: Tensor, gate: Tensor, order_in: Tensor) -> Tensor:
            # --- 選択 ID の組立て（`qsa_index` の 6）
            meta = ctx["meta"]
            m4, base, cnt = meta[0][:, None], meta[1][:, None], meta[2][:, None]
            col = self.columns(width - 1)
            grp = torch.nn.functional.pad((4 * order_in[:, :, None] + self.columns(4)[None, None, :]).reshape(n, 4 * budget), (0, 3),
                                          value=-1)
            packed = torch.full((n, width), -1, dtype=torch.int32, device=self.device)
            packed[:, :-1].copy_(torch.where(col < m4, grp, torch.where(col < cnt, base + col - m4, torch.full_like(grp, -1))))
            packed[:, -1].copy_(meta[2])
            # --- attention（`qsa_attention` の CUDA の経路と同じ順。選択の数は位相の定数）
            qt, gt, sel = b._finite(q, "q"), b._finite(gate, "gate"), b._finite(packed, "selection")
            raw = sel.view(-1)[flat].long()
            flags = [(sel[:, -1].long() != meta[2]).any(), ((raw < 0) | (raw > ctx["pos_long"][flat_row])).any()]
            kf, vf = self.gather_fp32(view_now, torch.minimum(raw.clamp(min=0), ctx["kv_max"]), out=work)
            qf = qt.float()
            outs: list[Tensor] = []
            o = 0
            for row in range(n):
                cr = counts[row]
                kq = kf[o:o + cr].permute(1, 0, 2)
                vv = vf[o:o + cr].permute(1, 0, 2)
                qq = qf[row].reshape(kvh, group, d)
                logits = torch.bmm(qq, kq.transpose(1, 2)) * d ** -0.5
                prob = bf(torch.softmax(logits, dim=-1))
                outs.append(bf(torch.bmm(prob.float(), vv)))
                o += cr
            self._selection_flags(flags, layer)
            full = torch.stack(outs).float().reshape(n, qh, d)
            return bf(full * torch.sigmoid(gt.float())).reshape(n, qh * d)

        def pre_static(a_in: Tensor, weights: Mapping[str, TensorHandle]) -> tuple[Tensor, Tensor, Tensor]:
            # E-H23: 位相に依らない形（graph を位相ごとに作らない）。全行について「その行で終わる 4 行」の key を作り、完成しない行の
            # 書き先は groups の最後の 1 行（無効な書き先、score は読まない）にする。式は pre と同じ（4 行の平均 → norm → RoPE）
            q, k, v, gate = self.qsa_project(a_in, weights, layer, positions, cfg)
            kt, vt = b._finite(k, "K"), b._finite(v, "V")
            bad = torch.zeros(1, dtype=torch.int32, device=self.device)
            for dst, rows in zip((bufs.k, bufs.v, bufs.vs, bufs.vg), self._kv_codes(kt, vt, k_scale), strict=True):
                scatter_rows_uva(dst, ctx["kv_idx"], rows, bad)
            self._selection_flags([bad[0] != 0], layer)
            a = b._finite(a_in, "indexer input")
            proj_w = self.matrix(weights, p + "indexer.index_qk_proj.weight")
            q_w1 = self.norm_weight(weights, p + "indexer.q_layernorm.weight", "index q norm")
            k_w1 = self.norm_weight(weights, p + "indexer.k_layernorm.weight", "index k norm")
            pos = ctx["pos"]
            a32 = a.float()
            if self.device.type == "cuda":
                proj32 = torch.nn.functional.linear(a32, proj_w)
            else:
                proj32 = torch.empty(n, proj_w.shape[0], dtype=F32, device=self.device)
                for row in range(n):
                    torch.mv(proj_w, a32[row], out=proj32[row])
            proj = bf(proj32)
            qn = _norm_w1(proj[:, : ih * idim].reshape(n, ih, idim), q_w1, cfg.eps) if self.device.type == "cuda" else torch.cat(
                [_norm_w1(proj[row, : ih * idim].reshape(1, ih, idim), q_w1, cfg.eps) for row in range(n)])
            q32 = rope_at(qn, pos, cfg.rotary_dim, cfg.theta).float()
            lead = bufs.ring.index_select(0, ctx["ring_rd"])  # 位置 start−3..start−1 の行（書込みの前に読む）
            comb = torch.cat((lead, proj[:, -idim:]), dim=0)  # 行 r の group の 4 行は comb[r..r+3]
            win = torch.stack([comb[j:j + n] for j in range(4)], dim=1)
            pooled = bf(win.float().mean(dim=1))
            keys = rope_at(_norm_w1(pooled[:, None, :], k_w1, cfg.eps), pos - 3.0, cfg.rotary_dim, cfg.theta)[:, 0]
            pl = ctx["pos_long"]
            dst_rows = torch.where(pl % 4 == 3, pl // 4, torch.full_like(pl, cap))
            bufs.groups.index_copy_(0, dst_rows, keys)
            bufs.ring.index_copy_(0, ctx["ring_wr"], proj[:, -idim:])
            return q, bf(gate), q32

        def score_static(q32: Tensor) -> Tensor:
            # E-H36a: CUDA は有効長 g_row 早期終了＋exact 3-pass radix topK 融合カーネル（cap=65536 全行 cast/GEMM を排除）
            if qsa_sc_buf is not None:
                from vtrino_engine.backends.torch_device.fused_routed_int8 import qsa_score_static_cuda

                if qsa_score_static_cuda(bufs.groups, q32, ctx["g_row"], qsa_sc_buf, order, cap=cap, budget=budget):
                    return order
            # フォールバック: 全容量の行との積 1 回（[cap, n·ih]）→ head の和 → 行ごとの group 数より後ろを −inf → topk
            keys32 = bufs.groups[:cap].float()
            sc = torch.relu(keys32 @ q32.reshape(n * ih, idim).T).view(cap, n, ih).sum(dim=2).T
            valid = self.columns(cap)[None, :] < ctx["g_row"][:, None]
            sc = torch.where(valid, sc, torch.full_like(sc, -math.inf))
            if self.device.type == "cuda" and cap > budget:
                return torch.topk(sc, k=budget, dim=1, largest=True, sorted=True).indices
            return torch.argsort(-sc, dim=1, stable=True)[:, :budget]

        def post_static(q: Tensor, gate: Tensor, order_in: Tensor) -> Tensor:
            # E-H36a: CUDA は UVA 直接読込み＋Split-K FlashDecoding 融合カーネル（33.6MB FP32 work・全 2051 枠計算を排除）
            qt, gt = b._finite(q, "q"), b._finite(gate, "gate")
            if qsa_post_ws is not None:
                from vtrino_engine.backends.torch_device.fused_routed_int8 import qsa_post_static_cuda

                bad_q = torch.zeros(1, dtype=torch.int32, device=self.device)
                fused_out = qsa_post_static_cuda(
                    qt, gt, order_in, ctx["meta"], ctx["pos_long"], ctx["kv_max"],
                    bufs.k, bufs.v, bufs.vs, bufs.vg, qsa_post_ws[0], qsa_post_ws[1], qsa_post_ws[2], bad_q,
                    k_scale=k_scale,
                )
                if fused_out is not None:
                    self._selection_flags([bad_q[0] != 0], layer)
                    return fused_out
            # フォールバック: 選択 ID の組立て＋gather_fp32＋mask つき matmul
            meta = ctx["meta"]
            m4, base, cnt = meta[0][:, None], meta[1][:, None], meta[2][:, None]
            col = self.columns(width - 1)
            grp = torch.nn.functional.pad((4 * order_in[:, :, None] + self.columns(4)[None, None, :]).reshape(n, 4 * budget), (0, 3),
                                          value=-1)
            packed = torch.full((n, width), -1, dtype=torch.int32, device=self.device)
            packed[:, :-1].copy_(torch.where(col < m4, grp, torch.where(col < cnt, base + col - m4, torch.full_like(grp, -1))))
            packed[:, -1].copy_(meta[2])
            sel = b._finite(packed, "selection")
            raw = sel[:, :-1].long()
            valid = col[None, :] < cnt
            flags = [(sel[:, -1].long() != meta[2]).any(), (valid & ((raw < 0) | (raw > ctx["pos_long"][:, None]))).any()]
            ids = torch.where(valid, torch.minimum(raw.clamp(min=0), ctx["kv_max"]), torch.full_like(raw, -2)).reshape(-1)
            kf, vf = self.gather_fp32(view_now, ids, out=work)
            kq = kf.view(n, width - 1, kvh, d).permute(0, 2, 1, 3)
            vv = vf.view(n, width - 1, kvh, d).permute(0, 2, 1, 3)
            qq = qt.float().reshape(n, kvh, group, d)
            logits = torch.matmul(qq, kq.transpose(-1, -2)) * d ** -0.5
            logits = logits.masked_fill(~valid[:, None, None, :], -math.inf)
            prob = bf(torch.softmax(logits, dim=-1))
            outs = bf(torch.matmul(prob.float(), vv))
            self._selection_flags(flags, layer)
            full = outs.float().reshape(n, qh, d)
            return bf(full * torch.sigmoid(gt.float())).reshape(n, qh * d)

        def done() -> None:
            bufs.record("kv", start, start + n)
            bufs.record("idx", start, start + n)
            st.data[f"qsa.{layer}"] = view_now

        if static:
            return QSARegion(pre=pre_static, score=score_static, post=post_static, done=done, key_pre=(n, "static", bufs.storage),
                             key_post=(n, "static", bufs.storage), storage=bufs.storage)
        return QSARegion(pre=pre, score=score, post=post, done=done, key_pre=(n, phase, bufs.storage),
                         key_post=(n, phase % 4, bufs.storage), storage=bufs.storage)

    def qsa_index(self, x: TensorHandle, weights: Mapping[str, TensorHandle], state: StateHandle, layer: int,
                  positions: tuple[int, ...], cfg: Geometry) -> Tensor:
        """参照の `qsa_index` と同じ値。圧縮 key は buffer、未完の group は ring、選択 ID は device で組む（host へ読まない）。

        shape で値が変わり得る演算（mv・norm の平均・score の matmul と和・argsort）は、参照と同じ shape で行ごと（group ごと）に回す。
        要素ごとの演算（FP32 化・BF16 化・RoPE・ID の組立て）は行を束ねる（要素ごとの値は束ね方に依らない）。
        """
        st = check_state(state)
        b = self.b
        a = b._finite(x, "indexer input")
        p = f"layers.{layer}.self_attn.indexer."
        ih, idim, budget = cfg.index_heads, cfg.index_dim, cfg.block_budget
        proj_w = self.matrix(weights, p + "index_qk_proj.weight")
        q_w1 = self.norm_weight(weights, p + "q_layernorm.weight", "index q norm")
        k_w1 = self.norm_weight(weights, p + "k_layernorm.weight", "index k norm")
        width = budget * 4 + 4
        n = len(a)
        if len(positions) != n:
            raise ValueError("qsa_index positions must match the number of rows")
        view = self.view(st, layer, cfg)
        start = view.idx_len
        if positions:
            if start == 0 and positions[0] != 0:
                raise ValueError("no indexer state except for the first chunk")
            if positions != tuple(range(start, start + n)):
                raise BlockError(f"BLOCK QSA positions must be contiguous from the indexer length (expected {start}, got {positions[0]})")
        packed = torch.full((n, width), -1, dtype=torch.int32, device=self.device)
        if n == 0:
            packed[:, -1] = 0
            return packed
        bufs = self._ensure(layer, cfg, start + n, view)
        pos = self.positions(positions)
        meta, counts = self.index_meta(positions, budget)
        batched = (self.batched_prefill and n >= BATCHED_MIN_ROWS) or (self.batched_decode and n >= 2)
        # 1. 行ごとの mv（参照の matmul_rows と同じ 1 行の mv）。BF16 化は束ねる。batched は 1 回の matmul（値は bit 一致しない）
        a32 = a.float()
        if batched:
            proj32 = a32 @ proj_w.T
        else:
            proj32 = torch.empty(n, proj_w.shape[0], dtype=F32, device=self.device)
            for row in range(n):
                torch.mv(proj_w, a32[row], out=proj32[row])
        proj = bf(proj32)
        # 2. q の norm は行ごと（参照と同じ [1, ih, idim]）、RoPE は束ねる。batched は [n, ih, idim] で 1 回
        if batched:
            qn = _norm_w1(proj[:, : ih * idim].reshape(n, ih, idim), q_w1, cfg.eps)
        else:
            qn = torch.cat([_norm_w1(proj[row, : ih * idim].reshape(1, ih, idim), q_w1, cfg.eps) for row in range(n)])
        q32 = rope_at(qn, pos, cfg.rotary_dim, cfg.theta).float()
        # 3. この forward で完成する group（norm は group ごと、RoPE は束ねる）。ring の書込みの前に作る（巻いた slot を読まない）
        g0, g_end = start // 4, (start + n) // 4
        r0 = (3 - start) % 4
        ng = g_end - g0
        if ng:
            if batched:
                # 位置 start−3..start−1 は ring、以降はこの forward の行。group の 4 行を index で集めて 1 回で平均・norm する
                lead = [bufs.ring[q % RING] for q in range(max(0, start - 3), start)]
                rows_all = torch.cat([torch.stack(lead), proj[:, -idim:]]) if lead else proj[:, -idim:]
                offset = len(lead)
                ends = torch.arange(r0, n, 4, device=self.device) + offset  # group の最後の行（rows_all の番号）
                gather = ends[:, None] + torch.arange(-3, 1, device=self.device)[None, :]
                pooled = bf(rows_all[gather].float().mean(dim=1))
                normed_all = _norm_w1(pooled[:, None, :], k_w1, cfg.eps)
            else:
                normed: list[Tensor] = []
                for r in range(r0, n, 4):
                    ps = start + r
                    src = [proj[q - start, -idim:] if q >= start else bufs.ring[q % RING] for q in range(ps - 3, ps + 1)]
                    pooled = bf(torch.stack(src).float().mean(dim=0))
                    normed.append(_norm_w1(pooled[None, None, :], k_w1, cfg.eps))
                normed_all = torch.cat(normed)
            new_keys = rope_at(normed_all, pos[r0::4] - 3.0, cfg.rotary_dim, cfg.theta)[:, 0]
            bufs.groups[g0:g_end].copy_(new_keys)
        keys32 = bufs.groups[:g_end].float()
        # 4. ring: 最後の min(n, 12) 行（位置 mod 12 の連続 slot、巻けば 2 つに分ける）
        k = min(n, RING)
        s = (start + n - k) % RING
        k1 = min(k, RING - s)
        bufs.ring[s:s + k1].copy_(proj[n - k:n - k + k1, -idim:])
        if k > k1:
            bufs.ring[: k - k1].copy_(proj[n - k + k1:, -idim:])
        # 5. score と argsort は行ごと（参照と同じ shape）。選ばれた group の番号を order へ
        order = torch.zeros(n, budget, dtype=torch.int64, device=self.device)
        if batched:
            self._order_batched(order, keys32, q32, positions, budget)
        else:
            for row, ps in enumerate(positions):
                g = (ps + 1) // 4
                if g:
                    score = torch.relu(keys32[:g] @ q32[row].T).sum(dim=1)
                    order[row, : min(g, budget)].copy_(torch.argsort(-score, stable=True)[:budget])
        # 6. 選択 ID の組立て（束ねる）: [group の 4 token × min(G, budget)] ＋ [tail 4G..p] ＋ −1
        m4, base, cnt = meta[0][:, None], meta[1][:, None], meta[2][:, None]
        col = self.columns(width - 1)
        grp = torch.nn.functional.pad((4 * order[:, :, None] + self.columns(4)[None, None, :]).reshape(n, 4 * budget), (0, 3), value=-1)
        body = torch.where(col < m4, grp, torch.where(col < cnt, base + col - m4, torch.full_like(grp, -1)))
        packed[:, :-1].copy_(body)
        packed[:, -1].copy_(meta[2])
        bufs.record("idx", start, start + n)
        st.data[f"qsa.{layer}"] = QSAView(bufs, view.epoch, view.kv_len, start + n, view.scale, view.has_kv, True)
        self._issued[id(packed)] = _Issued(weakref.ref(packed), layer, tuple(positions), counts, meta[2])
        if len(self._issued) > 64:
            self._issued = {key: v for key, v in self._issued.items() if v.ref() is not None}
        return packed

    def _order_batched(self, order: Tensor, keys32: Tensor, q32: Tensor, positions: tuple[int, ...], budget: int) -> None:
        """E-H17 / E-H40c: 行の束ごとに score を 1 回の matmul で作り、行ごとの group 数 G より後を −inf にして並べる。

        G <= budget の行（先頭 2,048 tok など）は全 group 0..G-1 が無条件に選ばれるため matmul＋argsort を完全に省く（約 300ms 削減）。
        各行は先頭 min(G, budget) 個だけを書く（残りは 0 のまま）。
        """
        gmax = int(keys32.shape[0])
        if gmax == 0:
            return
        heads = int(q32.shape[1])
        group_list = [(ps + 1) // 4 for ps in positions]
        groups = torch.tensor(group_list, dtype=torch.int64, device=self.device)
        col = torch.arange(gmax, device=self.device)
        take = min(gmax, budget)
        # E-H40c: G <= budget の行は全 group 0..G-1 が選択されるため、一括で 0..G-1 を埋めて matmul/argsort を飛ばす
        if gmax <= budget:
            keep = col[None, :take] < groups[:, None]
            order[:, :take] = torch.where(keep, col[None, :take].expand(len(positions), take), 0)
            return
        dense_rows = [i for i, g in enumerate(group_list) if g <= budget]
        if dense_rows:
            if len(dense_rows) == dense_rows[-1] - dense_rows[0] + 1:
                d0, d1 = dense_rows[0], dense_rows[-1] + 1
                keep_d = col[None, :take] < groups[d0:d1, None]
                order[d0:d1, :take] = torch.where(keep_d, col[None, :take].expand(d1 - d0, take), 0)
            else:
                d_idx = torch.tensor(dense_rows, dtype=torch.int64, device=self.device)
                keep_d = col[None, :take] < groups[d_idx, None]
                order[d_idx, :take] = torch.where(keep_d, col[None, :take].expand(len(dense_rows), take), 0)
        sparse_rows = [i for i, g in enumerate(group_list) if g > budget]
        if not sparse_rows:
            return
        # 連続区間なら slice 経由、非連続なら index で束ねて処理
        is_contig = len(sparse_rows) == sparse_rows[-1] - sparse_rows[0] + 1
        if is_contig:
            s0, s1 = sparse_rows[0], sparse_rows[-1] + 1
            for r0 in range(s0, s1, BATCHED_SCORE_ROWS):
                r1 = min(s1, r0 + BATCHED_SCORE_ROWS)
                q = q32[r0:r1].reshape((r1 - r0) * heads, -1)
                score = torch.relu(keys32 @ q.T).reshape(gmax, r1 - r0, heads).sum(dim=2).T
                score = torch.where(col[None, :] < groups[r0:r1, None], score, torch.full_like(score, float("-inf")))
                ranked = torch.argsort(-score, dim=1, stable=True)[:, :budget]
                order[r0:r1, :take] = ranked[:, :take]
        else:
            for j0 in range(0, len(sparse_rows), BATCHED_SCORE_ROWS):
                sub = sparse_rows[j0:j0 + BATCHED_SCORE_ROWS]
                s_idx = torch.tensor(sub, dtype=torch.int64, device=self.device)
                q = q32[s_idx].reshape(len(sub) * heads, -1)
                score = torch.relu(keys32 @ q.T).reshape(gmax, len(sub), heads).sum(dim=2).T
                score = torch.where(col[None, :] < groups[s_idx, None], score, torch.full_like(score, float("-inf")))
                ranked = torch.argsort(-score, dim=1, stable=True)[:, :budget]
                order[s_idx, :take] = ranked[:, :take]

    def norm_weight(self, weights: Mapping[str, TensorHandle], name: str, label: str) -> Tensor:
        """Gemma norm の (1 + w) の FP32（参照は毎回作る。値は同じ。重みの object が替われば作り直す）。"""
        w = weights[name]
        cached = self._norms.get(name)
        if cached is not None and cached[0] is w:
            return cached[1]
        w1: Tensor = 1.0 + self.b._finite(w, label).float()
        self._norms[name] = (w, w1)  # type: ignore[assignment]
        return w1

    def columns(self, width: int) -> Tensor:
        """arange(width) の int64（device・幅ごとに 1 回だけ作る）。"""
        col = self._cols.get(width)
        if col is None:
            col = torch.arange(width, dtype=torch.int64, device=self.device)
            self._cols[width] = col
        return col

    def index_meta(self, positions: tuple[int, ...], budget: int) -> tuple[Tensor, tuple[int, ...]]:
        """行ごとの (4·min(G, budget), 4G, count) の device の int64 [3, N] と、count の host の tuple（位置から host で数える）。

        同じ forward の 12 層で使い回す（位置の tuple が同じなら作り直さない）。
        """
        key = (positions, budget)
        cached = self._meta
        if cached is not None and cached[0] == key:
            return cached[1], cached[2]
        m4, base, cnt = [], [], []
        for ps in positions:
            g = (ps + 1) // 4
            m4.append(4 * min(g, budget))
            base.append(4 * g)
            cnt.append(4 * min(g, budget) + (ps + 1 - 4 * g))
        if max(cnt, default=0) > budget * 4 + 3:
            raise ValueError("selected token count exceeds packed width")
        meta = self._host_to_device(m4 + base + cnt, torch.int64).reshape(3, len(positions))
        self._meta = (key, meta, tuple(cnt))
        self._flat.clear()
        return meta, tuple(cnt)

    def flat_index(self, positions: tuple[int, ...], counts: tuple[int, ...], width: int, r0: int, r1: int) -> Tensor:
        """行 [r0, r1) の選択の flat な位置（row·width + j、j < count）と、その行の位置（未来参照の上限）の device の int64 [2, T]。"""
        key = (positions, counts, width, r0, r1)
        cached = self._flat.get(key)
        if cached is not None:
            return cached
        flat: list[int] = []
        bound: list[int] = []
        for row in range(r0, r1):
            c = counts[row]
            flat.extend(range(row * width, row * width + c))
            bound.extend([positions[row]] * c)
        t = self._host_to_device(flat + bound, torch.int64).reshape(2, len(flat))
        if len(self._flat) > 512:
            self._flat.clear()
        self._flat[key] = t
        return t

    def issued(self, selection: TensorHandle, layer: int, positions: tuple[int, ...]) -> _Issued | None:
        """selection が backend の出した選択（同じ層・同じ位置）なら控えを返す。それ以外（外から渡された選択）は None。"""
        info = self._issued.get(id(selection))
        if info is None or info.ref() is not selection or info.layer != layer or info.positions != tuple(positions):
            return None
        return info

    def gather(self, view: QSAView, ids: Tensor) -> tuple[Tensor, Tensor]:
        """ID（device の int64）の KV を BF16 に戻す（参照の `kv_gather` と同じ式、NaN 検査なし）。"""
        b = view.bufs
        if view.scale is None:
            raise ValueError("KV gather ID out of range")
        if self.kv_host and self.device.type == "cuda" and int(ids.numel()) <= UVA_MAX_IDS:
            # E-H21: host の pinned の KV を GPU が UVA で直接引く（ID を host へ読まない。値は bytes の写しで同じ）。
            # 範囲外の ID は印を立て、forward 末の有限検査と一緒に BLOCK する
            bad = torch.zeros(1, dtype=torch.int32, device=self.device)
            flat = ids.reshape(-1).to(torch.int64)
            k_raw, v_raw, vs_raw, vg_raw = (gather_rows_uva(t, flat, bad).reshape(*ids.shape, *t.shape[1:])
                                            for t in (b.k, b.v, b.vs, b.vg))
            guard = getattr(self.b, "_guard", None)
            if guard is not None:
                guard.check_flags(bad, "qsa kv gather ids")
            else:
                if int(bad.item()):
                    raise ValueError("KV gather ID out of range")
        elif self.kv_host:
            # E-H19 7: host の KV から選んだ行だけを引き、device へ送る（復元は device で従来と同じ式）
            hid = ids.to("cpu")
            rows = (b.k[hid], b.v[hid], b.vs[hid], b.vg[hid])
            if self.device.type == "cuda":
                k_raw, v_raw, vs_raw, vg_raw = (r.pin_memory().to(self.device, non_blocking=True) for r in rows)
            else:
                k_raw, v_raw, vs_raw, vg_raw = (r.to(self.device) for r in rows)
        else:
            k_raw, v_raw, vs_raw, vg_raw = b.k[ids], b.v[ids], b.vs[ids], b.vg[ids]
        k = bf(e4m3_decode_unchecked(k_raw) * view.scale)
        if self.device.type == "cuda":
            # E-H20: V の復元を 1 つの Triton kernel で（同じ式、値は bit 一致。約 20 個の elementwise kernel の代わり）
            from vtrino_engine.backends.torch_device.nvfp4_triton import nvfp4_decode_rows_bf16_cuda

            v = nvfp4_decode_rows_bf16_cuda(v_raw, vs_raw, vg_raw)
        else:
            v = nvfp4_decode_trusted(v_raw, vs_raw, vg_raw)
        return k, v

    def gather_fp32(self, view: QSAView, ids: Tensor, *, out: tuple[Tensor, Tensor] | None = None) -> tuple[Tensor, Tensor]:
        """ID（device の int64 [T]）の K・V を FP32 [T, kvh, d] で返す。値は `gather(view, ids)` の 2 つを `.float()` したものと同じ。

        CUDA は gather と復元を 1 つの kernel で行う（E-H22。`kv_rows_fp32_uva`。KV が host なら UVA で読む）。それ以外は `gather` を通す。
        """
        b = view.bufs
        if view.scale is None:
            raise ValueError("KV gather ID out of range")
        if (self.fused_kv_decode and self.device.type == "cuda" and ids.dim() == 1
                and (not self.kv_host or int(ids.numel()) <= UVA_MAX_IDS)):
            bad = torch.zeros(1, dtype=torch.int32, device=self.device)
            kf, vf = kv_rows_fp32_uva(b.k, b.v, b.vs, b.vg, ids.to(torch.int64), view.scale, bad, out=out)
            guard = getattr(self.b, "_guard", None)
            if guard is not None:
                guard.check_flags(bad, "qsa kv gather ids")
            elif int(bad.item()):
                raise ValueError("KV gather ID out of range")
            return kf, vf
        keys, values = self.gather(view, ids)
        return keys.float(), values.float()

    def kv_gather(self, state: StateHandle, layer: int, ids: tuple[int, ...]) -> tuple[Tensor, Tensor]:
        """protocol の `kv_gather`（host の ID）。範囲の検査は host の長さで行う。"""
        st = check_state(state)
        view = self.view(st, layer, st.cfg)
        if not ids or any(type(i) is not int or not 0 <= i < view.kv_len for i in ids):
            raise ValueError("KV gather ID out of range")
        return self.gather(view, self._host_to_device(tuple(ids), torch.int64))

    def qsa_attention(self, q: TensorHandle, gate: TensorHandle, selection: TensorHandle, state: StateHandle, layer: int,
                      positions: tuple[int, ...], cfg: Geometry, info: _Issued) -> Tensor:
        """backend が出した選択の attention。count は host の値、ID は device のまま。式は今の device の経路と同じ。

        CUDA は `qsa_attention_heads`（kv head ごとの bmm）、CPU は参照の `qsa_attention`（head ごとの mv）。
        KV の gather・復元・FP32 化（要素ごと）は ATTN_ROWS 行ずつ束ね、bmm・softmax は行ごとに今と同じ shape で回す。
        """
        st = check_state(state)
        b = self.b
        qt, gt, sel = b._finite(q, "q"), b._finite(gate, "gate"), b._finite(selection, "selection")
        n = len(qt)
        width = cfg.block_budget * 4 + 4
        if len(positions) != n or sel.dtype != torch.int32 or sel.shape != (n, width) or len(info.counts) != n:
            raise ValueError("selection must be int32[N, width]")
        if not sel.is_contiguous():
            raise BlockError("BLOCK the QSA selection issued by the backend must stay contiguous")
        view = self.view(st, layer, cfg)
        if self.triton_attention and n >= TRITON_MIN_ROWS:
            return self._attention_triton(qt, gt, sel, view, layer, positions, cfg, info)
        group = cfg.query_heads // cfg.kv_heads
        d = cfg.head_dim
        heads = self.device.type == "cuda"
        flags: list[Tensor] = [(sel[:, -1].long() != info.counts_dev).any()] if n else []
        rows: list[Tensor] = []
        out = None if heads else torch.zeros(n, cfg.query_heads, d, dtype=F32, device=self.device)
        qf = qt.float() if heads else qt
        flat_sel = sel.view(-1)
        batched = (self.batched_prefill and n >= BATCHED_MIN_ROWS) or (self.batched_decode and n >= 2)
        step = BATCHED_ATTN_ROWS if batched else ATTN_ROWS
        for r0 in range(0, n, step):
            r1 = min(n, r0 + step)
            fb = self.flat_index(positions, info.counts, width, r0, r1)
            raw = flat_sel[fb[0]].long()
            flags.append(((raw < 0) | (raw > fb[1])).any())
            if heads and not batched:
                # CUDA の行ごとの経路は FP32 の K・V だけを使う（KV が host なら gather と復元を 1 つの kernel で。値は同じ）
                kf, vf = self.gather_fp32(view, raw.clamp(0, max(view.kv_len - 1, 0)))
                keys = values = kf  # 下の分岐は kf・vf だけを読む
            else:
                keys, values = self.gather(view, raw.clamp(0, max(view.kv_len - 1, 0)))
            if batched:
                # E-H17（実験）: 行の束を、最大の選択数に詰めた 1 回の einsum・mask つき softmax で計算する（bit 一致しない）
                block = self._attention_batched(qt[r0:r1], keys, values, info.counts[r0:r1], cfg)
                if heads:
                    rows.extend(block.unbind(0))
                else:
                    assert out is not None
                    out[r0:r1] = block.reshape(r1 - r0, cfg.query_heads, d).float()
                continue
            if not heads:
                kf, vf = keys, values
            o = 0
            for row in range(r0, r1):
                c = info.counts[row]
                if heads:
                    kq = kf[o:o + c].permute(1, 0, 2)
                    vv = vf[o:o + c].permute(1, 0, 2)
                    qq = qf[row].reshape(cfg.kv_heads, group, d)
                    logits = torch.bmm(qq, kq.transpose(1, 2)) * d ** -0.5
                    prob = bf(torch.softmax(logits, dim=-1))
                    rows.append(bf(torch.bmm(prob.float(), vv)))
                else:
                    assert out is not None
                    rk, rv = keys[o:o + c], values[o:o + c]
                    for head in range(cfg.query_heads):
                        kv = head // group
                        lg = (rk[:, kv].float() @ qt[row, head].float()) * d ** -0.5
                        pr = bf(torch.softmax(lg, dim=0))
                        out[row, head] = bf(pr.float() @ rv[:, kv].float()).float()
                o += c
        self._selection_flags(flags, layer)
        full = torch.stack(rows).float().reshape(n, cfg.query_heads, d) if heads else out
        assert full is not None
        gated = bf(full * torch.sigmoid(gt.float()))
        return gated.reshape(n, cfg.query_heads * d)

    def _attention_triton(self, qt: Tensor, gt: Tensor, sel: Tensor, view: QSAView, layer: int, positions: tuple[int, ...],
                          cfg: Geometry, info: _Issued) -> Tensor:
        """E-H19（実験）: 全行の選択を device で連結し、Triton の sparse kernel で attention を 1 回に計算する（値は bit 一致しない）。"""
        from vtrino_engine.backends.torch_device.qsa_sparse_triton import qsa_sparse_attention

        n = len(qt)
        width = cfg.block_budget * 4 + 4
        counts = self._host_to_device(list(info.counts), torch.int64)
        col = torch.arange(width, device=self.device)
        mask = col[None, :] < counts[:, None]
        raw = sel.long()[mask]  # 行の順に連結（行 r の先頭 counts[r] 個）
        bound = self._host_to_device(list(positions), torch.int64).repeat_interleave(counts)
        flags = [(sel[:, -1].long() != info.counts_dev).any(), ((raw < 0) | (raw > bound)).any()]
        self._selection_flags(flags, layer)
        if view.scale is None:
            raise ValueError("KV gather ID out of range")
        b = view.bufs
        ids = raw.clamp(0, max(view.kv_len - 1, 0))
        q3 = qt.reshape(n, cfg.query_heads, cfg.head_dim)
        if self.kv_host:
            # E-H29: KV が pinned host RAM にある場合、全選択 ID（最大 ~860K 重複）を毎回 UVA gather せず、
            # 有効長が短い間は先頭 [:kv_len] の連続 slice を非同期 DMA で 1 回だけ転送（2,318 tok で 1.87 MB/層）。
            # 長文脈（kv_len > KV_HOST_TRITON_CONTIG_ROWS）では unique 行だけを転送し inv で引かせる。
            kl = max(view.kv_len, 1)
            is_contig_kv = kl <= KV_HOST_TRITON_CONTIG_ROWS
            if is_contig_kv:
                kc = b.k[:kl].to(self.device, non_blocking=True)
                vd = b.v[:kl].to(self.device, non_blocking=True)
                vs = b.vs[:kl].to(self.device, non_blocking=True)
                vg = b.vg[:kl].to(self.device, non_blocking=True)
                attn_ids = ids
            else:
                u_ids, attn_ids = torch.unique(ids, return_inverse=True)
                if int(u_ids.numel()) <= UVA_MAX_IDS:
                    bad = torch.zeros(1, dtype=torch.int32, device=self.device)
                    kc, vd, vs, vg = (gather_rows_uva(t, u_ids, bad) for t in (b.k, b.v, b.vs, b.vg))
                    guard = getattr(self.b, "_guard", None)
                    if guard is not None:
                        guard.check_flags(bad, "qsa kv gather ids")
                    elif int(bad.item()):
                        raise ValueError("KV gather ID out of range")
                else:
                    hid = u_ids.to("cpu")
                    kc, vd, vs, vg = (t[hid].pin_memory().to(self.device, non_blocking=True) for t in (b.k, b.v, b.vs, b.vg))
        else:
            kl = max(view.kv_len, 1)
            is_contig_kv = True
            kc, vd, vs, vg = b.k[:kl], b.v[:kl], b.vs[:kl], b.vg[:kl]
            attn_ids = ids

        if n >= 16 and int(kc.shape[0]) <= KV_HOST_TRITON_CONTIG_ROWS and self.device.type == "cuda":
            # E-H38d: Prefill 向け高速経路。K/V を 1 回だけ BF16 へ復元し、dense causal prefix は PyTorch FlashAttention-2
            # （SDPA enable_gqa=True）、残りの sparse 行は 1-pass online FlashAttention Triton で計算する（361ms → ~25ms）。
            from vtrino_engine.backends.torch_device.nvfp4_triton import nvfp4_decode_rows_bf16_cuda
            from vtrino_engine.backends.torch_device.qsa_sparse_triton import qsa_sparse_bf16_attention

            k_bf16 = bf(e4m3_decode_unchecked(kc) * view.scale)
            v_bf16 = nvfp4_decode_rows_bf16_cuda(vd, vs, vg)
            n_dense = 0
            if is_contig_kv and positions[0] == 0:
                for r_i in range(n):
                    if positions[r_i] == r_i and info.counts[r_i] == r_i + 1:
                        n_dense = r_i + 1
                    else:
                        break
            if n_dense >= 16:
                q_d = q3[:n_dense].transpose(0, 1).unsqueeze(0)
                k_d = k_bf16[:n_dense].transpose(0, 1).unsqueeze(0)
                v_d = v_bf16[:n_dense].transpose(0, 1).unsqueeze(0)
                out_d = torch.nn.functional.scaled_dot_product_attention(
                    q_d, k_d, v_d, is_causal=True, enable_gqa=True,
                ).squeeze(0).transpose(0, 1).contiguous()
                if n_dense == n:
                    out = out_d
                else:
                    tail_off = sum(info.counts[:n_dense])
                    out_tail = qsa_sparse_bf16_attention(
                        q3[n_dense:], attn_ids[tail_off:], counts[n_dense:], k_bf16, v_bf16, kv_heads=cfg.kv_heads,
                    )
                    out = torch.cat((out_d, out_tail), dim=0)
            else:
                out = qsa_sparse_bf16_attention(q3, attn_ids, counts, k_bf16, v_bf16, kv_heads=cfg.kv_heads)
        else:
            out = qsa_sparse_attention(q3, attn_ids, counts, kc, view.scale, vd, vs, vg, kv_heads=cfg.kv_heads)
        gated = bf(out.float() * torch.sigmoid(gt.float()))
        self.stats["triton_attention"] = self.stats.get("triton_attention", 0) + 1
        return gated.reshape(n, cfg.query_heads * cfg.head_dim)

    def _attention_batched(self, q: Tensor, keys: Tensor, values: Tensor, counts: tuple[int, ...], cfg: Geometry) -> Tensor:
        """E-H17（実験）: 行ごとの選択数 counts の KV（行の順に連結した [Σc, kv_heads, d]）を [R, cmax] に詰め、
        行ごとの attention（logits・softmax・BF16 化・value との積）を 1 回で計算する。戻りは BF16 [R, kv_heads, group, d]。

        式は行ごとの計算（`qsa_attention` の heads の経路）と同じで、詰めた列は −inf で softmax から外す。束ね方で値は bit 一致しない。
        """
        r = len(counts)
        group = cfg.query_heads // cfg.kv_heads
        d = cfg.head_dim
        cmax = max(counts)
        cnt = torch.tensor(counts, dtype=torch.int64, device=self.device)
        starts = torch.cumsum(cnt, 0) - cnt
        col = torch.arange(cmax, device=self.device)
        valid = col[None, :] < cnt[:, None]  # [R, cmax]
        idx = torch.where(valid, starts[:, None] + col[None, :], torch.zeros_like(col)[None, :].expand(r, cmax))
        kp = keys.float()[idx]  # [R, cmax, kv_heads, d]
        vp = values.float()[idx]
        qq = q.float().reshape(r, cfg.kv_heads, group, d)
        logits = torch.einsum("rhgd,rchd->rhgc", qq, kp) * d ** -0.5
        logits = torch.where(valid[:, None, None, :], logits, torch.full_like(logits, float("-inf")))
        prob = bf(torch.softmax(logits, dim=-1))
        return bf(torch.einsum("rhgc,rchd->rhgd", prob.float(), vp))

    def _selection_flags(self, flags: list[Tensor], layer: int) -> None:
        """選択の不変条件（ID が 0 以上・位置以下）の印。CUDA は forward 末の flush で、CPU は即時に BLOCK する。"""
        if not flags:
            return
        bad = torch.stack(flags)
        site = f"QSA selection invariant violated (layer {layer})"
        guard = self.b._guard
        if guard is not None:
            guard.check_flags(bad, site)
        elif bool(bad.any()):
            raise BlockError(f"BLOCK {site}")

    def kv_truncate(self, state: StateHandle, layer: int, length: int) -> None:
        """KV の有効長を縮める（伸長・負数・frozen は拒否）。後でその位置を書き直すと、長い時点の軽い checkpoint は古くなる。"""
        st = check_state(state)
        view = self.view(st, layer, st.cfg)
        if st.frozen or type(length) is not int or not 0 <= length <= view.kv_len:
            raise ValueError("invalid KV truncate length")
        st.retire_conversation()
        view.bufs.retire_conversation("resident KV truncated")
        st.data[f"qsa.{layer}"] = QSAView(view.bufs, view.epoch, length, view.idx_len, view.scale, view.has_kv, view.has_idx)

    def spec_truncate(self, state: StateHandle, layer: int, length: int) -> None:
        """KV と indexer の長さを縮める（E-H21: 検証 block の採用 k の位置へ）。ring の未完 group は位置で引くので、
        length までの行は検証 forward で書いた値のまま正しい。length // 4 より先の group は使われず、次に完成した時に書き直す。"""
        st = check_state(state)
        view = self.view(st, layer, st.cfg)
        if st.frozen or type(length) is not int or not 0 <= length <= min(view.kv_len, view.idx_len):
            raise ValueError("invalid QSA truncate length")
        # 会話の boundary（印の位置）より前は縮めない限り触らない。印の位置より短くする時だけ、その印を失効させる
        # （E-H19 実機: 一律に失効させると、前の turn の boundary を使う prompt-prefix の request が 502 になった）
        bufs = view.bufs
        for ref in bufs.conversation_guards:
            if (guard := ref()) is not None and guard.position > length:
                guard.stale_reason = "resident QSA truncated below the conversation boundary"
        st.data[f"qsa.{layer}"] = QSAView(bufs, view.epoch, length, length, view.scale, view.has_kv, view.has_idx)

    def discard(self, st: RefState, *, release: bool) -> None:
        """印の消費とlive holderの解放を区別し、KVの退避は行わない。"""
        for bufs in self.bufs.values():
            if bufs.holder is not None and bufs.holder() is st:
                bufs.retire_conversation("conversation discarded")
                if release:
                    bufs.epoch += 1
                    bufs.holder = None

    # --- checkpoint ------------------------------------------------------------------------------------

    def snapshot(self, st: RefState) -> RefState:
        """full の snapshot: view は参照の形の生きている行へ、それ以外は今と同じ deepcopy。"""
        from vtrino_engine.backends.reference.state import clone_data

        views = {k: v for k, v in st.data.items() if isinstance(v, QSAView)}
        data = clone_data({k: v for k, v in st.data.items() if k not in views})
        for key, view in views.items():
            layer = int(key.split(".")[1])
            self._check_owner(st, view)
            data.update(self.release_entries(view, layer))
        return RefState(st.cfg, st.identity, st.owner, data, frozen=True)

    def light_guards(self, st: RefState) -> list[tuple[QSALight, int, int]]:
        """軽い checkpoint の QSA の印（view ごとに 1 つ）。"""
        out: list[tuple[QSALight, int, int]] = []
        for value in st.data.values():
            if isinstance(value, QSAView):
                self._check_owner(st, value)
                out.append((QSALight(value.bufs, value.epoch, value.bufs.seq, value.kv_len, value.idx_len), 0, 0))
        return out

    def state_bytes(self, st: RefState) -> int:
        """生きている bytes（view は length 比例、それ以外は今と同じ数え方）。"""
        rest = {k: v for k, v in st.data.items() if not isinstance(v, QSAView)}
        return state_nbytes(rest) + sum(v.live_bytes() for v in st.data.values() if isinstance(v, QSAView))

    @staticmethod
    def _check_owner(st: RefState, view: QSAView) -> None:
        b = view.bufs
        if view.epoch != b.epoch or b.holder is None or b.holder() is not st:
            raise BlockError("BLOCK the QSA state no longer owns its resident buffer (restored from a stale light checkpoint?)")


def _tensor(value: object, name: str) -> Tensor:
    if not isinstance(value, Tensor):
        raise BlockError(f"BLOCK {name}: QSA state must be a tensor")
    return value
