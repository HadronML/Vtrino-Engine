"""CPU 参照 backend の状態 handle と検査。共通側へ公開する形は不透明 handle のみ。"""

from __future__ import annotations

import copy
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch
from torch import Tensor

from vtrino_engine.backends.base import Geometry
from vtrino_engine.backends.handles import StateHandle, TensorHandle
from vtrino_engine.errors import BlockError


def check_tensor(value: TensorHandle, name: str, device: torch.device | None = None) -> Tensor:
    """指定 device（既定 CPU）の有限 tensor だけを受理する。別 backend・別 device の handle は拒否する。"""
    expected = torch.device("cpu") if device is None else device
    if not isinstance(value, Tensor) or value.device != expected:
        raise TypeError(f"{name}: {'CPU' if expected.type == 'cpu' else str(expected)} tensor handle is required")
    if value.is_floating_point() and not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name}: non-finite value")
    return value


def check_handle(value: TensorHandle, name: str, device: torch.device | None = None) -> Tensor:
    """型と device だけを検査する（有限検査は含まない）。device 経路の計算で、有限検査を `FiniteGuard` へ回すために使う。"""
    expected = torch.device("cpu") if device is None else device
    if not isinstance(value, Tensor) or value.device != expected:
        raise TypeError(f"{name}: {'CPU' if expected.type == 'cpu' else str(expected)} tensor handle is required")
    return value



class FiniteGuard:
    """device 経路の有限検査を、計算中に同期させずに積む。

    `check` は device 上の `isfinite().all()` を累積フラグ（device の bool）へ OR するだけで、host へ読み出さない。
    `flush`（forward の終わり）で 1 回だけ host へ読み、非有限が一つでもあれば BLOCK する。
    検査点の名前は積んだ順に保持し、BLOCK の本文に出す（どの検査点で非有限かを debug で特定する）。
    flush の後は状態を消す（次の forward へ持ち越さない）。

    CUDA graph（E-H9）: capture 中（`begin_capture`〜`end_capture`）に積んだ検査は、graph の中で slot の印（device の bool の
    常駐 buffer の 1 要素）へ OR する演算になる。再生のたびに `mark_slots` で印を読む予定を立て、flush で通常の検査と
    一緒に 1 回で取り出し、印を 0 に戻す。slot の名前は capture の label と検査点の名前。
    """

    SLOT_CAPACITY = 4096

    def __init__(self) -> None:
        """空の累積状態を作る。"""
        self._sites: list[str] = []
        self._bad: list[Tensor] = []
        # E-H20: 通常の検査は 1 回の FP32 の総和だけを積む（NaN があれば総和は NaN、±inf があれば inf か NaN。有限値の総和の
        # overflow だけが誤検出で、その時も BLOCK する側に倒れる）。判定（isfinite）は flush でまとめて 1 回。従来の
        # `(~isfinite(x)).any()` は 1 回の検査で約 6 個の kernel（abs・ne・eq・not・any）を出し、decode の 1 forward で約 5,000 個だった
        self._sums: list[Tensor] = []
        self._sum_sites: list[str] = []
        self._capture: list[tuple[Tensor, str]] | None = None
        self._capture_sums: list[tuple[Tensor, str]] | None = None
        self._capture_flags: list[tuple[Tensor, str]] | None = None
        self._capture_flag_ids: set[int] | None = None
        self._defer_checks = False
        self._slot_buf: Tensor | None = None
        self._slot_sites: list[str] = []
        self._slots_dirty = False

    @contextmanager
    def defer_checks(self) -> Iterator[None]:
        """E-H33: 全体の graph（verify_whole）の中で中間の `check` を省き、出入口の検査と kernel 内の `check_flags` へ集約する。"""
        prev = self._defer_checks
        self._defer_checks = True
        try:
            yield
        finally:
            self._defer_checks = prev

    def check(self, value: Tensor, site: str) -> Tensor:
        """値を返す（同じ tensor）。浮動小数でなければ何もしない。非有限の判定だけを累積へ積む。"""
        if not value.is_floating_point() or self._defer_checks:
            return value
        if self._capture is not None:
            if value.dtype in (torch.float32, torch.bfloat16, torch.float16):
                assert self._capture_sums is not None
                self._capture_sums.append((value.sum(dtype=torch.float32), site))
                return value
            self._capture.append(((~torch.isfinite(value)).any(), site))
            return value
        if value.dtype in (torch.float32, torch.bfloat16, torch.float16):
            self._sums.append(value.sum(dtype=torch.float32))
            self._sum_sites.append(site)
            return value
        self._bad.append((~torch.isfinite(value)).any())
        self._sites.append(site)
        return value

    def check_flags(self, flags: Tensor, site: str) -> None:
        """融合 kernel が書いた非有限の印（整数の配列、0 以外が非有限）を積む（E-H9）。値の走査は kernel の中で済んでいる。"""
        if self._capture is not None:
            assert self._capture_flags is not None and self._capture_flag_ids is not None
            fid = id(flags)
            if fid not in self._capture_flag_ids:
                self._capture_flag_ids.add(fid)
                self._capture_flags.append((flags.reshape(-1), site))
            return
        self._bad.append(flags.any())
        self._sites.append(site)

    def slot_buffer(self, device: torch.device) -> Tensor:
        """graph の印の常駐 buffer（capture の外で 1 回だけ確保する）。"""
        if self._slot_buf is None:
            self._slot_buf = torch.zeros(self.SLOT_CAPACITY, dtype=torch.bool, device=device)
        return self._slot_buf

    def begin_capture(self) -> None:
        """capture を始める（以後の検査は slot へ回す）。入れ子は BLOCK。"""
        if self._capture is not None:
            raise BlockError("BLOCK nested finite-check capture")
        self._capture = []
        self._capture_sums = []
        self._capture_flags = []
        self._capture_flag_ids = set()

    def abort_capture(self) -> None:
        """capture の失敗時に、積みかけの検査を捨てる。"""
        self._capture = None
        self._capture_sums = None
        self._capture_flags = None
        self._capture_flag_ids = None

    def end_capture(self, label: str) -> int | None:
        """capture 中に積んだ検査を 1 つの slot へ OR する演算を出して終える（graph の中で呼ぶ）。戻りは slot（検査が無ければ None）。"""
        items, self._capture = self._capture, None
        sums, self._capture_sums = self._capture_sums, None
        flags, self._capture_flags = self._capture_flags, None
        self._capture_flag_ids = None
        if items is None:
            raise BlockError("BLOCK end_capture without begin_capture")
        sums = sums or []
        flags = flags or []
        if not items and not sums and not flags:
            return None
        buf = self._slot_buf
        if buf is None:
            raise BlockError("BLOCK slot buffer must be allocated before capture")
        slot = len(self._slot_sites)
        if slot >= buf.numel():
            raise BlockError("BLOCK too many graph finite-check slots")
        all_sites = [site for _, site in items] + [site for _, site in sums] + [site for _, site in flags]
        self._slot_sites.append(f"{label}: {', '.join(dict.fromkeys(all_sites))}")
        parts: list[Tensor] = []
        if items:
            parts.append(torch.stack([b for b, _ in items]).any().reshape(1))
        if sums:
            parts.append((~torch.isfinite(torch.stack([s for s, _ in sums]))).any().reshape(1))
        if flags:
            # E-H33: 1 要素ずつの flags.any()（250 回超）を dtype 別の cat+any 1 回へ畳む（値は同じ）。
            int_flags = [f for f, _ in flags if f.dtype != torch.bool]
            bool_flags = [f for f, _ in flags if f.dtype == torch.bool]
            if int_flags:
                parts.append(torch.cat(int_flags).any().reshape(1))
            if bool_flags:
                parts.append(torch.cat(bool_flags).any().reshape(1))
        merged = parts[0] if len(parts) == 1 else torch.cat(parts).any().reshape(1)
        buf.narrow(0, slot, 1).logical_or_(merged)
        return slot

    def mark_slots(self) -> None:
        """graph を再生した（次の flush で slot の印を読む）。"""
        self._slots_dirty = True

    def flush(self, extra: Tensor | None = None) -> list[int]:
        """積んだ検査を 1 回の取り出しで判定する。非有限なら BLOCK（検査点の名前を出す）。状態は消す。

        extra（device の int64 の 1 次元、E-H12 の device routing の印）を与えると、同じ 1 回の取り出しに載せて値を返す
        （forward 末の読出しを増やさない）。
        """
        bad, sites = self._bad, self._sites
        sums, sum_sites = self._sums, self._sum_sites
        self._bad, self._sites, self._sums, self._sum_sites = [], [], [], []
        dirty = self._slots_dirty and self._slot_buf is not None and bool(self._slot_sites)
        self._slots_dirty = False
        if not bad and not sums and not dirty:
            return [] if extra is None else [int(v) for v in extra.to("cpu").tolist()]
        parts = [torch.stack(bad).reshape(-1)] if bad else []
        if sums:
            parts.append(~torch.isfinite(torch.stack(sums)))
            sites = sites + sum_sites
        if dirty:
            assert self._slot_buf is not None
            parts.append(self._slot_buf[: len(self._slot_sites)])
            sites = sites + self._slot_sites
        merged = parts[0] if len(parts) == 1 else torch.cat(parts)
        if extra is not None:
            merged = torch.cat([merged.to(torch.int64), extra.reshape(-1).to(torch.int64)])
        values = merged.to("cpu").tolist()  # 1 回の取り出し
        flags, tail = values[: len(sites)], values[len(sites):]
        if dirty:
            assert self._slot_buf is not None
            self._slot_buf.zero_()
        hits = [s for s, f in zip(sites, flags, strict=True) if f]
        if hits:
            raise BlockError(f"BLOCK non-finite value at {len(hits)} site(s): {', '.join(hits[:8])}")
        return [int(v) for v in tail]



@dataclass
class RefState:
    """単一 sequence の状態。owner と identity で checkpoint の束縛を検査する。

    light（E-H12c）: 軽い checkpoint（`snapshot_light`）の時だけ、指している常駐 buffer の面とその時点の書込みの回数を持つ
    （None は通常の状態・full の snapshot）。
    """

    cfg: Geometry
    identity: str
    owner: object = field(default_factory=object)
    data: dict[str, object] = field(default_factory=dict)
    frozen: bool = False
    light: tuple[tuple[object, int, int], ...] | None = None
    conversation_epoch: int = 0
    conversation_writes: int = 0
    conversation_marks: dict[str, object] = field(default_factory=dict, repr=False)

    def retire_conversation(self) -> None:
        """full復元・破棄で長期印だけを全失効する（短期lightの条件は変えない）。"""
        self.conversation_epoch += 1
        self.conversation_writes += 1
        self.conversation_marks.clear()


def check_state(value: StateHandle) -> RefState:
    """他 backend の状態を拒否する。"""
    if not isinstance(value, RefState):
        raise TypeError("CPU reference state handle is required")
    return value


def clone_data(data: dict[str, object]) -> dict[str, object]:
    """checkpoint と作業状態を分離する深いコピー。"""
    return copy.deepcopy(data)


def state_nbytes(value: object) -> int:
    """状態に含まれる tensor payload の byte 数。"""
    if isinstance(value, Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(state_nbytes(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(state_nbytes(v) for v in value)
    return 0
