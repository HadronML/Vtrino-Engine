"""部品B3 の CPU で検査できる部分: CUDA copy backend の呼出し順、pinned 読込の重ね合わせ、NVMe 配置の BLOCK。

CUDA は実機でしか動かないため、torch.cuda を偽物に差し替えて呼出し順と状態だけを検査する。
GPU での帯域・実際の非同期性・graph との両立は GPU 検証（B2 §7）で行う。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from vtrino_engine.backends.cuda import cuda_copy
from vtrino_engine.backends.cuda.routed_pinned import check_routed_all, load_all_to_pinned, overlapped_plan, pinned_bytes_for
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.source import ExpertSource, parse_offsets


def test_cuda_backend_refuses_without_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    """CUDA が無い環境で作ろうとしたら BLOCK（CPU では FakeCopyBackend を使う）。"""
    monkeypatch.setattr(cuda_copy.torch.cuda, "is_available", lambda: False)
    with pytest.raises(BlockError, match="CUDA"):
        cuda_copy.CudaCopyBackend(slots=2, payload_bytes=4)


def test_cuda_backend_rejects_bad_dimensions(monkeypatch: pytest.MonkeyPatch) -> None:
    """slots・payload の寸法が正でなければ BLOCK（CUDA 確保より前に止める）。"""
    monkeypatch.setattr(cuda_copy.torch.cuda, "is_available", lambda: True)
    with pytest.raises(BlockError):
        cuda_copy.CudaCopyBackend(slots=0, payload_bytes=4)


def test_done_is_false_before_record() -> None:
    """event を記録する前は完了扱いにしない（未記録の転送を読ませない）。"""
    backend = object.__new__(cuda_copy.CudaCopyBackend)
    backend._event = None
    backend._inflight = []
    assert cuda_copy.CudaCopyBackend.done(backend) is False


def test_done_releases_staging_only_after_event_completes() -> None:
    """staging は event が完了した後にだけ解放する（非同期 copy が読み終える前に解放しない）。"""

    class _Event:
        def __init__(self) -> None:
            self.finished = False

        def query(self) -> bool:
            return self.finished

    backend = object.__new__(cuda_copy.CudaCopyBackend)
    backend._event = _Event()
    backend._inflight = [object()]
    assert cuda_copy.CudaCopyBackend.done(backend) is False
    assert len(backend._inflight) == 1
    backend._event.finished = True
    assert cuda_copy.CudaCopyBackend.done(backend) is True
    assert backend._inflight == []


def test_copy_record_done_order_on_fake_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    """copy（専用 stream 内・non_blocking）→ record → done の順。done は event 完了後だけ True。"""
    log: list[str] = []

    class _Stream:
        pass

    class _Event:
        def __init__(self) -> None:
            self.finished = False

        def record(self, stream: object) -> None:
            log.append("record")

        def query(self) -> bool:
            log.append("query")
            return self.finished

    class _Ctx:
        def __enter__(self) -> None:
            log.append("stream.enter")

        def __exit__(self, *exc: object) -> None:
            log.append("stream.exit")

    class _Target:
        def __getitem__(self, _slot: int) -> _Target:
            return self

        def copy_(self, src: object, non_blocking: bool = False) -> None:
            log.append(f"copy_ non_blocking={non_blocking}")

    fake_cuda = type("C", (), {})()
    fake_cuda.Stream = lambda device=None: _Stream()  # type: ignore[attr-defined]
    fake_cuda.Event = _Event  # type: ignore[attr-defined]
    fake_cuda.stream = lambda s: _Ctx()  # type: ignore[attr-defined]
    fake_cuda.is_available = lambda: True  # type: ignore[attr-defined]
    monkeypatch.setattr(cuda_copy.torch, "cuda", fake_cuda, raising=False)

    backend = object.__new__(cuda_copy.CudaCopyBackend)
    backend._slots = 2
    backend._payload_bytes = 4
    backend._stream = _Stream()
    backend._event = None
    backend._inflight = []
    backend.copies = 0
    backend.buffer = _Target()  # type: ignore[assignment]
    monkeypatch.setattr(cuda_copy.torch, "frombuffer", lambda b, dtype: _Pinned(), raising=False)
    backend.copy(0, b"abcd")
    backend.copy(1, b"efgh")
    backend.record()
    assert backend.done() is False
    backend._event.finished = True  # type: ignore[union-attr]
    assert backend.done() is True
    assert log == [
        "stream.enter",
        "copy_ non_blocking=True",
        "stream.exit",
        "stream.enter",
        "copy_ non_blocking=True",
        "stream.exit",
        "record",
        "query",
        "query",
    ]


class _Pinned:
    """pin_memory の偽物（呼べるだけ）。"""

    def pin_memory(self) -> _Pinned:
        return self


def test_copy_rejects_out_of_range_slot_and_size() -> None:
    """slot 番号と payload の byte 数を、CUDA を呼ぶ前に検査する。"""
    backend = object.__new__(cuda_copy.CudaCopyBackend)
    backend._slots = 2
    backend._payload_bytes = 4
    backend._inflight = []
    backend.copies = 0
    with pytest.raises(BlockError):
        cuda_copy.CudaCopyBackend.copy(backend, 5, b"abcd")
    with pytest.raises(BlockError):
        cuda_copy.CudaCopyBackend.copy(backend, 0, b"abc")


# --- routed の pinned 読込と重ね合わせ ----------------------------------------------------


def _table(layers: int, experts: int, sizes: list[int]) -> dict[str, Any]:
    rows = []
    for layer in range(layers):
        for expert in range(experts):
            entries = []
            cursor = layer * 100 + expert * sum(sizes)
            begin = cursor
            for index, size in enumerate(sizes):
                entries.append({"name": f"t{index}", "offset": cursor, "size": size, "dtype": "U8", "shape": [size]})
                cursor += size
            rows.append({"layer": layer, "expert": expert, "file": f"routed/layer-{layer:03d}.safetensors", "offset": begin, "size": cursor - begin, "tensors": entries})
    return {"schema_version": 1, "offset_origin": "file-start", "experts": rows}


def test_overlapped_plan_keeps_order_and_covers_all() -> None:
    """読込と転送の群は順序を保ち、全 expert を1回ずつ含む。空の群は作らない。"""
    pairs = [(0, e) for e in range(5)]
    plan = overlapped_plan(pairs, inflight=2)
    assert plan == [[(0, 0), (0, 1)], [(0, 2), (0, 3)], [(0, 4)]]
    assert [p for group in plan for p in group] == pairs


def test_overlapped_plan_rejects_nonpositive() -> None:
    """inflight が正でなければ BLOCK。"""
    with pytest.raises(BlockError):
        overlapped_plan([(0, 0)], inflight=0)


def test_load_all_to_pinned_reads_each_expert_once_in_order(tmp_path: Path) -> None:
    """ExpertSource から (層, expert) の列を順に読み、sink へ正しい byte を渡す。"""
    sizes = [3, 5]
    table = parse_offsets(_table(2, 2, sizes), layers=2, experts=2, tensors_per_expert=2)
    for layer in range(2):
        data = bytearray(range(256)) * 4
        (tmp_path / "routed").mkdir(exist_ok=True)
        (tmp_path / f"routed/layer-{layer:03d}.safetensors").write_bytes(bytes(data))
    source = ExpertSource(tmp_path, table)
    seen: list[tuple[int, int, bytes]] = []
    count = load_all_to_pinned(source, [(0, 0), (0, 1), (1, 0), (1, 1)], sink=lambda layer, expert, payload: seen.append((layer, expert, payload)))
    assert count == 4
    assert [(layer, expert) for layer, expert, _ in seen] == [(0, 0), (0, 1), (1, 0), (1, 1)]
    for layer, expert, payload in seen:
        record = table[(layer, expert)]
        assert len(payload) == record.size
        assert payload == source.read(layer, expert)


def test_pinned_bytes_matches_kernel_formula() -> None:
    """routed 全部の pinned byte 数は層×expert×1 expert（実寸法で 63.28 GiB 級）。寸法が 0 以下なら BLOCK。"""
    assert pinned_bytes_for(48, 512, 2_764_808) == 67_947_921_408
    with pytest.raises(BlockError):
        pinned_bytes_for(0, 512, 2_764_808)


def test_nvme_routed_all_blocks() -> None:
    """routed_all=nvme は未実装として BLOCK（設計は報告にある）。cpu だけ通る。"""
    check_routed_all("cpu")
    with pytest.raises(BlockError, match="nvme"):
        check_routed_all("nvme")
    with pytest.raises(BlockError):
        check_routed_all("gpu")
