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


def test_copy_rejects_out_of_range_slot_and_size() -> None:
    """slot 番号と payload の byte 数を、CUDA を呼ぶ前に検査する（CUDA 状態の初期化は不要）。"""
    backend = object.__new__(cuda_copy.CudaCopyBackend)
    backend._slots = 2
    backend._payload_bytes = 4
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
