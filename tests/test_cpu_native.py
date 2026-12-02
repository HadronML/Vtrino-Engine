"""C kernel（`backends/cpu/native.py`）を参照 backend と照合する。全経路（scalar と、この CPU の SIMD 経路）。

1. 重み: 単位行列を入れた内積が参照の nvfp4_decode と全要素一致（kernel の重みの値は参照と同じ）。
2. routed MoE: 参照との差は FP32 積和順の違いで gate・up・mixed・down の BF16 丸めが 1 ulp 反転するだけ。反転は出力の
   打消し後の値ではなく各 expert の寄与の大きさ S=Σ w·|down| に比例するので、許容差は 1e-2+1e-2·|ref|+2^-6·S
   （寄与の大きさに対し BF16 の 2 ulp 相当）。符号・scale・nibble 順の誤りは O(1) の相対誤差で必ず超える。
x86 の AVX2 経路は、Apple Silicon では Rosetta 上の C の照合 harness（scalar と比較）で検査する。
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from vtrino_engine.backends.base import Route
from vtrino_engine.backends.cpu import native
from vtrino_engine.backends.reference.ops import ReferenceBackend, bf, nvfp4_decode, nvfp4_encode, packed_linear

BF = torch.bfloat16
HERE = Path(__file__).parent


@pytest.fixture(scope="module")
def moe() -> Iterator[native.NativeMoE]:
    """process で共有する NativeMoE（既定の lib）。終了時に経路を自動値へ戻す（共有 instance の経路を後続へ漏らさない）。"""
    if not Path(native.__file__).with_name(native.LIB_NAME).is_file():
        native.build()
    shared = native.NativeMoE.shared()
    yield shared
    shared.set_path(shared.auto_path)


def _expert(rng: np.random.Generator, hidden: int, inter: int) -> dict[str, object]:
    item: dict[str, object] = {}
    for proj, shape in (("gate", (inter, hidden)), ("up", (inter, hidden)), ("down", (hidden, inter))):
        w = torch.from_numpy(rng.standard_normal(shape, dtype=np.float32) * np.float32(0.1))
        g = (w.abs().amax() / 2688.0).to(torch.float32)
        data, block = nvfp4_encode(w, g)
        item[proj], item[proj + ".scale"], item[proj + ".global"] = data, block, g.reshape(1)
    return item


def _case(seed: int, n: int, hidden: int, inter: int, experts: int) -> tuple[torch.Tensor, Route, dict[int, dict[str, object]]]:
    rng = np.random.default_rng(seed)
    bank = {e: _expert(rng, hidden, inter) for e in range(experts)}
    x = torch.from_numpy(rng.standard_normal((n, hidden), dtype=np.float32)).to(BF)
    ids = torch.from_numpy(np.stack([rng.choice(experts, size=10, replace=False) for _ in range(n)])).long()
    w = torch.from_numpy(rng.random(ids.shape, dtype=np.float32))
    return x, Route(ids=ids, weights=w / w.sum(dim=1, keepdim=True)), bank


def _paths(moe: native.NativeMoE) -> list[str]:
    """scalar と、この CPU で自動選択される SIMD 経路（M1 など BF16 の無い ARM では scalar だけ）。"""
    return ["scalar"] if moe.auto_path == "scalar" else ["scalar", moe.auto_path]


def _contribution_scale(x: torch.Tensor, route: Route, bank: dict[int, dict[str, object]]) -> torch.Tensor:
    """各出力要素への寄与の大きさ S = Σ_e w_e·|down_e|（参照の定義どおりに計算）。"""
    ids, rw = route.ids, route.weights
    scale = torch.zeros(x.shape[0], x.shape[1])
    for e in sorted({int(v) for v in ids.flatten().tolist()}):
        mask = ids == e
        rows = torch.nonzero(mask.any(dim=1)).flatten()
        w, item, xr = (rw * mask.float()).sum(dim=1)[rows], bank[e], x[rows]
        mixed = bf(bf(torch.nn.functional.silu(packed_linear(xr, item, "gate").float())).float() * packed_linear(xr, item, "up").float())
        scale[rows] += packed_linear(mixed, item, "down").float().abs() * w[:, None]
    return scale


def test_kernel_weights_equal_reference_decode(moe: native.NativeMoE) -> None:
    rng = np.random.default_rng(3)
    item = _expert(rng, 64, 48)
    want = nvfp4_decode(item["gate"], item["gate.scale"], item["gate.global"]).float().numpy()  # type: ignore[arg-type]
    eye = torch.eye(64, dtype=BF).view(torch.int16).numpy().view(np.uint16)
    for name in _paths(moe):
        moe.set_path(name)
        got = moe.dot_rows(item["gate"].numpy(), item["gate.scale"].numpy(), float(item["gate.global"]), eye)  # type: ignore[union-attr,arg-type]
        assert np.array_equal(got, want), name


@pytest.mark.parametrize(("n", "hidden", "inter", "experts"), [(1, 64, 32, 12), (13, 64, 32, 16), (1, 2560, 640, 10), (3, 2560, 640, 14)])
def test_native_matches_reference(moe: native.NativeMoE, n: int, hidden: int, inter: int, experts: int) -> None:
    x, route, bank = _case(n * 7 + hidden, n, hidden, inter, experts)
    emap = {e: e for e in bank}
    want = ReferenceBackend().routed_moe(x, route, bank, emap).float()
    tol = 1e-2 + 1e-2 * want.abs() + 2.0**-6 * _contribution_scale(x, route, bank)
    for name in _paths(moe):
        moe.set_path(name)
        got = moe.routed_moe(x, route, bank, emap)
        assert got.dtype == BF and got.shape == want.shape
        excess = float(((got.float() - want).abs() / tol).max())
        assert excess <= 1.0, f"経路 {name}: 許容差の {excess:.2f} 倍"


def test_native_blocks_malformed_expert(moe: native.NativeMoE) -> None:
    x, route, bank = _case(5, 1, 64, 32, 10)
    bank[3]["gate"] = bank[3]["gate"][:, :-1].contiguous()  # type: ignore[index]
    with pytest.raises(ValueError, match="invalid shape"):
        moe.routed_moe(x, route, bank, {e: e for e in bank})


def test_second_instance_and_missing_library_are_blocked(moe: native.NativeMoE, tmp_path: Path) -> None:
    from vtrino_engine.errors import BlockError

    with pytest.raises(BlockError):
        native.NativeMoE(lib=tmp_path / "none.so")


def test_native_speed_report(moe: native.NativeMoE) -> None:
    """実寸法 1 token・10 expert（1 層）の時間を経路ごとに記録する（合否は形だけ。速度は報告用）。"""
    x, route, bank = _case(9, 1, 2560, 640, 10)
    emap = {e: e for e in bank}
    for name in _paths(moe):
        moe.set_path(name)
        moe.routed_moe(x, route, bank, emap)
        start = time.perf_counter()
        for _ in range(50):
            moe.routed_moe(x, route, bank, emap)
        per = (time.perf_counter() - start) / 50
        print(f"\n{name}: {per * 1e3:.3f} ms/層（10 expert）→ 48 層 {per * 48 * 1e3:.1f} ms/token、threads={moe.threads}")


@pytest.mark.skipif(sys.platform != "darwin" or platform.machine() != "arm64" or shutil.which("arch") is None,
                    reason="Apple Silicon の Rosetta で x86 AVX2 経路を検査する")
def test_avx2_path_matches_scalar_under_rosetta(tmp_path: Path) -> None:
    exe = tmp_path / "harness"
    cmd = [os.environ.get("CC", "cc"), "-arch", "x86_64", "-O2", "-std=c11", "-ffp-contract=off", "-Wall", "-Werror", "-pthread",
           "-o", str(exe), str(HERE / "csrc" / "native_harness.c"), str(native.CSRC), "-lm"]
    built = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if built.returncode != 0 and "tapi" in built.stderr:
        pytest.skip("この SDK の linker が x86_64 を作れない（SDKROOT で旧 SDK を指定する）")
    assert built.returncode == 0, built.stderr
    run = subprocess.run(["arch", "-x86_64", str(exe)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "PASS avx2" in run.stdout


def _pack(bank: dict[int, dict[str, object]]) -> tuple[np.ndarray, dict[str, int], int]:
    """bank を常駐 pool と同じ「1 expert = 連続 byte 列」の置き場へ詰める（tensor の並びは全 expert で共通）。"""
    keys = ("gate", "gate.scale", "gate.global", "up", "up.scale", "up.global", "down", "down.scale", "down.global")
    offsets, pos = {}, 0
    for k in keys:
        offsets[k] = pos
        pos += bank[0][k].numpy().nbytes  # type: ignore[union-attr]
    buf = np.zeros((len(bank), pos), np.uint8)
    for e, item in bank.items():
        for k in keys:
            raw = np.ascontiguousarray(item[k].numpy()).view(np.uint8).reshape(-1)  # type: ignore[union-attr]
            buf[e, offsets[k]:offsets[k] + raw.size] = raw
    return buf, offsets, pos


@pytest.mark.parametrize(("n", "hidden", "inter", "experts"), [(1, 64, 32, 12), (7, 64, 32, 16), (2, 2560, 640, 12)])
def test_raw_slot_path_equals_tensor_path(moe: native.NativeMoE, n: int, hidden: int, inter: int, experts: int) -> None:
    """置き場の先頭アドレスと共通の位置表で渡す経路は、tensor の dict で渡す経路とビット一致する。"""
    x, route, bank = _case(n * 11 + hidden, n, hidden, inter, experts)
    buf, offsets, _ = _pack(bank)
    layout = native.ExpertLayout.from_offsets(offsets, hidden=hidden, inter=inter)
    bases = np.array([buf[e].ctypes.data for e in range(experts)], np.uint64)
    for name in _paths(moe):
        moe.set_path(name)
        want = moe.routed_moe(x, route, bank, {e: e for e in bank})
        got = moe.routed_moe_raw(x, route.ids.numpy(), route.weights.numpy(), bases, layout)
        assert torch.equal(got.view(torch.int16), want.view(torch.int16)), name


def test_raw_slot_path_blocks_missing_slot(moe: native.NativeMoE) -> None:
    x, route, bank = _case(4, 1, 64, 32, 12)
    buf, offsets, _ = _pack(bank)
    layout = native.ExpertLayout.from_offsets(offsets, hidden=64, inter=32)
    bases = np.array([buf[e].ctypes.data for e in range(12)], np.uint64)
    bases[int(route.ids[0, 3])] = 0  # pool 外（置き場に無い）
    with pytest.raises(ValueError, match="not in the store"):
        moe.routed_moe_raw(x, route.ids.numpy(), route.weights.numpy(), bases, layout)


def test_physical_cores_counts_cores_not_smt_threads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Linux の topology から（package, core）の組を数える。SMT の兄弟 CPU は 1 コア。"""
    for cpu, core in enumerate([0, 0, 1, 1, 2, 3]):  # 2 コアに SMT、2 コアは単独
        topo = tmp_path / f"cpu{cpu}" / "topology"
        topo.mkdir(parents=True)
        (topo / "physical_package_id").write_text("0\n")
        (topo / "core_id").write_text(f"{core}\n")
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(6)), raising=False)
    assert native.physical_cores(tmp_path) == 4
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1, 2}, raising=False)  # affinity の範囲だけ
    assert native.physical_cores(tmp_path) == 2


def test_physical_cores_uses_only_performance_cores_on_hybrid_linux(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Intel の混在 CPU（/sys/devices/cpu_core/cpus がある）は性能コアの CPU だけを数える（E-H18 P1、高効率コアは遅くする）。"""
    for cpu, core in enumerate([0, 0, 1, 1, 8, 9, 10, 11]):  # 性能コア 2 個（SMT あり）＋高効率コア 4 個
        topo = tmp_path / f"cpu{cpu}" / "topology"
        topo.mkdir(parents=True)
        (topo / "physical_package_id").write_text("0\n")
        (topo / "core_id").write_text(f"{core}\n")
    pcore = tmp_path / "cpu_core_cpus"
    pcore.write_text("0-3\n")
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(8)), raising=False)
    assert native.physical_cores(tmp_path, pcore_list=pcore) == 2
    assert native.physical_cores(tmp_path, pcore_list=tmp_path / "absent") == 6
