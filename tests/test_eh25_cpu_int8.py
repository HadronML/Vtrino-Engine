"""CPU routed MoE の INT8（q8_16 × 2×E2M1）経路と、連続 stage_down_pairs・直接 BF16 resp 書出しの単体テスト。"""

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

from tests.test_cpu_native import _case, _pack
from vtrino_engine.backends.cpu import native
from vtrino_engine.backends.reference.ops import ReferenceBackend
from vtrino_engine.backends.torch_device.ram_handshake import RamHandshake

BF = torch.bfloat16
HERE = Path(__file__).parent


@pytest.fixture(scope="module")
def moe() -> Iterator[native.NativeMoE]:
    if not Path(native.__file__).with_name(native.LIB_NAME).is_file():
        native.build()
    shared = native.NativeMoE.shared()
    yield shared
    shared.set_path(shared.auto_path)


def test_cpu_int8_matches_scalar_int8_and_reference(moe: native.NativeMoE) -> None:
    """SIMD INT8 経路が scalar_int8 と一致し、参照 FP32/BF16 と q8_16 誤差範囲内で一致すること。"""
    x, route, bank = _case(42, 4, 256, 128, 14)
    emap = {e: e for e in bank}
    want_ref = ReferenceBackend().routed_moe(x, route, bank, emap).float()

    moe.set_path("scalar_int8")
    got_scalar = moe.routed_moe(x, route, bank, emap).float()

    chosen = moe.set_int8(True)
    got_simd = moe.routed_moe(x, route, bank, emap).float()

    # SIMD INT8 と scalar_int8 は同一量子化・同一整数内積（4-lane FP32 加算順の微小差のみ）
    diff_simd = float((got_simd - got_scalar).abs().max())
    assert diff_simd <= 1e-2, f"path={chosen} max diff vs scalar_int8 = {diff_simd}"

    # 参照との相対誤差は q8_16 量子化の微小範囲内（cos 類似度 > 0.999）
    cos = float(torch.nn.functional.cosine_similarity(got_simd.reshape(1, -1), want_ref.reshape(1, -1)).item())
    assert cos > 0.999, f"path={chosen} cosine vs reference = {cos}"


def test_cpu_int8_handshake_matches_pairs_raw(moe: native.NativeMoE) -> None:
    """RamHandshake の直接 BF16 resp 書出しが INT8 経路で routed_pairs_raw と bit 一致すること。"""
    n, hidden, inter, experts = 4, 256, 128, 12
    x, route, bank = _case(99, n, hidden, inter, experts)
    pool, offsets, _nbytes = _pack(bank)
    layout = native.ExpertLayout.from_offsets(offsets, hidden=hidden, inter=inter)

    moe.set_int8(True)
    hs = RamHandshake(torch.device("cpu"), layers=1, layout=layout, max_rows=8, moe=moe)
    try:
        addrs = np.array([pool[e].ctypes.data if e < experts else 0 for e in range(512)], dtype=np.uint64)
        hs.set_layer_addresses(0, addrs)
        hs.publish(0, route.ids, x)
        pairs_hs = torch.zeros((n * 10, hidden), dtype=BF)
        hs.collect(pairs_hs)

        # 参照: routed_pairs_raw
        flat = route.ids.numpy().reshape(-1)
        order = np.argsort(flat, kind="stable")
        uniq, first = np.unique(flat[order], return_index=True)
        bases = np.array([pool[int(e)].ctypes.data for e in uniq], dtype=np.uint64)
        start = np.append(first, flat.size).astype(np.int32)
        tok = (order // 10).astype(np.int32)
        pair = order.astype(np.int32)
        raw_pairs = moe.routed_pairs_raw(x, bases, start, tok, pair, layout, pairs=n * 10)
        want = torch.from_numpy(raw_pairs).to(BF)
        assert torch.equal(pairs_hs, want)
    finally:
        hs.close()
        moe.set_int8(False)


@pytest.mark.skipif(sys.platform != "darwin" or platform.machine() != "arm64" or shutil.which("arch") is None,
                    reason="Apple Silicon の Rosetta で x86 AVX2_INT8 経路を検査する")
def test_avx2_int8_matches_scalar_int8_under_rosetta(tmp_path: Path) -> None:
    """x86_64 AVX2_INT8 が scalar_int8 と一致することを Rosetta 上で検証する。"""
    harness = tmp_path / "int8_harness.c"
    harness.write_text(r"""
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int vt_init(int threads);
extern int vt_set_path(int path);
extern long vt_scratch_bytes(int R, int H, int I, int n_exp, int assignments);
extern int vt_dot_rows(const uint8_t *codes, const uint8_t *scales, int O, int K, float glob,
                       const uint16_t *xb, int nt, float *out, uint8_t *scratch);

int main(void) {
    if (vt_init(2) < 0) return 1;
    const int O = 32, K = 256, NT = 4;
    uint8_t codes[O * (K / 2)], scales[O * (K / 16)];
    uint16_t xb[NT * K];
    uint32_t s = 1234567u;
    for (int i = 0; i < (int)sizeof(codes); i++) { s = s * 1664525u + 1013904223u; codes[i] = (uint8_t)(s >> 24); }
    for (int i = 0; i < (int)sizeof(scales); i++) { s = s * 1664525u + 1013904223u; scales[i] = (uint8_t)((s >> 24) & 0x5F) + 0x10; }
    for (int i = 0; i < NT * K; i++) {
        s = s * 1664525u + 1013904223u;
        float v = ((float)(int32_t)(s >> 8) / 8388608.0f) - 1.0f;
        uint32_t u; memcpy(&u, &v, 4);
        xb[i] = (uint16_t)(u >> 16);
    }
    float out_s[O * NT], out_a[O * NT];
    uint8_t *scratch = aligned_alloc(64, (size_t)NT * K * 4 + 256 * 64 + 64);
    if (vt_set_path(4) != 4) return 2;  /* PATH_SCALAR_INT8 */
    if (vt_dot_rows(codes, scales, O, K, 0.25f, xb, NT, out_s, scratch) != 0) return 3;
    if (vt_set_path(5) != 5) return 4;  /* PATH_AVX2_INT8 */
    if (vt_dot_rows(codes, scales, O, K, 0.25f, xb, NT, out_a, scratch) != 0) return 5;
    float max_rel = 0.0f;
    for (int i = 0; i < O * NT; i++) {
        float d = fabsf(out_s[i] - out_a[i]) / (1.0f + fabsf(out_s[i]));
        if (d > max_rel) max_rel = d;
    }
    free(scratch);
    if (max_rel > 1e-5f) { fprintf(stderr, "max_rel=%g\n", max_rel); return 6; }
    return 0;
}
""")
    exe = tmp_path / "int8_harness"
    cmd = [os.environ.get("CC", "cc"), "-arch", "x86_64", "-O2", "-std=c11", "-ffp-contract=off", "-Wall", "-Werror", "-pthread",
           "-o", str(exe), str(harness), str(native.CSRC), "-lm"]
    built = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if built.returncode != 0 and "tapi" in built.stderr:
        pytest.skip("この SDK の linker が x86_64 を作れない（SDKROOT で旧 SDK を指定する）")
    assert built.returncode == 0, built.stderr
    ran = subprocess.run(["arch", "-x86_64", str(exe)], capture_output=True, text=True, check=False)
    assert ran.returncode == 0, ran.stderr


def test_cpu_int8_speed_real_dims(moe: native.NativeMoE) -> None:
    """実寸法 (H=2560, I=640, n=4, 16 experts) で INT8 経路が正常に動作し速度を計測できること。"""
    n, hidden, inter, experts = 4, 2560, 640, 16
    x, route, bank = _case(7, n, hidden, inter, experts)
    pool, offsets, _nbytes = _pack(bank)
    layout = native.ExpertLayout.from_offsets(offsets, hidden=hidden, inter=inter)
    flat = route.ids.numpy().reshape(-1)
    order = np.argsort(flat, kind="stable")
    uniq, first = np.unique(flat[order], return_index=True)
    bases = np.array([pool[int(e)].ctypes.data for e in uniq], dtype=np.uint64)
    start = np.append(first, flat.size).astype(np.int32)
    tok = (order // 10).astype(np.int32)
    pair = order.astype(np.int32)

    moe.set_int8(False)
    moe.routed_pairs_raw(x, bases, start, tok, pair, layout, pairs=n * 10)
    t0 = time.perf_counter()
    for _ in range(3):
        moe.routed_pairs_raw(x, bases, start, tok, pair, layout, pairs=n * 10)
    t_fp = (time.perf_counter() - t0) / 3.0

    moe.set_int8(True)
    moe.routed_pairs_raw(x, bases, start, tok, pair, layout, pairs=n * 10)
    t0 = time.perf_counter()
    for _ in range(3):
        moe.routed_pairs_raw(x, bases, start, tok, pair, layout, pairs=n * 10)
    t_i8 = (time.perf_counter() - t0) / 3.0
    moe.set_int8(False)
    print(f"CPU real-dim 1-layer (16 exp, n=4): auto={t_fp*1000:.2f}ms int8={t_i8*1000:.2f}ms speedup={t_fp/t_i8:.2f}x")
    assert t_i8 > 0
