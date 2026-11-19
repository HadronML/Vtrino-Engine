"""E-H9 段 1: GDN の FLA 経路（fla-core 0.5.2）の配線の検査。CPU で配線、CUDA の値は cuda marker（host の 3060）。

- 配線（CPU）: FLA の kernel の口（l2norm・fused_recurrent・chunk）を、同じ数式の CPU 代用（参照と同じ torch 演算・同じ順）に
  差し替えると、`gdn_fla.gdn_core` の出力・conv context・再帰状態が参照 `ReferenceBackend.gdn` と bit 一致する。
  ここで確かめるのは、q・k を head 展開せずに渡す GVA（i_h = i_hv // (HV//H)）、状態の軸順 [1, HV, K, V]、
  g（log 空間、FP32）・beta（FP32）の形、decode（1 token）と chunk（複数 token）の切替え。
- binding: V1-Flash の BINDING_ID・REQUIRED_ENV・source manifest（byte 一致の写し）を使い回す。環境変数の不足・manifest の
  改変・source の改変は BLOCK。CPU の backend で FLA を選ぶと BLOCK（黙って参照へ戻さない）。
- CUDA: FLA と参照（同じ device の `ReferenceBackend.gdn`）の出力・状態の相対 L2（実寸法の head 構成）。
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from vtrino_engine.backends.base import Geometry
from vtrino_engine.backends.reference import ops
from vtrino_engine.backends.reference.ops import BF, ReferenceBackend
from vtrino_engine.backends.torch_device import gdn_fla
from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
from vtrino_engine.errors import BlockError

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA が無い（Mac は skip。host の 3060 で実行）")


def _geometry() -> Geometry:
    """GVA を持つ小さい構成（key head 2・value head 4。toy は key head 1 で head の割当てを確かめられない）。"""
    base = Geometry.toy()
    return dataclasses.replace(base, key_heads=2, value_heads=4, key_dim=8, value_dim=8)


def _gdn_weights(cfg: Geometry, layer: int, seed: int, device: str = "cpu") -> dict[str, Any]:
    """GDN 1 層の BF16 重み（射影・conv・A_log・dt_bias・norm・out）。値は合成。"""
    gen = torch.Generator().manual_seed(seed)
    p = f"layers.{layer}.linear_attn."
    kh, kd, vh, vd, h = cfg.key_heads, cfg.key_dim, cfg.value_heads, cfg.value_dim, cfg.hidden
    channels = 2 * kh * kd + vh * vd

    def rnd(*shape: int, scale: float = 0.2) -> Any:
        return (torch.randn(shape, generator=gen) * scale).to(BF).to(device)

    return {
        p + "in_proj_qkv.weight": rnd(channels, h), p + "in_proj_a.weight": rnd(vh, h), p + "in_proj_b.weight": rnd(vh, h),
        p + "in_proj_z.weight": rnd(vh * vd, h), p + "conv1d.weight": rnd(channels, cfg.conv_width, scale=0.5),
        p + "A_log": (torch.rand(vh, generator=gen) * 0.5).to(device), p + "dt_bias": (torch.randn(vh, generator=gen) * 0.1).to(device),
        p + "norm.weight": rnd(vd, scale=1.0), p + "out_proj.weight": rnd(h, vh * vd),
    }


class _CpuKernels:
    """FLA の口の CPU 代用。参照（ops.py の gdn）と同じ torch 演算・同じ順で、FLA と同じ入出力の形（GVA・[1,HV,K,V]）を持つ。"""

    def __init__(self, eps: float) -> None:
        self.eps = eps
        self.calls: list[str] = []

    def check(self) -> None:
        """binding の検査の代用（CPU は何もしない）。"""
        self.calls.append("check")

    def l2norm(self, x: Any) -> Any:
        """[1, T, H, K] の BF16 を最後の軸で L2 正規化（FP32 計算、BF16 格納）。"""
        self.calls.append("l2norm")
        return ops.l2_rows(x, self.eps)

    def _scan(self, q: Any, k: Any, v: Any, g: Any, beta: Any, scale: float, h0: Any) -> tuple[Any, Any]:
        hv, h = v.shape[2], q.shape[2]
        head_map = torch.arange(hv) // (hv // h)  # FLA の i_h = i_hv // (HV // H)
        qe, ke = q[0][:, head_map].float() * scale, k[0][:, head_map].float()
        state = h0[0].clone()
        outs = []
        for t in range(q.shape[1]):
            decayed = torch.exp(g[0, t])[:, None, None] * state
            pred = torch.einsum("hk,hkv->hv", ke[t], decayed)
            delta = beta[0, t][:, None] * (v[0, t].float() - pred)
            state = decayed + ke[t][:, :, None] * delta[:, None, :]
            outs.append(torch.einsum("hk,hkv->hv", qe[t], state))
        return ops.bf(torch.stack(outs))[None], state[None]

    def recurrent(self, q: Any, k: Any, v: Any, g: Any, beta: Any, scale: float, h0: Any) -> tuple[Any, Any]:
        """fused_recurrent の代用（decode の 1 token）。"""
        self.calls.append("recurrent")
        return self._scan(q, k, v, g, beta, scale, h0)

    def chunk(self, q: Any, k: Any, v: Any, g: Any, beta: Any, scale: float, h0: Any) -> tuple[Any, Any]:
        """chunk の代用（prefill・検証 block の複数 token）。"""
        self.calls.append("chunk")
        return self._scan(q, k, v, g, beta, scale, h0)


@pytest.mark.parametrize("lengths", [(1,), (3,), (9, 1, 1), (1, 4, 2), (1, 12, 8, 1)])
def test_gdn_core_with_cpu_kernels_matches_the_reference_bit_for_bit(lengths: tuple[int, ...]) -> None:
    """FLA の口を CPU 代用にすると、出力・conv context・再帰状態が参照と bit 一致する（複数回の呼出しで状態を持ち越す）。

    8 token 以下（decode・検証 block）は recurrent、9 token 以上（prefill）は chunk を呼ぶ（`RECURRENT_MAX_TOKENS`）。
    """
    cfg = _geometry()
    layer = 0
    w = _gdn_weights(cfg, layer, seed=3)
    ref = ReferenceBackend("cpu")
    st_ref = ref.new_state(cfg, "r")
    b = TorchDeviceBackend("cpu")
    st_dev = b.new_state(cfg, "d")
    kernels = _CpuKernels(cfg.eps)
    gen = torch.Generator().manual_seed(9)
    for n in lengths:
        x = (torch.randn(n, cfg.hidden, generator=gen) * 0.8).to(BF)
        want = ref.gdn(x, w, st_ref, layer, cfg)
        got = gdn_fla.gdn_forward(b, kernels, x, w, st_dev, layer, cfg)
        assert torch.equal(got, want)
        for key in (f"gdn.{layer}.ctx", f"gdn.{layer}.S"):
            assert torch.equal(st_dev.data[key], st_ref.data[key]), key
    assert gdn_fla.RECURRENT_MAX_TOKENS == 8
    assert kernels.calls.count("recurrent") == sum(1 for n in lengths if n <= 8)
    assert kernels.calls.count("chunk") == sum(1 for n in lengths if n > 8)
    assert kernels.calls.count("l2norm") == 2 * len(lengths)


def test_binding_constants_reuse_the_v1_flash_binding() -> None:
    """BINDING_ID・REQUIRED_ENV・manifest は V1-Flash の binding と同じ（manifest は byte 一致の写し）。"""
    assert gdn_fla.BINDING_ID == "fla-core-0.5.2.triton.gdn.chunk64.gva16x48.external-l2-fp32-gbeta.kv-state"
    assert gdn_fla.REQUIRED_ENV == {"FLA_DISABLE_BACKEND_DISPATCH": "1", "FLA_USE_FAST_OPS": "0",
                                    "FLA_CACHE_MODE": "disabled", "FLA_USE_TMA": "0"}
    manifest = gdn_fla.source_manifest()
    assert manifest["version"] == "0.5.2" and manifest["sdist_sha256"] == gdn_fla.SDIST_SHA256
    assert len(manifest["files"]) == 314
    for name in ("fla/ops/gated_delta_rule/fused_recurrent.py", "fla/ops/gated_delta_rule/chunk.py", "fla/modules/l2norm.py"):
        assert name in manifest["files"]
    raw = (Path(gdn_fla.__file__).with_name("gdn_fla_source_manifest.json")).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == gdn_fla.SOURCE_MANIFEST_SHA256


def test_environment_must_be_fixed_before_import(monkeypatch: pytest.MonkeyPatch) -> None:
    """REQUIRED_ENV が 1 つでも欠ける・違うと BLOCK（FLA の import 前に固定する必要がある）。"""
    for name, value in gdn_fla.REQUIRED_ENV.items():
        monkeypatch.setenv(name, value)
    gdn_fla.validate_environment()
    monkeypatch.setenv("FLA_USE_TMA", "1")
    with pytest.raises(BlockError, match="FLA_USE_TMA"):
        gdn_fla.validate_environment()
    monkeypatch.delenv("FLA_USE_TMA")
    with pytest.raises(BlockError, match="FLA_USE_TMA"):
        gdn_fla.validate_environment()


def test_source_files_are_checked_against_the_manifest(tmp_path: Path) -> None:
    """source の hash の不一致・欠落・root の外は BLOCK。一致すれば hash を返す。"""
    src = tmp_path / "fla" / "ops"
    src.mkdir(parents=True)
    (src / "a.py").write_bytes(b"x = 1\n")
    good = {"fla/ops/a.py": hashlib.sha256(b"x = 1\n").hexdigest()}
    assert gdn_fla.verify_source_files(tmp_path, good) == good
    with pytest.raises(BlockError, match="hash"):
        gdn_fla.verify_source_files(tmp_path, {"fla/ops/a.py": "0" * 64})
    with pytest.raises(BlockError):
        gdn_fla.verify_source_files(tmp_path, {"fla/ops/missing.py": "0" * 64})
    with pytest.raises(BlockError):
        gdn_fla.verify_source_files(tmp_path, {"../a.py": "0" * 64})
    with pytest.raises(BlockError):
        gdn_fla.verify_source_files(tmp_path, {})


def test_manifest_tampering_is_blocked(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """manifest の bytes が固定の SHA と違えば BLOCK（写しの改変を通さない）。"""
    fake = tmp_path / "gdn_fla_source_manifest.json"
    data = json.loads(Path(gdn_fla.__file__).with_name("gdn_fla_source_manifest.json").read_text(encoding="utf-8"))
    data["files"]["fla/__init__.py"] = "0" * 64
    fake.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(gdn_fla, "_manifest_path", lambda: fake)
    with pytest.raises(BlockError, match="manifest"):
        gdn_fla.source_manifest()


def test_fla_gdn_is_rejected_off_cuda_and_unknown_kernels_are_rejected() -> None:
    """CPU の backend で FLA を選ぶと BLOCK（参照へ黙って戻さない）。未知の kernel 名も BLOCK。既定は参照。"""
    with pytest.raises(BlockError, match="CUDA"):
        TorchDeviceBackend("cpu", gdn_kernel="fla")
    with pytest.raises(BlockError, match="gdn_kernel"):
        TorchDeviceBackend("cpu", gdn_kernel="flash")
    b = TorchDeviceBackend("cpu")
    assert b.gdn_kernel == "reference" and b.hooks.resolve("gdn_fla") == "reference"


@needs_cuda
@pytest.mark.parametrize("lengths", [(1, 1, 1), (8, 1), (4, 1), (70, 1, 3)])
def test_fla_gdn_matches_the_reference_on_cuda(lengths: tuple[int, ...]) -> None:
    """実寸法の head 構成（key 16・value 48・dim 128、hidden は縮小）で、FLA と参照（同じ device）の出力・状態の相対 L2 ≤ 1e-2。"""
    for name, value in gdn_fla.REQUIRED_ENV.items():
        if os.environ.get(name) != value:
            pytest.skip("REQUIRED_ENV は import 前に固定する（run_h9.sh が設定する）")
    cfg = dataclasses.replace(Geometry(), hidden=256)
    layer = 0
    w = _gdn_weights(cfg, layer, seed=5, device="cuda:0")
    ref = ReferenceBackend("cuda:0")
    st_ref = ref.new_state(cfg, "r")
    b = TorchDeviceBackend("cuda:0", gdn_kernel="fla")
    st_dev = b.new_state(cfg, "d")
    gen = torch.Generator().manual_seed(2)
    for n in lengths:
        x = (torch.randn(n, cfg.hidden, generator=gen) * 0.8).to(BF).cuda()
        want = ref.gdn(x, w, st_ref, layer, cfg)
        got = b.gdn(x, w, st_dev, layer, cfg)
        b.finite_flush()
        rel = float((got.float() - want.float()).norm() / want.float().norm())
        s_ref, s_dev = st_ref.data[f"gdn.{layer}.S"], st_dev.data[f"gdn.{layer}.S"]
        rel_s = float((s_dev - s_ref).norm() / s_ref.norm())
        assert rel <= 1e-2 and rel_s <= 1e-2, (n, rel, rel_s)
        assert torch.equal(st_dev.data[f"gdn.{layer}.ctx"], st_ref.data[f"gdn.{layer}.ctx"])


@needs_cuda
@pytest.mark.parametrize("block", [4, 8])
def test_fla_gdn_verify_block_equals_token_by_token_decode_on_cuda(block: int) -> None:
    """検証 block（B 個を 1 回、fused_recurrent）と、同じ token を 1 個ずつ decode した GDN の出力・状態が bit 一致する（3060）。"""
    for name, value in gdn_fla.REQUIRED_ENV.items():
        if os.environ.get(name) != value:
            pytest.skip("REQUIRED_ENV は import 前に固定する（run_h9.sh が設定する）")
    cfg = dataclasses.replace(Geometry(), hidden=256)
    w = _gdn_weights(cfg, 0, seed=8, device="cuda:0")
    # E-H10 で CUDA の既定は cuda_graphs on。graph の出力は次の同じ shape の再生で上書きされる（op_graphs の約束）ため、
    # 1 token ずつの出力を並べるこの検査は eager（graph off）で行う（graph の再生と eager の一致は h9_graphs が見る）。
    b = TorchDeviceBackend("cuda:0", gdn_kernel="fla", cuda_graphs=False)
    st_block, st_step = b.new_state(cfg, "blk"), b.new_state(cfg, "step")
    warm = (torch.randn(20, cfg.hidden, generator=torch.Generator().manual_seed(1)) * 0.8).to(BF).cuda()
    b.gdn(warm, w, st_block, 0, cfg)
    b.gdn(warm, w, st_step, 0, cfg)
    x = (torch.randn(block, cfg.hidden, generator=torch.Generator().manual_seed(2)) * 0.8).to(BF).cuda()
    got = b.gdn(x, w, st_block, 0, cfg)
    steps = torch.cat([b.gdn(x[i:i + 1], w, st_step, 0, cfg) for i in range(block)])
    b.finite_flush()
    assert torch.equal(got, steps)
    assert torch.equal(st_block.data["gdn.0.S"], st_step.data["gdn.0.S"])
