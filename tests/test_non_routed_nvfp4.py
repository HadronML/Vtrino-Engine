"""Tests for `non-routed-nvfp4/` overlay conversion, preflight, loader, CLI, and MLX fused Metal kernels."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from tests.dflash2_dist_support import write_distribution_with_drafter
from tests.test_dist import materials as build_dist_materials
from vtrino_engine import cli
from vtrino_engine.backends.reference.loader import load_distribution
from vtrino_engine.backends.reference.ops import ReferenceBackend
from vtrino_engine.dist import build as dist_build
from vtrino_engine.dist import verify as dist_verify
from vtrino_engine.dist.contract import DENSE_FP8_COMPONENTS
from vtrino_engine.dist.io import json_bytes, read_json
from vtrino_engine.dist.non_routed_nvfp4 import convert_non_routed_nvfp4
from vtrino_engine.dist.preflight import preflight
from vtrino_engine.engine import Engine, EngineConfig, toy_geometry
from vtrino_engine.errors import BlockError
from vtrino_engine.routed.dynamic_types import DynamicPolicy


def _metal_available() -> bool:
    try:
        import mlx.core as mx

        return bool(mx.default_device().type == mx.DeviceType.gpu)
    except ImportError:
        return False


metal_only = pytest.mark.skipif(not _metal_available(), reason="requires Apple Silicon Metal (MLX GPU)")


def _build_toy_dist_with_fp8(tmp_path: Path) -> tuple[Path, str]:
    """Create a minimal synthetic distribution with FP8 layer matrices (width multiple of 16) + manifest."""
    # toy_geometry() has hidden=16, streams=4 (width=64), inter=16, key_dim=8, key_heads=2, value_heads=2, value_dim=8
    cfg = toy_geometry()
    sha = write_distribution_with_drafter(tmp_path, cfg, block=4)
    return tmp_path, sha


def test_non_routed_nvfp4_convert_load_and_reference_forward(tmp_path: Path) -> None:
    """Converting `non-routed/` -> `non-routed-nvfp4/` updates manifest, passes preflight, and runs cleanly."""
    root, old_sha = _build_toy_dist_with_fp8(tmp_path)

    # Without non-routed-nvfp4/, requesting non_routed_nvfp4=True must BLOCK cleanly
    with pytest.raises(BlockError, match="non-routed-nvfp4/"):
        load_distribution(root, manifest_sha256=old_sha, non_routed_nvfp4=True)

    # Convert layer FP8 weights -> non-routed-nvfp4/ and pin into manifest
    report = convert_non_routed_nvfp4(root, update_manifest=True, device="cpu")
    assert report["status"] == "CONVERTED"
    assert report["files"] > 0
    assert report["tensors"] > 0
    assert report["saved_bytes"] > 0
    new_sha = str(report["new_manifest_sha256"])
    assert new_sha != old_sha
    assert not (root / "non-routed-nvfp4" / "global.safetensors").exists()

    # Overwrite guard blocks re-running without --overwrite
    with pytest.raises(BlockError, match="already contains"):
        convert_non_routed_nvfp4(root, update_manifest=False, overwrite=False, device="cpu")

    # Preflight passes with the new manifest SHA
    verified = preflight(root, manifest_sha256=new_sha)
    assert any(k.startswith("non-routed-nvfp4/layer-") for k in verified.manifest["files"])

    # Default (non_routed_nvfp4=False) still loads original FP8 weights untouched
    loaded_fp8 = load_distribution(root, manifest_sha256=new_sha, verified=verified, non_routed_nvfp4=False)
    assert "layers.0.linear_attn.in_proj_qkv.weight.global" not in loaded_fp8.weights
    assert loaded_fp8.weights["lm_head.weight.scale"].dtype == torch.bfloat16

    # Overlay (non_routed_nvfp4=True) loads NVFP4 triples for layer FP8 weights while keeping lm_head FP8
    loaded_nv4 = load_distribution(root, manifest_sha256=new_sha, verified=verified, non_routed_nvfp4=True)
    qkv_k = "layers.0.linear_attn.in_proj_qkv.weight"
    assert loaded_nv4.weights[qkv_k].dtype == torch.uint8
    assert loaded_nv4.weights[qkv_k + ".scale"].dtype == torch.uint8
    assert loaded_nv4.weights[qkv_k + ".global"].dtype == torch.float32
    assert loaded_nv4.weights[qkv_k].shape[1] * 2 == loaded_fp8.weights[qkv_k].shape[1]
    # lm_head stays FP8
    assert "lm_head.weight.global" not in loaded_nv4.weights
    assert loaded_nv4.weights["lm_head.weight.scale"].dtype == torch.bfloat16

    # ReferenceBackend executes forward cleanly with NVFP4 dense weights
    ref_b = ReferenceBackend("cpu")
    eng_cfg = EngineConfig(
        p2t_budget_slots=int(verified.manifest["budget"]),
        dynamic_policy=DynamicPolicy(),
        speculative=None,
        non_routed_nvfp4=True,
    )
    eng_ref = Engine.from_distribution(root, manifest_sha256=new_sha, config=eng_cfg, backend=ref_b, verified=verified)
    ex_ref, _ = eng_ref._prepare((1, 2, 3, 4), effort="low")
    out_ref = ex_ref.forward((1, 2, 3, 4), phase="prefill", last_only=False)
    assert torch.isfinite(out_ref.logits).all()

    # If MLX Metal GPU is available, verify MLXBackend end-to-end parity against ReferenceBackend on NVFP4 weights
    if _metal_available():
        import mlx.core as mx

        from vtrino_engine.backends.mlx.backend import MLXBackend

        mlx_b = MLXBackend(fp8_kernel=True, gdn_kernel=True, routed_kernel=True)
        eng_mlx = Engine.from_distribution(root, manifest_sha256=new_sha, config=eng_cfg, backend=mlx_b, verified=verified)
        assert len(mlx_b._exact_nvfp4) == report["tensors"]
        ex_mlx, _ = eng_mlx._prepare((1, 2, 3, 4), effort="low")
        out_mlx = ex_mlx.forward((1, 2, 3, 4), phase="prefill", last_only=False)
        mx.eval(out_mlx.logits)
        lg_ref = out_ref.logits.float().numpy()
        lg_mlx = np.array(out_mlx.logits.astype(mx.float32))
        rel = float(np.linalg.norm(lg_mlx - lg_ref) / max(1e-8, float(np.linalg.norm(lg_ref))))
        assert rel < 5e-2, f"MLX vs Reference NVFP4 48-layer forward rel_l2={rel}"
        assert mlx_b.route_counts.get("nvfp4_dense_kernel", 0) > 0
        assert mlx_b.route_counts.get("nvfp4_dense_hc", 0) > 0
        assert mlx_b.route_counts.get("nvfp4_dense_swiglu", 0) > 0


def test_dist_verify_non_routed_nvfp4_and_partial_rejection(tmp_path: Path) -> None:
    """`dist.verify` accepts a complete `non-routed-nvfp4/` overlay and rejects a partial subset."""
    import hashlib

    plan, digest = build_dist_materials(tmp_path / "inputs", components=DENSE_FP8_COMPONENTS)
    out = tmp_path / "dist"
    dist_build(plan, expected_sha256=digest, output=out)
    report = convert_non_routed_nvfp4(out, update_manifest=True, device="cpu")
    assert report["files"] == 2
    new_sha = str(report["new_manifest_sha256"])

    v_res = dist_verify(out, manifest_sha256=new_sha)
    assert v_res["status"] == "toy-verified"
    assert v_res["manifest_sha256"] == new_sha

    # Dropping a single non-routed-nvfp4 layer must still BLOCK in dist.verify
    manifest_path = out / "vtrino-manifest.json"
    manifest = read_json(manifest_path)
    nv4_keys = sorted(k for k in manifest["files"] if k.startswith("non-routed-nvfp4/"))
    drop_key = nv4_keys[-1]
    del manifest["files"][drop_key]
    (out / drop_key).unlink()
    raw = json_bytes(manifest)
    manifest_path.write_bytes(raw)
    bad_sha = hashlib.sha256(raw).hexdigest()
    with pytest.raises(BlockError, match="missing or extra files"):
        dist_verify(out, manifest_sha256=bad_sha)


def test_cli_non_routed_nvfp4_flags_and_orthogonality(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`--non-routed-nvfp4` is independent of `--fast` across serve/run/chat and rejects `--toy` / `--attach`."""
    captured: list[dict[str, Any]] = []

    def _fake_serve(**kw: Any) -> int:
        captured.append(kw)
        return 0

    monkeypatch.setattr("vtrino_engine.serve.run_distribution_server", _fake_serve)
    sha = "a" * 64

    # 1. vtrino serve: --non-routed-nvfp4 alone (fast_mode=False)
    assert cli.main(["serve", "--root", str(tmp_path), "--manifest-sha256", sha, "--backend", "reference", "--non-routed-nvfp4"]) == 0
    assert captured[-1]["non_routed_nvfp4"] is True
    assert captured[-1]["fast_mode"] is False

    # 2. vtrino serve: --fast alone (non_routed_nvfp4=False)
    assert cli.main(["serve", "--root", str(tmp_path), "--manifest-sha256", sha, "--backend", "reference", "--fast"]) == 0
    assert captured[-1]["non_routed_nvfp4"] is False
    assert captured[-1]["fast_mode"] is True

    # 3. vtrino serve: both combined
    assert cli.main(["serve", "--root", str(tmp_path), "--manifest-sha256", sha, "--backend", "reference", "--fast", "--non-routed-nvfp4"]) == 0
    assert captured[-1]["non_routed_nvfp4"] is True
    assert captured[-1]["fast_mode"] is True

    # 4. Reject --non-routed-nvfp4 with --toy across serve, run, chat and with --attach in chat
    assert cli.main(["serve", "--toy", "--backend", "reference", "--non-routed-nvfp4"]) == 2
    assert "--non-routed-nvfp4 cannot be combined with --toy" in capsys.readouterr().err
    assert cli.main(["run", "--toy", "--non-routed-nvfp4"]) == 2
    assert "--non-routed-nvfp4 cannot be combined with --toy" in capsys.readouterr().err
    assert cli.main(["chat", "--toy", "--non-routed-nvfp4"]) == 2
    assert "--non-routed-nvfp4 cannot be combined with --toy" in capsys.readouterr().err
    assert cli.main(["chat", "--attach", "--non-routed-nvfp4"]) == 2
    assert "--non-routed-nvfp4 cannot be combined with --attach" in capsys.readouterr().err


@metal_only
def test_mlx_nvfp4_dense_kernels_parity() -> None:
    """All fused Metal NVFP4 non-routed kernels match `quant.nvfp4_decode` reference across decode and prefill shapes."""
    import mlx.core as mx

    from vtrino_engine.backends.mlx import nvfp4_dense_kernel as nkd
    from vtrino_engine.backends.mlx import quant as mq
    from vtrino_engine.backends.mlx.backend import _hc_down_silu_c, _hc_inject_c, _hc_mix_post_c, _shared_scale_c, _shared_swiglu_c

    rng = np.random.default_rng(202612)

    def _mk_nv4(o: int, k: int) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
        wf = mx.array((rng.standard_normal((o, k)) * 0.2).astype(np.float32))
        g_val = float(np.float32(max(float(mx.max(mx.abs(wf)).item()) / 2688.0, 1e-12)))
        g1 = mx.array([g_val], dtype=mx.float32)
        packed, block = mq.nvfp4_encode(wf, g1[0])
        w_u32 = mx.contiguous(packed).view(mx.uint32)
        ref_bf = mq.nvfp4_decode(packed, block, g1)
        mx.eval(packed, block, g1, w_u32, ref_bf)
        return packed, block, g1, w_u32, ref_bf

    def _rel(a: mx.array, b: mx.array) -> float:
        an = np.array(a.astype(mx.float32))
        bn = np.array(b.astype(mx.float32))
        return float(np.linalg.norm(an - bn) / max(1e-8, float(np.linalg.norm(bn))))

    # 1. nvfp4_verify_scales: valid=0, NaN scale=1, non-positive global=1
    _p, sc0, g0, wu0, ref0 = _mk_nv4(128, 256)
    f_ok = nkd.nvfp4_verify_scales(sc0, g0)
    sc_bad = np.array(sc0, dtype=np.uint8)
    sc_bad[3, 2] = 0x7F
    f_nan = nkd.nvfp4_verify_scales(mx.array(sc_bad), g0)
    f_neg = nkd.nvfp4_verify_scales(sc0, mx.array([0.0], dtype=mx.float32))
    mx.eval(f_ok, f_nan, f_neg)
    assert int(f_ok.item()) == 0
    assert int(f_nan.item()) == 1
    assert int(f_neg.item()) == 1

    # 2. nvfp4_dequant_bf16: bit-exact 0.0 diff vs quant.nvfp4_decode
    dq = nkd.nvfp4_dequant_bf16(wu0, sc0, g0, o=128, k=256)
    mx.eval(dq)
    assert float(mx.max(mx.abs(dq.astype(mx.float32) - ref0.astype(mx.float32))).item()) == 0.0

    # 3. nvfp4_linear: both general qmm path (N=1,4,8) and large 2R path (O=4096, K=2560, N=4)
    for n_tok in (1, 4, 8):
        x = mx.array((rng.standard_normal((n_tok, 256)) * 0.3).astype(np.float32)).astype(mx.bfloat16)
        y_bf = nkd.nvfp4_linear(x, wu0, sc0, g0, o=128, k=256, out_dtype=mx.bfloat16)
        y_f32 = nkd.nvfp4_linear(x, wu0, sc0, g0, o=128, k=256, out_dtype=mx.float32)
        y_ref = mx.matmul(x, ref0.T)
        mx.eval(y_bf, y_f32, y_ref)
        assert _rel(y_bf, y_ref) < 5e-3
        assert _rel(y_f32, y_ref) < 5e-3

    _, sc_big, g_big, wu_big, ref_big = _mk_nv4(4096, 2560)
    x_big = mx.array((rng.standard_normal((4, 2560)) * 0.2).astype(np.float32)).astype(mx.bfloat16)
    y_big = nkd.nvfp4_linear(x_big, wu_big, sc_big, g_big, o=4096, k=2560)
    y_big_ref = mx.matmul(x_big, ref_big.T)
    mx.eval(y_big, y_big_ref)
    assert _rel(y_big, y_big_ref) < 3e-3

    # 4. nvfp4_linear_pair & nvfp4_linear_triple
    _, sc1, g1, wu1, ref1 = _mk_nv4(256, 2560)
    _, sc2, g2, wu2, ref2 = _mk_nv4(192, 2560)
    _, sc3, g3, wu3, ref3 = _mk_nv4(128, 2560)
    p1, p2 = nkd.nvfp4_linear_pair(x_big, wu1, sc1, g1, wu2, sc2, g2, o1=256, o2=192, k=2560)
    t1, t2, t3 = nkd.nvfp4_linear_triple(x_big, wu1, sc1, g1, wu2, sc2, g2, wu3, sc3, g3, o1=256, o2=192, o3=128, k=2560)
    r1, r2, r3 = mx.matmul(x_big, ref1.T), mx.matmul(x_big, ref2.T), mx.matmul(x_big, ref3.T)
    mx.eval(p1, p2, t1, t2, t3, r1, r2, r3)
    assert _rel(p1, r1) < 3e-3 and _rel(p2, r2) < 3e-3
    assert _rel(t1, r1) < 3e-3 and _rel(t2, r2) < 3e-3 and _rel(t3, r3) < 3e-3

    # 5. nvfp4_hc_down_silu_inject (real O=320, K=10240 -> TG=64 LANES=32) & nvfp4_hc_down_silu & nvfp4_hc_up_mix
    x_hc = mx.array((rng.standard_normal((4, 10240)) * 0.2).astype(np.float32)).astype(mx.bfloat16)
    _, sc_hd, g_hd, wu_hd, ref_hd = _mk_nv4(320, 10240)
    w_inj = mx.array((rng.standard_normal((4, 10240)) * 0.2).astype(np.float32)).astype(mx.bfloat16)
    s1_got, inj_got = nkd.nvfp4_hc_down_silu_inject(x_hc, wu_hd, sc_hd, g_hd, w_inj, o=320, k=10240, streams=4)
    s1_only = nkd.nvfp4_hc_down_silu(x_hc, wu_hd, sc_hd, g_hd, o=320, k=10240, streams=4)
    streams_f = mx.array(4.0, dtype=mx.float32)
    s1_ref = _hc_down_silu_c(mx.matmul(x_hc.astype(mx.float32), ref_hd.astype(mx.float32).T), streams_f)
    inj_ref = _hc_inject_c(x_hc, w_inj, streams_f)
    mx.eval(s1_got, inj_got, s1_only, s1_ref, inj_ref)
    assert _rel(s1_got, s1_ref) < 3e-3
    assert np.array_equal(np.array(s1_got.astype(mx.float32)), np.array(s1_only.astype(mx.float32)))
    assert _rel(inj_got, inj_ref) < 3e-3

    _, sc_hu, g_hu, wu_hu, ref_hu = _mk_nv4(10240, 320)
    mix_got = nkd.nvfp4_hc_up_mix(s1_got, wu_hu, sc_hu, g_hu, x_hc, hidden=2560, k=320, streams=4)
    mix_pre_ref = mx.matmul(s1_got, ref_hu.T)
    mix_ref = _hc_mix_post_c(mix_pre_ref.reshape(4, 4, 2560), x_hc.reshape(4, 4, 2560))
    mx.eval(mix_got, mix_ref)
    assert _rel(mix_got, mix_ref) < 3e-3

    # 6. nvfp4_swiglu_with_gate & nvfp4_linear_gated (real shared_expert O=640, K=2560 -> O=2560, K=640)
    _, sc_sg, g_sg, wu_sg, ref_sg = _mk_nv4(640, 2560)
    _, sc_su, g_su, wu_su, ref_su = _mk_nv4(640, 2560)
    _, sc_sd, g_sd, wu_sd, ref_sd = _mk_nv4(2560, 640)
    w_sc = mx.array((rng.standard_normal((1, 2560)) * 0.2).astype(np.float32)).astype(mx.bfloat16)
    mid_got, gsig_got = nkd.nvfp4_swiglu_with_gate(x_big, wu_sg, sc_sg, g_sg, wu_su, sc_su, g_su, w_sc, o=640, k=2560)
    out_got = nkd.nvfp4_linear_gated(mid_got, wu_sd, sc_sd, g_sd, gsig_got, o=2560, k=640)
    mid_ref = _shared_swiglu_c(mx.matmul(x_big, ref_sg.T), mx.matmul(x_big, ref_su.T))
    out_ref = _shared_scale_c(mx.matmul(mid_ref, ref_sd.T), mx.matmul(x_big, w_sc.T))
    mx.eval(mid_got, mid_ref, out_got, out_ref)
    assert _rel(mid_got, mid_ref) < 6e-3
    assert _rel(out_got, out_ref) < 8e-3


def test_8gb_vram_capacity_placement_and_auto_enable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """8 GB VRAM + 32 GB RAM passes with `--non-routed-nvfp4` (~846 GPU slots) and auto-enables on run/chat/check."""
    import hashlib
    import json
    from collections import namedtuple

    from vtrino_engine import check, launch, repl, serve
    from vtrino_engine.config import load_settings
    from vtrino_engine.config.hardware import GiB, HardwareInfo, target_hardware
    from vtrino_engine.config.memory import compute_plan, require_fits, target_geometry
    from vtrino_engine.config.placement import auto_kv_placement, resolve_placement
    from vtrino_engine.config.resolved import ResolvedExecutionPlan

    g = target_geometry()
    assert g.non_routed_nvfp4_saved_bytes() == 1_557_787_104

    hw8 = target_hardware("nvidia-32gb-8gb")
    hw12 = target_hardware("nvidia-32gb-12gb")
    s_base = load_settings(None, {"backend": "torch", "device": "cuda:0"})
    ex = ResolvedExecutionPlan.from_settings(s_base)

    # Without --non-routed-nvfp4, 8 GB VRAM must still BLOCK with guidance
    s_fp8, _ = auto_kv_placement(s_base, g, hw8, execution=ex, drafter_shared_head=True, qsa_triton_attention=True, non_routed_nvfp4=False)
    plan_fp8 = compute_plan(s_fp8, g, hw8, execution=ex, non_routed_nvfp4=False)
    assert not plan_fp8.fits
    with pytest.raises(BlockError, match="--non-routed-nvfp4"):
        require_fits(plan_fp8)

    # With --non-routed-nvfp4, 8 GB VRAM + 32 GB RAM auto-selects ram_pinned KV, passes capacity, and gets ~650 GPU slots
    s_nv4, reason = auto_kv_placement(s_base, g, hw8, execution=ex, drafter_shared_head=True, qsa_triton_attention=True, non_routed_nvfp4=True)
    assert s_nv4.kv_placement == "ram_pinned" and reason is not None
    p8 = resolve_placement(s_nv4, g, hw8, execution=ex, backend="cuda", drafter_shared_head=True, qsa_triton_attention=True, non_routed_nvfp4=True)
    assert 600 <= p8.gpu_slots <= 700
    plan_nv4 = compute_plan(s_nv4, g, hw8, execution=ex, non_routed_nvfp4=True)
    assert plan_nv4.fits

    # Desktop 8 GB GPU with 7.0 GiB free gracefully reduces gpu_slots instead of assuming full 8 GiB free
    hw8_desk = HardwareInfo(8 * GiB, 7 * GiB, 32 * GiB, 0, False, "RTX 4060 8GB", host_available_bytes=28 * GiB, nvme_capacity_known=False)
    p8_desk = resolve_placement(s_nv4, g, hw8_desk, execution=ex, backend="cuda", drafter_shared_head=True, qsa_triton_attention=True, non_routed_nvfp4=True)
    assert 400 <= p8_desk.gpu_slots < p8.gpu_slots

    # 12 GB GPU gains +564 GPU slots with --non-routed-nvfp4
    p12_fp8 = resolve_placement(s_nv4, g, hw12, execution=ex, backend="cuda", drafter_shared_head=True, qsa_triton_attention=True, non_routed_nvfp4=False)
    p12_nv4 = resolve_placement(s_nv4, g, hw12, execution=ex, backend="cuda", drafter_shared_head=True, qsa_triton_attention=True, non_routed_nvfp4=True)
    assert p12_nv4.gpu_slots - p12_fp8.gpu_slots >= 550

    # 8 GB VRAM + 16 GB RAM and 6 GB VRAM + 32 GB RAM must STILL BLOCK even with --non-routed-nvfp4
    hw8_16g = HardwareInfo(8 * GiB, int(7.5 * GiB), 16 * GiB, 0, False, "RTX 4060 8GB", host_available_bytes=14 * GiB, nvme_capacity_known=False)
    assert not compute_plan(s_nv4, g, hw8_16g, execution=ex, non_routed_nvfp4=True).fits
    hw6 = HardwareInfo(6 * GiB, int(5.5 * GiB), 32 * GiB, 0, False, "RTX 3060 Laptop 6GB", host_available_bytes=28 * GiB, nvme_capacity_known=False)
    assert not compute_plan(s_nv4, g, hw6, execution=ex, non_routed_nvfp4=True).fits

    # `vtrino check --target nvidia-32gb-8gb` BLOCKs without flag, PASSes with --non-routed-nvfp4
    assert check.main(["--target", "nvidia-32gb-8gb", "--capacity-only", "--json"]) == 1
    capsys.readouterr()
    assert check.main(["--target", "nvidia-32gb-8gb", "--capacity-only", "--non-routed-nvfp4", "--json"]) == 0
    chk_out = json.loads(capsys.readouterr().out)
    assert chk_out["status"] == "PASS"

    # Local `vtrino check` on 8 GB GPU + 32 GB RAM auto-enables non_routed_nvfp4 and PASSes
    _Disk = namedtuple("_Disk", ["total", "used", "free"])
    monkeypatch.setattr(launch, "detect_default_backend", lambda: ("torch", "cuda:0", "CUDA (RTX 4060 8GB)"))
    monkeypatch.setattr(launch, "list_cuda_gpus", lambda: [launch.CudaGpuInfo(0, "RTX 4060 8GB", int(7.6 * GiB), 8 * GiB)])
    monkeypatch.setattr(check, "detect_hardware", lambda **_kw: hw8_desk)
    monkeypatch.setattr(check.shutil, "disk_usage", lambda _p: _Disk(500 * GiB, 200 * GiB, 300 * GiB))
    assert check.main(["--root", str(tmp_path / "m"), "--json"]) == 0
    local_out = json.loads(capsys.readouterr().out)
    assert local_out["status"] == "PASS"
    assert local_out["recommended"]["non_routed_nvfp4"] is True
    assert local_out["recommended"]["non_routed_nvfp4_auto"] is True
    assert local_out["recommended"]["gpu_slots"] >= 400
    assert local_out["recommended"]["gpu_standin"] == "hiq"

    # `vtrino run` and `vtrino chat` auto-enable --non-routed-nvfp4 on 8 GB GPU with clear warning
    (tmp_path / "vtrino-manifest.json").write_text("{}", encoding="utf-8")
    dummy_sha = hashlib.sha256(b"{}").hexdigest()
    captured: list[dict[str, Any]] = []
    monkeypatch.setattr(serve, "run_distribution_server", lambda **kw: (captured.append(kw), 0)[1])
    monkeypatch.setattr(launch, "preflight_hardware_check", lambda **_kw: [])
    monkeypatch.setattr(repl, "preflight_hardware_check", lambda **_kw: [])
    monkeypatch.setattr(repl, "probe_vtrino_server", lambda _h, _p: None)
    monkeypatch.setattr(repl, "detect_default_backend", lambda: ("torch", "cuda:0", "CUDA (RTX 4060 8GB)"))
    monkeypatch.setattr(repl, "list_cuda_gpus", lambda: [launch.CudaGpuInfo(0, "RTX 4060 8GB", int(7.6 * GiB), 8 * GiB)])

    assert cli.main(["run", str(tmp_path), "--manifest-sha256", dummy_sha, "--backend", "torch", "--device", "cuda:0", "--port", "0"]) == 0
    assert captured[-1]["non_routed_nvfp4"] is True
    assert "automatically enabling --non-routed-nvfp4" in capsys.readouterr().err

    assert cli.main(["chat", str(tmp_path), "--manifest-sha256", dummy_sha, "--backend", "torch", "--device", "cuda:0"]) == 0
    assert captured[-1]["non_routed_nvfp4"] is True
    assert "automatically enabling --non-routed-nvfp4" in capsys.readouterr().err


def test_serve_config_resolution_preserves_unset_fields_for_auto_kv(tmp_path: Path) -> None:
    """`_resolve_distribution_config_with_verified` must NOT mark unset `kv_placement`/`os_reserve_bytes` as explicit."""
    from vtrino_engine.serve import _resolve_distribution_config_with_verified

    root, sha = _build_toy_dist_with_fp8(tmp_path)
    settings, _cfg, _ver = _resolve_distribution_config_with_verified(
        root, manifest_sha256=sha, backend="torch", device="cuda:0", speculative=None,
    )
    assert "kv_placement" not in settings.model_fields_set
    assert "os_reserve_bytes" not in settings.model_fields_set
    assert "p2t_gpu_slots" not in settings.model_fields_set


def test_top_utility_policy_min_per_layer_for_8gb_standin() -> None:
    """`TopUtilityPolicy(min_per_layer=10)` guarantees >=10 GPU slots on all 48 layers so stand-in activates everywhere."""
    import numpy as np

    from vtrino_engine.config import VtrinoSettings
    from vtrino_engine.config.hardware import HardwareInfo
    from vtrino_engine.config.memory import GiB, target_geometry
    from vtrino_engine.config.placement import (
        EIGHT_GB_PREFILL_CHUNK_TOKENS,
        auto_8gb_prefill_chunk,
        auto_kv_placement,
        resolve_placement,
    )
    from vtrino_engine.config.resolved import ResolvedExecutionPlan
    from vtrino_engine.routed.gpu_segment import TopUtilityPolicy

    # Skewed utility where first 10 layers dominate globally -> plain TopUtilityPolicy starves >30 layers below 10 slots
    rng = np.random.default_rng(20261218)
    u = rng.uniform(0.0, 0.2, size=(48, 512))
    u[:10, :60] += 5.0
    plain = TopUtilityPolicy().choose(u, 540)
    plain_counts = [sum(1 for l, _ in plain if l == layer) for layer in range(48)]
    assert sum(c < 10 for c in plain_counts) >= 30

    floored = TopUtilityPolicy(min_per_layer=10).choose(u, 540)
    assert len(floored) == 540
    floored_counts = [sum(1 for l, _ in floored if l == layer) for layer in range(48)]
    assert min(floored_counts) >= 10
    assert floored == TopUtilityPolicy(min_per_layer=10).choose(u, 540)  # deterministic

    # Below 48*10=480 capacity, gracefully falls back to global top-utility instead of starving every layer to <10
    small = TopUtilityPolicy(min_per_layer=10).choose(u, 200)
    assert small == TopUtilityPolicy().choose(u, 200)

    # 8 GB auto_8gb_prefill_chunk drops 2560 -> 1680 and unlocks ~+95 GPU slots; explicit override is preserved
    g = target_geometry()
    hw8 = HardwareInfo(int(7.7 * GiB), int(7.5 * GiB), 32 * GiB, 0, False, "RTX 3070 8GB", host_available_bytes=28 * GiB, nvme_capacity_known=False)
    hw12 = HardwareInfo(12 * GiB, int(11.5 * GiB), 32 * GiB, 0, False, "RTX 3060 12GB", host_available_bytes=28 * GiB, nvme_capacity_known=False)

    s_unset = VtrinoSettings(backend="torch", device="cuda:0")
    s_1680, reason = auto_8gb_prefill_chunk(s_unset, hw8)
    assert reason is not None and s_1680.prefill_chunk_tokens == EIGHT_GB_PREFILL_CHUNK_TOKENS
    assert auto_8gb_prefill_chunk(s_unset, hw12) == (s_unset, None)

    s_explicit = VtrinoSettings(backend="torch", device="cuda:0", prefill_chunk_tokens=2560)
    assert auto_8gb_prefill_chunk(s_explicit, hw8) == (s_explicit, None)

    ex2560 = ResolvedExecutionPlan.from_settings(s_unset)
    ex1680 = ResolvedExecutionPlan.from_settings(s_1680)
    s_kv1, _ = auto_kv_placement(s_unset, g, hw8, execution=ex2560, drafter_shared_head=True, qsa_triton_attention=True, non_routed_nvfp4=True)
    s_kv2, _ = auto_kv_placement(s_1680, g, hw8, execution=ex1680, drafter_shared_head=True, qsa_triton_attention=True, non_routed_nvfp4=True)
    p2560 = resolve_placement(s_kv1, g, hw8, execution=ex2560, backend="cuda", drafter_shared_head=True, qsa_triton_attention=True, non_routed_nvfp4=True)
    p1680 = resolve_placement(s_kv2, g, hw8, execution=ex1680, backend="cuda", drafter_shared_head=True, qsa_triton_attention=True, non_routed_nvfp4=True)
    assert p1680.gpu_slots - p2560.gpu_slots >= 90
    assert p1680.gpu_slots >= 600


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA GPU")
def test_cuda_nvfp4_dense_kernels_parity() -> None:
    """CUDA fused `nvfp4_gemv_cuda`, `nvfp4_gate_up_silu_cuda`, and `nvfp4_dequant_dense_bf16_cuda` match reference."""
    from vtrino_engine.backends.reference import ops as rops
    from vtrino_engine.backends.torch_device.fused_routed_int8 import (
        nvfp4_dequant_dense_bf16_cuda,
        nvfp4_gate_up_silu_cuda,
        nvfp4_gemv_cuda,
    )

    dev = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(20261218)

    def _mk_nv4(o: int, k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        wf = (torch.randn((o, k), generator=gen, dtype=torch.float32) * 0.2)
        g_val = max(float(wf.abs().max().item()) / 2688.0, 1e-12)
        g_t = torch.tensor([g_val], dtype=torch.float32)
        packed, block = rops.nvfp4_encode(wf, g_t[0])
        ref_bf = rops.nvfp4_decode(packed, block, g_t[0]).to(dev)
        return packed.to(dev), block.to(dev), g_t.to(dev), ref_bf

    def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
        af, bf_t = a.float(), b.float()
        return float((af - bf_t).norm().item() / max(1e-8, float(bf_t.norm().item())))

    # 1. w16_u2 (O=2560, K=2560) and smalln_sk (O=320, K=10240) across M=1, 3, 4, 8 and out_f32=False/True
    for o, k in ((2560, 2560), (320, 10240)):
        data, block, glob, ref_bf = _mk_nv4(o, k)
        deq = nvfp4_dequant_dense_bf16_cuda(data, block, glob)
        assert deq is not None
        assert torch.equal(deq, ref_bf)
        for m in (1, 3, 4, 8):
            x = (torch.randn((m, k), generator=gen, dtype=torch.float32) * 0.2).to(dev, dtype=torch.bfloat16)
            y_ref = torch.nn.functional.linear(x.float(), ref_bf.float())
            y_f32 = nvfp4_gemv_cuda(x, data, block, glob, out_f32=True)
            y_bf = nvfp4_gemv_cuda(x, data, block, glob, out_f32=False)
            assert y_f32 is not None and y_bf is not None
            assert _rel(y_f32, y_ref) < 3e-3
            assert _rel(y_bf, y_ref.to(torch.bfloat16)) < 5e-3

    # 2. Fused shared_expert gate_up_silu (O=640, K=2560) across M=1, 4
    gd, gb, gg, gref = _mk_nv4(640, 2560)
    ud, ub, ug, uref = _mk_nv4(640, 2560)
    for m in (1, 4):
        x = (torch.randn((m, 2560), generator=gen, dtype=torch.float32) * 0.2).to(dev, dtype=torch.bfloat16)
        got = nvfp4_gate_up_silu_cuda(x, gd, gb, gg, ud, ub, ug)
        assert got is not None
        g_out = torch.nn.functional.linear(x.float(), gref.float())
        u_out = torch.nn.functional.linear(x.float(), uref.float()).to(torch.bfloat16)
        ref = (torch.nn.functional.silu(g_out).to(torch.bfloat16).float() * u_out.float()).to(torch.bfloat16)
        assert _rel(got, ref) < 5e-3
