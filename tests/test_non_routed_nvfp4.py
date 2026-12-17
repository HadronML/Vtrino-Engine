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
