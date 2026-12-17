"""Convert layer-wise FP8 non-routed weights into ModelOpt 2-level NVFP4 overlay files (`non-routed-nvfp4/`).

Output layout (symmetric with `non-routed/`):
- `non-routed-nvfp4/layer-000.safetensors` .. `layer-047.safetensors`
- Only layer FP8 matrices (`F8_E4M3` + `.weight_scale`) are quantized; BF16 small tensors and
  `non-routed/global.safetensors` (`embed`, `lm_head`, `final_hc`) remain shared from `non-routed/`.
- Each quantized matrix is stored in the exact ModelOpt NVFP4 3-tensor format used by `routed/` and `drafter/`:
  - `<base>.weight`: `U8` `[O, K // 2]` (even element in low nibble, odd in high nibble)
  - `<base>.weight_scale`: `F8_E4M3` `[O, K // 16]` (raw E4M3FN codes)
  - `<base>.weight_scale_2`: `F32` `[1]` (`max(amax / 2688.0, 1e-12)`, so `val = e2m1 * e4m3 * weight_scale_2`)
"""

from __future__ import annotations

import argparse
import hashlib
import math
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from vtrino_engine.dist.contract import TensorSpec
from vtrino_engine.dist.io import Tensor as DistTensor
from vtrino_engine.dist.io import file_pin, json_bytes, read_json, read_tensors, safe_path, write_tensors
from vtrino_engine.errors import BlockError

NVFP4_GLOBAL_DIVISOR = 2688.0
GROUP_FP4 = 16
BLOCK_FP8 = 128
_MIN_GLOBAL = 1e-12


def expected_non_routed_nvfp4_layout(
    groups: dict[str, dict[str, TensorSpec]],
) -> dict[str, dict[str, TensorSpec]]:
    """Derive exact expected `non-routed-nvfp4/layer-*.safetensors` specs from `non-routed/` layout."""
    overlay: dict[str, dict[str, TensorSpec]] = {}
    for fname, specs in groups.items():
        if not (fname.startswith("non-routed/layer-") and fname.endswith(".safetensors")):
            continue
        layer_specs: dict[str, TensorSpec] = {}
        for tname, tspec in specs.items():
            if (
                tname.endswith(".weight")
                and tspec.dtype in ("F8_E4M3", "U8")
                and len(tspec.shape) == 2
                and tspec.shape[1] % GROUP_FP4 == 0
                and (tname + "_scale") in specs
            ):
                o, k = tspec.shape
                layer_specs[tname] = TensorSpec("U8", (o, k // 2))
                layer_specs[tname + "_scale"] = TensorSpec("F8_E4M3", (o, k // GROUP_FP4))
                layer_specs[tname + "_scale_2"] = TensorSpec("F32", (1,))
        if layer_specs:
            overlay["non-routed-nvfp4/" + fname.removeprefix("non-routed/")] = layer_specs
    return overlay


def validate_non_routed_nvfp4_payload(
    root: Path,
    expected: dict[str, dict[str, TensorSpec]],
) -> int:
    """Validate shapes, dtypes, positive FP32 global scales, and unsigned non-NaN E4M3 block scales."""
    count = 0
    for fname, specs in sorted(expected.items()):
        rows = read_tensors(safe_path(root, fname))
        if {k: v.spec for k, v in rows.items()} != specs:
            raise BlockError(f"BLOCK non-routed-nvfp4 tensor specs mismatch: {fname}")
        for tname, tensor in rows.items():
            if tname.endswith(".weight_scale_2"):
                glob = np.frombuffer(tensor.read(0, 4), dtype="<f4")
                if not (np.isfinite(glob).all() and float(glob[0]) > 0.0):
                    raise BlockError(f"BLOCK NVFP4 global must be a finite positive FP32: {tname}")
            elif tname.endswith(".weight_scale"):
                raw = np.frombuffer(tensor.read(0, tensor.spec.size), dtype=np.uint8)
                if (raw & 127 == 127).any() or (raw & 128).any():
                    raise BlockError(f"BLOCK NVFP4 block scale must be a non-NaN E4M3 without a sign bit: {tname}")
        count += len(rows)
    return count


def _slicer(raw: bytes) -> Callable[[int, int], bytes]:
    def _read(offset: int, size: int) -> bytes:
        return raw[offset:offset + size]

    return _read


def _normalize_fp8_scale_f32(raw_scale: np.ndarray, *, o: int, k: int, name: str) -> np.ndarray:
    """Validate and reshape a distribution FP8 block128 scale (4D ModelOpt F32 or 2D BF16/F32) to F32 [ob, kb]."""
    ob, kb = -(-o // BLOCK_FP8), -(-k // BLOCK_FP8)
    arr = raw_scale
    if arr.ndim == 4 and arr.shape == (ob, 1, kb, 1):
        arr = arr.reshape(ob, kb)
    if arr.shape != (ob, kb):
        raise BlockError(f"BLOCK {name}: unexpected FP8 scale shape {tuple(raw_scale.shape)} (expected {(ob, kb)})")
    if not np.isfinite(arr).all():
        raise BlockError(f"BLOCK {name}: non-finite FP8 scale")
    return arr.astype(np.float32, copy=False)


def _quantize_matrix_mlx(codes_u8: np.ndarray, scale_f32: np.ndarray, name: str) -> tuple[bytes, bytes, bytes]:
    """Dequantize FP8 and quantize to ModelOpt 2-level NVFP4 on MLX (bit-identical to reference RNE)."""
    import mlx.core as mx

    from vtrino_engine.backends.mlx import fp8_kernel as fk
    from vtrino_engine.backends.mlx import quant as mq

    o, k = int(codes_u8.shape[0]), int(codes_u8.shape[1])
    w_mx = mx.array(codes_u8)
    s_f32 = mx.array(scale_f32)
    s_bf = s_f32.astype(mx.bfloat16)
    if not bool(mx.array_equal(s_bf.astype(mx.float32), s_f32).item()):
        raise BlockError(f"BLOCK {name}: FP8 scale cannot be represented exactly in BF16")
    if mx.default_device().type == mx.DeviceType.gpu and k % 16 == 0:
        cu32 = mx.contiguous(w_mx).view(mx.uint32)
        flag = fk.fp8_verify_exact_bf16(cu32, s_bf, o=o, k=k)
        mx.eval(cu32, flag)
        if flag.item() != 0:
            raise BlockError(f"BLOCK {name}: FP8 weight has NaN or non-exact BF16 value")
        wf = fk.fp8_dequant_bf16(w_mx, s_bf, codes_u32=cu32).astype(mx.float32)
    else:
        wf = mq.block_dequant(w_mx, s_bf)
        if not bool(mx.array_equal(wf.astype(mx.bfloat16).astype(mx.float32), wf).item()):
            raise BlockError(f"BLOCK {name}: FP8 weight cannot be represented exactly in BF16")
    amax_arr = mx.max(mx.abs(wf))
    mx.eval(amax_arr)
    amax = float(np.asarray(amax_arr).reshape(()).item())
    if not math.isfinite(amax):
        raise BlockError(f"BLOCK {name}: non-finite FP8 weight")
    g_val = float(np.float32(max(amax / NVFP4_GLOBAL_DIVISOR, _MIN_GLOBAL)))
    g_mx = mx.array(g_val, dtype=mx.float32)
    packed, block = mq.nvfp4_encode(wf, g_mx)
    mx.eval(packed, block)
    packed_np = np.ascontiguousarray(np.array(packed, dtype=np.uint8))
    block_np = np.ascontiguousarray(np.array(block, dtype=np.uint8))
    global_np = np.array([g_val], dtype=np.float32)
    return packed_np.tobytes(), block_np.tobytes(), global_np.tobytes()


def _quantize_matrix_torch(codes_u8: np.ndarray, scale_f32: np.ndarray, name: str) -> tuple[bytes, bytes, bytes]:
    """Dequantize FP8 and quantize to ModelOpt 2-level NVFP4 via reference PyTorch ops (CPU/cross-platform)."""
    import torch

    from vtrino_engine.backends.reference import ops as rops

    w_t = torch.from_numpy(np.ascontiguousarray(codes_u8))
    s_f32 = torch.from_numpy(np.ascontiguousarray(scale_f32))
    s_bf = s_f32.to(torch.bfloat16)
    if not torch.equal(s_bf.float(), s_f32):
        raise BlockError(f"BLOCK {name}: FP8 scale cannot be represented exactly in BF16")
    wf = rops.block_dequant(w_t, s_bf)
    if not torch.equal(rops.bf(wf).float(), wf):
        raise BlockError(f"BLOCK {name}: FP8 weight cannot be represented exactly in BF16")
    amax = float(wf.abs().max().item())
    if not math.isfinite(amax):
        raise BlockError(f"BLOCK {name}: non-finite FP8 weight")
    g_val = float(np.float32(max(amax / NVFP4_GLOBAL_DIVISOR, _MIN_GLOBAL)))
    g_t = torch.tensor(g_val, dtype=torch.float32)
    packed, block = rops.nvfp4_encode(wf, g_t)
    packed_np = np.ascontiguousarray(packed.cpu().numpy().astype(np.uint8, copy=False))
    block_np = np.ascontiguousarray(block.cpu().numpy().astype(np.uint8, copy=False))
    global_np = np.array([g_val], dtype=np.float32)
    return packed_np.tobytes(), block_np.tobytes(), global_np.tobytes()


def _resolve_quantizer(device: str) -> tuple[str, Callable[[np.ndarray, np.ndarray, str], tuple[bytes, bytes, bytes]]]:
    if device not in ("auto", "mlx", "cpu"):
        raise BlockError(f"BLOCK unsupported converter device: {device} (use auto, mlx, or cpu)")
    if device in ("auto", "mlx"):
        try:
            import mlx.core as mx

            if mx.default_device().type == mx.DeviceType.gpu or device == "mlx":
                return "mlx", _quantize_matrix_mlx
        except ImportError:
            if device == "mlx":
                raise BlockError("BLOCK MLX backend is not installed for --device mlx") from None
    return "cpu", _quantize_matrix_torch


def _read_scale_array(tensor: DistTensor, name: str) -> np.ndarray:
    raw = tensor.read(0, tensor.spec.size)
    if tensor.spec.dtype == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(tensor.spec.shape).copy()
    if tensor.spec.dtype == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16).reshape(tensor.spec.shape)
        u32 = u16.astype(np.uint32) << 16
        return u32.view(np.float32).copy()
    raise BlockError(f"BLOCK {name}: unsupported FP8 scale dtype {tensor.spec.dtype}")


def convert_non_routed_nvfp4(
    root: Path,
    *,
    update_manifest: bool = False,
    overwrite: bool = False,
    device: str = "auto",
) -> dict[str, Any]:
    """Generate `non-routed-nvfp4/layer-*.safetensors` from `non-routed/layer-*.safetensors`.

    Does not touch `non-routed/global.safetensors` (`embed`, `lm_head`, `final_hc`) or any existing `non-routed/` file.
    When `update_manifest=True`, updates `vtrino-manifest.json` with SHA-256 and byte-size pins for all generated files.
    """
    root = Path(root)
    src_dir = safe_path(root, "non-routed")
    if not src_dir.is_dir():
        raise BlockError(f"BLOCK distribution missing non-routed/ directory: {root}")
    layer_files = sorted(p for p in src_dir.iterdir() if p.is_file() and p.name.startswith("layer-") and p.name.endswith(".safetensors"))
    if not layer_files:
        raise BlockError(f"BLOCK distribution has no non-routed/layer-*.safetensors files: {root}")

    out_dir = root / "non-routed-nvfp4"
    if out_dir.exists() and not overwrite:
        existing = [p.name for p in out_dir.iterdir() if p.name.endswith(".safetensors")]
        if existing:
            raise BlockError(f"BLOCK {out_dir} already contains safetensors files (pass --overwrite to replace)")

    backend_used, quant_fn = _resolve_quantizer(device)
    out_dir.mkdir(parents=True, exist_ok=True)
    generated_files: list[str] = []
    total_tensors = 0
    total_in_bytes = 0
    total_out_bytes = 0

    for src_path in layer_files:
        tensors = read_tensors(src_path)
        fp8_bases = sorted(
            name for name, t in tensors.items()
            if name.endswith(".weight")
            and t.spec.dtype in ("F8_E4M3", "U8")
            and len(t.spec.shape) == 2
            and t.spec.shape[1] % GROUP_FP4 == 0
            and (name + "_scale") in tensors
        )
        if not fp8_bases:
            continue
        out_tensors: dict[str, DistTensor] = {}
        for base in fp8_bases:
            wt = tensors[base]
            st = tensors[base + "_scale"]
            o, k = wt.spec.shape
            codes_np = np.frombuffer(wt.read(0, wt.spec.size), dtype=np.uint8).reshape(o, k).copy()
            scale_np = _normalize_fp8_scale_f32(_read_scale_array(st, base + "_scale"), o=o, k=k, name=base)
            packed_b, block_b, global_b = quant_fn(codes_np, scale_np, base)
            out_tensors[base] = DistTensor(TensorSpec("U8", (o, k // 2)), _slicer(packed_b))
            out_tensors[base + "_scale"] = DistTensor(TensorSpec("F8_E4M3", (o, k // GROUP_FP4)), _slicer(block_b))
            out_tensors[base + "_scale_2"] = DistTensor(TensorSpec("F32", (1,)), _slicer(global_b))
            total_tensors += 1
            total_in_bytes += wt.spec.size + st.spec.size
            total_out_bytes += len(packed_b) + len(block_b) + len(global_b)

        dst_path = out_dir / src_path.name
        if dst_path.exists() and overwrite:
            dst_path.unlink()
        write_tensors(dst_path, out_tensors, chunk_bytes=1 << 20)
        generated_files.append(f"non-routed-nvfp4/{src_path.name}")

    if not generated_files:
        raise BlockError(f"BLOCK no convertible FP8 matrices found in {src_dir}")

    result: dict[str, Any] = {
        "status": "CONVERTED",
        "backend": backend_used,
        "files": len(generated_files),
        "tensors": total_tensors,
        "input_bytes": total_in_bytes,
        "output_bytes": total_out_bytes,
        "saved_bytes": total_in_bytes - total_out_bytes,
    }

    if update_manifest:
        manifest_path = safe_path(root, "vtrino-manifest.json")
        old_raw = manifest_path.read_bytes()
        old_sha = hashlib.sha256(old_raw).hexdigest()
        manifest = read_json(manifest_path)
        files_map = manifest.get("files")
        if not isinstance(files_map, dict):
            raise BlockError("BLOCK manifest missing files map")
        # Remove any stale non-routed-nvfp4 entries before pinning the freshly generated set.
        for k in [k for k in list(files_map) if k.startswith("non-routed-nvfp4/")]:
            del files_map[k]
        for rel in generated_files:
            files_map[rel] = file_pin(safe_path(root, rel), drop_cache=True)
        new_raw = json_bytes(manifest)
        new_sha = hashlib.sha256(new_raw).hexdigest()
        tmp_path = root / ".vtrino-manifest.json.tmp"
        tmp_path.write_bytes(new_raw)
        tmp_path.replace(manifest_path)
        result["old_manifest_sha256"] = old_sha
        result["new_manifest_sha256"] = new_sha

    return result


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for generating `non-routed-nvfp4/` overlay weights inside a Vtrino distribution."""
    parser = argparse.ArgumentParser(
        description="Convert layer-wise FP8 non-routed weights to ModelOpt 2-level NVFP4 (non-routed-nvfp4/).",
    )
    parser.add_argument("root", type=Path, help="Path to Vtrino distribution directory (containing non-routed/)")
    parser.add_argument(
        "--update-manifest", action="store_true",
        help="Pin generated non-routed-nvfp4/*.safetensors into vtrino-manifest.json and print the new SHA-256",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Overwrite existing files in non-routed-nvfp4/",
    )
    parser.add_argument(
        "--device", choices=("auto", "mlx", "cpu"), default="auto",
        help="Quantization backend (default: auto)",
    )
    args = parser.parse_args(argv)
    report = convert_non_routed_nvfp4(
        args.root,
        update_manifest=args.update_manifest,
        overwrite=args.overwrite,
        device=args.device,
    )
    in_gib = report["input_bytes"] / (1024 ** 3)
    out_gib = report["output_bytes"] / (1024 ** 3)
    saved_gib = report["saved_bytes"] / (1024 ** 3)
    print(
        f"Converted {report['tensors']} tensors across {report['files']} files using {report['backend']}: "
        f"{in_gib:.3f} GiB -> {out_gib:.3f} GiB (saved {saved_gib:.3f} GiB)",
    )
    if "new_manifest_sha256" in report:
        print(f"Manifest SHA-256 updated: {report['old_manifest_sha256']} -> {report['new_manifest_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
