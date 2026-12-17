"""B3: GPU 段の routed MoE を int8 活性化（q8_16）× int8 重み（2×E2M1）の整数積和で計算する実験 kernel（既定 off）。

仕組み:
- NVFP4 の重みの 16 値 E2M1（±{0, 0.5, 1, 1.5, 2, 3, 4, 6}）は、2 倍すると全て厳密な int8 整数（±{0, 1, 2, 3, 4, 6, 8, 12}）になる。
- 活性化（入力 x・SwiGLU 中間 mid）を NVFP4 と同じ 16 要素の block ごとに symmetric int8（q8_16: int8 と FP32 scale = amax/127）へ量子化する。
- 16 要素ごとの内積を int32（16 × 127 × 12 = 24,384 で overflow しない）で計算し、浮動小数の乗算（s_w × s_a）は 16 要素に 1 回だけ、
  0.5 × global は K loop の外で 1 回だけ掛ける。重み file の形式は変えない。
- 活性化の量子化により値は BF16 参照と丸めの範囲で変わる（品質は実機の teacher-forced KL で判定する）。
"""

from __future__ import annotations

try:
    import triton.language as tl  # type: ignore[import-not-found, unused-ignore]
except ImportError:
    tl = None  # type: ignore[assignment, unused-ignore]

import ctypes
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from vtrino_engine.backends.reference.ops import BF, GROUP_FP4
from vtrino_engine.backends.torch_device.fused_routed_triton import (
    DEFAULT_TILING,
    DeviceIndex,
    Tiling,
    check_cuda_dims,
    make_device_index,
)
from vtrino_engine.backends.torch_device.routed_fused import BM, TOP_K, Layout, Plan
from vtrino_engine.errors import BlockError

# 2 × E2M1 の厳密な int8 表現（下位 3 bit が大きさ、bit 3 が符号）
E2M1_INT8: tuple[int, ...] = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)
_INT8_CACHE: dict[str, Any] = {}
_INT8_LUT_CACHE: dict[str, Tensor] = {}
_DP4A_LIB: Any = False  # False=未初期化, None=nvcc 無し（Triton へ）, callable=CUDA C __dp4a
_DP4A_LINEAR_FN: Any = None
_DP4A_FP8_FN: Any = None
_DP4A_FP8_DEQ_FN: Any = None
_DP4A_GDN_CAP_FN: Any = None
_DP4A_UVA_STAGE_FN: Any = None
_DP4A_DEV_PLAN_FN: Any = None
_DP4A_DEV_PLAN_V2_FN: Any = None
_DP4A_DRAFTER_ATTN_FN: Any = None
_DP4A_OBS_MASS_FN: Any = None
_DP4A_TOP10_E512_FN: Any = None
_DP4A_SILU_MUL_FN: Any = None
_DP4A_MUL_SIG_FN: Any = None
_DP4A_RMS_W1_FN: Any = None
_DP4A_DEQ_EXP_FN: Any = None
_DP4A_H2D_FN: Any = None
_DP4A_BATCH_COPY_FN: Any = None
_DP4A_BLK_ROUTE_FN: Any = None
_DP4A_GDN_CONV_FN: Any = None
_DP4A_GDN_GB_FN: Any = None
_DP4A_GDN_NG_FN: Any = None
_DP4A_FP8_GUS_FN: Any = None
_DP4A_BF16_GEMV_FN: Any = None
_DP4A_NVFP4_GEMV_FN: Any = None
_DP4A_NVFP4_GUS_FN: Any = None
_DP4A_NVFP4_DEQ_DENSE_FN: Any = None
_DP4A_HS_HINT_SEL_FN: Any = None
_DP4A_QSA_POST_FN: Any = None
_DP4A_QSA_SCORE_FN: Any = None
_DP4A_PREFILL_TILE_FN: Any = None
_DP4A_HS_GPU_STAGE_FN: Any = None
_DP4A_DIRECT_UVA_STAGE_FN: Any = None
_DP4A_HS_FNS: tuple[Any, Any, Any, Any] | None = None
_DP4A_LIN_SCRATCH: dict[str, tuple[Tensor, Tensor]] = {}
_PREFILL_EXP_SCRATCH: dict[tuple[str, int, int], tuple[Tensor, Tensor]] = {}
_PREFILL_ACT_SCRATCH: dict[tuple[str, int, int], tuple[Tensor, Tensor, Tensor]] = {}
_PREFILL_PIN_RING: dict[str, tuple[list[Tensor], list[Any], int]] = {}


def release_prefill_scratch() -> None:
    """E-H38b: Prefill 用の作業領域（w_gu/w_down・活性バッファ）を解放し Decode 向け VRAM 余裕を戻す。"""
    _PREFILL_EXP_SCRATCH.clear()
    _PREFILL_ACT_SCRATCH.clear()
    _PREFILL_PIN_RING.clear()


def has_prefill_tile_cuda(device: torch.device) -> bool:
    """E-H38b: C++/cuBLAS タイル実行カーネル（`vt_prefill_routed_tile_run`）が利用可能か。"""
    if device.type != "cuda":
        return False
    _load_dp4a_lib(device)
    return _DP4A_PREFILL_TILE_FN is not None


def has_drafter_gqa_attn_cuda(device: torch.device) -> bool:
    """E-H39e: Drafter GQA Attention 融合カーネル（`vt_drafter_gqa_attn_run`）が利用可能か。"""
    if device.type != "cuda":
        return False
    _load_dp4a_lib(device)
    return _DP4A_DRAFTER_ATTN_FN is not None


def _load_dp4a_lib(device: torch.device) -> Any:
    """B3: CUDA C の `__dp4a` kernel（`csrc/vt_routed_dp4a.cu`）を nvcc で 1 回だけ build して読み込む。"""
    global _DP4A_LIB, _DP4A_LINEAR_FN, _DP4A_FP8_FN, _DP4A_FP8_DEQ_FN, _DP4A_GDN_CAP_FN, _DP4A_UVA_STAGE_FN
    global _DP4A_DEV_PLAN_FN, _DP4A_DEV_PLAN_V2_FN, _DP4A_DRAFTER_ATTN_FN, _DP4A_OBS_MASS_FN, _DP4A_TOP10_E512_FN, _DP4A_SILU_MUL_FN, _DP4A_MUL_SIG_FN, _DP4A_RMS_W1_FN, _DP4A_DEQ_EXP_FN, _DP4A_H2D_FN, _DP4A_BATCH_COPY_FN, _DP4A_BLK_ROUTE_FN, _DP4A_HS_FNS
    global _DP4A_GDN_CONV_FN, _DP4A_GDN_GB_FN, _DP4A_GDN_NG_FN, _DP4A_FP8_GUS_FN, _DP4A_BF16_GEMV_FN, _DP4A_HS_HINT_SEL_FN
    global _DP4A_NVFP4_GEMV_FN, _DP4A_NVFP4_GUS_FN, _DP4A_NVFP4_DEQ_DENSE_FN
    global _DP4A_QSA_POST_FN, _DP4A_QSA_SCORE_FN, _DP4A_PREFILL_TILE_FN, _DP4A_HS_GPU_STAGE_FN, _DP4A_DIRECT_UVA_STAGE_FN
    if _DP4A_LIB is not False:
        return _DP4A_LIB
    src = Path(__file__).parent / "csrc" / "vt_routed_dp4a.cu"
    so = src.with_name("libvt_routed_dp4a.so")
    nvcc = shutil.which("nvcc")
    if not src.is_file() or nvcc is None:
        _DP4A_LIB = None
        return None
    if not so.is_file() or so.stat().st_mtime < src.stat().st_mtime:
        cap = torch.cuda.get_device_capability(device)
        arch = f"sm_{cap[0]}{cap[1]}"
        subprocess.run([nvcc, "-O3", "--shared", "-Xcompiler", "-fPIC", f"-arch={arch}", str(src), "-lcublas", "-o", str(so)], check=True)
    lib = ctypes.CDLL(str(so))
    fn = lib.vt_routed_dp4a_run
    fn.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int64,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    lin = getattr(lib, "vt_nvfp4_linear_dp4a_run", None)
    if lin is not None:
        lin.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        lin.restype = ctypes.c_int
        _DP4A_LINEAR_FN = lin
    hsp = getattr(lib, "vt_hs_publish_sys_run", None)
    hsw = getattr(lib, "vt_hs_wait_sys_run", None)
    hsc = getattr(lib, "vt_hs_copy_sys_run", None)
    hsh = getattr(lib, "vt_hs_hint_sys_run", None)
    if hsp is not None and hsw is not None and hsc is not None and hsh is not None:
        hsp.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        hsp.restype = ctypes.c_int
        hsw.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        hsw.restype = ctypes.c_int
        hsc.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        hsc.restype = ctypes.c_int
        hsh.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        hsh.restype = ctypes.c_int
        _DP4A_HS_FNS = (hsp, hsw, hsc, hsh)
    hs_gs = getattr(lib, "vt_hs_gpu_stage_sys_run", None)
    if hs_gs is not None:
        hs_gs.argtypes = [ctypes.c_void_p] * 12 + [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
        hs_gs.restype = ctypes.c_int
        _DP4A_HS_GPU_STAGE_FN = hs_gs
    duva = getattr(lib, "vt_direct_uva_stage_run", None)
    if duva is not None:
        duva.argtypes = (
            [ctypes.c_void_p] * 15
            + [ctypes.c_int] * 8
            + [ctypes.c_int64] * 3
            + [ctypes.c_void_p]
        )
        duva.restype = ctypes.c_int
        _DP4A_DIRECT_UVA_STAGE_FN = duva
    fp8 = getattr(lib, "vt_fp8_linear_run", None)
    if fp8 is not None:
        fp8.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        fp8.restype = ctypes.c_int
        _DP4A_FP8_FN = fp8
    fp8d = getattr(lib, "vt_fp8_dequant_bf16_run", None)
    if fp8d is not None:
        fp8d.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        fp8d.restype = ctypes.c_int
        _DP4A_FP8_DEQ_FN = fp8d
    gdn_cap = getattr(lib, "vt_gdn_recur_capture_run", None)
    if gdn_cap is not None:
        gdn_cap.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 5 + [ctypes.c_float, ctypes.c_void_p]
        gdn_cap.restype = ctypes.c_int
        _DP4A_GDN_CAP_FN = gdn_cap
    uva_st = getattr(lib, "vt_uva_stage_copy_run", None)
    if uva_st is not None:
        uva_st.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int, ctypes.c_int64, ctypes.c_void_p]
        uva_st.restype = ctypes.c_int
        _DP4A_UVA_STAGE_FN = uva_st
    dplan = getattr(lib, "vt_device_plan_run", None)
    if dplan is not None:
        dplan.argtypes = [ctypes.c_void_p] * 12 + [ctypes.c_int, ctypes.c_void_p]
        dplan.restype = ctypes.c_int
        _DP4A_DEV_PLAN_FN = dplan
    dplan2 = getattr(lib, "vt_device_plan_v2_run", None)
    if dplan2 is not None:
        dplan2.argtypes = [ctypes.c_void_p] * 13 + [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        dplan2.restype = ctypes.c_int
        _DP4A_DEV_PLAN_V2_FN = dplan2
    dattn = getattr(lib, "vt_drafter_gqa_attn_run", None)
    if dattn is not None:
        dattn.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 5 + [ctypes.c_float, ctypes.c_void_p]
        dattn.restype = ctypes.c_int
        _DP4A_DRAFTER_ATTN_FN = dattn
    omass = getattr(lib, "vt_observe_mass_e512_run", None)
    if omass is not None:
        omass.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        omass.restype = ctypes.c_int
        _DP4A_OBS_MASS_FN = omass
    top10 = getattr(lib, "vt_top10_e512_run", None)
    if top10 is not None:
        top10.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        top10.restype = ctypes.c_int
        _DP4A_TOP10_E512_FN = top10
    smul = getattr(lib, "vt_silu_mul_bf16_run", None)
    if smul is not None:
        smul.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int64, ctypes.c_void_p]
        smul.restype = ctypes.c_int
        _DP4A_SILU_MUL_FN = smul
    msig = getattr(lib, "vt_mul_sigmoid_bf16_run", None)
    if msig is not None:
        msig.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        msig.restype = ctypes.c_int
        _DP4A_MUL_SIG_FN = msig
    rmsw = getattr(lib, "vt_rms_norm_w1_bf16_run", None)
    if rmsw is not None:
        rmsw.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p]
        rmsw.restype = ctypes.c_int
        _DP4A_RMS_W1_FN = rmsw
    deqe = getattr(lib, "vt_nvfp4_dequant_expert_bf16_run", None)
    if deqe is not None:
        deqe.argtypes = [ctypes.c_void_p] + [ctypes.c_int] * 9 + [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        deqe.restype = ctypes.c_int
        _DP4A_DEQ_EXP_FN = deqe
    h2d = getattr(lib, "vt_h2d_copy_async", None)
    if h2d is not None:
        h2d.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p]
        h2d.restype = ctypes.c_int
        _DP4A_H2D_FN = h2d
    bcopy = getattr(lib, "vt_batch_copy_ptrs_run", None)
    if bcopy is not None:
        bcopy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_void_p]
        bcopy.restype = ctypes.c_int
        _DP4A_BATCH_COPY_FN = bcopy
    broute = getattr(lib, "vt_device_block_route_run", None)
    if broute is not None:
        broute.argtypes = [ctypes.c_void_p] * 27 + [ctypes.c_int, ctypes.c_int, ctypes.c_float] + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        broute.restype = ctypes.c_int
        _DP4A_BLK_ROUTE_FN = broute
    gconv = getattr(lib, "vt_gdn_conv1d_silu_capture_run", None)
    if gconv is not None:
        gconv.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        gconv.restype = ctypes.c_int
        _DP4A_GDN_CONV_FN = gconv
    ggb = getattr(lib, "vt_gdn_gate_beta_run", None)
    if ggb is not None:
        ggb.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        ggb.restype = ctypes.c_int
        _DP4A_GDN_GB_FN = ggb
    gng = getattr(lib, "vt_gdn_norm_gate_run", None)
    if gng is not None:
        gng.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_void_p]
        gng.restype = ctypes.c_int
        _DP4A_GDN_NG_FN = gng
    fp8gus = getattr(lib, "vt_fp8_gate_up_silu_run", None)
    if fp8gus is not None:
        fp8gus.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        fp8gus.restype = ctypes.c_int
        _DP4A_FP8_GUS_FN = fp8gus
    bf16g = getattr(lib, "vt_bf16_gemv_run", None)
    if bf16g is not None:
        bf16g.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        bf16g.restype = ctypes.c_int
        _DP4A_BF16_GEMV_FN = bf16g
    nv4g = getattr(lib, "vt_nvfp4_gemv_run", None)
    if nv4g is not None:
        nv4g.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        nv4g.restype = ctypes.c_int
        _DP4A_NVFP4_GEMV_FN = nv4g
    nv4gus = getattr(lib, "vt_nvfp4_gate_up_silu_run", None)
    if nv4gus is not None:
        nv4gus.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        nv4gus.restype = ctypes.c_int
        _DP4A_NVFP4_GUS_FN = nv4gus
    nv4deq = getattr(lib, "vt_nvfp4_dequant_dense_bf16_run", None)
    if nv4deq is not None:
        nv4deq.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_void_p]
        nv4deq.restype = ctypes.c_int
        _DP4A_NVFP4_DEQ_DENSE_FN = nv4deq
    hsel = getattr(lib, "vt_hs_hint_select_sys_run", None)
    if hsel is not None:
        hsel.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_float,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        hsel.restype = ctypes.c_int
        _DP4A_HS_HINT_SEL_FN = hsel
    qpost = getattr(lib, "vt_qsa_post_static_run", None)
    if qpost is not None:
        qpost.argtypes = [ctypes.c_void_p] * 15 + [ctypes.c_int] * 5 + [ctypes.c_float, ctypes.c_void_p]
        qpost.restype = ctypes.c_int
        _DP4A_QSA_POST_FN = qpost
    qscore = getattr(lib, "vt_qsa_score_static_run", None)
    if qscore is not None:
        qscore.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        qscore.restype = ctypes.c_int
        _DP4A_QSA_SCORE_FN = qscore
    pftile = getattr(lib, "vt_prefill_routed_tile_run", None)
    if pftile is not None:
        pftile.argtypes = (
            [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
            + [ctypes.c_void_p] * 3
            + [ctypes.c_int] * 10
            + [ctypes.c_void_p] * 4
            + [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        )
        pftile.restype = ctypes.c_int
        _DP4A_PREFILL_TILE_FN = pftile
    _DP4A_LIB = fn
    return fn


def device_block_route_fused_cuda(
    raw: Tensor, resident_all: Tensor, used_io: Tensor, slots_all: Tensor, row_table: Tensor | None,
    layer_t: Tensor, errors: Tensor, fields: dict[str, Tensor], record: Tensor, *,
    lmax: int, thr: float, token_cap: int, layer_cap: int,
    semantics_union: bool, count_forced_in_used: bool, standin_rank: int,
    layer_thr: Tensor | None = None,
    layer_standin: Tensor | None = None,
) -> bool:
    """E-H32: device_block_route ＋ stacks 書込みを単一 CUDA C カーネルで実行（約 8,880 → 48 カーネル起動）。"""
    if raw.device.type != "cuda" or raw.dtype != BF or not (1 <= int(raw.shape[0]) <= 8) or not (1 <= lmax <= 12):
        return False
    _load_dp4a_lib(raw.device)
    fn = _DP4A_BLK_ROUTE_FN
    if fn is None:
        return False
    raw_c = raw.contiguous()
    stream = int(torch.cuda.current_stream(raw.device).cuda_stream)
    rc = int(fn(
        ctypes.c_void_p(int(raw_c.data_ptr())),
        ctypes.c_void_p(int(resident_all.data_ptr())),
        ctypes.c_void_p(int(used_io.data_ptr())),
        ctypes.c_void_p(int(slots_all.data_ptr())),
        ctypes.c_void_p(int(row_table.data_ptr()) if row_table is not None else 0),
        ctypes.c_void_p(int(layer_t.data_ptr())),
        ctypes.c_void_p(int(errors.data_ptr())),
        ctypes.c_void_p(int(fields["ids"].data_ptr())),
        ctypes.c_void_p(int(fields["weights"].data_ptr())),
        ctypes.c_void_p(int(fields["token_loads"].data_ptr())),
        ctypes.c_void_p(int(fields["used_ids"].data_ptr())),
        ctypes.c_void_p(int(fields["used_out"].data_ptr())),
        ctypes.c_void_p(int(fields["loads"].data_ptr())),
        ctypes.c_void_p(int(fields["n_loads"].data_ptr())),
        ctypes.c_void_p(int(fields["added"].data_ptr())),
        ctypes.c_void_p(int(fields["forced"].data_ptr())),
        ctypes.c_void_p(int(fields["hits"].data_ptr())),
        ctypes.c_void_p(int(fields["misses"].data_ptr())),
        ctypes.c_void_p(int(fields["refilled"].data_ptr())),
        ctypes.c_void_p(int(fields["dropped"].data_ptr())),
        ctypes.c_void_p(int(fields["retention"].data_ptr())),
        ctypes.c_void_p(int(fields["lanes"].data_ptr())),
        ctypes.c_void_p(int(fields["lane_probs"].data_ptr())),
        ctypes.c_void_p(int(fields["keep"].data_ptr())),
        ctypes.c_void_p(int(record.data_ptr())),
        ctypes.c_void_p(int(layer_thr.data_ptr()) if layer_thr is not None else 0),
        ctypes.c_void_p(int(layer_standin.data_ptr()) if layer_standin is not None else 0),
        int(raw_c.shape[0]),
        int(lmax),
        float(thr),
        int(token_cap),
        int(layer_cap),
        1 if semantics_union else 0,
        1 if count_forced_in_used else 0,
        int(standin_rank),
        ctypes.c_void_p(stream),
    ))
    if rc != 0:
        raise BlockError(f"BLOCK vt_device_block_route_run failed (cudaError={rc})")
    return True


def hs_gpu_stage_cuda(
    job_n: Tensor,
    job_slot: Tensor,
    job_glob: Tensor,
    job_tok: Tensor,
    job_pair: Tensor,
    pool_tensor: Tensor,
    stage_meta: Tensor,
    stage_buf: Tensor,
    stage_glob: Tensor,
    stage_blk_row: Tensor,
    stage_blk_tok: Tensor,
    stage_blk_pair: Tensor,
    *,
    blocks: int,
    job_offset: int,
    expert_bytes: int,
    vram_cache_slots: int = 0,
) -> bool:
    """HS_FLAG_GPU_LOADS: pinned pool_tensor から VRAM stage_buf へ cache-volatile UVA コピーし dp4a 用 index を構築する。"""
    dev = stage_buf.device
    if dev.type != "cuda":
        return False
    _load_dp4a_lib(dev)
    fn = _DP4A_HS_GPU_STAGE_FN
    if fn is None:
        return False
    pool_stride = int(pool_tensor.shape[1])
    stream = int(torch.cuda.current_stream(dev).cuda_stream)
    rc = int(fn(
        ctypes.c_void_p(int(job_n.data_ptr())),
        ctypes.c_void_p(int(job_slot.data_ptr())),
        ctypes.c_void_p(int(job_glob.data_ptr())),
        ctypes.c_void_p(int(job_tok.data_ptr())),
        ctypes.c_void_p(int(job_pair.data_ptr())),
        ctypes.c_void_p(int(pool_tensor.data_ptr())),
        ctypes.c_void_p(int(stage_meta.data_ptr())),
        ctypes.c_void_p(int(stage_buf.data_ptr())),
        ctypes.c_void_p(int(stage_glob.data_ptr())),
        ctypes.c_void_p(int(stage_blk_row.data_ptr())),
        ctypes.c_void_p(int(stage_blk_tok.data_ptr())),
        ctypes.c_void_p(int(stage_blk_pair.data_ptr())),
        int(blocks),
        int(job_offset),
        int(vram_cache_slots),
        int(pool_stride),
        int(expert_bytes),
        ctypes.c_void_p(stream),
    ))
    if rc != 0:
        raise BlockError(f"BLOCK vt_hs_gpu_stage_sys_run failed (cudaError={rc})")
    return True


def has_direct_uva_stage_cuda(device: torch.device) -> bool:
    """Direct-UVA ステージカーネル（`vt_direct_uva_stage_run`）が利用可能か。"""
    if device.type != "cuda":
        return False
    _load_dp4a_lib(device)
    return _DP4A_DIRECT_UVA_STAGE_FN is not None


def direct_uva_stage_cuda(
    ids: Tensor,
    slots_l: Tensor,
    row_table: Tensor | None,
    all_globals: Tensor,
    shm_base_ptr: int,
    d_loaded_n: Tensor,
    h_loaded_n: Tensor,
    h_loaded_meta: Tensor,
    err_dev: Tensor | None,
    stage_meta: Tensor,
    stage_buf: Tensor,
    stage_glob: Tensor,
    stage_blk_row: Tensor,
    stage_blk_tok: Tensor,
    stage_blk_pair: Tensor,
    *,
    layer: int,
    rows: int,
    blocks: int,
    job_offset: int,
    vram_cache_slots: int,
    pool_size: int,
    record_loads: bool,
    shm_stride: int,
    expert_bytes: int,
    flush_host: bool = True,
) -> bool:
    """Direct-UVA: GPU 上で非 GPU 常駐 expert を計画し、共有 pinned `/dev/shm` 表から VRAM へ直接ステージコピーする。"""
    dev = stage_buf.device
    if dev.type != "cuda":
        return False
    _load_dp4a_lib(dev)
    fn = _DP4A_DIRECT_UVA_STAGE_FN
    if fn is None:
        return False
    ids_c = ids.to(torch.int64).contiguous() if (ids.dtype != torch.int64 or not ids.is_contiguous()) else ids
    slots_c = slots_l.contiguous() if not slots_l.is_contiguous() else slots_l
    rt_ptr = int(row_table.data_ptr()) if row_table is not None else 0
    err_ptr = int(err_dev.data_ptr()) if err_dev is not None else 0
    stage_stride = int(stage_buf.shape[1])
    stream = int(torch.cuda.current_stream(dev).cuda_stream)
    rc = int(fn(
        ctypes.c_void_p(int(ids_c.data_ptr())),
        ctypes.c_void_p(int(slots_c.data_ptr())),
        ctypes.c_void_p(rt_ptr),
        ctypes.c_void_p(int(all_globals.data_ptr())),
        ctypes.c_void_p(int(shm_base_ptr)),
        ctypes.c_void_p(int(d_loaded_n.data_ptr())),
        ctypes.c_void_p(int(h_loaded_n.data_ptr())),
        ctypes.c_void_p(int(h_loaded_meta.data_ptr())),
        ctypes.c_void_p(err_ptr),
        ctypes.c_void_p(int(stage_meta.data_ptr())),
        ctypes.c_void_p(int(stage_buf.data_ptr())),
        ctypes.c_void_p(int(stage_glob.data_ptr())),
        ctypes.c_void_p(int(stage_blk_row.data_ptr())),
        ctypes.c_void_p(int(stage_blk_tok.data_ptr())),
        ctypes.c_void_p(int(stage_blk_pair.data_ptr())),
        int(layer),
        int(rows),
        int(blocks),
        int(job_offset),
        int(vram_cache_slots),
        int(pool_size),
        1 if record_loads else 0,
        1 if flush_host else 0,
        int(shm_stride),
        int(stage_stride),
        int(expert_bytes),
        ctypes.c_void_p(stream),
    ))
    if rc != 0:
        raise BlockError(f"BLOCK vt_direct_uva_stage_run failed (cudaError={rc})")
    return True


def h2d_copy_async_cuda(dst_ptr: int, src_ptr: int, nbytes: int, stream_ptr: int, device: torch.device) -> bool:
    """E-H30: cudaHostRegister 済みの host バッファから device へ CPU memcpy なしで非同期 H2D DMA する。"""
    fn = _DP4A_H2D_FN
    if fn is None:
        _load_dp4a_lib(device)
        fn = _DP4A_H2D_FN
        if fn is None:
            return False
    rc = int(fn(dst_ptr, src_ptr, int(nbytes), stream_ptr))
    if rc != 0:
        raise BlockError(f"BLOCK vt_h2d_copy_async failed (cudaError={rc})")
    return True


def batch_copy_ptrs_cuda(dst_ptrs_dev: Tensor, src_ptrs_dev: Tensor, count: int, nbytes: int, stream_ptr: int,
                         device: torch.device) -> bool:
    """複数の `(dst_ptr, src_ptr)` を 1 回の CUDA カーネル起動で一括コピーする（VRAM D2D / pinned UVA 両対応）。"""
    if count <= 0:
        return True
    fn = _DP4A_BATCH_COPY_FN
    if fn is None:
        _load_dp4a_lib(device)
        fn = _DP4A_BATCH_COPY_FN
        if fn is None:
            return False
    rc = int(fn(int(dst_ptrs_dev.data_ptr()), int(src_ptrs_dev.data_ptr()), int(count), int(nbytes), stream_ptr))
    if rc != 0:
        raise BlockError(f"BLOCK vt_batch_copy_ptrs_run failed (cudaError={rc})")
    return True


def prefill_routed_tile_cuda(
    x: Tensor,
    rows_base: Tensor,
    row_indices: np.ndarray,
    all_pairs: np.ndarray,
    offs: np.ndarray,
    ms: np.ndarray,
    layout: Layout,
    out_pairs: Tensor,
    *,
    all_pairs_dev: Tensor | None = None,
) -> bool:
    """E-H38b / E-H42a: Prefill Routed MoE のタイル単位 C++/cuBLAS 一括実行（1 回の gather・融合 dequant・ゼロコピー silu_mul・1 回の scatter）。

    `all_pairs_dev`（事前 H2D 済み GPU テンソル）を渡すとタイルループ内で計算ストリーム上の H2D を行わず、
    RTX 3060 の単一 H2D Copy Engine で次タイルの重み転送と完全並列化できる。
    """
    if x.device.type != "cuda" or x.dtype != BF or (layout.hidden & 15) != 0 or (layout.inter & 15) != 0:
        return False
    _load_dp4a_lib(x.device)
    fn = _DP4A_PREFILL_TILE_FN
    if fn is None:
        return False
    n_exp = int(row_indices.size)
    total_m = int(all_pairs_dev.numel()) if all_pairs_dev is not None else int(all_pairs.size)
    if n_exp == 0 or total_m == 0:
        return True
    dev = x.device
    h, inter = layout.hidden, layout.inter
    skey = (str(dev), inter, h)
    scratch = _PREFILL_EXP_SCRATCH.get(skey)
    if scratch is None:
        scratch = (
            torch.empty((2 * inter, h), dtype=BF, device=dev),
            torch.empty((h, inter), dtype=BF, device=dev),
        )
        _PREFILL_EXP_SCRATCH[skey] = scratch
    w_gu, w_down = scratch
    max_m = int(ms.max())
    act = _PREFILL_ACT_SCRATCH.get(skey)
    if act is None or int(act[0].shape[0]) < max_m or int(act[2].shape[0]) < total_m:
        cap_m = max(max_m, int(act[0].shape[0]) if act is not None else 256)
        cap_tot = max(total_m, int(act[2].shape[0]) if act is not None else 4096)
        act = (
            torch.empty((cap_m, 2 * inter), dtype=BF, device=dev),
            torch.empty((cap_m, inter), dtype=BF, device=dev),
            torch.empty((cap_tot, h), dtype=BF, device=dev),
        )
        _PREFILL_ACT_SCRATCH[skey] = act
    gu_buf, mid_buf, out_buf = act
    out_sorted = out_buf[:total_m]
    if all_pairs_dev is not None:
        all_p = all_pairs_dev
    else:
        p_arr = np.ascontiguousarray(all_pairs, dtype=np.int64)
        pkey = str(dev)
        ring = _PREFILL_PIN_RING.get(pkey)
        if ring is None or int(ring[0][0].shape[0]) < total_m:
            cap_p = max(total_m, 32768)
            ring = ([torch.empty((cap_p,), dtype=torch.int64, pin_memory=True) for _ in range(4)], [None, None, None, None], 0)
            _PREFILL_PIN_RING[pkey] = ring
        bufs, evs, idx_r = ring
        ev_prev = evs[idx_r]
        if ev_prev is not None:
            ev_prev.synchronize()
        pin_view = bufs[idx_r][:total_m]
        pin_view.numpy()[:] = p_arr
        all_p = pin_view.to(dev, non_blocking=True)
        ev_cur = torch.cuda.Event()  # type: ignore[no-untyped-call]
        ev_cur.record()
        evs[idx_r] = ev_cur
        _PREFILL_PIN_RING[pkey] = (bufs, evs, (idx_r + 1) & 3)
    all_t = all_p // TOP_K
    x_sorted = x.index_select(0, all_t)
    r_arr = np.ascontiguousarray(row_indices, dtype=np.int32)
    o_arr = np.ascontiguousarray(offs, dtype=np.int32)
    m_arr = np.ascontiguousarray(ms, dtype=np.int32)
    stream = int(torch.cuda.current_stream(dev).cuda_stream)
    g, u, d = layout.gate, layout.up, layout.down
    rc = int(fn(
        int(x_sorted.data_ptr()),
        int(out_sorted.data_ptr()),
        int(rows_base.data_ptr()),
        int(rows_base.stride(0)),
        int(r_arr.ctypes.data),
        int(o_arr.ctypes.data),
        int(m_arr.ctypes.data),
        n_exp,
        g.data, g.scale, g.glob,
        u.data, u.scale, u.glob,
        d.data, d.scale, d.glob,
        int(w_gu.data_ptr()),
        int(w_down.data_ptr()),
        int(gu_buf.data_ptr()),
        int(mid_buf.data_ptr()),
        h, inter, stream,
    ))
    if rc != 0:
        raise BlockError(f"BLOCK vt_prefill_routed_tile_run failed (rc={rc})")
    out_pairs.index_copy_(0, all_p, out_sorted)
    return True


def prefill_routed_cublas_cuda(x: Tensor, sub: Plan, layout: Layout, rows: Tensor, out_pairs: Tensor) -> bool:
    """E-H28 / E-H38b: Prefill 向け Routed MoE の Tensor Core cuBLAS 経路（`prefill_routed_tile_cuda` へ委譲）。"""
    if x.device.type != "cuda" or x.dtype != BF or (layout.hidden & 15) != 0 or (layout.inter & 15) != 0:
        return False
    _load_dp4a_lib(x.device)
    if _DP4A_PREFILL_TILE_FN is None and _DP4A_DEQ_EXP_FN is None:
        return False
    n_exp = len(sub.experts)
    if n_exp == 0:
        return True
    row_of_blk = sub.row_of_block()
    by_row_pairs: list[list[int]] = [[] for _ in range(n_exp)]
    rp = sub.row_pair
    for b, r_idx in enumerate(row_of_blk):
        base = b * BM
        lst = by_row_pairs[r_idx]
        for j in range(BM):
            p = rp[base + j]
            if p >= 0:
                lst.append(p)
    flat_p: list[int] = []
    r_idx_list: list[int] = []
    off_list: list[int] = []
    m_list: list[int] = []
    for r_idx, plist in enumerate(by_row_pairs):
        if plist:
            r_idx_list.append(r_idx)
            off_list.append(len(flat_p))
            m_list.append(len(plist))
            flat_p.extend(plist)
    if not flat_p:
        return True
    if _DP4A_PREFILL_TILE_FN is not None:
        return prefill_routed_tile_cuda(
            x,
            rows,
            np.asarray(r_idx_list, dtype=np.int32),
            np.asarray(flat_p, dtype=np.int64),
            np.asarray(off_list, dtype=np.int32),
            np.asarray(m_list, dtype=np.int32),
            layout,
            out_pairs,
        )
    dev = x.device
    h, inter = layout.hidden, layout.inter
    skey = (str(dev), inter, h)
    scratch = _PREFILL_EXP_SCRATCH.get(skey)
    if scratch is None:
        scratch = (
            torch.empty((2 * inter, h), dtype=BF, device=dev),
            torch.empty((h, inter), dtype=BF, device=dev),
        )
        _PREFILL_EXP_SCRATCH[skey] = scratch
    w_gu, w_down = scratch
    all_p = torch.tensor(flat_p, dtype=torch.int64, device=dev)
    all_t = all_p // TOP_K
    base_ptr = int(rows.data_ptr())
    row_stride = int(rows.stride(0))
    stream = int(torch.cuda.current_stream(dev).cuda_stream)
    w_gu_ptr, w_dn_ptr = int(w_gu.data_ptr()), int(w_down.data_ptr())
    g, u, d = layout.gate, layout.up, layout.down
    for r_idx, off, m in zip(r_idx_list, off_list, m_list, strict=True):
        rc = _DP4A_DEQ_EXP_FN(
            base_ptr + r_idx * row_stride,
            g.data, g.scale, g.glob,
            u.data, u.scale, u.glob,
            d.data, d.scale, d.glob,
            w_gu_ptr, w_dn_ptr, h, inter, stream,
        )
        if rc != 0:
            raise BlockError(f"BLOCK nvfp4_dequant_expert_bf16 failed (cudaError={rc})")
        p_t = all_p[off:off + m]
        t_t = all_t[off:off + m]
        xe = x.index_select(0, t_t)
        gu = torch.nn.functional.linear(xe, w_gu)
        mid = silu_mul_bf16_cuda(gu[:, :inter], gu[:, inter:])
        if mid is None:
            mid = (torch.nn.functional.silu(gu[:, :inter].float()).to(BF).float() * gu[:, inter:].float()).to(BF)
        out_e = torch.nn.functional.linear(mid, w_down)
        out_pairs.index_copy_(0, p_t, out_e)
    return True


def device_plan_cuda(
    ids: Tensor, weights: Tensor, slots: Tensor, *, row_table: Tensor | None = None, gpu_only: bool = False
) -> tuple[Tensor, ...] | None:
    """E-H27b / E-H39a: `device_plan`（＋任意の `tier_rows`・`gpu_only`）を単一 CUDA C カーネルで実行（bit 完全一致）。"""
    if ids.device.type != "cuda" or not (1 <= int(ids.shape[0]) <= 16):
        return None
    _load_dp4a_lib(ids.device)
    use_v2 = row_table is not None or gpu_only
    if use_v2:
        if _DP4A_DEV_PLAN_V2_FN is None:
            return None
    elif _DP4A_DEV_PLAN_FN is None:
        return None
    n = int(ids.shape[0])
    pairs = n * TOP_K
    dev = ids.device
    ids_c = ids.contiguous()
    w_c = weights.contiguous()
    sl_c = slots.contiguous()
    rt_c = row_table.contiguous() if row_table is not None else None
    blk_row = torch.empty((pairs,), dtype=torch.int64, device=dev)
    blk_tok = torch.empty((pairs, BM), dtype=torch.int32, device=dev)
    blk_pair = torch.empty((pairs * BM,), dtype=torch.int64, device=dev)
    slot_index = torch.empty((n, TOP_K), dtype=torch.int32, device=dev)
    pair_tok = torch.empty((pairs,), dtype=torch.int32, device=dev)
    pair_row = torch.empty((pairs,), dtype=torch.int64, device=dev)
    folded = torch.empty((n, TOP_K), dtype=torch.float32, device=dev)
    n_blocks = torch.empty((), dtype=torch.int64, device=dev)
    experts = torch.empty((pairs,), dtype=torch.int64, device=dev)
    stream = int(torch.cuda.current_stream(dev).cuda_stream)
    if use_v2:
        rc = _DP4A_DEV_PLAN_V2_FN(
            int(ids_c.data_ptr()), int(w_c.data_ptr()), int(sl_c.data_ptr()),
            int(rt_c.data_ptr()) if rt_c is not None else 0,
            int(blk_row.data_ptr()), int(blk_tok.data_ptr()), int(blk_pair.data_ptr()),
            int(slot_index.data_ptr()), int(pair_tok.data_ptr()), int(pair_row.data_ptr()),
            int(folded.data_ptr()), int(n_blocks.data_ptr()), int(experts.data_ptr()),
            n, 1 if gpu_only else 0, stream,
        )
    else:
        rc = _DP4A_DEV_PLAN_FN(
            int(ids_c.data_ptr()), int(w_c.data_ptr()), int(sl_c.data_ptr()),
            int(blk_row.data_ptr()), int(blk_tok.data_ptr()), int(blk_pair.data_ptr()),
            int(slot_index.data_ptr()), int(pair_tok.data_ptr()), int(pair_row.data_ptr()),
            int(folded.data_ptr()), int(n_blocks.data_ptr()), int(experts.data_ptr()),
            n, stream,
        )
    if rc != 0:
        raise BlockError(f"BLOCK device_plan_cuda failed (cudaError={rc})")
    return (blk_row, blk_tok, blk_pair, slot_index, pair_tok, pair_row, folded, n_blocks, experts)


def drafter_gqa_attn_cuda(
    q: Tensor, k_ring: Tensor, v_ring: Tensor, k_blk: Tensor, v_blk: Tensor,
    lo_dev: Tensor, n_rows_dev: Tensor, *, scale: float,
) -> Tensor | None:
    """E-H39e: Drafter GQA Attention をリングバッファ直接参照＋有効長 n_rows のみ走査の融合カーネルで実行（CUDA Graph 対応）。"""
    if q.device.type != "cuda" or q.ndim != 3 or k_ring.ndim != 3 or v_ring.ndim != 3:
        return None
    if k_blk.ndim != 3 or v_blk.ndim != 3 or not k_ring.is_contiguous() or not v_ring.is_contiguous():
        return None
    if k_ring.dtype != torch.float32 or v_ring.dtype != torch.float32:
        return None
    n, heads, d = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    window, kv_heads, dk = int(k_ring.shape[0]), int(k_ring.shape[1]), int(k_ring.shape[2])
    if dk != d or d < 32 or d > 256 or (d & 31) != 0 or heads % kv_heads != 0:
        return None
    if tuple(v_ring.shape) != (window, kv_heads, d) or tuple(k_blk.shape) != (n, kv_heads, d) or tuple(v_blk.shape) != (n, kv_heads, d):
        return None
    if lo_dev.dtype != torch.int64 or n_rows_dev.dtype != torch.int64:
        return None
    _load_dp4a_lib(q.device)
    fn = _DP4A_DRAFTER_ATTN_FN
    if fn is None:
        return None
    qc = q.float().contiguous()
    kbc = k_blk.float().contiguous()
    vbc = v_blk.float().contiguous()
    loc = lo_dev.contiguous()
    nrc = n_rows_dev.contiguous()
    out = torch.empty((n, heads, d), dtype=torch.float32, device=q.device)
    stream = int(torch.cuda.current_stream(q.device).cuda_stream)
    rc = int(fn(
        int(qc.data_ptr()), int(k_ring.data_ptr()), int(v_ring.data_ptr()),
        int(kbc.data_ptr()), int(vbc.data_ptr()),
        int(loc.data_ptr()), int(nrc.data_ptr()),
        int(out.data_ptr()), n, heads, kv_heads, window, d, float(scale), stream,
    ))
    if rc != 0:
        raise BlockError(f"BLOCK vt_drafter_gqa_attn_run failed (cudaError={rc})")
    return out


def observe_mass_e512_cuda(logits: Tensor) -> Tensor | None:
    """E-H39f: E=512, 1<=N<=16 の observe_mass（上位 10 FP64 softmax + scatter）を 1 カーネルで実行する。"""
    if logits.device.type != "cuda" or logits.dtype != BF or logits.ndim != 2:
        return None
    n, e = int(logits.shape[0]), int(logits.shape[1])
    if e != 512 or not (1 <= n <= 16):
        return None
    _load_dp4a_lib(logits.device)
    fn = _DP4A_OBS_MASS_FN
    if fn is None:
        return None
    lc = logits.contiguous()
    out = torch.empty((n, 512), dtype=torch.float64, device=logits.device)
    stream = int(torch.cuda.current_stream(logits.device).cuda_stream)
    rc = int(fn(int(lc.data_ptr()), int(out.data_ptr()), n, stream))
    if rc != 0:
        raise BlockError(f"BLOCK vt_observe_mass_e512_run failed (cudaError={rc})")
    return out


def top10_e512_cuda(logits: Tensor) -> Tensor | None:
    """E-H40d: E=512 FP32 の安定降順 top-10（同点は ID 昇順）を 1-warp/row CUDA カーネルで取得する。"""
    if logits.device.type != "cuda" or logits.ndim != 2 or int(logits.shape[1]) != 512 or int(logits.shape[0]) < 1:
        return None
    _load_dp4a_lib(logits.device)
    fn = _DP4A_TOP10_E512_FN
    if fn is None:
        return None
    n = int(logits.shape[0])
    lc = logits.float().contiguous()
    out_ids = torch.empty((n, TOP_K), dtype=torch.int64, device=logits.device)
    stream = int(torch.cuda.current_stream(logits.device).cuda_stream)
    rc = int(fn(int(lc.data_ptr()), 0, int(out_ids.data_ptr()), 0, 0, n, 0, stream))
    if rc != 0:
        raise BlockError(f"BLOCK vt_top10_e512_run failed (cudaError={rc})")
    return out_ids


def refill_select_e512_cuda(logits: Tensor, pool_mask: Tensor) -> tuple[Tensor, Tensor, Tensor] | None:
    """E-H40d: E=512 の refill_select（1D `[512]` または 2D `[N, 512]` の bool マスク）を単一 CUDA カーネルで実行する。"""
    if logits.device.type != "cuda" or logits.ndim != 2 or int(logits.shape[1]) != 512 or int(logits.shape[0]) < 1:
        return None
    if pool_mask.dtype != torch.bool or pool_mask.device != logits.device:
        return None
    n = int(logits.shape[0])
    if pool_mask.ndim == 1 and int(pool_mask.shape[0]) == 512:
        mask_2d = 0
    elif pool_mask.ndim == 2 and tuple(pool_mask.shape) == (n, 512):
        mask_2d = 1
    else:
        return None
    _load_dp4a_lib(logits.device)
    fn = _DP4A_TOP10_E512_FN
    if fn is None:
        return None
    lc = logits.float().contiguous()
    mc = pool_mask.contiguous()
    out_ids = torch.empty((n, TOP_K), dtype=torch.int64, device=logits.device)
    out_w = torch.empty((n, TOP_K), dtype=torch.float32, device=logits.device)
    out_u = torch.empty((n, TOP_K), dtype=torch.bool, device=logits.device)
    stream = int(torch.cuda.current_stream(logits.device).cuda_stream)
    rc = int(fn(int(lc.data_ptr()), int(mc.data_ptr()), int(out_ids.data_ptr()), int(out_w.data_ptr()), int(out_u.data_ptr()),
                n, mask_2d, stream))
    if rc != 0:
        raise BlockError(f"BLOCK vt_top10_e512_run (refill) failed (cudaError={rc})")
    return out_ids, out_w.to(logits.dtype), out_u


def silu_mul_bf16_cuda(gate: Tensor, up: Tensor) -> Tensor | None:
    """E-H27b: `bf(bf(silu(gate.float())).float() * up.float())` の融合 CUDA C カーネル。"""
    if gate.device.type != "cuda" or gate.dtype != BF or up.dtype != BF:
        return None
    _load_dp4a_lib(gate.device)
    if _DP4A_SILU_MUL_FN is None:
        return None
    g_c, u_c = gate.contiguous(), up.contiguous()
    out = torch.empty_like(g_c)
    stream = int(torch.cuda.current_stream(gate.device).cuda_stream)
    rc = _DP4A_SILU_MUL_FN(int(g_c.data_ptr()), int(u_c.data_ptr()), int(out.data_ptr()), int(g_c.numel()), stream)
    if rc != 0:
        raise BlockError(f"BLOCK silu_mul_bf16_cuda failed (cudaError={rc})")
    return out


def mul_sigmoid_bf16_cuda(down: Tensor, scalar_gate: Tensor) -> Tensor | None:
    """E-H27b: `bf(down.float() * sigmoid(scalar_gate))` の融合 CUDA C カーネル。"""
    if down.device.type != "cuda" or down.dtype != BF or scalar_gate.dtype != torch.float32 or down.ndim != 2:
        return None
    _load_dp4a_lib(down.device)
    if _DP4A_MUL_SIG_FN is None:
        return None
    d_c, sg_c = down.contiguous(), scalar_gate.reshape(-1).contiguous()
    rows, cols = int(d_c.shape[0]), int(d_c.shape[1])
    if int(sg_c.numel()) != rows:
        return None
    out = torch.empty_like(d_c)
    stream = int(torch.cuda.current_stream(down.device).cuda_stream)
    rc = _DP4A_MUL_SIG_FN(int(d_c.data_ptr()), int(sg_c.data_ptr()), int(out.data_ptr()), rows, cols, stream)
    if rc != 0:
        raise BlockError(f"BLOCK mul_sigmoid_bf16_cuda failed (cudaError={rc})")
    return out


def rms_norm_w1_bf16_cuda(x: Tensor, w1: Tensor, eps: float) -> Tensor | None:
    """E-H27b: `_norm_w1`（BF16 入力 × FP32 (1+w)）の融合 CUDA C カーネル。"""
    if x.device.type != "cuda" or x.dtype != BF or w1.dtype != torch.float32 or w1.ndim != 1:
        return None
    _load_dp4a_lib(x.device)
    if _DP4A_RMS_W1_FN is None:
        return None
    cols = int(x.shape[-1])
    if int(w1.shape[0]) != cols:
        return None
    x_c = x.contiguous()
    w_c = w1.contiguous()
    rows = int(x_c.numel() // cols)
    out = torch.empty_like(x_c)
    stream = int(torch.cuda.current_stream(x.device).cuda_stream)
    rc = _DP4A_RMS_W1_FN(int(x_c.data_ptr()), int(w_c.data_ptr()), int(out.data_ptr()), rows, cols, float(eps), stream)
    if rc != 0:
        raise BlockError(f"BLOCK rms_norm_w1_bf16_cuda failed (cudaError={rc})")
    return out


def uva_stage_copy_cuda(uva_base: Tensor, off_dev: Tensor, glob_dev: Tensor, blk_row: Tensor, blk_tok: Tensor,
                        stage_buf: Tensor, stage_glob: Tensor, stage_blk_row: Tensor) -> bool:
    """CUDA Graph 対応の PCIe-share staging コピー。有効ブロックだけを UVA → VRAM staging へ一括転送する。"""
    _load_dp4a_lib(stage_buf.device)
    if _DP4A_UVA_STAGE_FN is None:
        return False
    blocks = int(blk_row.shape[0])
    expert_bytes = int(stage_buf.shape[1])
    stream = int(torch.cuda.current_stream(stage_buf.device).cuda_stream)
    rc = _DP4A_UVA_STAGE_FN(
        int(uva_base.data_ptr()), int(off_dev.data_ptr()), int(glob_dev.data_ptr()),
        int(blk_row.data_ptr()), int(blk_tok.data_ptr()),
        int(stage_buf.data_ptr()), int(stage_glob.data_ptr()), int(stage_blk_row.data_ptr()),
        blocks, expert_bytes, stream,
    )
    if rc != 0:
        raise BlockError(f"BLOCK uva_stage_copy_cuda failed (cudaError={rc})")
    return True


def fp8_dequant_bf16_cuda(codes: Tensor, scale: Tensor) -> Tensor | None:
    """Prefill 向け: FP8 (E4M3 block128) 重みを高速 CUDA C kernel で BF16 へ一括復元する（cuBLAS BF16 GEMM 用）。"""
    if codes.device.type != "cuda" or codes.ndim != 2 or int(codes.shape[1]) % 4 != 0:
        return None
    _load_dp4a_lib(codes.device)
    fn = _DP4A_FP8_DEQ_FN
    if fn is None:
        return None
    n, k = int(codes.shape[0]), int(codes.shape[1])
    cc = codes.contiguous()
    sc = scale.contiguous()
    out = torch.empty((n, k), dtype=BF, device=codes.device)
    stream = int(torch.cuda.current_stream(codes.device).cuda_stream)
    rc = int(fn(cc.data_ptr(), sc.data_ptr(), out.data_ptr(), n, k, int(sc.shape[1]), stream))
    if rc != 0:
        raise BlockError(f"BLOCK vt_fp8_dequant_bf16_run failed (cudaError={rc})")
    return out


def gdn_recur_capture_cuda(
    q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor, recur: Tensor, scale: float,
    *, s_out: Tensor | None = None,
) -> tuple[Tensor, Tensor] | None:
    """D1 / E-H39a: GDN 検証 block (1<=n<=16, kd=128, vd%32==0) の融合再帰＋位置別状態書出し（1 kernel で n step 完了）。"""
    if q.device.type != "cuda":
        return None
    # q, k: [1, n, kh, kd] BF16, v: [1, n, vh, vd] BF16, g, beta: [1, n, vh] F32, recur: [vh, kd, vd] F32
    n, kh, kd = int(q.shape[1]), int(q.shape[2]), int(q.shape[3])
    vh, vd = int(v.shape[2]), int(v.shape[3])
    if kd != 128 or vd % 32 != 0 or not 1 <= n <= 16:
        return None
    _load_dp4a_lib(q.device)
    fn = _DP4A_GDN_CAP_FN
    if fn is None:
        return None
    qc, kc, vc = q.contiguous(), k.contiguous(), v.contiguous()
    gc, bc, rc_in = g.float().contiguous(), beta.float().contiguous(), recur.float().contiguous()
    u_out = torch.empty((n, vh, vd), dtype=BF, device=q.device)
    if s_out is not None:
        if tuple(s_out.shape) != (n, vh, kd, vd) or s_out.dtype != torch.float32 or not s_out.is_contiguous() or s_out.device != q.device:
            raise BlockError("BLOCK gdn_recur_capture_cuda s_out buffer mismatch")
        s_dst = s_out
    else:
        s_dst = torch.empty((n, vh, kd, vd), dtype=torch.float32, device=q.device)
    stream = int(torch.cuda.current_stream(q.device).cuda_stream)
    rc = int(fn(qc.data_ptr(), kc.data_ptr(), vc.data_ptr(), gc.data_ptr(), bc.data_ptr(), rc_in.data_ptr(),
                u_out.data_ptr(), s_dst.data_ptr(), n, kh, vh, kd, vd, float(scale), stream))
    if rc != 0:
        raise BlockError(f"BLOCK vt_gdn_recur_capture_run failed (cudaError={rc})")
    return u_out, s_dst


def fp8_linear_dp4a_cuda(x: Tensor, codes: Tensor, scale: Tensor, *, out_f32: bool = False) -> Tensor | None:
    """Dense FP8 W8A16 GEMV（1 <= M <= 8, K % 16 == 0）。uint4 16B coalesced + s_e4m3 LUT。使えなければ None。"""
    if x.device.type != "cuda" or x.ndim != 2 or codes.ndim != 2:
        return None
    m, k = int(x.shape[0]), int(x.shape[1])
    if not 1 <= m <= 8 or k % 4 != 0:
        return None
    _load_dp4a_lib(x.device)
    fn = _DP4A_FP8_FN
    if fn is None:
        return None
    n = int(codes.shape[0])
    xc = x.contiguous()
    cc = codes.contiguous()
    sc = scale.contiguous()
    out = torch.empty((m, n), dtype=torch.float32 if out_f32 else BF, device=x.device)
    stream = int(torch.cuda.current_stream(x.device).cuda_stream)
    rc = int(fn(xc.data_ptr(), cc.data_ptr(), sc.data_ptr(), out.data_ptr(), m, n, k, int(sc.shape[1]), int(out_f32), stream))
    if rc != 0:
        raise BlockError(f"BLOCK vt_fp8_linear_run failed (cudaError={rc})")
    return out


def bf16_gemv_cuda(x: Tensor, w: Tensor, *, out_f32: bool = False) -> Tensor | None:
    """E-H35e: BF16 重みの直接 BF16→FP32 積和 GEMV（`w.float()` の一時確保と cuBLAS SGEMM を排除、M<=8）。"""
    if x.device.type != "cuda" or x.dtype != BF or w.dtype != BF or x.ndim != 2 or w.ndim != 2:
        return None
    m, k = int(x.shape[0]), int(x.shape[1])
    n = int(w.shape[0])
    if not (1 <= m <= 8) or (k & 7) != 0 or n < 1 or int(w.shape[1]) != k:
        return None
    _load_dp4a_lib(x.device)
    fn = _DP4A_BF16_GEMV_FN
    if fn is None:
        return None
    xc, wc = x.contiguous(), w.contiguous()
    if (xc.data_ptr() & 15) != 0 or (wc.data_ptr() & 15) != 0:
        return None
    out = torch.empty((m, n), dtype=torch.float32 if out_f32 else BF, device=x.device)
    stream = int(torch.cuda.current_stream(x.device).cuda_stream)
    rc = int(fn(xc.data_ptr(), wc.data_ptr(), out.data_ptr(), m, n, k, 1 if out_f32 else 0, stream))
    if rc != 0:
        raise BlockError(f"BLOCK vt_bf16_gemv_run failed (cudaError={rc})")
    return out


def fp8_gate_up_silu_cuda(x: Tensor, g_codes: Tensor, g_scale: Tensor, u_codes: Tensor, u_scale: Tensor) -> Tensor | None:
    """E-H35c: shared_expert の gate_proj + up_proj + SiLU*mul を 1 カーネルで融合実行（1<=M<=8, K%8==0）。"""
    if x.device.type != "cuda" or x.dtype != BF or x.ndim != 2:
        return None
    m, k = int(x.shape[0]), int(x.shape[1])
    n = int(g_codes.shape[0])
    if not (1 <= m <= 8) or (k & 7) != 0 or n < 128 or tuple(g_codes.shape) != tuple(u_codes.shape):
        return None
    if int(g_scale.shape[1]) != int(u_scale.shape[1]):
        return None
    _load_dp4a_lib(x.device)
    fn = _DP4A_FP8_GUS_FN
    if fn is None:
        return None
    xc = x.contiguous()
    gc, gs = g_codes.contiguous(), g_scale.contiguous()
    uc, us = u_codes.contiguous(), u_scale.contiguous()
    if (xc.data_ptr() & 15) != 0 or (gc.data_ptr() & 7) != 0 or (uc.data_ptr() & 7) != 0:
        return None
    out = torch.empty((m, n), dtype=BF, device=x.device)
    stream = int(torch.cuda.current_stream(x.device).cuda_stream)
    rc = int(fn(xc.data_ptr(), gc.data_ptr(), gs.data_ptr(), uc.data_ptr(), us.data_ptr(), out.data_ptr(),
                m, n, k, int(gs.shape[1]), stream))
    if rc != 0:
        raise BlockError(f"BLOCK vt_fp8_gate_up_silu_run failed (cudaError={rc})")
    return out


def nvfp4_gemv_cuda(
    x: Tensor, data: Tensor, block: Tensor, global_: Tensor, *, out_f32: bool = False,
) -> Tensor | None:
    """Fused BF16 x NVFP4 dense GEMV on CUDA (1 <= M <= 8, K % 16 == 0, CUDA Graph safe, zero BF16 weight alloc)."""
    if (
        x.device.type != "cuda" or x.dtype != BF or x.ndim != 2
        or data.dtype != torch.uint8 or block.dtype != torch.uint8 or data.ndim != 2
    ):
        return None
    m, k = int(x.shape[0]), int(x.shape[1])
    n = int(data.shape[0])
    if not (1 <= m <= 8) or (k & 15) != 0 or n < 1 or int(data.shape[1]) * 2 != k:
        return None
    _load_dp4a_lib(x.device)
    fn = _DP4A_NVFP4_GEMV_FN
    if fn is None:
        return None
    xc = x.contiguous()
    dc = data.contiguous()
    bc = block.contiguous()
    gc = global_.reshape(1).to(device=x.device, dtype=torch.float32).contiguous()
    if (xc.data_ptr() & 15) != 0 or (dc.data_ptr() & 7) != 0:
        return None
    out = torch.empty((m, n), dtype=torch.float32 if out_f32 else BF, device=x.device)
    stream = int(torch.cuda.current_stream(x.device).cuda_stream)
    rc = int(fn(xc.data_ptr(), dc.data_ptr(), bc.data_ptr(), gc.data_ptr(), out.data_ptr(),
                m, n, k, 1 if out_f32 else 0, stream))
    if rc != 0:
        raise BlockError(f"BLOCK vt_nvfp4_gemv_run failed (cudaError={rc})")
    return out


def nvfp4_gate_up_silu_cuda(
    x: Tensor,
    g_data: Tensor, g_block: Tensor, g_glob: Tensor,
    u_data: Tensor, u_block: Tensor, u_glob: Tensor,
) -> Tensor | None:
    """Fused shared_expert NVFP4 gate_proj + up_proj + SiLU*mul in 1 CUDA kernel (1 <= M <= 8, K % 16 == 0)."""
    if x.device.type != "cuda" or x.dtype != BF or x.ndim != 2:
        return None
    m, k = int(x.shape[0]), int(x.shape[1])
    n = int(g_data.shape[0])
    if not (1 <= m <= 8) or (k & 15) != 0 or n < 1 or tuple(g_data.shape) != tuple(u_data.shape) or int(g_data.shape[1]) * 2 != k:
        return None
    _load_dp4a_lib(x.device)
    fn = _DP4A_NVFP4_GUS_FN
    if fn is None:
        return None
    xc = x.contiguous()
    gd, gb = g_data.contiguous(), g_block.contiguous()
    ud, ub = u_data.contiguous(), u_block.contiguous()
    gg = g_glob.reshape(1).to(device=x.device, dtype=torch.float32).contiguous()
    ug = u_glob.reshape(1).to(device=x.device, dtype=torch.float32).contiguous()
    if (xc.data_ptr() & 15) != 0 or (gd.data_ptr() & 7) != 0 or (ud.data_ptr() & 7) != 0:
        return None
    out = torch.empty((m, n), dtype=BF, device=x.device)
    stream = int(torch.cuda.current_stream(x.device).cuda_stream)
    rc = int(fn(xc.data_ptr(), gd.data_ptr(), gb.data_ptr(), gg.data_ptr(),
                ud.data_ptr(), ub.data_ptr(), ug.data_ptr(), out.data_ptr(), m, n, k, stream))
    if rc != 0:
        raise BlockError(f"BLOCK vt_nvfp4_gate_up_silu_run failed (cudaError={rc})")
    return out


def nvfp4_dequant_dense_bf16_cuda(data: Tensor, block: Tensor, global_: Tensor) -> Tensor | None:
    """Coalesced 1-kernel NVFP4 -> BF16 dequant for dense prefill GEMM on CUDA (transient 1-matrix buffer)."""
    if data.device.type != "cuda" or data.dtype != torch.uint8 or block.dtype != torch.uint8 or data.ndim != 2:
        return None
    o, k_half = int(data.shape[0]), int(data.shape[1])
    k = k_half * 2
    if o < 1 or (k & 15) != 0:
        return None
    _load_dp4a_lib(data.device)
    fn = _DP4A_NVFP4_DEQ_DENSE_FN
    if fn is None:
        return None
    dc, bc = data.contiguous(), block.contiguous()
    gc = global_.reshape(1).to(device=data.device, dtype=torch.float32).contiguous()
    if (dc.data_ptr() & 7) != 0:
        return None
    out = torch.empty((o, k), dtype=BF, device=data.device)
    total_groups = o * (k >> 4)
    stream = int(torch.cuda.current_stream(data.device).cuda_stream)
    rc = int(fn(dc.data_ptr(), bc.data_ptr(), gc.data_ptr(), out.data_ptr(), total_groups, stream))
    if rc != 0:
        raise BlockError(f"BLOCK vt_nvfp4_dequant_dense_bf16_run failed (cudaError={rc})")
    return out


def gdn_conv1d_silu_capture_cuda(
    conv_ctx: Tensor, proj: Tensor, conv_w: Tensor, *, capture_all: bool, ctx_out: Tensor | None = None,
) -> tuple[Tensor, Tensor] | None:
    """E-H35b / E-H39a: GDN conv1d + SiLU + capture conv_ctx 書出しを 1 カーネルで実行。"""
    if proj.device.type != "cuda" or proj.dtype != BF or conv_ctx.dtype != BF:
        return None
    if conv_w.dtype not in (BF, torch.float32) or conv_w.ndim != 2:
        return None
    n, c = int(proj.shape[0]), int(proj.shape[1])
    w = int(conv_w.shape[1])
    if n < 1 or (capture_all and n > 16) or not (2 <= w <= 8) or tuple(conv_ctx.shape) != (c, w - 1) or int(conv_w.shape[0]) != c:
        return None
    _load_dp4a_lib(proj.device)
    fn = _DP4A_GDN_CONV_FN
    if fn is None:
        return None
    ctx_c, proj_c, cw_c = conv_ctx.contiguous(), proj.contiguous(), conv_w.contiguous()
    conv_out = torch.empty((n, c), dtype=BF, device=proj.device)
    want_shape = (n, c, w - 1) if capture_all else (c, w - 1)
    if ctx_out is not None:
        if tuple(ctx_out.shape) != want_shape or ctx_out.dtype != BF or not ctx_out.is_contiguous() or ctx_out.device != proj.device:
            raise BlockError("BLOCK gdn_conv1d_silu_capture_cuda ctx_out buffer mismatch")
        ctx_dst = ctx_out
    else:
        ctx_dst = torch.empty(want_shape, dtype=BF, device=proj.device)
    stream = int(torch.cuda.current_stream(proj.device).cuda_stream)
    rc = int(fn(ctx_c.data_ptr(), proj_c.data_ptr(), cw_c.data_ptr(), conv_out.data_ptr(), ctx_dst.data_ptr(),
                n, c, w, 1 if cw_c.dtype == BF else 0, 1 if capture_all else 0, stream))
    if rc != 0:
        raise BlockError(f"BLOCK vt_gdn_conv1d_silu_capture_run failed (cudaError={rc})")
    return conv_out, ctx_dst


def gdn_gate_beta_cuda(a_proj: Tensor, b_proj: Tensor, a_log: Tensor, dt_bias: Tensor) -> tuple[Tensor, Tensor] | None:
    """E-H35b: GDN の g = -exp(a_log)*softplus(a_proj+dt_bias) と beta = sigmoid(b_proj) を 1 カーネルで実行。"""
    if a_proj.device.type != "cuda" or a_proj.dtype != BF or b_proj.dtype != BF:
        return None
    if a_log.dtype not in (BF, torch.float32) or dt_bias.dtype not in (BF, torch.float32):
        return None
    n, vh = int(a_proj.shape[0]), int(a_proj.shape[1])
    if tuple(b_proj.shape) != (n, vh) or int(a_log.numel()) != vh or int(dt_bias.numel()) != vh:
        return None
    _load_dp4a_lib(a_proj.device)
    fn = _DP4A_GDN_GB_FN
    if fn is None:
        return None
    ap_c, bp_c, al_c, dt_c = a_proj.contiguous(), b_proj.contiguous(), a_log.contiguous(), dt_bias.contiguous()
    g_out = torch.empty((1, n, vh), dtype=torch.float32, device=a_proj.device)
    beta_out = torch.empty((1, n, vh), dtype=torch.float32, device=a_proj.device)
    stream = int(torch.cuda.current_stream(a_proj.device).cuda_stream)
    rc = int(fn(ap_c.data_ptr(), bp_c.data_ptr(), al_c.data_ptr(), dt_c.data_ptr(),
                g_out.data_ptr(), beta_out.data_ptr(), n, vh,
                1 if al_c.dtype == BF else 0, 1 if dt_c.dtype == BF else 0, stream))
    if rc != 0:
        raise BlockError(f"BLOCK vt_gdn_gate_beta_run failed (cudaError={rc})")
    return g_out, beta_out


def gdn_norm_gate_cuda(u: Tensor, z: Tensor, norm_w: Tensor, eps: float) -> Tensor | None:
    """E-H35b: GDN 出力の bf(rmsnorm(u) * norm_w * sigmoid(z)) を 1 カーネルで実行。"""
    if u.device.type != "cuda" or u.dtype != BF or z.dtype != BF or norm_w.dtype not in (BF, torch.float32):
        return None
    if u.ndim != 3 or tuple(z.shape) != tuple(u.shape):
        return None
    n, vh, vd = int(u.shape[0]), int(u.shape[1]), int(u.shape[2])
    if int(norm_w.numel()) != vd:
        return None
    _load_dp4a_lib(u.device)
    fn = _DP4A_GDN_NG_FN
    if fn is None:
        return None
    uc, zc, nwc = u.contiguous(), z.contiguous(), norm_w.contiguous()
    out = torch.empty((n, vh * vd), dtype=BF, device=u.device)
    stream = int(torch.cuda.current_stream(u.device).cuda_stream)
    rc = int(fn(uc.data_ptr(), zc.data_ptr(), nwc.data_ptr(), out.data_ptr(),
                n * vh, vd, float(eps), 1 if nwc.dtype == BF else 0, stream))
    if rc != 0:
        raise BlockError(f"BLOCK vt_gdn_norm_gate_run failed (cudaError={rc})")
    return out


def hs_hint_select_cuda(
    logits1: Tensor, res1: Tensor, hint_buf: Tensor, seq_dev: Tensor,
    *, layer1: int, thr1: float, top_k: int, cap: int,
    logits2: Tensor | None = None, res2: Tensor | None = None, layer2: int = 0, thr2: float = 0.0,
) -> bool:
    """E-H35g: L+1 / L+2 先読み候補抽出（softmax + topK + resident/threshold/cap）と hint 書込みを 1 カーネルで実行。"""
    if logits1.device.type != "cuda" or logits1.dtype != BF or res1.dtype != torch.bool:
        return False
    if logits1.ndim != 2 or int(logits1.shape[1]) != 512 or int(res1.numel()) != 512:
        return False
    rows = int(logits1.shape[0])
    if not (1 <= rows <= 8) or not (1 <= top_k <= 10) or cap < 1:
        return False
    has_l2 = 0
    l2_ptr, r2_ptr = 0, 0
    l2_c: Tensor | None = None
    r2_c: Tensor | None = None
    if logits2 is not None and res2 is not None:
        if (logits2.device.type != "cuda" or logits2.dtype != BF or res2.dtype != torch.bool
                or tuple(logits2.shape) != (rows, 512) or int(res2.numel()) != 512):
            return False
        has_l2 = 1
        l2_c, r2_c = logits2.contiguous(), res2.contiguous()
        l2_ptr, r2_ptr = l2_c.data_ptr(), r2_c.data_ptr()
    if (2 if has_l2 else 1) * rows * top_k > 128:
        return False
    _load_dp4a_lib(logits1.device)
    fn = _DP4A_HS_HINT_SEL_FN
    if fn is None:
        return False
    l1_c, r1_c = logits1.contiguous(), res1.contiguous()
    stream = int(torch.cuda.current_stream(logits1.device).cuda_stream)
    rc = int(fn(
        l1_c.data_ptr(), r1_c.data_ptr(), l2_ptr, r2_ptr,
        hint_buf.data_ptr(), seq_dev.data_ptr(),
        int(layer1), float(thr1), int(layer2), float(thr2),
        rows, int(top_k), int(cap), has_l2, stream,
    ))
    if rc != 0:
        raise BlockError(f"BLOCK vt_hs_hint_select_sys_run failed (cudaError={rc})")
    return True


def qsa_post_static_cuda(
    q: Tensor, gate: Tensor, order_in: Tensor, meta: Tensor, pos_long: Tensor, kv_max: Tensor,
    buf_k: Tensor, buf_v: Tensor, buf_vs: Tensor, buf_vg: Tensor,
    m_part: Tensor, l_part: Tensor, o_part: Tensor, bad_flag: Tensor,
    *, k_scale: float,
) -> Tensor | None:
    """E-H36a: QSA post_static を UVA 直接読込み＋Split-K FlashDecoding 融合カーネルで実行（33.6MB work 不要）。"""
    if q.device.type != "cuda" or q.dtype != BF or gate.dtype != BF or q.ndim != 3:
        return None
    n, qh, d = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    kvh = int(buf_k.shape[1])
    if d != 256 or not (1 <= n <= 8) or kvh < 1 or qh % kvh != 0:
        return None
    group = qh // kvh
    if group > 16 or tuple(gate.shape) != (n, qh, d):
        return None
    if order_in.dtype != torch.int64 or meta.dtype != torch.int64 or pos_long.dtype != torch.int64:
        return None
    for t in (buf_k, buf_v, buf_vs, buf_vg):
        if not t.is_contiguous() or not ((t.device.type == "cpu" and t.is_pinned()) or t.device == q.device):
            return None
    _load_dp4a_lib(q.device)
    fn = _DP4A_QSA_POST_FN
    if fn is None:
        return None
    qc, gc, oc = q.contiguous(), gate.contiguous(), order_in.contiguous()
    mc, pc, kmc = meta.contiguous(), pos_long.contiguous(), kv_max.contiguous()
    s_splits = int(m_part.shape[2])
    budget = int(oc.shape[1])
    out = torch.empty((n, qh * d), dtype=BF, device=q.device)
    stream = int(torch.cuda.current_stream(q.device).cuda_stream)
    rc = int(fn(
        qc.data_ptr(), gc.data_ptr(), oc.data_ptr(), mc.data_ptr(), pc.data_ptr(), kmc.data_ptr(),
        buf_k.data_ptr(), buf_v.data_ptr(), buf_vs.data_ptr(), buf_vg.data_ptr(),
        m_part.data_ptr(), l_part.data_ptr(), o_part.data_ptr(), bad_flag.data_ptr(), out.data_ptr(),
        n, kvh, group, budget, s_splits, float(k_scale), stream,
    ))
    if rc != 0:
        raise BlockError(f"BLOCK vt_qsa_post_static_run failed (cudaError={rc})")
    return out


def qsa_score_static_cuda(
    groups: Tensor, q32: Tensor, g_row: Tensor, sc_buf: Tensor, order_out: Tensor, *, cap: int, budget: int
) -> bool:
    """E-H36a: QSA score_static を有効長 g_row 早期終了＋exact 3-pass radix topK で実行。"""
    if groups.device.type != "cuda" or groups.dtype != BF or q32.dtype != torch.float32 or g_row.dtype != torch.int64:
        return False
    if q32.ndim != 3 or int(q32.shape[1]) != 4 or int(q32.shape[2]) != 128 or int(groups.shape[1]) != 128:
        return False
    n = int(q32.shape[0])
    if not (1 <= n <= 8) or cap < budget or budget < 1 or (groups.data_ptr() & 7) != 0:
        return False
    _load_dp4a_lib(groups.device)
    fn = _DP4A_QSA_SCORE_FN
    if fn is None:
        return False
    gc, qc, grc = groups.contiguous(), q32.contiguous(), g_row.contiguous()
    stream = int(torch.cuda.current_stream(groups.device).cuda_stream)
    rc = int(fn(gc.data_ptr(), qc.data_ptr(), grc.data_ptr(), sc_buf.data_ptr(), order_out.data_ptr(), n, cap, budget, stream))
    if rc != 0:
        raise BlockError(f"BLOCK vt_qsa_score_static_run failed (cudaError={rc})")
    return True


def hs_cuda_ops(device: torch.device) -> tuple[Any, Any, Any, Any] | None:
    """E-H21: CUDA C の publish/wait/copy/hint 関数群を返す（使えなければ None）。"""
    _load_dp4a_lib(device)
    return _DP4A_HS_FNS


def nvfp4_linear_dp4a_cuda(x: Tensor, data: Tensor, block: Tensor, global_: Tensor) -> Tensor | None:
    """DFlash2 drafter 等向け: FP32 x[M, K] × NVFP4 (data[O, K/2], block[O, K/16], global_[1]) → FP32 out[M, O]。

    1 <= M <= 8 かつ nvcc ビルド済み `__dp4a` が使える時だけ融合実行（FP32 全展開なし）。使えなければ None。
    """
    if x.device.type != "cuda" or x.ndim != 2 or data.ndim != 2:
        return None
    m, k = int(x.shape[0]), int(x.shape[1])
    if not 1 <= m <= 8 or k % GROUP_FP4 != 0:
        return None
    _load_dp4a_lib(x.device)
    lin = _DP4A_LINEAR_FN
    if lin is None:
        return None
    o = int(data.shape[0])
    xf = x.float().contiguous()
    data_c = data.contiguous()
    block_c = block.contiguous()
    glob_c = global_.reshape(1).to(device=x.device, dtype=torch.float32).contiguous()
    key = str(x.device)
    buf = _DP4A_LIN_SCRATCH.get(key)
    need_q = m * k
    need_s = m * (k // GROUP_FP4)
    if buf is None or buf[0].numel() < need_q or buf[1].numel() < need_s:
        qx = torch.empty(max(need_q, 8 * 16384), dtype=torch.int8, device=x.device)
        sx = torch.empty(max(need_s, 8 * 1024), dtype=torch.float32, device=x.device)
        buf = (qx, sx)
        _DP4A_LIN_SCRATCH[key] = buf
    qx, sx = buf
    out = torch.empty((m, o), dtype=torch.float32, device=x.device)
    stream = int(torch.cuda.current_stream(x.device).cuda_stream)
    rc = int(lin(xf.data_ptr(), m, o, k, qx.data_ptr(), sx.data_ptr(), data_c.data_ptr(), block_c.data_ptr(),
                 glob_c.data_ptr(), out.data_ptr(), stream))
    if rc != 0:
        raise BlockError(f"BLOCK vt_nvfp4_linear_dp4a_run failed (cudaError={rc})")
    return out


def _int8_lut(device: torch.device) -> Tensor:
    """2 × E2M1 の 16 値（int8）の表。device ごとに 1 回作る。"""
    key = str(device)
    cached = _INT8_LUT_CACHE.get(key)
    if cached is not None:
        return cached
    lut = torch.tensor(E2M1_INT8, dtype=torch.int8, device=device)
    _INT8_LUT_CACHE[key] = lut
    return lut


def quantize_q8_16(x: Tensor) -> tuple[Tensor, Tensor]:
    """2 次元 tensor [M, K] を 16 要素ごとの symmetric int8（q8_16）へ量子化する。

    戻りは (q: int8[M, K], scales: float32[M, K // 16])。全 0 の group は scale=0・q=0（NaN を出さない）。
    """
    if x.dim() != 2 or int(x.shape[1]) % GROUP_FP4 != 0:
        raise BlockError(f"BLOCK quantize_q8_16 needs 2D tensor with K % {GROUP_FP4} == 0 (got {tuple(x.shape)})")
    m, k = int(x.shape[0]), int(x.shape[1])
    g = x.float().reshape(m, k // GROUP_FP4, GROUP_FP4)
    amax = g.abs().amax(dim=-1)  # [M, K // 16]
    scales = amax / 127.0
    inv = torch.where(amax > 0.0, 127.0 / torch.where(amax > 0.0, amax, torch.ones_like(amax)), torch.zeros_like(amax))
    q = torch.round(g * inv.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8).reshape(m, k)
    return q.contiguous(), scales.contiguous()


def _e4m3_bytes_to_f32(raw: Tensor) -> Tensor:
    """uint8（E4M3FN）の tensor を FP32 へ復元する（CPU 参照用）。"""
    return raw.view(torch.float8_e4m3fn).to(torch.float32)


def _int8_proj_ref(q_a: Tensor, s_a: Tensor, data: Tensor, scale: Tensor, glob: float) -> Tensor:
    """1 行分の q8_16 活性 [M, K] × NVFP4 重み（data [N, K//2], scale [N, K//16]）の整数積和（CPU 参照）。"""
    m, k = int(q_a.shape[0]), int(q_a.shape[1])
    n = int(data.shape[0])
    groups = k // GROUP_FP4
    lut = _int8_lut(data.device).to(torch.int32)
    b = data.to(torch.int32)
    lo = lut[b & 15]
    hi = lut[(b >> 4) & 15]
    q_w = torch.stack((lo, hi), dim=-1).reshape(n, groups, GROUP_FP4)  # [N, G, 16] int32
    s_w = _e4m3_bytes_to_f32(scale).reshape(n, groups)  # [N, G] fp32
    qa_g = q_a.to(torch.int32).reshape(m, groups, GROUP_FP4)  # [M, G, 16] int32
    # group ごとの整数内積 [M, N, G] → FP32 で s_a × s_w を掛けて和を取る
    dots = torch.einsum("mgp,ngp->mng", qa_g, q_w).to(torch.float32)
    acc = (dots * (s_a[:, None, :] * s_w[None, :, :])).sum(dim=-1)
    return acc * (0.5 * float(glob))


def fused_pairs_int8_ref(
    x: Tensor,
    plan: Plan,
    layout: Layout,
    rows: Tensor,
    globals_: Tensor,
    out: Tensor | None = None,
) -> Tensor:
    """B3 の CPU 参照実装: q8_16 × (2×E2M1) の整数積和で pair 出力 [N*10, H]（BF16）を作る。"""
    n = len(plan.token_slots)
    out_t = torch.zeros((n * TOP_K, layout.hidden), dtype=BF, device=x.device) if out is None else out
    if plan.blocks == 0:
        return out_t
    q_x, s_x = quantize_q8_16(x)
    g, u, d = layout.gate, layout.up, layout.down
    block_row = plan.row_of_block()
    for blk in range(plan.blocks):
        pairs = [plan.row_pair[blk * BM + r] for r in range(BM) if plan.row_pair[blk * BM + r] >= 0]
        if not pairs:
            continue
        toks = [p // TOP_K for p in pairs]
        row = block_row[blk]
        raw = rows[row]
        gw = float(globals_[row, 0].item())
        uw = float(globals_[row, 1].item())
        dw = float(globals_[row, 2].item())
        gd = raw[g.data:g.data + layout.inter * (layout.hidden // 2)].reshape(layout.inter, layout.hidden // 2)
        gs = raw[g.scale:g.scale + layout.inter * (layout.hidden // 16)].reshape(layout.inter, layout.hidden // 16)
        ud = raw[u.data:u.data + layout.inter * (layout.hidden // 2)].reshape(layout.inter, layout.hidden // 2)
        us = raw[u.scale:u.scale + layout.inter * (layout.hidden // 16)].reshape(layout.inter, layout.hidden // 16)
        dd = raw[d.data:d.data + layout.hidden * (layout.inter // 2)].reshape(layout.hidden, layout.inter // 2)
        ds = raw[d.scale:d.scale + layout.hidden * (layout.inter // 16)].reshape(layout.hidden, layout.inter // 16)

        idx_t = torch.tensor(toks, dtype=torch.int64, device=x.device)
        vg = _int8_proj_ref(q_x[idx_t], s_x[idx_t], gd, gs, gw).to(BF).float()
        vu = _int8_proj_ref(q_x[idx_t], s_x[idx_t], ud, us, uw).to(BF).float()
        silu = (vg * torch.sigmoid(vg)).to(BF).float()
        mid = (silu * vu).to(BF)
        q_m, s_m = quantize_q8_16(mid)
        vd = _int8_proj_ref(q_m, s_m, dd, ds, dw).to(BF)
        for j, p in enumerate(pairs):
            out_t[p] = vd[j]
    return out_t


def _int8_kernels() -> tuple[Any, ...]:
    """B3 の Triton 整数積和 kernel（gate-up・down）。初回の CUDA 呼出しで 1 回だけ定義してキャッシュする。"""
    cached: tuple[Any, ...] | None = _INT8_CACHE.get("int8")
    if cached is not None:
        return cached
    import triton  # type: ignore[import-not-found, unused-ignore]
    import triton.language as tl  # type: ignore[import-not-found, unused-ignore]

    from vtrino_engine.backends.torch_device.fp8_linear import _jit_e4m3

    _e4m3_to_f32 = _jit_e4m3()

    @triton.jit  # type: ignore[untyped-decorator, unused-ignore]
    def _group16_dot(  # type: ignore[no-untyped-def, unused-ignore]
        qa_ptr, sa_ptr, data_ptr, scale_ptr, lut_ptr, tok_rows, cols, k0, in_dim,
        BM_: tl.constexpr, BN_: tl.constexpr, BK_: tl.constexpr,
    ):
        """[BM, BK] の int8 活性と [BN, BK] の 2×E2M1 int8 重みを 16 要素 group ごとに int32 で内積し、scale 積を FP32 で合算する。"""
        G_: tl.constexpr = BK_ // 16
        # 重み: byte を [BN, BK/2] でベクトル読み → nibble [BN, BK] → int8 LUT → [BN, G, 16] int32
        half = tl.arange(0, BK_ // 2)
        b = tl.load(data_ptr + cols[:, None] * (in_dim // 2) + (k0 // 2 + half)[None, :]).to(tl.int32)
        nib = tl.reshape(tl.join(b & 15, (b >> 4) & 15), (BN_, BK_))
        qw = tl.reshape(tl.load(lut_ptr + nib).to(tl.int32), (BN_, G_, 16))
        # scale_w: [BN, G] FP32
        g_idx = (k0 // 16) + tl.arange(0, G_)
        sw_raw = tl.load(scale_ptr + cols[:, None] * (in_dim // 16) + g_idx[None, :])
        sw = _e4m3_to_f32(sw_raw.to(tl.int32))
        # 活性: qa [BM, G, 16] int32、sa [BM, G] FP32
        ks = k0 + tl.arange(0, BK_)
        qa = tl.reshape(tl.load(qa_ptr + tok_rows[:, None] * in_dim + ks[None, :]).to(tl.int32), (BM_, G_, 16))
        sa = tl.load(sa_ptr + tok_rows[:, None] * (in_dim // 16) + g_idx[None, :])
        # group ごとに int32 積和 → 16 要素に 1 回だけ FP32 scale を掛けて合算
        acc = tl.zeros((BM_, BN_), dtype=tl.float32)
        for gg in tl.static_range(G_):
            # 16 要素の整数内積: [BM, 16] × [16, BN]
            qa_g = tl.sum(tl.where(tl.arange(0, G_)[None, :, None] == gg, qa, 0), axis=1)  # [BM, 16] int32
            qw_g = tl.sum(tl.where(tl.arange(0, G_)[None, :, None] == gg, qw, 0), axis=1)  # [BN, 16] int32
            sa_g = tl.sum(tl.where(tl.arange(0, G_)[None, :] == gg, sa, 0.0), axis=1)  # [BM] fp32
            sw_g = tl.sum(tl.where(tl.arange(0, G_)[None, :] == gg, sw, 0.0), axis=1)  # [BN] fp32
            dot_i = tl.sum(qa_g[:, None, :] * qw_g[None, :, :], axis=2).to(tl.float32)  # [BM, BN]
            acc += dot_i * (sa_g[:, None] * sw_g[None, :])
        return acc

    globals()["_e4m3_to_f32"] = _e4m3_to_f32
    globals()["_group16_dot"] = _group16_dot

    @triton.jit  # type: ignore[untyped-decorator, unused-ignore]
    def _int8_gate_up_kernel(  # type: ignore[no-untyped-def, unused-ignore]
        qx_ptr, sx_ptr, blk_row_ptr, blk_tok_ptr, bytes_ptr, glob_ptr, lut_ptr, mid_ptr, addr_ptr,
        H: tl.constexpr, I: tl.constexpr, BM_: tl.constexpr, BN_: tl.constexpr, BK_: tl.constexpr,
        GATE_D: tl.constexpr, GATE_S: tl.constexpr, UP_D: tl.constexpr, UP_S: tl.constexpr, ROW_BYTES: tl.constexpr,
        ADDR: tl.constexpr = False,
    ):
        """block（pid0）× 出力列タイル（pid1）。q8_16 活性 × 2×E2M1 重みの整数積和で SwiGLU 中間（BF16）を書く。"""
        blk = tl.program_id(0)
        nb = tl.program_id(1)
        pair_rows = tl.arange(0, BM_)
        tok = tl.load(blk_tok_ptr + blk * BM_ + pair_rows)
        if tl.max(tok, axis=0) >= 0:
            row = tl.load(blk_row_ptr + blk).to(tl.int64)
            if ADDR:
                base = bytes_ptr + tl.load(addr_ptr + row)
            else:
                base = bytes_ptr + row * ROW_BYTES
            valid = tok >= 0
            tok_s = tl.where(valid, tok, 0).to(tl.int64)
            cols = nb * BN_ + tl.arange(0, BN_)
            g_gate = tl.load(glob_ptr + row * 3) * 0.5
            g_up = tl.load(glob_ptr + row * 3 + 1) * 0.5
            acc_g = tl.zeros((BM_, BN_), dtype=tl.float32)
            acc_u = tl.zeros((BM_, BN_), dtype=tl.float32)
            for k0 in range(0, H, BK_):
                acc_g += _group16_dot(qx_ptr, sx_ptr, base + GATE_D, base + GATE_S, lut_ptr, tok_s, cols, k0, H, BM_, BN_, BK_)
                acc_u += _group16_dot(qx_ptr, sx_ptr, base + UP_D, base + UP_S, lut_ptr, tok_s, cols, k0, H, BM_, BN_, BK_)
            g_bf = (acc_g * g_gate).to(tl.bfloat16).to(tl.float32)
            silu = (g_bf * tl.sigmoid(g_bf)).to(tl.bfloat16).to(tl.float32)
            u_bf = (acc_u * g_up).to(tl.bfloat16).to(tl.float32)
            mixed = (silu * u_bf).to(tl.bfloat16)
            tl.store(mid_ptr + (blk * BM_ + pair_rows[:, None]) * I + cols[None, :], mixed,
                     mask=valid[:, None] & (cols[None, :] < I))

    @triton.jit  # type: ignore[untyped-decorator, unused-ignore]
    def _int8_down_kernel(  # type: ignore[no-untyped-def, unused-ignore]
        qm_ptr, sm_ptr, blk_row_ptr, blk_pair_ptr, bytes_ptr, glob_ptr, lut_ptr, out_ptr, addr_ptr,
        H: tl.constexpr, I: tl.constexpr, BM_: tl.constexpr, BN_: tl.constexpr, BK_: tl.constexpr,
        DOWN_D: tl.constexpr, DOWN_S: tl.constexpr, ROW_BYTES: tl.constexpr,
        ADDR: tl.constexpr = False,
    ):
        """block（pid0）× 出力列タイル（pid1）。q8_16 中間 × 2×E2M1 down 重みの整数積和で pair 出力（BF16）を書く。"""
        blk = tl.program_id(0)
        nb = tl.program_id(1)
        pair_rows = tl.arange(0, BM_)
        pair = tl.load(blk_pair_ptr + blk * BM_ + pair_rows)
        if tl.max(pair, axis=0) >= 0:
            row = tl.load(blk_row_ptr + blk).to(tl.int64)
            if ADDR:
                base = bytes_ptr + tl.load(addr_ptr + row)
            else:
                base = bytes_ptr + row * ROW_BYTES
            valid = pair >= 0
            mid_rows = (blk * BM_ + pair_rows).to(tl.int64)
            cols = nb * BN_ + tl.arange(0, BN_)
            g_down = tl.load(glob_ptr + row * 3 + 2) * 0.5
            acc = tl.zeros((BM_, BN_), dtype=tl.float32)
            for k0 in range(0, I, BK_):
                acc += _group16_dot(qm_ptr, sm_ptr, base + DOWN_D, base + DOWN_S, lut_ptr, mid_rows, cols, k0, I, BM_, BN_, BK_)
            tl.store(out_ptr + pair[:, None].to(tl.int64) * H + cols[None, :], (acc * g_down).to(tl.bfloat16),
                     mask=valid[:, None] & (cols[None, :] < H))

    kernels: tuple[Any, ...] = (_int8_gate_up_kernel, _int8_down_kernel)
    _INT8_CACHE["int8"] = kernels
    return kernels


def fused_pairs_int8_cuda(
    x: Tensor,
    plan: Plan | None,
    layout: Layout,
    rows: Tensor,
    globals_: Tensor,
    index: DeviceIndex | None = None,
    tiling: Tiling = DEFAULT_TILING,
    out: Tensor | None = None,
    *,
    shape: tuple[int, int] | None = None,
    addr: Tensor | None = None,
) -> Tensor:
    """B3（実験・既定 off）: q8_16 活性 × 2×E2M1 重みの整数積和で pair 出力 [N*10, H]（BF16）を計算する CUDA 経路。"""
    import triton  # type: ignore[import-not-found, unused-ignore]

    if x.device.type != "cuda":
        raise BlockError("BLOCK fused_pairs_int8_cuda requires a CUDA tensor")
    check_cuda_dims(layout)
    if plan is None:
        if index is None or shape is None:
            raise BlockError("BLOCK device-planned fused_pairs_int8_cuda requires index and shape=(blocks, n)")
        blocks, n = shape
        idx = index
    else:
        blocks, n = plan.blocks, len(plan.token_slots)
        idx = make_device_index(plan, x.device) if index is None else index
    dev = x.device
    pairs = n * TOP_K
    if out is None:
        out = torch.zeros((pairs, layout.hidden), dtype=BF, device=dev)
    if blocks == 0:
        return out
    use_addr = addr is not None
    if use_addr:
        assert addr is not None
        if addr.dtype != torch.int64 or addr.device != dev or addr.dim() != 1:
            raise BlockError("BLOCK fused routed int8 addr must be a CUDA int64 table")
    addr_t = addr if addr is not None else globals_
    row_bytes = int(rows.shape[1])
    g, u, d = layout.gate, layout.up, layout.down
    # n <= 4（decode・block 4 検証）かつ nvcc が使える時は CUDA C の __dp4a kernel を使う（RTX 3060 で ~127 GB/s、BF16 DOT の 4.7 倍）
    dp4a_fn = _load_dp4a_lib(dev) if n <= 4 else None
    if dp4a_fn is not None:
        xc = x.contiguous()
        rc_rows = rows.contiguous()
        rc_globs = globals_.contiguous()
        qx = torch.empty((n, layout.hidden), dtype=torch.int8, device=dev)
        sx = torch.empty((n, layout.hidden // GROUP_FP4), dtype=torch.float32, device=dev)
        mid = torch.zeros((blocks * BM, layout.inter), dtype=BF, device=dev)
        qm = torch.empty((blocks * BM, layout.inter), dtype=torch.int8, device=dev)
        sm = torch.empty((blocks * BM, layout.inter // GROUP_FP4), dtype=torch.float32, device=dev)
        stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
        addr_ptr = int(addr.data_ptr()) if addr is not None else 0
        rc = int(dp4a_fn(
            xc.data_ptr(), n, qx.data_ptr(), sx.data_ptr(),
            idx.blk_row.data_ptr(), idx.blk_tok.data_ptr(), idx.blk_pair.data_ptr(), blocks,
            rc_rows.data_ptr(), rc_globs.data_ptr(), addr_ptr,
            mid.data_ptr(), qm.data_ptr(), sm.data_ptr(), out.data_ptr(),
            layout.hidden, layout.inter, g.data, g.scale, u.data, u.scale, d.data, d.scale, row_bytes,
            stream_ptr,
        ))
        if rc != 0:
            raise BlockError(f"BLOCK vt_routed_dp4a_run CUDA error {rc}")
        return out
    lut = _int8_lut(dev)
    bn, bk, warps = tiling.bn, tiling.bk, tiling.warps

    q_x, s_x = quantize_q8_16(x.contiguous())
    mid = torch.zeros((blocks * BM, layout.inter), dtype=BF, device=dev)
    gate_up, down = _int8_kernels()
    gate_up[(blocks, triton.cdiv(layout.inter, bn))](
        q_x, s_x, idx.blk_row, idx.blk_tok, rows.contiguous(), globals_.contiguous(), lut, mid, addr_t,
        H=layout.hidden, I=layout.inter, BM_=BM, BN_=bn, BK_=bk,
        GATE_D=g.data, GATE_S=g.scale, UP_D=u.data, UP_S=u.scale, ROW_BYTES=row_bytes,
        ADDR=use_addr, num_warps=warps,
    )
    q_m, s_m = quantize_q8_16(mid)
    down[(blocks, triton.cdiv(layout.hidden, bn))](
        q_m, s_m, idx.blk_row, idx.blk_pair, rows.contiguous(), globals_.contiguous(), lut, out, addr_t,
        H=layout.hidden, I=layout.inter, BM_=BM, BN_=bn, BK_=bk,
        DOWN_D=d.data, DOWN_S=d.scale, ROW_BYTES=row_bytes,
        ADDR=use_addr, num_warps=warps,
    )
    return out


__all__ = [
    "E2M1_INT8",
    "fused_pairs_int8_cuda",
    "fused_pairs_int8_ref",
    "nvfp4_dequant_dense_bf16_cuda",
    "nvfp4_gate_up_silu_cuda",
    "nvfp4_gemv_cuda",
    "nvfp4_linear_dp4a_cuda",
    "quantize_q8_16",
]
