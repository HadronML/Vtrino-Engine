"""E-A の GPU 確認スクリプト（用意のみ・このセッションでは実行しない）。

実行は次の GPU レンタルで行う。CPU で通ったことを GPU の PASS に昇格しない。段ごとに JSON を 1 行出す。

使い方（repo root で）: python scripts/gpu_check_ea.py <段> [device]
  env       : CUDA・GPU 名・capability・TF32（無効化されているか）
  parity    : toy 配布（48 層×512 expert）で、reference と torch(device) の greedy token 列・routed 出力を比べる
              （device_min_tokens=1 で全呼出しを device 経路。bit 一致の検査は CPU の test で済み、ここは実 GPU の値）
  overlap   : 同期（sync）と重なり（overlap）で出力が bit 一致か。window と async_copies（実転送の件数）を出す
  w4a16     : 実寸法 10 expert の routed を token 数 1/4/16/64/256 で時間比較（W4A16 の実帯域の見積もりの元）
  wait      : cache 外の読込みの待ち時間（device の slot へ送る copy の時間を expert 1 個ずつ測る）
  toks      : toy 配布で decode の tok/s（同期 sync と overlap の比較。実モデルの tok/s ではない）
  vram      : torch.cuda.mem_get_info と、本 backend が確保した slot・staging の実 byte
  slot_compare: device slot 版と host bytes 版の routed の層時間（16 token の中央値）と toy の tok/s、読みの計数

安全: CUDA が無い device は生成時に BLOCK する（黙って CPU にしない）。実モデル（実重み）は読まない。
"""

from __future__ import annotations

import gc
import json
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch import Tensor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def out(stage: str, **kw: Any) -> None:
    """段の結果を 1 行の JSON で出す（後で集計できるように）。"""
    print(json.dumps({"stage": stage, **kw}, ensure_ascii=False, default=str), flush=True)


def sync(device: str) -> None:
    """計算の完了を待つ（時間計測の前後で使う）。CPU は no-op。"""
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def stage_env(device: str) -> None:
    """環境と、TF32 が無効化されているかを出す（参照と数値を揃える前提の確認）。"""
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend

    TorchDeviceBackend(device)
    info: dict[str, Any] = {"torch": torch.__version__, "cuda": torch.version.cuda, "available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        info |= {
            "name": torch.cuda.get_device_name(0),
            "capability": torch.cuda.get_device_capability(0),
            "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
        }
    out("env", **info)


_TOY_ROOT: Path | None = None  # --root で指定された固定パス（段をまたいで再利用する）


def _toy_backend_kwargs() -> dict[str, Any]:
    """toy の段の backend は従来の経路を明示する（E-H12 段 A）。

    E-H10 で CUDA の既定は融合 routed・FLA・融合 HC・graph になったが、toy 配布（hidden・intermediate 16）は融合 kernel の
    寸法条件（64 の倍数）を満たさず BLOCK する（2026-11-20 PRO 6000 で `fused kernel needs hidden and inter to be multiples of 64`）。
    toy の段は backend を直接作るので EA_* が効かない。ここで参照の GDN・torch の HC・graph なし・融合なしを明示する
    （E-H9 以前の toy の段の意味と同じ。CPU では既定と同じ値）。
    """
    return {"gdn_kernel": "reference", "hc_kernel": "torch", "cuda_graphs": False, "fused_routed": False}


def _toy64_geometry() -> Any:
    """融合 kernel の寸法条件（hidden・intermediate が 64 の倍数）を満たす toy（E-H12 段 A の fused_e2e 用）。他は toy と同じ。"""
    import dataclasses

    from vtrino_engine.engine import toy_geometry

    return dataclasses.replace(toy_geometry(), hidden=64, intermediate=64)


def _toy_root(variant: str = "toy", *, budget: int = 5500) -> tuple[Path, str]:
    """toy 配布を作る（検査用の合成重み。実重みは読まない）。

    --root を指定した時は固定パスに 1 回だけ作り、以後の段は再利用する（作成が約 105 秒かかるため）。
    manifest の SHA は配布の外（`<root>.sha256`）へ書く（配布の中へ余分なファイルを置かない）。
    既にある配布を作り直すのは --rebuild-root を明示した時だけ。SHA の無い既存配布は BLOCK（黙って作り直さない）。
    variant="toy64" は hidden・intermediate 64 の toy（融合 kernel の段）。--root の時は `<root>-toy64` に作る。
    既定と違う budget は `<root>[-toy64]-slots<budget>` に分離し、成功済みの別budgetの配布は上書きしない。
    """
    from tests.test_reference_loader import _write_distribution
    from vtrino_engine.dist.preflight import preflight
    from vtrino_engine.engine import toy_geometry
    from vtrino_engine.errors import BlockError

    if variant not in ("toy", "toy64"):
        raise SystemExit(f"BLOCK toy variant must be toy|toy64: {variant!r}")
    if type(budget) is not int or not 480 <= budget <= 24576:
        raise BlockError("BLOCK toy distribution budget must be an integer in 480..24576")
    geometry = toy_geometry() if variant == "toy" else _toy64_geometry()
    if _TOY_ROOT is None:
        root = Path(tempfile.mkdtemp(prefix="ea-gpu-toy-")).resolve()  # repo の外（作業木を汚さない）
        _, sha = _write_distribution(root, geometry, budget=budget)
        return root, sha
    root = _TOY_ROOT if variant == "toy" else _TOY_ROOT.parent / (_TOY_ROOT.name + "-toy64")
    if budget != 5500:
        root = root.with_name(root.name + f"-slots{budget}")
    sidecar = root.parent / (root.name + ".sha256")
    if sidecar.exists():
        sha = sidecar.read_text(encoding="utf-8").strip()
        if preflight(root, manifest_sha256=sha).manifest["budget"] != budget:
            raise BlockError("BLOCK toy distribution budget does not match the requested stage budget")
        return root, sha
    if root.exists() and any(root.iterdir()):
        raise RuntimeError(f"BLOCK toy root exists without its SHA sidecar: {root} (rebuild with --rebuild-root)")
    root.mkdir(parents=True, exist_ok=True)
    _, sha = _write_distribution(root, geometry, budget=budget)
    sidecar.write_text(sha + "\n", encoding="utf-8")
    return root, sha


def _route_guard(logits_list: list[Any]) -> dict[str, Any]:
    """mask 前の router logits（[N,512]）の上位 10 と、10 位・11 位の余裕（logit の差）の最小値を出す（E-H2 の route_guard）。

    余裕が小さいほど routing が変わりやすい。余裕の最小値が参照と kernel の差（床）より大きければ、経路は変わらないと言える。
    """
    margins: list[float] = []
    for lg in logits_list:
        x = lg.float().reshape(-1, lg.shape[-1])
        top = torch.topk(x, 11, dim=-1).values
        margins.extend(float(v) for v in (top[:, 9] - top[:, 10]).reshape(-1).tolist())
    return {"layers_observed": len(logits_list), "rows": len(margins),
            "min_margin_10_11": min(margins) if margins else None,
            "median_margin_10_11": sorted(margins)[len(margins) // 2] if margins else None}


def stage_parity(device: str) -> None:
    """reference と torch(device) の greedy token 列を比べる（全呼出しを device 経路にする）。route_guard も出す（E-H2）。"""
    from vtrino_engine.backends.base import Sampling
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
    from vtrino_engine.backends.torch_device.hybrid import HybridPolicy
    from vtrino_engine.engine import Engine, EngineConfig

    greedy = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)
    root, sha = _toy_root()
    ref = Engine.from_distribution(root, manifest_sha256=sha, config=EngineConfig(speculative=None))
    backend = TorchDeviceBackend(device, policy=HybridPolicy(device_min_tokens=1), **_toy_backend_kwargs())
    dev = Engine.from_distribution(root, manifest_sha256=sha, config=EngineConfig(speculative=None), backend=backend)
    msgs = [{"role": "user", "content": "hi"}]
    ref_logits: list[Any] = []
    dev_logits: list[Any] = []
    from vtrino_engine import engine as engine_mod

    original_observe = engine_mod._Observed.observe

    def recording(store: list[Any]) -> Any:
        """元の `_Observed.observe`（保存済み）を必ず呼ぶ wrapper。mask 前の logits を読取り専用で記録する（値・順序は変えない）。"""

        def wrapped(self_: Any, layer: int, logits: Any) -> None:
            store.append(logits.detach().float().cpu())
            original_observe(self_, layer, logits)

        return wrapped

    try:
        engine_mod._Observed.observe = recording(ref_logits)  # type: ignore[method-assign]
        a = ref.generate(msgs, sampling=greedy, max_tokens=3, stop=(), request_id="gpu-ref")
        engine_mod._Observed.observe = recording(dev_logits)  # type: ignore[method-assign]
        b = dev.generate(msgs, sampling=greedy, max_tokens=3, stop=(), request_id="gpu-dev")
    finally:
        engine_mod._Observed.observe = original_observe  # type: ignore[method-assign]
    out("parity", device=device, tokens_equal=a.generated == b.generated, reference=list(a.generated), device_tokens=list(b.generated),
        route_counts=backend.route_counts, dynamic=b.p2t.dynamic and {k: b.p2t.dynamic[k] for k in ("loaded_experts", "evictions")})
    same_top10 = all(torch.equal(torch.topk(r, 10, dim=-1).indices.sort(dim=-1).values, torch.topk(d, 10, dim=-1).indices.sort(dim=-1).values)
                     for r, d in zip(ref_logits, dev_logits, strict=False)) if ref_logits else None
    out("route_guard", device=device, top10_identical=same_top10, reference=_route_guard(ref_logits), device_path=_route_guard(dev_logits),
        logit_max_abs_diff=max((float((r - d).abs().max()) for r, d in zip(ref_logits, dev_logits, strict=False)), default=None),
        note="toy 配布（寸法は縮小）。routing が変わらないことは top10_identical と余裕（margin）で見る")


def stage_overlap(device: str) -> None:
    """sync と overlap の出力が bit 一致か、重なりの余地（window）と実転送（async_copies）を出す。

    async_copies>0 は非同期 lane（CUDA）で計算と並行に発行した件数。CPU の代用では 0 のまま（重なりの実測ではない）。
    """
    from vtrino_engine.backends.base import Sampling
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
    from vtrino_engine.backends.torch_device.hybrid import HybridPolicy
    from vtrino_engine.engine import Engine, EngineConfig

    greedy = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)
    root, sha = _toy_root()
    msgs = [{"role": "user", "content": "hi"}]
    results = {}
    for mode in ("sync", "overlap"):
        backend = TorchDeviceBackend(device, policy=HybridPolicy(device_min_tokens=1), **_toy_backend_kwargs())
        eng = Engine.from_distribution(root, manifest_sha256=sha, config=EngineConfig(dynamic_overlap=mode, speculative=None), backend=backend)
        results[mode] = eng.generate(msgs, sampling=greedy, max_tokens=3, stop=(), request_id=f"gpu-{mode}")
    s, o = results["sync"], results["overlap"]
    assert s.p2t.dynamic is not None and o.p2t.dynamic is not None  # 動的 cache の既定（p2t_mode=dynamic）では常に有る
    out("overlap", device=device, tokens_equal=s.generated == o.generated,
        sync_window=s.p2t.dynamic["overlap_window_layers"], overlap_window=o.p2t.dynamic["overlap_window_layers"],
        overlap_async_copies=o.p2t.dynamic["async_copies"], sync_async_copies=s.p2t.dynamic["async_copies"])


def stage_overlap_time(device: str) -> None:
    """層時間の実測: sync と overlap の decode の 1 token の時間（中央値）と、重なりの有無（async_copies）。

    toy 配布の値。実 routed の寸法（10 expert・2,764,812 B）の実測は実配布の GPU 実行で行う。
    重なりの効果は、overlap の時間が sync より短いこと（同じ出力）で見る。CPU では効果を測らない。
    """
    from vtrino_engine.backends.base import Sampling
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
    from vtrino_engine.backends.torch_device.hybrid import HybridPolicy
    from vtrino_engine.engine import Engine, EngineConfig

    greedy = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)
    root, sha = _toy_root()
    medians: dict[str, float] = {}
    counters: dict[str, dict[str, Any]] = {}
    for mode in ("sync", "overlap"):
        samples: list[float] = []
        for rep in range(5):
            backend = TorchDeviceBackend(device, policy=HybridPolicy(device_min_tokens=1), **_toy_backend_kwargs())
            eng = Engine.from_distribution(root, manifest_sha256=sha, config=EngineConfig(dynamic_overlap=mode, speculative=None), backend=backend)
            sync(device)
            t0 = time.perf_counter()
            r = eng.generate([{"role": "user", "content": "hi"}], sampling=greedy, max_tokens=4, stop=(),
                             request_id=f"time-{mode}-{rep}")
            sync(device)
            samples.append((time.perf_counter() - t0) / max(1, len(r.generated)))
            assert r.p2t.dynamic is not None
            counters[mode] = {k: r.p2t.dynamic[k] for k in ("overlap_window_layers", "async_copies", "loaded_experts")}
        medians[mode] = sorted(samples)[len(samples) // 2]
    out("overlap_time", device=device, seconds_per_token=medians, counters=counters,
        note="toy 配布の層時間。実寸法の routed の重なりは実配布の GPU 実行で測る（CPU の値は重なりの効果ではない）")


def stage_pinned_bw(device: str) -> None:
    """pinned の host→device 帯域（実寸法の 1 expert と、まとめた転送の 2 通り）。CUDA でだけ意味を持つ。

    1 expert（2,764,812 B）を 48 件ずつ、同じ staging で繰り返して、中央値の GB/s を出す。
    pinned かどうかを出力に残す（pinned でなければ帯域の検査にならない）。
    """
    from vtrino_engine.backends.cuda.staging import open_stage

    expert_bytes = 2_764_812  # 1 expert の NVFP4 bytes（部品0 の式と一致。test_b3 の検査と同じ値）
    stage = open_stage(torch.device(device), slots=48, payload_bytes=expert_bytes)
    payload = bytes(expert_bytes)
    rates: list[float] = []
    for _ in range(8):
        sync(device)
        t0 = time.perf_counter()
        for i in range(48):
            stage.ring.submit(i, payload)
        stage.ring.drain()
        sync(device)
        rates.append(48 * expert_bytes / (time.perf_counter() - t0) / 1e9)
    out("pinned_bw", device=device, pinned=stage.pinned, gb_per_s_median=sorted(rates)[len(rates) // 2], samples=len(rates),
        note="実 GPU の値。CPU の代用は pinned ではないので帯域の検査にならない（pinned=false なら値を採らない）")


def stage_w4a16(device: str) -> None:
    """実寸法（hidden 2560・intermediate 640・NVFP4）の合成 expert 10 個で、routed の時間を token 数 1/4/16/64/256 で測る。

    計算は device 経路と同じ参照の式（`packed_linear`: NVFP4 を BF16 に復元して token ごとの積和）を device 上で行う。
    これは今の実装の速さであり、専用 kernel の速さではない。CPU の代用では時間は意味を持たない（GPU でだけ数値として使う）。
    """
    import numpy as np

    from vtrino_engine.backends.base import Route
    from vtrino_engine.backends.reference.ops import ReferenceBackend
    from vtrino_engine.backends.reference.synthetic import _routed

    dev = torch.device(device)
    rng = np.random.default_rng(20261117)
    hidden, inter = 2560, 640
    experts: dict[int, dict[str, torch.Tensor]] = {}
    for e in range(10):
        item: dict[str, torch.Tensor] = {}
        for proj, shape in (("gate", (inter, hidden)), ("up", (inter, hidden)), ("down", (hidden, inter))):
            data, block, global_ = _routed(rng, *shape)
            item[proj], item[proj + ".scale"], item[proj + ".global"] = data.to(dev), block.to(dev), global_.to(dev)
        experts[e] = item
    expert_bytes = sum(int(t.numel() * t.element_size()) for t in experts[0].values())
    backend = ReferenceBackend(dev)
    timings: dict[int, float] = {}
    for tokens in (1, 4, 16, 64, 256):
        x = torch.randn(tokens, hidden, device=dev).to(torch.bfloat16)
        ids = torch.stack([torch.randperm(10, device=dev) for _ in range(tokens)]).to(torch.int64)
        rw = torch.full((tokens, 10), 0.1, dtype=torch.float32, device=dev)
        sync(device)
        t0 = time.perf_counter()
        backend.routed_moe(x, Route(ids, rw), experts, {e: e for e in range(10)})
        sync(device)
        timings[tokens] = time.perf_counter() - t0
    out("w4a16", device=device, seconds=timings, expert_bytes=expert_bytes, experts=10,
        note="参照の式（NVFP4 復元＋token ごとの積和）の device 実時間。専用 W4A16 kernel の値ではない")


def stage_wait(device: str) -> None:
    """cache 外の読込み（pinned→device の copy）の待ち時間を expert 1 個ずつ測る。pinned の確保は起動時 1 回。"""
    from vtrino_engine.backends.cuda.staging import open_stage

    expert_bytes = 2_764_808  # 1 expert（NVFP4 の 9 tensor）の実 byte 数（design §2.2）
    stage = open_stage(torch.device(device), slots=48, payload_bytes=expert_bytes)
    payload = bytes(expert_bytes)
    times: list[float] = []
    for i in range(16):
        sync(device)
        t0 = time.perf_counter()
        event = stage.ring.submit(i % 48, payload)
        stage.lane.wait(event)
        times.append(time.perf_counter() - t0)
    out("wait", device=device, expert_bytes=expert_bytes, median_seconds=sorted(times)[len(times) // 2], samples=len(times),
        pinned=stage.pinned)


def stage_toks(device: str) -> None:
    """toy 配布で decode の tok/s を sync と overlap で比べる（実モデルの tok/s ではない）。"""
    from vtrino_engine.backends.base import Sampling
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
    from vtrino_engine.backends.torch_device.hybrid import HybridPolicy
    from vtrino_engine.engine import Engine, EngineConfig

    greedy = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)
    root, sha = _toy_root()
    rates: dict[str, float] = {}
    for mode in ("sync", "overlap"):
        backend = TorchDeviceBackend(device, policy=HybridPolicy(device_min_tokens=1), **_toy_backend_kwargs())
        eng = Engine.from_distribution(root, manifest_sha256=sha, config=EngineConfig(dynamic_overlap=mode, speculative=None), backend=backend)
        t0 = time.perf_counter()
        r = eng.generate([{"role": "user", "content": "hi"}], sampling=greedy, max_tokens=8, stop=(), request_id=f"toks-{mode}")
        rates[mode] = len(r.generated) / (time.perf_counter() - t0)
    out("toks", device=device, tok_per_s=rates, note="toy 配布の値。実モデルの tok/s は実配布の GPU 実行で測る")


def stage_vram(device: str) -> None:
    """VRAM の空きと総量、本 backend の staging の実 byte（計上と照合する元）。"""
    free, total = torch.cuda.mem_get_info(torch.device(device).index or 0) if device.startswith("cuda") else (0, 0)
    out("vram", device=device, free_bytes=int(free), total_bytes=int(total))


def stage_slot_compare(device: str) -> None:
    """device slot 版（slot）と host bytes 版（host）の層時間・tok/s を比べる（用意のみ。GPU で実行する）。

    - 層時間: routed 計算 1 回（prefill 相当 16 token・device 経路）の中央値。slot 版は device slot を直接読み、
      host 版は host の bytes を staging し直す。どちらの計数（device_slot_reads・host_staged_reads）も出す。
    - tok/s: toy 配布の decode（生成 8 token）の中央値。実モデルの値ではない。
    出力の bit 一致は overlap・parity の段と CPU の test で確かめ、ここでは時間と計数だけを見る。
    """
    from vtrino_engine.backends.base import Route, Sampling
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
    from vtrino_engine.backends.torch_device.hybrid import HybridPolicy
    from vtrino_engine.engine import Engine, EngineConfig
    from vtrino_engine.routed.dynamic import DynamicLayer

    greedy = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)
    root, sha = _toy_root(budget=480)
    layer_s: dict[str, float] = {}
    toks: dict[str, float] = {}
    counts: dict[str, dict[str, Any]] = {}
    for label, slots in (("slot", True), ("host", False)):
        backend = TorchDeviceBackend(device, policy=HybridPolicy(device_min_tokens=1), **_toy_backend_kwargs(), device_slots=slots)
        eng = Engine.from_distribution(root, manifest_sha256=sha, config=EngineConfig(dynamic_overlap="sync", p2t_budget_slots=480,
                                                                                     speculative=None),
                                       backend=backend)
        gen = torch.Generator(device="cpu").manual_seed(3)
        from vtrino_engine.engine import toy_geometry
        x = (torch.randn((16, toy_geometry().hidden), generator=gen) * 0.5).to(torch.bfloat16).to(device)
        samples: list[float] = []
        for _ in range(7):
            eng.dynamic.begin_token(16)
            logits = torch.randn((16, 512), generator=gen).to(device)
            route = eng.dynamic.route_layer(0, logits, "prefill")
            eng.dynamic.await_loads()
            sync(device)
            t0 = time.perf_counter()
            backend.routed_moe(x, Route(route.ids, route.weights), DynamicLayer(eng.residency, 0), {e: e for e in range(512)})
            sync(device)
            samples.append(time.perf_counter() - t0)
        layer_s[label] = sorted(samples)[len(samples) // 2]
        rates: list[float] = []
        for rep in range(5):
            t0 = time.perf_counter()
            r = eng.generate([{"role": "user", "content": "hi"}], sampling=greedy, max_tokens=8, stop=(), request_id=f"cmp-{label}-{rep}")
            sync(device)
            rates.append(len(r.generated) / (time.perf_counter() - t0))
            assert r.p2t.dynamic is not None
            counts[label] = {k: r.p2t.dynamic[k] for k in ("device_slot_reads", "host_staged_reads", "cpu_host_reads")}
        toks[label] = sorted(rates)[len(rates) // 2]
    out("slot_compare", device=device, routed_seconds_median=layer_s, tok_per_s_median=toks, counters=counts,
        note="toy 配布の値。実寸法（10 expert・2,764,812 B）の層時間と実モデルの tok/s は実配布の GPU 実行で測る。CPU の値は効果ではない")


def stage_dense_parity(device: str) -> None:
    """実寸法の dense（10240×2560 など）で、W8A16 kernel と参照の差と、参照の FP32 加算順だけを変えた床を出す（E-H2）。

    合成 FP8 重み（block128・2 冪 scale）と乱数 BF16 入力。参照は dense_matrix＋matmul_rows（正本）。
    床は cuBLAS の GEMM（加算順だけ違う FP32）を BF16 へ丸めた値との差。許容は床を基準に別途決める（報告に書く）。
    """
    from vtrino_engine.backends.reference.ops import BF, block_dequant, dense_matrix, e4m3_encode, matmul_rows
    from vtrino_engine.backends.torch_device.fp8_linear import check_fp8_exact_bf16, linear_cuda

    dev = torch.device(device)
    gen = torch.Generator(device="cpu").manual_seed(20261118)
    shapes = {"gdn_in_qkv": (2 * 16 * 128 + 48 * 128, 2560), "gdn_out": (2560, 48 * 128), "qsa_q": (2 * 24 * 256, 2560),
              "qsa_kv": (2 * 256, 2560), "shared_gate": (640, 2560), "shared_down": (2560, 640),
              "hc_down": (320, 10240), "lm_head": (248320, 2560)}
    rows: dict[str, dict[str, Any]] = {}
    for name, (o, i) in shapes.items():
        codes = e4m3_encode(torch.randn((o, i), generator=gen) * 0.5).to(dev)
        exps = torch.randint(-6, -1, (-(-o // 128), -(-i // 128)), generator=gen).float()
        scale = torch.pow(2.0, exps).to(BF).to(dev)
        fw = check_fp8_exact_bf16(codes, scale, name)
        if name == "lm_head":
            # 参照（dense_matrix の全体展開）は 8GB に収まらないため、出力行をチャンクで参照と比べる（同じ式・同じ FP32 加算）。
            rows_per = 16384
            for m in (1, 8):
                x = (torch.randn((m, i), generator=gen) * 0.3).to(BF).to(dev)
                ker = linear_cuda(x, fw)
                ref_parts, floor_parts = [], []
                for r0 in range(0, o, rows_per):
                    r1 = min(o, r0 + rows_per)
                    wchunk = block_dequant(codes[r0:r1], scale[r0 // 128:-(-r1 // 128)])
                    ref_parts.append(matmul_rows(x.float(), wchunk).to(BF))
                    floor_parts.append((x.float() @ wchunk.T).to(BF))
                    del wchunk
                ref = torch.cat(ref_parts, dim=1)
                floor = torch.cat(floor_parts, dim=1)
                sync(device)
                rows[f"{name}:M{m}"] = {
                    "kernel_rel_l2": _rel(ker, ref), "kernel_max_abs": float((ker.float() - ref.float()).abs().max()),
                    "floor_rel_l2": _rel(floor, ref), "bit_equal_frac": float((ker == ref).float().mean()), "chunked_reference": True,
                }
                del ref, floor, ref_parts, floor_parts
                torch.cuda.empty_cache()
            continue
        weights = {name: codes, name + ".scale": scale}
        wf = dense_matrix(weights, name, dev)
        for m in (1, 8, 64):
            x = (torch.randn((m, i), generator=gen) * 0.3).to(BF).to(dev)
            ref = matmul_rows(x.float(), wf).to(BF)  # 参照（正本の加算順）
            floor = (x.float() @ wf.T).to(BF)  # 床: 加算順だけ違う GEMM
            ker = linear_cuda(x, fw)
            sync(device)
            rows[f"{name}:M{m}"] = {
                "kernel_rel_l2": _rel(ker, ref), "kernel_max_abs": float((ker.float() - ref.float()).abs().max()),
                "floor_rel_l2": _rel(floor, ref), "bit_equal_frac": float((ker == ref).float().mean()),
            }
        del wf
        torch.cuda.empty_cache()
    out("dense_parity", device=device, rows=rows,
        note="合成 FP8 重み・乱数入力（実重みなし）。kernel は参照と bit 一致しない（加算順の違い）。許容は floor を基準に報告で決める")


def _rel(a: Tensor, b: Tensor) -> float:
    """相対 L2（FP32 で計算）。"""
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))


def stage_dense_speed(device: str) -> None:
    """実寸法の dense 1 層と decode 1 token 相当の dense の時間（中央値）と GB/s、現行（参照）との比較（E-H2）。

    現行は ReferenceBackend.linear（毎回の dense_matrix 展開・BF16 厳密性の検査を含む）。kernel は linear_cuda。
    kernel の読込み時検査（check_fp8_exact_bf16）は計時の外で 1 回だけ行う。GB/s は FP8 の codes の bytes ÷ 時間。
    メモリ: 参照は 1 項目ずつ FP32 に展開する（lm_head は単体で FP32 約 2.5 GB。8GB の GPU で同時に持たない）。
    """
    from vtrino_engine.backends.reference.ops import BF, ReferenceBackend, e4m3_encode
    from vtrino_engine.backends.torch_device.fp8_linear import check_fp8_exact_bf16, linear_cuda

    dev = torch.device(device)
    gen = torch.Generator(device="cpu").manual_seed(20261118)
    layers = {"gdn_layer_dense": [(2 * 16 * 128 + 48 * 128, 2560), (2560, 48 * 128)],
              "qsa_layer_dense": [(2 * 24 * 256, 2560), (2 * 256, 2560), (2 * 256, 2560), (2560, 24 * 256)],
              "lm_head": [(248320, 2560)]}
    ref_b = ReferenceBackend(dev)
    result: dict[str, dict[str, Any]] = {}
    for label, shapes in layers.items():
        items: list[tuple[str, Tensor, Tensor, int]] = []
        for k, (o, i) in enumerate(shapes):
            codes = e4m3_encode(torch.randn((o, i), generator=gen) * 0.5).to(dev)
            exps = torch.randint(-6, -1, (-(-o // 128), -(-i // 128)), generator=gen).float()
            scale = torch.pow(2.0, exps).to(BF).to(dev)
            items.append((f"{label}.{k}", codes, scale, i))
        xs = {i: (torch.randn((1, i), generator=gen) * 0.3).to(BF).to(dev) for _, _, _, i in items}
        prepared = {nm: check_fp8_exact_bf16(c, s, nm) for nm, c, s, _ in items}  # 読込み時の検査（計時の外）
        nbytes = sum(int(c.numel()) for _, c, _, _ in items)
        for tag in ("kernel", "reference"):
            if tag == "reference" and label == "lm_head":
                # 参照は FP32 全体を作るため、8GB の GPU では lm_head 単体（約 2.4 GiB）が収まらない。
                result.setdefault(label, {})[tag] = {"status": "skipped", "reason": "reference の FP32 全体展開が 8GB に収まらない（OOM）"}
                continue
            times: list[float] = []
            for _ in range(5):
                sync(device)
                t0 = time.perf_counter()
                for nm, codes, scale, i in items:
                    if tag == "kernel":
                        linear_cuda(xs[i], prepared[nm])
                    else:
                        ref_b.linear(xs[i], {nm: codes, nm + ".scale": scale}, nm)
                sync(device)
                times.append(time.perf_counter() - t0)
            med = sorted(times)[len(times) // 2]
            result.setdefault(label, {})[tag] = {"seconds_median": med, "gb_per_s_codes": nbytes / med / 1e9, "fp8_bytes": nbytes}
            torch.cuda.empty_cache()
    out("dense_speed", device=device, result=result,
        note="実寸法の合成重み（M=1 の decode）。kernel は検査済み重みの linear_cuda（検査は計時の外）。reference は現行の dense_matrix 経路")




def stage_sync_count(device: str) -> None:
    """decode 1 token の host 同期の数。`torch.cuda.set_sync_debug_mode("error")` を掛けて、同期を起こした箇所を数える（E-H2）。

    error モードは最初の同期で止まるため、1 回の forward で止まった箇所（先頭の同期）を取り、残りは
    同期箇所を 1 つずつ外して再計測する（報告の表）。CPU では同期の概念がないため実行しない（BLOCK）。
    """
    if not device.startswith("cuda"):
        out("sync_count", device=device, status="skipped", reason="CUDA でのみ意味を持つ（CPU に同期は無い）")
        return
    from vtrino_engine.backends.base import Sampling
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
    from vtrino_engine.backends.torch_device.hybrid import HybridPolicy
    from vtrino_engine.engine import Engine, EngineConfig

    greedy = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)
    root, sha = _toy_root()
    backend = TorchDeviceBackend(device, policy=HybridPolicy(device_min_tokens=1), **_toy_backend_kwargs())
    eng = Engine.from_distribution(root, manifest_sha256=sha, config=EngineConfig(speculative=None), backend=backend)
    msgs = [{"role": "user", "content": "hi"}]
    eng.generate(msgs, sampling=greedy, max_tokens=2, stop=(), request_id="sync-warm")  # 初回（確保）を外す
    sync(device)
    where = ""
    torch.cuda.set_sync_debug_mode("error")
    try:
        eng.generate(msgs, sampling=greedy, max_tokens=1, stop=(), request_id="sync-count")
        status = "no_sync_error"
    except RuntimeError as exc:
        status = "sync_found"
        frames = [f for f in traceback.extract_tb(exc.__traceback__) if "vtrino_engine" in f.filename]
        where = f"{frames[-1].filename.split('vtrino_engine/')[-1]}:{frames[-1].lineno}" if frames else str(exc)[:120]
    finally:
        torch.cuda.set_sync_debug_mode("default")
    out("sync_count", device=device, status=status, first_sync_site=where,
        note="error モードは最初の同期で止まる。全箇所は報告の表（同期を外すごとに再計測）で追う")
    _sync_warn_total(device, eng, msgs, greedy)


def _sync_warn_total(device: str, eng: Any, msgs: list[dict[str, str]], greedy: Any) -> None:
    """warn モードで decode 1 token の同期の警告の総数を数える（同期の前後比較の数）。位置は出ない（件数だけ）。"""
    import warnings

    torch.cuda.set_sync_debug_mode("warn")
    try:
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            eng.generate(msgs, sampling=greedy, max_tokens=1, stop=(), request_id="sync-warn-total")
        total = sum(1 for w in seen if "synchroniz" in str(w.message).lower())
    finally:
        torch.cuda.set_sync_debug_mode("default")
    out("sync_count_total", device=device, warn_sync_events_per_decode_token=total,
        note="warn モードの件数（同期の総数の目安。検出できない同期がある旨は torch の警告文どおり）")


def _decode_time_once(eng: Any, msgs: list[dict[str, str]], greedy: Any, device: str, rid: str, *, max_tokens: int) -> float:
    """generate（max_tokens 個）の時間（秒）。GPU は計測の前後で同期する。"""
    sync(device)
    t0 = time.perf_counter()
    eng.generate(msgs, sampling=greedy, max_tokens=max_tokens, stop=(), request_id=rid)
    sync(device)
    return time.perf_counter() - t0


def stage_decode_time(device: str) -> None:
    """decode 1 token の実時間（中央値）と、その内訳（Engine の作成・初回・generate）。toy 配布の値（実寸法の decode は別段）。

    1 token の値は「2 token 生成の時間」と「1 token 生成の時間」の差で取る（prefill を外す）。
    Engine の作成は計測の外に出し、内訳を別に出す（作成・初回が支配的だと decode の値が読めないため）。
    """
    from vtrino_engine.backends.base import Sampling
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
    from vtrino_engine.backends.torch_device.hybrid import HybridPolicy
    from vtrino_engine.engine import Engine, EngineConfig

    greedy = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)
    root, sha = _toy_root()
    msgs = [{"role": "user", "content": "hi"}]
    # 1 会話 1 Engine（同じ会話の再利用は P2T の prompt を空にする）。token 数 1 と 8 の生成時間の差を、
    # 追加の 7 token 分の decode の時間とする（初回の確保・JIT は両方に入り、差からは消える）。
    samples: dict[int, list[float]] = {1: [], 8: []}
    created: list[float] = []
    for n in (1, 8):
        backend = TorchDeviceBackend(device, policy=HybridPolicy(device_min_tokens=1), **_toy_backend_kwargs())
        t0 = time.perf_counter()
        eng = Engine.from_distribution(root, manifest_sha256=sha, config=EngineConfig(speculative=None), backend=backend)
        created.append(time.perf_counter() - t0)
        samples[n].append(_decode_time_once(eng, msgs, greedy, device, f"dt-{n}", max_tokens=n))
    out(
        "decode_time", device=device, toy=True, engine_create_seconds=created[0],
        generate_1tok_seconds=samples[1][0], generate_8tok_seconds=samples[8][0],
        decode_per_token_upper_bound=(samples[8][0] - samples[1][0]) / 7,
        note="toy 配布（寸法は縮小）。1 会話 1 Engine の 1 回ずつ。(8 tok − 1 tok)/7 は初回の確保を含まない上の目安（1 回だけ・ばらつき未評価）",
    )


def stage_decode_profile(device: str) -> None:
    """decode 1 token の定常（2 token 目以降）を torch.profiler で取り、時間の上位を出す（E-H2c）。

    計測対象は `generate` 内の decode 1 回（`executor.forward((token,), phase="decode")`）だけ。
    prefill と初回の確保・expert 読込みは含めない。実装は `executor.forward` を計測用に包むだけで、
    値・呼出し順は変えない（包んだ後も元の関数の戻り値を返す）。
    toy の expert は毎 token 読まれる寸法のため、読込みの時間は op 名で別に数える（`load` を含む op）。
    計測は CPU と CUDA の両方、record_shapes なし。出力は上位 25 op（時間降順）と decode の wall。
    """
    from torch.profiler import ProfilerActivity, profile

    from vtrino_engine.backends.base import Sampling
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
    from vtrino_engine.backends.torch_device.hybrid import HybridPolicy
    from vtrino_engine.engine import Engine, EngineConfig
    from vtrino_engine.model import executor as executor_mod

    greedy = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)
    root, sha = _toy_root()
    msgs = [{"role": "user", "content": "hi"}]
    backend = TorchDeviceBackend(device, policy=HybridPolicy(device_min_tokens=1), **_toy_backend_kwargs())
    eng = Engine.from_distribution(root, manifest_sha256=sha, config=EngineConfig(speculative=None), backend=backend)
    # 定常化: 4 token まで流して、初回の確保・expert 読込みを計測の外に出す。
    eng.generate(msgs, sampling=greedy, max_tokens=4, stop=(), request_id="dp-warm")
    # decode 1 回だけを囲む（decode の呼出しは 1 token の forward）。
    real_forward = executor_mod.Executor.forward
    spans: list[float] = []
    profs: list[Any] = []
    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device.startswith("cuda") else [])

    def timed_forward(self: Any, tokens: tuple[int, ...], *, phase: Any, last_only: bool = False) -> Any:
        """decode 1 token の forward だけを profile で囲む（値は変えない。他の呼出しは素通し）。"""
        if phase == "decode" and len(tokens) == 1 and len(spans) < 2:
            sync(device)
            t0 = time.perf_counter()
            with profile(activities=activities, record_shapes=False) as prof:
                res = real_forward(self, tokens, phase=phase, last_only=last_only)
                sync(device)
            spans.append(time.perf_counter() - t0)
            profs.append(prof)
            return res
        return real_forward(self, tokens, phase=phase, last_only=last_only)

    executor_mod.Executor.forward = timed_forward  # type: ignore[method-assign]
    try:
        eng.generate(msgs, sampling=greedy, max_tokens=3, stop=(), request_id="dp-run")
    finally:
        executor_mod.Executor.forward = real_forward  # type: ignore[method-assign]
    if not profs:
        raise RuntimeError("BLOCK decode forward was not observed (profile did not run)")
    prof = profs[-1]  # 定常（warm の後の 2 回目以降）の 1 token を出す
    on_cuda = device.startswith("cuda")
    # torch 2.13 の FunctionEventAvg は合計の属性として self_cpu_time_total・self_device_time_total を持つ（cuda_time_total は無い）。
    key = "self_device_time_total" if on_cuda else "self_cpu_time_total"
    top = sorted(prof.key_averages(), key=lambda r: float(getattr(r, key)), reverse=True)[:25]
    table = [{"name": r.key, "count": int(r.count), "self_cpu_ms": round(r.self_cpu_time_total / 1000.0, 3),
              "self_device_ms": round(float(getattr(r, "self_device_time_total", 0.0)) / 1000.0, 3)} for r in top]
    total_cpu = sum(float(r.self_cpu_time_total) for r in prof.key_averages()) / 1000.0
    total_dev = sum(float(getattr(r, "self_device_time_total", 0.0)) for r in prof.key_averages()) / 1000.0
    out("decode_profile", device=device, toy=True, decode_forward_seconds=spans, sort_key=key,
        profiled_self_cpu_ms=round(total_cpu, 3), profiled_self_device_ms=round(total_dev, 3), top=table)


def stage_decode_layers(device: str) -> None:
    """decode 1 token の時間を、層の演算（GDN・QSA・HC・routed・dynamic route・observe・有限検査）の名前ごとに集計する（E-H2c）。

    executor と backend の呼出しを計測用に包むだけで、値・呼出し順は変えない（包みは戻り値をそのまま返す）。
    各呼出しの wall を `time.perf_counter`（CUDA は前後で同期）で足し、名前ごとの合計と回数を出す。
    同期の回数は `torch.cuda.set_sync_debug_mode` で数える（warn の件数は別段 sync_count が測る）。
    """
    from vtrino_engine.backends.base import Sampling
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
    from vtrino_engine.backends.torch_device.hybrid import HybridPolicy
    from vtrino_engine.engine import Engine, EngineConfig
    from vtrino_engine.model import executor as executor_mod

    greedy = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)
    root, sha = _toy_root()
    msgs = [{"role": "user", "content": "hi"}]
    backend = TorchDeviceBackend(device, policy=HybridPolicy(device_min_tokens=1), **_toy_backend_kwargs())
    eng = Engine.from_distribution(root, manifest_sha256=sha, config=EngineConfig(speculative=None), backend=backend)
    eng.generate(msgs, sampling=greedy, max_tokens=4, stop=(), request_id="dl-warm")  # 初回の確保・expert 読込みを外す

    acc: dict[str, list[float]] = {}
    armed = [False]

    def wrap(obj: Any, attr: str, label: str) -> None:
        """obj.attr を計測で包む（armed の時だけ時間を足す。戻り値は変えない）。"""
        real = getattr(obj, attr)

        def timed(*args: Any, **kwargs: Any) -> Any:
            if not armed[0]:
                return real(*args, **kwargs)
            sync(device)
            t0 = time.perf_counter()
            res = real(*args, **kwargs)
            sync(device)
            acc.setdefault(label, []).append(time.perf_counter() - t0)
            return res

        setattr(obj, attr, timed)

    b = eng.backend
    for attr, label in (("gdn", "gdn"), ("qsa_project", "qsa_project"), ("qsa_index", "qsa_index"),
                        ("qsa_attention", "qsa_attention"), ("kv_append", "kv_append"), ("hc_mix", "hc_mix"),
                        ("hc_combine", "hc_combine"), ("routed_moe", "routed_moe"), ("shared_expert", "shared_expert"),
                        ("observe_mass", "observe"), ("ple", "ple"), ("linear", "linear"), ("route", "route")):
        wrap(b, attr, label)
    # generate のたびに Executor が作られるため、作成を包んで dynamic の計測を付ける。
    real_init = executor_mod.Executor.__init__

    def init_wrapped(self: Any, *args: Any, **kwargs: Any) -> None:
        """Executor の作成後に、dynamic cache の演算の時間を取る包みを付ける（値は変えない）。"""
        real_init(self, *args, **kwargs)
        dyn = getattr(self, "dynamic", None)
        if dyn is not None and hasattr(dyn, "route_layer"):
            wrap(dyn, "route_layer", "dynamic_route")
        if dyn is not None and hasattr(dyn, "await_loads"):
            wrap(dyn, "await_loads", "dynamic_await_loads")

    executor_mod.Executor.__init__ = init_wrapped  # type: ignore[method-assign]
    real_flush = executor_mod.Executor._flush_observe

    def timed_flush(self: Any) -> Any:
        """forward の終わりの観測の取り出し（層順の一括）の時間。"""
        if not armed[0]:
            return real_flush(self)
        sync(device)
        t0 = time.perf_counter()
        res = real_flush(self)
        sync(device)
        acc.setdefault("observe_flush", []).append(time.perf_counter() - t0)
        return res

    executor_mod.Executor._flush_observe = timed_flush  # type: ignore[method-assign]
    real_forward = executor_mod.Executor.forward
    decode_walls: list[float] = []

    def timed_forward(self: Any, tokens: tuple[int, ...], *, phase: Any, last_only: bool = False) -> Any:
        """decode 1 token の forward の wall を取る（定常の 2 回目以降だけ armed にする）。"""
        if phase == "decode" and len(tokens) == 1 and len(decode_walls) < 2:
            armed[0] = len(decode_walls) == 1
            sync(device)
            t0 = time.perf_counter()
            res = real_forward(self, tokens, phase=phase, last_only=last_only)
            sync(device)
            decode_walls.append(time.perf_counter() - t0)
            armed[0] = False
            return res
        return real_forward(self, tokens, phase=phase, last_only=last_only)

    executor_mod.Executor.forward = timed_forward  # type: ignore[method-assign]
    try:
        eng.generate(msgs, sampling=greedy, max_tokens=3, stop=(), request_id="dl-run")
    finally:
        executor_mod.Executor.forward = real_forward  # type: ignore[method-assign]
        executor_mod.Executor._flush_observe = real_flush  # type: ignore[method-assign]
        executor_mod.Executor.__init__ = real_init  # type: ignore[method-assign]
    if len(decode_walls) < 2:
        raise RuntimeError("BLOCK decode forward was not observed twice")
    table = {k: {"calls": len(v), "total_ms": round(sum(v) * 1000.0, 3)} for k, v in acc.items()}
    out("decode_layers", device=device, toy=True, decode_forward_seconds=decode_walls, by_label=table,
        note="定常の 2 回目の decode のみ（1 回目は warm 後の初回。包みの計測は各呼出しを前後で同期するため、wall は包まない時より大きい）")


def stage_finite_cost(device: str) -> None:
    """device 上の有限検査 1 回（`bool(isfinite().all())`）の時間を、decode の典型の大きさで測る（E-H2c）。

    decode 1 token に通る有限検査の回数（CPU の計数の概数）と掛けて、有限検査だけの時間の上限を出す。
    同期（host への読出し）の 1 回ごとの待ちを含む。値は計算しない（検査の時間だけ）。
    """
    from vtrino_engine.backends.reference.state import check_tensor

    dev = torch.device(device)
    shapes = {"hidden_row": (1, 2560), "stream_row": (1, 4 * 2560), "logits_row": (1, 512), "proj": (1, 10240)}
    res: dict[str, dict[str, float]] = {}
    for label, shape in shapes.items():
        x = torch.randn(shape, dtype=torch.bfloat16, device=dev)
        for _ in range(20):
            check_tensor(x, "warm", dev)
        sync(device)
        reps = 200
        t0 = time.perf_counter()
        for _ in range(reps):
            check_tensor(x, "probe", dev)
        sync(device)
        res[label] = {"per_call_us": round((time.perf_counter() - t0) / reps * 1e6, 2)}
    out("finite_cost", device=device, per_shape=res,
        note="check_tensor（有限検査込み）1 回の時間。同期（bool の読出し）を含む。CPU 混雑下の値（参考）")


def stage_finite_share(device: str) -> None:
    """decode 1 token の時間のうち、有限検査（check_tensor の isfinite）の時間の割合を測る（E-H2c の律速の切り分け）。

    `check_tensor` を計測用に「有限検査を飛ばす版」へ一時的に差し替えて、同じ decode の時間を比べる。
    差し替えは計測中だけで、値は変わる（検査を飛ばす）。割合の目安として使い、正本の意味は変えない。
    """
    from vtrino_engine.backends.base import Sampling
    from vtrino_engine.backends.reference import ops as ops_mod
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
    from vtrino_engine.backends.torch_device.hybrid import HybridPolicy
    from vtrino_engine.engine import Engine, EngineConfig

    greedy = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)
    root, sha = _toy_root()
    msgs = [{"role": "user", "content": "hi"}]

    def decode_wall(skip_finite: bool) -> float:
        """1 会話 1 Engine で generate(max_tokens=2) の wall を取る（decode は 1 回を含む）。skip_finite で有限検査を飛ばす。

        同じ会話の再利用は prompt を空にして BLOCK するため、会話ごとに Engine を作る。初回の確保も両条件に同じだけ入る。
        """
        backend = TorchDeviceBackend(device, policy=HybridPolicy(device_min_tokens=1), **_toy_backend_kwargs())
        eng = Engine.from_distribution(root, manifest_sha256=sha, config=EngineConfig(speculative=None), backend=backend)
        real_ops = ops_mod.check_tensor
        real_finite = backend._finite  # type: ignore[attr-defined]

        def no_finite(value: Any, name: str, dev: Any = None) -> Any:
            """有限検査だけ飛ばす（型・device の検査は残す）。"""
            if not isinstance(value, torch.Tensor) or value.device != (torch.device("cpu") if dev is None else dev):
                raise TypeError(f"{name}: tensor handle is required")
            return value

        if skip_finite:
            ops_mod.check_tensor = no_finite  # type: ignore[assignment]
            backend._finite = lambda x, name: no_finite(x, name, backend.device)  # type: ignore[method-assign,attr-defined]
        try:
            sync(device)
            t0 = time.perf_counter()
            eng.generate(msgs, sampling=greedy, max_tokens=2, stop=(), request_id="fs-run")
            sync(device)
            return time.perf_counter() - t0
        finally:
            ops_mod.check_tensor = real_ops  # type: ignore[assignment]
            backend._finite = real_finite  # type: ignore[attr-defined]

    base = [decode_wall(skip_finite=False) for _ in range(2)]
    skipped = [decode_wall(skip_finite=True) for _ in range(2)]
    out("finite_share", device=device, toy=True, with_finite_s=base, without_finite_s=skipped,
        note="1 会話 1 Engine の generate(max_tokens=2) の wall（prefill と decode 1 回を含む）。有限検査を飛ばした版は値が変わるため、時間の割合の目安のみ")


def stage_layer_parity(device: str) -> None:
    """層ごとの parity（E-H2b）。参照の実 run の層入力を device の同じ式へ 1 層ずつ流し、判定を出す。

    判定は 2δ の基準: 上位 10 の入れ替わりは、10 位と 11 位の余裕が各 logit の揺れの 2 倍以下の行で起きうる。
    行ごとに「top10 が変わった行は余裕 ≤ 2×max|Δlogit| か」を数え、説明できない変化（式の差の疑い）を出す。
    参照の実 run と device の実 run の対応は、forward の順と層順で取る（前層の差は持ち込むが、局所も併記する）。
    """
    from vtrino_engine import engine as engine_mod
    from vtrino_engine.backends.base import Route, Sampling
    from vtrino_engine.backends.reference.ops import ReferenceBackend
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
    from vtrino_engine.backends.torch_device.hybrid import HybridPolicy
    from vtrino_engine.engine import Engine, EngineConfig

    greedy = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)
    root, sha = _toy_root()
    ref = Engine.from_distribution(root, manifest_sha256=sha, config=EngineConfig(speculative=None))
    dev = Engine.from_distribution(root, manifest_sha256=sha, config=EngineConfig(speculative=None),
                                   backend=TorchDeviceBackend(device, policy=HybridPolicy(device_min_tokens=1), **_toy_backend_kwargs()))
    msgs = [{"role": "user", "content": "hi"}]
    rec_r: list[tuple[int, Any]] = []
    rec_d: list[tuple[int, Any]] = []
    rec_x: list[tuple[int, Any, Any, dict[int, dict[str, Any]]]] = []  # 参照の routed 入力・route・使った expert の bytes
    rec_out: list[Any] = []  # 参照の routed の出力（局所 routed の比較元）
    orig_observe = engine_mod._Observed.observe
    orig_routed = ref.backend.routed_moe

    def routed_rec(x: Any, route: Any, experts: Any, expert_map: Any) -> Any:
        """参照の routed の入力・route・使う expert・出力を記録する（値は変えない）。expert は呼出し時に取る（動的 cache は後から引けない）。"""
        out_ref = orig_routed(x, route, experts, expert_map)
        xv, rv = cast(Any, x), cast(Any, route)
        used_ids = sorted({int(v) for v in rv.ids.reshape(-1).tolist()})
        used = {e: {k: cast(Any, t).detach().clone() for k, t in experts[e].items()} for e in used_ids}
        rec_x.append((int(experts.layer), xv.detach().clone(), Route(rv.ids.detach().clone(), rv.weights.detach().clone()), used))
        rec_out.append(cast(Any, out_ref).detach().float().cpu())
        return out_ref

    def make(store: list[tuple[int, Any]]) -> Any:
        def wrapped(self_: Any, layer: int, logits: Any) -> None:
            """mask 前の logits を読取りのみで記録してから、元の observe を必ず呼ぶ。"""
            store.append((layer, logits.detach().float().cpu()))
            orig_observe(self_, layer, logits)
        return wrapped

    try:
        ref.backend.routed_moe = routed_rec  # type: ignore[method-assign]
        engine_mod._Observed.observe = make(rec_r)  # type: ignore[method-assign]
        ref.generate(msgs, sampling=greedy, max_tokens=3, stop=(), request_id="lp-ref")
        ref.backend.routed_moe = orig_routed  # type: ignore[method-assign]
        engine_mod._Observed.observe = make(rec_d)  # type: ignore[method-assign]
        dev.generate(msgs, sampling=greedy, max_tokens=3, stop=(), request_id="lp-dev")
    finally:
        ref.backend.routed_moe = orig_routed  # type: ignore[method-assign]
        engine_mod._Observed.observe = orig_observe  # type: ignore[method-assign]

    # 局所: 参照の入力 x・route を device の同じ式へ 1 層ずつ流し、router（gate）と routed を比べる
    db = cast(TorchDeviceBackend, dev.backend)
    local_top_changed = 0
    local_unexplained = 0
    local_routed_max = 0.0
    local_router_max = 0.0
    for idx, ((layer_r, logits_r), (layer_x, x, route, used)) in enumerate(zip(rec_r, rec_x, strict=True)):
        assert layer_r == layer_x
        x_d = x.to(db.device)
        gate = db.linear(x_d, dev.weights, f"layers.{layer_r}.mlp.gate.weight").float().cpu()
        local_router_max = max(local_router_max, float((gate.double() - logits_r.double()).abs().max()))
        cls = _classify_2delta(logits_r, gate)
        local_top_changed += cls["changed"]
        local_unexplained += cls["unexplained"]
        # routed: 参照の route が使った expert の bytes を device へ送り、参照の routed 式（ReferenceBackend）を device で流す
        experts_here = {e: {k: t.to(db.device) for k, t in v.items()} for e, v in used.items()}
        route_d = Route(ids=route.ids.to(db.device), weights=route.weights.to(db.device))
        out_d = ReferenceBackend.routed_moe(cast(ReferenceBackend, db), x_d, route_d, experts_here,
                                            {e: e for e in used}).float().cpu()
        out_r = rec_out[idx]
        local_routed_max = max(local_routed_max, float((out_r.double() - out_d.double()).abs().max()))
    # 実 run: forward・層順で対応させ、top10 の変化を 2δ の基準で分類する
    actual = _classify_2delta(torch.cat([t for _, t in rec_r]), torch.cat([t for _, t in rec_d]))
    out(
        "layer_parity", device=device, layers_observed=len(rec_r),
        local_router_max_abs=local_router_max, local_top10_changed=local_top_changed, local_unexplained=local_unexplained,
        local_routed_max_abs=local_routed_max,
        actual_run=actual,
        rule="2δ: 余裕 ≤ 2×max|Δlogit| の行で top10 が変わりうる（片側の基準は ≤ max|Δlogit|）",
    )


def _classify_2delta(ref: Any, dev: Any) -> dict[str, Any]:
    """行ごとの top10 の変化を 2δ の基準で分類する（説明できる・説明できない）。"""
    a = ref.double().reshape(-1, ref.shape[-1])
    b = dev.double().reshape(-1, dev.shape[-1])
    top11 = torch.topk(a, 11, dim=-1).values
    margin = top11[:, 9] - top11[:, 10]
    delta = (a - b).abs().max(dim=-1).values
    ta = torch.argsort(-a, dim=-1, stable=True)[:, :10].sort(dim=-1).values
    tb = torch.argsort(-b, dim=-1, stable=True)[:, :10].sort(dim=-1).values
    changed = (ta != tb).any(dim=-1)
    unexplained = changed & (margin > 2 * delta)
    return {"rows": int(a.shape[0]), "changed": int(changed.sum()), "unexplained": int(unexplained.sum()),
            "max_abs_delta": float((a - b).abs().max()), "min_margin": float(margin.min())}


def stage_routed_parity(device: str) -> None:
    """実寸法の routed（hidden 2560・intermediate 640・expert 10）の parity と床（E-H4）。

    参照は ReferenceBackend.routed_moe（正本）。床は同じ復元重みで加算順だけ変えた GEMM（x @ W.T）と参照の丸めの位置。
    kernel（融合）と参照の相対 L2・1 格子以内の割合・bit 一致を、M=1・4・8・64 で出す。合成の乱数 NVFP4（実重みなし）。
    """
    from tests.test_torch_device_routed_fused import _expert, _route
    from vtrino_engine.backends.base import Route
    from vtrino_engine.backends.reference.ops import BF, ReferenceBackend
    from vtrino_engine.backends.torch_device.fused_routed_triton import fused_routed_cuda, global_table
    from vtrino_engine.backends.torch_device.routed_fused import layout_sequential, pack_expert_bytes, plan_routed

    dev = torch.device(device)
    h, inter, pool = 2560, 640, 12
    gen = torch.Generator(device="cpu").manual_seed(20261119)
    experts = {e: _expert(gen, h, inter) for e in range(pool)}
    layout = layout_sequential(hidden=h, inter=inter)
    gpu = {e: {k: v.to(dev) for k, v in ex.items()} for e, ex in experts.items()}
    res: dict[str, Any] = {}
    for m in (1, 4, 8, 64):
        x = (torch.randn((m, h), generator=gen) * 0.3).to(BF).to(dev)
        ids, rw = _route(gen, m, pool)
        ids, rw = ids.to(dev), rw.to(dev)
        ref = ReferenceBackend(dev).routed_moe(x, Route(ids, rw), gpu, {e: e for e in gpu})
        plan = plan_routed(ids.cpu().tolist())
        rows = torch.stack([pack_expert_bytes(experts[e], layout) for e in plan.experts]).to(dev)
        globs = global_table([(float(experts[e]["gate.global"]), float(experts[e]["up.global"]),
                               float(experts[e]["down.global"])) for e in plan.experts], dev)
        got = fused_routed_cuda(x, plan, layout, rows, globs, rw)
        fl = _routed_floor(x, ids, rw, gpu, h, dev)
        sync(device)
        res[f"M{m}"] = {"kernel_rel_l2": _rel(got, ref), "floor_rel_l2": _rel(fl, ref),
                        "kernel_within_1ulp": _within_one_ulp(got, ref), "floor_within_1ulp": _within_one_ulp(fl, ref),
                        "kernel_bit_equal": float((got == ref).float().mean()),
                        "kernel_max_abs": float((got.float() - ref.float()).abs().max()),
                        "ref_absmax": float(ref.float().abs().max()), "blocks": plan.blocks}
    out("routed_parity", device=device, rows=res,
        note="合成の乱数 NVFP4（実重みなし）。許容: 相対 L2 <= 1e-3 かつ 1 格子以内 >= 99.9%（H2 と同じ考え方）")


def _ulp_bf16(v: Tensor) -> Tensor:
    """要素ごとの BF16 の 1 格子（仮数 7bit）。"""
    a = v.float().abs().clamp_min(1e-38)
    return torch.pow(2.0, torch.floor(torch.log2(a)) - 7.0)


def _within_one_ulp(got: Tensor, ref: Tensor) -> float:
    """参照の要素ごとの格子で、|got - ref| <= 1 格子 の割合。"""
    d = (got.float() - ref.float()).abs()
    return float((d <= _ulp_bf16(ref)).float().mean())


def _routed_floor(x: Tensor, ids: Tensor, rw: Tensor, gpu: dict[int, dict[str, Tensor]], h: int, dev: torch.device) -> Tensor:
    """床: 同じ復元重みで加算順だけ変えた GEMM（x @ W.T）と、参照の丸めの位置で routed を作る。"""
    from vtrino_engine.backends.reference.ops import BF, nvfp4_decode

    n = x.shape[0]
    acc = torch.zeros(n, h, dtype=torch.float32, device=dev)
    for e in sorted({int(v) for v in ids.reshape(-1).tolist()}):
        mask = ids == e
        rows = torch.nonzero(mask.any(dim=1)).flatten()
        weight = (rw * mask.float()).sum(dim=1)[rows]
        w = gpu[e]
        xr = x[rows].float()
        g = (xr @ nvfp4_decode(w["gate"], w["gate.scale"], w["gate.global"]).float().T).to(BF).float()
        u = (xr @ nvfp4_decode(w["up"], w["up.scale"], w["up.global"]).float().T).to(BF).float()
        mixed = (torch.nn.functional.silu(g).to(BF).float() * u).to(BF).float()
        d = (mixed @ nvfp4_decode(w["down"], w["down.scale"], w["down.global"]).float().T).to(BF).float()
        acc[rows] = acc[rows] + d * weight[:, None]
    return acc.to(BF)


def _current_call(ref_be: Any, x: Tensor, route: Any, gpu: dict[int, dict[str, Tensor]]) -> Any:
    """現行の経路（参照の routed_moe）を呼ぶ関数を作る（ループ変数を閉じ込めない）。"""

    def call() -> None:
        """現行の経路。"""
        ref_be.routed_moe(x, route, gpu, {e: e for e in gpu})

    return call


def _fused_call(x: Tensor, plan: Any, layout: Any, rows: Tensor, globs: Tensor, rw: Tensor, index: Any) -> Any:
    """融合の経路を呼ぶ関数を作る（index は作り済み。ループ変数を閉じ込めない）。"""
    from vtrino_engine.backends.torch_device.fused_routed_triton import fused_routed_cuda

    def call() -> None:
        """融合。"""
        fused_routed_cuda(x, plan, layout, rows, globs, rw, index=index)

    return call


def stage_routed_speed(device: str) -> None:
    """1 層の routed の時間と GB/s。現行（参照の torch 経路）と融合 kernel を同じ条件で交互に測る（E-H4）。

    交互: 現行 → 融合 を 3 セット。各セットは中央値。融合の plan の device index は呼出し前に 1 回作る（decode の定常と同じ）。
    帯域の下限は、使う expert の実 bytes ÷ 272 GB/s（RTX 4060。他の GPU では帯域を引数で変える）。
    """
    import statistics

    from tests.test_torch_device_routed_fused import _expert, _route
    from vtrino_engine.backends.base import Route
    from vtrino_engine.backends.reference.ops import BF, ReferenceBackend
    from vtrino_engine.backends.torch_device.fused_routed_triton import global_table, make_device_index
    from vtrino_engine.backends.torch_device.routed_fused import layout_sequential, pack_expert_bytes, plan_routed

    dev = torch.device(device)
    h, inter, pool = 2560, 640, 12
    gen = torch.Generator(device="cpu").manual_seed(4060)
    experts = {e: _expert(gen, h, inter) for e in range(pool)}
    layout = layout_sequential(hidden=h, inter=inter)
    gpu = {e: {k: v.to(dev) for k, v in ex.items()} for e, ex in experts.items()}
    bw = 272e9

    def timed(fn: Any, n: int) -> float:
        """中央値（ms）。前後で同期する。"""
        samples = []
        for _ in range(n):
            sync(device)
            t0 = time.perf_counter()
            fn()
            sync(device)
            samples.append((time.perf_counter() - t0) * 1000.0)
        return statistics.median(samples)

    rows_out: dict[str, Any] = {}
    for m in (1, 4, 8, 64):
        x = (torch.randn((m, h), generator=gen) * 0.3).to(BF).to(dev)
        ids, rw = _route(gen, m, pool)
        ids, rw = ids.to(dev), rw.to(dev)
        plan = plan_routed(ids.cpu().tolist())
        rows = torch.stack([pack_expert_bytes(experts[e], layout) for e in plan.experts]).to(dev)
        globs = global_table([(float(experts[e]["gate.global"]), float(experts[e]["up.global"]),
                               float(experts[e]["down.global"])) for e in plan.experts], dev)
        index = make_device_index(plan, dev)
        cur = _current_call(ReferenceBackend(dev), x, Route(ids, rw), gpu)
        fused = _fused_call(x, plan, layout, rows, globs, rw, index)
        for _ in range(5):
            cur()
            fused()
        sets = [{"current_ms": timed(cur, 20), "fused_ms": timed(fused, 20)} for _ in range(3)]
        cur_ms = statistics.median(s["current_ms"] for s in sets)
        fus_ms = statistics.median(s["fused_ms"] for s in sets)
        real_bytes = len(plan.experts) * layout.nbytes
        floor_ms = real_bytes / bw * 1000.0
        rows_out[f"M{m}"] = {"experts": len(plan.experts), "blocks": plan.blocks, "current_ms": round(cur_ms, 3),
                             "fused_ms": round(fus_ms, 3), "speedup": round(cur_ms / fus_ms, 2),
                             "fused_GBps": round(real_bytes / (fus_ms / 1000.0) / 1e9, 1),
                             "floor_ms_bw272": round(floor_ms, 3), "fused_over_floor": round(fus_ms / floor_ms, 1),
                             "sets": [{k: round(v, 3) for k, v in s.items()} for s in sets]}
    out("routed_speed", device=device, rows=rows_out,
        note="交互測定（現行 → 融合）。CPU 混雑の影響を見るため、同じ時間帯に取る。帯域の下限は 272 GB/s（4060）")


def _counting_wrapper(original: Any, calls: dict[str, int]) -> Any:
    """元の関数を必ず呼ぶ wrapper（呼出し回数を calls["n"] に数える）。ループ変数を閉じ込めない（E-H4b）。"""

    def counting(*args: Any, **kwargs: Any) -> Any:
        """元の関数を呼び、呼出し回数を 1 つ増やす。"""
        calls["n"] += 1
        return original(*args, **kwargs)

    return counting


def stage_fused_e2e(device: str) -> None:
    """融合（E-H4b）の end-to-end: toy64 配布（hidden・intermediate 64、融合 kernel の寸法条件を満たす）で、reference・
    device（融合 off）・device（融合 on）の greedy token 列を比べる。

    融合 on の時に `fused_routed_cuda` が実際に呼ばれた回数も出す（経路が使われたことの確認）。
    融合は CUDA のみ（TorchDeviceBackend が CPU の on を BLOCK する）。CPU の代用では融合 on を走らせず、結果に理由を書く。
    E-H12 段 A: budget は全 engine で同じ既定（`EngineConfig` の 5,500、規則 ≥ 48×10）。旧版は reference だけ 44 で、
    E-D 以降の規則（≥ layers×K）で BLOCK していた。device の経路は融合以外を従来の経路に明示する（`_toy_backend_kwargs`）。
    """
    from vtrino_engine.backends.base import Sampling
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
    from vtrino_engine.backends.torch_device.hybrid import HybridPolicy
    from vtrino_engine.engine import Engine, EngineConfig

    greedy = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)
    root, sha = _toy_root("toy64")
    msgs = [{"role": "user", "content": "hi"}]
    config = EngineConfig(speculative=None)
    ref = Engine.from_distribution(root, manifest_sha256=sha, config=config)
    a = ref.generate(msgs, sampling=greedy, max_tokens=3, stop=(), request_id="e2e-ref")
    results: dict[str, Any] = {"reference": list(a.generated)}
    for label, fused in (("device_off", False), ("device_fused", True)):
        if fused and not device.startswith("cuda"):
            results[label] = {"skipped": "the fused routed kernel runs on CUDA only (CPU substitute)"}
            continue
        kwargs = {**_toy_backend_kwargs(), "fused_routed": fused}
        backend = TorchDeviceBackend(device, policy=HybridPolicy(device_min_tokens=1), **kwargs)
        eng = Engine.from_distribution(root, manifest_sha256=sha, config=config, backend=backend)
        calls = {"n": 0}
        from vtrino_engine.backends.torch_device import backend as backend_mod

        original = backend_mod.fused_routed_cuda
        try:
            backend_mod.fused_routed_cuda = _counting_wrapper(original, calls)  # type: ignore[assignment]
            b = eng.generate(msgs, sampling=greedy, max_tokens=3, stop=(), request_id=f"e2e-{label}")
        finally:
            backend_mod.fused_routed_cuda = original  # type: ignore[assignment]
        results[label] = {"tokens": list(b.generated), "tokens_equal_reference": list(b.generated) == list(a.generated),
                          "fused_calls": calls["n"]}
    out("fused_e2e", device=device, root=str(root), sha=sha, results=results,
        note="toy64 配布（48 層・512 expert・hidden 64・intermediate 64、合成重み）。実重みは未使用。")


STAGES = {"env": stage_env, "parity": stage_parity, "overlap": stage_overlap, "overlap_time": stage_overlap_time,
          "dense_parity": stage_dense_parity, "dense_speed": stage_dense_speed, "sync_count": stage_sync_count,
          "decode_time": stage_decode_time, "layer_parity": stage_layer_parity, "decode_profile": stage_decode_profile,
          "decode_layers": stage_decode_layers, "finite_cost": stage_finite_cost, "finite_share": stage_finite_share,
          "pinned_bw": stage_pinned_bw, "w4a16": stage_w4a16, "wait": stage_wait, "toks": stage_toks, "vram": stage_vram,
          "slot_compare": stage_slot_compare, "routed_parity": stage_routed_parity, "routed_speed": stage_routed_speed,
          "fused_e2e": stage_fused_e2e}


def _real_root() -> tuple[Path, str]:
    """実寸法の配布（環境変数 EA_REAL_ROOT）と、その manifest SHA（`<root>.sha256`）。無ければ BLOCK（toy に黙って落とさない）。"""
    raw = os.environ.get("EA_REAL_ROOT")
    if not raw:
        raise SystemExit("BLOCK EA_REAL_ROOT（実寸法の配布のディレクトリ）を指定する")
    root = Path(raw).resolve()
    sidecar = root.parent / (root.name + ".sha256")
    if not root.is_dir() or not sidecar.exists():
        raise SystemExit(f"BLOCK distribution or SHA sidecar is missing: {root}")
    return root, sidecar.read_text(encoding="utf-8").strip()


def _layer_metrics(ref_out: Tensor, dev_out: Tensor, ref_lg: Tensor, dev_lg: Tensor) -> dict[str, Any]:
    """1 層の teacher-forced 比較（層の出力の stream と router logits）。

    入替わり行: 参照と device で top-10 の集合が違う token。判定（E-H8b 親の決定 b）: 入替わり行の
    10 位と 11 位の余裕（参照）が 2δ 以下なら揺れで説明できる。δ はその層の max|Δlogit|。
    出力の相対 L2（親の決定 a）は全行と、入替わり行を除いた行の両方で取る。
    """
    a = ref_out.double()
    b = dev_out.double()
    rl = ref_lg.double().reshape(-1, ref_lg.shape[-1])
    dl = dev_lg.double().reshape(-1, dev_lg.shape[-1])
    delta = float((rl - dl).abs().max())
    top_r = torch.topk(rl, 11, dim=-1)
    top_d = torch.topk(dl, 10, dim=-1).indices
    changed = torch.tensor([set(x.tolist()) != set(y.tolist())
                            for x, y in zip(top_r.indices[:, :10], top_d, strict=True)], dtype=torch.bool)
    margin = top_r.values[:, 9] - top_r.values[:, 10]
    keep = ~changed

    def rel(x: Tensor, y: Tensor) -> float:
        """参照 x に対する相対 L2。"""
        return float(torch.linalg.vector_norm(x - y) / torch.linalg.vector_norm(x).clamp_min(1e-30))

    return {
        "rel_out_all": rel(a, b),
        "rel_out_unchanged": rel(a[keep], b[keep]) if bool(keep.any()) else None,
        "rel_logits": rel(rl, dl),
        "max_abs_logit_delta": delta,
        "changed_rows": int(changed.sum()),
        "rows": int(rl.shape[0]),
        "max_margin_on_changed": float(margin[changed].max()) if bool(changed.any()) else None,
        "two_delta_violations": int((changed & (margin > 2 * delta)).sum()),
    }


def _route_metrics(ref_out: Tensor, dev_out: Tensor, ref_ids: list[frozenset[int]] | None,
                   dev_ids: list[frozenset[int]] | None) -> dict[str, Any]:
    """実際に使った routing（mask・動的 cache の保持の後の expert ID の集合）の比較（E-H9 で追加した診断）。

    mask 前の top-10 が同じでも、P2T の許可集合・動的 cache の保持（読めない lane を落とす）が両側で違えば、その行は別の
    expert で計算される（離散の差。数値の許容とは別）。route_changed_rows はその行数、rel_out_same_route は使った routing が
    同じ行だけの出力の相対 L2。記録が無い（routing を通らない）時は None。
    """
    if ref_ids is None or dev_ids is None or len(ref_ids) != len(dev_ids) or len(ref_ids) != len(ref_out):
        return {"route_changed_rows": None, "rel_out_same_route": None}
    same = torch.tensor([a == b for a, b in zip(ref_ids, dev_ids, strict=True)], dtype=torch.bool)
    a, b = ref_out.double()[same], dev_out.double()[same]
    rel = float(torch.linalg.vector_norm(a - b) / torch.linalg.vector_norm(a).clamp_min(1e-30)) if bool(same.any()) else None
    return {"route_changed_rows": int((~same).sum()), "rel_out_same_route": rel}


def stage_tf_parity_real(device: str) -> None:
    """実寸法の配布で、層ごとの teacher-forced parity（E-H8b の受入れ基準 a'・b）。

    reference（CPU）の各層の入力（残差の stream）を、device の同じ層へ強制して入れ、層の出力と router logits を比べる。
    前の層の差は持ち込まない（各層が reference と同じ入力で計算される）。既定の対象は prefill（prompt "hi" の全 token、1 forward）。
    E-H9 の追加（既定は従来どおり 0・空）:
    - EA_TFP_DECODE=N: generate の decode N token も比べる（decode は検証 block B=1 の経路 `_verify_layer`）。device の token は
      reference の token に強制する（Engine.chooser。PLE の N-gram の履歴を両側で同じにする）。
    - EA_TFP_VERIFY="4,8": generate の後に、同じ token 列の検証 block（forward_verify、B 個）を両側で流して比べる（各 block の後は
      block を捨てて snapshot へ戻す）。block の token は (最後の生成 token, 1000, 2000, …)。
    - EA_TFP_PREFILL2=N: generate の後に、続きの prefill（N token、0 でない状態からの chunk の経路）を両側で流して比べる（後で戻す）。
    判定: 入替わらない行の出力の相対 L2 の最大 ≤ 3e-2 かつ router logits の相対 L2 ≤ 5e-3（a'）、入替わり行は全て 10 位と 11 位の
    余裕 ≤ 2δ（b）。prefill・decode・verify の別の最悪値も出す。
    配布は EA_REAL_ROOT（manifest SHA は `<root>.sha256`）。device の経路は EA_GDN・EA_HC・EA_GRAPH（`_h9_options`）。
    """
    if not device.startswith("cuda"):
        raise SystemExit("BLOCK tf_parity_real needs a cuda device")
    from vtrino_engine import engine as engine_mod
    from vtrino_engine.backends.base import Sampling
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
    from vtrino_engine.backends.torch_device.hybrid import HybridPolicy
    from vtrino_engine.engine import Engine, EngineConfig
    from vtrino_engine.model import executor as ex_mod
    from vtrino_engine.routed import dynamic_runtime as dyn_mod

    root, sha = _real_root()
    n_decode = int(os.environ.get("EA_TFP_DECODE", "0"))
    blocks = [int(v) for v in os.environ.get("EA_TFP_VERIFY", "").split(",") if v.strip()]
    prefill2 = int(os.environ.get("EA_TFP_PREFILL2", "0"))
    if n_decode < 0 or any(not 1 <= b <= 8 for b in blocks) or prefill2 < 0:
        raise SystemExit("BLOCK EA_TFP_DECODE/EA_TFP_PREFILL2 must be ≥ 0 and EA_TFP_VERIFY blocks must be 1..8")
    greedy = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)
    msgs = [{"role": "user", "content": "hi"}]
    config = EngineConfig(speculative=None, p2t_budget_slots=480, max_verify_block=max([1, *blocks]))
    orig_layer = ex_mod.Executor._layer
    orig_verify_layer = ex_mod.Executor._verify_layer
    orig_observe = engine_mod._Observed.observe
    orig_route_layer = dyn_mod.DynamicRouting.route_layer
    orig_route_block = dyn_mod.DynamicRouting.route_block_layer
    ref_route: dict[tuple[int, int], list[frozenset[int]]] = {}
    dev_route: dict[tuple[int, int], list[frozenset[int]]] = {}
    ref_in: dict[tuple[int, int], Tensor] = {}
    ref_out: dict[tuple[int, int], Tensor] = {}
    ref_lg: dict[tuple[int, int], Tensor] = {}
    dev_out: dict[tuple[int, int], Tensor] = {}
    dev_lg: dict[tuple[int, int], Tensor] = {}
    kinds: dict[int, str] = {}
    state: dict[str, Any] = {"mode": "ref", "fwd": -1, "kind": "prefill"}

    def run_layer(orig: Any, self: Any, layer: int, h: Any, tokens: Any, positions: Any) -> Any:
        """層の入口で、reference の入力を記録する（ref）か、その入力を強制する（dev）。出力も記録する（値は変えない）。"""
        if layer == 0:
            state["fwd"] += 1
            kinds[state["fwd"]] = state["kind"]
        key = (state["fwd"], layer)
        if state["mode"] == "ref":
            ref_in[key] = h.detach().clone().cpu()
        else:
            h = ref_in[key].to(h.device)  # 強制: 層の入力を reference の同じ層の入力にする
        res = orig(self, layer, h, tokens, positions)
        (ref_out if state["mode"] == "ref" else dev_out)[key] = res.detach().clone().cpu()
        return res

    def layer_hook(self: Any, layer: int, h: Any, tokens: Any, positions: Any) -> Any:
        """prefill の層（`_layer`）。"""
        return run_layer(orig_layer, self, layer, h, tokens, positions)

    def verify_layer_hook(self: Any, layer: int, h: Any, tokens: Any, positions: Any) -> Any:
        """decode（B=1 の検証 block）と検証 block の層（`_verify_layer`）。"""
        if state["kind"] == "prefill":
            state["kind"] = "decode"
        return run_layer(orig_verify_layer, self, layer, h, tokens, positions)

    def record_logits(layer: int, logits: Any) -> None:
        """mask 前の router logits を記録する（値は変えない）。"""
        key = (state["fwd"], layer)
        (ref_lg if state["mode"] == "ref" else dev_lg)[key] = logits.detach().float().cpu()

    def observe_hook(self: Any, layer: int, logits: Any) -> None:
        """mask 前の router logits を記録してから元の observe へ渡す（値は変えない）。"""
        record_logits(layer, logits)
        orig_observe(self, layer, logits)

    def record_route(layer: int, ids: Any) -> None:
        """実際に routed_moe へ渡した expert ID（mask・動的 cache の保持の後）を記録する（値は変えない）。"""
        key = (state["fwd"], layer)
        rows = ids.detach().to("cpu").reshape(len(ids), -1).tolist() if hasattr(ids, "detach") else [list(r) for r in ids]
        (ref_route if state["mode"] == "ref" else dev_route)[key] = [frozenset(int(e) for e in r if int(e) >= 0) for r in rows]

    def route_layer_hook(self: Any, layer: int, logits: Any, phase: Any) -> Any:
        """prefill・decode の routing（`DynamicRouting.route_layer`）の結果を記録する。"""
        route = orig_route_layer(self, layer, logits, phase)
        record_route(layer, route.ids)
        return route

    def route_block_hook(self: Any, layer: int, inputs: Any) -> Any:
        """検証 block の routing（`DynamicRouting.route_block_layer`）の結果を記録する。"""
        route = orig_route_block(self, layer, inputs)
        record_route(layer, route.ids)
        return route

    # E-H12b: device routing（`DeviceDynamicRouting`）は route_block_layer を上書きするので、その口も記録する。optimistic の
    # 捨てた forward（abort_block）の後のやり直しは同じ forward 番号に上書きする（記録は採用した forward の値になる）。
    from vtrino_engine.backends.torch_device import device_dynamic as dd_mod

    orig_dev_route_block = dd_mod.DeviceDynamicRouting.route_block_layer
    orig_dev_abort = dd_mod.DeviceDynamicRouting.abort_block

    def dev_route_block_hook(self: Any, layer: int, inputs: Any) -> Any:
        """device routing の検証 block の 1 層の結果（routed_moe へ渡す ids）を記録する（値は変えない）。"""
        route = orig_dev_route_block(self, layer, inputs)
        record_route(layer, route.ids)
        return route

    def dev_abort_hook(self: Any) -> None:
        """optimistic の forward を捨てる時、forward 番号を 1 つ戻す（やり直しが同じ番号に記録される）。"""
        orig_dev_abort(self)
        state["fwd"] -= 1
        state["redos"] = int(state.get("redos", 0)) + 1

    def run_blocks(eng: Any, last_token: int) -> None:
        """generate の後の検証 block（forward_verify）と続きの prefill を流し、捨てて snapshot へ戻す。"""
        conv = eng._conversation
        if conv is None:
            raise SystemExit("BLOCK tf_parity_real: no conversation executor after generate")
        ex = conv.executor
        ex.observer = record_logits  # 終わった request の flow ではなく、記録だけを行う観測に替える
        snap = ex.snapshot()
        for b in blocks:
            state["kind"] = f"verify{b}"
            # optimistic の device routing は読込みのある block をやり直す（executor の内部の口。やり直しは同じ forward 番号）
            ex._verify_redoable((last_token, *range(1000, 1000 * b, 1000)), last_only=False, snap=None)
            ex.commit_verify(0)  # block を捨てる（cache は変えない）
            ex.restore(snap)
        if prefill2:
            state["kind"] = f"prefill2_{prefill2}"
            ex.forward((last_token, *range(2000, 2000 + prefill2 - 1)), phase="prefill", last_only=True)
            ex.restore(snap)

    ex_mod.Executor._layer = layer_hook  # type: ignore[method-assign]
    ex_mod.Executor._verify_layer = verify_layer_hook  # type: ignore[method-assign]
    engine_mod._Observed.observe = observe_hook  # type: ignore[method-assign]
    dyn_mod.DynamicRouting.route_layer = route_layer_hook  # type: ignore[method-assign]
    dyn_mod.DynamicRouting.route_block_layer = route_block_hook  # type: ignore[method-assign]
    dd_mod.DeviceDynamicRouting.route_block_layer = dev_route_block_hook  # type: ignore[method-assign]
    dd_mod.DeviceDynamicRouting.abort_block = dev_abort_hook  # type: ignore[method-assign]
    try:
        ref = Engine.from_distribution(root, manifest_sha256=sha, config=config, procedural_routed=True)
        ref_tok = list(ref.generate(msgs, sampling=greedy, max_tokens=1 + n_decode, stop=(), request_id="tf-ref").generated)
        if blocks or prefill2:
            run_blocks(ref, ref_tok[-1])
        del ref
        gc.collect()
        state.update(mode="dev", fwd=-1, kind="prefill")
        backend = TorchDeviceBackend(device, policy=HybridPolicy(device_min_tokens=1), **_h9_backend_kwargs())
        dev = Engine.from_distribution(root, manifest_sha256=sha, config=config, backend=backend, procedural_routed=True)
        _SEGMENT_POLICY.residency = dev.residency  # EA_SEGMENT=resident_half の時だけ使われる
        if n_decode:
            dev.chooser = lambda step, _history: ref_tok[step]  # token を reference に強制（PLE の履歴を揃える）
        dev_tok = list(dev.generate(msgs, sampling=greedy, max_tokens=1 + n_decode, stop=(), request_id="tf-dev").generated)
        if blocks or prefill2:
            run_blocks(dev, ref_tok[-1])
    finally:
        ex_mod.Executor._layer = orig_layer  # type: ignore[method-assign]
        ex_mod.Executor._verify_layer = orig_verify_layer  # type: ignore[method-assign]
        engine_mod._Observed.observe = orig_observe  # type: ignore[method-assign]
        dyn_mod.DynamicRouting.route_layer = orig_route_layer  # type: ignore[method-assign]
        dyn_mod.DynamicRouting.route_block_layer = orig_route_block  # type: ignore[method-assign]
        dd_mod.DeviceDynamicRouting.route_block_layer = orig_dev_route_block  # type: ignore[method-assign]
        dd_mod.DeviceDynamicRouting.abort_block = orig_dev_abort  # type: ignore[method-assign]
    if sorted(ref_out) != sorted(dev_out) or sorted(ref_lg) != sorted(dev_lg):
        raise SystemExit("BLOCK reference and device recorded different (forward, layer) keys")
    rows = [{"forward": f, "kind": kinds[f], "layer": layer, **_layer_metrics(ref_out[(f, layer)], dev_out[(f, layer)],
                                                                           ref_lg[(f, layer)], dev_lg[(f, layer)]),
             **_route_metrics(ref_out[(f, layer)], dev_out[(f, layer)], ref_route.get((f, layer)), dev_route.get((f, layer)))}
            for f, layer in sorted(ref_out)]
    worst_out = max(float(r["rel_out_unchanged"] or 0.0) for r in rows)
    worst_logit = max(float(r["rel_logits"]) for r in rows)
    violations = sum(int(r["two_delta_violations"]) for r in rows)
    by_kind: dict[str, dict[str, Any]] = {}
    for r in rows:
        k = str(r["kind"])
        cur = by_kind.setdefault(k, {"forwards": set(), "worst_rel_out_unchanged": 0.0, "worst_rel_logits": 0.0,
                                     "two_delta_violations": 0, "changed_rows": 0, "route_changed_rows": 0,
                                     "worst_rel_out_same_route": 0.0})
        cur["forwards"].add(r["forward"])
        cur["worst_rel_out_unchanged"] = max(cur["worst_rel_out_unchanged"], float(r["rel_out_unchanged"] or 0.0))
        cur["worst_rel_logits"] = max(cur["worst_rel_logits"], float(r["rel_logits"]))
        cur["two_delta_violations"] += int(r["two_delta_violations"])
        cur["changed_rows"] += int(r["changed_rows"])
        cur["route_changed_rows"] += int(r["route_changed_rows"] or 0)
        cur["worst_rel_out_same_route"] = max(cur["worst_rel_out_same_route"], float(r["rel_out_same_route"] or 0.0))
    for cur in by_kind.values():
        cur["forwards"] = sorted(cur["forwards"])
    route_recorded = all(r["route_changed_rows"] is not None for r in rows)
    worst_same_route = max(float(r["rel_out_same_route"] or 0.0) for r in rows)
    route_changed = sum(int(r["route_changed_rows"] or 0) for r in rows)
    out(
        "tf_parity_real", device=device, distribution=str(root), options=_h9_options(backend), layers=len(rows),
        tokens_reference_free=ref_tok, tokens_device_teacher_forced=dev_tok,
        # 判定（E-H10、親の決定）: a' は「実際に使った routing（mask・動的 cache の保持の後）が同じ行」の出力の相対 L2 ≤ 3e-2
        # かつ router logits ≤ 5e-3。使った routing が違う行は、b で許した上流の入替えから動的 cache の中身が分かれた結果の
        # 離散の差として数値の許容に入れない（行数は route_changed_rows に記録する）。b（2δ）は従来どおり。
        worst_rel_out_same_route=worst_same_route, worst_rel_logits=worst_logit, two_delta_violations=violations,
        route_recorded=route_recorded, route_changed_rows=route_changed,
        verdict_a_prime_out_le_3e2=route_recorded and worst_same_route <= 3e-2, verdict_a_prime_logits_le_5e3=worst_logit <= 5e-3,
        verdict_b_two_delta=violations == 0,
        # 旧定義（E-H8b〜H9）: mask 前の top-10 が入れ替わらない行の出力の相対 L2（参考に併記。判定には使わない）。
        old_definition={"worst_rel_out_unchanged": worst_out, "verdict_a_prime_out_le_3e2": worst_out <= 3e-2},
        decode_covered=n_decode > 0, verify_blocks=blocks, prefill2=prefill2,
        optimistic_redos=int(state.get("redos", 0)),
        tier=_tier_stats(backend), memory=_memory_peaks(device), by_kind=by_kind,
        rows=rows,
    )


STAGES["tf_parity_real"] = stage_tf_parity_real


def stage_decode_real(device: str) -> None:
    """実寸法の配布で decode 1 token の定常時間（E-H8b 段 5）。load・prefill・procedural 生成を含まない差分で取る。

    方法: 同じ Engine で prompt "hi" の 1 token 生成（prefill と 1 token の decode）と、2 token 生成の差を取る。
    decode 1 token = 2 token 生成 − 1 token 生成（prefill と初回の確保は両方に入り、差から消える）。中央値は 3 回。
    GPU 段の割合（turn 内の expert の段の割当）は段 4 の実配線の後に変える。ここでは既存経路（全 slot が GPU 段）の値。
    配布は EA_REAL_ROOT。結果は JSON 1 行。
    """
    if not device.startswith("cuda"):
        raise SystemExit("BLOCK decode_real needs a cuda device")
    from vtrino_engine.backends.base import Sampling
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
    from vtrino_engine.backends.torch_device.hybrid import HybridPolicy
    from vtrino_engine.engine import Engine, EngineConfig

    root, sha = _real_root()
    greedy = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)
    msgs = [{"role": "user", "content": "hi"}]
    samples: dict[int, list[float]] = {1: [], 2: []}
    created: list[float] = []
    gen_during: list[dict[str, float]] = []
    from vtrino_engine.routed import procedural as proc_mod

    for rep in range(3):
        for n in (1, 2):
            backend = TorchDeviceBackend(device, policy=HybridPolicy(device_min_tokens=1))
            t0 = time.perf_counter()
            eng = Engine.from_distribution(root, manifest_sha256=sha, config=EngineConfig(speculative=None, p2t_budget_slots=480),
                                           backend=backend, procedural_routed=True)
            created.append(time.perf_counter() - t0)
            sync(device)
            before = proc_mod.procedural_stats()
            t1 = time.perf_counter()
            eng.generate(msgs, sampling=greedy, max_tokens=n, stop=(), request_id=f"dr-{rep}-{n}")
            sync(device)
            samples[n].append(time.perf_counter() - t1)
            after = proc_mod.procedural_stats()
            gen_during.append({"n": n, "generated": after["generated"] - before["generated"],
                               "generation_s": after["generation_seconds"] - before["generation_seconds"],
                               "memo_hits": after["memo_hits"] - before["memo_hits"]})
            del eng, backend
            torch.cuda.empty_cache()
    per_token = sorted(b - a for a, b in zip(samples[1], samples[2], strict=True))
    out(
        "decode_real", device=device, distribution=str(root), reps=3,
        generate_1tok_s=samples[1], generate_2tok_s=samples[2], decode_1tok_s_sorted=per_token,
        decode_1tok_median_s=per_token[len(per_token) // 2],
        engine_create_s=created, gpu_segment_share=1.0, generation_during_generate=gen_during,
        note="既存経路（全 slot が GPU 段）。memo 無しの生成は計測に混じる（generation_during_generate で分かる）。",
    )


STAGES["decode_real"] = stage_decode_real


def stage_decode_breakdown(device: str) -> None:
    """実寸法の decode 1 token の内訳（E-H8b 段 5 の (1)）。生成混入を除いた定常の 1 token を 1 回だけ囲む。

    - 同じ Engine で 4 token を流して定常化（初回の確保・expert の生成は計測の外。memo に入る）。
    - 次の decode 1 token の forward を torch.profiler（CPU と CUDA、with_stack）で囲み、上位 op を出す。
    - 同じ token を backend の名前ごとの wall（同期つき）でも囲む: routed_moe・dynamic の route_layer・await_loads・
      linear・gdn・qsa_*・hc_*・shared_expert・observe・finite・embedding・lm_head（forward 末）。
    包みは値・呼出し順を変えない（戻り値をそのまま返す）。生成の時間は procedural_stats の差で別に出す。
    """
    from torch.profiler import ProfilerActivity, profile

    from vtrino_engine.backends.base import Sampling
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
    from vtrino_engine.backends.torch_device.hybrid import HybridPolicy
    from vtrino_engine.engine import Engine, EngineConfig
    from vtrino_engine.model import executor as executor_mod
    from vtrino_engine.routed import procedural as proc_mod

    if not device.startswith("cuda"):
        raise SystemExit("BLOCK decode_breakdown needs a cuda device")
    root, sha = _real_root()
    greedy = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)
    msgs = [{"role": "user", "content": "hi"}]
    backend = TorchDeviceBackend(device, policy=HybridPolicy(device_min_tokens=1))
    eng = Engine.from_distribution(root, manifest_sha256=sha, config=EngineConfig(speculative=None, p2t_budget_slots=480),
                                   backend=backend, procedural_routed=True)
    eng.generate(msgs, sampling=greedy, max_tokens=4, stop=(), request_id="bd-warm")  # 定常化（memo と初回の確保）

    wall: dict[str, float] = {}
    count: dict[str, int] = {}
    armed = {"on": False}

    def timed(obj: Any, name: str, label: str) -> None:
        """obj.name を包み、armed の間だけ wall を label に積む（戻り値は変えない）。"""
        orig = getattr(obj, name)

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            if not armed["on"]:
                return orig(*args, **kwargs)
            sync(device)
            t0 = time.perf_counter()
            res = orig(*args, **kwargs)
            sync(device)
            wall[label] = wall.get(label, 0.0) + (time.perf_counter() - t0)
            count[label] = count.get(label, 0) + 1
            return res

        setattr(obj, name, wrapped)

    b = eng.backend
    for name in ("linear", "gdn", "qsa_project", "qsa_index", "qsa_attention", "hc_mix", "hc_combine", "hc_expand",
                 "shared_expert", "add", "routed_moe", "ple", "embedding", "observe", "finite_flush", "host_rows"):
        if hasattr(b, name):
            timed(b, name, f"backend.{name}")
    dyn = getattr(eng, "dynamic", None)
    if dyn is None:
        dyn = getattr(getattr(eng, "_exec", None), "dynamic", None)
    if dyn is not None:
        for name in ("route_layer", "await_loads", "route_block_layer"):
            if hasattr(dyn, name):
                timed(dyn, name, f"dynamic.{name}")

    real_forward = executor_mod.Executor.forward
    prof_box: list[Any] = []

    def forward_wrapped(self: Any, tokens: tuple[int, ...], *, phase: Any, last_only: bool = False) -> Any:
        """decode 1 token の forward だけを profile と wall で囲む（値は変えない）。"""
        if phase == "decode" and len(tokens) == 1 and not prof_box:
            armed["on"] = True
            sync(device)
            t0 = time.perf_counter()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False, with_stack=True) as prof:
                res = real_forward(self, tokens, phase=phase, last_only=last_only)
                sync(device)
            wall["forward_total"] = time.perf_counter() - t0
            armed["on"] = False
            prof_box.append(prof)
            return res
        return real_forward(self, tokens, phase=phase, last_only=last_only)

    gen_before = proc_mod.procedural_stats()
    executor_mod.Executor.forward = forward_wrapped  # type: ignore[method-assign]
    try:
        eng.generate(msgs, sampling=greedy, max_tokens=2, stop=(), request_id="bd-run")
    finally:
        executor_mod.Executor.forward = real_forward  # type: ignore[method-assign]
    gen_after = proc_mod.procedural_stats()
    prof = prof_box[0]
    rows = sorted(prof.key_averages(), key=lambda r: float(getattr(r, "self_device_time_total", 0.0)), reverse=True)
    total_dev = sum(float(getattr(r, "self_device_time_total", 0.0)) for r in prof.key_averages()) / 1000.0
    total_cpu = sum(float(r.self_cpu_time_total) for r in prof.key_averages()) / 1000.0
    top = [{"name": r.key, "count": int(r.count), "self_cpu_ms": round(r.self_cpu_time_total / 1000.0, 3),
            "self_device_ms": round(float(getattr(r, "self_device_time_total", 0.0)) / 1000.0, 3)} for r in rows[:30]]
    out(
        "decode_breakdown", device=device, distribution=str(root),
        forward_total_s=round(wall.get("forward_total", 0.0), 4),
        profiled_self_cpu_ms=round(total_cpu, 1), profiled_self_device_ms=round(total_dev, 1),
        generation_during_decode_s=round(gen_after["generation_seconds"] - gen_before["generation_seconds"], 4),
        generated_during_decode=int(gen_after["generated"] - gen_before["generated"]),
        wall_by_name_s={k: round(v, 4) for k, v in sorted(wall.items(), key=lambda kv: -kv[1]) if k != "forward_total"},
        calls_by_name=dict(sorted(count.items(), key=lambda kv: -kv[1])),
        top_profile=top,
    )


STAGES["decode_breakdown"] = stage_decode_breakdown


# --- E-H8c: 定常 decode の内訳（注釈つき profile）と検証 block の時間 -------------------------------------------


class _Annotator:
    """計測用の包み（値・呼出し順は変えない）。armed の間だけ、label ごとに host の時間（inclusive と self）を積む。

    mode="profile": torch.profiler.record_function の注釈を付け、host の時間（同期なし）を積む。
    mode="sync": 呼出しの前後で device を同期し、GPU の完了を含む時間を積む（GPU の仕事が label に帰属する）。
    self 時間は、包んだ label の入れ子（子の inclusive）を引いた値。
    """

    def __init__(self, device: str) -> None:
        """device を受け、空の集計から始める。"""
        self.device = device
        self.mode = "off"
        self.incl: dict[str, float] = {}
        self.self_: dict[str, float] = {}
        self.count: dict[str, int] = {}
        self._stack: list[list[float]] = []  # 各段の [子の inclusive の合計]
        self._restore: list[tuple[Any, str, Any, bool]] = []

    def reset(self) -> None:
        """集計を空にする。"""
        self.incl, self.self_, self.count, self._stack = {}, {}, {}, []

    def run(self, label: str, fn: Any, *args: Any, **kwargs: Any) -> Any:
        """fn を label の区間として呼ぶ（armed でなければ素通し）。"""
        if self.mode == "off":
            return fn(*args, **kwargs)
        from torch.profiler import record_function

        if self.mode == "sync":
            sync(self.device)
        self._stack.append([0.0])
        t0 = time.perf_counter()
        try:
            if self.mode == "profile":
                with record_function(label):
                    return fn(*args, **kwargs)
            return fn(*args, **kwargs)
        finally:
            if self.mode == "sync":
                sync(self.device)
            dt = time.perf_counter() - t0
            child = self._stack.pop()[0]
            if self._stack:
                self._stack[-1][0] += dt
            self.incl[label] = self.incl.get(label, 0.0) + dt
            self.self_[label] = self.self_.get(label, 0.0) + (dt - child)
            self.count[label] = self.count.get(label, 0) + 1

    def wrap(self, obj: Any, name: str, label: Any) -> None:
        """obj.name を包む。label は文字列か、引数から label を返す関数。obj が class なら unbound で包む。"""
        orig = getattr(obj, name)
        own = vars(obj).get(name)  # obj 自身が持つ属性（無ければ外す時に delattr。継承元の値を obj へ残さない）
        had_own = name in vars(obj)
        ann = self

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            lab = str(label(*args, **kwargs)) if callable(label) else str(label)
            return ann.run(lab, orig, *args, **kwargs)

        setattr(obj, name, wrapped)
        self._restore.append((obj, name, own, had_own))

    def unwrap_all(self) -> None:
        """包みを全て外す（逆順）。何度呼んでも安全。"""
        for obj, name, own, had_own in reversed(self._restore):
            if had_own:
                setattr(obj, name, own)
            else:
                delattr(obj, name)
        self._restore = []

    def table(self) -> list[dict[str, Any]]:
        """label ごとの self・inclusive（ms）と回数。self の降順。"""
        rows = [{"label": k, "self_ms": round(self.self_[k] * 1e3, 2), "incl_ms": round(self.incl[k] * 1e3, 2),
                 "calls": self.count[k]} for k in self.incl]
        return sorted(rows, key=lambda r: -float(r["self_ms"]))


def _linear_label(_self: Any, _x: Any, _weights: Any, name: str) -> str:
    """linear の label（lm_head・router の gate・それ以外）。"""
    if name == "lm_head.weight":
        return "lm_head"
    if name.endswith("mlp.gate.weight"):
        return "router.gate_linear"
    return "backend.linear"


def _install_annotations(ann: _Annotator, eng: Any) -> None:
    """executor の層・P2T の routing・動的 cache・device slot の発行と待ち・observe・sampling・lm_head を包む。"""
    from vtrino_engine import engine as engine_mod
    from vtrino_engine.model import executor as executor_mod
    from vtrino_engine.model import pool as pool_mod
    from vtrino_engine.routed import procedural as proc_mod

    ex = executor_mod.Executor
    ann.wrap(ex, "_verify_layer", "exec.layer")
    ann.wrap(ex, "_flush_observe", "observe.flush")
    ann.wrap(ex, "_flush_finite", "finite.flush")
    ann.wrap(ex, "commit_verify", "cache.commit_verify")
    ann.wrap(pool_mod.TwoPhasePool, "begin", "pool.begin")
    ann.wrap(engine_mod.Engine, "_choose", "engine.sampling")
    ann.wrap(engine_mod._Observed, "begin", "engine.flow_begin")
    ann.wrap(engine_mod._Observed, "end", "engine.flow_end")
    ann.wrap(engine_mod._Observed, "observe", "observe.flow_layer")
    ann.wrap(proc_mod.ProceduralExpertSource, "read", "cache.procedural_read")
    b = eng.backend
    ann.wrap(type(b), "linear", _linear_label)
    for name in ("embedding", "hc_expand", "hc_mix", "hc_combine", "hc_mean", "gdn", "qsa_project", "kv_append", "qsa_index",
                 "qsa_attention", "shared_expert", "add", "routed_moe", "ple", "rows", "observe_mass", "observe_stack_host",
                 "sample"):
        ann.wrap(type(b), name, f"backend.{name}")
    if getattr(b, "gpu_segment", None) is not None and b.gpu_segment() is not None:
        # E-H10: 2 段 cache の内訳（GPU 段の融合 pair・RAM 段の C kernel pair・prefill の staged）
        for name in ("_two_tier_routed", "_pairs_into", "_cpu_ram_pairs", "_staged_ram_pairs"):
            ann.wrap(type(b), name, f"tt.{name.lstrip('_')}")
    dyn = eng.dynamic
    ann.wrap(dyn, "_block_route_fn", "p2t.block_route")
    ann.wrap(dyn, "route_block_layer", "p2t.route_block_layer")
    ann.wrap(dyn, "await_block_loads", "slot.await_block_loads")
    ann.wrap(dyn, "begin_block", "cache.begin_block")
    res = eng.residency
    ann.wrap(res, "reserve_keys", "cache.reserve_keys")
    if getattr(res, "_loader", None) is not None:
        ann.wrap(res, "_loader", "cache.loader")
    if getattr(res, "_place", None) is not None:
        ann.wrap(res, "_place", "slot.issue")


def _real_engine(device: str, *, fused: bool | None = None, budget: int = 480, reserve: int | None = None) -> Any:
    """実寸法の配布で device の Engine を作る（procedural routed、greedy の検査用）。fused=None は backend の既定。"""
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
    from vtrino_engine.backends.torch_device.hybrid import HybridPolicy
    from vtrino_engine.engine import Engine, EngineConfig

    root, sha = _real_root()
    kwargs = _h9_backend_kwargs()
    if fused is not None:
        kwargs["fused_routed"] = fused
    backend = TorchDeviceBackend(device, policy=HybridPolicy(device_min_tokens=1), **kwargs)
    kw: dict[str, Any] = {"speculative": None, "p2t_budget_slots": budget}
    if reserve is not None:
        kw["reserve_slots"] = reserve
    return Engine.from_distribution(root, manifest_sha256=sha, config=EngineConfig(**kw), backend=backend,
                                    procedural_routed=True)


def _env_flag(name: str, default: str) -> bool:
    """環境変数の 0/1（それ以外は BLOCK）。"""
    raw = os.environ.get(name, default)
    if raw not in ("0", "1"):
        raise SystemExit(f"BLOCK {name} must be 0 or 1: {raw!r}")
    return raw == "1"


def _h9_backend_kwargs() -> dict[str, Any]:
    """TorchDeviceBackend へ渡す経路の引数（環境変数で明示したものだけ。無ければ backend の既定）。

    E-H10 で CUDA の既定は FLA・融合 HC・graph・融合 routed になった。EA_GDN（reference/fla）・EA_HC（torch/triton）・
    EA_GRAPH（0/1）・EA_FUSED（0/1）は既定から外す比較用。EA_GPU_SLOTS（整数）は 2 段 cache の GPU 段の容量、
    EA_RAM_KERNEL（native/torch）は RAM 段の計算。
    """
    kw: dict[str, Any] = {}
    gdn, hc = os.environ.get("EA_GDN"), os.environ.get("EA_HC")
    if gdn is not None:
        if gdn not in ("reference", "fla"):
            raise SystemExit(f"BLOCK EA_GDN must be reference|fla: {gdn!r}")
        kw["gdn_kernel"] = gdn
    if hc is not None:
        if hc not in ("torch", "triton"):
            raise SystemExit(f"BLOCK EA_HC must be torch|triton: {hc!r}")
        kw["hc_kernel"] = hc
    for env, key in (("EA_GRAPH", "cuda_graphs"), ("EA_FUSED", "fused_routed")):
        if os.environ.get(env) is not None:
            kw[key] = _env_flag(env, "0")
    if os.environ.get("EA_GPU_SLOTS") is not None:
        kw["gpu_slots"] = int(os.environ["EA_GPU_SLOTS"])
    if os.environ.get("EA_RAM_KERNEL") is not None:
        kw["ram_tier_kernel"] = os.environ["EA_RAM_KERNEL"]
    # E-H12: host|optimistic|check。E-H12d: 無指定は構成から決まる既定（CUDA graph あり → check、無し・2 段 cache → host）
    routing = os.environ.get("EA_DEVICE_ROUTING")
    if routing is not None:
        if routing not in ("host", "optimistic", "check"):
            raise SystemExit(f"BLOCK EA_DEVICE_ROUTING must be host|optimistic|check: {routing!r}")
        kw["device_routing"] = routing
    segment = os.environ.get("EA_SEGMENT")
    if segment is not None:
        if segment not in ("resident_half", "utility_alternate"):
            raise SystemExit(f"BLOCK EA_SEGMENT must be resident_half|utility_alternate: {segment!r}")
        kw["segment_policy"] = _SEGMENT_POLICY if segment == "resident_half" else _UtilityAlternatePolicy()
    qsa = os.environ.get("EA_QSA")  # E-H14: resident|reference（無指定は backend の既定: CUDA は resident）
    if qsa is not None:
        if qsa not in ("resident", "reference"):
            raise SystemExit(f"BLOCK EA_QSA must be resident|reference: {qsa!r}")
        kw["qsa_resident"] = qsa == "resident"
    return kw


class _UtilityAlternatePolicy:
    """配置の検査用の GPU 段の選び方（EA_SEGMENT=utility_alternate）: D1 の有用度の順位で偶数番目（0, 2, 4, …）を
    capacity 件まで GPU 段にする。動的 cache は D1 の順で常駐を決めるので、decode の常駐の約半分が GPU 段、残りが RAM 段になる。
    """

    def choose(self, utility: Any, capacity: int) -> frozenset[tuple[int, int]]:
        """有用度の降順（同点は添字の昇順）で偶数番目を capacity 件まで。"""
        flat = np.asarray(utility, dtype=np.float64).reshape(-1)
        order = np.lexsort((np.arange(flat.size), -flat))[: 2 * capacity : 2]
        experts = int(np.asarray(utility).shape[1])
        return frozenset((int(i // experts), int(i % experts)) for i in order)


class _ResidentHalfPolicy:
    """配置の検査用の GPU 段の選び方（EA_SEGMENT=resident_half）: turn の始まりに常駐の (層, expert) のうち expert ID が
    偶数のものを、(層, expert) の昇順に capacity 件まで GPU 段にする（D1 と無関係に、GPU 段と RAM 段を両方とも使わせる）。

    合成配布では D1 の上位と実際の routing の重なりが小さく（GPU 段の hit が 1% 前後）、配置で出力が変わらないことの
    CUDA の検査にならないため。residency は Engine の生成後に入れる（無ければ BLOCK）。
    """

    def __init__(self) -> None:
        """residency は後で入れる。"""
        self.residency: Any = None

    def choose(self, utility: Any, capacity: int) -> frozenset[tuple[int, int]]:
        """常駐の偶数 ID の (層, expert) を capacity 件まで。"""
        if self.residency is None:
            raise SystemExit("BLOCK EA_SEGMENT=resident_half needs the engine residency (set after Engine creation)")
        keys = sorted((int(layer), int(e)) for layer, e in self.residency.order() if int(e) % 2 == 0)
        return frozenset(keys[:capacity])


_SEGMENT_POLICY = _ResidentHalfPolicy()


def _h9_options(backend: Any = None) -> dict[str, Any]:
    """経路の記録（環境変数の明示と、backend が実際に使う値）。"""
    opts: dict[str, Any] = {"env": {k: os.environ[k] for k in ("EA_GDN", "EA_HC", "EA_GRAPH", "EA_FUSED", "EA_GPU_SLOTS", "EA_RAM_KERNEL",
                                                               "EA_SEGMENT", "EA_DEVICE_ROUTING", "EA_QSA") if k in os.environ}}
    if backend is not None:
        opts.update(gdn_kernel=backend.gdn_kernel, hc_kernel=backend.hc_kernel, cuda_graphs=backend.cuda_graphs,
                    fused_routed=backend.fused_routed, gpu_slots=getattr(backend, "gpu_slots", None),
                    ram_tier_kernel=getattr(backend, "ram_tier_kernel", None),
                    device_routing=getattr(backend, "device_routing", None),
                    routing_choice=None if getattr(backend, "routing_choice", None) is None else backend.routing_choice.document(),
                    planned_routed_calls=getattr(backend, "planned_routed_calls", None),
                    graph_planned_calls=getattr(backend, "graph_planned_calls", None),
                    qsa_path=getattr(backend, "qsa_path", None),  # E-H14: QSA の経路（resident・reference）
                    device_min_tokens=backend.policy.device_min_tokens)
        routing = getattr(backend, "_dev_routing", None)
        if routing is not None:  # E-H12b: device routing の観測（やり直し・反映・host 読出しの理由ごとの回数）
            opts["routing_stats"] = {"redos": int(routing.redos), "device_commits": int(routing.device_commits),
                                     "host_commits": int(routing.host_commits), "host_reads": dict(routing.host_reads),
                                     "route_steps": dict(getattr(routing, "route_steps", {}))}  # E-H12c: graph の口・eager の層数
    return opts


def _reset_peaks(device: str) -> None:
    """VRAM の peak の集計を始める（CUDA の context を先に作る。未初期化の reset は torch が拒む）。"""
    dev = torch.device(device)
    torch.zeros(1, device=dev)
    torch.cuda.reset_peak_memory_stats(dev)


def _memory_peaks(device: str) -> dict[str, Any]:
    """VRAM（torch の確保の peak・nvidia-smi の使用量）と RAM（process の最大 RSS・今の RSS）、手続き生成の memo の bytes。"""
    import resource
    import subprocess

    from vtrino_engine.routed import procedural as proc_mod

    dev = torch.device(device)
    smi = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=False)
    rss_now = 0
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    rss_now = int(line.split()[1]) * 1024
    except OSError:
        rss_now = -1
    gib = float(1 << 30)
    return {
        "vram_max_allocated_gib": round(torch.cuda.max_memory_allocated(dev) / gib, 3),
        "vram_max_reserved_gib": round(torch.cuda.max_memory_reserved(dev) / gib, 3),
        "vram_allocated_now_gib": round(torch.cuda.memory_allocated(dev) / gib, 3),
        "nvidia_smi_used_total_mib": smi.stdout.strip(),
        "ram_max_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / gib, 3),
        "ram_rss_now_gib": round(rss_now / gib, 3),
        "procedural_memo_gib": round(float(proc_mod.procedural_stats()["memo_bytes"]) / gib, 3),
    }


def _tier_stats(backend: Any) -> dict[str, Any]:
    """2 段 cache の観測（経路・段ごとの expert 数・選び直し・device の row の使用）。"""
    mirror = backend.dynamic_transfers()
    return {"route_counts": dict(backend.route_counts), "tier_counts": dict(backend.tier_counts),
            "tier_moves": dict(backend.tier_moves), "read_counts": dict(backend.read_counts),
            "device_rows": None if mirror is None else int(mirror.rows),
            "rows_in_use": None if mirror is None else int(mirror.rows_in_use())}


_LAUNCH_NAMES = ("cudaLaunchKernel", "cuLaunchKernel", "cuLaunchKernelEx", "cudaLaunchKernelExC", "cudaGraphLaunch",
                 "cudaMemcpyAsync", "cudaMemsetAsync")
# E-H12b: host が GPU を待つ API（host 同期の回数の代わりに数える）と、tensor の値の読出し（item 等）
_SYNC_NAMES = ("cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaEventSynchronize", "cudaMemcpy",
               "aten::_local_scalar_dense", "aten::item")


def _launch_counts(ka: Any) -> dict[str, int]:
    """profile の key_averages から、起動の API の呼出し回数を名前ごとに数える（kernel・graph・memcpy・memset）。

    kernel_total は kernel の起動（runtime と driver の API の和。Triton は driver の cuLaunchKernel 系を使う）。
    """
    counts = {name: 0 for name in _LAUNCH_NAMES}
    counts.update({name: 0 for name in _SYNC_NAMES})
    for r in ka:
        if r.key in counts:
            counts[r.key] += int(r.count)
    counts["kernel_total"] = sum(counts[n] for n in ("cudaLaunchKernel", "cuLaunchKernel", "cuLaunchKernelEx", "cudaLaunchKernelExC"))
    counts["host_sync_total"] = sum(counts[n] for n in ("cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaEventSynchronize",
                                                        "cudaMemcpy"))
    return counts


def stage_decode_steady(device: str) -> None:
    """定常 decode 1 token の時間と内訳（E-H8c）。turn の最初の decode（decode pool の切替えを含む）を除く。

    1 回の generate（prompt "hi"、greedy、max_tokens=STEPS+7）の decode の forward を、開始時刻で区切って測る:
    - decode の 0 番（turn の最初。decode pool の切替えと D1 の並べ替え・その読込みを含む）と 1 番（初回の kernel 準備）は除く。
    - 2〜STEPS+1 番: 包み無しの周期（forward の開始から次の forward の開始まで。sampling・flow を含む 1 token）。
    - STEPS+2 番: torch.profiler（CPU と CUDA）と注釈（record_function）で 1 周期を囲む（同期は足さない）。
    - STEPS+4 番: 注釈の前後で同期した 1 周期（GPU の完了を含めて label に帰属させる）。
    procedural の生成時間は周期ごとに別に出し、差し引いた値も出す。包みは値・呼出し順を変えない（token 列も出す）。
    環境変数: EA_REAL_ROOT（配布）、EA_FUSED（0/1、無指定は backend の既定＝CUDA は融合 on）、EA_STEPS（既定 5）、
    EA_BUDGET（動的 cache の slot 数、既定 480）、EA_GPU_SLOTS（2 段 cache の GPU 段、無指定は全 slot を device）。
    """
    if not device.startswith("cuda"):
        raise SystemExit("BLOCK decode_steady needs a cuda device")
    from torch.profiler import ProfilerActivity, profile

    from vtrino_engine.backends.base import Sampling
    from vtrino_engine.model import executor as executor_mod
    from vtrino_engine.routed import procedural as proc_mod

    fused = _env_flag("EA_FUSED", "1") if "EA_FUSED" in os.environ else None
    steps = int(os.environ.get("EA_STEPS", "5"))
    budget = int(os.environ.get("EA_BUDGET", "480"))
    greedy = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)
    msgs = [{"role": "user", "content": "hi"}]
    _reset_peaks(device)
    t0 = time.perf_counter()
    eng = _real_engine(device, fused=fused, budget=budget)
    created = time.perf_counter() - t0
    real_forward = executor_mod.Executor.forward
    marks: list[tuple[float, dict[str, float]]] = []  # decode の開始時刻・生成の累計
    ends: list[float] = []
    ann = _Annotator(device)
    profile_at, sync_at = steps + 2, steps + 4
    box: dict[str, Any] = {}

    def forward_wrapped(self: Any, tokens: tuple[int, ...], *, phase: Any, last_only: bool = False) -> Any:
        """decode の forward の開始時刻を記録し、指定の周期で profile／sync の区間を開閉する（値は変えない）。"""
        if phase != "decode":
            box["prefill_t0"] = time.perf_counter()
            res = real_forward(self, tokens, phase=phase, last_only=last_only)
            sync(device)
            box["prefill_s"] = time.perf_counter() - box["prefill_t0"]
            return res
        sync(device)
        idx = len(marks)
        if idx == profile_at + 1:  # profile の区間を閉じる（1 周期分）
            ann.mode = "off"
            box["prof"].__exit__(None, None, None)
            box["prof_table"] = ann.table()
        if idx == sync_at + 1:
            ann.mode = "off"
            box["sync_table"] = ann.table()
            ann.unwrap_all()
        marks.append((time.perf_counter(), proc_mod.procedural_stats()))
        if idx == profile_at:
            _install_annotations(ann, eng)
            prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False)
            prof.__enter__()
            box["prof"] = prof
            ann.reset()
            ann.mode = "profile"
        if idx == sync_at:
            ann.reset()
            ann.mode = "sync"
        res = real_forward(self, tokens, phase=phase, last_only=last_only)
        sync(device)
        ends.append(time.perf_counter())
        return res

    executor_mod.Executor.forward = forward_wrapped  # type: ignore[method-assign]
    try:
        t0 = time.perf_counter()
        result = eng.generate(msgs, sampling=greedy, max_tokens=steps + 7, stop=(), request_id="ds")
        gen_s = time.perf_counter() - t0
    finally:
        executor_mod.Executor.forward = real_forward  # type: ignore[method-assign]
        ann.mode = "off"
        ann.unwrap_all()
    if len(marks) < sync_at + 2 or "prof" not in box or "sync_table" not in box:
        raise SystemExit(f"BLOCK decode_steady stopped early (decode forwards {len(marks)}, finish {result.finish_reason})")
    rows = []
    for i in range(len(marks) - 1):
        g0, g1 = marks[i][1], marks[i + 1][1]
        gen = g1["generation_seconds"] - g0["generation_seconds"]
        rows.append({"step": i, "period_s": round(marks[i + 1][0] - marks[i][0], 4),
                     "forward_s": round(ends[i] - marks[i][0], 4), "generation_s": round(gen, 4),
                     "generated": int(g1["generated"] - g0["generated"]),
                     "period_minus_gen_s": round(marks[i + 1][0] - marks[i][0] - gen, 4)})
    steady = [r for r in rows if 2 <= r["step"] <= steps + 1]
    per = sorted(float(r["period_minus_gen_s"]) for r in steady)
    fwd = sorted(float(r["forward_s"]) - float(r["generation_s"]) for r in steady)
    ka = box["prof"].key_averages()
    total_dev = sum(float(getattr(r, "self_device_time_total", 0.0)) for r in ka) / 1000.0
    total_cpu = sum(float(r.self_cpu_time_total) for r in ka) / 1000.0
    by_cpu = sorted(ka, key=lambda r: -float(r.self_cpu_time_total))[:25]
    by_dev = sorted(ka, key=lambda r: -float(getattr(r, "self_device_time_total", 0.0)))[:15]
    top_cpu = [{"name": r.key, "count": int(r.count), "self_cpu_ms": round(r.self_cpu_time_total / 1e3, 2),
                "cpu_total_ms": round(r.cpu_time_total / 1e3, 2)} for r in by_cpu]
    top_dev = [{"name": r.key, "count": int(r.count),
                "self_device_ms": round(float(getattr(r, "self_device_time_total", 0.0)) / 1e3, 3)} for r in by_dev]
    out(
        "decode_steady", device=device, fused_routed=eng.backend.fused_routed, budget=budget, engine_create_s=round(created, 2),
        options=_h9_options(eng.backend), launches=_launch_counts(ka), tier=_tier_stats(eng.backend), memory=_memory_peaks(device),
        generate_s=round(gen_s, 2), prefill_s=round(float(box.get("prefill_s", 0.0)), 2), tokens=list(result.generated),
        steps=rows, steady_steps=[2, steps + 1], steady_period_minus_gen_s_sorted=per,
        steady_period_median_s=per[len(per) // 2], steady_forward_median_s=round(fwd[len(fwd) // 2], 4),
        profile_step=rows[profile_at], profile_annot=box["prof_table"],
        profiled_self_cpu_ms=round(total_cpu, 1), profiled_self_device_ms=round(total_dev, 1),
        top_cpu_ops=top_cpu, top_device_ops=top_dev,
        sync_step=rows[sync_at], sync_annot=box["sync_table"],
    )


STAGES["decode_steady"] = stage_decode_steady


class _AliasRows:
    """計測専用の device slot の置き場（物理 slot → 少ない実 row への別名）。shape は物理 slot 数を名乗る。

    row は expert ID % rows（同じ層の異なる expert は異なる row）。値は別の層の同じ ID の expert の bytes になりうるため、
    出力の値は意味を持たない（時間の計測専用。routing は合成の logits で決めるので値に依らない）。
    """

    def __init__(self, base: Tensor, slots: int) -> None:
        """実 row（base: rows × bytes の device uint8）と、名乗る物理 slot 数。"""
        self.base = base
        self.shape = (slots, int(base.shape[1]))
        self.row_of: dict[int, int] = {}

    def __getitem__(self, slot: int) -> Tensor:
        """slot の実 row（未登録の slot は BLOCK。読みは DeviceSlotMirror が発行済みの slot に限る）。"""
        row = self.row_of.get(int(slot))
        if row is None:
            raise SystemExit(f"BLOCK alias row is not assigned for slot {slot}")
        return self.base[row]


def _alias_stage_factory(device: str, rows: int, boxes: list[_AliasRows]) -> Any:
    """物理 slot を rows 個の実 row へ別名にする staging（TorchDeviceBackend の stage_factory）。pinned の host 行は 96。"""
    import numpy as np  # noqa: F401  # StagingRing が host の numpy 配列を要る

    from vtrino_engine.backends.cuda.staging import DEFAULT_STAGING_ROWS, CudaLane, Stage, StagingRing

    def factory(resident: Any) -> Any:
        dev = torch.device(device)
        nbytes = int(resident.expert_bytes)
        host_t = torch.empty((DEFAULT_STAGING_ROWS, nbytes), dtype=torch.uint8, pin_memory=True)
        alias = _AliasRows(torch.empty((rows, nbytes), dtype=torch.uint8, device=dev), int(resident.physical_slots))
        boxes.append(alias)
        lane = CudaLane(buffer=cast(Tensor, alias), host=host_t, device=dev)
        ring = StagingRing(host=host_t.numpy(), slots=int(resident.physical_slots), payload_bytes=nbytes, lane=lane)
        return Stage(ring=ring, lane=lane, pinned=True)

    return factory


def _windows(d: int, b: int) -> list[list[int]]:
    """B 個の token の top-10 の添字（0..d-1 の中の連続 10 個）。和集合がちょうど d 個になる並べ方。"""
    if not 10 <= d <= 10 * b:
        raise SystemExit(f"BLOCK distinct experts {d} is not constructible with block {b} (10 ≤ D ≤ 10·B)")
    if b == 1:
        return [list(range(10))]
    offs = [round(j * (d - 10) / (b - 1)) for j in range(b)]
    wins = [[o + k for k in range(10)] for o in offs]
    if len({i for w in wins for i in w}) != d:
        raise SystemExit(f"BLOCK window construction failed for D={d} B={b}")
    return wins


def stage_verify_block(device: str) -> None:
    """検証 block（forward_verify）の 1 step の時間を、1 層あたりの異なる expert 数 D と block B ごとに測る（E-H8c）。

    - 全 slot が GPU 段の現行経路（device slot ＋ 融合 kernel は EA_FUSED）。cache の容量は 48×75（全層で expert 0..74 を常駐）、
      予備は max_verify_block=8 の (16+48)×8。12GB に 48×75 の slot は載らないため、device の slot は expert ID % 128 の
      実 row へ別名にする（`_AliasRows`。計測専用。routed の kernel が読む row の数と bytes の量は D 個ぶんで本物と同じ）。
    - routing の入力（router の mask 前 logits）を層ごとに合成し、token j の top-10 を expert の連続窓にして和集合を D 個にする。
      全て常駐（hit）で、読込みは 0 件（定常の計算時間）。P2T の routing の式・plan・予備・commit は本物を通す。
    - 1 step = forward_verify（B token）＋ logits の host への取出し（採否の入力）＋ commit_verify(B)。各条件 warm 2・計測 5 の中央値。
      条件の間は executor の snapshot へ戻す（時間の外）。B=1・D=10 は同じ構成の decode 相当の参考。
    環境変数: EA_REAL_ROOT、EA_FUSED（既定 1）、EA_VB_REPS（既定 5）。
    E-H12b の追加: EA_VB_DMAX（常駐の expert 数／層、既定 75）、EA_VB_ALIAS（既定 1。0 は別名なしの本物の slot。device routing の
    計画は slot の buffer 全体を行として読むので別名と併用できない → device routing は EA_VB_ALIAS=0 が必要、併用は BLOCK）。
    device routing（EA_DEVICE_ROUTING）では合成 logits を `DeviceDynamicRouting.route_block_layer` の入力へ差し替える。
    routing の取出し（block_layers、host への読出し）は 1 回目（rep 0）だけで、時間の外（従来は毎 rep の時間の内）。
    EA_VB_PROFILE=1 は、各条件で計測の後にもう 1 回（時間の集計の外）を torch.profiler で囲み、起動・同期の API の回数を出す。
    """
    if not device.startswith("cuda"):
        raise SystemExit("BLOCK verify_block needs a cuda device")
    from vtrino_engine.backends.base import Sampling
    from vtrino_engine.backends.torch_device import device_slots as slots_mod
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
    from vtrino_engine.backends.torch_device.hybrid import HybridPolicy
    from vtrino_engine.engine import Engine, EngineConfig

    fused = _env_flag("EA_FUSED", "1")
    reps = int(os.environ.get("EA_VB_REPS", "5"))
    dmax, rows = int(os.environ.get("EA_VB_DMAX", "75")), 128
    alias = _env_flag("EA_VB_ALIAS", "1")
    profile_last = _env_flag("EA_VB_PROFILE", "0")  # E-H12b: 各条件の最後の 1 回を profile（起動・同期の回数、時間の集計の外）
    cases = [(1, 10)] + [(b, d) for b in (4, 8) for d in (10, 25, 40, 75) if d <= dmax]
    root, sha = _real_root()
    boxes: list[_AliasRows] = []
    orig_place = slots_mod.DeviceSlotMirror._place

    def place(self: Any, slot: int, layer: int, expert: int) -> None:
        """発行の前に、slot の実 row（expert ID % rows）を決める（計測専用の別名）。"""
        for box in boxes:
            box.row_of[int(slot)] = int(expert) % rows
        orig_place(self, slot, layer, expert)

    if alias:
        slots_mod.DeviceSlotMirror._place = place  # type: ignore[method-assign]
    try:
        stage_kw: dict[str, Any] = {"stage_factory": _alias_stage_factory(device, rows, boxes)} if alias else {}
        backend = TorchDeviceBackend(device, policy=HybridPolicy(device_min_tokens=1), fused_routed=fused,
                                     **stage_kw, **_h9_backend_kwargs())
        if backend.device_routing is not None and alias:  # E-H12d: 既定の device routing（CUDA graph あり）も同じ
            raise SystemExit("BLOCK verify_block with device routing needs EA_VB_ALIAS=0 (the device plan reads the whole slot "
                             "buffer); set EA_DEVICE_ROUTING=host for the aliased host-routing run")
        config = EngineConfig(speculative=None, p2t_budget_slots=48 * dmax, max_verify_block=8)
        t0 = time.perf_counter()
        eng = Engine.from_distribution(root, manifest_sha256=sha, config=config, backend=backend, procedural_routed=True)
        created = time.perf_counter() - t0
        greedy = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)
        t0 = time.perf_counter()
        res = eng.generate([{"role": "user", "content": "hi"}], sampling=greedy, max_tokens=3, stop=(), request_id="vb")
        gen_s = time.perf_counter() - t0
        conv = eng._conversation
        if conv is None:
            raise SystemExit("BLOCK verify_block: no conversation executor after generate")
        ex = conv.executor
        resident = eng.residency
        t0 = time.perf_counter()
        loaded = resident.pool_loader(None, tuple(tuple(range(dmax)) for _ in range(48)))  # 全層で expert 0..74 を常駐へ
        fill_s = time.perf_counter() - t0
        for layer in (0, 23, 47):
            if tuple(resident.resident_ids(layer)) != tuple(range(dmax)):
                raise SystemExit(f"BLOCK layer {layer} resident set is not 0..{dmax - 1}")
        dyn = eng.dynamic
        real_fn = dyn._block_route_fn
        synth: dict[str, Any] = {}

        def route_fn(inputs: Any, resident_ids: Any, used: Any, policy: Any, **kw: Any) -> Any:
            """router の logits を、その層の合成 logits に差し替えて本物の block_route へ渡す。"""
            layer = int(dyn._block.layers_done)
            return real_fn(synth["logits"][layer].to(inputs.device), resident_ids, used, policy, **kw)

        dyn._block_route_fn = route_fn
        from vtrino_engine.backends.torch_device.device_dynamic import DeviceDynamicRouting

        dev_routing = isinstance(dyn, DeviceDynamicRouting)
        if dev_routing:
            real_block = dyn.route_block_layer

            def dev_route_block(layer: int, inputs: Any) -> Any:
                """device routing の入力（router の logits）を合成 logits へ差し替える（routing の演算は本物）。"""
                return real_block(layer, synth["logits"][layer].to(inputs.device))

            dyn.route_block_layer = dev_route_block  # type: ignore[method-assign]
        # generate の後の executor の observer は終わった request の flow を指す。P2T の観測と同じ host への取出し
        # （層ごとの mask 前 logits を FP32 の numpy へ）だけを行う観測に替える（1 step の費用に含める）。
        from vtrino_engine.engine import _to_numpy_fp32

        ex.observer = lambda _layer, logits: _to_numpy_fp32(logits)
        snap = ex.snapshot()
        token = int(res.generated[-1])
        table: list[dict[str, Any]] = []
        for b, d in cases:
            if d > 10 * b:  # B token の top-10 の和集合は最大 10·B（B=4 で 75 は作れない）。表には構成不能として残す
                table.append({"block": b, "distinct_target": d, "constructible": False,
                              "reason": f"top-10 の和集合は最大 {10 * b}"})
                continue
            wins = _windows(d, b)
            base = torch.full((b, 512), -4.0)
            for j, w in enumerate(wins):
                for rank, idx in enumerate(w):
                    base[j, idx] = 6.0 - 0.05 * rank
            synth["logits"] = [base.clone() for _ in range(48)]
            times: list[float] = []
            fwd_times: list[float] = []
            distinct: list[int] = []
            loads = 0
            launch_counts: dict[str, int] | None = None
            for rep in range(2 + reps + int(profile_last)):
                ex.restore(snap)
                sync(device)
                prof_cm: Any = None
                if profile_last and rep == 2 + reps:  # E-H12b: 計測の後の 1 回（時間の集計の外）だけ起動・同期の回数を数える
                    from torch.profiler import ProfilerActivity, profile

                    prof_cm = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False)
                    prof_cm.__enter__()
                t0 = time.perf_counter()
                step = ex._verify_redoable((token,) * b, last_only=False, snap=None)
                sync(device)
                t1 = time.perf_counter()
                _ = cast(Any, step.logits).double().cpu()
                if rep == 0:
                    t_skip = time.perf_counter()
                    routes = dict(dyn.block_layers())  # 検査用の取出し（時間の外）
                    t0 += time.perf_counter() - t_skip
                ex.commit_verify(b)
                sync(device)
                t2 = time.perf_counter()
                if prof_cm is not None:
                    prof_cm.__exit__(None, None, None)
                    launch_counts = _launch_counts(prof_cm.key_averages())
                elif rep >= 2:
                    times.append(t2 - t0)
                    fwd_times.append(t1 - t0)
                if rep == 0:
                    distinct = [len({int(e) for e in r.ids.reshape(-1).tolist()}) for _, r in sorted(routes.items())]
                    loads = sum(len(r.loads) for r in routes.values())
            times.sort()
            fwd_times.sort()
            table.append({"block": b, "distinct_target": d, "distinct_min": min(distinct), "distinct_max": max(distinct),
                          "loads": loads, "step_median_s": round(times[len(times) // 2], 4),
                          "forward_verify_median_s": round(fwd_times[len(fwd_times) // 2], 4),
                          "step_sorted_s": [round(v, 4) for v in times], "launches_last_rep": launch_counts})
            print(json.dumps({"progress": table[-1]}), file=sys.stderr, flush=True)
        dyn._block_route_fn = real_fn
        if dev_routing:
            dyn.route_block_layer = real_block  # type: ignore[method-assign]
        ex.restore(snap)
    finally:
        slots_mod.DeviceSlotMirror._place = orig_place  # type: ignore[method-assign]
    out("verify_block", device=device, fused_routed=fused, options=_h9_options(backend), budget=48 * dmax,
        alias_rows=rows if alias else None, reps=reps,
        engine_create_s=round(created, 2), generate_s=round(gen_s, 2), fill_loaded=loaded, fill_s=round(fill_s, 2),
        tokens=list(res.generated), table=table,
        note="device slot は expert ID % 128 の実 row へ別名（計測専用、値は無意味）。全 hit・読込み 0。1 step = forward_verify＋logits の host 取出し＋commit。")


STAGES["verify_block"] = stage_verify_block


# --- E-H12c: 同じ process の中で host の routing と device の routing（graph）を交互に測る ------------------------------

ALT_MODES = ("host", "optimistic", "check", "optimistic_eager")


def _alt_modes() -> list[str]:
    """交互に測る経路（EA_ALT_MODES、既定 host,optimistic,check）。optimistic_eager は E-H12b の eager の device routing（比較用）。"""
    modes = [m for m in os.environ.get("EA_ALT_MODES", "host,optimistic,check").split(",") if m]
    bad = [m for m in modes if m not in ALT_MODES]
    if bad or len(set(modes)) != len(modes) or len(modes) < 2:
        raise SystemExit(f"BLOCK EA_ALT_MODES must be 2+ distinct names of {ALT_MODES}: {modes!r}")
    return modes


class _RouteSwitch:
    """1 つの Engine の executor の動的 cache を、host の routing（reference の DynamicRouting）と device の routing（Engine が作った
    `DeviceDynamicRouting`、方式と graph の有無を切替え）の間で切り替える。置き場（DynamicResident）・device slot は共有する。

    切替えの時の写し（host の並びを device へ・device の並びを host へ）は時間の外で済ませる（`use` の中）。
    """

    def __init__(self, eng: Any, ex: Any) -> None:
        from vtrino_engine.backends.reference.dynamic_runtime import DynamicRouting
        from vtrino_engine.backends.torch_device.device_dynamic import DeviceDynamicRouting

        dev = eng.dynamic
        if not isinstance(dev, DeviceDynamicRouting):
            raise SystemExit("BLOCK the alternating stages need an Engine built with device routing")
        backend = eng.backend
        self.ex, self.dev, self.backend = ex, dev, backend
        self.host = DynamicRouting(dev.resident, dev.policy, expert_bytes=dev.expert_bytes, overlap=dev.overlap_mode,
                                   transfers=backend.dynamic_transfers(), reads=None)
        self.host.start_request()
        self.graphs = backend._graphs
        self.plan_fn = backend._graph_plan if (backend.fused_routed and backend.dynamic_transfers() is not None) else None
        # E-H13 (2): 2 段 cache は段の数を check の読出しに載せる（optimistic は 2 段 cache と組めない）
        self.tiers = backend.gpu_segment() is not None and self.plan_fn is not None
        if self.graphs is None:
            raise SystemExit("BLOCK the alternating stages need CUDA graphs on the backend (EA_GRAPH must not be 0)")

    def use(self, mode: str) -> None:
        """mode の経路へ切り替え、置き場の並びの写しを済ませる（時間の外）。"""
        res = self.dev.resident
        if mode == "host":
            self.ex.dynamic = self.host
            res._fresh()  # device が先に進めた並び（全 hit の touch）を host へ戻す
            return
        if self.tiers and mode != "check":
            raise SystemExit(f"BLOCK the two-tier cache alternates host and check only: {mode!r}")
        self.dev.miss_mode = "check" if mode == "check" else "optimistic"
        if mode == "optimistic_eager":
            self.dev.attach(graphs=None, plan_fn=None)
        else:
            self.dev.attach(graphs=self.graphs, plan_fn=self.plan_fn, tiers=self.tiers)
        self.ex.dynamic = self.dev
        self.dev._push_if_changed()  # host が変えた並び・常駐・slot を device へ写す

    def counters(self) -> dict[str, Any]:
        """device routing と backend の累計の観測（差分を取る元）。"""
        d, b = self.dev, self.backend
        return {"redos": int(d.redos), "graph_steps": int(d.route_steps["graph"]), "eager_steps": int(d.route_steps["eager"]),
                "planned": int(b.planned_routed_calls), "graph_planned": int(b.graph_planned_calls),
                "graph_replays": int(self.graphs.stats["replays"]) if self.graphs is not None else 0,
                "layer_checks": int(d.host_reads["layer_checks"]),
                "two_tier_device_plans": int(b.two_tier_plans["device"]), "two_tier_host_plans": int(b.two_tier_plans["host"]),
                "tier_gpu": int(b.tier_counts["gpu"]), "tier_ram": int(b.tier_counts["ram"])}


def _alt_engine(device: str, *, budget: int | None, max_verify_block: int | None, gpu_slots: int | None = None) -> Any:
    """交互測定の Engine（device routing は optimistic で作り、方式は `_RouteSwitch` が切り替える）。

    E-H13 (2): 2 段 cache（gpu_slots、または EA_GPU_SLOTS）は check で作る（optimistic は 2 段 cache と組めない）。budget None は
    配布の既定（5,500）。
    """
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
    from vtrino_engine.backends.torch_device.hybrid import HybridPolicy
    from vtrino_engine.engine import Engine, EngineConfig

    root, sha = _real_root()
    kwargs = _h9_backend_kwargs()
    if gpu_slots is not None:
        kwargs["gpu_slots"] = gpu_slots
    kwargs["device_routing"] = "check" if kwargs.get("gpu_slots") is not None else "optimistic"
    backend = TorchDeviceBackend(device, policy=HybridPolicy(device_min_tokens=1), **kwargs)
    kw: dict[str, Any] = {"speculative": None}
    if budget is not None:
        kw["p2t_budget_slots"] = budget
    if max_verify_block is not None:
        kw["max_verify_block"] = max_verify_block
    return Engine.from_distribution(root, manifest_sha256=sha, config=EngineConfig(**kw), backend=backend, procedural_routed=True)


def _rotated(modes: list[str], r: int) -> list[str]:
    """round r の順（経路の順を毎 round ずらす。先に走る経路の有利・不利を均す）。"""
    k = r % len(modes)
    return modes[k:] + modes[:k]


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    s = sorted(values)
    return round(s[len(s) // 2], 4)


def _profiled(device: str, fn: Any) -> dict[str, int]:
    """fn を torch.profiler で 1 回囲み、起動・同期の API の回数を返す（時間の集計の外）。"""
    from torch.profiler import ProfilerActivity, profile

    sync(device)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as prof:
        fn()
        sync(device)
    return _launch_counts(prof.key_averages())


def stage_alt_verify(device: str) -> None:
    """E-H12c: 検証 block（全 hit・読込み 0）の 1 step を、同じ process の中で経路を交互に替えて測る（verify_block と同じ 1 step）。

    - Engine は 1 つ（device routing は optimistic で作る）。経路は `_RouteSwitch` で切り替える: host（reference の DynamicRouting、
      host の計画の融合 routed）、optimistic・check（device routing、層ごとの graph、計画も graph の中）、optimistic_eager（比較用）。
    - cache は 48×D_MAX（別名なしの本物の slot、既定 25）で、全層の expert 0..D_MAX−1 を常駐にする。routing の入力（router の mask 前
      logits）は層ごとの合成（verify_block と同じ窓）で、device に先に置く（時間の中に host→device の copy を入れない）。
    - 1 step = forward_verify（B token）＋ logits の host 取出し ＋ commit_verify(B)。step の前に executor の snapshot へ戻し、経路の
      切替えの写しを済ませる（時間の外）。round ごとに経路の順をずらす。warm EA_ALT_WARM（既定 2）round を捨て、EA_ALT_ROUNDS
      （既定 7）round の中央値。経路の間で logits が bit 一致するかも見る（max_logit_diff、同じ round の最初の経路との差）。
    環境変数: EA_REAL_ROOT、EA_VB_DMAX（既定 25）、EA_ALT_MODES、EA_ALT_ROUNDS、EA_ALT_WARM、EA_ALT_PROFILE（1 で経路ごとに 1 回 profile）。
    """
    if not device.startswith("cuda"):
        raise SystemExit("BLOCK alt_verify needs a cuda device")
    from vtrino_engine.backends.base import Sampling
    from vtrino_engine.engine import _to_numpy_fp32

    modes = _alt_modes()
    dmax = int(os.environ.get("EA_VB_DMAX", "25"))
    rounds, warm = int(os.environ.get("EA_ALT_ROUNDS", "7")), int(os.environ.get("EA_ALT_WARM", "2"))
    profile_on = _env_flag("EA_ALT_PROFILE", "0")
    cases = [(b, d) for b, d in ((1, 10), (4, 10), (4, 25), (8, 10), (8, 25)) if d <= dmax and d <= 10 * b]
    _reset_peaks(device)
    t0 = time.perf_counter()
    eng = _alt_engine(device, budget=48 * dmax, max_verify_block=8)
    created = time.perf_counter() - t0
    greedy = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)
    res = eng.generate([{"role": "user", "content": "hi"}], sampling=greedy, max_tokens=3, stop=(), request_id="alt")
    conv = eng._conversation
    if conv is None:
        raise SystemExit("BLOCK alt_verify: no conversation executor after generate")
    ex = conv.executor
    resident = eng.residency
    resident.pool_loader(None, tuple(tuple(range(dmax)) for _ in range(48)))  # 全層で expert 0..D_MAX−1 を常駐へ
    for layer in (0, 23, 47):
        if tuple(resident.resident_ids(layer)) != tuple(range(dmax)):
            raise SystemExit(f"BLOCK layer {layer} resident set is not 0..{dmax - 1}")
    sw = _RouteSwitch(eng, ex)
    synth: dict[str, Any] = {}
    real_host_fn = sw.host._block_route_fn

    def host_route_fn(inputs: Any, resident_ids: Any, used: Any, policy: Any, **kw: Any) -> Any:
        """host の routing の入力を、その層の合成 logits（device に置いたもの）に差し替える（routing の演算は本物）。"""
        return real_host_fn(synth["logits"][int(sw.host._block.layers_done)], resident_ids, used, policy, **kw)

    sw.host._block_route_fn = host_route_fn
    real_dev_block = sw.dev.route_block_layer

    def dev_route_block(layer: int, inputs: Any) -> Any:
        """device の routing の入力を合成 logits へ差し替える（routing の演算は本物）。"""
        del inputs
        return real_dev_block(layer, synth["logits"][layer])

    sw.dev.route_block_layer = dev_route_block  # type: ignore[method-assign]
    ex.observer = lambda _layer, logits: _to_numpy_fp32(logits)
    snap = ex.snapshot()
    token = int(res.generated[-1])
    table: list[dict[str, Any]] = []
    try:
        for b, d in cases:
            wins = _windows(d, b)
            base = torch.full((b, 512), -4.0)
            for j, w in enumerate(wins):
                for rank, idx in enumerate(w):
                    base[j, idx] = 6.0 - 0.05 * rank
            synth["logits"] = [base.clone().to(device) for _ in range(48)]
            times: dict[str, list[float]] = {m: [] for m in modes}
            fwd: dict[str, list[float]] = {m: [] for m in modes}
            diffs: dict[str, float] = {m: 0.0 for m in modes}
            spent: dict[str, dict[str, int]] = {m: dict.fromkeys(sw.counters(), 0) for m in modes}

            def one(mode: str, *, b: int = b, spent: dict[str, dict[str, int]] = spent) -> tuple[float, float, Any]:
                ex.restore(snap)
                sw.use(mode)
                sync(device)
                c0 = sw.counters()
                t_a = time.perf_counter()
                step = ex._verify_redoable((token,) * b, last_only=False, snap=None)
                sync(device)
                t_b = time.perf_counter()
                rows = cast(Any, step.logits).float().cpu()
                ex.commit_verify(b)
                sync(device)
                t_c = time.perf_counter()
                c1 = sw.counters()
                for k in c0:
                    spent[mode][k] += c1[k] - c0[k]
                return t_c - t_a, t_b - t_a, rows

            for r in range(warm + rounds):
                first: Any = None
                for mode in _rotated(modes, r):
                    total, fwd_s, rows = one(mode)
                    if first is None:
                        first = rows
                    else:
                        diffs[mode] = max(diffs[mode], float((rows - first).abs().max()))
                    if r >= warm:
                        times[mode].append(total)
                        fwd[mode].append(fwd_s)
            launches: dict[str, Any] = {}
            if profile_on:
                for mode in modes:
                    launches[mode] = _profiled(device, lambda mode=mode: one(mode))
            row: dict[str, Any] = {"block": b, "distinct_target": d, "rounds": rounds}
            for mode in modes:
                row[mode] = {"step_median_s": _median(times[mode]), "forward_median_s": _median(fwd[mode]),
                             "step_sorted_s": [round(v, 4) for v in sorted(times[mode])], "max_logit_diff": diffs[mode],
                             "counters_total": spent[mode], "launches": launches.get(mode)}
            host_med = row["host"]["step_median_s"] if "host" in modes else None
            if host_med:
                row["ratio_to_host"] = {m: round(float(row[m]["step_median_s"]) / host_med, 3) for m in modes if m != "host"}
            table.append(row)
            print(json.dumps({"progress": {k: v for k, v in row.items() if k in ("block", "distinct_target", "ratio_to_host")} | {
                m: row[m]["step_median_s"] for m in modes}}), file=sys.stderr, flush=True)
    finally:
        sw.host._block_route_fn = real_host_fn
        sw.dev.route_block_layer = real_dev_block  # type: ignore[method-assign]
    out("alt_verify", device=device, modes=modes, budget=48 * dmax, engine_create_s=round(created, 2), tokens=list(res.generated),
        options=_h9_options(eng.backend), table=table, memory=_memory_peaks(device),
        note="同じ process・同じ Engine で経路を交互に替えた 1 step（forward_verify＋logits 取出し＋commit）。全 hit・読込み 0。")


STAGES["alt_verify"] = stage_alt_verify


class _QSASwitch:
    """E-H14: 1 つの Engine の QSA の経路を、常駐 buffer の経路（resident）と今の経路（reference、参照の式）の間で切り替える。

    状態の形の写し（view → 参照の形の値、参照の形 → buffer）は時間の外で済ませる（`use` の中）。
    """

    MODES = ("qsa_reference", "qsa_resident")

    def __init__(self, backend: Any, ex: Any) -> None:
        if getattr(backend, "_qsa", None) is None:
            raise SystemExit("BLOCK alt_qsa needs the resident QSA path on the backend (EA_QSA must not be reference)")
        self.backend, self.ex, self.res = backend, ex, backend._qsa
        self.layers = [layer for layer in range(ex.cfg.layers) if ex.cfg.is_qsa(layer)]

    def use(self, mode: str) -> None:
        """mode の経路へ切り替え、executor の状態を経路の形へ写す（時間の外）。"""
        from vtrino_engine.backends.torch_device.qsa_resident import QSAView

        st, b = self.ex.state, self.backend
        if mode == "qsa_reference":
            for key in [k for k, v in st.data.items() if isinstance(v, QSAView)]:
                view = st.data.pop(key)
                st.data.update(self.res.release_entries(view, int(key.split(".")[1])))
            b._qsa, b.qsa_path = None, "reference"
            return
        if mode != "qsa_resident":
            raise SystemExit(f"BLOCK alt_qsa modes are {self.MODES}: {mode!r}")
        b._qsa, b.qsa_path = self.res, "resident"
        for layer in self.layers:
            self.res.view(st, layer, self.ex.cfg)


def stage_alt_qsa(device: str) -> None:
    """E-H14: 検証 block（全 hit・読込み 0、routing は device check）の 1 step を、同じ process の中で QSA の経路を交互に替えて測る。

    - 経路: qsa_reference（今の経路: 参照の qsa_index・kv_append と qsa_attention_heads）と qsa_resident（E-H14 の常駐 buffer）。
      同じ値になるはずなので、logits の差（max_logit_diff）が 0.0 であることも見る。
    - 文脈の長さは prompt の繰返し（EA_QSA_REPEAT、既定 0 は "hi"）。prefill は常駐の経路で流す（今の経路は 0.1 s/token と遅い）。
    - 1 step の作り・合成の routing の入力・round の数え方は alt_verify と同じ。EA_ALT_PROFILE=1 で経路ごとに 1 回 profile
      （起動・graph の再生・host 同期の API の回数）。
    環境変数: EA_REAL_ROOT、EA_VB_DMAX（既定 25）、EA_QSA_REPEAT、EA_QSA_BLOCKS（既定 1,4,8）、EA_ALT_ROUNDS、EA_ALT_WARM、EA_ALT_PROFILE。
    """
    if not device.startswith("cuda"):
        raise SystemExit("BLOCK alt_qsa needs a cuda device")
    from vtrino_engine.backends.base import Sampling
    from vtrino_engine.engine import _to_numpy_fp32

    modes: list[str] = list(_QSASwitch.MODES)
    dmax = int(os.environ.get("EA_VB_DMAX", "25"))
    rounds, warm = int(os.environ.get("EA_ALT_ROUNDS", "7")), int(os.environ.get("EA_ALT_WARM", "2"))
    profile_on = _env_flag("EA_ALT_PROFILE", "0")
    repeat = int(os.environ.get("EA_QSA_REPEAT", "0"))
    blocks = [int(v) for v in os.environ.get("EA_QSA_BLOCKS", "1,4,8").split(",") if v]
    _reset_peaks(device)
    t0 = time.perf_counter()
    eng = _alt_engine(device, budget=48 * dmax, max_verify_block=8)
    created = time.perf_counter() - t0
    greedy = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)
    content = "hi" if repeat == 0 else " ".join(["alpha beta gamma delta"] * repeat)
    t1 = time.perf_counter()
    res = eng.generate([{"role": "user", "content": content}], sampling=greedy, max_tokens=3, stop=(), request_id="alt_qsa")
    prefill_s = time.perf_counter() - t1
    conv = eng._conversation
    if conv is None:
        raise SystemExit("BLOCK alt_qsa: no conversation executor after generate")
    ex = conv.executor
    eng.residency.pool_loader(None, tuple(tuple(range(dmax)) for _ in range(48)))
    sw = _RouteSwitch(eng, ex)
    qsw = _QSASwitch(eng.backend, ex)
    synth: dict[str, Any] = {}
    real_dev_block = sw.dev.route_block_layer

    def dev_route_block(layer: int, inputs: Any) -> Any:
        """device の routing の入力を合成 logits へ差し替える（routing の演算は本物）。"""
        del inputs
        return real_dev_block(layer, synth["logits"][layer])

    sw.dev.route_block_layer = dev_route_block  # type: ignore[method-assign]
    ex.observer = lambda _layer, logits: _to_numpy_fp32(logits)
    snap = ex.snapshot()
    token = int(res.generated[-1])
    table: list[dict[str, Any]] = []
    try:
        for b in blocks:
            d = min(10 * b, 10)
            wins = _windows(d, b)
            base = torch.full((b, 512), -4.0)
            for j, w in enumerate(wins):
                for rank, idx in enumerate(w):
                    base[j, idx] = 6.0 - 0.05 * rank
            synth["logits"] = [base.clone().to(device) for _ in range(48)]
            times: dict[str, list[float]] = {m: [] for m in modes}
            diffs: dict[str, float] = {m: 0.0 for m in modes}

            def one(mode: str, *, b: int = b) -> tuple[float, Any]:
                ex.restore(snap)
                qsw.use(mode)
                sw.use("check")
                sync(device)
                t_a = time.perf_counter()
                step = ex._verify_redoable((token,) * b, last_only=False, snap=None)
                rows = cast(Any, step.logits).float().cpu()
                ex.commit_verify(b)
                sync(device)
                return time.perf_counter() - t_a, rows

            for r in range(warm + rounds):
                first: Any = None
                for mode in _rotated(modes, r):
                    total, rows = one(mode)
                    if first is None:
                        first = rows
                    else:
                        diffs[mode] = max(diffs[mode], float((rows - first).abs().max()))
                    if r >= warm:
                        times[mode].append(total)
            launches: dict[str, Any] = {}
            if profile_on:
                for mode in modes:
                    launches[mode] = _profiled(device, lambda mode=mode: one(mode))
            row: dict[str, Any] = {"block": b, "distinct_target": d, "rounds": rounds}
            for mode in modes:
                row[mode] = {"step_median_s": _median(times[mode]), "step_sorted_s": [round(v, 4) for v in sorted(times[mode])],
                             "max_logit_diff": diffs[mode], "launches": launches.get(mode)}
            ref_med = row["qsa_reference"]["step_median_s"]
            if ref_med:
                row["ratio_resident_to_reference"] = round(float(row["qsa_resident"]["step_median_s"]) / ref_med, 3)
            table.append(row)
            print(json.dumps({"progress": {"block": b, "ratio": row.get("ratio_resident_to_reference"),
                                           **{m: row[m]["step_median_s"] for m in modes}}}), file=sys.stderr, flush=True)
    finally:
        sw.dev.route_block_layer = real_dev_block  # type: ignore[method-assign]
        qsw.use("qsa_resident")
    out("alt_qsa", device=device, context=int(ex.position), prefill_s=round(prefill_s, 2), engine_create_s=round(created, 2),
        tokens=list(res.generated), options=_h9_options(eng.backend), qsa_stats=dict(qsw.res.stats), table=table,
        memory=_memory_peaks(device),
        note="同じ process・同じ Engine で QSA の経路を交互に替えた 1 step（forward_verify＋logits 取出し＋commit）。全 hit・読込み 0。")


STAGES["alt_qsa"] = stage_alt_qsa


def stage_alt_decode(device: str) -> None:
    """E-H12c: 読込みのある decode（decode_steady と同じ構成: budget EA_BUDGET 既定 480・prompt "hi"）の 1 token を、同じ process の
    中で経路を token ごとに交互に替えて測る。

    - generate（3 token）の後、executor の decode forward（`forward(phase=decode)` ＝ B=1 の検証 block）と greedy の argmax（host への
      読出し）を 1 token とし、token ごとに経路を替える（round ごとに順をずらす）。どの経路も同じ値なので token 列は経路に依らない。
    - 手続き生成の時間（procedural_stats の generation_seconds の差分）を引いた値（period_minus_gen）の中央値を経路ごとに出す
      （decode_steady と同じ差引き）。warm EA_ALT_WARM round を捨てる。optimistic のやり直しの回数も経路ごとに数える。
    環境変数: EA_REAL_ROOT、EA_BUDGET（既定 480）、EA_ALT_MODES、EA_ALT_ROUNDS（既定 7）、EA_ALT_WARM（既定 2）、EA_ALT_PROFILE。
    """
    if not device.startswith("cuda"):
        raise SystemExit("BLOCK alt_decode needs a cuda device")
    from vtrino_engine.backends.base import Sampling
    from vtrino_engine.engine import _to_numpy_fp32
    from vtrino_engine.routed import procedural as proc_mod

    modes = _alt_modes()
    budget = int(os.environ.get("EA_BUDGET", "480"))
    rounds, warm = int(os.environ.get("EA_ALT_ROUNDS", "7")), int(os.environ.get("EA_ALT_WARM", "2"))
    profile_on = _env_flag("EA_ALT_PROFILE", "0")
    _reset_peaks(device)
    t0 = time.perf_counter()
    eng = _alt_engine(device, budget=budget, max_verify_block=None)
    created = time.perf_counter() - t0
    greedy = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)
    res = eng.generate([{"role": "user", "content": "hi"}], sampling=greedy, max_tokens=3, stop=(), request_id="altd")
    conv = eng._conversation
    if conv is None:
        raise SystemExit("BLOCK alt_decode: no conversation executor after generate")
    ex = conv.executor
    sw = _RouteSwitch(eng, ex)
    ex.observer = lambda _layer, logits: _to_numpy_fp32(logits)
    token = int(res.generated[-1])
    times: dict[str, list[float]] = {m: [] for m in modes}
    raw: dict[str, list[float]] = {m: [] for m in modes}
    spent: dict[str, dict[str, int]] = {m: dict.fromkeys(sw.counters(), 0) for m in modes}
    tokens: list[int] = []

    def one(mode: str) -> tuple[float, float]:
        nonlocal token
        sw.use(mode)
        sync(device)
        c0 = sw.counters()
        g0 = float(proc_mod.procedural_stats()["generation_seconds"])
        t_a = time.perf_counter()
        step = ex.forward((token,), phase="decode", last_only=True)
        token = int(torch.argmax(cast(Any, step.logits)[-1]))
        sync(device)
        t_b = time.perf_counter()
        g1 = float(proc_mod.procedural_stats()["generation_seconds"])
        c1 = sw.counters()
        for k in c0:
            spent[mode][k] += c1[k] - c0[k]
        tokens.append(token)
        return t_b - t_a - (g1 - g0), t_b - t_a

    for r in range(warm + rounds):
        for mode in _rotated(modes, r):
            net, total = one(mode)
            if r >= warm:
                times[mode].append(net)
                raw[mode].append(total)
    launches: dict[str, Any] = {}
    if profile_on:
        for mode in modes:
            launches[mode] = _profiled(device, lambda mode=mode: one(mode))
    table = {m: {"period_minus_gen_median_s": _median(times[m]), "period_median_s": _median(raw[m]),
                 "sorted_minus_gen_s": [round(v, 4) for v in sorted(times[m])], "counters_total": spent[m],
                 "launches": launches.get(m)} for m in modes}
    ratio = None
    if "host" in modes and table["host"]["period_minus_gen_median_s"]:
        h = float(cast(float, table["host"]["period_minus_gen_median_s"]))
        ratio = {m: round(float(cast(float, table[m]["period_minus_gen_median_s"])) / h, 3) for m in modes if m != "host"}
    out("alt_decode", device=device, modes=modes, budget=budget, rounds=rounds, warm=warm, engine_create_s=round(created, 2),
        generated=list(res.generated), tokens=tokens, options=_h9_options(eng.backend), table=table, ratio_to_host=ratio,
        memory=_memory_peaks(device),
        note="同じ process・同じ Engine で token ごとに経路を交互に替えた decode 1 token（forward＋argmax）。手続き生成の時間を引く。")


STAGES["alt_decode"] = stage_alt_decode

# --- E-H10: 12GB 構成の 2 段 cache の end-to-end（GPU 段 1,040、合成配布） -------------------------------------------


def _segment_utility(layers: int, experts: int, *, used: int, frac: float, resident: int) -> np.ndarray:
    """GPU 段の選択の有用度（計測用）。各層の使う expert 0..used-1 のうち、ID の 1 の位 < round(10·frac) を最上位にする。

    使う expert の窓（連続 10 個）は、どの窓も 1 の位が 0..9 を 1 個ずつ含むので、token の routed の hit 率は frac になる
    （容量が足りる限り）。残りの容量は、使わない常駐 expert（used..resident-1）で埋める（実際の turn と同じく段は満杯）。
    """
    util = np.zeros((layers, experts), dtype=np.float64)
    k = round(10 * frac)
    for e in range(resident):
        hot = e < used and (e % 10) < k
        util[:, e] = 2.0 if hot else (1.0 if e >= used else 0.0)
    return util


def stage_two_tier_12gb(device: str) -> None:
    """12GB 構成（nvidia-24gb-12gb）の 2 段 cache の end-to-end（E-H10）。

    - backend は CUDA の既定（FLA・融合 HC・graph・融合 routed）＋ gpu_slots（EA_TT_GPU_SLOTS、既定 1,040）。動的 cache は
      既定の 5,500 slot、予備は max_verify_block=8。RAM 段は C kernel（ram_tier_kernel=native）。
    - 1) 実 generate（prompt "hi"、greedy、3 token）: prefill は two_tier_staged、decode は two_tier。D1 による GPU 段の選択の
      実際の hit 率を出す。
    - 2) 全層で expert 0..74 を常駐にし、routing の入力を合成（verify_block と同じ窓）して、GPU 段を割合 frac で選ぶ
      （`_segment_utility`）。decode 相当（B=1・D=10）と検証 block（B=4・8 × D=10・25・40）の 1 step の時間（warm 2・計測 5 の
      中央値）と、同期つき注釈の内訳（GPU 段の融合・RAM 段の C kernel・combine 等。同期で CPU と GPU の重なりは消える）。
    - VRAM（torch の peak・nvidia-smi）・RAM（最大 RSS）の peak を出す。
    環境変数: EA_REAL_ROOT、EA_TT_GPU_SLOTS（既定 1040）、EA_TT_FRACS（既定 "0,0.2,0.5,1"）、EA_VB_REPS（既定 5）、
    EA_TT_CASES（既定 "1x10,4x10,4x25,4x40,8x10,8x25,8x40"）。
    """
    if not device.startswith("cuda"):
        raise SystemExit("BLOCK two_tier_12gb needs a cuda device")
    from vtrino_engine.backends.base import Sampling
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
    from vtrino_engine.engine import Engine, EngineConfig, _to_numpy_fp32

    gpu_slots = int(os.environ.get("EA_TT_GPU_SLOTS", "1040"))
    fracs = [float(v) for v in os.environ.get("EA_TT_FRACS", "0,0.2,0.5,1").split(",")]
    reps = int(os.environ.get("EA_VB_REPS", "5"))
    cases = [tuple(int(p) for p in c.split("x")) for c in os.environ.get("EA_TT_CASES", "1x10,4x10,4x25,4x40,8x10,8x25,8x40").split(",")]
    dmax = 75
    root, sha = _real_root()
    _reset_peaks(device)
    t0 = time.perf_counter()
    # E-H13 (2): 2 段 cache の既定は CUDA graph ありで device routing（check）になった。この段の合成 logits の差し替えは host の
    # routing の口（`_block_route_fn`）なので、E-H10 の基準として host routing を明示する（device routing との比較は alt_two_tier）
    backend = TorchDeviceBackend(device, gpu_slots=gpu_slots, device_routing="host")
    config = EngineConfig(speculative=None, max_verify_block=8)
    eng = Engine.from_distribution(root, manifest_sha256=sha, config=config, backend=backend, procedural_routed=True)
    created = time.perf_counter() - t0
    mem_created = _memory_peaks(device)
    greedy = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)
    t0 = time.perf_counter()
    res = eng.generate([{"role": "user", "content": "hi"}], sampling=greedy, max_tokens=3, stop=(), request_id="tt")
    gen_s = time.perf_counter() - t0
    natural = _tier_stats(backend)
    mem_generate = _memory_peaks(device)
    print(json.dumps({"progress": {"generate_s": round(gen_s, 2), "tier": natural, "memory": mem_generate}}), file=sys.stderr, flush=True)
    conv = eng._conversation
    if conv is None:
        raise SystemExit("BLOCK two_tier_12gb: no conversation executor after generate")
    ex = conv.executor
    resident = eng.residency
    t0 = time.perf_counter()
    loaded = resident.pool_loader(None, tuple(tuple(range(dmax)) for _ in range(48)))
    fill_s = time.perf_counter() - t0
    for layer in (0, 23, 47):
        if not set(range(dmax)) <= set(resident.resident_ids(layer)):
            raise SystemExit(f"BLOCK layer {layer} resident set does not contain 0..{dmax - 1}")
    dyn = eng.dynamic
    real_fn = dyn._block_route_fn
    synth: dict[str, Any] = {}

    def route_fn(inputs: Any, resident_ids: Any, used: Any, policy: Any, **kw: Any) -> Any:
        """router の logits を、その層の合成 logits に差し替えて本物の block_route へ渡す。"""
        layer = int(dyn._block.layers_done)
        return real_fn(synth["logits"][layer].to(inputs.device), resident_ids, used, policy, **kw)

    dyn._block_route_fn = route_fn
    ex.observer = lambda _layer, logits: _to_numpy_fp32(logits)
    snap = ex.snapshot()
    token = int(res.generated[-1])
    ann = _Annotator(device)
    table: list[dict[str, Any]] = []
    breakdown: list[dict[str, Any]] = []
    try:
        for frac in fracs:
            for b, d in cases:
                if d > 10 * b:
                    table.append({"frac": frac, "block": b, "distinct_target": d, "constructible": False})
                    continue
                wins = _windows(d, b)
                base = torch.full((b, 512), -4.0)
                for j, w in enumerate(wins):
                    for rank, idx in enumerate(w):
                        base[j, idx] = 6.0 - 0.05 * rank
                synth["logits"] = [base.clone() for _ in range(48)]
                backend.end_gpu_turn()
                sync(device)
                t0 = time.perf_counter()
                moved = backend.begin_gpu_turn(_segment_utility(48, 512, used=d, frac=frac, resident=dmax))
                sync(device)
                retier_s = time.perf_counter() - t0
                seg = backend.gpu_segment()
                assert seg is not None
                used_keys = {(layer, e) for layer in range(48) for e in range(d)}
                gpu_used = len(used_keys & seg.gpu_keys)
                times: list[float] = []
                tiers: list[dict[str, int]] = []
                for rep in range(2 + reps + 1):
                    ex.restore(snap)
                    sync(device)
                    if rep == 2 + reps:  # 最後の 1 回は同期つきの注釈（内訳）。時間の中央値には入れない
                        ann.reset()
                        _install_annotations(ann, eng)
                        ann.mode = "sync"
                    before = dict(backend.tier_counts)
                    t0 = time.perf_counter()
                    step = ex.forward_verify((token,) * b)
                    sync(device)
                    _ = cast(Any, step.logits).double().cpu()
                    ex.commit_verify(b)
                    sync(device)
                    dt = time.perf_counter() - t0
                    if rep == 2 + reps:
                        ann.mode = "off"
                        breakdown = ann.table()
                        ann.unwrap_all()
                    elif rep >= 2:
                        times.append(dt)
                    tiers.append({k: backend.tier_counts[k] - before[k] for k in before})
                times.sort()
                last = tiers[-1]
                hit = last["gpu"] / max(1, last["gpu"] + last["ram"])
                row = {"frac": frac, "block": b, "distinct_target": d, "gpu_slots": gpu_slots,
                       "used_keys": len(used_keys), "used_keys_on_gpu": gpu_used, "rows_in_use": _tier_stats(backend)["rows_in_use"],
                       "expert_calls_gpu": last["gpu"], "expert_calls_ram": last["ram"], "hit_rate_calls": round(hit, 4),
                       "retier": moved, "retier_s": round(retier_s, 3),
                       "step_median_s": round(times[len(times) // 2], 4), "step_sorted_s": [round(v, 4) for v in times],
                       "sync_breakdown": breakdown[:14]}
                table.append(row)
                print(json.dumps({"progress": {k: v for k, v in row.items() if k != "sync_breakdown"}}), file=sys.stderr, flush=True)
    finally:
        dyn._block_route_fn = real_fn
        ann.mode = "off"
        ann.unwrap_all()
    ex.restore(snap)
    out("two_tier_12gb", device=device, options=_h9_options(backend), budget=config.p2t_budget_slots, gpu_slots=gpu_slots,
        reserve_slots=config.reserve_slots, expert_bytes=int(resident.expert_bytes), engine_create_s=round(created, 2),
        memory_after_create=mem_created, memory_after_generate=mem_generate, memory_end=_memory_peaks(device),
        generate_s=round(gen_s, 2), tokens=list(res.generated), natural_turn=natural, fill_loaded=loaded, fill_s=round(fill_s, 2),
        reps=reps, table=table,
        note="frac は GPU 段の選択（使う expert のうち ID の 1 の位 < 10·frac を最上位）。hit_rate_calls は最後の 1 step の段ごとの "
             "expert 計算件数の比。sync_breakdown は同期つき（CPU と GPU の重なりが消える）。")


STAGES["two_tier_12gb"] = stage_two_tier_12gb


def stage_alt_two_tier(device: str) -> None:
    """E-H13 (2): 2 段 cache（12GB 構成）の検証 block の 1 step を、同じ process の中で host routing と device routing（check、
    graph）を交互に替えて測る（`alt_verify` の 1 step と `two_tier_12gb` の GPU 段の選び方の組合せ）。

    - Engine は 1 つ（gpu_slots＝EA_TT_GPU_SLOTS 既定 1,040、動的 cache は既定の 5,500、device routing は check）。経路は
      `_RouteSwitch`（host・check）。全層で expert 0..74 を常駐にし、routing の入力は層ごとの合成（`_windows`）。
    - 条件（frac × B×D）ごとに GPU 段を `_segment_utility` で選び直し（時間の外）、warm EA_ALT_WARM・EA_ALT_ROUNDS round の中央値。
      round ごとに経路の順をずらす。経路の間の logits の差（max_logit_diff）、段ごとの expert の計算件数（hit）、device の計画で
      計算した層の数（two_tier_device_plans）も出す。
    環境変数: EA_REAL_ROOT、EA_TT_GPU_SLOTS、EA_TT_FRACS（既定 "0,0.5,1"）、EA_TT_CASES（既定 "1x10,8x10"）、EA_ALT_MODES
    （既定 host,check）、EA_ALT_ROUNDS（既定 15）、EA_ALT_WARM（既定 2）、EA_ALT_PROFILE。
    """
    if not device.startswith("cuda"):
        raise SystemExit("BLOCK alt_two_tier needs a cuda device")
    from vtrino_engine.backends.base import Sampling
    from vtrino_engine.engine import _to_numpy_fp32

    os.environ.setdefault("EA_ALT_MODES", "host,check")
    modes = _alt_modes()
    gpu_slots = int(os.environ.get("EA_TT_GPU_SLOTS", "1040"))
    fracs = [float(v) for v in os.environ.get("EA_TT_FRACS", "0,0.5,1").split(",")]
    cases = [tuple(int(p) for p in c.split("x")) for c in os.environ.get("EA_TT_CASES", "1x10,8x10").split(",")]
    rounds, warm = int(os.environ.get("EA_ALT_ROUNDS", "15")), int(os.environ.get("EA_ALT_WARM", "2"))
    profile_on = _env_flag("EA_ALT_PROFILE", "0")
    dmax = 75
    _reset_peaks(device)
    t0 = time.perf_counter()
    eng = _alt_engine(device, budget=None, max_verify_block=8, gpu_slots=gpu_slots)
    created = time.perf_counter() - t0
    backend = eng.backend
    greedy = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)
    res = eng.generate([{"role": "user", "content": "hi"}], sampling=greedy, max_tokens=3, stop=(), request_id="alttt")
    natural = _tier_stats(backend)
    conv = eng._conversation
    if conv is None:
        raise SystemExit("BLOCK alt_two_tier: no conversation executor after generate")
    ex = conv.executor
    resident = eng.residency
    loaded = resident.pool_loader(None, tuple(tuple(range(dmax)) for _ in range(48)))
    for layer in (0, 23, 47):
        if not set(range(dmax)) <= set(resident.resident_ids(layer)):
            raise SystemExit(f"BLOCK layer {layer} resident set does not contain 0..{dmax - 1}")
    sw = _RouteSwitch(eng, ex)
    synth: dict[str, Any] = {}
    real_host_fn = sw.host._block_route_fn

    def host_route_fn(inputs: Any, resident_ids: Any, used: Any, policy: Any, **kw: Any) -> Any:
        """host の routing の入力を、その層の合成 logits（device に置いたもの）に差し替える（routing の演算は本物）。"""
        return real_host_fn(synth["logits"][int(sw.host._block.layers_done)], resident_ids, used, policy, **kw)

    sw.host._block_route_fn = host_route_fn
    real_dev_block = sw.dev.route_block_layer

    def dev_route_block(layer: int, inputs: Any) -> Any:
        """device の routing の入力を合成 logits へ差し替える（routing の演算は本物）。"""
        del inputs
        return real_dev_block(layer, synth["logits"][layer])

    sw.dev.route_block_layer = dev_route_block  # type: ignore[method-assign]
    ex.observer = lambda _layer, logits: _to_numpy_fp32(logits)
    snap = ex.snapshot()
    token = int(res.generated[-1])
    table: list[dict[str, Any]] = []
    try:
        for frac in fracs:
            for b, d in cases:
                if d > 10 * b:
                    continue
                wins = _windows(d, b)
                base = torch.full((b, 512), -4.0)
                for j, w in enumerate(wins):
                    for rank, idx in enumerate(w):
                        base[j, idx] = 6.0 - 0.05 * rank
                synth["logits"] = [base.clone().to(device) for _ in range(48)]
                ex.restore(snap)
                sw.use("host")
                backend.end_gpu_turn()
                moved = backend.begin_gpu_turn(_segment_utility(48, 512, used=d, frac=frac, resident=dmax))
                sync(device)
                times: dict[str, list[float]] = {m: [] for m in modes}
                diffs: dict[str, float] = {m: 0.0 for m in modes}
                spent: dict[str, dict[str, int]] = {m: dict.fromkeys(sw.counters(), 0) for m in modes}
                last: dict[str, dict[str, int]] = {}

                def one(mode: str, *, b: int = b, spent: dict[str, dict[str, int]] = spent,
                        last: dict[str, dict[str, int]] = last) -> tuple[float, Any]:
                    ex.restore(snap)
                    sw.use(mode)
                    sync(device)
                    c0 = sw.counters()
                    t_a = time.perf_counter()
                    step = ex._verify_redoable((token,) * b, last_only=False, snap=None)
                    rows = cast(Any, step.logits).float().cpu()
                    ex.commit_verify(b)
                    sync(device)
                    t_c = time.perf_counter()
                    c1 = sw.counters()
                    last[mode] = {k: c1[k] - c0[k] for k in c0}
                    for k in c0:
                        spent[mode][k] += c1[k] - c0[k]
                    return t_c - t_a, rows

                for r in range(warm + rounds):
                    first: Any = None
                    for mode in _rotated(modes, r):
                        total, rows = one(mode)
                        if first is None:
                            first = rows
                        else:
                            diffs[mode] = max(diffs[mode], float((rows - first).abs().max()))
                        if r >= warm:
                            times[mode].append(total)
                launches: dict[str, Any] = {}
                if profile_on:
                    for mode in modes:
                        launches[mode] = _profiled(device, lambda mode=mode: one(mode))
                row: dict[str, Any] = {"frac": frac, "block": b, "distinct_target": d, "rounds": rounds, "retier": moved}
                for mode in modes:
                    calls = last[mode]
                    hit = calls["tier_gpu"] / max(1, calls["tier_gpu"] + calls["tier_ram"])
                    row[mode] = {"step_median_s": _median(times[mode]), "step_sorted_s": [round(v, 4) for v in sorted(times[mode])],
                                 "max_logit_diff": diffs[mode], "hit_rate_calls": round(hit, 4), "last_step": calls,
                                 "counters_total": spent[mode], "launches": launches.get(mode)}
                host_med = row["host"]["step_median_s"] if "host" in modes else None
                if host_med:
                    row["ratio_to_host"] = {m: round(float(row[m]["step_median_s"]) / host_med, 3) for m in modes if m != "host"}
                table.append(row)
                print(json.dumps({"progress": {k: v for k, v in row.items() if k in ("frac", "block", "distinct_target", "ratio_to_host")}
                                  | {m: [row[m]["step_median_s"], row[m]["hit_rate_calls"], row[m]["max_logit_diff"]] for m in modes}}),
                      file=sys.stderr, flush=True)
    finally:
        sw.host._block_route_fn = real_host_fn
        sw.dev.route_block_layer = real_dev_block  # type: ignore[method-assign]
    out("alt_two_tier", device=device, modes=modes, gpu_slots=gpu_slots, budget=eng.config.p2t_budget_slots,
        engine_create_s=round(created, 2), tokens=list(res.generated), natural_turn=natural, fill_loaded=loaded,
        options=_h9_options(backend), table=table, memory=_memory_peaks(device),
        note="同じ process・同じ Engine で host routing と device routing（check）を交互に替えた 2 段 cache の検証 block の 1 step"
             "（forward_verify＋logits 取出し＋commit）。frac は GPU 段の選択（two_tier_12gb と同じ）。")


STAGES["alt_two_tier"] = stage_alt_two_tier


def main(argv: list[str]) -> int:
    """段名と device を受けて実行する。未知の段名は BLOCK（黙って何もしない）。

    任意: `--root PATH`（toy 配布の固定パス。作ったら以後の段で再利用）、`--rebuild-root`（既存の配布を作り直す明示指定）。
    """
    global _TOY_ROOT
    args = list(argv)
    if "--root" in args:
        i = args.index("--root")
        if i + 1 >= len(args):
            print("BLOCK --root needs a path", file=sys.stderr)
            return 2
        _TOY_ROOT = Path(args[i + 1]).resolve()
        del args[i:i + 2]
    if "--rebuild-root" in args:
        args.remove("--rebuild-root")
        if _TOY_ROOT is None:
            print("BLOCK --rebuild-root needs --root", file=sys.stderr)
            return 2
        for p in (_TOY_ROOT, _TOY_ROOT.parent / (_TOY_ROOT.name + ".sha256")):
            if p.is_dir():
                import shutil

                shutil.rmtree(p)
            elif p.exists():
                p.unlink()
    if not args or args[0] not in STAGES:
        print(f"BLOCK stage must be one of {sorted(STAGES)}", file=sys.stderr)
        return 2
    device = args[1] if len(args) > 1 else "cuda:0"
    if not device.startswith("cuda") and device != "cpu":
        print("BLOCK device must be cpu or cuda:N", file=sys.stderr)
        return 2
    STAGES[args[0]](device)
    return 0



if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
