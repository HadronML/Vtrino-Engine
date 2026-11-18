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

import json
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, cast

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


def _toy_root() -> tuple[Path, str]:
    """toy 配布を作る（検査用の合成重み。実重みは読まない）。

    --root を指定した時は固定パスに 1 回だけ作り、以後の段は再利用する（作成が約 105 秒かかるため）。
    manifest の SHA は配布の外（`<root>.sha256`）へ書く（配布の中へ余分なファイルを置かない）。
    既にある配布を作り直すのは --rebuild-root を明示した時だけ。SHA の無い既存配布は BLOCK（黙って作り直さない）。
    """
    from tests.test_reference_loader import _write_distribution
    from vtrino_engine.engine import toy_geometry

    if _TOY_ROOT is None:
        root = Path(tempfile.mkdtemp(prefix="ea-gpu-toy-")).resolve()  # repo の外（作業木を汚さない）
        _, sha = _write_distribution(root, toy_geometry())
        return root, sha
    root = _TOY_ROOT
    sidecar = root.parent / (root.name + ".sha256")
    if sidecar.exists():
        return root, sidecar.read_text(encoding="utf-8").strip()
    if root.exists() and any(root.iterdir()):
        raise RuntimeError(f"BLOCK toy root exists without its SHA sidecar: {root} (rebuild with --rebuild-root)")
    root.mkdir(parents=True, exist_ok=True)
    _, sha = _write_distribution(root, toy_geometry())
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
    backend = TorchDeviceBackend(device, policy=HybridPolicy(device_min_tokens=1))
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
        backend = TorchDeviceBackend(device, policy=HybridPolicy(device_min_tokens=1))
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
            backend = TorchDeviceBackend(device, policy=HybridPolicy(device_min_tokens=1))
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
        backend = TorchDeviceBackend(device, policy=HybridPolicy(device_min_tokens=1))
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
    root, sha = _toy_root()
    layer_s: dict[str, float] = {}
    toks: dict[str, float] = {}
    counts: dict[str, dict[str, Any]] = {}
    for label, slots in (("slot", True), ("host", False)):
        backend = TorchDeviceBackend(device, policy=HybridPolicy(device_min_tokens=1), device_slots=slots)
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
    backend = TorchDeviceBackend(device, policy=HybridPolicy(device_min_tokens=1))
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
        backend = TorchDeviceBackend(device, policy=HybridPolicy(device_min_tokens=1))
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
    backend = TorchDeviceBackend(device, policy=HybridPolicy(device_min_tokens=1))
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
    backend = TorchDeviceBackend(device, policy=HybridPolicy(device_min_tokens=1))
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
        backend = TorchDeviceBackend(device, policy=HybridPolicy(device_min_tokens=1))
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
                                   backend=TorchDeviceBackend(device, policy=HybridPolicy(device_min_tokens=1)))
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
    """融合（E-H4b）の end-to-end: 実寸法の縮小配布（`--root`）で、reference・device（融合 off）・device（融合 on）の greedy token 列を比べる。

    融合 on の時に `fused_routed_cuda` が実際に呼ばれた回数も出す（経路が使われたことの確認）。
    融合は CUDA のみ（TorchDeviceBackend が CPU の on を BLOCK する）。配布は `--root` で固定パスを指定する。
    """
    from vtrino_engine.backends.base import Sampling
    from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
    from vtrino_engine.backends.torch_device.hybrid import HybridPolicy
    from vtrino_engine.engine import Engine, EngineConfig

    greedy = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)
    root, sha = _toy_root()
    msgs = [{"role": "user", "content": "hi"}]
    ref = Engine.from_distribution(root, manifest_sha256=sha, config=EngineConfig(speculative=None, p2t_budget_slots=44))
    a = ref.generate(msgs, sampling=greedy, max_tokens=3, stop=(), request_id="e2e-ref")
    results: dict[str, Any] = {"reference": list(a.generated)}
    for label, fused in (("device_off", False), ("device_fused", True)):
        backend = TorchDeviceBackend(device, policy=HybridPolicy(device_min_tokens=1), fused_routed=fused)
        eng = Engine.from_distribution(root, manifest_sha256=sha, config=EngineConfig(speculative=None), backend=backend)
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
        note="縮小配布（層 4・expert 12・語彙 8192、寸法は実寸法の hidden 2560・intermediate 640）。実重みは未使用。")


STAGES = {"env": stage_env, "parity": stage_parity, "overlap": stage_overlap, "overlap_time": stage_overlap_time,
          "dense_parity": stage_dense_parity, "dense_speed": stage_dense_speed, "sync_count": stage_sync_count,
          "decode_time": stage_decode_time, "layer_parity": stage_layer_parity, "decode_profile": stage_decode_profile,
          "decode_layers": stage_decode_layers, "finite_cost": stage_finite_cost, "finite_share": stage_finite_share,
          "pinned_bw": stage_pinned_bw, "w4a16": stage_w4a16, "wait": stage_wait, "toks": stage_toks, "vram": stage_vram,
          "slot_compare": stage_slot_compare, "routed_parity": stage_routed_parity, "routed_speed": stage_routed_speed,
          "fused_e2e": stage_fused_e2e}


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
