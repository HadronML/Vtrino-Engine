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
from pathlib import Path
from typing import Any

import torch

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


def _toy_root() -> tuple[Path, str]:
    """toy 配布を作る（検査用の合成重み。実重みは読まない）。"""
    from tests.test_reference_loader import _write_distribution
    from vtrino_engine.engine import toy_geometry

    root = Path(tempfile.mkdtemp(prefix="ea-gpu-toy-")).resolve()  # repo の外（作業木を汚さない）
    _, sha = _write_distribution(root, toy_geometry())
    return root, sha


def stage_parity(device: str) -> None:
    """reference と torch(device) の greedy token 列を比べる（全呼出しを device 経路にする）。"""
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
    a = ref.generate(msgs, sampling=greedy, max_tokens=3, stop=(), request_id="gpu-ref")
    b = dev.generate(msgs, sampling=greedy, max_tokens=3, stop=(), request_id="gpu-dev")
    out("parity", device=device, tokens_equal=a.generated == b.generated, reference=list(a.generated), device_tokens=list(b.generated),
        route_counts=backend.route_counts, dynamic=b.p2t.dynamic and {k: b.p2t.dynamic[k] for k in ("loaded_experts", "evictions")})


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


STAGES = {"env": stage_env, "parity": stage_parity, "overlap": stage_overlap, "overlap_time": stage_overlap_time,
          "pinned_bw": stage_pinned_bw, "w4a16": stage_w4a16, "wait": stage_wait, "toks": stage_toks, "vram": stage_vram,
          "slot_compare": stage_slot_compare}


def main(argv: list[str]) -> int:
    """段名と device を受けて実行する。未知の段名は BLOCK（黙って何もしない）。"""
    if not argv or argv[0] not in STAGES:
        print(f"BLOCK stage must be one of {sorted(STAGES)}", file=sys.stderr)
        return 2
    device = argv[1] if len(argv) > 1 else "cuda:0"
    if not device.startswith("cuda") and device != "cpu":
        print("BLOCK device must be cpu or cuda:N", file=sys.stderr)
        return 2
    STAGES[argv[0]](device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
