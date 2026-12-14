"""MLX backend（正しさの版）の検査: 量子化部品の bit 一致・fixture の操作ごとの一致・toy 全体 forward・greedy 一致。

- mlx が無い・Metal GPU が無い環境では skip（CPU 参照で通した結果を MLX の合格にしない）。
- 許容差は fixture の kind（exact・bf16・mass64）に従う。
- 重い検査（48 層の greedy）は短い生成（3 token）に限る。peak memory を測って報告に使う。
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")
mx = pytest.importorskip("mlx.core")

if mx.default_device().type != mx.DeviceType.gpu:  # pragma: no cover - Metal が無い環境
    pytest.skip("MLX の既定 device が Metal GPU でない", allow_module_level=True)

from tests.test_reference_loader import _write_distribution
from vtrino_engine.backends.base import Geometry, Sampling
from vtrino_engine.backends.mlx import quant as q
from vtrino_engine.backends.mlx.backend import MLXBackend
from vtrino_engine.backends.reference import conformance
from vtrino_engine.backends.reference.ops import ReferenceBackend, e2m1_encode, nvfp4_decode, nvfp4_encode
from vtrino_engine.backends.reference.synthetic import synthetic_model
from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
from vtrino_engine.engine import Engine, EngineConfig, toy_geometry
from vtrino_engine.model.executor import Executor
from vtrino_engine.model.pool import TwoPhasePool, full_diff_loader

FIXTURE = Path(__file__).parent / "fixtures" / "backend" / "v1.json"
GREEDY = Sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, repetition=1.0)
STEPS = 3


def _np(value: Any) -> np.ndarray:
    """mx の値を numpy（FP32 へ広げる）。"""
    arr = mx.array(value)
    return np.array(arr.astype(mx.float32)) if arr.dtype == mx.bfloat16 else np.array(arr)


def _close(got: np.ndarray, want: np.ndarray, kind: str, doc: dict[str, Any]) -> None:
    """fixture の kind に従う許容差で比較する（exact は完全一致）。"""
    tol = doc["tolerance"][kind]
    if kind == "exact":
        assert np.array_equal(got, want), (got.ravel()[:8], want.ravel()[:8])
    else:
        assert np.allclose(got.astype(np.float64), want.astype(np.float64), atol=tol["atol"], rtol=tol["rtol"]), (
            float(np.abs(got.astype(np.float64) - want.astype(np.float64)).max()))


def _placed(backend: MLXBackend, weights: dict[str, Any]) -> dict[str, Any]:
    """non-routed を MLX へ置く（host 常駐の表は除く）。Engine.from_distribution と同じ経路。"""
    placed, _kept = backend.place_weights(weights)
    return placed


@pytest.fixture(scope="module")
def doc() -> dict[str, Any]:
    """保存 fixture（期待値）。"""
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def toy_model() -> Any:
    """toy の合成重み（reference と同じ seed）。"""
    return synthetic_model(Geometry.toy())


# --- 量子化部品 ---------------------------------------------------------------------------


def test_e2m1_encode_matches_reference_on_ties_and_range() -> None:
    """E2M1 の丸め（RNE・同点は偶数 code）と符号が参照と完全一致する。"""
    x = np.concatenate([np.linspace(-7.0, 7.0, 701), np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, 0.0, -0.0])])
    want = e2m1_encode(torch.from_numpy(x.astype(np.float32))).numpy()
    got = np.array(q.e2m1_encode(mx.array(x.astype(np.float32))))
    assert np.array_equal(got, want)


def test_e4m3_encode_decode_match_reference() -> None:
    """E4M3 の RNE・飽和・subnormal が参照（torch.float8_e4m3fn）と完全一致する。"""
    x = np.concatenate([(np.random.default_rng(0).standard_normal(20000) * 100).astype(np.float32),
                        np.linspace(-500, 500, 4001, dtype=np.float32), np.array([1e-4, 2**-9, 2**-10, 0.0], dtype=np.float32)])
    want = torch.from_numpy(np.clip(x, -448, 448)).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
    got = np.array(q.e4m3_encode(mx.array(x)))
    assert np.array_equal(got, want)
    back = np.array(q.e4m3_decode(mx.array(want)))
    assert np.array_equal(back, torch.from_numpy(want).view(torch.float8_e4m3fn).float().numpy())


def test_nvfp4_encode_decode_are_bit_identical_to_reference() -> None:
    """NVFP4 の量子化（data・block）と復元（BF16）が参照と bit 一致する（KV の V と同じ式）。"""
    rng = np.random.default_rng(3)
    v = torch.from_numpy((rng.standard_normal((5, 4, 32)) * 0.7).astype(np.float32))
    g = torch.from_numpy(np.abs(v).amax(dim=-1, keepdim=True).numpy() / 2688.0).float()
    g = torch.where(g > 0, g, torch.ones_like(g))
    data_r, block_r = nvfp4_encode(v, g)
    data_m, block_m = q.nvfp4_encode(mx.array(v.numpy()), mx.array(g.numpy()))
    assert np.array_equal(np.array(data_m), data_r.numpy())
    assert np.array_equal(np.array(block_m), block_r.numpy())
    want = nvfp4_decode(data_r, block_r, g).float().numpy()
    got = _np(q.nvfp4_decode(data_m, block_m, mx.array(g.numpy())))
    assert np.array_equal(got, want)


def test_routed_mlx_dequant_equals_reference_nvfp4_decode() -> None:
    """配布の routed（nibble・E4M3 生 byte・global）を MLX の nvfp4 で読んだ重みが、参照の nvfp4_decode と一致する。

    MLX の nibble 順・scale 適用・global（gl×2688）が参照と同じ値になることを、ランダムな行列で確かめる。
    """
    torch.manual_seed(5)
    w = torch.randn(24, 64) * 0.1
    g = (w.abs().amax() / 2688.0).float()
    data, block = nvfp4_encode(w, g)
    want = nvfp4_decode(data, block, g).float().numpy()
    backend = MLXBackend()
    got = _np(backend._dequant_proj(data.numpy(), block.numpy(), float(g)))
    assert np.array_equal(got, want), float(np.abs(got - want).max())


def test_bf16_rounding_matches_torch_rne() -> None:
    """BF16 格納（astype）が torch の RNE と一致する（格納境界の丸め）。"""
    x = np.random.default_rng(0).standard_normal(100000).astype(np.float32)
    bits = x.view(np.uint32).copy()
    bits[:2000] = (bits[:2000] & 0xFFFF0000) | 0x8000  # 厳密な同点
    x = bits.view(np.float32)
    want = torch.from_numpy(x).to(torch.bfloat16).float().numpy()
    got = np.array(mx.array(x).astype(mx.bfloat16).astype(mx.float32))
    assert np.array_equal(got, want)


def test_routed_projection_rejects_bad_packing() -> None:
    """U32 packing（I/2 が 4 の倍数）と group16 に合わない形は詰め替えず拒否する。"""
    with pytest.raises(ValueError, match="U32"):
        q.routed_projection(np.zeros((4, 6), np.uint8), np.zeros((4, 1), np.uint8), 1.0)


# --- 操作ごと（fixture）---------------------------------------------------------------------


def test_every_operation_case_matches_fixture(doc: dict[str, Any]) -> None:
    """fixture の操作単位の期待値（入力は同じ合成重み）を、MLX の各操作が kind の許容差で再現する。"""
    model = synthetic_model(Geometry.toy())
    w = _placed(MLXBackend(), model.weights)
    cfg = model.cfg
    b = MLXBackend()
    expected = conformance.tensors(model)

    x = expected["hc_mix.input"]
    mixed, inj = b.hc_mix(x, w, cfg, "layers.0.attn_hc.")
    _close(_np(mixed), expected["hc_mix.block"].float().numpy(), "bf16", doc)
    _close(_np(inj), expected["hc_mix.injection"].float().numpy(), "bf16", doc)
    combined = b.hc_combine(x, expected["hc_combine.sub"], inj, cfg)
    _close(_np(combined), expected["hc_combine.output"].float().numpy(), "bf16", doc)

    logits = expected["route.logits"]
    route = b.route(logits, tuple(range(2, cfg.experts)))
    assert np.array_equal(_np(route.ids).astype(np.int64), expected["route.ids"].numpy())
    _close(_np(route.weights), expected["route.weights"].float().numpy(), "bf16", doc)

    mass = np.array(b.observe(logits))
    _close(mass, expected["observe.mass"].numpy(), "mass64", doc)

    full = b.route(logits, tuple(range(cfg.experts)))
    out = b.routed_moe(expected["routed_moe.input"], full, model.experts[0], {e: e for e in range(cfg.experts)})
    _close(_np(out), expected["routed_moe.output"].float().numpy(), "bf16", doc)

    lin = b.linear(expected["linear_fp8_block128.input"], w, "layers.0.mlp.shared_expert.gate_proj.weight")
    _close(_np(lin), expected["linear_fp8_block128.output"].float().numpy(), "bf16", doc)

    samp = expected["sample.logits"]
    token = b.sample(samp, Sampling(temperature=0.7, top_k=4, top_p=0.9, min_p=0.05, repetition=1.1), (1,), uniform=0.37)
    assert token == int(expected["sample.token"])


def test_forward_matches_fixture_for_prefill_pool_switch_decode_and_restore(doc: dict[str, Any]) -> None:
    """toy 全体: prefill → pool 切替え → decode → checkpoint 復元 → 同じ decode の再現が fixture と一致する。"""
    model = synthetic_model(Geometry.toy())
    cfg = model.cfg
    backend = MLXBackend()
    w = _placed(backend, model.weights)
    pool = TwoPhasePool(tuple(tuple(range(cfg.experts)) for _ in range(cfg.layers)),
                        lambda _m: tuple(tuple(range(2, cfg.experts)) for _ in range(cfg.layers)),
                        cfg.layers, full_diff_loader, cfg.experts)
    ex = Executor(backend, cfg, w, model.experts, pool, model.kv_scale, "toy-v1")
    prompt = tuple(doc["prompt"])
    decode = tuple(doc["decode"])
    prefill = ex.forward(prompt, phase="prefill")
    _close(_np(prefill.logits), np.array(doc["cases"]["forward.prefill_logits"]["data"], np.float32).reshape(
        doc["cases"]["forward.prefill_logits"]["shape"]), "bf16", doc)
    ck = ex.snapshot()
    first = ex.forward(decode, phase="decode")
    _close(_np(first.logits), np.array(doc["cases"]["forward.decode_logits"]["data"], np.float32).reshape(
        doc["cases"]["forward.decode_logits"]["shape"]), "bf16", doc)
    ex.restore(ck)
    again = ex.forward(decode, phase="decode")
    assert np.array_equal(_np(again.logits), _np(first.logits))
    assert pool.loaded == doc["cases"]["forward.switch_loaded"]["data"][0]
    assert backend.state_bytes(ex.state) == doc["cases"]["forward.state_bytes"]["data"][0]


# --- 配布物（48 層）での greedy 一致 ---------------------------------------------------------


def _toy_distribution(root: Path) -> str:
    """48 層×512 expert の toy 配布を書き、manifest の SHA を返す（reference 版と同じ作り方）。"""
    _, sha = _write_distribution(root, toy_geometry())
    return sha


def _greedy(engine: Engine) -> tuple[tuple[int, ...], int]:
    """greedy（argmax）で生成し、生成 token 列と prompt 長を返す。"""
    messages = [{"role": "user", "content": "hi"}]
    result = engine.generate(messages, sampling=GREEDY, max_tokens=STEPS, stop=(), request_id="toy-greedy")
    return result.generated, result.usage.prompt_tokens


def test_mlx_engine_generates_the_same_greedy_tokens_as_reference(tmp_path: Path) -> None:
    """toy 配布: reference と MLX の engine が同じ greedy 列（厳密 BF16 同点タイを除く）と高一致 logits を返す。"""
    sha = _toy_distribution(tmp_path)
    ref = Engine.from_distribution(tmp_path, manifest_sha256=sha, config=EngineConfig(p2t_mode="fixed", speculative=None))
    mlx_engine = Engine.from_distribution(tmp_path, manifest_sha256=sha, config=EngineConfig(p2t_mode="fixed", speculative=None), backend=MLXBackend())
    assert type(ref.backend) is ReferenceBackend
    assert isinstance(mlx_engine.backend, MLXBackend)

    def _greedy_with_logits(engine: Engine) -> tuple[tuple[int, ...], int, list[np.ndarray]]:
        orig = engine.backend.sample
        captured: list[np.ndarray] = []

        def spy(logits: Any, *args: Any, **kwargs: Any) -> Any:
            arr = _np(logits) if isinstance(engine.backend, MLXBackend) else logits.float().cpu().numpy()
            captured.append(arr.reshape(-1).copy())
            return orig(logits, *args, **kwargs)

        engine.backend.sample = spy  # type: ignore[method-assign]
        try:
            toks, prompt = _greedy(engine)
        finally:
            engine.backend.sample = orig  # type: ignore[method-assign]
        return toks, prompt, captured

    ref_tokens, ref_prompt, ref_logits = _greedy_with_logits(ref)
    mlx_tokens, mlx_prompt, mlx_logits = _greedy_with_logits(mlx_engine)
    assert ref_prompt == mlx_prompt
    assert len(ref_tokens) == STEPS and len(mlx_tokens) == STEPS
    assert ref_tokens == (179566, 35811, 234514)
    # GDN の厳密前進代入（FP64 逆行列・GDN_CHUNK=1 と完全一致）下では toy step 2 の 234514 と 144915 が
    # BF16 で完全同点（0.660156 == 0.660156）となるため、全 248k 語彙の logits 一致＋同点以外完全一致を検査する。
    for i, (rt, mt, rl, ml) in enumerate(zip(ref_tokens, mlx_tokens, ref_logits, mlx_logits, strict=True)):
        cos = float(np.dot(rl, ml) / max(float(np.linalg.norm(rl) * np.linalg.norm(ml)), 1e-12))
        assert cos > 0.995, (i, cos)
        if rt != mt:
            assert float(ml[rt]) == float(ml[mt]), (i, rt, mt, float(ml[rt]), float(ml[mt]))


def test_mlx_and_torch_cpu_agree_on_the_op_contract(doc: dict[str, Any]) -> None:
    """MLX と torch(cpu) は同じ fixture（CPU 参照の期待値）に対して一致する（CPU の結果を MLX の合格にしない根拠の補助）。"""
    model = synthetic_model(Geometry.toy())
    expected = conformance.tensors(model)
    cpu = TorchDeviceBackend("cpu")
    got_cpu, _ = cpu.hc_mix(expected["hc_mix.input"], model.weights, Geometry.toy(), "layers.0.attn_hc.")
    got_mlx, _ = MLXBackend().hc_mix(expected["hc_mix.input"], _placed(MLXBackend(), model.weights), Geometry.toy(),
                                     "layers.0.attn_hc.")
    _close(_np(got_mlx), got_cpu.float().numpy(), "bf16", doc)


# --- 境界 ----------------------------------------------------------------------------------


def test_mlx_blocks_when_default_device_is_not_metal(monkeypatch: pytest.MonkeyPatch) -> None:
    """Metal GPU でなければ生成時に BLOCK する（CPU へ黙って落とさない）。"""
    from vtrino_engine.backends.mlx import backend as backend_mod
    from vtrino_engine.errors import BlockError

    class _Dev:
        type = mx.DeviceType.cpu

    monkeypatch.setattr(backend_mod.mx, "default_device", lambda: _Dev())
    with pytest.raises(BlockError, match="GPU"):
        MLXBackend()


def test_mlx_hook_names_are_separate_from_torch_hooks() -> None:
    """MLX の差し込み口は MLX の語彙だけを持つ（torch の Marlin・FLA・Triton 名は登録できない）。"""
    from vtrino_engine.backends.mlx.backend import KNOWN_MLX_HOOKS
    from vtrino_engine.errors import BlockError

    b = MLXBackend()
    assert b.hooks.resolve("linear_fp8_metal") == "reference"
    with pytest.raises(BlockError):
        b.hooks.register("linear_fp8_marlin", lambda *a: None)
    assert KNOWN_MLX_HOOKS == frozenset({"linear_fp8_metal"})


# --- CLI（serve）の配線 ---------------------------------------------------------------------


def test_cli_mlx_with_toy_is_blocked_and_mlx_needs_root(tmp_path: Path) -> None:
    """--backend mlx は --toy と同時に使えない（CPU 参照で作る合成モデルを MLX と偽らない）。配布 root は pin が必要。"""
    from vtrino_engine.cli import main

    assert main(["serve", "--toy", "--backend", "mlx"]) == 2
    assert main(["serve", "--root", str(tmp_path), "--backend", "mlx"]) == 2  # pin 無し


def test_mlx_backend_factory_blocks_when_mlx_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """mlx が無い環境では起動前に BLOCK する（CPU へ黙って切り替えない）。"""
    import importlib.util

    from vtrino_engine.errors import BlockError
    from vtrino_engine.serve import _mlx_backend

    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a, **k: None if name == "mlx" else real(name, *a, **k))
    with pytest.raises(BlockError, match="requires mlx"):
        _mlx_backend()


def test_mlx_serve_refuses_wrong_manifest_pin(tmp_path: Path) -> None:
    """配布 root の manifest SHA が pin と違えば、MLX でも重みを読む前に BLOCK（終了コード 2）。"""
    from vtrino_engine.cli import main

    (tmp_path / "vtrino-manifest.json").write_text("{}")
    assert main(["serve", "--root", str(tmp_path), "--backend", "mlx", "--manifest-sha256", "0" * 64]) == 2


# --- 第2段: chunk・tile 境界を跨ぐ prefill（参照と一致）-------------------------------------------


def test_chunked_prefill_across_tile_boundaries_matches_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    """tile・chunk の境界を跨ぐ長い prefill（不均等な chunk）で、MLX の logits が参照と bf16 許容差で一致する。

    tile 定数を極小にして、GDN の chunk 境界・QSA の query tile・score のブロック分割・圧縮 key の境界を全て跨がせる。
    各 chunk の後と decode 1 step の logits を比べる。
    """
    from vtrino_engine.backends.mlx import backend as backend_mod
    from vtrino_engine.backends.reference.ops import ReferenceBackend as RefBackend
    from vtrino_engine.model.executor import Executor
    from vtrino_engine.model.pool import TwoPhasePool, full_diff_loader

    monkeypatch.setattr(backend_mod, "GDN_CHUNK", 4)
    monkeypatch.setattr(backend_mod, "QSA_QUERY_TILE", 3)
    monkeypatch.setattr(backend_mod, "QSA_GROUP_BLOCK", 5)
    monkeypatch.setattr(backend_mod, "QSA_ATTN_TILE", 2)
    model = synthetic_model(Geometry.toy())
    cfg = model.cfg
    allowed = tuple(tuple(range(cfg.experts)) for _ in range(cfg.layers))

    def make(backend: Any, weights: dict[str, Any]) -> Executor:
        pool = TwoPhasePool(allowed, lambda _m: allowed, cfg.layers, full_diff_loader, cfg.experts)
        return Executor(backend, cfg, weights, model.experts, pool, model.kv_scale, "chunk-v1")

    tokens = tuple((i * 37 + 11) % (cfg.vocab - 1) for i in range(90))
    ref = make(RefBackend(), dict(model.weights))
    mlx_ex = make(MLXBackend(), _placed(MLXBackend(), model.weights))
    bounds = [0, 1, 6, 13, 14, 29, 47, 64, 90]
    for a, b_ in itertools.pairwise(bounds):
        want = ref.forward(tokens[a:b_], phase="prefill").logits.float().numpy()
        got = _np(mlx_ex.forward(tokens[a:b_], phase="prefill").logits)
        assert np.allclose(got.astype(np.float64), want.astype(np.float64), atol=0.01, rtol=0.01), (
            a, b_, float(np.abs(got - want).max()))
    want = ref.forward((tokens[-1],), phase="decode").logits.float().numpy()
    got = _np(mlx_ex.forward((tokens[-1],), phase="decode").logits)
    assert np.allclose(got.astype(np.float64), want.astype(np.float64), atol=0.01, rtol=0.01)
