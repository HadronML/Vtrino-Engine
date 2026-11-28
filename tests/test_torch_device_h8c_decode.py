"""E-H8c: 実寸法の定常 decode で見つかった律速の修正（意味を変えない）の検査。CPU で配線、CUDA の値は cuda marker。

- host 常駐の表（embedding）の有限検査は、配置時（place_weights）に 1 回だけ行う。lookup のたびに表全体（実寸法で
  248320×2560 の BF16、約 1.3 GB）を走査しない。引いた行の有限検査は残す。配置していない表は従来どおり毎回検査する。
- HC の mix（down・up・inject の FP8 線形）は、読込み時に検査済みの FP8 重み（W8A16）で計算する（呼出しごとに
  dense_matrix で FP32 へ展開しない）。式（FP32 の積和 → streams で割る → BF16）と丸めの位置は参照と同じ。
"""

from __future__ import annotations

from typing import Any

import pytest

torch = pytest.importorskip("torch")

from vtrino_engine.backends.base import Geometry
from vtrino_engine.backends.reference import ops
from vtrino_engine.backends.reference.ops import BF, ReferenceBackend, e4m3_encode
from vtrino_engine.backends.torch_device import backend as backend_mod
from vtrino_engine.backends.torch_device import fp8_linear
from vtrino_engine.backends.torch_device.backend import TorchDeviceBackend
from vtrino_engine.errors import BlockError

cuda = pytest.mark.cuda
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA が無い（Mac は skip。host の 3060 で実行）")


def _fp8(rows: int, cols: int, seed: int) -> tuple[Any, Any]:
    """BF16 に厳密な FP8 block128 の重み（code と BF16 scale）。"""
    gen = torch.Generator().manual_seed(seed)
    codes = e4m3_encode(torch.randn((rows, cols), generator=gen) * 0.5)
    exps = torch.randint(-6, -1, (-(-rows // 128), -(-cols // 128)), generator=gen).float()
    return codes, torch.pow(2.0, exps).to(BF)


def _hc_weights(cfg: Geometry, prefix: str, seed: int, *, inject_bf16: bool = False) -> dict[str, Any]:
    """HC の mix の重み（norm は BF16、down・up は FP8 block128、inject は FP8 か BF16）。

    実寸法の合成配布（proc-e8b）は down・up が FP8、inject（block_inject_weight）が BF16。
    """
    width = cfg.streams * cfg.hidden
    gen = torch.Generator().manual_seed(seed)
    w: dict[str, Any] = {prefix + "norm": (torch.randn(width, generator=gen) * 0.1).to(BF)}
    for name, shape in (("down", (cfg.lowrank, width)), ("up", (width, cfg.lowrank)), ("inject", (cfg.streams, width))):
        if name == "inject" and inject_bf16:
            w[prefix + name] = (torch.randn(shape, generator=gen) * 0.05).to(BF)
            continue
        codes, scale = _fp8(*shape, seed=seed + len(name))
        w[prefix + name] = codes
        w[prefix + name + ".scale"] = scale
    return w


def _cpu_kernel(x: Any, weight: Any, prec: int = 1, out_f32: bool = False) -> Any:
    """CUDA の W8A16 kernel の CPU 代用（参照と同じ FP32 の積和。out_f32 なら丸めずに返す）。"""
    del prec
    acc = ops.matmul_rows(x.float(), weight.dense())
    return acc if out_f32 else acc.to(BF)


@pytest.mark.parametrize(("final", "inject_bf16"), [(False, False), (False, True), (True, False)])
def test_hc_mix_uses_prepared_fp8_weights_and_matches_the_reference(monkeypatch: pytest.MonkeyPatch, final: bool,
                                                                    inject_bf16: bool) -> None:
    """準備済みの FP8 重みがあれば hc_mix は dense_matrix を呼ばず、kernel（ここは CPU 代用）で参照と bit 一致する。

    inject が BF16（実寸法の合成配布と同じ）でも、FP8 の down・up は kernel を使い、inject は BF16 のまま参照の式で計算する。
    """
    cfg = Geometry.toy()
    prefix = "final_hc." if final else "layers.0.attn_hc."
    w = _hc_weights(cfg, prefix, seed=11, inject_bf16=inject_bf16)
    x = (torch.randn(3, cfg.streams * cfg.hidden, generator=torch.Generator().manual_seed(5)) * 0.7).to(BF)
    ref_mixed, ref_inj = ReferenceBackend("cpu").hc_mix(x, w, cfg, prefix, final=final)

    b = TorchDeviceBackend("cpu")
    b._fp8 = fp8_linear.prepare_fp8_weights(w, device=torch.device("cpu"))  # CUDA の place_weights と同じ準備
    calls: list[str] = []
    real_dense = ops.dense_matrix

    def counting(weights: Any, name: str, device: Any = None) -> Any:
        calls.append(name)
        return real_dense(weights, name, device)

    monkeypatch.setattr(ops, "dense_matrix", counting)
    monkeypatch.setattr(backend_mod, "dense_matrix", counting)
    monkeypatch.setattr(backend_mod, "linear_cuda", _cpu_kernel)
    mixed, inj = b.hc_mix(x, w, cfg, prefix, final=final)
    assert calls == []  # 呼出しごとの FP32 展開（dense_matrix）をしない
    assert torch.equal(mixed, ref_mixed)
    if final:
        assert inj is None and ref_inj is None
    else:
        assert inj is not None and ref_inj is not None and torch.equal(inj, ref_inj)


def test_hc_mix_without_prepared_weights_keeps_the_reference_path() -> None:
    """準備が無い（CPU の既定）時は参照の hc_mix のまま（bit 一致）。"""
    cfg = Geometry.toy()
    w = _hc_weights(cfg, "layers.1.mlp_hc.", seed=3)
    x = (torch.randn(2, cfg.streams * cfg.hidden, generator=torch.Generator().manual_seed(9)) * 0.7).to(BF)
    ref = ReferenceBackend("cpu").hc_mix(x, w, cfg, "layers.1.mlp_hc.")
    got = TorchDeviceBackend("cpu").hc_mix(x, w, cfg, "layers.1.mlp_hc.")
    assert torch.equal(got[0], ref[0]) and got[1] is not None and ref[1] is not None and torch.equal(got[1], ref[1])


def _counting_check(monkeypatch: pytest.MonkeyPatch, table: Any) -> list[int]:
    """backend の check_tensor のうち、表そのものを検査した回数を数える。"""
    seen: list[int] = []
    real = backend_mod.check_tensor

    def counting(value: Any, name: str, device: Any = None) -> Any:
        if value is table:
            seen.append(1)
        return real(value, name, device)

    monkeypatch.setattr(backend_mod, "check_tensor", counting)
    return seen


def test_placed_host_table_is_checked_once_at_placement_not_per_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    """配置した host 常駐の表は配置時に 1 回だけ全体を検査し、lookup では表全体を検査しない（引いた行は同じ値）。"""
    table = (torch.randn(64, 8, generator=torch.Generator().manual_seed(1))).to(BF)
    b = TorchDeviceBackend("cpu")
    seen = _counting_check(monkeypatch, table)
    placed, kept = b.place_weights({"embed.weight": table})
    assert kept == ["embed.weight"] and len(seen) == 1  # 配置時の 1 回
    ids = torch.tensor([5, 0, 63])
    for _ in range(3):
        rows = b.host_rows(placed["embed.weight"], ids, "embedding")
        assert torch.equal(rows, table[ids])
    assert len(seen) == 1  # lookup では表全体を検査しない
    emb = b.embedding((5, 0, 63), placed["embed.weight"])
    assert torch.equal(emb, ReferenceBackend("cpu").embedding((5, 0, 63), table))
    assert len(seen) == 1


def test_nonfinite_host_table_is_blocked_at_placement() -> None:
    """非有限を含む host 常駐の表は配置時に BLOCK する（lookup まで待たない）。"""
    table = torch.zeros(8, 4, dtype=BF)
    table[6, 1] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        TorchDeviceBackend("cpu").place_weights({"embed.weight": table})


def test_unplaced_table_is_still_checked_per_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    """配置を通らない表（検査済みでない）は従来どおり lookup のたびに全体を検査する（非有限は BLOCK）。"""
    table = torch.zeros(8, 4, dtype=BF)
    b = TorchDeviceBackend("cpu")
    seen = _counting_check(monkeypatch, table)
    b.host_rows(table, torch.tensor([1]), "embedding")
    b.host_rows(table, torch.tensor([2]), "embedding")
    assert len(seen) == 2
    table[3, 0] = float("inf")
    with pytest.raises(ValueError, match="non-finite"):
        b.host_rows(table, torch.tensor([0]), "embedding")


def test_reference_forward_ops_route_activation_and_weight_checks_through_the_finite_hook() -> None:
    """forward 経路の演算（HC・GDN・QSA・KV・PLE・shared・observe）は有限検査を `self._finite` の口へ通す（AST で検査）。

    CPU 参照の `_finite` は即時の check_tensor（値も BLOCK の時点も従来どおり）。CUDA の device backend は forward 末の
    1 回（FiniteGuard）へ遅らせ、層の途中の同期をやめる（E-H8c）。直接 check_tensor を呼んでよいのは、表の lookup・
    describe・route・参照の routed_moe・sample・_finite 本体だけ。
    """
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(ops))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ReferenceBackend")
    forward_ops = {"rows", "hc_expand", "hc_mix", "hc_combine", "hc_mean", "add", "gdn", "qsa_project", "qsa_index",
                   "kv_append", "qsa_attention", "ple", "observe_mass", "shared_expert"}
    direct: list[str] = []
    for fn in cls.body:
        if isinstance(fn, ast.FunctionDef) and fn.name in forward_ops:
            for node in ast.walk(fn):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "check_tensor":
                    direct.append(f"{fn.name}:{node.lineno}")
    assert direct == [], f"forward 経路で _finite を通らない有限検査: {direct}"


def test_device_backend_defers_gdn_and_hc_combine_checks_to_the_flush() -> None:
    """遅延の口（FiniteGuard）を持つ backend では、GDN・HC combine の非有限は呼出しで止めず flush で BLOCK する。"""
    from vtrino_engine.backends.reference.state import FiniteGuard
    from vtrino_engine.backends.reference.synthetic import synthetic_model

    cfg = Geometry.toy()
    model = synthetic_model(cfg, with_experts=False)
    b = TorchDeviceBackend("cpu")
    b._guard = FiniteGuard()  # CUDA と同じ遅延の口（CPU で配線を検査する）
    width = cfg.streams * cfg.hidden
    stream = torch.zeros(1, width, dtype=BF)
    sub = torch.zeros(1, cfg.hidden, dtype=BF)
    sub[0, 3] = float("nan")
    b.hc_combine(stream, sub, None, cfg)  # 即時には止めない
    with pytest.raises(BlockError, match="sub"):
        b.finite_flush()
    st = b.new_state(cfg, "t")
    x = torch.zeros(1, cfg.hidden, dtype=BF)
    x[0, 0] = float("inf")
    b.gdn(x, model.weights, st, 0, cfg)
    with pytest.raises(BlockError, match="gdn input"):
        b.finite_flush()


@pytest.mark.parametrize("d", [1, 7])
def test_globals_of_rows_matches_the_per_expert_reader(d: int) -> None:
    """融合経路の global（FP32[D,3]）を、集めた行から一括で読む形は、expert ごとの読みと bit 一致する（kernel の起動を D 倍しない）。"""
    from vtrino_engine.backends.torch_device.routed_fused import Layout, Proj

    gen = torch.Generator().manual_seed(2)
    nbytes = 64
    rows = torch.randint(0, 256, (d, nbytes), generator=gen, dtype=torch.uint8)
    layout = Layout(hidden=1, inter=1, nbytes=nbytes,
                    gate=Proj(data=0, scale=8, glob=13, out_dim=1, in_dim=1),
                    up=Proj(data=17, scale=25, glob=30, out_dim=1, in_dim=1),
                    down=Proj(data=34, scale=42, glob=51, out_dim=1, in_dim=1))
    for i in range(d):  # 有限の global を書く（整列しない位置）
        for j, p in enumerate((layout.gate, layout.up, layout.down)):
            rows[i, p.glob:p.glob + 4] = torch.tensor([0.5 + i + 0.25 * j], dtype=torch.float32).view(torch.uint8)
    per_expert = torch.stack([backend_mod._globals_of(rows[i], layout) for i in range(d)])
    batched = backend_mod._globals_of_rows(rows, layout)
    assert batched.dtype == torch.float32 and batched.shape == (d, 3)
    assert torch.equal(batched, per_expert)


@pytest.mark.parametrize("n", [1, 3])
def test_qsa_attention_heads_matches_the_per_head_reference(n: int) -> None:
    """head を bmm で束ねた QSA の attention は、参照（行・head ごとの mv）と同じ式で、差は加算順の BF16 1 格子以内。"""
    cfg = Geometry.toy()
    layer = next(i for i in range(cfg.layers) if cfg.is_qsa(i))
    gen = torch.Generator().manual_seed(7)
    s = 9
    b = TorchDeviceBackend("cpu")
    st = b.new_state(cfg, "t")
    k = (torch.randn(s, cfg.kv_heads, cfg.head_dim, generator=gen) * 0.5).to(BF)
    v = (torch.randn(s, cfg.kv_heads, cfg.head_dim, generator=gen) * 0.5).to(BF)
    b.kv_append(st, layer, k, v, k_scale=0.25)
    width = cfg.block_budget * 4 + 4
    positions = tuple(range(s - n, s))
    sel = torch.full((n, width), -1, dtype=torch.int32)
    for row, pos in enumerate(positions):
        ids = [i for i in range(pos + 1) if (i + row) % 3 != 1] or [0]
        sel[row, : len(ids)] = torch.tensor(ids, dtype=torch.int32)
        sel[row, -1] = len(ids)
    q = (torch.randn(n, cfg.query_heads, cfg.head_dim, generator=gen)).to(BF)
    gate = (torch.randn(n, cfg.query_heads, cfg.head_dim, generator=gen)).to(BF)
    ref = ReferenceBackend("cpu").qsa_attention(q, gate, sel, st, layer, positions, cfg).float()
    got = b.qsa_attention_heads(q, gate, sel, st, layer, positions, cfg).float()
    assert got.shape == ref.shape
    ulp = ref.abs().clamp_min(2.0 ** -126) * 2.0 ** -7  # BF16 の 1 格子（相対 2^-7）
    assert bool(((got - ref).abs() <= ulp + 1e-30).all())
    bad = sel.clone()
    bad[0, 0], bad[0, 1] = 0, 0  # 重複は参照と同じく拒否
    with pytest.raises(ValueError, match="duplicate"):
        b.qsa_attention_heads(q, gate, bad, st, layer, positions, cfg)


@cuda
@needs_cuda
def test_cuda_qsa_attention_dispatches_to_the_head_batched_form_within_one_ulp() -> None:
    """CUDA: qsa_attention は head を束ねた形を使い、同じ device の参照（head ごと）との差は BF16 1 格子以内（実寸法の head）。"""
    cfg = Geometry()
    dev = "cuda:0"
    gen = torch.Generator().manual_seed(8)
    s, n, layer = 40, 2, 3
    # E-H14: CUDA の既定は QSA の常駐 buffer の経路。この検査は今の経路（参照の形の状態を参照 backend と共有する）を見るので明示で off
    b = TorchDeviceBackend(dev, qsa_resident=False)
    st = b.new_state(cfg, "t")
    k = (torch.randn(s, cfg.kv_heads, cfg.head_dim, generator=gen) * 0.5).to(BF).to(dev)
    v = (torch.randn(s, cfg.kv_heads, cfg.head_dim, generator=gen) * 0.5).to(BF).to(dev)
    b.kv_append(st, layer, k, v, k_scale=0.25)
    width = cfg.block_budget * 4 + 4
    positions = (s - 2, s - 1)
    sel = torch.full((n, width), -1, dtype=torch.int32)
    for row, pos in enumerate(positions):
        sel[row, : pos + 1] = torch.arange(pos + 1, dtype=torch.int32)
        sel[row, -1] = pos + 1
    sel = sel.to(dev)
    q = torch.randn(n, cfg.query_heads, cfg.head_dim, generator=gen).to(BF).to(dev)
    gate = torch.randn(n, cfg.query_heads, cfg.head_dim, generator=gen).to(BF).to(dev)
    calls: list[int] = []
    real = b.qsa_attention_heads

    def counting(*args: Any) -> Any:
        calls.append(1)
        return real(*args)

    b.qsa_attention_heads = counting  # type: ignore[method-assign]
    got = b.qsa_attention(q, gate, sel, st, layer, positions, cfg).float()
    b.finite_flush()
    ref = ReferenceBackend(dev).qsa_attention(q, gate, sel, st, layer, positions, cfg).float()
    assert calls == [1]
    ulp = ref.abs().clamp_min(2.0 ** -126) * 2.0 ** -7
    assert bool(((got - ref).abs() <= ulp + 1e-30).all())


@cuda
@needs_cuda
def test_cuda_linear_defers_the_finite_check_to_the_flush() -> None:
    """CUDA: FP8 と BF16 の linear は入力・重みの有限検査を呼出しで同期せず、forward 末の flush で BLOCK する。値は参照の式。"""
    dev = "cuda:0"
    codes, scale = _fp8(64, 256, 3)
    bf16_w = (torch.randn(32, 256) * 0.1).to(BF)
    b = TorchDeviceBackend(dev)
    placed, _ = b.place_weights({"f.weight": codes, "f.weight.scale": scale, "g.weight": bf16_w})
    x = (torch.randn(2, 256) * 0.3).to(BF).to(dev)
    ref = ReferenceBackend(dev)
    got_g = b.linear(x, placed, "g.weight")
    assert torch.equal(got_g, ref.linear(x, placed, "g.weight"))  # BF16 は参照と同じ式（行ごとの mv）
    b.finite_flush()
    bad = x.clone()
    bad[1, 7] = float("nan")
    b.linear(bad, placed, "f.weight")  # 呼出しでは BLOCK しない（同期しない）
    b.linear(bad, placed, "g.weight")
    with pytest.raises(BlockError, match="linear input"):
        b.finite_flush()


@cuda
@needs_cuda
def test_cuda_linear_f32_output_is_the_unrounded_accumulator() -> None:
    """CUDA: out_f32 の出力を BF16 へ丸めると BF16 出力と bit 一致し、参照の FP32 積和との相対 L2 は 1e-3 以下。"""
    dev = torch.device("cuda:0")
    codes, scale = _fp8(320, 10240, 2)
    w = fp8_linear.check_fp8_exact_bf16(codes.to(dev), scale.to(dev), "w")
    x = (torch.randn(4, 10240) * 0.3).to(BF).to(dev)
    for prec in (0, 1):
        f32 = fp8_linear.linear_cuda(x, w, prec=prec, out_f32=True)
        assert f32.dtype == torch.float32
        assert torch.equal(f32.to(BF), fp8_linear.linear_cuda(x, w, prec=prec))
        ref = ops.matmul_rows(x.float(), w.dense())
        assert float((f32 - ref).norm() / ref.norm()) <= 1e-3


@cuda
@needs_cuda
def test_cuda_hc_mix_matches_the_reference_within_the_floor() -> None:
    """CUDA: 実寸法の hc_mix（FP8）が参照（同じ device の dense_matrix 経路）と許容内（相対 L2 ≤ 1e-2、mixed と injection）。"""
    cfg = Geometry()
    dev = "cuda:0"
    for inject_bf16 in (False, True):
        w = _hc_weights(cfg, "layers.0.attn_hc.", seed=21, inject_bf16=inject_bf16)
        b = TorchDeviceBackend(dev)
        placed, _ = b.place_weights(w)
        x = (torch.randn(1, cfg.streams * cfg.hidden, generator=torch.Generator().manual_seed(4)) * 0.7).to(BF).to(dev)
        mixed, inj = b.hc_mix(x, placed, cfg, "layers.0.attn_hc.")
        b.finite_flush()
        ref_mixed, ref_inj = ReferenceBackend(dev).hc_mix(x, placed, cfg, "layers.0.attn_hc.")
        assert inj is not None and ref_inj is not None
        for got, ref in ((mixed, ref_mixed), (inj, ref_inj)):
            rel = float((got.float() - ref.float()).norm() / ref.float().norm())
            assert rel <= 1e-2, (inject_bf16, rel)
