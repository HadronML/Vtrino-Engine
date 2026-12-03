"""実寸の幅・48 層・実語彙の procedural 配布を、少ない RAM で作る（測定専用、E-H18 B）。

使い方（Engine の repo の root で）: uv run python scripts/make_mlx_realwidth_procedural.py <出力 dir> [budget]
出力は約 5.7GB、作成時の RAM の最大は約 2.8GB（M2・約 6 分）。SHA は <出力 dir>.sha256 に書く。

既存の `tests.test_procedural_routed._write_procedural` をそのまま使い、次の 2 点だけを差し替える:
- `synthetic_model`: 4 層分（GDN 3・QSA 1）だけ乱数で作り、層 L には層 L%4 の同じ tensor を割り当てる（PLE は層 1 だけ）。
- `_fp8`: 同じ tensor の FP8 化を 1 回にして結果を共有する（48 層分の FP8 を RAM に持たない）。
値は層の間で同じになるが、時間の測定（計算量・読む bytes）には影響しない。品質の検査には使わない。
"""
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tests.test_procedural_routed as tp
from vtrino_engine.backends.base import Geometry

out = Path(sys.argv[1])
budget = int(sys.argv[2]) if len(sys.argv) > 2 else 5500
if out.exists():
    sys.exit(f"BLOCK output exists: {out} (refusing to overwrite)")
g = replace(Geometry(), ngram_base=13, vocab_divisor=128)
real_synth = tp.synthetic_model
real_fp8 = tp._fp8


def small_synth(cfg, *a, **k):  # type: ignore[no-untyped-def]
    m = real_synth(replace(cfg, layers=4), *a, **k)
    ple = {f"layers.{i}.ple." for i in cfg.ple_layers}
    w = {}
    for name, v in m.weights.items():
        if not name.startswith("layers."):
            w[name] = v
            continue
        idx = int(name.split(".")[1])
        rest = name.split(".", 2)[2]
        for layer in range(idx, cfg.layers, 4):
            key = f"layers.{layer}.{rest}"
            if rest.startswith("ple.") and f"layers.{layer}.ple." not in ple:
                continue
            w[key] = v
    m.weights.clear()
    m.weights.update(w)
    kv = {layer: m.kv_scale[layer % 4] for layer in range(cfg.layers) if layer % 4 in m.kv_scale}
    m.kv_scale.clear()
    m.kv_scale.update(kv)
    return m


cache: dict[int, object] = {}


def shared_fp8(value):  # type: ignore[no-untyped-def]
    key = id(value)
    if key not in cache:
        cache[key] = (value, real_fp8(value))
    return cache[key][1]  # type: ignore[index]


tp.synthetic_model = small_synth
tp._fp8 = shared_fp8
t = time.time()
tp._write_procedural(out, g)
if budget != 5500:  # manifest の budget だけを書き換える（Engine の --budget と一致させる。下限 480）
    import json

    m = json.loads((out / "vtrino-manifest.json").read_text())
    m["budget"] = budget
    (out / "vtrino-manifest.json").write_bytes(json.dumps(m).encode())
sha = __import__("hashlib").sha256((out / "vtrino-manifest.json").read_bytes()).hexdigest()
(out.parent / (out.name + ".sha256")).write_text(sha + "\n")
print(f"WROTE {out} sha={sha} layers={g.layers} {time.time() - t:.1f}s")
