"""drafter（vLLM 形式 NVFP4-QDQ artifact）の exact 検査（E-H15-4 段 2c・host の CPU 段で実行、GPU は使わない）。

目的: artifact の 36 線形（BF16 の QDQ 値）が、Engine の NVFP4（U8 packed・F8_E4M3 group16・F32 global）へ
詰めて戻すと BF16 と bit 一致することを、全 36 本で確かめる。格子に乗らない値があれば BLOCK（黙って丸めない）。

入力: artifact の model.safetensors（host の作業 dir。Mac には無い）。
使い方（host、repo を cwd に）:
  <runtime python> scripts/drafter_exact.py --weights <model.safetensors> --out <report.json>

出力: 1 行の JSON（検査した線形数・全 bit 一致の有無・各 tensor の global・失敗の理由）。標準出力は要約だけ。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    """36 線形を詰めて戻し、BF16 と bit 一致を確かめる。失敗は BLOCK（rc 2）。"""
    import torch
    from safetensors import safe_open

    from vtrino_engine.backends.reference.drafter_nvfp4 import nvfp4_global, nvfp4_pack_matrix
    from vtrino_engine.backends.reference.ops import nvfp4_decode
    from vtrino_engine.dist.drafter_convert import match_header, read_header
    from vtrino_engine.dist.drafter_layout import is_linear
    from vtrino_engine.errors import BlockError

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    try:
        plan = match_header(read_header(a.weights))
        results: dict[str, dict[str, object]] = {}
        with safe_open(str(a.weights), framework="pt", device="cpu") as f:
            for name in plan.linear:
                w = f.get_tensor(name).to(torch.float32)
                global_ = nvfp4_global(w)
                # 学習側の QDQ 値（BF16）を Engine の規則で詰めて戻す。格子外は BlockError。
                data, block = nvfp4_pack_matrix(w.to(torch.bfloat16), global_)
                back = nvfp4_decode(data, block, global_.reshape(()))
                ok = bool(torch.equal(back, w.to(torch.bfloat16)))
                results[name] = {"bit_exact": ok, "global": float(global_)}
                if not ok:
                    raise BlockError(f"BLOCK drafter not bit-exact after NVFP4 pack: {name}")
        assert all(is_linear(n) for n in plan.linear)
        report = {"status": "EXACT", "linear": len(results), "kept": len(plan.kept), "tensors": results}
        a.out.write_text(json.dumps(report, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({"status": "EXACT", "linear": len(results), "kept": len(plan.kept)}))
        return 0
    except BlockError as exc:
        print(json.dumps({"status": "BLOCK", "error": str(exc)}))
        return 2


if __name__ == "__main__":
    sys.exit(main())
