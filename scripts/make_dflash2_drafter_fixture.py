"""DFlash2 drafter の学習側 `draft_block` を toy 形状で実行し、Engine 実行器の照合 fixture を作る。

学習側（Vtrino-V1-Flash の src）は `--v1-flash` で明示的に import する。実重みは使わず、乱数（固定 seed）の toy だけを使う。
Engine 側の import は一切しない（この script は学習側の式を正本として記録するだけ）。

toy 形状は Vtrino-V1-Flash の `tests/gb2_dflash2_toy.py`（toy_spec・toy_drafter）と同じ寸法。
codebook は学習側 toy では 0 のまま（selector が退化して greedy walk が単純 argmax と区別できない）ため、
この fixture だけ乱数にして walk の経路を検査できるようにする。

出力（既定: Engine の tests/fixtures/dflash2/）:
- drafter_toy.safetensors: 重み（checkpoint 形式の名前）・case ごとの HC tap・embed・lm_head と、学習側の出力。
- drafter_toy.json: 形状・case・手順・判定基準（許容は実行前に宣言した値）。

実行例（Engine の repo で、V1-Flash の環境を使う）:
  VTRINO_V1_FLASH_ROOT=/path/to/Vtrino-V1-Flash python scripts/make_dflash2_drafter_fixture.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

SEED = 20261117
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "dflash2"
# 学習側の toy 形状（tests/gb2_dflash2_toy.py と同じ寸法）
VOCAB = 20
HIDDEN = 32
LAYER_IDS = (5, 15, 25, 35, 45)
STREAMS = 4
MASK_ID = 3
RANK = 4
TOP_K = 3
GROUP = 16
TAPS = 2
WINDOW = 3
HEADS, KV_HEADS, HEAD_DIM, INTERMEDIATE, THETA, EPS = 4, 2, 8, 48, 10000.0, 1e-6
BLOCKS = (4, 8)
# 事前宣言の判定基準（実行前に固定）: 草案・候補・経路は完全一致。hidden・logits は最大絶対誤差 1e-5 以下。
TOLERANCE = {"draft_tokens": "exact", "candidates": "exact", "path": "exact", "hidden_max_abs": 1e-5, "logits_max_abs": 1e-5}
# anchor の絶対位置 t と anchor_id（anchor_id は mask と重ならない値）。tap は位置 0..t の行（t+1 行、
# 行 t は anchor 自身の HC）。文脈は上流の推論と同じく [lo, t) だけ（anchor の行は入らない）、block の RoPE は t から。
# 学習側の式は V1-Flash b6983a2 の DraftRecorder.hidden_float（lo = max(0, t+1-window)、context_start=lo）。
WINDOW_LO_RULE = "lo = max(0, t + 1 - window)"
CASES = (
    {"name": "c0", "anchor_pos": 11, "anchor_id": 7},
    {"name": "c1", "anchor_pos": 4, "anchor_id": 11},
)


def main() -> None:
    """学習側の式を実行し、fixture の 2 ファイルを書く。既存の出力は上書きする（再生成は決定的）。"""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    default_v1 = os.environ.get("VTRINO_V1_FLASH_ROOT")
    parser.add_argument("--v1-flash", type=Path, default=Path(default_v1) if default_v1 else None,
                        help="Path to Vtrino-V1-Flash repo (or set VTRINO_V1_FLASH_ROOT)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if args.v1_flash is None:
        parser.error("--v1-flash or VTRINO_V1_FLASH_ROOT is required")
    sys.path.insert(0, str(args.v1_flash / "src"))  # 学習側の正本を明示的に読む

    import torch
    from safetensors.torch import save_file
    from vtrino.train import gb2_dflash2_backbone as bb
    from vtrino.train import gb2_dflash2_measure as d2m
    from vtrino.train import gb2_dflash2_run as run

    torch.set_num_threads(1)
    spec = d2m.DraftSpec(block_size=8, mask_token_id=MASK_ID, target_layer_ids=LAYER_IDS, selector_rank=RANK,
                         selector_top_k=TOP_K, conv_group_size=GROUP, conv_kernel_size=TAPS, num_hidden_layers=5,
                         hidden_size=HIDDEN, vocab_size=VOCAB)
    shape = bb.BackboneShape(hidden=HIDDEN, layers=5, heads=HEADS, kv_heads=KV_HEADS, head_dim=HEAD_DIM,
                             intermediate=INTERMEDIATE, context_features=spec.context_features, conv_group=GROUP,
                             conv_taps=TAPS, block=8, window=WINDOW, rope_theta=THETA, eps=EPS)
    torch.manual_seed(SEED)
    model = bb.DFlash2Drafter(shape, vocab=VOCAB, selector_rank=RANK).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("codebook"):
                p.copy_(torch.randn(p.shape))
            elif "norm" in name or "base_kernel" in name:
                p.add_(0.1 * torch.randn(p.shape))

    tensors: dict[str, torch.Tensor] = {}
    # 学習側の checkpoint 形式（backbone. を外した名前）で重みを保存する。
    for name, value in model.state_dict().items():
        key = name.removeprefix("backbone.")
        tensors[f"weights/{key}"] = value.detach().clone().contiguous()
    gen = torch.Generator().manual_seed(SEED + 1)
    embed = (0.5 * torch.randn(VOCAB, HIDDEN, generator=gen)).to(torch.bfloat16)
    lm_head = (0.5 * torch.randn(VOCAB, HIDDEN, generator=gen)).to(torch.bfloat16)
    tensors["embed"] = embed
    tensors["lm_head"] = lm_head

    results: dict[str, Any] = {}
    for case in CASES:
        anchor_pos, anchor_id = int(case["anchor_pos"]), int(case["anchor_id"])
        # HC の生値 [N, streams*H] → 学習側 hc_mean → BF16 へ丸める（Engine の taps の値域と同じ）。
        # 行は位置 0..anchor_pos（anchor 自身の行を含む）。
        taps: list[torch.Tensor] = []
        for k in LAYER_IDS:
            raw = torch.randn(anchor_pos + 1, STREAMS * HIDDEN, generator=gen)
            mean = run.hc_mean(raw, streams=STREAMS, hidden_size=HIDDEN).to(torch.bfloat16)
            taps.append(mean)
            tensors[f"{case['name']}/tap{k}"] = mean.contiguous()
        # 学習側 DraftRecorder.hidden_float と同じ窓: lo = max(0, t+1-window)、文脈は [lo, t)（anchor の行は入らない）。
        window = int(shape.window)
        lo = max(0, anchor_pos + 1 - window)
        with torch.no_grad():
            stacks = [t[lo:anchor_pos] for t in taps]
            context = model.backbone.project_context(run.stack_context([t.float() for t in stacks], spec))
            for block in BLOCKS:
                out = run.draft_block(model, spec, context=context, anchor_id=anchor_id, embed=embed,
                                      lm_head=lm_head, block=block, return_logits=True, return_hidden=True,
                                      context_start=lo)
                prefix = f"{case['name']}/b{block}"
                tensors[f"{prefix}/hidden"] = out["hidden"].detach().float().contiguous()
                tensors[f"{prefix}/logits"] = out["logits"].detach().float().contiguous()
                tensors[f"{prefix}/draft"] = torch.tensor(out["draft_tokens"], dtype=torch.int64)
                tensors[f"{prefix}/candidates"] = torch.tensor(out["candidate_ids"], dtype=torch.int64)
                tensors[f"{prefix}/path"] = torch.tensor(out["path_indices"], dtype=torch.int64)
                top1 = [row[0] for row in out["candidate_ids"]]
                tensors[f"{prefix}/argmax"] = torch.tensor(top1, dtype=torch.int64)
                results[f"{case['name']}-b{block}"] = {
                    "draft": out["draft_tokens"],
                    "argmax_top1": top1,
                    "walk_differs_from_argmax": out["draft_tokens"] != top1,
                }

    args.out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.out / "drafter_toy.safetensors"))
    meta = {
        "schema": "vtrino.engine.dflash2-drafter-toy.v1",
        "source": "Vtrino-V1-Flash src/vtrino/train/gb2_dflash2_run.py draft_block（+ backbone・measure の式）",
        "seed": SEED,
        "torch": torch.__version__,
        "shape": {"vocab": VOCAB, "hidden": HIDDEN, "layer_ids": list(LAYER_IDS), "streams": STREAMS, "mask_id": MASK_ID,
                  "rank": RANK, "top_k": TOP_K, "group": GROUP, "taps": TAPS, "window": WINDOW, "heads": HEADS,
                  "kv_heads": KV_HEADS, "head_dim": HEAD_DIM, "intermediate": INTERMEDIATE, "rope_theta": THETA,
                  "eps": EPS, "layers": 5},
        "blocks": list(BLOCKS),
        "cases": list(CASES),
        "tolerance": TOLERANCE,
        "results": results,
        "dtypes": {"taps": "bf16", "embed": "bf16", "lm_head": "bf16", "weights": "fp32", "output_hidden": "fp32",
                   "output_logits": "fp32"},
    }
    (args.out / "drafter_toy.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                                               encoding="utf-8")
    for name, info in results.items():
        print(f"{name}: draft={info['draft']} argmax={info['argmax_top1']} walk_differs={info['walk_differs_from_argmax']}")
    print(f"wrote {args.out / 'drafter_toy.safetensors'} ({len(tensors)} tensors)")


if __name__ == "__main__":
    main()
