# Vtrino-vLLM

Vtrino-V1-Flash（HadronML）を vLLM 0.31.0 で動かすためのプラグイン（`vtrino-vllm`）。開発中。

- P2T: prompt router が request ごとに選ぶ expert pool で、token router の top-k 前に mask する。
- routed expert・N-gram（PLE 表）の置き場所を設定で選べる（GPU / CPU / NVMe）。
- KV cache を K FP8 ＋ V NVFP4 で格納する。

仕様は `docs/spec-v1.md`。重みは Hugging Face `HadronML/Vtrino-V1-Flash`（準備中）。
コードのライセンスは Apache-2.0。モデルの重みは Qwen のライセンス条件に従う（別物）。
