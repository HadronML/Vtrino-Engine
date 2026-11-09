# Vtrino-vLLM

Vtrino-V1-Flash（HadronML）を vLLM 0.31.0 で動かすためのプラグイン（`vtrino-vllm`）。開発中。

- P2T: prompt router が request ごとに選ぶ expert pool で、token router の top-k 前に mask する。
- routed expert・N-gram（PLE 表）の置き場所を設定で選べる（GPU / CPU / NVMe）。
- KV cache を K FP8 ＋ V NVFP4 で格納する。

重みは Hugging Face `HadronML/Vtrino-V1-Flash`（準備中）。
コードのライセンスは Apache-2.0。モデルの重みは Qwen のライセンス条件に従う（別物）。

部品C（N-gram の3配置）は CPU toy 検証済み。既存 Engram の CPU/GPU 配置と、
NVMe mmap＋上限付き LRU＋先読みを実装。設定・部品Fの safetensors 契約・性能の式は
`docs/ngram-format-v1.md`。実 vLLM/GPU/全表・実 NVMe 性能は未検証。
