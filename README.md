# vtrino-engine

Vtrino-V1-Flash専用のローカル推論エンジン（開発中）。pip名は `vtrino-engine`、import名は `vtrino_engine`、CLIは `vtrino`。
CUDAとMLXの共通制御層を持ち、同時実行は1件に限定する。旧vLLMプラグインの登録・runner差込みは廃止した。

第1段はP2T・履歴・配置schema・理論容量検査・配布ツールとCPU参照の切出しまで。
モデル実行器、CUDA/Metalの量子化KV kernel、CPU W4A16 lane、HTTP/SSE、FIFO実装は未実装。
`serve` はまだ無く、容量PASSでも推論可能を意味しない。GPU/MLX実機の資格は未取得。

## CPU検査

```sh
uv sync
uv run vtrino check --target nvidia-32gb-8gb
uv run vtrino check --target apple-32gb --json
uv run python -m pytest -q
uv run ruff check .
uv run mypy src
```

`--target` は設計寸法を使い実機を検出しない。終了コードは理論容量の可否で、`runtime_status` は別欄のBLOCK。
NVMe空きが未指定ならその検査は対象外と明示する。実環境の検査は `--model-config` と
`--hardware-json`（HardwareInfoのJSON）を指定し、既定では未実装runtimeを理由付きBLOCKにする。
`--capacity-only` を明示した場合だけ終了コードを容量で判定する。
設定は `--config settings.json` / `.yaml`。`--vtrino-<項目名のハイフン表記>` の明示CLI値が優先。
全項目は `uv run vtrino check --help`、型・値域は `VtrinoSettings.model_json_schema()` で確認できる。

## 既定配置（理論計画）

| 項目 | NVIDIA RAM32GB＋VRAM8GB | Apple unified32GB |
|---|---|---|
| backend | cuda | mlx（明示指定） |
| routed_all / ngram | nvme / nvme | nvme / nvme |
| prompt_pool / token_active | ram_gpu_cache / hybrid | streamed / gpu |
| 論理pool | p2t_budget_slots=6300 | 同じ6300 |
| pool_resident_bytes | null（論理pool全量のcanonical NVFP4） | 9663676416（9GiB、3495本） |
| pool_gpu_cache_bytes | 268435456（0.25GiB、canonicalと別計上） | 0 |
| decode_miss_compute / prefill_compute | cpu / gpu | gpu / gpu（missはSSD読込） |
| kv_mode / kv_placement | k_fp8_v_nvfp4 / ram_pinned | k_fp8_v_nvfp4 / unified |
| kv_gpu_budget_bytes | 0（明示GPU枠を超えるKVはRAM pinned） | 0 |
| max_total_tokens / max_output_tokens | 262144 / 65536 | 同じ |
| prefill_chunk_tokens | 1680 | 1680 |

prefill は新しい区間を先頭から `prefill_chunk_tokens`（既定 1,680）ずつ区切り、各区切りを 1 forward で計算する
（engine の `EngineConfig.prefill_chunk_tokens`、最後の区切りは残りの token）。
`{"backend":"mlx"}` でAppleの未指定項目だけが上記に解決される。明示配置は勝手に読み替えない。
NVIDIAはembedding/lm_headをRAM、残りnon-routedをGPUへ計上する保守案。
容量不足で長さ・pool・精度を縮小しない。32GBは32,000,000,000 bytesとして検査し、
OS、workspace、staging、indexer、GDN、checkpoint、cache複製、Metal上限を別に計上する。
Metal wired limitは変更しない。未実装の配置組合せは実行BLOCKのまま。

## 構成

- `p2t/`: NumPyのP1s/D1H・raw mass/tokensのEMA・effort・累積観測・turn記録。
- `config/`: schema、ハードウェア容量、配置別メモリ式。
- `dist/`: F形式のbuild/verify・tensor契約・有界I/O・厳密精度復元・校正。
- `kv/quant.py`: K FP8＋V NVFP4のCPU正本。
- `ngram/`: safetensorsのFP8行reader、bounded LRU、先読み。形式は `NGRAM_FORMAT.md`。
- `routed/`: 範囲reader、論理shared slot、転送規則。
- `server/contracts.py`: 単一requestの観測・寿命契約（HTTPなし）。
- `backends/cuda/`: torch依存の変換・copy・store等。`backends/mlx/` は配置先の枠。

core importでtorch/MLX/CUDAを読み込まない。`cuda` extraはtorchの候補版固定、`mlx` extraは空の枠。
`dev` はCPU検査用（torchのCPU演算も含む）。CUDA extraの導入はGPU資格の代用ではない。

## tool call の扱い（HTTP API）

- tool を渡した request では、生成の最初の `<tool_call>` 以降（後に続く本文を含む）を生成の終わりまで保留し、そこでまとめて解析する。
  stream（SSE）でも tool call の差分は生成の終わりに出る（途中で流した差分と最終の応答は一致する）。
- 崩れた tool call（未提示の tool 名・閉じない tool_call・schema に無い引数・型の合わない値など）は、その request だけの扱いにする。
  生成の本文をそのまま `content` で返し、`tool_calls` は返さない（1 つでも崩れていれば、正しい call も含めて全体を本文にする）。
  finish_reason は通常どおり（stop か length）。engine は止めず、次の request はそのまま処理する。
- 崩れた理由は応答の `x_vtrino.tool_call_malformed.reason`（stream は最後の finish の chunk）と、log の
  `tool_call_malformed: request=... reason=... chars=... total=...`（本文は出さず長さだけ）に出る。
- forward の BLOCK・非有限・資源の不足などの engine の障害は従来どおり engine を止める（その request は 502、以後は 503）。

## 配布形式の継承

既存Fのsafetensors・manifest・provenance・schema識別子を維持する。全expertを含み6300本に間引かない。
GDN in_proj_qkvは評価と同じ厳密BF16 QDQ。ModelOpt表記は配布metadataであり、
専用backendのactivation FP8化を許可しない。計算はA16を後段で実装する。
`dist.require_runtime` は旧名を保持したF形式の互換検査で、専用engine実行資格ではない。

```sh
uv run python -m vtrino_engine.dist.build --help
uv run python -m vtrino_engine.dist.verify --help
VTRINO_P2T_HF_ROOT=/path/to/hf-prouter uv run python -m pytest -q tests/test_p2t.py tests/test_p2t_history_regression.py
```

実F全量の変換・全payload同値・実モデル実行・性能は未確認。重みの配布先予定は `HadronML/Vtrino-V1-Flash`。
コードはApache-2.0。Qwen由来のモデル重みの条件は別。流用はMIT/Apache-2.0のみで、出典は `THIRD_PARTY_NOTICES`。
