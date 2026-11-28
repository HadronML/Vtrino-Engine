# vtrino-engine

Vtrino-V1-Flash専用のローカル推論エンジン（開発中）。pip名は `vtrino-engine`、import名は `vtrino_engine`、CLIは `vtrino`。
CUDAとMLXの共通制御層を持ち、同時実行は1件に限定する。旧vLLMプラグインの登録・runner差込みは廃止した。

現在はモデル実行器、動的P2T/LRU、CPU W4A16、HTTP/SSE/FIFO、CUDA/MLX backendを実装している。
H15-2 は production D1・combined digest・drafter再梱包の入口・共通実効設定をCPU toyで検証する段階。
`serve` の存在や理論容量PASSは、実モデルでの起動資格を意味しない。H14 P1はCPU検証済み・GPU未検証の保護差分。
実drafterの再梱包と、最終policyでの実重み・CUDA/Metalの配置/peak/性能確認は後段。

## CPU検査

```sh
uv sync
uv run vtrino check --target nvidia-32gb-12gb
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

## 実配布の起動設定（H15-2、CPU基盤）

`serve --root PATH --manifest-sha256 SHA --backend reference|torch|mlx` は外部pin → schema/filesの全SHA → asset → payloadの順に検査する。
`--config settings.json|yaml` と明示CLI（`--p2t-threshold`、`--p2t-token-cap`、`--p2t-layer-cap`、`--p2t-prefill-cap`、
`--p2t-selection`、`--p2t-budget-slots`、長さ・chunk）を共通の実効planへ解決する。明示CLI > config > 配布の既定。
配布のpolicy/budgetと矛盾する指定はBLOCK。最終policyは `.01 / 96 / 2 / 8 / refill`、論理LRUは5,500。
旧policyの配布は `--allow-legacy-policy` の明示互換経路だけで読み、新既定へ黙って変換しない。

投機は未指定なら配布drafterの既定block。Engine の既定は暫定の 4（最終は 2026-11-17 の事前登録判定まで仮。receipt に provisional を出す）。`--speculative off` または `1` はoff（検証B1）。
configの `speculative_block` はCLIで未指定の時だけ使う。新metadataは `default_block` と `supported_blocks` を分離するが、
B2はschemaだけでruntimeはBLOCK、既存B4/B8の振る舞いを維持する。drafter無しのautoは理由付きBLOCK。
MLXのauto/dynamicを入口で一律拒否せず、既存の能力検査と同じ実効planによる容量gateへ渡す。黙ったfixed/offへの退避はしない。

起動logと `Engine.routing_receipt.execution` に実効policy・budget・D1のrepo/revision/SHA・block・reserve・長さを記録する。
予備は `(token_cap + 48) × max(1, B)`、最終B8は1,152 slot、offは144 slot。容量式は理論計画であり、
FP8 headのBF16全復元・drafter（暫定NVFP4、0.509 GiB）・全tap（窓渡しで有界）の実peakと実配置資格はH15-3で確かめる。会話の保存は boundary 1 個分（長さ・小状態のコピー、KV の全量コピーなし）を計上する（段c の式。旧 2 個ぶんの KV 式は廃止）。
Apple32の既定B8は現式でも容量BLOCK（理由は Metal 推奨上限の超過）。nvidia-32gb-8gb は退役（VRAM 12GB が最低）し、案内付きで BLOCK する。
nvidia-32gb-12gb の 262K 既定（投機 4・B1/B4/B8）は段c の式で容量 PASS（理論値。実配置の資格は別 gate、runtime は未実装で BLOCK）。長さを黙って縮めない。

配布builderは `materials.drafter` と `drafter` metadataを任意で受け、Engine exact-name/F32 safetensorsと形状configの再梱包済み材料を
build → verify → loaderへ同じ契約で渡す。未知のvLLM形式を推測変換しない。実artifactの変換完了を意味しない。
D1 pinは `da254c3236bad0f07ce866db59ce283c92c3f9ce`。元combinedのprefill/D1H両familyのdigestを検査してからprefillを出力し、
source budget6,300 → output5,500の来歴を保持する（実行のdecodeはD1）。

## 既定配置（理論計画）

| 項目 | NVIDIA RAM32GB＋VRAM12GB（8GB は退役・BLOCK） | Apple unified32GB |
|---|---|---|
| backend | cuda | mlx（明示指定） |
| routed_all / ngram | nvme / nvme | nvme / nvme |
| prompt_pool / token_active | ram_gpu_cache / hybrid | streamed / gpu |
| 論理pool | p2t_budget_slots=5500 | 同じ5500 |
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
NVIDIAの理論式はembeddingをRAM、lm_headを含む残りnon-routedをGPUへ計上する。実配置との一致はH15-3のgate。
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
- `server/`: 単一request、FIFO、HTTP/SSE、tool/reasoning、観測・寿命契約。
- `backends/`: CPU参照、torch device/CUDA、MLX。配置と実機資格は構成ごとに検査する。

core importでtorch/MLX/CUDAを読み込まない。`cuda` extraはtorch/FLAの固定版、`mlx` extraはMLXの固定版。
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
GDN in_proj_qkvは評価と同じFP8 code＋BF16 scaleを保持する（旧BF16 QDQへの展開を廃止）。ModelOpt表記は配布metadataであり、
専用backendのactivation FP8化を許可しない。計算はA16。
`dist.require_runtime` は旧名を保持したF形式の互換検査で、専用engine実行資格ではない。

```sh
uv run python -m vtrino_engine.dist.build --help
uv run python -m vtrino_engine.dist.verify --help
VTRINO_P2T_HF_ROOT=/path/to/hf-prouter uv run python -m pytest -q tests/test_p2t.py tests/test_p2t_history_regression.py
```

実F全量の変換・全payload同値・実モデル実行・性能は未確認。重みの配布先予定は `HadronML/Vtrino-V1-Flash`。
コードはApache-2.0。Qwen由来のモデル重みの条件は別。流用はMIT/Apache-2.0のみで、出典は `THIRD_PARTY_NOTICES`。

## 12GB 級の閾値と host RAM（E-H15-4、設計値。実機は未測定）

- VRAM の閾値: 最低 12,227 MiB（11.94 GiB）。target `nvidia-12gb-5070`（`config/hardware.py`）がこの値で、RTX 3060 の 12,288 MiB（12.00 GiB）の target `nvidia-32gb-12gb` と同じ計画式（`config/placement.py`）を使う。`nvidia-32gb-8gb` は退役（案内付き BLOCK）。
  未満を機械的に BLOCK する検査は本段では追加していない（閾値は設計上の値）。
- 実機の判定: gpu_slots は当日の `mem_get_info` の total で式を回す（`serve` の実経路）。margin（仮値 1 GiB）は当日の VRAM peak の実測で決める。
- host RAM の閾値: 設計 target の RAM は 32,000,000,000 B（32 GB、約 29.80 GiB）。計画の CPU 合計は 23.63 GiB（約 25.37 GB、`kv_placement=gpu`・12GB 既定の計算値）で、設計上は 32 GB に収まる。
- Vast の host の RAM は 47〜63 GB で、32 GB 構成を正確には再現できない。よって判定は host の RAM の大きさではなく、**Engine の RSS（プロセスの peak）が 32,000,000,000 B 以下に収まるか**で行う（実測・当日）。
- 5070 の RAM（32 GB）は設計値で、未確定（`hardware.py` の注記）。
