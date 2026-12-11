# vtrino-engine

Vtrino-V1-Flash専用のローカル推論エンジン（開発中）。pip名は `vtrino-engine`、import名は `vtrino_engine`、CLIは `vtrino`。
CUDA（torch）と MLX（Apple Metal）の共通制御層を持ち、同時実行は1件に限定する。旧 vLLM プラグインの登録・runner 差込みは廃止した。

## 現在の状態（2026-11-29）

- 実重みで、NVIDIA RTX 3060 12GB 1 枚の host で `serve` が起動し、tool を使う会話が動いた（2026-11-28〜29）。確認したのは 1 本の会話系列（tool 呼出し→結果→続き→書換え→cancel→新しい会話）で、品質の評価ではない。
- 速さは実測の値（256 token 生成、RTX 3060 12GB、記録のみ）: 投機 block 4 で約 2.3 tok/s、投機なしで約 3.1 tok/s。prefill 約 47 tok/s。品質（DeepSWE 等）は未測定。
- 未確認: Apple（MLX）の実重み、RTX 5060・RTX PRO 6000 の実機、block 8 の実行、boundary（prompt-prefix）の再利用の実機での動作、RSS の上限（計上より多い）。
- 検証の状態と根拠は `technical_note.md` を正本とする。`serve` の存在や理論容量 PASS は、実モデルでの起動資格を意味しない。

## CPU 検査

```sh
uv sync
uv run vtrino check --target nvidia-32gb-12gb
uv run vtrino check --target nvidia-12gb-5070
uv run vtrino check --target apple-32gb --json
uv run python -m pytest -q
uv run ruff check .
uv run mypy src
```

`--target` は設計寸法を使い実機を検出しない。終了コードは理論容量の可否で、`runtime_status` は別欄の BLOCK。
2026-11-29 の実行: `nvidia-32gb-12gb` は容量 PASS・runtime BLOCK（理由: NVMe の `nvme_dir` 未指定）。`nvidia-12gb-5070` も容量 PASS・runtime BLOCK（同じ理由）。
NVMe 空きが未指定ならその検査は対象外と明示する。実環境の検査は `--model-config` と `--hardware-json`（HardwareInfo の JSON）を指定し、既定では未実装 runtime を理由付き BLOCK にする。
`--capacity-only` を明示した場合だけ終了コードを容量で判定する。
設定は `--config settings.json` / `.yaml`。`--vtrino-<項目名のハイフン表記>` の明示 CLI 値が優先。
全項目は `uv run vtrino check --help`、型・値域は `VtrinoSettings.model_json_schema()` で確認できる。

## 実配布の起動（serve）

```sh
uv run vtrino serve --root PATH --manifest-sha256 SHA --backend reference|torch|mlx [--device cuda:0]
```

- `--root` の配布は外部 pin（`--manifest-sha256`）→ schema/files の全 SHA → asset → payload の順に検査する。pin が違えば起動しない。
- `--backend` は明示が必須（黙って既定を選ばない）。`--device` は `torch` のときだけ指定する。`--gpu-slots` は `torch` のときだけ指定する。指定しない場合の既定は配置の式 `floor((VRAM − margin − 固定 GPU) / expert)` で決まる（12GB 構成の実機では 729）。明示値は式より優先する。
- P2PR（Prompt-to-Pool Routing）: prompt から層ごとの expert の pool を選ぶ仕組み。旧称 P2T で、コード・CLI・設定のキーでは今も `p2t` と書く。
- `--config settings.json|yaml` と明示 CLI（`--p2t-threshold`、`--p2t-token-cap`、`--p2t-layer-cap`、`--p2t-prefill-cap`、`--p2t-selection`、`--p2t-budget-slots`、長さ・chunk）を共通の実効 plan へ解決する。明示 CLI > config > 配布の既定。配布の policy/budget と矛盾する指定は BLOCK。
- `--speculative auto|off|1|4|8`。未指定なら配布 drafter の既定 block。`off` と `1` は投機なし（検証 B1）。config の `speculative_block` は CLI で未指定のときだけ使う。
- 旧 policy の配布は `--allow-legacy-policy` の明示互換経路だけで読み、新既定へ黙って変換しない。
- 起動 log と `Engine.routing_receipt.execution` に、実効 policy・budget・D1 の repo/revision/SHA・block・reserve・長さを記録する。

## 既定の値（現在）

| 項目 | 値 | 注記 |
|---|---|---|
| P2PR policy | 48 層別閾値 `LAYER_THRESHOLDS_14`（0.005–0.030、平均 ~14 読込/tok、基準 .015） / token 上限 96 / 層上限 2 / prefill 上限 8 / refill | 2026-12-11 昇格（旧一律 .015・旧 `.005/16/2` は `--allow-legacy-policy` 互換） |
| 論理 LRU | 5,500 slot | 配布の budget。旧 6,300 は履歴 |
| 投機 block | 既定 4（暫定） | 配布の `supported_blocks` は [4, 8] |
| 予備 slot | `(token_cap + 48) × max(1, B)` | B8 は 1,152、B4 は 576、投機 off は 144 |
| prefill 区切り | 2,560 token | `prefill_chunk_tokens`（8GB VRAM 環境は `--prefill-chunk-tokens 1680` で縮小可） |
| CUDA 高速経路 | 既定 on（`--backend torch --device cuda:N`） | `--prefill-fast`・`--ram-handshake`・`--ram-handshake-loads`・`--spec-state-capture`・`--drafter-shared-head`・`--verify-graph`（kv_host 時）・`--routed-int8`・`--expert-prefetch`・`--prefetch-rule`・`--gpu-standin balanced`（`--no-...` / `--gpu-standin 0` で個別無効化可） |
| 長さ | 最大 262,144 入力、65,536 出力 | 長さを黙って縮めない |
| routing 経路 | CUDA graph が有効なら device routing の check、CPU と cuda_graphs off は host | `Engine.routing_receipt` に出る |
| KV | K FP8 ＋ V NVFP4（`kv_mode=k_fp8_v_nvfp4`）、12GB/8GB CUDA は `ram_pinned` 自動選択 | `bf16` は比較用 |
| GPU 段の slot 数 | 式 `floor((VRAM − margin − 固定 GPU) / expert)` | RTX 3060 12GB 実機では約 1,695 slot（`drafter_shared_head` + Triton QSA 還元込み） |

## 構成（ハードウェアの target）

| target | 状態 |
|---|---|
| `nvidia-32gb-12gb`（RAM 32GB ＋ VRAM 12GB、RTX 3060 の 12,288 MiB） | 最低構成。理論容量は PASS。RTX 3060 で serve の起動と会話を確認（`real-model-verified`、1 本の系列） |
| `nvidia-12gb-5070`（VRAM 12,227 MiB の閾値） | 理論容量 PASS。実機は未確認。5070 の RAM（32GB）は設計値で未確定 |
| `nvidia-32gb-8gb` | 対象外（2026-12-07 のユーザー決定で Mac 以外は RAM 32GB＋VRAM 12GB に絞る方向。`check` の理論値は参考） |
| `nvidia-24gb-12gb` | 対象外（同上） |
| `apple-32gb` | 全常駐で投機なし（B1）は容量 PASS。既定の B4（Metal 25.38GiB）と B8（26.86GiB）は Metal 推奨上限 24.96GiB を超えて容量 BLOCK（扱いは未決）。実機は未確認 |

host RAM の判定は、設計 target の RAM（32,000,000,000 B）を基準に、Engine の RSS（プロセスの peak）で行う。Vast の host の RAM は 47〜63GB で 32GB 構成を正確には再現できない。3060 の実機では RSS（RssAnon）が 30.4〜33.2GiB で枠を超えた（原因は未特定）。

## 配布の組立て（最終配布の材料）

- 組立て driver: `scripts/assemble_final.py`（段 `plan` / `build` / `verify` / `preflight` / `report`。各段は個別に再実行できる）。
- drafter: `scripts/drafter_repack.py`（BF16 QDQ artifact → Engine の config と safetensors。global は外部入力、推測しない）と `scripts/drafter_exact.py`（exact 検査）。
- 材料の取得: `scripts/fetch_plan_materials.sh`、N-gram の pin: `scripts/make_source_ngram_pins.py`。
- 配布の manifest は外部 pin で検査する（組立ての実機記録の manifest SHA は `technical_note/03-part-f-dist.md`）。配布物は HF へ送らず削除してよい（材料と plan・pin から再現できる）。

## 配布形式

- 重みは safetensors。routed expert は NVFP4、drafter は暫定 NVFP4（線形 36 本）、残りは BF16 または FP8（dense FP8 変種）。
- decode router は PromptRouter-D1、prefill router は P1s。`D1H` は配布に入れない。
- drafter（DFlash2）の配布形式は暫定 NVFP4。FP8 の lm_head は BF16 へ厳密に復元して使う（この BF16 複製の削減は未実装）。

## tool call の扱い（HTTP API）

- tool を渡した request では、生成の最初の `<tool_call>` 以降（後に続く本文を含む）を生成の終わりまで保留し、そこでまとめて解析する。stream（SSE）でも tool call の差分は生成の終わりに出る。
- 崩れた tool call（未提示の tool 名・閉じない tool_call・schema に無い引数・型の合わない値など）は、その request だけの扱いにする。生成の本文をそのまま `content` で返し、`tool_calls` は返さない（1 つでも崩れていれば、正しい call も含めて全体を本文にする）。engine は止めない。
- 崩れた理由は応答の `x_vtrino.tool_call_malformed.reason`（stream は最後の finish の chunk）と log に出る（本文は出さず長さだけ）。
- forward の BLOCK・非有限・資源の不足などの engine の障害は従来どおり engine を止める（その request は 502、以後は 503）。

## 既知の制限

- 実機の RSS（RssAnon 30.4〜33.2GiB）は 32GB 構成の枠（29.80 GiB）を超える（原因未特定）。
- 12GB 級の VRAM の閾値（12,227 MiB）は nvidia-smi の値から決めたが、比べる値は torch の `mem_get_info` の total（3060 で 11,908 MiB）で、物差しが揃っていない（未修正）。
- 投機の block 8 は実行時に未対応（BLOCK）。block の最終決定は未決。
- 会話の続き（splice）は、client が直前 turn の `reasoning_content` を返さなくても、生成したときの思考込みの token 列で続ける（2026-11-11 の決定）。そのため、同じ messages を組み立て直して全 prefill した出力とは一致しない（仕様）。
- boundary（prompt-prefix）の再利用は、前回の prompt の末尾の生成の見出しが次の request で一致しないため、実際には使われない（全 prefill になる）。
- MLX（Apple）の実重み・速さは未確認。MLX の forward は CPU 参照と層を経て差が出る（toy で 10,451 vs 10,461 の読込み数の差）。
- 速さは上の実測のみ。最適化（E-H14 P2 と step の固定 overhead）は未着手。
- HTTP の tool 呼出しのテスト（`test_tool_call_malformed.py`・`test_server_http.py`、CPU）は、並行の CPU 負荷で無通信 60 秒の timeout を超えて落ちうる（単独は通る。実装の待ちではなく prefill の遅れと記録）。

## 検証の詳細

- 状態と根拠: `technical_note.md`（正本）、分野別の詳細: `technical_note/`。
- 状態の区分: `implemented` / `toy-verified`（CPU・Mac の toy）/ `gpu-verified`（条件を併記）/ `real-model-verified`（実重み）/ `real-model-pending`。

## ライセンス

コードは Apache-2.0。Qwen 由来のモデル重みの条件は別で、出典は `THIRD_PARTY_NOTICES`。
