# Vtrino 配布用推論エンジン（vLLM 0.31.0 プラグイン）実装仕様 v1

作成 2026-11-10。決定記録は `gb-v1/decisions.md` の 2026-11-10 の各節、比較調査は `gb-v1/engine-plugin-survey/report.md`。

## 0. 前提
- 本体: vLLM 0.31.0（torch 2.13.0、flashinfer-python 0.7.0.post1、fla-core 0.5.2）に版固定。本体は fork しない。
- 形: pip パッケージ（仮名 `vtrino-vllm`）。`vllm.general_plugins` の entry point で全 process に読み込む。正式な拡張点（`register_backend`・`register_quantization_config`・`worker_extension_cls`・endpoint plugin）を優先し、無い箇所（V2 runner の `prepare_inputs`・`initialize_kv_cache`・QSA kernel）だけ対象ファイルの SHA 一致を条件に差し込む。不一致なら起動時に BLOCK。
- 起動: `vllm serve <HF repo> --<vtrino 引数>`。設定は CLI 引数と設定ファイルの両方。
- 既存部品を使い回す（`gb2_engine_hooks`・`gb2_student_worker`・`gb2_engine_runtime`・`gb2_kv_*`・`k7_*`・API と出力保存（`1c73045`）・`gb2_sampling`（未 commit の途中変更あり）・`p30_causal_proxy`・graph と noise-v1 等価性）。

## 1. 設定項目（既定値／選択肢）
| 項目 | 既定 | 選択肢 |
|---|---|---|
| 入力＋出力の合計上限 | 262,144 | 起動時に指定（元モデルの 262K 超は警告のみで許可） |
| 出力上限 | 65,536 | 起動時に指定、request ごとに上限内で指定 |
| ① routed 全部の置き場所 | CPU RAM | CPU RAM / NVMe |
| ② prompt router の pool の置き場所 | GPU | GPU / CPU |
| ③ token router の active expert の計算 | GPU | GPU（②が CPU なら GPU cache）/ CPU |
| N-gram（PLE 表、約51GB） | CPU RAM | GPU / CPU RAM / NVMe |
| KV | K FP8（校正 scale）＋V NVFP4 | BF16（比較用） |
| P2T budget | 6,300 slot（各層 K≥10） | 起動時に指定 |
| sampling | Qwen 推奨の思考あり（temp1.0/top_p0.95/top_k20/min_p0/presence0、generation_config の既定） | request ごとに上書き（vLLM 標準） |
| TP | 1 | 1 / 2 |

起動時のメモリ計算: 重み（常駐 non-routed・②の pool・N-gram の GPU 分）＋KV（長さ×1 token あたりの byte）＋作業領域・graph を内訳ごとに出し、GPU 容量に収まらなければ内訳付きで BLOCK。黙って長さや配置を変えない。未実装の組合せも BLOCK。

## 2. 実装する部品
| # | 部品 | 内容 |
|---|---|---|
| 0 | 骨組み | entry point、設定スキーマと検査、メモリ計算、SHA 検査、起動時の自己診断、パッケージ化、CLI |
| A | P2T pool mask | 各層 top-k 前に router logit を mask。prefill/decode で別 pool。pool は P1s/D1H が effort と過去 turn から決める。会話履歴から因果文脈を作る |
| B | routed 3段配置 | ①②③の配置。初回は ①CPU・②GPU・③GPU: GPU に固定 slot（層ごと）を確保し、論理 expert→slot の対応表を device tensor で持つ。pool が切り替わるたびに差分 expert を CPU pinned から非同期転送（graph の外）。graph と両立。②CPU（③GPU cache）・③CPU は口だけ用意（未実装は BLOCK） |
| C | N-gram 配置 | GPU（全表常駐）/ CPU（vLLM Engram の pinned＋UVA）/ NVMe（mmap＋prefetch。入力 token から読む位置が先に分かる）。**3つとも初回実装に含める** |
| D | KV 格納 kernel | cache への書込み時に K→FP8（層別 scale）、V→NVFP4（FP4 2値/byte＋16要素ごとの FP8 scale）。QSA 読出し kernel で dequant。KV cache の page size をこの配置に合わせる。数値の正本は `k7_kv_qdq` |
| E | API と出力 | **vLLM 標準の `vllm serve`（OpenAI 互換、streaming、`--tool-call-parser`・`--reasoning-parser`、generation_config の既定 sampling＝Qwen 推奨の思考あり temp1.0/top_p0.95/top_k20）をそのまま使う。** 思考なし用の既定値の切替えはしない（ユーザー決定）。全出力の保存は配布物に入れない（評価・検証用の道具として repo 側に置く）。足すのは: (1) P2T の文脈（会話 prefix から過去 turn を特定し routing 記録を引く）、(2) Qwen3.8 用 parser の対応確認。自前 HTTP 層（`1c73045`）は使わない |
| F | 配布用重み | HF に: 常駐 non-routed（FP8/BF16、約7.5GB）、routed NVFP4 を expert 単位で取り出せる形、P1s/D1H と KV scale、N-gram 表、設定と LICENSE/NOTICE、README（起動例） |
| G | 検証 | CPU: toy で正本との数値一致・mask 違反0・対応表と差分計算・設定検査とメモリ計算。GPU: プラグインだけで起動、B の入替えと graph の両立（graph と eager の一致）、入替え時間、メモリ実測、KV kernel の数値と速度、評価（86問・loop・identity） |

## 3. 進める順序
1. CPU: 0 → A → C → E → F → B（対応表・差分計算・転送の段取り）
2. 最初の GPU 検証（短いレンタル、事前に費用の承認）: プラグインだけで起動、B と graph の両立、入替え時間、メモリ。**B が成立しなければ SGLang へ切替えを検討。**
3. D（CPU で正本と照合 → GPU で検証）
4. 統合・評価（既定 262K/64K）、配布物の公開（Private、Public 化は別途許可）

## 4. 見積もり（確度は低い）
合計 約40〜60人日（0: 2〜3、A: 5〜8、B: 10〜15、C: 2〜3（GPU/NVMe 含めると +1〜2）、D: 15〜25、E: 2〜4、F: 3〜5）。GPU 検証は別。

## 5. 名前と置き場所（2026-11-10 決定）
- プラグイン: pip `vtrino-vllm`、import `vtrino_vllm`。開発 repo は GitHub `HadronML/Vtrino-vLLM`（Private）。
- 配布重み: Hugging Face `HadronML/Vtrino-V1-Flash`。重みは全部入れる（常駐 non-routed、routed 全 expert、N-gram 表、P1s/D1H、KV scale）。
- 公開手順（予定）: Private の容量が足りないため、重み以外を全てアップした状態で Public にし、その後に重みをアップする（実施時に確認と secret/large-file scan）。
