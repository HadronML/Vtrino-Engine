# Vtrino-vLLM

Vtrino-V1-Flash（HadronML）を vLLM 0.31.0 で動かすためのプラグイン（`vtrino-vllm`）。開発中。

- P2T: prompt router が request ごとに選ぶ expert pool で、token router の top-k 前に mask する。
- routed expert・N-gram（PLE 表）の置き場所を設定で選べる（GPU / CPU / NVMe）。
- KV cache を K FP8 ＋ V NVFP4 で格納する。

重みは Hugging Face `HadronML/Vtrino-V1-Flash`（準備中）。
コードのライセンスは Apache-2.0。モデルの重みは Qwen のライセンス条件に従う（別物）。

部品C（N-gram の3配置）は CPU toy 検証済み。既存 Engram の CPU/GPU 配置と、
NVMe mmap＋上限付き LRU＋先読みを実装。設定・部品Fの safetensors 契約・性能の式は
`NGRAM_FORMAT.md`。実 vLLM/GPU/全表・実 NVMe 性能は未検証。

## 標準サーバの起動例（部品E）

API・streaming・reasoning/tool parser・sampling は vLLM 標準を使う。
独自 HTTP 層、思考なし時の sampling 既定切替え、全出力のファイル保存は実装しない。

次は部品B/D/Fとの統合後に使う起動形であり、現時点の実モデル動作確認済みコマンドではない。
部品Eは request metadata・runner寿命を CPU toy 検証済み。部品Bのdevice mask/観測backendと
実P1s/D1Hのworkerへの接続は未完了で、未接続の実requestは BLOCK する（黙ってP2T無しで動かさない）。

GPU用固定環境へ本パッケージと `gpu` extra をインストールし、配布物を取得した後の例:

```sh
export VTRINO_VLLM_CONFIG=/path/to/vtrino-settings.json
export VTRINO_VLLM_MODEL_CONFIG=/path/to/model/config.json
export VLLM_USE_V2_MODEL_RUNNER=1

vllm serve HadronML/Vtrino-V1-Flash \
  --max-model-len 262144 \
  --max-num-seqs 1 \
  --max-num-batched-tokens 8192 \
  --no-async-scheduling \
  --tensor-parallel-size 1 \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --generation-config auto
```

`vtrino-settings.json` の最小例（指定しない他の項目はschemaの既定値）:

```json
{"max_total_tokens": 262144, "max_output_tokens": 65536, "max_num_seqs": 1, "ngram": "cpu"}
```

- `VTRINO_VLLM_MODEL_CONFIG` はメモリ計算用の実モデル `config.json`。サーバのモデル選択を
  置き換える変数ではない。同じ配布物のファイルを指定する。
- `VTRINO_VLLM_CONFIG` は JSON/YAML。省略時は既定設定を使う。
  `check` の `--vtrino-*` は容量検査専用で、`vllm serve` へ追加された引数ではない。
- `--max-model-len`（入力＋生成）と `max_total_tokens` は完全一致が必須。
  片方だけ変更したら起動時 BLOCK。元モデルの262,144超はVtrino側では警告のみだが、
  vLLM自身のモデル長・容量検査も独立に適用される。
- 出力は reasoning・通常content・tool XMLを合わせた生成token数で数える。
  requestの `max_completion_tokens` があれば `max_tokens` より優先（vLLM標準と同じ）。
  有効な明示値が `max_output_tokens`（既定65,536）超なら、標準がcontext残量へ
  切り詰める前の値で BLOCK を含む `VLLMValidationError` にする（標準HTTP 400経路）。
  未指定は標準の解決値（context残量・generation_config等）と出力上限の小さい方。
  入力長などvLLM標準が先に検出する不正は標準のエラーをそのまま返す。
- sampling はモデルの `generation_config` を使い、思考ありQwen推奨の既定を維持する。
  `chat_template_kwargs` の `enable_thinking` / `reasoning_effort` は同じtemplate設定から
  A3の規則でP2T effortへ変換する。無指定はxhigh、falseならnon-thinking。
  samplingの既定値はfalseでも切り替えない。requestごとのsampling上書きはvLLM標準。
- 初回の接続対象は Chat Completions、テキストtoken入力、n=1、TP1/PP1/DP1、
  speculative無効、async scheduling明示無効、同時実行1件、V1 engineのModel Runner V2。
  非対応のrunner・複数pool batchへ黙ってfallbackしない。
- 正常なstop/長さ終了だけを揮発TurnStoreへ登録し、中断・失敗・繰り返し終了は登録しない。
  preemptは同一flowを保持し、絶対位置で再計算の二重観測を防ぐ。LRU件数は部品Bの
  `WorkerBridge(TurnStore(max_records=...), ...)` 接続時に明示する（永続保存ではない）。
- resumeがprompt/decode境界を跨ぐと2つの `PoolSpan` を渡す。部品Bは行ごとのpool配置、
  padding除外、mask前観測を処理する必要がある。単一maskで混ぜることは許可しない。

`qwen3` reasoningと`qwen3_coder` tool parserはこの版では共通の標準Qwen3 parser engineを
使う。先頭空白・改行と `<tool_call>\n<function=...>\n<parameter=...>` は実ソースを抽出した
CPU toyで確認。実tokenizer、特殊token ID、OpenAI/SSE統合、実モデルはGPU検証で確認する。

CPU検査（vLLMのインストールは不要）:

```sh
uv run python -m pytest -q
uv run ruff check .
uv run mypy src
# ローカルvLLMソース/templateがある場合のparser検査（無ければ明示skip）
uv run --no-sync --with regex python -m pytest -q tests/test_standard_parsers.py
```
