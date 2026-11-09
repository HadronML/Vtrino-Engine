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
- `VTRINO_VLLM_DIST_ROOT` は配布 repo のローカル path（`routed/`・`prouter/` を含む dir）。routed の load 後段が読む。
  未設定の vLLM 環境の起動は BLOCK する（黙って routed を止めない）。GPU 未検証。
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

## 配布用変換・検証（部品F）

状態は CPU toy-verified / metadata-verified。実材料の変換・upload・HF repo作成は未実行。
現RecoveryのGDN QKVはFP8、ZはBF16だが、標準vLLMは同じ `in_proj_qkvz` へ融合する。
現精度を保ったままconfigだけではロードできないため、実configのbuild/verifyは明示的にBLOCKする。
QKVの厳密BF16 QDQ保存（容量増）か非融合runtimeの採用が決まるまで、このgateを解除しない。
全attentionだけの小さいtoyでツールの正常系を検証しており、実モデルの稼働確認ではない。

配布先は `HadronML/Vtrino-V1-Flash` を予定。text-onlyの全expertを含み、poolの6300本だけに間引かない。
visual/MTPはRecoveryと同じ対象外。配布形式は次のとおり。

| path | 内容 |
|---|---|
| `config.json` | 標準Qwen4Exp構造、text-only、ModelOpt混合量子化。Vtrino独自キーは入れない |
| `vtrino_config.json` | 配布schema、budget、各sidecarの場所。サーバの `VTRINO_VLLM_CONFIG` 用設定とは別物 |
| `model.safetensors.index.json` | base modelの全parameter名→file、payload total_size。P1s/D1H/KVは別sidecar |
| `non-routed/global.safetensors` | embedding、lm_head、最終hyper connection |
| `non-routed/layer-NNN.safetensors` | 層別non-routed、token gate、PLE hash bufferも含む |
| `routed/layer-NNN.safetensors` | 全expertのNVFP4。expert番号昇順、各expert内はgate/up/down、それぞれweight/scale/global |
| `routed/expert-offsets.json` | file先頭基準のexpert連続範囲と9tensorの絶対offset/size/shape/dtype |
| `ngram/ngram.safetensors` | FP8連続行の表＋F32 global scaleの2tensor。通常indexにも登録 |
| `ngram/ngram-manifest.json` | 部品Cの形式。NVMeの `nvme_dir` は配布物の `ngram/` を指定 |
| `prouter/P1s/{config.json,model.safetensors}` | 最終combined routerのprefill側。Aの `load_hf_p1s` で読む |
| `prouter/D1H/{config.json,model.safetensors}` | 最終combined routerのdecode側。Aの `load_hf_d1h` で読む |
| `kv/k-scales.safetensors` | `layers.<L>.k_scale`、F32[1]、QSA層だけ |
| `kv/{k-calibration.json,kv-policy.json}` | K7校正histogramとbody/canonical SHA、層別policy。V用固定scaleは捏造しない |
| `provenance/source-config.json` | 固定source config。検証時の期待集合をoutput indexとは独立に再生成 |
| `vtrino-manifest.json` | 自分自身以外の全fileのSHA/size、材料の完全revisionと入力file pin、変換規則 |

tokenizer.json、tokenizer_config.json、chat_template.jinja、generation_config.json、LICENSE、NOTICE、
THIRD_PARTY_NOTICES、README.mdは材料allowlistからコピーする。LICENSEはQwen重量ライセンス、
NOTICEは派生物/変更と帰属、THIRD_PARTY_NOTICESはコードの出典を記す。
プラグインrepoのApache-2.0 LICENSEをQwen重量LICENSEの代わりに使わない。
文書の法的内容を自動承認するツールではなく、公開前の内容確認とsecret/large-file scanが別途必要。

元N-gramは指定revisionでは128分割（512はupstream fallback）。数値shard順に生byteを連結する。
表は再量子化しない。元BF16 scaleはF32へ厳密拡張する（値は同一、dtypeの変更は明示）。
non-routedのblock128 scaleもModelOptの `weight_scale`、F32の4D singleton軸付きへ変換する。
routedはcache v2の3tensor/projectionをbyte不変で保存し、gate/up globalの全expert一致を要求する。
activation校正を持たないためW4A16_NVFP4を明示し、W4A4のinput_scaleを作らない。

### ローカル材料と実行

ネットワーク取得機能は持たない。HF固定revisionから取得済みのローカルpathを受け付ける。
大きい重みをこのMacへ取得することを推奨するものではない。別hostで実施する場合も親の判断が必要。

`--plan` は `BuildPlan` schemaのJSONで、未知keyは禁止。最上位は
`schema_version: 1`、`origin: production|toy`、`budget`、`materials`。
`materials` は次の6roleだけを持ち、各roleに `root`、`repo_id`、40桁の `revision`、
`files`（相対path→`{"size":整数,"sha256":"64桁小文字hex"}`）を明示する。

  source: config.json、model.safetensors.index.json、N-gram/hash arrayを持つ元shard。
          indexは全元checkpointのものを使える。指定したshardの全headerはindexと照合する。
  recovery: 最終non-routedのindexと全shard。
  routed: cache v2のrouted-experts.safetensors.index.jsonと全shard。
  router: 最終Recoveryのprompt_router/をrootとし、model.safetensorsとrouter_config.json。
          初期PromptRouterの重みや、固定priorを省いた中間checkpointで代用しない。
  calibration: K7 artifactをk-calibration.jsonとして置く。全histogram/scale/identityを再検証。
  assets: 上記8文書/tokenizerファイルだけを置く小さいstagingディレクトリ。

productionではsource/recovery/routed/routerのrepoと完全revisionもコード内の固定値と照合する。
planのSHAは独立に保持し、材料pinは既存の保存manifest・receiptと照合してから作る。
ローカルに同じrevision名を書くだけでHFの来歴を証明したことにはならない。

```sh
uv run python -m vtrino_vllm.build_dist \
  --plan /path/to/materials-plan.json \
  --plan-sha256 <独立に保存したplanのbyte-SHA256> \
  --output /path/to/distribution \
  --buffer-bytes 1048576 \
  --max-router-bytes 268435456

uv run python -m vtrino_vllm.verify_dist /path/to/distribution \
  --manifest-sha256 <buildが返したmanifestのbyte-SHA256>

uv run python -m vtrino_vllm.build_dist --estimate-config /path/to/source/config.json
```

見積もりはconfigだけを読み、file別byte数をJSONへ出す。runtime BLOCKがあれば結果を出したうえで終了2。
上記の実変換例は、現実configではGDN構造gateで止まる。解除済みの稼働手順という意味ではない。

再開は同じplan・同じoutputでbuildを呼ぶ。出力の隣の `<output名>.build-state.json` がfile単位の
完了SHAを持ち、完了fileは全SHAを再検査して再利用する。改変は上書きせずBLOCKする。
未完了 `.partial` だけを作り直す。rename後・完了印前の中断では生成値と一致するfileだけを採用する。
単一builderで、材料と完成配布物をimmutableに保って運用する。source/outputの重複、symlink、
相対脱出、未知parameter、欠け・余り、shape/dtype、index/offsetの不一致は拒否する。
manifest自分自身のSHAは自己参照で埋め込まず、CLI返値の外部SHAでverifyへ渡す。

### メモリの上限と未検証境界

重みは1tensorずつ、さらに小さいbufferで読出し/書込みする。全モデル・全N-gram配列をRAMへ載せない。
copy bufferは既定1MiB・最大64MiB、SHA bufferは1MiB。BF16 scale拡張時だけ有界の一時配列を使う。
JSONは1file最大64MiB、safetensors headerは16MiB、expert総数は32768でmetadataを制限する。
部品Aの既存numpy loaderはrouterを配列化するため、combined/読込payloadに別の上限を設ける
（既定256MiB、最大512MiB。最終combined payloadは約222MB）。検証のfamily配列は逐次解放する。
これはpayload/metadataのアルゴリズム上限であり、Python allocator・mmap・OS page cacheを含む
プロセスRSSの強制上限ではない。実寸法のRSSピーク・時間、全payloadの同値、実vLLM/GPUロードは未検証。

実metadataを持つ環境では、重みを読まずに全source期待集合を再検査できる。

```sh
VTRINO_DIST_METADATA_ROOT=/path/to/meta uv run python -m pytest -q tests/test_dist_contract.py
```
