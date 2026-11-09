# 部品C: PLE 配置と部品Fのファイル契約 v1

状態: implemented / toy-verified（CPU のみ）。real-model-pending。

## 配置

- `ngram: cpu`（既定）: `EngramConfig(cpu_offload=True)`。vLLM の pinned memory＋UVA＋side-stream lookup をそのまま利用。
- `ngram: gpu`: `EngramConfig(cpu_offload=False)`。vLLM の DeviceEmbedding をそのまま利用。表全体 51,200,245,760 B = 47.68394470214844 GiB を GPU 側に計上。
- `ngram: nvme`: `cpu_offload=False` の device クラスだけを mmap backend に交換。表の parameter は meta、scale は通常の device parameter。通常 checkpoint と全行・scale が一致しなければ BLOCK。

general plugin の `register()` が `VllmConfig._resolve_and_verify_engram_config` へ橋渡しする。既存 Engram 設定との矛盾は BLOCK。NVMe では NVIDIA の `Qwen4ExpModelState.prepare_inputs` と embedding クラス参照を上書きする。対象の固定 SHA と実 import root を検査してから変更し、インストール済み vLLM のファイルは書き換えない。

初回の実行契約: Qwen4Exp、PLE 1表、`text_config.ple_embedding_dtype=float8_e4m3fn`、TP1/PP1/DP1、speculative 無効。NVMe は NVIDIA CUDA と標準 safetensors loader のみ。それ以外を GPU 配置などへ黙って fallback しない。CPU/GPU の hash・lookup・dequantize は自前で再実装しない。

設定は `VTRINO_VLLM_CONFIG` で指定する JSON/YAML。`VTRINO_VLLM_MODEL_CONFIG` も必要。`check` の `--vtrino-*` は容量検査用であり、`vllm serve` の追加引数ではない。実行時は設定ファイルを使う。

## NVMe ファイル形式（部品Fの正本契約）

形式は safetensors 一種類。再量子化・独自 binary/pickle 形式は使わない。

`nvme_dir/ngram-manifest.json`:

- `schema_version`: 整数 1
- `file`: 同ディレクトリ直下の `.safetensors` ファイル名（例 `ngram.safetensors`）。相対脱出・symlink 不可。
- `sha256`: ファイル全体の小文字 SHA-256（64桁）
- `weight_key`: 実モデルの完全な parameter 名（`.ngram_embedding.weight` で終わる）。例は `model.layers.1.ple.ple_embedding.ngram_embedding.weight`。PLE の層番号は実モデルから取得し、例を固定値にしない。
- `rows`: padding 込みの表行数（実表 320,001,536）
- `width`: 行幅（実表 160）

safetensors は次の2 tensor だけを持つ（任意の `__metadata__` を除く）:

1. `weight_key`: dtype `F8_E4M3`、shape `[rows, width]`。C-order の連続行、1 byte/要素。lookup はこの生バイトをコピーし、`torch.float8_e4m3fn` に view するだけ。
2. 同 prefix の `weight_scale`: dtype `F32`、shape `[1]`。有限の正の global scale。

header の data offset、全領域の連続性・非重複、ファイル長を検査する。同じ fd で全ファイル SHA をストリーム検査してから read-only mmap を作る。実行中のファイル変更（fstat の size/mtime/ctime 変化）は BLOCK。表は immutable として運用し、変更・truncate しない。

F はこのファイルを通常の checkpoint の safetensors index に同じ parameter 名で登録する。CPU/GPU も同じファイルを標準 loader で読む。hash 用の `layer_multipliers`・`ngram_heads_vocab_sizes`・`ngram_heads_offsets` は通常 checkpoint に保存し、正本 vLLM の既存 loader へ渡す。NVMe も標準 checkpoint stream を受け、表は全行を小分けで mmap と byte 比較して meta parameter の coverage として記録する。scale も一致必須。元の分割数は実 config と全 shard の metadata から確定する（指定 source revision `970c569a…` は128分割、512は upstream の fallback）。F は FP8 の生バイトと数値 shard 順の行順を保存する。元 scale の BF16 は F32 へ厳密拡張し、数値を変更しない。実表の統合・公開は部品Fであり本部品では実施していない。

NVMe の `safetensors_load_strategy` は `lazy`。未指定ならログを出して `lazy` に解決し、eager/prefetch/torchao の明示指定は拒否する（巨大な全表コピーを避ける）。起動時には全ファイル SHA と checkpoint 照合が走るため全表を読む。この cold-start I/O と定常 lookup の I/O は分けて扱う。

## 先読み・cache とメモリ上限

- prefill: vLLM が schedule した chunk の行 ID を正本 `compute_ngram_ids` で計算。重複排除・昇順化し、隣接する miss をまとめて mmap から読む。
- decode: sample された次 token が次の `prepare_inputs` に渡った時点で同様に先読みを始める。将来 token の予測はしない。sampler 内の callback は追加しない。
- 読出しは1 worker の future（同時1 chunk）へ投入し、embedding/前段 decoder 計算と重ねる。既存の前層 `start_prefetch` も残し、同じ chunk の再投入はしない。ID が違う未消費 chunk があれば BLOCK。
- PLE forward で future を join し、同 dtype で H2D する。H2D は同期完了まで CPU 所有配列を保持する。H2D 自体の非同期二重 buffer 化はしていない。graph 外の eager break を使うが GPU graph 実測は未検証。
- `ngram_cache_bytes`（既定 64 MiB）: 自前 LRU の FP8 payload の厳密な上限。0 で無効。metadata のサイズはこの payload 上限とは別（メモリ計画では1行256Bを見積もる）。
- `ngram_prefetch_tokens`（既定8192）: 入力・出力・先読みの chunk 上限。`max_num_batched_tokens` をこれ以下にする。大きすぎる設定・padding 込みで上限を超えた実入力は拒否し、勝手に分割し直さない。
- `ngram_os_cache_reserve_bytes`（既定1 GiB）: OS page cache の計画余裕。強制上限ではない。page cache の実使用量は OS が決める。mmap は全表の virtual address を持つが、全表を自前 RAM cache として確保しない。

メモリ計画は全表に加え GPU staging（chunk × (2560＋16×8) B）、NVMe host staging（4×chunk×2560＋chunk×16×256 B）、自前 LRU payload、LRU metadata 見積もり、OS page cache 余裕を別行で出す。Python allocator と OS 由来の実ピークは実測待ち。ユニファイドでは CPU/GPU を同じ物理容量へ一度だけ計上し、NVMe 容量検査はユニファイド機でも省略しない。GPU 常駐時の一時 lookup/dequantize 出力とその他の作業領域は既存 `workspace_reserve_gib`（実測待ち）の担当。

## 性能の式（実行・計測なし）

`H=(ngram_size−1)×heads_per_ngram=16`、`W=ple_embed_dim/H=160`、FP8 は1 B/要素。

- decode 1 token の有効読出し: `H×W=2,560 B`。3〜7 GB/s なら 0.853〜0.366 μs。
- prefill T token の有効読出し: `2,560×T B`。T=8192 なら20 MiB、3〜7 GB/sで6.991〜2.996 ms。
- 4 KiB page、各行別page、1行がpage内に収まる cold-cache 仮定: decode 64 KiBで21.845〜9.362 μs、8192 chunkは512 MiBで178.957〜76.696 ms。行のpage跨ぎはさらに最大2倍、重複/page共有/OS cache/LRU hitは削減要因。
- 実時間はおおむね `max(読出しbytes/帯域, miss I/O数/IOPS)` に fault latency、hash/D2H同期、Pythonソート・gather、H2D、scale復元が加わる。3〜7 GB/s は連続帯域の例であり、160 B random read の達成帯域でもモデル tokens/s の予測でもない。

## 検証と未確認

CPU toy: FP8 生バイトと BF16 scale 復元の一致、正本 hash fixture と独立逐次式の一致（複数 request/EOS/空 request）、LRU 上限、範囲/shape/dtype/SHA/scale/coverage 拒否、実 install 関数から入力準備→正本 hash 呼出し→先読み→forward の接続、3配置×discrete/UMA のメモリ内訳。

実 vLLM import、実モデル全表、GPU 常駐、pinned/UVA、CUDA graph、D2H/H2D overlap、NVMe throughput/IOPS/RSS、F の実配布物は未検証。CPU の toy PASS をこれらの PASS として扱わない。出典・流用条件は `THIRD_PARTY_NOTICES`。
