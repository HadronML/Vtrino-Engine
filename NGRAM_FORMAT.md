# N-gram safetensors連続行形式 v1

状態: readerはimplemented / toy-verified（CPUのみ）。実全表・NVMe性能・backend接続はreal-model-pending。
旧vLLM Engram設定・loader差込みは廃止した。本書は配布Fの保存形式と共通readerの契約だけを規定する。

## manifestとtensor

同じディレクトリの `ngram-manifest.json`:

- `schema_version`: 整数1。
- `file`: 直下の `.safetensors` ファイル名。相対脱出・symlink不可。
- `sha256`: ファイル全体の小文字SHA-256（64桁）。
- `weight_key`: 実際の完全parameter名。末尾は `.ngram_embedding.weight`。
- `rows`: padding込みの行数（対象metadataでは320,001,536）。
- `width`: 行幅（対象metadataでは160）。

任意の `__metadata__` を除き、safetensorsは次の2 tensorだけを持つ。

1. `weight_key`: `F8_E4M3`、shape `[rows,width]`。C-order連続行、1byte/要素。
2. 同prefixの `weight_scale`: `F32`、shape `[1]`。有限の正のglobal scale。

生FP8 byteとscaleを維持し、再量子化しない。元BF16 scaleからF32への拡張は厳密に行う。
配布Fは同じファイルを通常checkpoint indexにも登録し、hash用のmultiplier/head offset/sizeは別の通常tensorに保存する。
元の分割表はmetadataで決まる数値shard順に連結し、行順を変えない。

## 共通reader

`vtrino_engine.ngram.MmapTable` はheaderのshape/dtype・連続性・非重複・ファイル長を検査し、
同じfdで全ファイルSHAを検査してからread-only mmapを作る。運用中のsize/mtime/ctime変更はBLOCK。
表はimmutableとして扱い、変更・truncateしない。

`lookup(ids)` / `prefetch(ids)` の返値は所有権が独立したuint8配列で、mmap viewやcache行を外へ貸さない。
FP8復元と計算は後段backendの責務。reader自体はtorch/MLXをimportしない。

- 行IDは整数、非負、rows未満。bool・float・範囲外・max_lookup_rows超過はBLOCK。
- chunk内で重複排除・昇順化し、隣接missをまとめて読み、要求された順序とshapeへ戻す。
- payload LRUの上限は `cache_bytes`（0なら無効）。metadataとOS page cacheは別物。
- 非同期先読みは1 worker・同時1未完chunkだけ。closeは完了待ち後にmmap/fd/cacheを解放する。
- SHA検査のcold-start全表I/Oと、定常lookupのI/Oを区別する。

配置schemaはGPU/CPU/NVMeを表せるが、モデルbackendは未実装なので全配置の実推論はBLOCK。
既定は両対象ともNVMe。容量式は全表、LRU payload、metadata、host/gpu staging、OS余裕を分けて計上する。
OS page cacheの予約は強制上限ではない。実全表RSS/IOPS、GPU/MLX転送、hash・PLE数値と性能は未確認。
