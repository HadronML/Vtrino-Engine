# Vtrino-vLLM Technical Note

現在の状態・検証済みの証拠・未検証の境界・次の gate をまとめる正本（2026-11-10 時点）。

## 状態
- 2026-11-10: repo を作成（Private）。仕様 v1（`docs/spec-v1.md`）。実装は骨組みのみ（`vtrino_vllm.plugin.register` は何も登録しない）。

## 未検証
- 全機能（GPU 未実行）。

## 次の gate
- 仕様の順に CPU 実装: 骨組みと設定検査・メモリ計算 → P2T pool mask → N-gram 配置（GPU/CPU/NVMe）→ API（vLLM 標準＋P2T 文脈）→ 配布用重みの変換 → routed 3段配置（CPU で検証できる範囲）→ 最初の GPU 検証 → KV 格納 kernel。
