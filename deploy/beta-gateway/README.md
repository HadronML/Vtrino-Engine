# Vtrino βテスト 4人専有ゲートウェイ（`api.hadronml.com/beta-test/v1/`）

メンバー3人＋Beta Tester 1人の計4人へ **1人1 GPU インスタンス専有（同時1並列・KVキャッシュ `splice` 100% 維持・Strata なし）** を提供するための Cloudflare Worker ルーター＆GPU ノード構成です。

## 構成

```
テスター 0..3
  └─ https://api.hadronml.com/beta-test/v1/{chat/completions,models,messages}
       (Authorization: Bearer sk-vtrino-beta-... または x-api-key: ...)
       ↓
Cloudflare Worker (`vtrino-beta-gateway`)
  - API キーを定数時間検証し、キーごとに専有スロット 0..3 へ 1 対 1 固定転送
  - `/beta-test` を剥がし、`X-Vtrino-Origin-Secret` を付与してストリーミング中継
       ↓ (Cloudflare Named Tunnel × 4: beta-w0..w3.hadronml.com)
各 GPU インスタンス (RTX 3090 24GB ×1 または RTX 4070 Ti SUPER 16GB ×1)
  ├─ `scripts/beta_node_proxy.py` (127.0.0.1:18086)
  │    - `X-Vtrino-Origin-Secret` 検証・内部 `/v1/vtrino/*` 完全遮断
  │    - `chunked` → `Content-Length` 変換・1並列上限 (超過時 429)
  │    - SSE 15秒 `: keepalive` 送出（Cloudflare 524 回避）
  └─ `vtrino serve --gpu-standin 0 --speculative 4` (127.0.0.1:18085)
```

## 1. Cloudflare 側セットアップ（初回のみ）

1. Named Tunnel を 4 本作成し、各スロットを `beta-w{0..3}.hadronml.com → http://127.0.0.1:18086` へ接続（`api.hadronml.com` 未登録なら `AAAA 100::` を Proxied で作成）。
2. Worker シークレットを登録してデプロイ：
   ```bash
   cd deploy/beta-gateway
   npm install
   npx wrangler secret put ORIGIN_SECRET
   npx wrangler secret put BETA_ROUTES_JSON
   npx wrangler deploy
   ```
   `BETA_ROUTES_JSON` の形式（4 人分）：
   ```json
   [
     {"key": "sk-vtrino-beta-...", "user": "member-0", "origin": "https://beta-w0.hadronml.com"},
     {"key": "sk-vtrino-beta-...", "user": "member-1", "origin": "https://beta-w1.hadronml.com"},
     {"key": "sk-vtrino-beta-...", "user": "member-2", "origin": "https://beta-w2.hadronml.com"},
     {"key": "sk-vtrino-beta-...", "user": "beta-tester", "origin": "https://beta-w3.hadronml.com"}
   ]
   ```

## 2. 各 GPU インスタンス起動（4 台それぞれで実行）

```bash
MODEL_ROOT=/workspace/Vtrino-V1-Flash \
VTRINO_ORIGIN_SECRET="<ORIGIN_SECRET>" \
CLOUDFLARED_TOKEN="<slot-N の Tunnel トークン>" \
bash scripts/beta_node_start.sh
```

## 3. クライアントからの利用例

- **OpenAI 互換**（OpenAI SDK / Cursor / Codex / LiteLLM 等）:
  - Base URL: `https://api.hadronml.com/beta-test/v1`
  - API Key: 各自に配布された `sk-vtrino-beta-...`
  - Model: `Vtrino-V1-Flash`
- **Anthropic 互換**（Claude Code 等）:
  - Base URL: `https://api.hadronml.com/beta-test`（`/v1/messages` へ自動送信）
  - API Key (`x-api-key` / `ANTHROPIC_API_KEY`): 同じ `sk-vtrino-beta-...`
  - Model: `Vtrino-V1-Flash`
