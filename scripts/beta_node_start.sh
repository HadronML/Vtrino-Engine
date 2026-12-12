#!/usr/bin/env bash
# Vtrino βテスト GPU インスタンス起動スクリプト（1 GPU = 1 テスター専有・Strata なし）
#
# 必須環境変数:
#   MODEL_ROOT            配布モデル展開先ディレクトリ（例: /workspace/Vtrino-V1-Flash）
#   VTRINO_ORIGIN_SECRET  Cloudflare Worker と共有するオリジン認証シークレット
#   CLOUDFLARED_TOKEN     このスロット用の Cloudflare Named Tunnel トークン
#
# 任意環境変数:
#   MANIFEST_SHA          既定: 81b670ddc3798efb66a0b4f52d9a632bc5cd97ca2870cdbc6c5f1a4ef6d75b4f
#   VTRINO_PORT           vtrino serve 待ち受けポート（既定: 18085）
#   PROXY_PORT            beta_node_proxy 待ち受けポート（既定: 18086、Tunnel の転送先）
#   GPU_STANDIN           既定: 0（Strata なし・完全厳密計算）
#   SPECULATIVE           既定: 4（投機ブロックサイズ）
#   LOG_DIR               ログ保存先（既定: /workspace/beta-logs）
set -euo pipefail

: "${MODEL_ROOT:?MODEL_ROOT is required}"
: "${VTRINO_ORIGIN_SECRET:?VTRINO_ORIGIN_SECRET is required}"
: "${CLOUDFLARED_TOKEN:?CLOUDFLARED_TOKEN is required}"

MANIFEST_SHA="${MANIFEST_SHA:-81b670ddc3798efb66a0b4f52d9a632bc5cd97ca2870cdbc6c5f1a4ef6d75b4f}"
VTRINO_PORT="${VTRINO_PORT:-18085}"
PROXY_PORT="${PROXY_PORT:-18086}"
GPU_STANDIN="${GPU_STANDIN:-0}"
SPECULATIVE="${SPECULATIVE:-4}"
LOG_DIR="${LOG_DIR:-/workspace/beta-logs}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

mkdir -p "${LOG_DIR}"

if ! command -v cloudflared >/dev/null 2>&1; then
  echo "[beta-node] installing cloudflared..."
  curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 \
    -o /usr/local/bin/cloudflared
  chmod +x /usr/local/bin/cloudflared
fi

cleanup() {
  echo "[beta-node] stopping child processes..."
  kill "${CF_PID:-}" "${PROXY_PID:-}" "${VTRINO_PID:-}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

cd "${REPO_ROOT}"

echo "[beta-node] starting vtrino serve on 127.0.0.1:${VTRINO_PORT} (gpu_standin=${GPU_STANDIN}, speculative=${SPECULATIVE})..."
uv run vtrino serve \
  --root "${MODEL_ROOT}" \
  --manifest-sha256 "${MANIFEST_SHA}" \
  --backend torch \
  --device cuda:0 \
  --gpu-standin "${GPU_STANDIN}" \
  --speculative "${SPECULATIVE}" \
  --max-queue 1 \
  --host 127.0.0.1 \
  --port "${VTRINO_PORT}" \
  > "${LOG_DIR}/vtrino.log" 2>&1 &
VTRINO_PID=$!

echo "[beta-node] waiting for vtrino serve /health..."
for i in $(seq 1 180); do
  if ! kill -0 "${VTRINO_PID}" 2>/dev/null; then
    echo "[beta-node] ERROR: vtrino serve exited prematurely. Last logs:" >&2
    tail -n 40 "${LOG_DIR}/vtrino.log" >&2 || true
    exit 1
  fi
  if curl -fsS "http://127.0.0.1:${VTRINO_PORT}/health" >/dev/null 2>&1; then
    echo "[beta-node] vtrino serve is healthy (${i}s)"
    break
  fi
  sleep 1
done

if ! curl -fsS "http://127.0.0.1:${VTRINO_PORT}/health" >/dev/null 2>&1; then
  echo "[beta-node] ERROR: vtrino serve failed healthcheck within 180s" >&2
  tail -n 40 "${LOG_DIR}/vtrino.log" >&2 || true
  exit 1
fi

echo "[beta-node] starting beta_node_proxy on 127.0.0.1:${PROXY_PORT}..."
python3 "${SCRIPT_DIR}/beta_node_proxy.py" \
  --listen-host 127.0.0.1 \
  --listen-port "${PROXY_PORT}" \
  --upstream-host 127.0.0.1 \
  --upstream-port "${VTRINO_PORT}" \
  --max-concurrent 1 \
  --sse-keepalive-sec 15 \
  --require-origin-secret \
  > "${LOG_DIR}/proxy.log" 2>&1 &
PROXY_PID=$!

sleep 1
if ! kill -0 "${PROXY_PID}" 2>/dev/null; then
  echo "[beta-node] ERROR: beta_node_proxy failed to start" >&2
  cat "${LOG_DIR}/proxy.log" >&2 || true
  exit 1
fi

echo "[beta-node] starting cloudflared tunnel..."
cloudflared tunnel --no-autoupdate run --token "${CLOUDFLARED_TOKEN}" \
  > "${LOG_DIR}/cloudflared.log" 2>&1 &
CF_PID=$!

echo "[beta-node] READY (vtrino=${VTRINO_PID}, proxy=${PROXY_PID}, cloudflared=${CF_PID})"
wait -n "${VTRINO_PID}" "${PROXY_PID}" "${CF_PID}"
echo "[beta-node] a managed process exited; shutting down." >&2
exit 1
