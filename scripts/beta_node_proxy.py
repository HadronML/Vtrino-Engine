#!/usr/bin/env python3
"""Vtrino βテスト GPU ノード用サイドカープロキシ（標準ライブラリのみ）。

各 GPU インスタンス上で `vtrino serve`（loopback）の直前に置き、以下を強制する:
1. 共有シークレット（`VTRINO_ORIGIN_SECRET` / `X-Vtrino-Origin-Secret`）による Cloudflare Worker 限定認証
2. 公開パスの厳密ホワイトリスト（`/health`, `/v1/models`, `/v1/chat/completions`, `/v1/messages` のみ許可し
   `/v1/vtrino/*` 等の内部診断エンドポイントを完全遮断）
3. `Transfer-Encoding: chunked` を 8 MiB 上限で読み込み、`vtrino serve` 必須の `Content-Length` 付きへ変換
4. 1 ユーザーあたり同時生成数上限（既定 1、超過時は OpenAI / Anthropic 互換 JSON で 429 を即時返却）
5. SSE（`text/event-stream`）の長文 prefill 中に 15 秒間隔で `: keepalive` コメントを送出し、
   Cloudflare の 100 秒アイドルタイムアウト（524）を防止（クライアント切断時は即座に上流切断して生成キャンセル）
"""

from __future__ import annotations

import argparse
import hmac
import http.client
import json
import os
import queue
import select
import sys
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

MAX_BODY_BYTES_DEFAULT = 8 * 1024 * 1024
ALLOWED_GET = frozenset({"/health", "/v1/models"})
ALLOWED_POST = frozenset({"/v1/chat/completions", "/v1/messages"})
_EOF = object()


@dataclass(frozen=True)
class ProxyConfig:
    """サイドカープロキシの動作設定。"""

    listen_host: str = "127.0.0.1"
    listen_port: int = 18086
    upstream_host: str = "127.0.0.1"
    upstream_port: int = 18085
    origin_secret: str = ""
    max_body_bytes: int = MAX_BODY_BYTES_DEFAULT
    max_concurrent: int = 1
    max_queue: int = 0
    sse_keepalive_sec: float = 15.0
    upstream_connect_timeout: float = 10.0


def _read_chunked_body(rfile: Any, max_bytes: int) -> bytes:
    """HTTP/1.1 chunked 転送ボディを上限付きで読み込む。"""
    chunks: list[bytes] = []
    total = 0
    while True:
        size_line = rfile.readline(65536)
        if not size_line:
            raise ValueError("incomplete chunked body")
        size_str = size_line.split(b";", 1)[0].strip()
        chunk_size = int(size_str, 16)
        if chunk_size < 0:
            raise ValueError("negative chunk size")
        if chunk_size == 0:
            # trailer 行を読み捨てる
            while True:
                line = rfile.readline(65536)
                if not line or line in (b"\r\n", b"\n"):
                    break
            break
        total += chunk_size
        if total > max_bytes:
            raise OverflowError(f"request body exceeds {max_bytes} bytes")
        data = rfile.read(chunk_size)
        if len(data) != chunk_size:
            raise ValueError("truncated chunk data")
        chunks.append(data)
        crlf = rfile.read(2)
        if crlf not in (b"\r\n", b"\n"):
            raise ValueError("invalid chunk terminator")
    return b"".join(chunks)


def _error_payload(path: str, status: int, kind: str, message: str) -> dict[str, Any]:
    if path == "/v1/messages":
        return {"type": "error", "error": {"type": kind, "message": message}}
    return {"error": {"message": message, "type": kind, "code": status}}


def _client_disconnected(sock: Any) -> bool:
    """クライアント側 TCP 切断（EOF/エラー）を非ブロッキングで検出する。"""
    if sock is None:
        return False
    try:
        r, _, x = select.select([sock], [], [sock], 0.0)
        if x:
            return True
        if r:
            peek = sock.recv(1, 0x02)  # MSG_PEEK
            return len(peek) == 0
    except OSError:
        return True
    return False


def make_proxy_server(config: ProxyConfig) -> ThreadingHTTPServer:
    """設定済みの ThreadingHTTPServer を返す。"""
    exec_sem = threading.Semaphore(config.max_concurrent) if config.max_concurrent > 0 else None
    total_cap = config.max_concurrent + max(0, config.max_queue) if config.max_concurrent > 0 else 0
    total_sem = threading.Semaphore(total_cap) if total_cap > 0 else None

    class ProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            self.wfile.write(raw)
            self.wfile.flush()

        def _check_secret(self, path: str) -> bool:
            if not config.origin_secret:
                return True
            got = self.headers.get("X-Vtrino-Origin-Secret", "")
            if not hmac.compare_digest(got, config.origin_secret):
                self._send_json(403, _error_payload(path, 403, "forbidden", "invalid origin secret"))
                return False
            return True

        def _read_request_body(self) -> bytes:
            te = (self.headers.get("Transfer-Encoding") or "").lower()
            if "chunked" in te:
                return _read_chunked_body(self.rfile, config.max_body_bytes)
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                return b""
            length = int(raw_len)
            if length < 0:
                raise ValueError("negative Content-Length")
            if length > config.max_body_bytes:
                raise OverflowError(f"request body exceeds {config.max_body_bytes} bytes")
            body = self.rfile.read(length)
            if len(body) != length:
                raise ValueError("incomplete request body")
            return body

        def _forward(self, method: str, path: str, body: bytes | None) -> int:
            conn = http.client.HTTPConnection(
                config.upstream_host,
                config.upstream_port,
                timeout=config.upstream_connect_timeout,
            )
            status = 502
            try:
                headers: dict[str, str] = {"Connection": "close"}
                if body is not None:
                    headers["Content-Type"] = self.headers.get("Content-Type") or "application/json"
                    headers["Content-Length"] = str(len(body))
                conn.request(method, path, body=body, headers=headers)
                # 応答ヘッダ受信後は長考・長文 prefill を許容するため無制限タイムアウトへ切り替える
                if conn.sock is not None:
                    conn.sock.settimeout(None)
                resp = conn.getresponse()
                status = resp.status
                ctype = resp.getheader("Content-Type") or "application/json; charset=utf-8"
                if ctype.lower().startswith("text/event-stream"):
                    self._relay_sse(conn, resp, ctype)
                else:
                    data = resp.read()
                    self.send_response(resp.status)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                    if data:
                        self.wfile.write(data)
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                status = 499
            except OSError as exc:
                status = 502
                try:
                    self._send_json(502, _error_payload(path, 502, "bad_gateway", f"upstream unreachable: {exc}"))
                except OSError:
                    pass
            finally:
                try:
                    conn.close()
                except OSError:
                    pass
            return status

        def _relay_sse(
            self,
            conn: http.client.HTTPConnection,
            resp: http.client.HTTPResponse,
            ctype: str,
        ) -> None:
            self.send_response(resp.status)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            q: queue.Queue[bytes | object] = queue.Queue(maxsize=64)
            stop = threading.Event()

            def _pump() -> None:
                try:
                    while not stop.is_set():
                        chunk = resp.read1(4096)
                        if not chunk:
                            break
                        q.put(chunk)
                except OSError:
                    pass
                finally:
                    q.put(_EOF)

            t = threading.Thread(target=_pump, name="vtrino-sse-pump", daemon=True)
            t.start()
            try:
                while True:
                    try:
                        item = q.get(timeout=config.sse_keepalive_sec)
                    except queue.Empty:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                        continue
                    if item is _EOF:
                        break
                    assert isinstance(item, bytes)
                    self.wfile.write(item)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                stop.set()
                try:
                    conn.close()
                except OSError:
                    pass
            finally:
                stop.set()
                t.join(timeout=2.0)

        def do_GET(self) -> None:
            path = urlsplit(self.path).path
            if not self._check_secret(path):
                return
            if path not in ALLOWED_GET:
                self._send_json(404, _error_payload(path, 404, "not_found", "not found"))
                return
            self._forward("GET", path, None)

        def do_POST(self) -> None:
            path = urlsplit(self.path).path
            if not self._check_secret(path):
                return
            if path not in ALLOWED_POST:
                self._send_json(404, _error_payload(path, 404, "not_found", "not found"))
                return
            try:
                body = self._read_request_body()
            except OverflowError as exc:
                self._send_json(413, _error_payload(path, 413, "invalid_request_error", str(exc)))
                return
            except ValueError as exc:
                self._send_json(400, _error_payload(path, 400, "invalid_request_error", str(exc)))
                return
            if not body:
                self._send_json(400, _error_payload(path, 400, "invalid_request_error", "empty request body"))
                return

            is_stream: bool | None = None
            try:
                parsed = json.loads(body.decode("utf-8"))
                if isinstance(parsed, dict) and "stream" in parsed:
                    is_stream = bool(parsed["stream"])
            except (UnicodeDecodeError, json.JSONDecodeError):
                is_stream = None

            t0 = time.monotonic()
            if total_sem is not None and exec_sem is not None:
                if not total_sem.acquire(blocking=False):
                    kind = "rate_limit_error" if path == "/v1/messages" else "rate_limit_exceeded"
                    self._send_json(
                        429,
                        _error_payload(
                            path,
                            429,
                            kind,
                            f"concurrency limit ({config.max_concurrent}, queue {config.max_queue}) reached for this beta slot",
                        ),
                    )
                    print(
                        json.dumps({"event": "beta_req", "path": path, "stream": is_stream, "status": 429, "wait_s": 0.0, "sec": 0.0}),
                        flush=True,
                    )
                    return
                acquired_exec = False
                try:
                    if config.max_queue <= 0:
                        acquired_exec = exec_sem.acquire(blocking=False)
                    else:
                        while not acquired_exec:
                            if _client_disconnected(self.connection):
                                print(
                                    json.dumps({"event": "beta_req", "path": path, "stream": is_stream, "status": 499, "wait_s": round(time.monotonic() - t0, 2), "sec": 0.0}),
                                    flush=True,
                                )
                                return
                            acquired_exec = exec_sem.acquire(timeout=0.5)
                    wait_s = time.monotonic() - t0
                    t1 = time.monotonic()
                    status = self._forward("POST", path, body)
                    print(
                        json.dumps({"event": "beta_req", "path": path, "stream": is_stream, "status": status, "wait_s": round(wait_s, 2), "sec": round(time.monotonic() - t1, 2)}),
                        flush=True,
                    )
                finally:
                    if acquired_exec:
                        exec_sem.release()
                    total_sem.release()
            else:
                status = self._forward("POST", path, body)
                print(
                    json.dumps({"event": "beta_req", "path": path, "stream": is_stream, "status": status, "wait_s": 0.0, "sec": round(time.monotonic() - t0, 2)}),
                    flush=True,
                )

    ThreadingHTTPServer.allow_reuse_address = True
    return ThreadingHTTPServer((config.listen_host, config.listen_port), ProxyHandler)


def main(argv: list[str] | None = None) -> int:
    """CLI 引数と環境変数からプロキシを起動する。"""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--listen-host", default="127.0.0.1")
    p.add_argument("--listen-port", type=int, default=18086)
    p.add_argument("--upstream-host", default="127.0.0.1")
    p.add_argument("--upstream-port", type=int, default=18085)
    p.add_argument("--max-body-bytes", type=int, default=MAX_BODY_BYTES_DEFAULT)
    p.add_argument("--max-concurrent", type=int, default=1)
    p.add_argument("--max-queue", type=int, default=0)
    p.add_argument("--sse-keepalive-sec", type=float, default=15.0)
    p.add_argument("--require-origin-secret", action="store_true")
    args = p.parse_args(argv)

    secret = os.environ.get("VTRINO_ORIGIN_SECRET", "")
    if args.require_origin_secret and not secret:
        print("ERROR: --require-origin-secret requires VTRINO_ORIGIN_SECRET env var", file=sys.stderr)
        return 2

    cfg = ProxyConfig(
        listen_host=args.listen_host,
        listen_port=args.listen_port,
        upstream_host=args.upstream_host,
        upstream_port=args.upstream_port,
        origin_secret=secret,
        max_body_bytes=args.max_body_bytes,
        max_concurrent=args.max_concurrent,
        max_queue=args.max_queue,
        sse_keepalive_sec=args.sse_keepalive_sec,
    )
    server = make_proxy_server(cfg)
    print(
        json.dumps(
            {
                "event": "beta_node_proxy_started",
                "listen": f"{cfg.listen_host}:{cfg.listen_port}",
                "upstream": f"{cfg.upstream_host}:{cfg.upstream_port}",
                "max_concurrent": cfg.max_concurrent,
                "max_queue": cfg.max_queue,
                "origin_secret_enabled": bool(cfg.origin_secret),
                "sse_keepalive_sec": cfg.sse_keepalive_sec,
            }
        ),
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
