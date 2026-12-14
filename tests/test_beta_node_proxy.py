"""scripts/beta_node_proxy.py の単体テスト（認証・ホワイトリスト・chunked変換・1並列制限・SSE keepalive）。"""

from __future__ import annotations

import http.client
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from scripts.beta_node_proxy import ProxyConfig, make_proxy_server


def _start_mock_vtrino(release_ev: threading.Event, sse_delay: float = 0.0) -> tuple[ThreadingHTTPServer, int]:
    class MockHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                body = b'{"status":"ok"}'
            elif self.path == "/v1/models":
                body = b'{"object":"list","data":[{"id":"Vtrino-V1-Flash"}]}'
            elif self.path == "/v1/vtrino/stats":
                body = b'{"secret_internal":true}'
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            # 本物 vtrino serve と同様に chunked を拒否する
            if self.headers.get("Transfer-Encoding"):
                body = b'{"error":"chunked not supported"}'
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            if req.get("hold"):
                release_ev.wait(timeout=5.0)
            if req.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                self.wfile.write(b'data: {"delta":"hi"}\n\n')
                self.wfile.flush()
                if sse_delay > 0:
                    time.sleep(sse_delay)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            out = json.dumps({"echo": req, "path": self.path}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, int(srv.server_address[1])


def test_beta_node_proxy_auth_allowlist_chunked_concurrency_and_keepalive() -> None:
    """認証・内部経路遮断・chunked→Content-Length 変換・1並列 429・SSE keepalive を検証する。"""
    release_ev = threading.Event()
    upstream, up_port = _start_mock_vtrino(release_ev, sse_delay=0.25)
    proxy = make_proxy_server(
        ProxyConfig(
            listen_host="127.0.0.1",
            listen_port=0,
            upstream_host="127.0.0.1",
            upstream_port=up_port,
            origin_secret="test-secret-xyz",
            max_concurrent=1,
            sse_keepalive_sec=0.08,
        )
    )
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    port = int(proxy.server_address[1])
    hdr = {"X-Vtrino-Origin-Secret": "test-secret-xyz"}
    try:
        # 1. シークレット無しは 403
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        c.request("GET", "/v1/models")
        assert c.getresponse().status == 403
        c.close()

        # 2. 内部診断パス /v1/vtrino/stats は 404 で遮断
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        c.request("GET", "/v1/vtrino/stats", headers=hdr)
        assert c.getresponse().status == 404
        c.close()

        # 3. /v1/models は許可
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        c.request("GET", "/v1/models", headers=hdr)
        r = c.getresponse()
        assert r.status == 200
        assert json.loads(r.read())["data"][0]["id"] == "Vtrino-V1-Flash"
        c.close()

        # 4. Transfer-Encoding: chunked の POST も Content-Length に変換されて 200 になる
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        payload = b'{"model":"Vtrino-V1-Flash","messages":[]}'
        chunked = f"{len(payload):x}\r\n".encode() + payload + b"\r\n0\r\n\r\n"
        c.putrequest("POST", "/v1/chat/completions")
        c.putheader("X-Vtrino-Origin-Secret", "test-secret-xyz")
        c.putheader("Content-Type", "application/json")
        c.putheader("Transfer-Encoding", "chunked")
        c.endheaders()
        c.send(chunked)
        r = c.getresponse()
        assert r.status == 200
        assert json.loads(r.read())["echo"]["model"] == "Vtrino-V1-Flash"
        c.close()

        # 5. 同時実行 1 上限: 1 本目が実行中に 2 本目を送ると即 429、/v1/models は並行 200
        first_res: dict[str, int] = {}

        def _hold_req() -> None:
            c1 = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            body = b'{"hold":true}'
            c1.request("POST", "/v1/chat/completions", body=body, headers={**hdr, "Content-Type": "application/json"})
            first_res["status"] = c1.getresponse().status
            c1.close()

        th = threading.Thread(target=_hold_req)
        th.start()
        time.sleep(0.08)

        c2 = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        c2.request("POST", "/v1/messages", body=b'{"x":1}', headers={**hdr, "Content-Type": "application/json"})
        r2 = c2.getresponse()
        assert r2.status == 429
        assert json.loads(r2.read())["type"] == "error"
        c2.close()

        cm = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        cm.request("GET", "/v1/models", headers=hdr)
        assert cm.getresponse().status == 200
        cm.close()

        release_ev.set()
        th.join(timeout=5)
        assert first_res["status"] == 200

        # 6. SSE keepalive コメントが挿入されつつ全チャンクが届く
        cs = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        cs.request("POST", "/v1/chat/completions", body=b'{"stream":true}', headers={**hdr, "Content-Type": "application/json"})
        rs = cs.getresponse()
        assert rs.status == 200
        raw_sse = rs.read().decode("utf-8")
        assert ": keepalive\n\n" in raw_sse
        assert 'data: {"delta":"hi"}\n\n' in raw_sse
        assert "data: [DONE]\n\n" in raw_sse
        cs.close()
    finally:
        proxy.shutdown()
        proxy.server_close()
        upstream.shutdown()
        upstream.server_close()


def test_beta_node_proxy_queue_waits_then_succeeds() -> None:
    """max_queue > 0 のとき待機枠内の重複リクエストは 429 にならず順次 200 を返し、枠超過のみ 429 になる。"""
    release_ev = threading.Event()
    upstream, up_port = _start_mock_vtrino(release_ev)
    proxy = make_proxy_server(
        ProxyConfig(
            listen_host="127.0.0.1",
            listen_port=0,
            upstream_host="127.0.0.1",
            upstream_port=up_port,
            origin_secret="q-secret",
            max_concurrent=1,
            max_queue=1,
        )
    )
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    port = int(proxy.server_address[1])
    hdr = {"X-Vtrino-Origin-Secret": "q-secret", "Content-Type": "application/json"}
    try:
        res: dict[str, int] = {}

        def _req(name: str, body: bytes) -> None:
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            c.request("POST", "/v1/chat/completions", body=body, headers=hdr)
            r = c.getresponse()
            r.read()
            res[name] = r.status
            c.close()

        t1 = threading.Thread(target=_req, args=("r1", b'{"hold":true}'))
        t1.start()
        time.sleep(0.08)

        # 2本目はキューに入って待機する
        t2 = threading.Thread(target=_req, args=("r2", b'{"x":2}'))
        t2.start()
        time.sleep(0.08)

        # 3本目は max_concurrent(1) + max_queue(1) を超えるため即 429
        _req("r3", b'{"x":3}')
        assert res["r3"] == 429

        release_ev.set()
        t1.join(timeout=5)
        t2.join(timeout=5)
        assert res["r1"] == 200
        assert res["r2"] == 200
    finally:
        proxy.shutdown()
        proxy.server_close()
        upstream.shutdown()
        upstream.server_close()
