"""Interactive Ollama-style terminal chat (`vtrino chat`).

Supports two modes over the same streaming `/v1/chat/completions` SSE path:
  - Standalone (default): auto-detects NVIDIA CUDA or Apple Silicon MLX, runs hardware/disk preflight,
    downloads & verifies the official distribution if absent, boots an ephemeral loopback server on
    `127.0.0.1:0`, and drops directly into the `>>> ` terminal prompt.
  - Attach (`--attach`, `--port`, or `--url`): connects directly to an already-running `vtrino run`
    or `vtrino serve` instance without loading a second copy of the model.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import sys
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

from vtrino_engine.chat.request import MODEL_NAME
from vtrino_engine.errors import BlockError
from vtrino_engine.launch import (
    OFFICIAL_MANIFEST_SHA256,
    OFFICIAL_REPO_ID,
    auto_non_routed_nvfp4_for_cuda,
    default_model_dir,
    detect_default_backend,
    list_cuda_gpus,
    preflight_hardware_check,
    probe_vtrino_server,
    pull_model,
    select_best_cuda_device,
    sync_model_for_launch,
)

THINK_LEVELS = ("off", "low", "medium", "xhigh")
_HELP_TEXT = """Available commands:
  /think [off|low|medium|xhigh]   Show or set reasoning effort (default: xhigh)
  /show-thinking [on|off]         Toggle live display of thinking tokens (default: on)
  /system [text|clear]            Show, set, or clear the system prompt
  /set temperature <float>        Set sampling temperature (e.g. 0.7)
  /set top_p <float>              Set nucleus sampling top_p (e.g. 0.95)
  /set max_tokens <int>           Set max output tokens per turn (e.g. 4096)
  /set verbose <on|off>           Toggle per-turn speed/token stats footer
  /stats                          Show last turn speed and server KV/memory stats
  /clear                          Clear conversation history
  /? or /help                     Show this help
  /bye or /exit                   Exit chat

Multi-line input: wrap text with \"\"\" ... \"\"\" or end a line with \\.
Press Ctrl-C during generation to cancel the current reply."""


@dataclass
class TurnStats:
    """Client-observed metrics from the most recent completed chat turn."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed_seconds: float = 0.0
    ttft_seconds: float | None = None
    finish_reason: str | None = None

    @property
    def tok_per_sec(self) -> float:
        if self.elapsed_seconds <= 0 or self.completion_tokens <= 0:
            return 0.0
        gen_time = (
            self.elapsed_seconds - self.ttft_seconds
            if self.ttft_seconds is not None and self.elapsed_seconds > self.ttft_seconds
            else self.elapsed_seconds
        )
        return self.completion_tokens / max(gen_time, 1e-6)


@dataclass
class ChatSession:
    """Mutable state for a single interactive or one-shot `vtrino chat` session."""

    base_url: str
    model: str = MODEL_NAME
    think: str = "xhigh"
    show_thinking: bool = True
    system_prompt: str = ""
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    verbose: bool = False
    messages: list[dict[str, str]] = field(default_factory=list)
    last_stats: TurnStats | None = None

    def build_payload(self, user_text: str) -> dict[str, Any]:
        """Build an OpenAI-compatible streaming `/v1/chat/completions` request payload."""
        msgs: list[dict[str, str]] = []
        if self.system_prompt:
            msgs.append({"role": "system", "content": self.system_prompt})
        msgs.extend(self.messages)
        msgs.append({"role": "user", "content": user_text})
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": msgs,
            "stream": True,
            "stream_options": {"include_usage": True},
            "reasoning_effort": "none" if self.think == "off" else self.think,
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.top_p is not None:
            payload["top_p"] = self.top_p
        if self.max_tokens is not None:
            payload["max_tokens"] = self.max_tokens
        return payload


def _use_color(stream: TextIO) -> bool:
    if os.environ.get("NO_COLOR") is not None:
        return False
    isatty = getattr(stream, "isatty", None)
    return bool(callable(isatty) and isatty())


def _dim(text: str, *, color: bool) -> str:
    return f"\x1b[2m{text}\x1b[0m" if color else text


def _bold(text: str, *, color: bool) -> str:
    return f"\x1b[1m{text}\x1b[0m" if color else text


def _parse_url(base_url: str) -> tuple[str, int, str, bool]:
    parsed = urllib.parse.urlparse(base_url.rstrip("/"))
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise BlockError(f"BLOCK invalid server URL: {base_url!r} (expected http://host:port)")
    is_https = parsed.scheme == "https"
    port = parsed.port or (443 if is_https else 80)
    prefix = parsed.path.rstrip("/")
    return parsed.hostname, port, prefix, is_https


def _http_get_json(base_url: str, path: str, *, timeout: float = 5.0) -> tuple[int, Any]:
    host, port, prefix, is_https = _parse_url(base_url)
    conn: http.client.HTTPConnection = (
        http.client.HTTPSConnection(host, port, timeout=timeout)
        if is_https
        else http.client.HTTPConnection(host, port, timeout=timeout)
    )
    try:
        conn.request("GET", prefix + path)
        resp = conn.getresponse()
        raw = resp.read()
        try:
            body: Any = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            body = raw.decode("utf-8", errors="replace")
        return resp.status, body
    except (OSError, http.client.HTTPException) as exc:
        return 0, str(exc)
    finally:
        conn.close()


def check_server_ready(base_url: str, *, timeout: float = 5.0) -> str:
    """Verify the target server is reachable and serving Vtrino-V1-Flash; return a short backend label."""
    status, health = _http_get_json(base_url, "/health", timeout=timeout)
    if status == 0:
        raise BlockError(
            f"BLOCK cannot reach Vtrino-Engine at {base_url}: {health}. "
            "Start the API server with `vtrino run` (or omit `--attach` to run standalone)."
        )
    if status != 200:
        reason = health.get("error", {}).get("message", health) if isinstance(health, dict) else health
        raise BlockError(f"BLOCK server at {base_url} is not healthy (HTTP {status}): {reason}")
    m_status, models = _http_get_json(base_url, "/v1/models", timeout=timeout)
    ids = [m.get("id") for m in models.get("data", [])] if isinstance(models, dict) else []
    if m_status != 200 or MODEL_NAME not in ids:
        raise BlockError(f"BLOCK server at {base_url} does not list {MODEL_NAME} (HTTP {m_status}): {ids}")
    i_status, info = _http_get_json(base_url, "/v1/vtrino/info", timeout=timeout)
    if i_status == 200 and isinstance(info, dict) and info.get("backend"):
        label = str(info["backend"])
        if info.get("fast_mode"):
            label = f"{label} · fast"
        if info.get("non_routed_nvfp4"):
            label = f"{label} · nvfp4"
        return label
    return "remote"


def stream_chat_turn(
    session: ChatSession,
    user_text: str,
    *,
    out: TextIO | None = None,
    err: TextIO | None = None,
    timeout: float | None = None,
) -> tuple[bool, str | None]:
    """Send one user turn over SSE, stream thinking + answer to `out`, and update `session` on success.

    Returns `(completed, error_message)`. On Ctrl-C (`KeyboardInterrupt`), closes the HTTP socket
    immediately (triggering server-side cancellation) and returns `(False, None)` without mutating history.
    """
    stdout = out or sys.stdout
    stderr = err or sys.stderr
    color = _use_color(stdout)
    host, port, prefix, is_https = _parse_url(session.base_url)
    payload = session.build_payload(user_text)
    body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    conn: http.client.HTTPConnection = (
        http.client.HTTPSConnection(host, port, timeout=timeout)
        if is_https
        else http.client.HTTPConnection(host, port, timeout=timeout)
    )
    t0 = time.monotonic()
    first_token_at: float | None = None
    in_thinking = False
    thinking_shown = False
    answer_chunks: list[str] = []
    stats = TurnStats()

    try:
        conn.request(
            "POST",
            prefix + "/v1/chat/completions",
            body=body_bytes,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        resp = conn.getresponse()
        if resp.status != 200:
            raw_err = resp.read().decode("utf-8", errors="replace")
            try:
                parsed_err = json.loads(raw_err)
                msg = parsed_err.get("error", {}).get("message", raw_err) if isinstance(parsed_err, dict) else raw_err
            except json.JSONDecodeError:
                msg = raw_err.strip()
            return False, f"HTTP {resp.status}: {msg}"

        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                event = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict) and "error" in event:
                err_obj = event["error"]
                err_msg = err_obj.get("message", str(err_obj)) if isinstance(err_obj, dict) else str(err_obj)
                return False, err_msg
            usage = event.get("usage")
            if isinstance(usage, dict):
                stats.prompt_tokens = int(usage.get("prompt_tokens", stats.prompt_tokens))
                stats.completion_tokens = int(usage.get("completion_tokens", stats.completion_tokens))
            choices = event.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            if choice.get("finish_reason"):
                stats.finish_reason = str(choice["finish_reason"])
            delta = choice.get("delta") or {}
            reasoning = delta.get("reasoning_content")
            content = delta.get("content")
            if reasoning:
                if first_token_at is None:
                    first_token_at = time.monotonic() - t0
                if not in_thinking:
                    in_thinking = True
                    if session.show_thinking:
                        stdout.write(_dim("Thinking...\n", color=color))
                        thinking_shown = True
                    else:
                        stdout.write(_dim("Thinking...", color=color))
                    stdout.flush()
                if session.show_thinking:
                    stdout.write(_dim(str(reasoning), color=color))
                    stdout.flush()
            if content:
                if first_token_at is None:
                    first_token_at = time.monotonic() - t0
                if in_thinking:
                    in_thinking = False
                    if thinking_shown:
                        stdout.write(_dim("\n...done thinking.\n\n", color=color))
                    else:
                        stdout.write("\r\x1b[K" if color else "\n")
                text = str(content)
                answer_chunks.append(text)
                stdout.write(text)
                stdout.flush()

        if in_thinking:
            if thinking_shown:
                stdout.write(_dim("\n...done thinking.\n", color=color))
            else:
                stdout.write("\r\x1b[K" if color else "\n")
        stdout.write("\n")
        stdout.flush()
    except KeyboardInterrupt:
        conn.close()
        stdout.write(_dim("\n[cancelled]\n", color=color))
        stdout.flush()
        return False, None
    except (OSError, http.client.HTTPException) as exc:
        print(f"error: connection lost: {exc}", file=stderr)
        return False, str(exc)
    finally:
        conn.close()

    stats.elapsed_seconds = time.monotonic() - t0
    stats.ttft_seconds = first_token_at
    session.last_stats = stats
    answer_text = "".join(answer_chunks)
    session.messages.append({"role": "user", "content": user_text})
    session.messages.append({"role": "assistant", "content": answer_text})
    if session.verbose:
        parts: list[str] = []
        if stats.tok_per_sec > 0:
            parts.append(f"{stats.tok_per_sec:.1f} tok/s")
        if stats.ttft_seconds is not None:
            parts.append(f"TTFT {stats.ttft_seconds:.2f}s")
        if stats.completion_tokens:
            parts.append(f"{stats.completion_tokens} out")
        if stats.prompt_tokens:
            parts.append(f"{stats.prompt_tokens} prompt")
        if parts:
            stdout.write(_dim("  " + " · ".join(parts) + "\n", color=color))
            stdout.flush()
    return True, None


def _format_stats(session: ChatSession) -> str:
    lines: list[str] = []
    if session.last_stats is None:
        lines.append("No completed turns yet.")
    else:
        s = session.last_stats
        ttft = f"{s.ttft_seconds:.2f}s" if s.ttft_seconds is not None else "-"
        tps = f"{s.tok_per_sec:.1f} tok/s" if s.tok_per_sec > 0 else "-"
        lines.append(
            f"Last turn: {tps} · TTFT {ttft} · prompt {s.prompt_tokens} tok · "
            f"out {s.completion_tokens} tok · elapsed {s.elapsed_seconds:.2f}s"
        )
    status, doc = _http_get_json(session.base_url, "/v1/vtrino/stats", timeout=2.0)
    if status == 200 and isinstance(doc, dict):
        recent = doc.get("recent") or []
        if recent:
            last = recent[-1]
            kv_path = last.get("kv_path") or "-"
            kv_reused = last.get("kv_reused_tokens")
            hit = last.get("hit_rate")
            kv_info = f"KV {kv_path}"
            if isinstance(kv_reused, int):
                kv_info += f" ({kv_reused} tok reused)"
            if isinstance(hit, (int, float)):
                kv_info += f" · expert hit {hit * 100:.1f}%"
            lines.append(f"Server   : {kv_info}")
    lines.append(f"History  : {len(session.messages) // 2} turns · think={session.think}")
    return "\n".join(lines)


def handle_slash_command(session: ChatSession, raw: str, *, out: TextIO) -> str | None:
    """Process a `/...` REPL command. Returns `'exit'` to terminate the REPL, else `None`."""
    parts = raw.strip().split(None, 2)
    cmd = parts[0].lower()
    arg1 = parts[1] if len(parts) >= 2 else ""
    rest = raw.strip()[len(parts[0]):].strip()

    if cmd in ("/bye", "/exit", "/quit"):
        return "exit"
    if cmd in ("/?", "/help"):
        out.write(_HELP_TEXT + "\n")
        return None
    if cmd == "/clear":
        session.messages.clear()
        out.write("Cleared conversation history.\n")
        return None
    if cmd == "/think":
        if not arg1:
            out.write(f"Reasoning effort: {session.think} (options: {', '.join(THINK_LEVELS)})\n")
            return None
        level = arg1.lower()
        if level not in THINK_LEVELS:
            out.write(f"Unknown reasoning level {arg1!r}. Choose one of: {', '.join(THINK_LEVELS)}\n")
            return None
        session.think = level
        out.write(f"Reasoning effort set to {level}.\n")
        return None
    if cmd == "/show-thinking":
        if not arg1:
            out.write(f"Show thinking: {'on' if session.show_thinking else 'off'}\n")
            return None
        val = arg1.lower()
        if val not in ("on", "off"):
            out.write("Usage: /show-thinking [on|off]\n")
            return None
        session.show_thinking = val == "on"
        out.write(f"Show thinking set to {val}.\n")
        return None
    if cmd == "/system":
        if not rest:
            out.write(f"System prompt: {session.system_prompt or '(default)'}\n")
        elif rest.lower() == "clear":
            session.system_prompt = ""
            out.write("System prompt cleared (using model default).\n")
        else:
            session.system_prompt = rest
            out.write("System prompt updated.\n")
        return None
    if cmd == "/set":
        if len(parts) < 3:
            out.write("Usage: /set <temperature|top_p|max_tokens|verbose> <value>\n")
            return None
        key, val = parts[1].lower(), parts[2].strip()
        try:
            if key == "temperature":
                session.temperature = None if val.lower() == "default" else float(val)
                out.write(f"temperature = {session.temperature}\n")
            elif key == "top_p":
                session.top_p = None if val.lower() == "default" else float(val)
                out.write(f"top_p = {session.top_p}\n")
            elif key == "max_tokens":
                session.max_tokens = None if val.lower() == "default" else int(val)
                out.write(f"max_tokens = {session.max_tokens}\n")
            elif key == "verbose":
                if val.lower() not in ("on", "off"):
                    out.write("Usage: /set verbose <on|off>\n")
                else:
                    session.verbose = val.lower() == "on"
                    out.write(f"verbose = {'on' if session.verbose else 'off'}\n")
            else:
                out.write(f"Unknown parameter {key!r}. Supported: temperature, top_p, max_tokens, verbose\n")
        except ValueError:
            out.write(f"Invalid value for {key}: {val!r}\n")
        return None
    if cmd == "/stats":
        out.write(_format_stats(session) + "\n")
        return None
    out.write(f"Unknown command {cmd!r}. Type /? for help.\n")
    return None


def _read_user_input(prompt: str, cont_prompt: str, *, inp: TextIO, out: TextIO) -> str | None:
    """Read one user message (supports `\"\"\"` multi-line blocks and trailing `\\`). Returns None on EOF."""
    use_builtin_input = inp is sys.stdin and out is sys.stdout and sys.stdin.isatty()

    def _readline(p: str) -> str | None:
        if use_builtin_input:
            try:
                return input(p)
            except EOFError:
                return None
        if p:
            out.write(p)
            out.flush()
        line = inp.readline()
        if line == "":
            return None
        return line.rstrip("\r\n")

    first = _readline(prompt)
    if first is None:
        return None

    # Triple-quote multi-line block (Ollama style)
    if first.startswith('"""'):
        body = first[3:]
        if body.endswith('"""') and len(body) >= 3:
            return body[:-3]
        lines = [body] if body else []
        while True:
            nxt = _readline(cont_prompt)
            if nxt is None:
                break
            if nxt.endswith('"""'):
                tail = nxt[:-3]
                if tail:
                    lines.append(tail)
                break
            lines.append(nxt)
        return "\n".join(lines)

    # Trailing backslash line continuation
    if first.endswith("\\"):
        lines = [first[:-1]]
        while True:
            nxt = _readline(cont_prompt)
            if nxt is None:
                break
            if nxt.endswith("\\"):
                lines.append(nxt[:-1])
            else:
                lines.append(nxt)
                break
        return "\n".join(lines)

    return first


def run_chat_repl(
    session: ChatSession,
    *,
    header: str = "",
    one_shot: str | None = None,
    interactive: bool | None = None,
    inp: TextIO | None = None,
    out: TextIO | None = None,
    err: TextIO | None = None,
) -> int:
    """Run either a single-shot prompt or the interactive `>>> ` REPL loop."""
    stdin = inp or sys.stdin
    stdout = out or sys.stdout
    stderr = err or sys.stderr
    color = _use_color(stdout)

    if one_shot is not None:
        ok, error = stream_chat_turn(session, one_shot, out=stdout, err=stderr)
        if not ok and error:
            print(f"BLOCK {error}", file=stderr)
            return 2
        return 0

    stdin_tty = bool(callable(getattr(stdin, "isatty", None)) and stdin.isatty()) if interactive is None else interactive
    if not stdin_tty:
        piped = stdin.read().strip()
        if not piped:
            return 0
        ok, error = stream_chat_turn(session, piped, out=stdout, err=stderr)
        if not ok and error:
            print(f"BLOCK {error}", file=stderr)
            return 2
        return 0

    try:
        import readline  # noqa: F401  # Enables line editing & arrow-key history on Unix TTYs
    except ImportError:
        pass

    if header:
        stdout.write(_dim(header + "\n", color=color))
    prompt = _bold(">>> ", color=color)
    cont_prompt = _dim("... ", color=color)

    while True:
        try:
            text = _read_user_input(prompt, cont_prompt, inp=stdin, out=stdout)
        except KeyboardInterrupt:
            stdout.write(_dim("\n(Use /bye or Ctrl-D to exit)\n", color=color))
            stdout.flush()
            continue
        if text is None:
            stdout.write("\n")
            stdout.flush()
            return 0
        stripped = text.strip()
        if not stripped:
            continue
        if stripped.startswith("/"):
            action = handle_slash_command(session, stripped, out=stdout)
            stdout.flush()
            if action == "exit":
                return 0
            continue
        ok, error = stream_chat_turn(session, text, out=stdout, err=stderr)
        if not ok and error:
            print(f"error: {error}", file=stderr)
        stdout.write("\n")
        stdout.flush()


def main_chat(argv: list[str]) -> int:
    """CLI entrypoint for `vtrino chat`: Ollama-style terminal chat (standalone or `--attach`)."""
    from vtrino_engine.cli import _speculative_option
    from vtrino_engine.routed.dynamic_types import parse_gpu_standin

    parser = argparse.ArgumentParser(
        prog="vtrino chat",
        description="Interactive terminal chat with Vtrino-V1-Flash (standalone auto-start or --attach to a running API server)",
    )
    parser.add_argument("model_dir", nargs="?", type=Path, default=None,
                        help="local model directory (default: $VTRINO_MODEL_DIR or ~/.cache/vtrino/Vtrino-V1-Flash)")
    parser.add_argument("-p", "--prompt", default=None, help="send a single prompt non-interactively and exit")
    parser.add_argument("--attach", action="store_true",
                        help="connect to an already-running `vtrino run` / `vtrino serve` server instead of loading the model")
    parser.add_argument("--url", default=None, help="running server URL to attach to (e.g. http://127.0.0.1:18085)")
    parser.add_argument("--host", default="127.0.0.1", help="host to attach to when using --attach/--port (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help="port of a running server to attach to (implies --attach)")
    parser.add_argument("--think", choices=THINK_LEVELS, default="xhigh", help="reasoning effort (default: xhigh)")
    parser.add_argument("--no-show-thinking", action="store_true", help="hide live thinking tokens while keeping reasoning enabled")
    parser.add_argument("--system", default="", help="optional system prompt override")
    parser.add_argument("--temperature", type=float, default=None, help="sampling temperature")
    parser.add_argument("--top-p", type=float, default=None, help="nucleus sampling top_p")
    parser.add_argument("--max-tokens", type=int, default=None, help="max output tokens per turn")
    parser.add_argument("--root", type=Path, default=None, help="alias for model_dir (standalone mode)")
    parser.add_argument("--manifest-sha256", default=None,
                        help="SHA-256 pin of vtrino-manifest.json (defaults to official release pin)")
    parser.add_argument("--repo-id", default=OFFICIAL_REPO_ID, help=f"Hugging Face repo for auto-download (default: {OFFICIAL_REPO_ID})")
    parser.add_argument("--no-download", action="store_true", help="do not access Hugging Face to download or sync updates")
    parser.add_argument("--backend", choices=["auto", "torch", "mlx", "reference"], default="auto",
                        help="compute backend for standalone mode (default: auto-detect CUDA or MLX)")
    parser.add_argument("--device", default=None, help="torch device for standalone mode (default: CUDA GPU with the most free VRAM)")
    parser.add_argument("--toy", action="store_true", help="launch the tiny synthetic model for instant terminal chat testing")
    parser.add_argument("--speculative", default="auto", choices=["auto", "off", "1", "4", "8"],
                        help="speculative decoding block (default: auto)")
    parser.add_argument("--fast", action="store_true",
                        help="speed-priority P2PR preset for standalone mode (calibrated 0.025-0.055 per-layer thresholds, layer_cap=1, token_cap=48; "
                             "trades output quality for higher tok/s; benchmark quality unverified)")
    parser.add_argument("--non-routed-nvfp4", action="store_true",
                        help="load 4-bit NVFP4 non-routed layer weights from non-routed-nvfp4/ in standalone mode "
                             "(lm_head stays FP8; independent of --fast; may reduce output quality vs FP8, benchmark quality unverified)")
    parser.add_argument("--gpu-slots", type=int, default=None, help="CUDA GPU-tier expert slots override")
    parser.add_argument("--kv-placement", choices=["gpu", "ram_pinned", "unified"], default=None, help="KV cache placement override")
    parser.add_argument("--gpu-standin", type=str, default=None,
                        help="GPU-resident expert stand-in on CUDA (default: auto — 0/exact on 24GB+ [>=5000 slots], "
                             "balanced on 12-16GB with slight quality tradeoff; pass 0 for exact routing)")
    parser.add_argument("--direct-uva", action=argparse.BooleanOptionalAction, default=None,
                        help="CUDA Direct UVA toggle (default: auto)")
    parser.add_argument("--config", type=Path, default=None, help="execution settings JSON/YAML")
    parser.add_argument("--ignore-hardware-check", action="store_true",
                        help="bypass pre-download and startup RAM/VRAM/Metal/disk capacity checks")
    parser.add_argument("--verbose", action="store_true", help="show per-turn speed/token stats and backend diagnostics")
    args = parser.parse_args(argv)

    def _make_session(base_url: str) -> ChatSession:
        return ChatSession(
            base_url=base_url,
            think=args.think,
            show_thinking=not args.no_show_thinking,
            system_prompt=args.system,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            verbose=args.verbose,
        )

    attach_mode = bool(args.attach or args.url is not None or args.port is not None)
    if attach_mode:
        if args.toy:
            print("BLOCK --toy cannot be combined with --attach/--url/--port.", file=sys.stderr)
            return 2
        if args.fast:
            print("BLOCK --fast cannot be combined with --attach/--url/--port.", file=sys.stderr)
            return 2
        if args.non_routed_nvfp4:
            print("BLOCK --non-routed-nvfp4 cannot be combined with --attach/--url/--port.", file=sys.stderr)
            return 2
        base_url = args.url.rstrip("/") if args.url else f"http://{args.host}:{args.port or 18085}"
        try:
            backend_name = check_server_ready(base_url)
        except BlockError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        session = _make_session(base_url)
        header = f"Connected to {base_url} · {MODEL_NAME} ({backend_name}) — /? for help, /bye to exit"
        return run_chat_repl(session, header=header, one_shot=args.prompt)

    if args.toy:
        if args.fast:
            print("BLOCK --fast cannot be combined with --toy.", file=sys.stderr)
            return 2
        if args.non_routed_nvfp4:
            print("BLOCK --non-routed-nvfp4 cannot be combined with --toy.", file=sys.stderr)
            return 2
        from vtrino_engine.serve import run_toy_server

        spec = None if args.speculative in ("auto", "off", "1") else _speculative_option(args.speculative)

        def _chat_toy(port: int) -> int:
            session = _make_session(f"http://127.0.0.1:{port}")
            header = f"{MODEL_NAME} (synthetic toy) — /? for help, /bye to exit"
            return run_chat_repl(session, header=header, one_shot=args.prompt)

        return run_toy_server(
            host="127.0.0.1",
            port=0,
            max_queue=2,
            speculative=spec,
            quiet_startup=not args.verbose,
            on_ready=_chat_toy,
        )

    # Auto-attach when plain `vtrino chat` is invoked and a Vtrino server is already running on default port 18085.
    explicit_standalone = any((
        args.model_dir is not None,
        args.root is not None,
        args.device is not None,
        args.backend != "auto",
        args.gpu_slots is not None,
        args.kv_placement is not None,
        args.gpu_standin is not None,
        args.direct_uva is not None,
        args.config is not None,
        args.no_download,
        args.fast,
    ))
    if not explicit_standalone:
        running = probe_vtrino_server(args.host, 18085)
        if running is not None:
            session = _make_session(str(running["base_url"]))
            header = (
                f"Auto-attached to running server at {running['base_url']} · {MODEL_NAME} "
                f"({running['backend']}) — /? for help, /bye to exit"
            )
            return run_chat_repl(session, header=header, one_shot=args.prompt)

    if args.model_dir is not None and args.root is not None:
        print("BLOCK specify either positional model_dir or --root, not both.", file=sys.stderr)
        return 2
    root = (args.root or args.model_dir or default_model_dir()).expanduser().resolve()
    try:
        if args.backend == "auto":
            backend, device, hw_label = detect_default_backend()
            if args.device is not None:
                if backend != "torch":
                    raise BlockError("BLOCK --device can only be specified with --backend torch.")
                device = args.device
        else:
            backend = args.backend
            if backend == "torch":
                if args.device is not None:
                    device = args.device
                    hw_label = f"torch ({device})"
                else:
                    gpus = list_cuda_gpus()
                    if gpus:
                        best = select_best_cuda_device(gpus)
                        device = f"cuda:{best.index}"
                        hw_label = (
                            f"CUDA {best.name} ({device}, {best.free_bytes / (2**30):.1f}/{best.total_bytes / (2**30):.1f} GiB free; "
                            f"{len(gpus)} GPUs)"
                            if len(gpus) > 1
                            else f"CUDA ({best.name})"
                        )
                    else:
                        device = "cuda:0"
                        hw_label = "torch (cuda:0)"
            else:
                if args.device is not None:
                    raise BlockError("BLOCK --device can only be specified with --backend torch.")
                device = None
                hw_label = "MLX / Metal" if backend == "mlx" else "CPU reference"

        is_cuda = backend == "torch" and isinstance(device, str) and device.startswith("cuda")
        is_mlx = backend == "mlx"
        effective_nvfp4 = bool(args.non_routed_nvfp4)
        if is_cuda and not effective_nvfp4:
            auto_nv4, nv4_notice = auto_non_routed_nvfp4_for_cuda(device)
            if auto_nv4:
                effective_nvfp4 = True
                if nv4_notice:
                    print(nv4_notice, file=sys.stderr)

        manifest_sha256_explicit = args.manifest_sha256 is not None
        effective_sha = OFFICIAL_MANIFEST_SHA256 if args.manifest_sha256 is None else args.manifest_sha256

        has_manifest = (root / "vtrino-manifest.json").is_file()
        if not has_manifest and args.no_download:
            raise BlockError(
                f"BLOCK model directory does not contain vtrino-manifest.json: {root}. "
                "Run `vtrino pull` or omit `--no-download` to download automatically."
            )

        preflight_hardware_check(
            backend=backend,
            device=device,
            root=root,
            will_download=not has_manifest,
            kv_placement=args.kv_placement,
            gpu_slots=args.gpu_slots,
            speculative=args.speculative,
            settings_path=args.config,
            non_routed_nvfp4=effective_nvfp4,
            ignore_hardware_check=args.ignore_hardware_check,
        )

        root, effective_sha = sync_model_for_launch(
            root=root,
            repo_id=args.repo_id,
            manifest_sha256=effective_sha,
            manifest_sha256_explicit=manifest_sha256_explicit,
            no_download=args.no_download,
            non_routed_nvfp4=effective_nvfp4,
            pull_fn=pull_model,
        )

        from vtrino_engine.config.placement import is_auto_gpu_standin

        gpu_standin_raw = ("auto" if is_cuda else "0") if args.gpu_standin is None else args.gpu_standin
        if not is_auto_gpu_standin(gpu_standin_raw):
            parse_gpu_standin(gpu_standin_raw)
    except (BlockError, OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    display_label = f"{hw_label} · fast" if args.fast else hw_label
    if effective_nvfp4:
        display_label = f"{display_label} · nvfp4"
    print(f"Vtrino-Engine: loading {MODEL_NAME} on {display_label} ...", file=sys.stderr, flush=True)

    from vtrino_engine.serve import run_distribution_server

    spec_opt = _speculative_option(args.speculative)
    overrides: dict[str, Any] = {}
    if args.kv_placement is not None:
        overrides["kv_placement"] = args.kv_placement

    def _chat_live(port: int) -> int:
        session = _make_session(f"http://127.0.0.1:{port}")
        header = f"{MODEL_NAME} ({display_label}) — /? for help, /bye to exit"
        return run_chat_repl(session, header=header, one_shot=args.prompt)

    return run_distribution_server(
        root=str(root),
        manifest_sha256=effective_sha,
        host="127.0.0.1",
        port=0,
        max_queue=2,
        backend=backend,
        device=device,
        speculative=spec_opt,
        speculative_explicit=args.speculative != "auto",
        gpu_slots=args.gpu_slots,
        settings_path=args.config,
        qsa_prefill_batched=is_cuda,
        malloc_policy="fixed-trim" if is_cuda else "default",
        fast_mode=args.fast,
        non_routed_nvfp4=effective_nvfp4,
        expert_prefetch=(is_cuda or (is_mlx and not args.fast)),
        mlx_dynamic_block=1,
        spec_state_capture=(is_cuda or is_mlx),
        qsa_triton_attention=is_cuda,
        routed_prefill_bf16=is_cuda,
        prefill_observe_gpu=is_cuda,
        gpu_standin=gpu_standin_raw,
        routed_int8=is_cuda,
        prefetch_rule=is_cuda,
        ram_handshake=is_cuda,
        ram_handshake_loads=is_cuda,
        direct_uva=args.direct_uva,
        verify_graph=(None if is_cuda else False),
        drafter_shared_head=is_cuda,
        mlx_fp8_kernel=True,
        mlx_gdn_kernel=True,
        mlx_routed_kernel=True,
        settings_overrides=overrides,
        quiet_startup=not args.verbose,
        backend_label=display_label,
        ignore_hardware_check=args.ignore_hardware_check,
        emit_hardware_warnings=False,
        on_ready=_chat_live,
    )


__all__ = [
    "ChatSession",
    "TurnStats",
    "check_server_ready",
    "handle_slash_command",
    "main_chat",
    "run_chat_repl",
    "stream_chat_turn",
]
