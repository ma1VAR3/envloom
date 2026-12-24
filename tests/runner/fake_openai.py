"""An in-process, OpenAI-compatible chat-completions server with scripted replies (tests only).

It binds to ``127.0.0.1`` on a random port, so tests stay offline. A *script* maps the request's
messages to the reply text (or to an HTTP error status); every request is recorded with its
headers so tests can check what was sent.
"""

import json
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

#: A script returns the assistant text, or an ``int`` HTTP status to fail the request with.
Script = Callable[[list[dict[str, str]]], str | int]


@dataclass
class FakeOpenAI:
    """Handle of a running fake server."""

    base_url: str
    requests: list[dict[str, Any]] = field(default_factory=list)
    headers: list[dict[str, str]] = field(default_factory=list)
    prompt_tokens: int = 1000
    completion_tokens: int = 100
    report_cost: float | None = None


def bash(command: str, text: str = "Running a command.") -> str:
    """A reply holding one fenced bash block."""
    return f"{text}\n\n```bash\n{command}\n```\n"


SUBMIT = bash("echo ENVLOOM_SUBMIT", "Done.")


def turns(messages: list[dict[str, str]]) -> int:
    """How many assistant replies the transcript already holds."""
    return sum(m["role"] == "assistant" for m in messages)


@contextmanager
def fake_openai(script: Script) -> Iterator[FakeOpenAI]:
    """Run a fake server for the duration of the ``with`` block."""
    lock = threading.Lock()
    handle: FakeOpenAI | None = None

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            assert handle is not None
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with lock:
                handle.requests.append(body)
                handle.headers.append({k.lower(): v for k, v in self.headers.items()})
            reply = script(body["messages"]) if self.path.endswith("/chat/completions") else 404
            if isinstance(reply, int):
                self.send_response(reply)
                self.end_headers()
                self.wfile.write(b'{"error": "scripted failure"}')
                return
            usage: dict[str, Any] = {
                "prompt_tokens": handle.prompt_tokens,
                "completion_tokens": handle.completion_tokens,
            }
            if handle.report_cost is not None:
                usage["cost"] = handle.report_cost
            data = json.dumps(
                {
                    "id": "chatcmpl-fake",
                    "object": "chat.completion",
                    "model": body.get("model"),
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": reply},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": usage,
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    handle = FakeOpenAI(base_url=f"http://127.0.0.1:{server.server_address[1]}/v1")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield handle
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
