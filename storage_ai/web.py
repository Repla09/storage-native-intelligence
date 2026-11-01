"""A loopback UI with same-origin checks and serialized inference."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import threading

from .research import ask
from .store import Store


def create_server(client, db, port=8765, steps=2, max_tokens=384):
    token = secrets.token_urlsafe(32)
    inference_lock = threading.Lock()
    template = Path(__file__).with_name("web.html").read_text()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass  # Questions and private source text do not go into HTTP logs.

        def allowed_host(self):
            actual_port = self.server.server_port
            return self.headers.get("Host") in {f"127.0.0.1:{actual_port}", f"localhost:{actual_port}"}

        def send(self, status, payload, kind="application/json"):
            body = payload.encode() if isinstance(payload, str) else json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; "
                             f"script-src 'nonce-{token}'; style-src 'unsafe-inline'; "
                             "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not self.allowed_host():
                self.send(403, {"error": "Invalid host"})
            elif self.path == "/":
                self.send(200, template.replace("__TOKEN__", token), "text/html")
            elif self.path == "/api/status":
                with Store(db) as store:
                    self.send(200, {"mode": "offline", **store.stats()})
            else:
                self.send(404, {"error": "Not found"})

        def do_POST(self):
            allowed_origins = {f"http://127.0.0.1:{self.server.server_port}",
                               f"http://localhost:{self.server.server_port}"}
            if (not self.allowed_host() or self.headers.get("Origin") not in allowed_origins
                    or self.headers.get("X-Session-Token") != token):
                self.send(403, {"error": "Invalid session or origin"})
                return
            if self.path != "/api/ask":
                self.send(404, {"error": "Not found"})
                return
            if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                self.send(415, {"error": "JSON required"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 32000:
                    raise ValueError("Request is too large or empty")
                data = json.loads(self.rfile.read(length))
                question = data.get("question")
                if not isinstance(question, str):
                    raise ValueError("Question must be text")
            except (ValueError, AttributeError) as exc:
                self.send(400, {"error": str(exc)})
                return
            if not inference_lock.acquire(blocking=False):
                self.send(429, {"error": "Another question is being researched. Please wait."})
                return
            try:
                with Store(db) as store:
                    result = ask(client, store, question, steps=steps, max_tokens=max_tokens)
                self.send(200, result)
            except ValueError as exc:
                self.send(400, {"error": str(exc)})
            except (OSError, RuntimeError) as exc:
                self.send(502, {"error": str(exc)})
            finally:
                inference_lock.release()

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(client, db, port, steps=2, max_tokens=384):
    server = create_server(client, db, port, steps, max_tokens)
    print(f"Open http://127.0.0.1:{server.server_port} — Ctrl+C to stop", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
