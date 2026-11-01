"""A bounded CPU-only llama.cpp process and loopback-only JSON client."""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import platform
import secrets
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from .setup import DEFAULT_MODEL, ROOT, find_binary


def local_url(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    if (parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
            or parsed.username or parsed.password or parsed.query or parsed.fragment):
        raise ValueError("The model endpoint must be a loopback HTTP URL")
    return url.rstrip("/")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("Model endpoints may not redirect requests")


class Client:
    def __init__(self, url: str, timeout: float = 180, api_key: str | None = None, context=4096):
        self.url = local_url(url)
        self.timeout = timeout
        self.api_key = api_key
        self.context = context
        # Ignore HTTP_PROXY/HTTPS_PROXY: local inference must remain local.
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())

    def request(self, path: str, payload=None, timeout=None):
        data = None if payload is None else json.dumps(payload).encode()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        req = urllib.request.Request(self.url + path, data=data, headers=headers)
        try:
            with self.opener.open(req, timeout=timeout or self.timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            detail = exc.read(2048).decode(errors="replace")
            raise RuntimeError(f"Model server returned HTTP {exc.code}: {detail}") from exc

    def complete(self, messages, max_tokens=256, schema=None):
        payload = {
            "messages": messages, "max_tokens": max_tokens,
            "temperature": 0.0, "seed": 42, "stream": False,
            "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if schema:
            payload["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "research_action", "strict": True, "schema": schema}}
        started = time.perf_counter()
        rendered = self.request("/apply-template", {
            "messages": messages, "chat_template_kwargs": {"enable_thinking": False}})
        tokens = self.request("/tokenize", {"content": rendered["prompt"], "parse_special": True})
        if len(tokens["tokens"]) + max_tokens + 64 > self.context:
            raise ValueError("Question and evidence exceed the local context budget. "
                             "Try a shorter question or fewer source passages.")
        result = self.request("/v1/chat/completions", payload)
        elapsed = time.perf_counter() - started
        choice = result["choices"][0]
        message = choice["message"]
        text = message.get("content") or ""
        return {"text": text.strip(), "usage": result.get("usage", {}),
                "timings": result.get("timings", {}), "elapsed_seconds": elapsed,
                "finish_reason": choice.get("finish_reason"),
                "reasoning": message.get("reasoning_content", "")}


class MemorySampler:
    """Sample process RSS, not total RAM, unified GPU memory, or an exact peak."""
    def __init__(self, pid: int):
        self.pid, self.peak_bytes, self.samples = pid, 0, 0
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self.stop_event.is_set():
            try:
                if platform.system() == "Linux":
                    values = Path(f"/proc/{self.pid}/status").read_text().splitlines()
                    rss = next(int(line.split()[1]) * 1024 for line in values
                               if line.startswith("VmRSS:"))
                else:
                    out = subprocess.run(["ps", "-o", "rss=", "-p", str(self.pid)],
                                         capture_output=True, text=True, timeout=2)
                    rss = int(out.stdout.strip()) * 1024
                self.peak_bytes = max(self.peak_bytes, rss)
                self.samples += 1
            except (OSError, ValueError, StopIteration, subprocess.TimeoutExpired):
                pass
            self.stop_event.wait(0.25)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=3)


class ModelServer:
    def __init__(self, model=DEFAULT_MODEL, threads=4, context=4096, log=None):
        self.model = Path(model).resolve()
        if not self.model.is_file():
            raise FileNotFoundError(f"Model not found: {self.model}. Run python3 -m storage_ai setup")
        if not 1 <= threads <= 64 or not 1024 <= context <= 8192:
            raise ValueError("Use 1–64 threads and a 1024–8192 token context")
        self.binary = find_binary("llama-server")
        self.threads, self.context = threads, context
        self.log_path = Path(log) if log else ROOT / "data" / "llama-server.log"
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.api_key = secrets.token_urlsafe(32)
        self.client = Client(self.url, api_key=self.api_key, context=context)
        self.process = None
        self.sampler = None
        self.load_seconds = None

    def command(self):
        return [str(self.binary), "-m", str(self.model), "--host", "127.0.0.1",
                "--port", str(self.port), "--ctx-size", str(self.context),
                "--threads", str(self.threads), "--threads-batch", str(self.threads),
                "--n-gpu-layers", "0", "--device", "none", "--offline",
                "--parallel", "1", "--batch-size", "256",
                "--ubatch-size", "128", "--jinja", "--no-webui"]

    def __enter__(self):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_handle = self.log_path.open("w")
        # Child settings only; do not alter the user's shell or other applications.
        env = dict(os.environ)
        env.update({"GGML_METAL_NDEBUG": "1", "HF_HUB_OFFLINE": "1",
                    "LLAMA_API_KEY": self.api_key})
        self.process = subprocess.Popen(self.command(), stdout=self.log_handle,
                                        stderr=subprocess.STDOUT, env=env)
        self.sampler = MemorySampler(self.process.pid)
        self.sampler.start()
        started = time.perf_counter()
        try:
            while time.perf_counter() - started < 120:
                if self.process.poll() is not None:
                    raise RuntimeError(f"llama-server exited; see {self.log_path}")
                try:
                    self.client.request("/health", timeout=1)
                    self.load_seconds = time.perf_counter() - started
                    return self
                except (OSError, RuntimeError):
                    time.sleep(0.2)
            raise TimeoutError(f"Model startup timed out; see {self.log_path}")
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *_):
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if self.sampler:
            self.sampler.stop()
        self.log_handle.close()


@contextmanager
def connection(endpoint=None, model=DEFAULT_MODEL, threads=4):
    if endpoint:
        yield Client(endpoint, api_key=os.environ.get("STORAGE_AI_API_KEY")), None
    else:
        with ModelServer(model, threads) as server:
            yield server.client, server
