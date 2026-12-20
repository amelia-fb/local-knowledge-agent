"""Tiny HTTP client for a local Ollama server (standard library only)."""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request


class OllamaError(RuntimeError):
    pass


class OllamaHTTP:
    def __init__(self, host: str | None = None, timeout: float = 300.0):
        self.host = (host or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host
        self.timeout = timeout

    def post(self, path: str, payload: dict) -> dict:
        req = urllib.request.Request(
            self.host + path,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.URLError as e:
            raise OllamaError(
                f"Could not reach Ollama at {self.host} ({e}). Start it with `ollama serve`."
            ) from e

    def available(self) -> bool:
        try:
            with urllib.request.urlopen(self.host + "/api/tags", timeout=2) as resp:
                return resp.status == 200
        except (urllib.error.URLError, OSError):
            return False
