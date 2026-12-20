"""Pluggable chat model clients. The agent only needs ``chat(messages, tools)``."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable, Protocol

from .ollama import OllamaHTTP


@dataclass
class ToolCall:
    name: str
    arguments: dict


@dataclass
class LLMReply:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)


class LLM(Protocol):
    def chat(self, messages: list[dict], tools: list[dict]) -> LLMReply: ...


class OllamaChat:
    def __init__(self, model: str = "qwen2.5:3b", http: OllamaHTTP | None = None,
                 temperature: float = 0.0, num_ctx: int = 8192, max_tokens: int = 400):
        self.model = model
        self.http = http or OllamaHTTP()
        self.options = {"temperature": temperature, "num_ctx": num_ctx, "seed": 7,
                        "num_predict": max_tokens, "repeat_penalty": 1.1}

    def chat(self, messages: list[dict], tools: list[dict]) -> LLMReply:
        resp = self.http.post("/api/chat", {
            "model": self.model, "messages": messages, "tools": tools,
            "stream": False, "options": self.options,
        })
        msg = resp.get("message", {})
        calls = []
        for c in msg.get("tool_calls") or []:
            fn = c.get("function", {})
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            calls.append(ToolCall(fn.get("name", ""), args))
        return LLMReply(msg.get("content") or "", calls)


class FakeLLM:
    """A scripted model for tests: give it replies, or a function of the messages."""

    def __init__(self, script: list[LLMReply] | Callable[[list[dict]], LLMReply]):
        self.script = script
        self.calls: list[list[dict]] = []

    def chat(self, messages: list[dict], tools: list[dict]) -> LLMReply:
        self.calls.append([dict(m) for m in messages])
        if callable(self.script):
            return self.script(messages)
        if not self.script:
            raise AssertionError("FakeLLM ran out of scripted replies")
        return self.script.pop(0)
