"""The agent's tools. Each returns plain text for the model and records what it showed."""
from __future__ import annotations

import datetime as dt
import re
from pathlib import Path
from typing import Callable

from .chunking import format_ref
from .citations import SeenLines
from .embeddings import Embedder
from .loaders import load_lines
from .search import Hit, HybridSearcher
from .store import Store

# confirm(path, content) -> True to write the note
Confirm = Callable[[str, str], bool]

TOOL_SPECS = [
    {"type": "function", "function": {
        "name": "search_notes",
        "description": "Search the user's notes (keyword + meaning). Returns passages with line markers to cite.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "What to look for"},
            "k": {"type": "integer", "description": "How many passages (default 5)"},
        }, "required": ["query"]},
    }},
    {"type": "function", "function": {
        "name": "read_note",
        "description": "Read a note file, or a line range of it, with line markers.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Path as shown in search results"},
            "start_line": {"type": "integer"}, "end_line": {"type": "integer"},
        }, "required": ["path"]},
    }},
    {"type": "function", "function": {
        "name": "list_recent",
        "description": "List the most recently changed notes.",
        "parameters": {"type": "object", "properties": {"limit": {"type": "integer"}}},
    }},
    {"type": "function", "function": {
        "name": "save_note",
        "description": "Save a new note to the inbox folder. Only when the user asks to save or remember something.",
        "parameters": {"type": "object", "properties": {
            "title": {"type": "string"}, "content": {"type": "string"},
        }, "required": ["title", "content"]},
    }},
]


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "note"


class NoteTools:
    def __init__(self, store: Store, searcher: HybridSearcher, embedder: Embedder,
                 confirm: Confirm | None = None, inbox: str = "inbox"):
        self.store = store
        self.searcher = searcher
        self.embedder = embedder
        self.confirm = confirm or (lambda path, content: False)
        self.inbox = inbox
        self.seen = SeenLines()
        self.last_hits: list[Hit] = []

    @property
    def root(self) -> Path:
        assert self.store.root is not None, "no notes ingested yet: run `lka ingest <folder>`"
        return self.store.root

    def call(self, name: str, args: dict) -> str:
        fn = {"search_notes": self.search_notes, "read_note": self.read_note,
              "list_recent": self.list_recent, "save_note": self.save_note}.get(name)
        if fn is None:
            return f"Unknown tool {name!r}."
        try:
            return fn(**args)
        except TypeError as e:
            return f"Bad arguments for {name}: {e}"

    # --- tools ----------------------------------------------------------
    def search_notes(self, query: str, k: int = 5) -> str:
        hits = self.searcher.search(query, k=max(1, min(int(k), 10)))
        self.last_hits = hits
        if not hits:
            return "No matching notes."
        blocks = []
        for h in hits:
            c = h.chunk
            self.seen.add(c.path, c.page, [l.line for l in c.lines])
            blocks.append(f"From {c.path} ({c.heading or 'no heading'}):\n{c.numbered()}")
        return "\n\n".join(blocks)

    def _resolve(self, path: str) -> Path | None:
        target = (self.root / path).resolve()
        if self.root not in target.parents or not target.is_file():
            return None
        return target

    def read_note(self, path: str, start_line: int | None = None, end_line: int | None = None) -> str:
        target = self._resolve(path)
        if target is None:
            return f"No note at {path!r}."
        rel = target.relative_to(self.root).as_posix()
        lines = load_lines(target)
        lo, hi = int(start_line or 1), int(end_line or 10**9)
        chosen = [l for l in lines if lo <= l.line <= hi][:200]
        out = []
        for l in chosen:
            out.append(f"[{format_ref(rel, l.line, None, l.page)}] {l.text}")
            self.seen.add(rel, l.page, [l.line])
        return f"File {rel}:\n" + "\n".join(out)

    def list_recent(self, limit: int = 5) -> str:
        rows = self.store.recent_files(max(1, min(int(limit), 50)))
        return "\n".join(f"{p} (changed {dt.datetime.fromtimestamp(m):%Y-%m-%d})" for p, m in rows) or "No notes."

    def save_note(self, title: str, content: str) -> str:
        rel = f"{self.inbox}/{dt.date.today():%Y-%m-%d}-{slugify(title)}.md"
        target = self.root / rel
        n = 2
        while target.exists():
            rel = f"{self.inbox}/{dt.date.today():%Y-%m-%d}-{slugify(title)}-{n}.md"
            target, n = self.root / rel, n + 1
        body = f"# {title.strip()}\n\n{content.strip()}\n"
        if not self.confirm(rel, body):
            return "The user declined; the note was not saved."
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body, encoding="utf-8")
        self.store.index_one(rel, self.embedder)
        self.searcher.refresh()
        return f"Saved to {rel}."
