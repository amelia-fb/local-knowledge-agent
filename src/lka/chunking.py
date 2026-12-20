"""Split a note into chunks that remember their file, lines and page.

Blocks are separated by blank lines and Markdown headings. Consecutive blocks
under the same heading are merged until a chunk reaches ``max_chars``. Each
chunk keeps the nearest heading so it still makes sense on its own.
"""
from __future__ import annotations

from dataclasses import dataclass

from .loaders import Line


@dataclass
class Chunk:
    path: str  # relative to the notes root
    start: int
    end: int
    page: int | None
    heading: str
    lines: list[Line]

    @property
    def text(self) -> str:
        return "\n".join(l.text for l in self.lines)

    @property
    def ref(self) -> str:
        return format_ref(self.path, self.start, self.end, self.page)

    def numbered(self) -> str:
        """The chunk text with a line marker on each line, for the LLM to cite."""
        prefix = f"p{self.page} " if self.page else ""
        return "\n".join(f"[{prefix}L{l.line}] {l.text}" for l in self.lines if l.text.strip())


def format_ref(path: str, start: int, end: int | None = None, page: int | None = None) -> str:
    loc = f"{start}" if end is None or end == start else f"{start}-{end}"
    if page:
        loc = f"p{page}:{loc}"
    return f"{path}:{loc}"


def _is_heading(text: str) -> bool:
    return text.lstrip().startswith("#")


def chunk_lines(path: str, lines: list[Line], max_chars: int = 700) -> list[Chunk]:
    # 1. group into blocks: runs of non-blank lines, headings stand alone
    blocks: list[list[Line]] = []
    current: list[Line] = []
    for ln in lines:
        new_page = current and ln.page != current[-1].page
        if not ln.text.strip() or _is_heading(ln.text) or new_page:
            if current:
                blocks.append(current)
            current = []
            if _is_heading(ln.text):
                blocks.append([ln])
            elif ln.text.strip():
                current = [ln]
            continue
        current.append(ln)
    if current:
        blocks.append(current)

    # 2. merge blocks under the same heading (and page) up to max_chars
    title = ""
    heading = ""
    chunks: list[Chunk] = []
    buf: list[Line] = []

    def flush():
        nonlocal buf
        if buf:
            label = " > ".join(h for h in (title, heading) if h)
            chunks.append(Chunk(path, buf[0].line, buf[-1].line, buf[0].page, label, buf))
        buf = []

    for block in blocks:
        first = block[0]
        if len(block) == 1 and _is_heading(first.text):
            flush()
            level = len(first.text) - len(first.text.lstrip("#"))
            name = first.text.strip("# ").strip()
            if level <= 1:
                title, heading = name, ""
            else:
                heading = name
            continue
        size = sum(len(l.text) + 1 for l in buf)
        if buf and (block[0].page != buf[-1].page or size + sum(len(l.text) + 1 for l in block) > max_chars):
            flush()
        buf.extend(block)
    flush()
    return chunks
