"""Read notes from disk as numbered lines, keeping where each line came from."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

SUPPORTED = {".md", ".markdown", ".txt", ".pdf"}


@dataclass(frozen=True)
class Line:
    text: str
    line: int  # 1-based line number within the file (or within the page for PDFs)
    page: int | None = None  # 1-based page number for PDFs


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


def iter_note_files(root: Path):
    """Yield supported files under root, skipping hidden files and folders."""
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if any(part.startswith(".") for part in rel.parts):
            continue
        if path.is_file() and path.suffix.lower() in SUPPORTED:
            yield path


def load_lines(path: Path) -> list[Line]:
    if path.suffix.lower() == ".pdf":
        return _load_pdf(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    return [Line(t, i) for i, t in enumerate(text.splitlines(), start=1)]


def _load_pdf(path: Path) -> list[Line]:
    from pypdf import PdfReader

    out: list[Line] = []
    for page_no, page in enumerate(PdfReader(str(path)).pages, start=1):
        text = page.extract_text() or ""
        for i, t in enumerate(text.splitlines(), start=1):
            out.append(Line(t, i, page_no))
    return out
