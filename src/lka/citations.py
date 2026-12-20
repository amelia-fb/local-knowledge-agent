"""Parse ``[path:line]`` citations and check them against what the agent saw."""
from __future__ import annotations

import re
from dataclasses import dataclass

_BRACKET = re.compile(r"\[([^\[\]]+)\]")
_REF = re.compile(
    r"^\s*(?P<path>[^\s:][^:]*?\.(?:md|markdown|txt|pdf))"
    r":(?:p(?P<page>\d+):)?L?(?P<start>\d+)(?:\s*-\s*L?(?P<end>\d+))?\s*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Citation:
    path: str
    start: int
    end: int
    page: int | None = None

    def __str__(self) -> str:
        loc = str(self.start) if self.start == self.end else f"{self.start}-{self.end}"
        return f"{self.path}:{'p%d:' % self.page if self.page else ''}{loc}"


def parse_citations(text: str) -> list[Citation]:
    out = []
    for m in _BRACKET.finditer(text):
        for part in re.split(r"[;,]", m.group(1)):
            r = _REF.match(part)
            if r:
                start = int(r["start"])
                end = int(r["end"]) if r["end"] else start
                page = int(r["page"]) if r["page"] else None
                out.append(Citation(r["path"].strip(), min(start, end), max(start, end), page))
    return list(dict.fromkeys(out))


class SeenLines:
    """Lines the agent has been shown, keyed by (path, page)."""

    def __init__(self):
        self._seen: dict[tuple[str, int | None], set[int]] = {}

    def add(self, path: str, page: int | None, lines):
        self._seen.setdefault((path, page), set()).update(lines)

    def supports(self, c: Citation) -> bool:
        lines = self._seen.get((c.path, c.page))
        return bool(lines) and any(n in lines for n in range(c.start, c.end + 1))

    def __bool__(self):
        return bool(self._seen)
