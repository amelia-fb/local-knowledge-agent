"""SQLite index of note chunks: FTS5 for keywords, float32 blobs for vectors.

Re-indexing is incremental: a file is re-chunked and re-embedded only when its
SHA-256 changes, and files that disappeared are dropped.
"""
from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .chunking import Chunk, chunk_lines
from .embeddings import Embedder
from .loaders import Line, file_hash, iter_note_files, load_lines

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS files (
    path TEXT PRIMARY KEY, sha256 TEXT NOT NULL, mtime REAL NOT NULL, indexed_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL REFERENCES files(path) ON DELETE CASCADE,
    start_line INTEGER NOT NULL, end_line INTEGER NOT NULL, page INTEGER,
    heading TEXT NOT NULL, text TEXT NOT NULL, line_numbers TEXT NOT NULL,
    embedding BLOB NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text, heading, path, content='chunks', content_rowid='id', tokenize='porter unicode61'
);
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text, heading, path) VALUES (new.id, new.text, new.heading, new.path);
END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text, heading, path)
    VALUES ('delete', old.id, old.text, old.heading, old.path);
END;
"""


@dataclass
class IngestReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    unchanged: int = 0
    chunks: int = 0

    def summary(self) -> str:
        return (
            f"{len(self.added)} added, {len(self.updated)} updated, {len(self.removed)} removed, "
            f"{self.unchanged} unchanged; {self.chunks} chunks written"
        )


class Store:
    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)

    def close(self):
        self.conn.close()

    # --- meta -----------------------------------------------------------
    def get_meta(self, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    def set_meta(self, key: str, value: str):
        self.conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (key, value))

    @property
    def root(self) -> Path | None:
        r = self.get_meta("root")
        return Path(r) if r else None

    # --- ingest ---------------------------------------------------------
    def ingest(self, root: Path, embedder: Embedder, max_chars: int = 700) -> IngestReport:
        root = root.resolve()
        old_root, old_model = self.get_meta("root"), self.get_meta("embedder")
        if (old_root and old_root != str(root)) or (old_model and old_model != embedder.name):
            # a different folder or embedding model: start again
            self.conn.execute("DELETE FROM files")
        self.set_meta("root", str(root))
        self.set_meta("embedder", embedder.name)

        report = IngestReport()
        known = {r["path"]: r["sha256"] for r in self.conn.execute("SELECT path, sha256 FROM files")}
        seen = set()
        for path in iter_note_files(root):
            rel = path.relative_to(root).as_posix()
            seen.add(rel)
            digest = file_hash(path)
            if known.get(rel) == digest:
                report.unchanged += 1
                continue
            (report.updated if rel in known else report.added).append(rel)
            report.chunks += self._index_file(root, rel, digest, embedder, max_chars)
        for rel in sorted(set(known) - seen):
            self.conn.execute("DELETE FROM files WHERE path = ?", (rel,))
            report.removed.append(rel)
        self.conn.commit()
        return report

    def index_one(self, rel: str, embedder: Embedder, max_chars: int = 700) -> int:
        root = self.root
        assert root is not None, "ingest a folder first"
        n = self._index_file(root, rel, file_hash(root / rel), embedder, max_chars)
        self.conn.commit()
        return n

    def _index_file(self, root: Path, rel: str, digest: str, embedder: Embedder, max_chars: int) -> int:
        path = root / rel
        chunks = chunk_lines(rel, load_lines(path), max_chars=max_chars)
        title = Path(rel).stem.replace("-", " ")
        vectors = embedder.embed_documents([f"{title}. {c.heading}\n{c.text}" for c in chunks])
        self.conn.execute("DELETE FROM files WHERE path = ?", (rel,))
        self.conn.execute(
            "INSERT INTO files(path, sha256, mtime, indexed_at) VALUES (?, ?, ?, ?)",
            (rel, digest, path.stat().st_mtime, time.time()),
        )
        self.conn.executemany(
            "INSERT INTO chunks(path, start_line, end_line, page, heading, text, line_numbers, embedding)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    c.path, c.start, c.end, c.page, c.heading, c.text,
                    ",".join(str(l.line) for l in c.lines), vectors[i].astype(np.float32).tobytes(),
                )
                for i, c in enumerate(chunks)
            ],
        )
        return len(chunks)

    # --- reads ----------------------------------------------------------
    def chunk(self, chunk_id: int) -> Chunk:
        return self._row_to_chunk(self.conn.execute("SELECT * FROM chunks WHERE id = ?", (chunk_id,)).fetchone())

    @staticmethod
    def _row_to_chunk(row) -> Chunk:
        nums = [int(n) for n in row["line_numbers"].split(",")]
        texts = row["text"].split("\n")
        lines = [Line(t, n, row["page"]) for t, n in zip(texts, nums)]
        return Chunk(row["path"], row["start_line"], row["end_line"], row["page"], row["heading"], lines)

    def all_vectors(self) -> tuple[np.ndarray, np.ndarray]:
        rows = self.conn.execute("SELECT id, embedding FROM chunks ORDER BY id").fetchall()
        if not rows:
            return np.zeros(0, dtype=np.int64), np.zeros((0, 0), dtype=np.float32)
        ids = np.array([r["id"] for r in rows], dtype=np.int64)
        mat = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
        return ids, mat

    def keyword_search(self, fts_query: str, limit: int) -> list[tuple[int, float]]:
        if not fts_query:
            return []
        rows = self.conn.execute(
            "SELECT rowid, bm25(chunks_fts, 1.0, 0.5, 0.2) AS score FROM chunks_fts"
            " WHERE chunks_fts MATCH ? ORDER BY score LIMIT ?",
            (fts_query, limit),
        ).fetchall()
        return [(r["rowid"], -r["score"]) for r in rows]  # bm25(): lower is better

    def recent_files(self, limit: int = 10) -> list[tuple[str, float]]:
        rows = self.conn.execute("SELECT path, mtime FROM files ORDER BY mtime DESC LIMIT ?", (limit,))
        return [(r["path"], r["mtime"]) for r in rows]

    def counts(self) -> tuple[int, int]:
        f = self.conn.execute("SELECT COUNT(*) FROM files").fetchone()[0]
        c = self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return f, c
