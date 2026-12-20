from pathlib import Path

from lka.chunking import chunk_lines, format_ref
from lka.loaders import Line, load_lines
from lka.search import HybridSearcher, fts_query


def test_chunks_keep_headings_and_line_numbers():
    lines = [Line(t, i) for i, t in enumerate(
        ["# Trip", "", "Dates: May.", "", "## Money", "- Budget 100.", "- Card at airport."], start=1)]
    chunks = chunk_lines("trip.md", lines)
    assert [(c.start, c.end, c.heading) for c in chunks] == [(3, 3, "Trip"), (6, 7, "Trip > Money")]
    assert chunks[1].ref == "trip.md:6-7"
    assert chunks[1].numbered().splitlines()[0] == "[trip.md:6] - Budget 100."


def test_pdf_lines_carry_page_numbers(notes):
    lines = load_lines(notes / "home" / "lease-summary.pdf")
    assert {l.page for l in lines} == {1, 2}
    chunks = chunk_lines("lease.pdf", lines)
    assert chunks[-1].ref.startswith("lease.pdf:p2:")
    assert format_ref("a.pdf", 3, 3, 2) == "a.pdf:p2:3"


def test_reingest_is_incremental(store, notes, embedder):
    files, chunks = store.counts()
    assert files == 17 and chunks > 20
    again = store.ingest(notes, embedder)
    assert again.unchanged == 17 and not again.added and again.chunks == 0

    (notes / "home" / "recipes.md").write_text("# Recipes\n\nOnly toast now.\n")
    (notes / "work" / "project-ideas.txt").unlink()
    (notes / "new.txt").write_text("A brand new note about kayaks.\n")
    rep = store.ingest(notes, embedder)
    assert rep.updated == ["home/recipes.md"]
    assert rep.removed == ["work/project-ideas.txt"]
    assert rep.added == ["new.txt"]
    paths = {r[0] for r in store.conn.execute("SELECT DISTINCT path FROM chunks")}
    assert "work/project-ideas.txt" not in paths
    # FTS index follows the chunks table
    assert store.keyword_search('"kayaks"', 5)
    assert not store.keyword_search('"lentils"', 5)


def test_hidden_folders_are_skipped(tmp_path, embedder):
    from lka.store import Store

    (tmp_path / "n" / ".lka").mkdir(parents=True)
    (tmp_path / "n" / ".lka" / "x.md").write_text("secret")
    (tmp_path / "n" / "a.md").write_text("hello")
    s = Store(tmp_path / "i.db")
    assert s.ingest(tmp_path / "n", embedder).added == ["a.md"]


def test_fts_query_drops_stopwords():
    assert fts_query("What is the bond for the flat?") == '"bond" OR "flat"'


def test_hybrid_search_finds_the_right_note(store, embedder):
    hits = HybridSearcher(store, embedder).search("half marathon goal time", k=3)
    assert hits[0].chunk.path == "journal/2026-08-20-running-log.md"
    hits = HybridSearcher(store, embedder).search("weekly rent bond", k=3)
    assert any(h.chunk.path == "home/lease-summary.pdf" for h in hits)
