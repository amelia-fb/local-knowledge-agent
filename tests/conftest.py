import shutil
from pathlib import Path

import pytest

from lka.embeddings import HashingEmbedder
from lka.store import Store

SAMPLE = Path(__file__).resolve().parent.parent / "sample_notes"


@pytest.fixture
def notes(tmp_path) -> Path:
    dst = tmp_path / "notes"
    shutil.copytree(SAMPLE, dst)
    return dst


@pytest.fixture
def embedder():
    return HashingEmbedder()


@pytest.fixture
def store(tmp_path, notes, embedder) -> Store:
    s = Store(tmp_path / "index.db")
    s.ingest(notes, embedder)
    yield s
    s.close()
