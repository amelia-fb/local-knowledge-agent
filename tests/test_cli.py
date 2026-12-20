from lka import cli
from lka.llm import FakeLLM, LLMReply


def test_ingest_and_status_offline(tmp_path, notes, capsys):
    db = tmp_path / "i.db"
    cli.main(["--db", str(db), "ingest", str(notes), "--embedder", "hashing"])
    out = capsys.readouterr().out
    assert "17 added" in out
    cli.main(["--db", str(db), "status"])
    assert "files: 17" in capsys.readouterr().out


def test_ask_uses_the_agent(tmp_path, notes, capsys, monkeypatch):
    db = tmp_path / "i.db"
    cli.main(["--db", str(db), "ingest", str(notes), "--embedder", "hashing"])
    capsys.readouterr()
    fake = FakeLLM([LLMReply("Jonas owns it [work/2026-06-10-standup-notes.md:7].")])
    monkeypatch.setattr(cli, "OllamaChat", lambda model: fake)
    cli.main(["--db", str(db), "ask", "Who owns the Airflow migration?", "--sources", "--min-cosine", "0"])
    out = capsys.readouterr().out
    assert "Jonas owns it" in out and "Retrieved:" in out
