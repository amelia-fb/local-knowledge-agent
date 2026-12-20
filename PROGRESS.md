# Progress

## Done
- Step 1: scaffold (src/lka package, pytest, pyproject with `lka` entry point)

## Next
- Ollama install + models, sample notes corpus, ingest (SQLite FTS5 + embeddings), hybrid search, agent loop, CLI, eval, README

## How to resume
```bash
cd ~/Documents/portfolio/local-knowledge-agent
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest -q
```
