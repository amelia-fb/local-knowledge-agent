# Progress

## Done
- Step 1: scaffold (src/lka package, pytest, pyproject with `lka` entry point)
- Step 2: made-up sample corpus in sample_notes/ (10 md/txt notes + 2-page PDF from scripts/make_sample_pdf.py). Ollama 0.40 installed via brew; models qwen2.5:3b (1.9 GB) + nomic-embed-text (274 MB), 2.1 GB total. Start server with `ollama serve`.

## Next
- Ollama install + models, sample notes corpus, ingest (SQLite FTS5 + embeddings), hybrid search, agent loop, CLI, eval, README

## How to resume
```bash
cd ~/Documents/portfolio/local-knowledge-agent
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest -q
```
