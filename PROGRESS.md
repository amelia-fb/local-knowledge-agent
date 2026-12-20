# Progress

## Done
- Step 1: scaffold (src/lka package, pytest, pyproject with `lka` entry point)
- Step 2: made-up sample corpus in sample_notes/ (10 md/txt notes + 2-page PDF from scripts/make_sample_pdf.py). Ollama 0.40 installed via brew; models qwen2.5:3b (1.9 GB) + nomic-embed-text (274 MB), 2.1 GB total. Start server with `ollama serve`.

- Step 3: ingest + hybrid search. `lka.loaders` (md/txt lines, PDF pages via pypdf), `lka.chunking` (blank-line/heading blocks merged to 700 chars, heading context, line refs `file:a-b`, PDFs `file:pN:a-b`), `lka.store` (SQLite: files/chunks + FTS5 external-content table with triggers, float32 vector blobs, incremental by SHA-256, drops deleted files, resets if root or embedder changes), `lka.embeddings` (Ollama nomic-embed-text with search_query/search_document prefixes; HashingEmbedder fallback for tests), `lka.search` (RRF of FTS5 bm25 ranks + cosine ranks, k=60). Sample corpus: 11 files, 29 chunks, ~1 s to embed with Ollama. Unrelated query top cosine ~0.50 vs ~0.6-0.76 for related ones.

## Next
- Agent loop (tools: search_notes, read_note, list_recent, save_note) with citations + abstention; CLI; eval; README

## How to resume
```bash
cd ~/Documents/portfolio/local-knowledge-agent
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest -q
```
