# Progress

## Done
- Step 1: scaffold (src/lka package, pytest, pyproject with `lka` entry point)
- Step 2: made-up sample corpus in sample_notes/ (10 md/txt notes + 2-page PDF from scripts/make_sample_pdf.py). Ollama 0.40 installed via brew; models qwen2.5:3b (1.9 GB) + nomic-embed-text (274 MB), 2.1 GB total. Start server with `ollama serve`.

- Step 3: ingest + hybrid search. `lka.loaders` (md/txt lines, PDF pages via pypdf), `lka.chunking` (blank-line/heading blocks merged to 700 chars, heading context, line refs `file:a-b`, PDFs `file:pN:a-b`), `lka.store` (SQLite: files/chunks + FTS5 external-content table with triggers, float32 vector blobs, incremental by SHA-256, drops deleted files, resets if root or embedder changes), `lka.embeddings` (Ollama nomic-embed-text with search_query/search_document prefixes; HashingEmbedder fallback for tests), `lka.search` (RRF of FTS5 bm25 ranks + cosine ranks, k=60). Sample corpus: 11 files, 29 chunks, ~1 s to embed with Ollama. Unrelated query top cosine ~0.50 vs ~0.6-0.76 for related ones.
- Step 4: agent. `lka.llm` (OllamaChat via /api/chat with tools, temperature 0, num_predict 400 - without the cap qwen2.5:3b once ran away to 21k tokens; FakeLLM for tests), `lka.tools` (search_notes, read_note with path-escape guard, list_recent, save_note -> inbox/DATE-slug.md after confirm callback, re-indexed at once), `lka.citations` (parse [path:line], [path:pN:line], ranges; check against lines actually shown), `lka.agent` (always search first; abstain if best cosine < min_cosine; tool loop max 6 steps; abstention phrase detection; one retry if no verifiable citation, else 'Not in your notes.'). Key fix: every line shown to the model starts with its own full ref, e.g. [home/lease-summary.pdf:p1:4], so the 3B model copies it; before that it cited wrong lines or wrote 'LINE'. 18 tests pass.
- Step 5: CLI `lka` (also `python -m lka`): ingest <folder> [--embedder ollama|hashing] (falls back to hashing if Ollama is down), ask "q" [--sources --yes --min-cosine --model], chat (keeps last 3 turns), status. Index at ~/.lka/index.db (LKA_HOME env). save_note confirm prompt on the terminal. 20 tests pass.
- Step 6: eval. Added 6 confuser notes (2025 running log, Tasmania trip, May planning, moving checklist, houseplants, podcast) -> 17 files. eval/questions.jsonl: 26 answerable (gold file+page+lines, expected facts) + 6 unanswerable. `python eval/run_eval.py` -> eval/results.md + results.jsonl. Retrieval recall@5 is 1.00 for all retrievers (corpus too small to separate them); recall@1 keyword 0.92, vector 0.88, hybrid 0.88, hashing 0.58. Agent (qwen2.5:3b): correct citation line 23/26, facts 26/26, false abstain 0/26, unanswerable abstained 6/6 (3 at cosine gate 0.55), median 4 s. Changes made after looking at the first run (disclosed in README): added 'not explicitly stated' style phrases to abstention detection (Q28 had hallucinated that flights were in the budget), num_predict 400 -> 256 (Q8 rambled), accepted '1 hour and 21' for Q13. First run: 23/26, 25/26, 0/26, 5/6.
- Step 7: README (privacy, Mermaid architecture, results tables, honest notes on post-hoc changes, quick start, limits).

## Next
- Ideas: bigger/realistic eval corpus, sqlite-vec ANN index, try llama3.2:3b and a 7B model, chunk-level vs line-level citation metric, watch-folder auto re-index.

## GitHub
- PUBLIC repo amelia-fb/local-knowledge-agent (created private 2026-12-20, made public 2026-12-20 on Maya's yes; topics llm, rag, ai-agents, ollama, local-first, retrieval, evaluation, python).

## Local setup
- Ollama installed via brew (not a login service). Start with `ollama serve`. Models in ~/.ollama/models (2.1 GB).

## How to resume
```bash
cd ~/Documents/portfolio/local-knowledge-agent
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest -q
```
