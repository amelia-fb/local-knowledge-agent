# local-knowledge-agent

A personal knowledge agent that runs on your own computer. Point it at a folder
of notes (Markdown, text or PDF). It indexes them, and then answers questions
about them. Every answer cites the file and line it came from. If your notes
do not contain the answer, it says **"Not in your notes."** instead of guessing.

```
$ lka ingest ~/notes
Indexed /Users/me/notes with ollama:nomic-embed-text: 17 added, 0 updated, 0 removed, 0 unchanged; 40 chunks written.

$ lka ask "How much notice do I have to give before moving out?"
You have to give 28 days notice in writing before moving out [home/lease-summary.pdf:p2:3].

$ lka ask "What is my dentist's name?"
Not in your notes.
  (weak retrieval (best cosine 0.54))
```

## Privacy: nothing leaves the machine

- The language model (`qwen2.5:3b`) and the embedding model (`nomic-embed-text`)
  both run in [Ollama](https://ollama.com) on `localhost`.
- The index is one SQLite file (`~/.lka/index.db`). There are no cloud
  services and no API keys, and the code sends no telemetry.
- The code uses three libraries: `numpy`, `pypdf` and the Python standard
  library. The only network calls go to `127.0.0.1:11434` (Ollama).
- The agent can write only one kind of file: a new note in `inbox/`, after you
  type `y` to confirm.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest["lka ingest <folder>"]
        F[".md / .txt / .pdf"] --> L["loaders<br/>lines + page numbers"]
        L --> C["chunking<br/>heading-aware blocks, line ranges"]
        C --> H{"file SHA-256<br/>changed?"}
        H -- yes --> E["nomic-embed-text<br/>(Ollama)"]
        H -- no --> S
        E --> S[("SQLite<br/>chunks + FTS5 + vectors")]
    end

    subgraph Ask["lka ask / lka chat"]
        Q["question"] --> R["hybrid search<br/>FTS5 bm25 + cosine, RRF"]
        S --> R
        R --> G{"best cosine<br/>≥ 0.55?"}
        G -- no --> N["Not in your notes."]
        G -- yes --> A["agent loop<br/>qwen2.5:3b (Ollama)"]
        A <--> T["tools: search_notes, read_note,<br/>list_recent, save_note"]
        A --> V{"citations point to<br/>lines it was shown?"}
        V -- yes --> OUT["answer + [file:line]"]
        V -- "no (after 1 retry)" --> N
    end
```

How it works:

1. **Ingest.** Each file is split into lines (PDFs: per page). Lines are
   grouped into blocks at blank lines and headings, then merged up to about 700
   characters. Each chunk keeps its heading. Chunks go into a SQLite table with
   an FTS5 index (porter stemming) and a float32 embedding. Re-running ingest
   only re-embeds files whose SHA-256 changed, and drops deleted files.
2. **Search.** The question goes to FTS5 (bm25) and to cosine similarity over
   the embeddings. The two rankings are fused with reciprocal rank fusion
   (k = 60).
3. **Gate.** If the best cosine similarity is below 0.55, the agent abstains
   without calling the LLM.
4. **Agent loop.** The first search results go to the model as a tool result.
   Each line carries its own reference, like `[home/lease-summary.pdf:p2:3]`,
   so even a 3B model can copy it. The model may call more tools (up to 6
   steps).
5. **Check.** Citations are parsed and checked against the lines the model was
   actually shown. If no citation checks out, the model gets one retry; after
   that the agent abstains. Phrases like "your notes don't mention" also count
   as abstaining.

## Results

There are 32 questions over the made-up sample notes in `sample_notes/`:
26 have a gold file and line, and 6 are not answerable from the notes, some of
them on purpose close to real notes (for example the flight cost for a trip
that is in the notes). Reproduce with `python eval/run_eval.py`. Full
per-question output is in [eval/results.md](eval/results.md).

**Retrieval** (26 answerable questions, 17 files, 40 chunks)

| Retriever | Recall@1 | Recall@5 | MRR@10 |
|---|---|---|---|
| Keyword only (SQLite FTS5 bm25) | 0.92 | 1.00 | 0.95 |
| Vector only (nomic-embed-text) | 0.88 | 1.00 | 0.94 |
| Hybrid RRF (FTS5 + nomic-embed-text) | 0.88 | 1.00 | 0.94 |
| Hybrid RRF (FTS5 + offline hashing embedder) | 0.58 | 1.00 | 0.76 |

**Agent end to end** (qwen2.5:3b, temperature 0, MacBook with Apple silicon and 24 GB RAM)

| Metric | Result |
|---|---|
| Answerable: cites the exact gold line | 23/26 (88%) |
| Answerable: answer states the expected facts | 26/26 (100%) |
| Answerable: wrongly said "not in your notes" | 0/26 (0%) |
| Unanswerable: correctly said "not in your notes" | 6/6 (100%) |
| ...of which stopped at the similarity gate | 3/6 |
| Median time per question | 4.0 s |

What the numbers mean:

- The corpus is small, so recall@5 is 1.00 for every retriever and does not
  separate them. Recall@1 does, a bit. Keyword search is as good as hybrid
  here because the questions reuse words from the notes. Hybrid is the default
  because real questions often don't.
- All 3 citation misses point to the right passage but an adjacent line (for
  example line 15 instead of 16).
- The first run scored 23/26, 25/26, 0/26 and 5/6. After reading its errors I
  made three changes, so the second run is not a clean held-out result:
  1. Phrases like "not explicitly stated" now count as abstaining. In Q28 the
     model had said this and then claimed the flights were in the budget, which
     is false.
  2. The answer length cap went from 400 to 256 tokens, because one answer
     rambled.
  3. The expected facts for Q13 now accept "1 hour and 21 minutes" as well as
     "1:21".
- The 0.55 threshold was picked by looking at the same questions. On these
  questions, answerable ones score between 0.62 and 0.80, and unanswerable
  ones between 0.52 and 0.73, so the two ranges overlap. The LLM's own "not in
  your notes" handles the overlap.

## Quick start

```bash
brew install ollama            # or see ollama.com
ollama serve &                 # local server on 127.0.0.1:11434
ollama pull qwen2.5:3b         # 1.9 GB
ollama pull nomic-embed-text   # 274 MB

git clone <this repo> && cd local-knowledge-agent
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .

lka ingest sample_notes        # or your own folder
lka ask "Who owns the Airflow migration?" --sources
lka chat                       # multi-turn; empty line to quit
lka status
```

Options: `--model` picks any Ollama chat model with tool calling (for example
`llama3.2:3b`); `--min-cosine` changes the abstain threshold; `--yes` saves
notes without asking. If Ollama is not running, `ingest` falls back to an
offline hashing embedder, which is weaker but needs nothing installed.

## Tests

```bash
pytest -q
```

The tests use a scripted `FakeLLM` and the hashing embedder, so they run in
under a second without Ollama. They cover chunking and line references, PDF
pages, incremental re-indexing (changed, deleted and new files), the FTS5
triggers, hybrid search, citation parsing, rejecting made-up citations, the
retry, the abstention gate, the tool loop, path-escape protection in
`read_note`, and the `save_note` confirmation.

## Project layout

```
src/lka/
  loaders.py     read .md/.txt/.pdf into numbered lines
  chunking.py    heading-aware chunks with [file:line] refs
  store.py       SQLite + FTS5 + vectors, incremental ingest
  embeddings.py  Ollama embedder, offline hashing embedder
  search.py      hybrid search (RRF)
  llm.py         Ollama chat client with tool calling, FakeLLM
  tools.py       search_notes, read_note, list_recent, save_note
  citations.py   parse and verify citations
  agent.py       the agent loop
  cli.py         lka ingest / ask / chat / status
eval/            questions, runner, results
sample_notes/    made-up notes for demos and tests (no real personal data)
scripts/         makes the sample PDF
```

## Limits

- **A small evaluation set.** 32 questions over 17 short notes that I wrote
  myself. It shows the pipeline works. It does not measure how the agent does
  on a real, messy notes folder of thousands of files.
- **Line-level citations, chunk-level evidence.** The model sees whole chunks,
  and it sometimes cites a neighbouring line.
- **A 3B model.** It sometimes adds unrequested facts from other passages,
  usually with a citation. Larger models via `--model` should do better but
  are slower.
- **Brute-force vector search.** All vectors are loaded into memory with
  numpy. That is fine up to tens of thousands of chunks; after that it would
  need an ANN index such as sqlite-vec.
- **PDF text only.** Scanned PDFs need OCR first. Line numbers in a PDF come
  from pypdf's text extraction, so they may not match the printed layout.
- **One notes folder per index.** Use `--db` for separate folders.
