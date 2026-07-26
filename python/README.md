# Local RAG Assistant — Python (CLI)

A Python implementation of the same offline RAG assistant, following the
curriculum's **Option A (command-line interface)**. It shares the exact same
20-document knowledge base as the JavaScript project (`../docs`).

Same pipeline, different language:

| Component | Implementation |
|-----------|----------------|
| Retrieval | Pure-Python TF-IDF + cosine similarity (`rag/tfidf.py`) |
| Vector store | `sqlite3` (Python standard library) — no dependencies |
| Chunking | Front-matter parsing + overlapping chunks (`rag/chunker.py`) |
| LLM | Foundry Local via `foundry-local-sdk` + `openai` |
| Interface | Terminal REPL (`app.py`) |

> **Retrieval and ingestion need no third-party packages at all** — only the
> Python standard library. The two packages in `requirements.txt` are needed
> only for on-device answer *generation*.

## Quick start

```powershell
cd python
python ingest.py               # index ../docs into SQLite (23 chunks)
python app.py                  # interactive REPL
# or single-shot:
python app.py "How do I detect a gas leak?"
```

Enable answer generation (optional):

```powershell
winget install Microsoft.FoundryLocal   # if not already installed
pip install -r requirements.txt
python app.py
```

Without Foundry Local the assistant still retrieves and prints the most relevant
source passage, so the pipeline is demonstrable offline with zero installs.

## Layout

```
python/
├─ config.py            # settings (chunk size, top_k, model alias)
├─ rag/
│  ├─ tfidf.py          # tokenize / term_frequency / idf / cosine
│  ├─ chunker.py        # front-matter + overlapping chunking
│  ├─ vector_store.py   # sqlite3 store + inverted index + search()
│  ├─ prompts.py        # system prompt + message assembly
│  ├─ foundry_client.py # Foundry Local init + streamed chat (graceful fallback)
│  └─ chat_engine.py    # retrieve → augment → generate
├─ ingest.py            # ingestion CLI
├─ app.py               # terminal REPL / single-shot
└─ tests/               # unittest (tfidf, chunker, vector store, chat engine)
```

## Tests

```powershell
cd python
python -m unittest discover -s tests
```

## Retrieval modes: TF-IDF or embeddings

| Mode | How it works | Needs a model? |
|------|--------------|----------------|
| `tfidf` (default) | Keyword TF-IDF + cosine | No |
| `embeddings` | Neural semantic search via a Foundry Local embedding model (`qwen3-embedding-0.6b`) | Yes, for vectors |

```powershell
$env:RETRIEVAL = "embeddings"   # re-ingest so vectors are computed
python ingest.py
python app.py
```

Embeddings mode falls back to TF-IDF automatically when the model or stored
vectors are unavailable, so the assistant always works.

## How it maps to the curriculum

- **Week 2** — embeddings & vector search: transparent TF-IDF vectors you can
  print and inspect (`rag/tfidf.py`), plus a real neural-embedding mode via a
  Foundry Local embedding model (`rag/embeddings.py`, `RETRIEVAL=embeddings`).
- **Week 3** — `ingest.py` chunks documents and stores vectors in SQLite;
  `VectorStore.search()` is the retrieval function.
- **Week 4** — `rag/chat_engine.py` augments the prompt and calls the on-device
  model; `app.py` is the CLI from Option A.
- **Week 5** — `tests/` gives a starting point for functional testing.
