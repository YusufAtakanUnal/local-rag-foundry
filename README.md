# Local RAG Support Agent (Foundry Local)

A fully **offline**, mobile-responsive AI support agent built with
**Retrieval-Augmented Generation (RAG)**. It answers questions grounded in your
own documents using a locally-served language model — no cloud, no API keys, no
outbound network calls after the initial model download.

Stack:

| Layer      | Technology                          | Why                                            |
|------------|-------------------------------------|------------------------------------------------|
| AI model   | Foundry Local + Phi-3.5 Mini        | On-device inference via the OpenAI-compatible SDK |
| Back end   | Node.js + Express                   | Lightweight HTTP server + SSE streaming        |
| Vector store | SQLite (`better-sqlite3`)         | Zero infrastructure, single file on disk       |
| Retrieval  | TF-IDF + cosine similarity          | No embedding model, fully offline, transparent |
| Front end  | Single HTML file, inline CSS        | No build step, field-ready, responsive         |

> Learning scenario sample — **not** production medical or safety advice.

> **Two implementations, one knowledge base.** This is the Node.js/browser
> version. A parallel **Python CLI** version (curriculum Option A) lives in
> [`python/`](python/) and answers from the same 20 documents in `docs/`.

> **Note on the model SDK:** the real `foundry-local-sdk` exposes an
> OpenAI-compatible endpoint rather than a `createChatClient()` helper, so this
> project talks to it through the `openai` package (hence 4 dependencies, not 3).

---

## Prerequisites

1. **Node.js 20+** — <https://nodejs.org/>
2. **Foundry Local** (Microsoft's on-device AI runtime), required only for
   answer *generation*. Retrieval works without it.
   ```powershell
   winget install Microsoft.FoundryLocal
   ```
   The model (~2 GB) downloads automatically on first run.

## Quick start

```powershell
npm install        # install the 4 dependencies
npm run ingest     # chunk + index the docs/ folder into SQLite
npm start          # serve the app
```

Open <http://127.0.0.1:3000>. The status pill shows the model loading; once it
reads **“Offline Ready”** you can chat.

> **No Foundry Local yet?** The server still runs. Retrieval returns the most
> relevant source passages and the status pill explains how to enable
> generation. Everything except the final LLM answer works offline immediately.

## How it works

```
Question ─▶ TF-IDF vector ─▶ inverted-index candidate lookup ─▶ cosine ranking
        ─▶ top-K chunks ─▶ prompt (system + context + history) ─▶ Foundry Local
        ─▶ streamed answer + source citations (SSE) ─▶ browser
```

1. **Ingest** — `npm run ingest` reads every `.md` in `docs/`, parses optional
   YAML front-matter, splits into ~200-word overlapping chunks, and stores each
   chunk with its term-frequency map in SQLite.
2. **Retrieve** — a query is tokenised, an inverted index finds candidate chunks
   sharing a term, and cosine similarity over TF-IDF vectors ranks them
   (sub-millisecond for small collections).
3. **Augment + Generate** — the top-K chunks are injected into a safety-first
   system prompt and sent to the local model; tokens stream back over SSE.

## Project layout

```
├─ src/
│  ├─ config.js        # tunable settings (chunkSize, topK, model…)
│  ├─ tfidf.js         # tokenize / termFrequency / idf / cosine
│  ├─ chunker.js       # front-matter parsing + overlapping chunking
│  ├─ vectorStore.js   # SQLite store + inverted index + search()
│  ├─ prompts.js       # system prompt + message assembly
│  ├─ foundryClient.js # Foundry Local init + streamed chat (graceful fallback)
│  ├─ chatEngine.js    # retrieve → augment → generate orchestration
│  └─ server.js        # Express: static UI + SSE status/chat + upload
├─ scripts/ingest.js   # ingestion CLI
├─ public/index.html   # single-file responsive UI
├─ docs/               # your knowledge base (.md with optional front-matter)
└─ test/               # node:test unit tests
```

## Runtime document upload

Click the **⌸** button in the header to add `.md` / `.txt` files without
restarting. They are chunked, vectorised and indexed immediately, and re-adding
a document with the same id replaces its previous chunks.

## Adapting it to your domain

1. **Replace the documents** in `docs/` with your own markdown (optional
   front-matter: `title`, `category`, `id`).
2. **Edit the system prompt** in [`src/prompts.js`](src/prompts.js).
3. **Tune retrieval** in [`src/config.js`](src/config.js): `chunkSize`,
   `chunkOverlap`, `topK`.
4. **Swap the model** — set `FOUNDRY_MODEL` or edit `config.model` to any alias
   in the Foundry Local catalog.

## Tests

```powershell
npm test        # node:test — chunker, tf-idf, vector store
```

## Retrieval modes: TF-IDF or embeddings

Two interchangeable retrieval strategies are built in:

| Mode | How it works | Needs a model? |
|------|--------------|----------------|
| `tfidf` (default) | Keyword TF-IDF + cosine over an inverted index | No — fully offline, zero downloads |
| `embeddings` | Neural semantic search using a Foundry Local embedding model (`qwen3-embedding-0.6b`), vectors stored in SQLite | Yes, for generating vectors |

`tfidf` follows the blog's approach; `embeddings` covers the curriculum's
semantic-vector-search learning goal. **Embeddings mode gracefully falls back to
TF-IDF** whenever the embedding model or stored vectors are unavailable, so the
app always works.

```powershell
# Enable semantic retrieval (re-ingest so vectors are computed and stored):
$env:RETRIEVAL = "embeddings"
npm run ingest
npm start
```

## Configuration via env vars

| Variable          | Default              | Meaning                                   |
|-------------------|----------------------|-------------------------------------------|
| `PORT`            | `3000`               | HTTP port                                 |
| `HOST`            | `127.0.0.1`          | Bind address                              |
| `FOUNDRY_MODEL`   | `phi-3.5-mini`       | Foundry Local chat model alias            |
| `RETRIEVAL`       | `tfidf`              | Retrieval strategy: `tfidf` or `embeddings` |
| `EMBEDDING_MODEL` | `qwen3-embedding-0.6b` | Foundry Local embedding model alias     |
| `FOUNDRY_ENDPOINT`| _(unset)_            | Connect directly to a running daemon (see below) |

## Connecting to an already-running Foundry Local daemon

Normally the SDK starts the Foundry Local service for you. If your installed
Foundry Local version and the npm SDK disagree on service management (you see
"Failed to start the service"), start the daemon yourself and point the app at
its OpenAI-compatible endpoint:

```powershell
foundry model load phi-3.5-mini      # loads the model into memory
foundry server status                # shows the Web URL, e.g. http://127.0.0.1:63956

$env:FOUNDRY_ENDPOINT = "http://127.0.0.1:63956"
$env:FOUNDRY_MODEL    = "phi-3.5-mini"   # or any loaded model, e.g. qwen2.5-0.5b
npm start
```

The status pill then reads **"Offline Ready"** and answers stream token by token.
Reasoning models that emit `<think>…</think>` blocks are handled automatically —
only the final answer reaches the UI.

**Tip — model size vs. speed:** on a memory-constrained machine a small model
like `qwen2.5-0.5b` responds in a few seconds, whereas `phi-3.5-mini` gives
higher-quality answers but is slower to first token. Free up RAM (close heavy
apps) for the best experience.

## License

MIT — a scenario sample for learning and experimentation.
