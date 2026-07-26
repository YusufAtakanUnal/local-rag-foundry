"""Ingestion CLI (mirrors scripts/ingest.js).

    python ingest.py           # add/refresh documents (idempotent per document)
    python ingest.py --reset   # wipe the store first, then ingest
"""
from __future__ import annotations

import sys

import config
from rag.chunker import document_to_chunks
from rag.embeddings import EmbeddingClient
from rag.vector_store import VectorStore

DOC_EXT = (".md", ".markdown", ".txt")


def main() -> None:
    reset = "--reset" in sys.argv

    if not config.DOCS_DIR.exists():
        print(f"docs/ folder not found at {config.DOCS_DIR}")
        sys.exit(1)

    files = sorted(p for p in config.DOCS_DIR.iterdir()
                   if p.suffix.lower() in DOC_EXT)
    if not files:
        print("No .md / .markdown / .txt documents found.")
        sys.exit(1)

    # Optionally bring up the embedding model (curriculum Weeks 2-3).
    embedding_client = None
    if config.RETRIEVAL == "embeddings":
        embedding_client = EmbeddingClient()
        print(f"Retrieval mode: embeddings — loading '{config.EMBEDDING_MODEL}'...")
        embedding_client.init()
        print(f"  {embedding_client.message}")
        if not embedding_client.ready:
            print("  Storing TF-IDF only; semantic search will fall back to TF-IDF.")

    store = VectorStore()
    if reset:
        store.clear()
        print("Store cleared.")

    total = 0
    for path in files:
        raw = path.read_text(encoding="utf-8")
        chunks = document_to_chunks(raw, path.name)
        if not chunks:
            print(f"  - {path.name}: no content, skipped")
            continue

        embeddings = None
        if embedding_client and embedding_client.ready:
            embeddings = embedding_client.embed([c.content for c in chunks])

        store.remove_document(chunks[0].doc_id)
        added = store.add_chunks(chunks, embeddings)
        total += added
        print(f"  - {path.name} -> {added} chunk(s)  [{chunks[0].title}]")

    print(f"\nIndexed {total} chunk(s) from {len(files)} document(s).")
    if config.RETRIEVAL == "embeddings":
        print(f"Embeddings stored: {store.embedding_count()} / {store.count()} chunk(s).")
    print(f"Database: {config.DB_PATH}")
    store.close()


if __name__ == "__main__":
    main()
