"""Central configuration for the Python local RAG assistant.

Mirrors the JavaScript version's src/config.js. The document set is shared with
the JS project (../docs) so both implementations answer from the same corpus.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
# Reuse the shared 20-document knowledge base from the JS project.
DOCS_DIR = Path(os.getenv("DOCS_DIR", ROOT_DIR.parent / "docs"))
DATA_DIR = ROOT_DIR / "data"
DB_PATH = DATA_DIR / "knowledge.db"

# --- Retrieval (RAG) ---
CHUNK_SIZE = 200      # approx. words per chunk
CHUNK_OVERLAP = 25    # overlapping words between chunks
TOP_K = 3             # chunks retrieved per query

# Retrieval strategy:
#   "tfidf"      — keyword TF-IDF + cosine (default, zero-dependency, offline)
#   "embeddings" — neural semantic search via a Foundry Local embedding model
# "embeddings" gracefully falls back to TF-IDF when the model or stored vectors
# are unavailable, so retrieval always works.
RETRIEVAL = os.getenv("RETRIEVAL", "tfidf").lower()
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "qwen3-embedding-0.6b")

# --- Foundry Local (on-device LLM) ---
MODEL_ALIAS = os.getenv("FOUNDRY_MODEL", "phi-3.5-mini")
TEMPERATURE = 0.2
MAX_TOKENS = 800
