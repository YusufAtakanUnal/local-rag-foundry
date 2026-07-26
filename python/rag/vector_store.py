"""SQLite-backed vector store with TF-IDF retrieval (mirrors src/vectorStore.js).

Persistence: each chunk stored once with its raw term-frequency map (JSON).
Retrieval: an in-memory cache builds an inverted index and per-chunk TF-IDF
vectors so a query only scores candidates that share a term.
"""
from __future__ import annotations

import json
import sqlite3
from typing import Dict, List, Optional

import config
from rag.chunker import Chunk
from rag.tfidf import (
    compute_idf,
    cosine_dense,
    cosine_similarity,
    term_frequency,
    tfidf_vector,
)
from collections import Counter


class VectorStore:
    def __init__(self, db_path: Optional[str] = None):
        path = str(db_path) if db_path is not None else str(config.DB_PATH)
        if path != ":memory:":
            config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self._migrate()
        self._cache = None  # rebuilt lazily after every write

    def _migrate(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id      TEXT NOT NULL,
                title       TEXT NOT NULL,
                category    TEXT NOT NULL DEFAULT 'General',
                chunk_index INTEGER NOT NULL,
                content     TEXT NOT NULL,
                tf          TEXT NOT NULL,
                embedding   TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
            """
        )
        # Add the embedding column to databases created before it existed.
        cols = [r["name"] for r in self.conn.execute("PRAGMA table_info(chunks)").fetchall()]
        if "embedding" not in cols:
            self.conn.execute("ALTER TABLE chunks ADD COLUMN embedding TEXT")
        self.conn.commit()

    def clear(self) -> None:
        self.conn.execute("DELETE FROM chunks")
        self.conn.commit()
        self._cache = None

    def remove_document(self, doc_id: str) -> None:
        self.conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
        self.conn.commit()
        self._cache = None

    def add_chunks(self, chunks: List[Chunk], embeddings: Optional[List[List[float]]] = None) -> int:
        rows = []
        for i, c in enumerate(chunks):
            tf = term_frequency(c.content)
            vec = embeddings[i] if embeddings and i < len(embeddings) and embeddings[i] else None
            rows.append((c.doc_id, c.title, c.category, c.chunk_index,
                         c.content, json.dumps(tf),
                         json.dumps(vec) if vec else None))
        self.conn.executemany(
            "INSERT INTO chunks (doc_id, title, category, chunk_index, content, tf, embedding)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        self.conn.commit()
        self._cache = None
        return len(chunks)

    def count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()["n"]

    def embedding_count(self) -> int:
        return self.conn.execute(
            "SELECT COUNT(*) AS n FROM chunks WHERE embedding IS NOT NULL"
        ).fetchone()["n"]

    def list_documents(self) -> List[dict]:
        rows = self.conn.execute(
            "SELECT doc_id, title, category, COUNT(*) AS chunks "
            "FROM chunks GROUP BY doc_id ORDER BY title"
        ).fetchall()
        return [dict(r) for r in rows]

    def _ensure_cache(self):
        if self._cache is not None:
            return self._cache
        rows = self.conn.execute(
            "SELECT id, doc_id, title, category, chunk_index, content, tf, embedding FROM chunks"
        ).fetchall()

        tf_maps = [Counter(json.loads(r["tf"])) for r in rows]
        idf = compute_idf(tf_maps)

        inverted: Dict[str, set] = {}
        records = []
        for i, r in enumerate(rows):
            tf = tf_maps[i]
            for term in tf:
                inverted.setdefault(term, set()).add(i)
            records.append({
                "doc_id": r["doc_id"],
                "title": r["title"],
                "category": r["category"],
                "chunk_index": r["chunk_index"],
                "content": r["content"],
                "vector": tfidf_vector(tf, idf),
                "embedding": json.loads(r["embedding"]) if r["embedding"] else None,
            })
        self._cache = {"records": records, "inverted": inverted, "idf": idf}
        return self._cache

    def search(self, query: str, top_k: int = config.TOP_K) -> List[dict]:
        cache = self._ensure_cache()
        records = cache["records"]
        if not records:
            return []

        query_tf = term_frequency(query)
        if not query_tf:
            return []
        query_vec = tfidf_vector(query_tf, cache["idf"])

        candidates = set()
        for term in query_tf:
            candidates.update(cache["inverted"].get(term, ()))

        scored = []
        for i in candidates:
            rec = records[i]
            score = cosine_similarity(query_vec, rec["vector"])
            if score > 0:
                scored.append({**rec, "score": score})

        scored.sort(key=lambda r: r["score"], reverse=True)
        return [self._clean(r) for r in scored[:top_k]]

    def search_by_vector(self, query_vector: List[float], top_k: int = config.TOP_K) -> List[dict]:
        """Semantic retrieval by embedding vector (curriculum Weeks 2-3).

        Brute-force cosine over every chunk that has a stored embedding.
        """
        cache = self._ensure_cache()
        records = cache["records"]
        if not query_vector or not records:
            return []

        scored = []
        for rec in records:
            emb = rec.get("embedding")
            if not emb:
                continue
            score = cosine_dense(query_vector, emb)
            if score > 0:
                scored.append({**rec, "score": score})

        scored.sort(key=lambda r: r["score"], reverse=True)
        return [self._clean(r) for r in scored[:top_k]]

    @staticmethod
    def _clean(rec: dict) -> dict:
        rec = dict(rec)
        rec.pop("vector", None)
        rec.pop("embedding", None)
        return rec

    def close(self) -> None:
        self.conn.close()
