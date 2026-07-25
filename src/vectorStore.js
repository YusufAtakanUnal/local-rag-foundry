// SQLite-backed vector store with TF-IDF retrieval.
//
// Persistence: each chunk is stored once with its raw term-frequency map.
// Retrieval: an in-memory cache builds an inverted index and per-chunk TF-IDF
// vectors so a query only scores candidate chunks that share a term, giving
// sub-millisecond search for small-to-medium collections.

import fs from "node:fs";
import path from "node:path";
import Database from "better-sqlite3";

import { config } from "./config.js";
import { termFrequency, computeIdf, tfidfVector, cosineSimilarity } from "./tfidf.js";

export class VectorStore {
  /** @param {string} [dbPath] */
  constructor(dbPath = config.dbPath) {
    fs.mkdirSync(path.dirname(dbPath), { recursive: true });
    this.db = new Database(dbPath);
    this.db.pragma("journal_mode = WAL");
    this._migrate();

    this._insertStmt = this.db.prepare(
      `INSERT INTO chunks (doc_id, title, category, chunk_index, content, tf)
       VALUES (@docId, @title, @category, @chunkIndex, @content, @tf)`
    );

    // Lazily-built retrieval cache (invalidated on every write).
    this._cache = null;
  }

  _migrate() {
    this.db.exec(`
      CREATE TABLE IF NOT EXISTS chunks (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        doc_id      TEXT NOT NULL,
        title       TEXT NOT NULL,
        category    TEXT NOT NULL DEFAULT 'General',
        chunk_index INTEGER NOT NULL,
        content     TEXT NOT NULL,
        tf          TEXT NOT NULL
      );
      CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
    `);
  }

  /** Remove every chunk (used by `npm run reset`). */
  clear() {
    this.db.exec("DELETE FROM chunks;");
    this._cache = null;
  }

  /** Remove all chunks belonging to one document, so re-ingest is idempotent. */
  removeDocument(docId) {
    this.db.prepare("DELETE FROM chunks WHERE doc_id = ?").run(docId);
    this._cache = null;
  }

  /**
   * Insert an array of chunk records (from chunker.documentToChunks).
   * @param {Array<{docId,title,category,chunkIndex,content}>} chunks
   * @returns {number} count inserted
   */
  addChunks(chunks) {
    const insertMany = this.db.transaction((rows) => {
      for (const row of rows) {
        const tf = termFrequency(row.content);
        this._insertStmt.run({
          docId: row.docId,
          title: row.title,
          category: row.category,
          chunkIndex: row.chunkIndex,
          content: row.content,
          tf: JSON.stringify(Object.fromEntries(tf)),
        });
      }
    });
    insertMany(chunks);
    this._cache = null;
    return chunks.length;
  }

  /** @returns {number} total chunk count */
  count() {
    return this.db.prepare("SELECT COUNT(*) AS n FROM chunks").get().n;
  }

  /** @returns {Array<{docId,title,category,chunks}>} per-document summary */
  listDocuments() {
    const rows = this.db
      .prepare(
        `SELECT doc_id AS docId, title, category, COUNT(*) AS chunks
         FROM chunks GROUP BY doc_id ORDER BY title`
      )
      .all();
    return rows;
  }

  /** Build (or rebuild) the in-memory retrieval cache. */
  _ensureCache() {
    if (this._cache) return this._cache;

    const rows = this.db
      .prepare("SELECT id, doc_id, title, category, chunk_index, content, tf FROM chunks")
      .all();

    const tfMaps = rows.map((r) => new Map(Object.entries(JSON.parse(r.tf))));
    const idf = computeIdf(tfMaps);

    const invertedIndex = new Map(); // term -> Set<rowIndex>
    const records = rows.map((r, i) => {
      const tf = tfMaps[i];
      for (const term of tf.keys()) {
        let set = invertedIndex.get(term);
        if (!set) invertedIndex.set(term, (set = new Set()));
        set.add(i);
      }
      return {
        id: r.id,
        docId: r.doc_id,
        title: r.title,
        category: r.category,
        chunkIndex: r.chunk_index,
        content: r.content,
        vector: tfidfVector(tf, idf),
      };
    });

    this._cache = { records, invertedIndex, idf };
    return this._cache;
  }

  /**
   * Retrieve the top-K most relevant chunks for a query.
   * @param {string} query
   * @param {number} [topK]
   * @returns {Array<{docId,title,category,chunkIndex,content,score}>}
   */
  search(query, topK = config.topK) {
    const { records, invertedIndex, idf } = this._ensureCache();
    if (records.length === 0) return [];

    const queryTf = termFrequency(query);
    if (queryTf.size === 0) return [];
    const queryVec = tfidfVector(queryTf, idf);

    // Candidate generation via inverted index (only chunks sharing a term).
    const candidates = new Set();
    for (const term of queryTf.keys()) {
      const idxs = invertedIndex.get(term);
      if (idxs) for (const i of idxs) candidates.add(i);
    }

    const scored = [];
    for (const i of candidates) {
      const rec = records[i];
      const score = cosineSimilarity(queryVec, rec.vector);
      if (score > 0) {
        scored.push({
          docId: rec.docId,
          title: rec.title,
          category: rec.category,
          chunkIndex: rec.chunkIndex,
          content: rec.content,
          score,
        });
      }
    }

    scored.sort((a, b) => b.score - a.score);
    return scored.slice(0, topK);
  }

  close() {
    this.db.close();
  }
}

export default VectorStore;
