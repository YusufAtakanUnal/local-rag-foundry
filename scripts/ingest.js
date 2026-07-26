// Ingestion CLI: reads every document in docs/, chunks + vectorises them, and
// writes them to the SQLite knowledge base.
//
//   npm run ingest         # add/refresh documents (idempotent per document)
//   npm run reset          # wipe the store first, then ingest
//
// Retrieval mode (config.retrieval / RETRIEVAL env var):
//   "tfidf"      — stores TF-IDF term maps only (default, no model needed)
//   "embeddings" — also computes a neural embedding per chunk via Foundry Local
//                  and stores it for semantic search (curriculum Weeks 2–3).

import fs from "node:fs";
import path from "node:path";

import { config } from "../src/config.js";
import { VectorStore } from "../src/vectorStore.js";
import { EmbeddingClient } from "../src/embeddings.js";
import { documentToChunks } from "../src/chunker.js";

const DOC_EXT = /\.(md|markdown|txt)$/i;

async function main() {
  const reset = process.argv.includes("--reset");

  if (!fs.existsSync(config.docsDir)) {
    console.error(`docs/ folder not found at ${config.docsDir}`);
    process.exit(1);
  }

  const files = fs.readdirSync(config.docsDir).filter((f) => DOC_EXT.test(f));
  if (files.length === 0) {
    console.error("No .md / .markdown / .txt documents found in docs/.");
    process.exit(1);
  }

  // Optionally bring up the embedding model.
  let embeddingClient = null;
  if (config.retrieval === "embeddings") {
    embeddingClient = new EmbeddingClient();
    console.log(`Retrieval mode: embeddings — loading "${config.embeddingModel}"…`);
    await embeddingClient.init();
    if (embeddingClient.ready) {
      console.log(`  ${embeddingClient.message}`);
    } else {
      console.warn(`  ${embeddingClient.message}`);
      console.warn("  Storing TF-IDF only; semantic search will fall back to TF-IDF.");
    }
  }

  const store = new VectorStore();
  if (reset) {
    store.clear();
    console.log("Store cleared.");
  }

  let totalChunks = 0;
  for (const file of files) {
    const raw = fs.readFileSync(path.join(config.docsDir, file), "utf8");
    const chunks = documentToChunks(raw, file);
    if (chunks.length === 0) {
      console.warn(`  · ${file}: no content, skipped`);
      continue;
    }

    let embeddings = null;
    if (embeddingClient && embeddingClient.ready) {
      embeddings = await embeddingClient.embed(chunks.map((c) => c.content));
    }

    store.removeDocument(chunks[0].docId); // idempotent re-ingest
    const added = store.addChunks(chunks, embeddings);
    totalChunks += added;
    console.log(`  · ${file} → ${added} chunk(s)  [${chunks[0].title}]`);
  }

  console.log(`\nIndexed ${totalChunks} chunk(s) from ${files.length} document(s).`);
  if (config.retrieval === "embeddings") {
    console.log(`Embeddings stored: ${store.embeddingCount()} / ${store.count()} chunk(s).`);
  }
  console.log(`Database: ${config.dbPath}`);
  store.close();
}

main();
