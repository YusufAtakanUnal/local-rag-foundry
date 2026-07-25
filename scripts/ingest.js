// Ingestion CLI: reads every document in docs/, chunks + vectorises them, and
// writes them to the SQLite knowledge base.
//
//   npm run ingest         # add/refresh documents (idempotent per document)
//   npm run reset          # wipe the store first, then ingest

import fs from "node:fs";
import path from "node:path";

import { config } from "../src/config.js";
import { VectorStore } from "../src/vectorStore.js";
import { documentToChunks } from "../src/chunker.js";

const DOC_EXT = /\.(md|markdown|txt)$/i;

function main() {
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
    store.removeDocument(chunks[0].docId); // idempotent re-ingest
    const added = store.addChunks(chunks);
    totalChunks += added;
    console.log(`  · ${file} → ${added} chunk(s)  [${chunks[0].title}]`);
  }

  console.log(`\nIndexed ${totalChunks} chunk(s) from ${files.length} document(s).`);
  console.log(`Database: ${config.dbPath}`);
  store.close();
}

main();
