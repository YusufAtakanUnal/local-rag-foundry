import { test } from "node:test";
import assert from "node:assert/strict";

import { VectorStore } from "../src/vectorStore.js";

function freshStore() {
  return new VectorStore(":memory:");
}

const SAMPLE = [
  { docId: "leak", title: "Gas Leak Detection", category: "Safety", chunkIndex: 0,
    content: "Use a calibrated combustible gas detector to find a leak near flanges and joints." },
  { docId: "valve", title: "Valve Maintenance", category: "Maintenance", chunkIndex: 0,
    content: "Inject valve grease through the sealant fitting and cycle the valve open and close." },
  { docId: "ppe", title: "PPE Requirements", category: "Safety", chunkIndex: 0,
    content: "A personal H2S monitor is mandatory in sour gas areas with escape breathing apparatus." },
];

test("addChunks and count", () => {
  const store = freshStore();
  const n = store.addChunks(SAMPLE);
  assert.equal(n, 3);
  assert.equal(store.count(), 3);
  store.close();
});

test("search returns the most relevant chunk first", () => {
  const store = freshStore();
  store.addChunks(SAMPLE);
  const results = store.search("how do I detect a gas leak", 3);
  assert.ok(results.length >= 1);
  assert.equal(results[0].docId, "leak");
  assert.ok(results[0].score > 0);
  store.close();
});

test("search respects topK", () => {
  const store = freshStore();
  store.addChunks(SAMPLE);
  const results = store.search("gas safety valve", 1);
  assert.equal(results.length, 1);
  store.close();
});

test("search returns empty for unrelated query", () => {
  const store = freshStore();
  store.addChunks(SAMPLE);
  assert.deepEqual(store.search("photosynthesis chlorophyll biology"), []);
  store.close();
});

test("removeDocument makes re-ingest idempotent", () => {
  const store = freshStore();
  store.addChunks(SAMPLE);
  store.removeDocument("valve");
  assert.equal(store.count(), 2);
  store.addChunks([SAMPLE[1]]);
  assert.equal(store.count(), 3);
  store.close();
});

test("listDocuments groups by document", () => {
  const store = freshStore();
  store.addChunks(SAMPLE);
  const docs = store.listDocuments();
  assert.equal(docs.length, 3);
  assert.ok(docs.every((d) => d.chunks === 1));
  store.close();
});

test("cache rebuilds after insert so new docs are searchable", () => {
  const store = freshStore();
  store.addChunks([SAMPLE[0]]);
  // No term here overlaps the leak chunk, so nothing should match yet.
  assert.equal(store.search("h2s monitor sour breathing apparatus").length, 0);
  store.addChunks([SAMPLE[2]]);
  const res = store.search("h2s monitor sour breathing apparatus");
  assert.ok(res.length >= 1 && res[0].docId === "ppe");
  store.close();
});

test("addChunks stores embeddings and searchByVector ranks by cosine", () => {
  const store = freshStore();
  const embeddings = [
    [1, 0, 0], // leak
    [0, 1, 0], // valve
    [0, 0, 1], // ppe
  ];
  store.addChunks(SAMPLE, embeddings);
  assert.equal(store.embeddingCount(), 3);

  const results = store.searchByVector([0.9, 0.1, 0], 2);
  assert.equal(results[0].docId, "leak");
  assert.ok(results[0].score > 0);
  store.close();
});

test("searchByVector returns empty when no embeddings stored", () => {
  const store = freshStore();
  store.addChunks(SAMPLE); // no embeddings
  assert.equal(store.embeddingCount(), 0);
  assert.deepEqual(store.searchByVector([1, 0, 0]), []);
  store.close();
});
