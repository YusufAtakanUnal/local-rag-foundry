import { test } from "node:test";
import assert from "node:assert/strict";

import { VectorStore } from "../src/vectorStore.js";
import { ChatEngine } from "../src/chatEngine.js";

const SAMPLE = [
  { docId: "leak", title: "Gas Leak Detection", category: "Safety", chunkIndex: 0,
    content: "Use a calibrated combustible gas detector to find a leak near flanges." },
  { docId: "valve", title: "Valve Maintenance", category: "Maintenance", chunkIndex: 0,
    content: "Inject valve grease through the sealant fitting and cycle the valve." },
];

const readyModel = {
  isReady: () => true,
  getStatus: () => ({ message: "ready" }),
  async *streamChat() { yield "ok"; },
};

test("embeddings mode uses vector search when embeddings exist", async () => {
  const store = new VectorStore(":memory:");
  // leak -> [1,0], valve -> [0,1]
  store.addChunks(SAMPLE, [[1, 0], [0, 1]]);

  const embeddingClient = {
    ready: true,
    // Query vector closest to the valve embedding, regardless of keywords.
    embedOne: async () => [0.05, 1],
  };
  const engine = new ChatEngine(store, readyModel, { embeddingClient, mode: "embeddings" });

  const sources = await engine.retrieve("anything");
  assert.equal(sources[0].docId, "valve");
  store.close();
});

test("embeddings mode falls back to TF-IDF when client not ready", async () => {
  const store = new VectorStore(":memory:");
  store.addChunks(SAMPLE, [[1, 0], [0, 1]]);

  const embeddingClient = { ready: false, embedOne: async () => { throw new Error("down"); } };
  const engine = new ChatEngine(store, readyModel, { embeddingClient, mode: "embeddings" });

  const sources = await engine.retrieve("how do I detect a gas leak");
  assert.equal(sources[0].docId, "leak"); // TF-IDF keyword match wins
  store.close();
});

test("embeddings mode falls back when no embeddings are stored", async () => {
  const store = new VectorStore(":memory:");
  store.addChunks(SAMPLE); // no vectors

  const embeddingClient = { ready: true, embedOne: async () => [0, 1] };
  const engine = new ChatEngine(store, readyModel, { embeddingClient, mode: "embeddings" });

  const sources = await engine.retrieve("gas leak detector");
  assert.equal(sources[0].docId, "leak"); // TF-IDF path
  store.close();
});

test("default mode is TF-IDF", async () => {
  const store = new VectorStore(":memory:");
  store.addChunks(SAMPLE);
  const engine = new ChatEngine(store, readyModel);
  const sources = await engine.retrieve("valve grease");
  assert.equal(sources[0].docId, "valve");
  store.close();
});
