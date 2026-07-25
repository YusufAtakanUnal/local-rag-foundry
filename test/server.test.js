import { test, before, after } from "node:test";
import assert from "node:assert/strict";

import { createApp } from "../src/server.js";
import { VectorStore } from "../src/vectorStore.js";

// A fake, always-ready model so we can test the chat path without Foundry Local.
const fakeModel = {
  getStatus: () => ({ state: "ready", message: "ready", progress: null, model: "fake-model" }),
  onStatusChange: () => () => {},
  isReady: () => true,
  async *streamChat() {
    yield "Detect a gas leak ";
    yield "with a calibrated detector.";
  },
};

let server;
let base;
let store;

before(async () => {
  store = new VectorStore(":memory:");
  store.addChunks([
    {
      docId: "leak",
      title: "Gas Leak Detection",
      category: "Safety",
      chunkIndex: 0,
      content: "Use a calibrated combustible gas detector near flanges to find a leak.",
    },
  ]);
  const app = createApp({ store, model: fakeModel });
  await new Promise((resolve) => {
    server = app.listen(0, "127.0.0.1", resolve);
  });
  const { port } = server.address();
  base = `http://127.0.0.1:${port}`;
});

after(async () => {
  // Force-close lingering keep-alive sockets (from the fetch client pool) so
  // the test process can exit cleanly instead of hanging on idle connections.
  await new Promise((resolve) => {
    server.close(resolve);
    server.closeAllConnections?.(); // unblock close() from idle keep-alive sockets
  });
  store?.close();
});

test("GET /health returns ok", async () => {
  const res = await fetch(`${base}/health`);
  assert.equal(res.status, 200);
  assert.deepEqual(await res.json(), { ok: true });
});

test("GET /api/status reports model state and chunk count", async () => {
  const res = await fetch(`${base}/api/status`);
  const body = await res.json();
  assert.equal(body.state, "ready");
  assert.equal(body.chunks, 1);
});

test("GET /api/documents lists indexed documents", async () => {
  const res = await fetch(`${base}/api/documents`);
  const body = await res.json();
  assert.equal(body.count, 1);
  assert.equal(body.documents[0].title, "Gas Leak Detection");
});

test("POST /api/chat rejects a missing question", async () => {
  const res = await fetch(`${base}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({}),
  });
  assert.equal(res.status, 400);
});

test("POST /api/chat streams sources, tokens and done", async () => {
  const res = await fetch(`${base}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question: "How do I detect a gas leak?" }),
  });
  assert.equal(res.status, 200);
  assert.match(res.headers.get("content-type"), /event-stream/);

  const text = await res.text();
  const events = text
    .split("\n\n")
    .map((block) => block.split("\n").find((l) => l.startsWith("data: ")))
    .filter(Boolean)
    .map((l) => JSON.parse(l.slice(6)));

  const sources = events.find((e) => e.type === "sources");
  const tokens = events.filter((e) => e.type === "token").map((e) => e.text).join("");
  assert.ok(sources && sources.sources.length >= 1);
  assert.match(tokens, /calibrated detector/);
  assert.ok(events.some((e) => e.type === "done"));
});

test("POST /api/upload indexes a new document at runtime", async () => {
  const res = await fetch(`${base}/api/upload`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      filename: "extra.md",
      content: "---\ntitle: Extra Doc\nid: EX-1\n---\nSome new content about pressure testing.",
    }),
  });
  const body = await res.json();
  assert.equal(res.status, 200);
  assert.equal(body.ok, true);
  assert.equal(body.docId, "EX-1");

  const docs = await (await fetch(`${base}/api/documents`)).json();
  assert.equal(docs.count, 2);
});

test("POST /api/upload rejects unsupported file types", async () => {
  const res = await fetch(`${base}/api/upload`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ filename: "bad.pdf", content: "x" }),
  });
  assert.equal(res.status, 400);
});
