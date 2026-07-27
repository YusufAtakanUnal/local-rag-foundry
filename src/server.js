// Express server: serves the UI and exposes the RAG + status endpoints.
//
// The server starts and serves the UI immediately; the model loads in the
// background and its state is pushed to the browser over SSE. Retrieval works
// the moment ingestion has run, independently of the model.

import { pathToFileURL } from "node:url";
import express from "express";

import { config } from "./config.js";
import { VectorStore } from "./vectorStore.js";
import { foundryClient } from "./foundryClient.js";
import { EmbeddingClient } from "./embeddings.js";
import { ChatEngine } from "./chatEngine.js";
import { documentToChunks } from "./chunker.js";

// --- SSE helpers -----------------------------------------------------------
function openSse(res) {
  res.writeHead(200, {
    "Content-Type": "text/event-stream",
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",
  });
  res.flushHeaders?.();
}
function sendSse(res, data) {
  res.write(`data: ${JSON.stringify(data)}\n\n`);
}

/**
 * Build the Express app around a given store + model. Exposed as a factory so
 * tests can inject an in-memory store and a fake model.
 * @param {{ store: VectorStore, model: import("./foundryClient.js").FoundryClient, embeddingClient?: object }} deps
 * @returns {import("express").Express}
 */
export function createApp({ store, model, embeddingClient = null }) {
  const engine = new ChatEngine(store, model, { embeddingClient });

  const app = express();
  app.use(express.json({ limit: "8mb" }));
  app.use(express.static(config.publicDir));

  // --- Model status stream ---
  app.get("/api/status/stream", (req, res) => {
    openSse(res);
    sendSse(res, model.getStatus());
    const unsubscribe = model.onStatusChange((status) => sendSse(res, status));
    const keepAlive = setInterval(() => res.write(": ping\n\n"), 15000);
    // Use the response 'close' (client disconnect), not the request 'close',
    // which fires as soon as the request body is consumed on modern Node.
    res.on("close", () => {
      clearInterval(keepAlive);
      unsubscribe();
    });
  });

  app.get("/api/status", (req, res) => {
    res.json({ ...model.getStatus(), chunks: store.count() });
  });

  // --- Chat (streamed) ---
  app.post("/api/chat", async (req, res) => {
    const { question, history, lang, retrievalQuery } = req.body || {};
    if (!question || typeof question !== "string") {
      res.status(400).json({ error: "Missing 'question'." });
      return;
    }
    const options = {
      lang: lang === "tr" ? "tr" : "en",
      retrievalQuery: typeof retrievalQuery === "string" ? retrievalQuery : undefined,
    };
    openSse(res);
    // Detect a real client disconnect: response 'close' before we finished
    // writing. (req 'close' fires when the body is consumed, not on disconnect.)
    let aborted = false;
    res.on("close", () => {
      if (!res.writableEnded) aborted = true;
    });
    try {
      for await (const event of engine.ask(
        question,
        Array.isArray(history) ? history : [],
        options
      )) {
        if (aborted) break;
        sendSse(res, event);
      }
    } catch (err) {
      if (!aborted) sendSse(res, { type: "error", message: String(err?.message || err) });
    } finally {
      if (!res.writableEnded) res.end();
    }
  });

  // --- Documents ---
  app.get("/api/documents", (req, res) => {
    res.json({ count: store.count(), documents: store.listDocuments() });
  });

  // Runtime upload: the browser sends { filename, content }.
  app.post("/api/upload", (req, res) => {
    const { filename, content } = req.body || {};
    if (!filename || typeof content !== "string" || !content.trim()) {
      res.status(400).json({ error: "Provide 'filename' and non-empty 'content'." });
      return;
    }
    if (!/\.(md|markdown|txt)$/i.test(filename)) {
      res.status(400).json({ error: "Only .md, .markdown or .txt files are supported." });
      return;
    }
    try {
      const chunks = documentToChunks(content, filename);
      if (chunks.length === 0) {
        res.status(400).json({ error: "Document produced no chunks." });
        return;
      }
      store.removeDocument(chunks[0].docId); // idempotent re-ingest
      const added = store.addChunks(chunks);
      res.json({ ok: true, docId: chunks[0].docId, title: chunks[0].title, chunks: added });
    } catch (err) {
      res.status(500).json({ error: String(err?.message || err) });
    }
  });

  app.get("/health", (req, res) => res.json({ ok: true }));

  return app;
}

/** Start the production server with the real store + Foundry Local client. */
export function start() {
  const store = new VectorStore();

  // Semantic retrieval is opt-in via RETRIEVAL=embeddings; it needs vectors in
  // the store (built by `npm run ingest` with the same setting).
  let embeddingClient = null;
  if (config.retrieval === "embeddings") {
    embeddingClient = new EmbeddingClient();
    embeddingClient.init();
  }

  const app = createApp({ store, model: foundryClient, embeddingClient });

  app.listen(config.port, config.host, () => {
    const chunks = store.count();
    console.log(`\n  Local RAG assistant running at http://${config.host}:${config.port}`);
    console.log(`  Knowledge base: ${chunks} chunk(s) indexed`);
    console.log(`  Retrieval mode: ${config.retrieval}`);
    if (chunks === 0) {
      console.log("  ⚠️  No documents indexed yet — run `npm run ingest` first.");
    }
    console.log("  Loading the local model in the background…\n");
    foundryClient.init();
  });
}

// Only boot when run directly (`node src/server.js`), not when imported by tests.
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  start();
}
