// The RAG orchestrator: retrieve → augment → generate.
//
// Emits a stream of events so the server can forward them to the browser via
// Server-Sent Events:
//   { type: "sources", sources: [...] }   once, before generation
//   { type: "token",   text: "..." }      many, as the model streams
//   { type: "done" }                       once, at the end
//   { type: "error",   message: "..." }    on failure

import { config } from "./config.js";
import { buildMessages } from "./prompts.js";

const NO_CONTEXT_REPLY =
  "This information is not available in the local knowledge base.";

export class ChatEngine {
  /**
   * @param {import("./vectorStore.js").VectorStore} store
   * @param {import("./foundryClient.js").FoundryClient} model
   * @param {{ embeddingClient?: object, mode?: string }} [options]
   */
  constructor(store, model, options = {}) {
    this.store = store;
    this.model = model;
    this.embeddingClient = options.embeddingClient || null;
    this.mode = options.mode || config.retrieval;
  }

  /**
   * Retrieve context chunks using the configured strategy, falling back to
   * TF-IDF whenever semantic embeddings are unavailable.
   * @param {string} q
   * @returns {Promise<Array>}
   */
  async retrieve(q) {
    if (this.mode === "embeddings" && this.embeddingClient?.ready && this.store.embeddingCount() > 0) {
      try {
        const queryVector = await this.embeddingClient.embedOne(q);
        const results = this.store.searchByVector(queryVector, config.topK);
        if (results.length > 0) return results;
      } catch {
        /* fall through to TF-IDF */
      }
    }
    return this.store.search(q, config.topK);
  }

  /**
   * Run one RAG turn.
   * @param {string} question
   * @param {Array<{role:string, content:string}>} [history]
   * @returns {AsyncGenerator<object>}
   */
  async *ask(question, history = []) {
    const q = (question || "").trim();
    if (!q) {
      yield { type: "error", message: "Empty question." };
      return;
    }

    // 1. Retrieve
    const sources = await this.retrieve(q);
    yield { type: "sources", sources: sources.map(toSourceView) };

    // 2. Short-circuit when nothing relevant was found — never hallucinate.
    if (sources.length === 0) {
      for (const ch of NO_CONTEXT_REPLY) yield { type: "token", text: ch };
      yield { type: "done" };
      return;
    }

    // 3. If the model is unavailable, still return the grounded sources so the
    //    engineer can read the source passages directly.
    if (!this.model.isReady()) {
      const notice =
        `⚠️ The local model is not ready (${this.model.getStatus().message}).\n\n` +
        `Most relevant passage found:\n\n"${sources[0].content}"\n\n` +
        `— ${sources[0].title}`;
      for (const ch of notice) yield { type: "token", text: ch };
      yield { type: "done" };
      return;
    }

    // 4. Augment + Generate
    const messages = buildMessages(q, sources, history);
    try {
      for await (const delta of this.model.streamChat(messages)) {
        yield { type: "token", text: delta };
      }
      yield { type: "done" };
    } catch (err) {
      yield { type: "error", message: String(err?.message || err) };
    }
  }
}

function toSourceView(c) {
  return {
    docId: c.docId,
    title: c.title,
    category: c.category,
    chunkIndex: c.chunkIndex,
    score: Number(c.score.toFixed(4)),
    content: c.content,
  };
}

export default ChatEngine;
