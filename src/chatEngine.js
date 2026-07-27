// The RAG orchestrator: retrieve → augment → generate.
//
// Emits a stream of events so the server can forward them to the browser via
// Server-Sent Events:
//   { type: "sources", sources: [...] }   once, before generation
//   { type: "token",   text: "..." }      many, as the model streams
//   { type: "done" }                       once, at the end
//   { type: "error",   message: "..." }    on failure

import { config } from "./config.js";
import { buildMessages, buildTranslationMessages } from "./prompts.js";

const NO_CONTEXT_REPLY = {
  en: "This information is not available in the local knowledge base.",
  tr: "Bu bilgi yerel bilgi tabanında bulunmuyor.",
};

const NOT_READY_NOTICE = {
  en: (msg, passage, title) =>
    `⚠️ The local model is not ready (${msg}).\n\nMost relevant passage found:\n\n"${passage}"\n\n— ${title}`,
  tr: (msg, passage, title) =>
    `⚠️ Yerel model hazır değil (${msg}).\n\nBulunan en alakalı bölüm:\n\n"${passage}"\n\n— ${title}`,
};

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
   * @param {{ lang?: "en"|"tr", retrievalQuery?: string }} [options]
   * @returns {AsyncGenerator<object>}
   */
  async *ask(question, history = [], options = {}) {
    const q = (question || "").trim();
    if (!q) {
      yield { type: "error", message: "Empty question." };
      return;
    }
    const lang = options.lang === "tr" ? "tr" : "en";
    // Quick-action buttons pass an English retrieval query so Turkish demos
    // still match the English knowledge base; the answer is written in `lang`.
    const retrievalQ = (options.retrievalQuery || q).trim() || q;

    // 1. Retrieve
    const sources = await this.retrieve(retrievalQ);
    yield { type: "sources", sources: sources.map(toSourceView) };

    // 2. Short-circuit when nothing relevant was found — never hallucinate.
    if (sources.length === 0) {
      for (const ch of NO_CONTEXT_REPLY[lang]) yield { type: "token", text: ch };
      yield { type: "done" };
      return;
    }

    // 3. If the model is unavailable, still return the grounded sources so the
    //    engineer can read the source passages directly.
    if (!this.model.isReady()) {
      const notice = NOT_READY_NOTICE[lang](
        this.model.getStatus().message,
        sources[0].content,
        sources[0].title
      );
      for (const ch of notice) yield { type: "token", text: ch };
      yield { type: "done" };
      return;
    }

    // 4. Augment + Generate.
    // Small local models write good English but incoherent Turkish, so for
    // Turkish we generate the grounded answer in English first, then translate
    // it and stream only the translation (the English pass is never shown).
    try {
      if (lang === "tr") {
        let english = "";
        for await (const delta of this.model.streamChat(
          buildMessages(q, sources, history, "en")
        )) {
          english += delta;
        }
        const translation = buildTranslationMessages(english.trim(), "tr");
        for await (const delta of this.model.streamChat(translation)) {
          yield { type: "token", text: delta };
        }
      } else {
        for await (const delta of this.model.streamChat(
          buildMessages(q, sources, history, "en")
        )) {
          yield { type: "token", text: delta };
        }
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
