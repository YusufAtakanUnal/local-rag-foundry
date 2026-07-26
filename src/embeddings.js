// Neural embedding client (curriculum Weeks 2–3).
//
// Uses a Foundry Local embedding model (e.g. qwen3-embedding-0.6b) through the
// OpenAI-compatible endpoint to turn text into dense vectors for semantic
// search. Optional: the assistant defaults to TF-IDF and only uses this when
// config.retrieval === "embeddings".
//
// Degrades gracefully: if the SDK/model are unavailable, `ready` stays false
// and the caller falls back to TF-IDF retrieval.

import { config } from "./config.js";

export class EmbeddingClient {
  constructor() {
    this.ready = false;
    this.message = "Not started";
    this.manager = null;
    this.openai = null;
    this.modelId = null;
    this._initPromise = null;
  }

  init() {
    if (!this._initPromise) this._initPromise = this._doInit();
    return this._initPromise;
  }

  async _doInit() {
    let FoundryLocalManager, OpenAI;
    try {
      ({ FoundryLocalManager } = await import("foundry-local-sdk"));
      ({ default: OpenAI } = await import("openai"));
    } catch {
      this.message = "SDK packages not found; using TF-IDF retrieval instead.";
      return;
    }
    try {
      this.manager = new FoundryLocalManager({ appName: config.appName });
      const info = await this.manager.init(config.embeddingModel);
      this.modelId = info?.id || config.embeddingModel;
      this.openai = new OpenAI({
        baseURL: this.manager.endpoint,
        apiKey: this.manager.apiKey || "not-required",
      });
      this.ready = true;
      this.message = `Embeddings ready · ${this.modelId}`;
    } catch (err) {
      this.ready = false;
      this.message = `Embedding model unavailable (${String(err?.message || err)}); using TF-IDF.`;
    }
  }

  /**
   * Embed a batch of texts.
   * @param {string[]} texts
   * @returns {Promise<number[][]>}
   */
  async embed(texts) {
    if (!this.ready) throw new Error(this.message);
    const res = await this.openai.embeddings.create({
      model: this.modelId,
      input: texts,
    });
    return res.data.map((d) => d.embedding);
  }

  /** Embed a single string. */
  async embedOne(text) {
    const [vec] = await this.embed([text]);
    return vec;
  }
}

export default EmbeddingClient;
