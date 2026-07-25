// Foundry Local integration.
//
// Uses the real `foundry-local-sdk` API: FoundryLocalManager boots the local
// service, downloads/loads the requested model, and exposes an OpenAI-compatible
// endpoint. We talk to it with the `openai` SDK pointed at that local endpoint —
// no cloud, no API key, no outbound calls after the model is cached.
//
// The client degrades gracefully: if Foundry Local is not installed or the
// service cannot start, the server still runs so the retrieval pipeline (which
// needs no model at all) remains fully usable.

import { config } from "./config.js";

/** @typedef {"idle"|"starting"|"downloading"|"ready"|"unavailable"} FoundryState */

export class FoundryClient {
  constructor() {
    /** @type {{state: FoundryState, message: string, progress: number|null, model: string|null}} */
    this.status = {
      state: "idle",
      message: "Not started",
      progress: null,
      model: null,
    };
    this.manager = null;
    this.openai = null;
    this.modelId = null;
    this._initPromise = null;
    /** listeners for status changes (used by the SSE status endpoint) */
    this._listeners = new Set();
  }

  onStatusChange(fn) {
    this._listeners.add(fn);
    return () => this._listeners.delete(fn);
  }

  _set(state, message, progress = null) {
    this.status = { state, message, progress, model: this.modelId };
    for (const fn of this._listeners) {
      try {
        fn(this.status);
      } catch {
        /* ignore listener errors */
      }
    }
  }

  getStatus() {
    return this.status;
  }

  isReady() {
    return this.status.state === "ready";
  }

  /** Idempotent: kicks off initialisation once and returns the same promise. */
  init() {
    if (!this._initPromise) this._initPromise = this._doInit();
    return this._initPromise;
  }

  async _doInit() {
    this._set("starting", "Loading Foundry Local SDK…");

    let FoundryLocalManager, OpenAI;
    try {
      ({ FoundryLocalManager } = await import("foundry-local-sdk"));
      ({ default: OpenAI } = await import("openai"));
    } catch {
      this._set(
        "unavailable",
        "SDK packages not found. Run `npm install`, then restart."
      );
      return;
    }

    try {
      this._set("starting", `Starting Foundry Local and resolving "${config.model}"…`);
      this.manager = new FoundryLocalManager({ appName: config.appName });

      // init() starts the service, downloads the model on first run, and loads
      // it into memory. Returns the resolved model info (with the concrete id).
      const modelInfo = await this.manager.init(config.model);
      this.modelId = modelInfo?.id || config.model;

      this.openai = new OpenAI({
        baseURL: this.manager.endpoint,
        apiKey: this.manager.apiKey || "not-required",
      });

      this._set("ready", `Offline Ready · ${this.modelId}`);
    } catch (err) {
      this._set("unavailable", friendlyError(err));
    }
  }

  /**
   * Stream a chat completion as an async iterator of text deltas.
   * @param {Array<{role:string, content:string}>} messages
   * @returns {AsyncGenerator<string>}
   */
  async *streamChat(messages) {
    if (!this.isReady()) {
      throw new Error(this.status.message || "Model is not ready.");
    }
    const stream = await this.openai.chat.completions.create({
      model: this.modelId,
      messages,
      temperature: config.temperature,
      max_tokens: config.maxTokens,
      stream: true,
    });
    for await (const part of stream) {
      const delta = part?.choices?.[0]?.delta?.content;
      if (delta) yield delta;
    }
  }
}

function friendlyError(err) {
  const msg = String(err?.message || err);
  if (/ECONNREFUSED|fetch failed|connect|network|endpoint/i.test(msg)) {
    return "Foundry Local service is not running. Install it with `winget install Microsoft.FoundryLocal`, then restart the server.";
  }
  return `Could not start the model: ${msg}`;
}

// Single shared client for the whole server process.
export const foundryClient = new FoundryClient();
export default foundryClient;
