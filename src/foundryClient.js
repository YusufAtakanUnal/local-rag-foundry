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
    // Fast path: connect straight to an already-running daemon endpoint.
    if (config.foundryEndpoint) {
      return this._connectDirect();
    }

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

  /** Connect directly to a running Foundry Local OpenAI-compatible endpoint. */
  async _connectDirect() {
    this._set("starting", `Connecting to Foundry Local at ${config.foundryEndpoint}…`);
    let OpenAI;
    try {
      ({ default: OpenAI } = await import("openai"));
    } catch {
      this._set("unavailable", "`openai` package not found. Run `npm install`.");
      return;
    }

    const base = config.foundryEndpoint.replace(/\/+$/, "");
    const baseURL = base.endsWith("/v1") ? base : `${base}/v1`;
    this.openai = new OpenAI({ baseURL, apiKey: "not-required" });

    try {
      // Resolve the concrete model id the daemon serves. Prefer the one that
      // matches config.model (by id, parent alias, or substring); otherwise
      // fall back to the first available model.
      const list = (await this.openai.models.list())?.data || [];
      const wanted = config.model.toLowerCase();
      const match = list.find(
        (m) =>
          m.id === config.model ||
          m.parent === config.model ||
          m.id?.toLowerCase().includes(wanted)
      );
      this.modelId = (match || list[0])?.id || config.model;
      this._set("ready", `Offline Ready · ${this.modelId}`);
    } catch (err) {
      this._set(
        "unavailable",
        `Cannot reach Foundry Local at ${baseURL} (${String(err?.message || err)}). ` +
          "Start it with `foundry model load ${config.model}` and check `foundry server status`."
      );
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
    const self = this;
    async function* raw() {
      const params = {
        model: self.modelId,
        messages,
        temperature: config.temperature,
        max_tokens: config.maxTokens,
        stream: true,
      };
      // Only send penalties when explicitly enabled; some endpoints misbehave
      // when they are present (even as 0).
      if (config.frequencyPenalty) params.frequency_penalty = config.frequencyPenalty;
      if (config.presencePenalty) params.presence_penalty = config.presencePenalty;
      const stream = await self.openai.chat.completions.create(params);
      for await (const part of stream) {
        const delta = part?.choices?.[0]?.delta?.content;
        if (delta) yield delta;
      }
    }
    // Reasoning models (e.g. qwen3) emit a <think>…</think> block before the
    // answer; hide it so only the final answer reaches the user.
    yield* stripReasoning(raw());
  }
}

/** Length of the longest suffix of `buffer` that is a prefix of `tag`. */
function partialTailLen(buffer, tag) {
  const max = Math.min(buffer.length, tag.length - 1);
  for (let k = max; k > 0; k--) {
    if (buffer.slice(buffer.length - k) === tag.slice(0, k)) return k;
  }
  return 0;
}

/**
 * Strip <think>…</think> reasoning blocks from a streamed token generator,
 * handling tags that are split across chunk boundaries.
 * @param {AsyncGenerator<string>} stream
 * @returns {AsyncGenerator<string>}
 */
export async function* stripReasoning(stream) {
  const OPEN = "<think>";
  const CLOSE = "</think>";
  let buffer = "";
  let inThink = false;

  for await (const delta of stream) {
    buffer += delta;
    let out = "";
    let progress = true;
    while (progress) {
      progress = false;
      if (!inThink) {
        const i = buffer.indexOf(OPEN);
        if (i !== -1) {
          out += buffer.slice(0, i);
          buffer = buffer.slice(i + OPEN.length);
          inThink = true;
          progress = true;
        }
      } else {
        const j = buffer.indexOf(CLOSE);
        if (j !== -1) {
          buffer = buffer.slice(j + CLOSE.length);
          inThink = false;
          progress = true;
        }
      }
    }
    if (!inThink) {
      const keep = partialTailLen(buffer, OPEN);
      if (buffer.length > keep) {
        out += buffer.slice(0, buffer.length - keep);
        buffer = buffer.slice(buffer.length - keep);
      }
    } else {
      // Drop reasoning text; keep only a possible partial closing tag.
      buffer = buffer.slice(buffer.length - partialTailLen(buffer, CLOSE));
    }
    if (out) yield out;
  }
  if (!inThink && buffer) yield buffer;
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
