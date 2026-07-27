// Central configuration for the local RAG assistant.
// Tune these values to adapt the assistant to your own document set.

import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, "..");

export const config = {
  // --- Server ---
  host: process.env.HOST || "127.0.0.1",
  port: Number(process.env.PORT || 3000),

  // --- Paths ---
  rootDir,
  docsDir: path.join(rootDir, "docs"),
  dataDir: path.join(rootDir, "data"),
  dbPath: path.join(rootDir, "data", "knowledge.db"),
  publicDir: path.join(rootDir, "public"),

  // --- Retrieval (RAG) ---
  chunkSize: 200, // approx. tokens per chunk (word-based heuristic)
  chunkOverlap: 25, // overlapping tokens between consecutive chunks
  topK: 3, // number of chunks retrieved and injected per query

  // Retrieval strategy:
  //   "tfidf"      — keyword TF-IDF + cosine (default, zero-dependency, offline)
  //   "embeddings" — neural semantic search via a Foundry Local embedding model
  // "embeddings" gracefully falls back to TF-IDF when the embedding model or
  // stored vectors are unavailable, so retrieval always works.
  retrieval: (process.env.RETRIEVAL || "tfidf").toLowerCase(),
  embeddingModel: process.env.EMBEDDING_MODEL || "qwen3-embedding-0.6b",

  // --- Foundry Local (on-device LLM) ---
  // Alias resolved by the Foundry Local catalog; the SDK picks the best
  // hardware variant (CPU / GPU / NPU) automatically.
  model: process.env.FOUNDRY_MODEL || "phi-3.5-mini",
  appName: "local-rag-foundry",

  // Optional: connect directly to an already-running Foundry Local daemon's
  // OpenAI-compatible endpoint instead of letting the SDK start the service.
  // Useful when the installed Foundry Local version and the npm SDK disagree on
  // service management. Find the URL with `foundry server status`.
  //   e.g. FOUNDRY_ENDPOINT=http://127.0.0.1:63956
  foundryEndpoint: process.env.FOUNDRY_ENDPOINT || null,

  // Generation parameters
  temperature: 0.2,
  maxTokens: 800,
  // Repetition penalties (0 = off by default; small values can help larger
  // models avoid loops, but they degraded answer quality on the tiny models
  // tested here, so they stay off unless explicitly set).
  frequencyPenalty: Number(process.env.FREQUENCY_PENALTY ?? 0),
  presencePenalty: Number(process.env.PRESENCE_PENALTY ?? 0),
};

export default config;
