// Document parsing and chunking.
//
// Parses optional YAML-ish front-matter (title / category / id) and splits a
// markdown document into overlapping, roughly fixed-size chunks so retrieval
// happens at passage granularity rather than whole-document granularity.

import { config } from "./config.js";

/**
 * Parse leading `--- ... ---` front-matter. Supports simple `key: value` lines.
 * @param {string} raw
 * @returns {{ meta: Record<string,string>, body: string }}
 */
export function parseFrontMatter(raw) {
  const meta = {};
  const match = /^---\s*\n([\s\S]*?)\n---\s*\n?/.exec(raw);
  if (!match) return { meta, body: raw };

  for (const line of match[1].split("\n")) {
    const idx = line.indexOf(":");
    if (idx === -1) continue;
    const key = line.slice(0, idx).trim();
    const value = line.slice(idx + 1).trim().replace(/^["']|["']$/g, "");
    if (key) meta[key] = value;
  }
  return { meta, body: raw.slice(match[0].length) };
}

/**
 * Split text into overlapping word-based chunks.
 * chunkSize / chunkOverlap are measured in words (a cheap token proxy).
 * @param {string} text
 * @param {number} [chunkSize]
 * @param {number} [overlap]
 * @returns {string[]}
 */
export function chunkText(text, chunkSize = config.chunkSize, overlap = config.chunkOverlap) {
  const words = text.split(/\s+/).filter(Boolean);
  if (words.length === 0) return [];
  if (words.length <= chunkSize) return [words.join(" ")];

  const step = Math.max(1, chunkSize - overlap);
  const chunks = [];
  for (let start = 0; start < words.length; start += step) {
    const slice = words.slice(start, start + chunkSize);
    if (slice.length === 0) break;
    chunks.push(slice.join(" "));
    if (start + chunkSize >= words.length) break;
  }
  return chunks;
}

/**
 * Turn a raw document into structured chunk records ready for the vector store.
 * @param {string} raw - full file contents
 * @param {string} fileName - source file name, used as a fallback title/id
 * @returns {Array<{ docId: string, title: string, category: string, chunkIndex: number, content: string }>}
 */
export function documentToChunks(raw, fileName) {
  const { meta, body } = parseFrontMatter(raw);
  const baseName = fileName.replace(/\.(md|markdown|txt)$/i, "");
  const docId = meta.id || baseName;
  const title = meta.title || deriveTitle(body) || baseName;
  const category = meta.category || "General";

  return chunkText(body).map((content, chunkIndex) => ({
    docId,
    title,
    category,
    chunkIndex,
    content: content.trim(),
  }));
}

/**
 * Fall back to the first markdown H1 as a title when front-matter is absent.
 * @param {string} body
 * @returns {string|null}
 */
function deriveTitle(body) {
  const h1 = /^#\s+(.+)$/m.exec(body);
  return h1 ? h1[1].trim() : null;
}
