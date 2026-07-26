// TF-IDF math utilities.
//
// We deliberately avoid neural embeddings so the whole retrieval stack runs
// with zero model downloads and zero latency. For a small, domain-specific
// document set this keyword-overlap approach retrieves the right chunks
// reliably and is fully transparent (you can inspect every weight).

const STOPWORDS = new Set([
  "the", "a", "an", "and", "or", "but", "if", "then", "else", "of", "to",
  "in", "on", "at", "for", "with", "by", "from", "as", "is", "are", "was",
  "were", "be", "been", "being", "this", "that", "these", "those", "it",
  "its", "into", "about", "you", "your", "we", "our", "i", "he", "she",
  "they", "them", "his", "her", "do", "does", "did", "so", "not", "no",
]);

/**
 * Split text into lowercase word tokens, dropping punctuation and stopwords.
 * @param {string} text
 * @returns {string[]}
 */
export function tokenize(text) {
  if (!text) return [];
  return text
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, " ")
    .split(/\s+/)
    .filter((tok) => tok.length > 1 && !STOPWORDS.has(tok));
}

/**
 * Raw term-frequency map for a piece of text.
 * @param {string} text
 * @returns {Map<string, number>}
 */
export function termFrequency(text) {
  const tf = new Map();
  for (const tok of tokenize(text)) {
    tf.set(tok, (tf.get(tok) || 0) + 1);
  }
  return tf;
}

/**
 * Build inverse-document-frequency weights over a corpus of term-frequency maps.
 * idf(t) = ln(1 + N / df(t))
 * @param {Array<Map<string, number>>} tfMaps
 * @returns {Map<string, number>}
 */
export function computeIdf(tfMaps) {
  const df = new Map();
  for (const tf of tfMaps) {
    for (const term of tf.keys()) {
      df.set(term, (df.get(term) || 0) + 1);
    }
  }
  const n = tfMaps.length || 1;
  const idf = new Map();
  for (const [term, count] of df) {
    idf.set(term, Math.log(1 + n / count));
  }
  return idf;
}

/**
 * Produce a TF-IDF weight vector (as a Map) from a term-frequency map.
 * Terms unseen in the corpus fall back to idf = 1 so query-only terms still count.
 * @param {Map<string, number>} tf
 * @param {Map<string, number>} idf
 * @returns {Map<string, number>}
 */
export function tfidfVector(tf, idf) {
  const vec = new Map();
  for (const [term, freq] of tf) {
    vec.set(term, freq * (idf.get(term) ?? 1));
  }
  return vec;
}

/**
 * Cosine similarity between two sparse vectors represented as Maps.
 * @param {Map<string, number>} a
 * @param {Map<string, number>} b
 * @returns {number} score in [0, 1]
 */
export function cosineSimilarity(a, b) {
  if (a.size === 0 || b.size === 0) return 0;
  // Iterate the smaller map for the dot product.
  const [small, large] = a.size <= b.size ? [a, b] : [b, a];
  let dot = 0;
  for (const [term, weight] of small) {
    const other = large.get(term);
    if (other !== undefined) dot += weight * other;
  }
  if (dot === 0) return 0;

  let magA = 0;
  for (const w of a.values()) magA += w * w;
  let magB = 0;
  for (const w of b.values()) magB += w * w;

  return dot / (Math.sqrt(magA) * Math.sqrt(magB));
}

/**
 * Cosine similarity between two dense numeric vectors (arrays), used for
 * neural embedding retrieval.
 * @param {number[]} a
 * @param {number[]} b
 * @returns {number} score in [-1, 1]
 */
export function cosineDense(a, b) {
  if (!a || !b || a.length === 0 || a.length !== b.length) return 0;
  let dot = 0;
  let magA = 0;
  let magB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    magA += a[i] * a[i];
    magB += b[i] * b[i];
  }
  if (magA === 0 || magB === 0) return 0;
  return dot / (Math.sqrt(magA) * Math.sqrt(magB));
}
