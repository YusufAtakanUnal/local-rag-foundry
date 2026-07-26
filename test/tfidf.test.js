import { test } from "node:test";
import assert from "node:assert/strict";

import {
  tokenize,
  termFrequency,
  computeIdf,
  tfidfVector,
  cosineSimilarity,
  cosineDense,
} from "../src/tfidf.js";

test("tokenize lowercases, strips punctuation and stopwords", () => {
  const toks = tokenize("The Gas leak, detected! at valve.");
  assert.deepEqual(toks, ["gas", "leak", "detected", "valve"]);
});

test("termFrequency counts repeated terms", () => {
  const tf = termFrequency("gas gas leak");
  assert.equal(tf.get("gas"), 2);
  assert.equal(tf.get("leak"), 1);
});

test("cosineSimilarity is 1 for identical vectors and 0 for disjoint", () => {
  const a = termFrequency("gas leak detection");
  const b = termFrequency("gas leak detection");
  assert.ok(Math.abs(cosineSimilarity(a, b) - 1) < 1e-9);

  const c = termFrequency("valve grease lubrication");
  assert.equal(cosineSimilarity(a, c), 0);
});

test("idf down-weights common terms", () => {
  const corpus = [
    termFrequency("gas leak"),
    termFrequency("gas valve"),
    termFrequency("gas pressure"),
  ];
  const idf = computeIdf(corpus);
  // "gas" appears in every doc, so it must have a lower idf than "leak".
  assert.ok(idf.get("gas") < idf.get("leak"));
});

test("tfidfVector applies idf weighting", () => {
  const idf = new Map([["gas", 0.5], ["leak", 2]]);
  const vec = tfidfVector(termFrequency("gas leak leak"), idf);
  assert.equal(vec.get("gas"), 0.5); // 1 * 0.5
  assert.equal(vec.get("leak"), 4); // 2 * 2
});

test("cosineDense: identical=1, orthogonal=0, mismatched length=0", () => {
  assert.ok(Math.abs(cosineDense([1, 2, 3], [1, 2, 3]) - 1) < 1e-9);
  assert.equal(cosineDense([1, 0], [0, 1]), 0);
  assert.equal(cosineDense([1, 2, 3], [1, 2]), 0);
  assert.ok(cosineDense([1, 1, 0], [1, 0, 0]) > 0);
});
