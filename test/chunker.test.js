import { test } from "node:test";
import assert from "node:assert/strict";

import { parseFrontMatter, chunkText, documentToChunks } from "../src/chunker.js";

test("parseFrontMatter extracts metadata and strips the block", () => {
  const raw = `---\ntitle: Leak Detection\ncategory: Safety\nid: S-1\n---\n# Body\ntext here`;
  const { meta, body } = parseFrontMatter(raw);
  assert.equal(meta.title, "Leak Detection");
  assert.equal(meta.category, "Safety");
  assert.equal(meta.id, "S-1");
  assert.ok(body.startsWith("# Body"));
});

test("parseFrontMatter returns raw body when no front-matter", () => {
  const { meta, body } = parseFrontMatter("# Just a title\nno meta");
  assert.deepEqual(meta, {});
  assert.ok(body.startsWith("# Just a title"));
});

test("chunkText produces overlapping chunks for long text", () => {
  const words = Array.from({ length: 500 }, (_, i) => `w${i}`).join(" ");
  const chunks = chunkText(words, 200, 25);
  assert.ok(chunks.length >= 3);
  // Overlap: last words of chunk 0 should reappear at the start of chunk 1.
  const first = chunks[0].split(" ");
  const second = chunks[1].split(" ");
  assert.equal(second[0], first[200 - 25]);
});

test("short text yields a single chunk", () => {
  assert.deepEqual(chunkText("only a few words", 200, 25), ["only a few words"]);
});

test("documentToChunks derives id/title from front-matter", () => {
  const raw = `---\ntitle: Valve Care\nid: MAINT-9\n---\nbody content`;
  const chunks = documentToChunks(raw, "whatever.md");
  assert.equal(chunks[0].docId, "MAINT-9");
  assert.equal(chunks[0].title, "Valve Care");
  assert.equal(chunks[0].chunkIndex, 0);
});

test("documentToChunks falls back to H1 title and filename id", () => {
  const chunks = documentToChunks("# Fallback Title\nsome body", "my-doc.md");
  assert.equal(chunks[0].docId, "my-doc");
  assert.equal(chunks[0].title, "Fallback Title");
});
