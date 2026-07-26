import { test } from "node:test";
import assert from "node:assert/strict";

import { stripReasoning } from "../src/foundryClient.js";

async function* fromChunks(chunks) {
  for (const c of chunks) yield c;
}

async function collect(gen) {
  let out = "";
  for await (const piece of gen) out += piece;
  return out;
}

test("passes through text with no reasoning block", async () => {
  const out = await collect(stripReasoning(fromChunks(["Hello ", "world."])));
  assert.equal(out, "Hello world.");
});

test("removes a whole <think> block in one chunk", async () => {
  const out = await collect(
    stripReasoning(fromChunks(["<think>reasoning here</think>Answer."]))
  );
  assert.equal(out, "Answer.");
});

test("removes a <think> block split across chunks", async () => {
  const out = await collect(
    stripReasoning(fromChunks(["<thi", "nk>secret ", "thoughts</thi", "nk>Final ", "answer"]))
  );
  assert.equal(out, "Final answer");
});

test("keeps text before the think block", async () => {
  const out = await collect(
    stripReasoning(fromChunks(["Intro ", "<think>x</think>", "body"]))
  );
  assert.equal(out, "Intro body");
});

test("token-by-token streaming still strips correctly", async () => {
  const text = "<think>abc</think>Result";
  const out = await collect(stripReasoning(fromChunks([...text])));
  assert.equal(out, "Result");
});
