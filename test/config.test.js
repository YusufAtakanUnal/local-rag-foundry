import { test } from "node:test";
import assert from "node:assert/strict";
import path from "node:path";

import { config } from "../src/config.js";

test("config exposes sane retrieval defaults", () => {
  assert.equal(typeof config.chunkSize, "number");
  assert.ok(config.chunkSize > 0);
  assert.ok(config.chunkOverlap >= 0 && config.chunkOverlap < config.chunkSize);
  assert.ok(config.topK >= 1);
});

test("config exposes server + model settings", () => {
  assert.ok(config.port > 0 && config.port < 65536);
  assert.equal(typeof config.host, "string");
  assert.equal(typeof config.model, "string");
  assert.ok(config.model.length > 0);
  assert.ok(config.temperature >= 0 && config.temperature <= 2);
  assert.ok(config.maxTokens > 0);
});

test("paths are absolute and consistent", () => {
  assert.ok(path.isAbsolute(config.rootDir));
  assert.ok(path.isAbsolute(config.dbPath));
  assert.equal(path.dirname(config.dbPath), config.dataDir);
  assert.equal(path.basename(config.docsDir), "docs");
  assert.equal(path.basename(config.publicDir), "public");
});
