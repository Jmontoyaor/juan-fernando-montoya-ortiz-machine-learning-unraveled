// Manual end-to-end check (not part of the automated tests): runs agent_core.js from Node
// against a local Ollama server, embedding queries with the same model as the index.
//
//   ollama serve &            # in another terminal
//   node live_ollama.mjs [mode] [model] ["question"]
//   mode: classic | rag | agentic1 | agentic2 (default agentic2); model default qwen2.5:1.5b
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import { pipeline } from "@huggingface/transformers";

const here = path.dirname(fileURLToPath(import.meta.url));
const docs = path.resolve(here, "..", "..", "..", "docs", "mnist");
const Core = createRequire(import.meta.url)(path.join(docs, "agent_core.js"));
const sandbox = { window: {} };
vm.runInNewContext(fs.readFileSync(path.join(docs, "rag_data.js"), "utf8"), sandbox);
const rag = sandbox.window.RAG_DATA;

const [mode = "agentic2", model = "qwen2.5:1.5b", question = Core.EXAMPLE_QUERIES[0]] = process.argv.slice(2);
const OLLAMA = process.env.OLLAMA_HOST_URL || "http://localhost:11434";

const extractor = await pipeline("feature-extraction", rag.model, { dtype: rag.dtype });
const embed = async (t) => Float32Array.from((await extractor(t, { pooling: "mean", normalize: true })).data);
const chat = async (messages) => {
  const res = await fetch(OLLAMA + "/api/chat", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model, messages, stream: false, options: { temperature: 0.1 } }),
  });
  if (!res.ok) throw new Error("Ollama HTTP " + res.status);
  return (await res.json()).message.content;
};

const show = (s) => {
  const clip = (t, n = 400) => (t.length > n ? t.slice(0, n) + "…" : t);
  if (s.type === "llm") console.log(`\n[iter ${s.iteration}] MODEL: ${clip(s.text)}`);
  else if (s.type === "action") console.log(`ACTION: ${s.tool}("${s.query}")`);
  else if (s.type === "observation") console.log(`OBSERVATION (${s.tool}): pages ${(s.hits || []).map((h) => h.chunk.page + "@" + h.score.toFixed(3)).join(", ")}\n  ${clip(s.text, 300).replace(/\n/g, "\n  ")}`);
  else if (s.type === "invalid") console.log(`INVALID: ${s.reason}`);
  else if (s.type === "fallback" || s.type === "stopped") console.log(`${s.type.toUpperCase()}: ${s.text}`);
  else if (s.type === "draft") console.log(`DISCARDED DRAFT: ${clip(s.text)}`);
  else if (s.type === "grounded") console.log(`GROUNDED CALL: ${s.count} unique fragments`);
  else if (s.type === "final") console.log(`FINAL: ${s.text}`);
  else if (s.type === "info") console.log(`INFO: ${s.text}`);
};

console.log(`mode=${mode} model=${model}\nquestion: ${question}`);
const t0 = Date.now();
const res = await Core.runMode(mode, question, { index: Core.buildIndex(rag), embed, chat, onStep: show, promptStyle: Core.promptStyleFor(model) });
console.log(`\nstoppedBy=${res.stoppedBy} elapsed=${((Date.now() - t0) / 1000).toFixed(1)} s`);
