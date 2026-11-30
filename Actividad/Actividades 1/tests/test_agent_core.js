// Run: node "Actividad/Actividades 1/tests/test_agent_core.js"
// Needs docs/mnist/rag_data.js (export_rag.py + agent_rag build) and agent_rag/node_modules (npm install)
// for the retrieval test, which embeds the query with the same model as the index.
"use strict";
const assert = require("assert");
const fs = require("fs");
const path = require("path");
const vm = require("vm");
const { pathToFileURL } = require("url");

const docs = path.resolve(__dirname, "..", "..", "..", "docs", "mnist");
const ragDir = path.resolve(__dirname, "..", "agent_rag");
const core = require(path.join(docs, "agent_core.js"));
const sandbox = { window: {} };
vm.runInNewContext(fs.readFileSync(path.join(docs, "rag_data.js"), "utf8"), sandbox);
const rag = sandbox.window.RAG_DATA;

let passed = 0;
const ok = (msg) => { passed++; console.log("ok - " + msg); };

(async () => {
  /* ---------------------------------------------------------- embeddings */
  {
    const dim = 8, n = 5, v = new Float32Array(n * dim);
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (let j = 0; j < dim; j++) { v[i * dim + j] = Math.sin(i * 7 + j * 3.1) ; s += v[i * dim + j] ** 2; }
      for (let j = 0; j < dim; j++) v[i * dim + j] /= Math.sqrt(s);
    }
    const enc = core.encodeEmbeddings(v, dim), dec = core.decodeEmbeddings(enc);
    assert.strictEqual(enc.count, n);
    assert.strictEqual(dec.length, v.length);
    let maxErr = 0;
    v.forEach((x, i) => { maxErr = Math.max(maxErr, Math.abs(x - dec[i])); });
    assert(maxErr <= 0.5 / 127 + 1e-6, "round-trip error " + maxErr);
    ok(`int8 embeddings round-trip (max error ${maxErr.toExponential(2)})`);
    assert.throws(() => core.decodeEmbeddings({ format: "float32", data: "" }));
    assert.throws(() => core.decodeEmbeddings({ format: "int8", scale: 127, dim: 4, count: 3, data: Buffer.from([1, 2]).toString("base64") }));
    ok("decodeEmbeddings rejects unknown formats and size mismatches");
  }

  /* ---------------------------------------------------------- generated data */
  const index = core.buildIndex(rag);
  assert.strictEqual(index.chunks.length, rag.embeddings.count);
  assert.strictEqual(index.dim, rag.dim);
  const perDoc = {};
  rag.chunks.forEach((c) => { perDoc[c.doc] = (perDoc[c.doc] || 0) + 1; assert(c.page >= 1 && c.text.length > 0); });
  assert(perDoc.circuitos > 0 && perDoc.dispositivos > 0);
  ok(`rag_data.js: ${rag.chunks.length} chunks (${JSON.stringify(perDoc)}), dim ${rag.dim}, model ${rag.model}`);

  /* ---------------------------------------------------------- retrieval with the real model */
  if (process.env.AGENT_TEST_SKIP_EMBED === "1") {
    console.log("SKIP - retrieval test (AGENT_TEST_SKIP_EMBED=1)");
  } else {
    const modPath = path.join(ragDir, "node_modules", "@huggingface", "transformers", "dist", "transformers.node.mjs");
    assert(fs.existsSync(modPath), "agent_rag/node_modules missing: run `npm install` in Actividad/Actividades 1/agent_rag");
    const { pipeline } = await import(pathToFileURL(modPath).href);
    const extractor = await pipeline("feature-extraction", rag.model, { dtype: rag.dtype });
    const embed = async (text) => Float32Array.from((await extractor(text, { pooling: "mean", normalize: true })).data);

    // Spanish questions against English books: the expected English term must show up in the top 4.
    const cases = [
      { query: core.EXAMPLE_QUERIES[0], doc: "circuitos", term: /Kirchhoff.s Voltage Law|KVL/i },
      { query: core.EXAMPLE_QUERIES[1], doc: "dispositivos", term: /forward.bias/i },
    ];
    for (const c of cases) {
      const vec = await embed(index.prefix.query + c.query);
      const hits = core.topK(index, vec, c.doc, 4);
      assert.strictEqual(hits.length, 4);
      assert(hits.every((h) => h.chunk.doc === c.doc));
      for (let i = 1; i < hits.length; i++) assert(hits[i - 1].score >= hits[i].score);
      assert(hits.some((h) => c.term.test(h.chunk.text)), `no ${c.term} chunk in top-4 of ${c.doc}: pages ${hits.map((h) => h.chunk.page)}`);
      ok(`retrieval: "${c.query}" -> top-4 of ${c.doc} contain ${c.term} (pages ${hits.map((h) => h.chunk.page).join(", ")})`);
      const both = core.topK(index, vec, core.TOOLS_ONE[0].docs, 4);
      assert(both.some((h) => h.chunk.doc === c.doc), "combined top-4 misses " + c.doc);
      console.log(`info - combined top-4 docs: ${both.map((h) => h.chunk.doc + ":" + h.chunk.page).join(", ")}`);
    }
    ok("combined retrieval over both volumes includes the right volume");

    // End to end through runMode with the real embedder and a fake LLM: the two-tool agent searches the devices volume.
    const qd = core.EXAMPLE_QUERIES[1];
    const replies = [JSON.stringify({ herramienta: "BUSCAR_EN_DISPOSITIVOS", consulta: "forward bias diode" }), JSON.stringify({ respuesta_final: "ok" })];
    const res = await core.runMode("agentic2", qd, { index, embed, chat: async () => replies.shift() });
    const obs = res.trace.find((s) => s.type === "observation");
    assert(obs.text.startsWith("[Dispositivos - pág "));
    assert(obs.hits.every((h) => h.chunk.doc === "dispositivos"));
    ok("runMode agentic2 routes BUSCAR_EN_DISPOSITIVOS to the dispositivos volume with real embeddings");
  }

  /* ---------------------------------------------------------- parseAction */
  const P = core.parseAction;
  assert.deepStrictEqual(P('{"herramienta": "A", "consulta": "x y"}'), { type: "tool", tool: "A", query: "x y" });
  assert.deepStrictEqual(P('{"respuesta_final": " hola "}'), { type: "final", answer: "hola" });
  assert.strictEqual(P('{"fuera_de_alcance": "x"}').type, "invalid");
  assert.deepStrictEqual(P('```json\n{"respuesta_final": "con cercas"}\n```'), { type: "final", answer: "con cercas" });
  assert.deepStrictEqual(P('Claro, voy a buscar.\n{"herramienta": "A", "consulta": "llave } dentro {"} fin'), { type: "tool", tool: "A", query: "llave } dentro {" });
  assert.deepStrictEqual(P('{"respuesta_final": "uno"} {"respuesta_final": "dos"}'), { type: "final", answer: "uno" });
  assert.deepStrictEqual(P('{"a": {"b": 1}} {"respuesta_final": "x"}').type, "invalid"); // first object wins and has no action
  ["", "sin json", "{rota", '{"herramienta": "A"}', "[1,2]", '{"respuesta_final": ""}', '{"x": 1}', null, undefined].forEach((t) => {
    assert.strictEqual(P(t).type, "invalid", "should be invalid: " + t);
  });
  assert.strictEqual(core.extractFirstJsonObject('texto {"a": "b\\"}"} más'), '{"a": "b\\"}"}');
  ok("parseAction: plain, fenced, prose around, braces in strings, first object, invalid cases");

  /* ---------------------------------------------------------- tool output format */
  const mini = { dim: 2, prefix: { query: "", passage: "" },
    chunks: [{ doc: "circuitos", page: 3, text: "alfa" }, { doc: "circuitos", page: 4, text: "beta" }, { doc: "dispositivos", page: 9, text: "gamma" }, { doc: "dispositivos", page: 10, text: "delta" }],
    vectors: Float32Array.from([1, 0, 0.6, 0.8, 0, 1, 0.8, 0.6]), norms: Float32Array.from([1, 1, 1, 1]) };
  const h1 = core.topK(mini, Float32Array.from([1, 0]), "circuitos", 4);
  assert.deepStrictEqual(h1.map((h) => h.chunk.text), ["alfa", "beta"]);
  const [t1] = core.TOOLS_ONE, [tc, td] = core.TOOLS_TWO;
  const all = core.topK(mini, Float32Array.from([1, 0]), t1.docs, 4);
  assert.deepStrictEqual(all.map((h) => h.chunk.text), ["alfa", "delta", "beta", "gamma"]);
  assert.strictEqual(core.formatToolOutput(t1, all.slice(0, 2)), "[Circuitos - pág 3] alfa\n\n[Dispositivos - pág 10] delta");
  assert.strictEqual(core.formatToolOutput(tc, h1), "[Circuitos - pág 3] alfa\n\n[Circuitos - pág 4] beta");
  const h3 = core.topK(mini, Float32Array.from([0, 1]), td.docs, 1);
  assert.strictEqual(core.formatToolOutput(td, h3), "[Dispositivos - pág 9] gamma");
  assert.throws(() => core.topK(mini, Float32Array.from([1, 0, 0]), "circuitos", 1));
  assert.deepStrictEqual(core.topK(mini, Float32Array.from([1, 0]), null, 10).length, 4);
  assert.deepStrictEqual(core.TOOLS_ONE.map((t) => t.name), ["BUSCAR_EN_CIRCUITOS_Y_DISPOSITIVOS"]);
  assert.deepStrictEqual(core.TOOLS_TWO.map((t) => t.name), ["BUSCAR_EN_CIRCUITOS", "BUSCAR_EN_DISPOSITIVOS"]);
  assert.deepStrictEqual(tc.docs, ["circuitos"]);
  assert.deepStrictEqual(td.docs, ["dispositivos"]);
  assert(/Kirchhoff/.test(tc.description) && /Ohm/.test(tc.description) && /diodos/.test(td.description) && /BJT/.test(td.description) && /operacionales/.test(td.description));
  ok("tool output strings ([Circuitos - pág N], [Dispositivos - pág N]), tool names, per-volume routing and descriptions");

  /* ---------------------------------------------------------- prompts */
  const sys = core.agentSystemPrompt(core.TOOLS_TWO);
  assert(sys.startsWith("Responde en español. Usa las herramientas cuando necesites información del documento."));
  assert(sys.includes("BUSCAR_EN_CIRCUITOS") && sys.includes("BUSCAR_EN_DISPOSITIVOS") && sys.includes("respuesta_final") && sys.includes("consulta"));
  for (const must of ["en español", "circuitos eléctricos y dispositivos electrónicos", "en inglés"]) {
    assert(core.SCOPE.includes(must) && sys.includes(must), "scope rule missing: " + must);
  }
  // The refusal sentence must not be in the agent prompts: Llama 3.2 1B copies it instead of answering or searching.
  assert(!sys.includes(core.REFUSAL) && !core.SCOPE.includes(core.REFUSAL));
  assert(/respuesta_final/.test(core.observationMessage("T", "x")) && !core.observationMessage("T", "x").includes(core.REFUSAL));
  const cl = core.classicMessages({ chunks: [{ doc: "dispositivos", text: "d0" }, ...Array.from({ length: 9 }, (_, i) => ({ doc: "circuitos", page: 1, text: "c" + i }))] }, "pregunta?");
  assert.strictEqual(cl.chunks.length, 4);
  assert.deepStrictEqual(cl.messages.map((m) => m.role), ["system", "user"]);
  assert.strictEqual(cl.messages[0].content, core.SCOPE);
  assert(cl.messages[1].content.includes("c0\n\nc1\n\nc2\n\nc3") && !cl.messages[1].content.includes("c4") && !cl.messages[1].content.includes("d0"));
  assert(cl.messages[1].content.includes("Pregunta: pregunta?") && cl.messages[1].content.includes(core.REFUSAL));
  ok("prompts: agent system prompt and scope rule, classic stuff prompt over the first 4 chunks of circuitos");

  /* ---------------------------------------------------------- per-model closing instruction */
  assert.strictEqual(core.promptStyleFor("Llama-3.2-1B-Instruct-q4f16_1-MLC"), "lenient");
  assert.strictEqual(core.promptStyleFor("llama3.2:1b"), "lenient");
  assert.strictEqual(core.promptStyleFor("qwen2.5:1.5b"), "explicit");
  assert.strictEqual(core.promptStyleFor(""), "explicit");
  const ex = core.stuffMessages([{ text: "t" }], "q?", "explicit")[1].content;
  const le = core.stuffMessages([{ text: "t" }], "q?", "lenient")[1].content;
  assert(ex.includes("Primero decide") && ex.includes(core.REFUSAL));
  assert(!le.includes("Primero decide") && le.endsWith(core.REFUSAL));
  assert.strictEqual(core.stuffMessages([{ text: "t" }], "q?")[1].content, ex);   // explicit is the default
  ok("prompts: explicit closing for Qwen (default), lenient closing for Llama");

  /* ---------------------------------------------------------- agent loop */
  const tools = core.TOOLS_ONE, TOOL = "BUSCAR_EN_CIRCUITOS_Y_DISPOSITIVOS";
  const mk = (index, doc, page, text) => ({ index, score: 0.5, chunk: { doc, page, text } });
  // Each query returns two fragments; "dup" shares one fragment with "flujo" (to check deduplication).
  const BANK = { flujo: [mk(1, "circuitos", 3, "alfa"), mk(2, "circuitos", 4, "beta")], dup: [mk(2, "circuitos", 4, "beta"), mk(3, "dispositivos", 9, "gamma")] };
  const search = async (tool, q) => {
    const hits = BANK[q] || [mk(tool.name === "BUSCAR_EN_DISPOSITIVOS" ? 8 : 7, "circuitos", 1, "directo " + tool.name)];
    return { text: hits.map((h) => tool.label(h.chunk) + " " + h.chunk.text).join("\n\n"), hits };
  };
  const act = (query, tool = TOOL) => JSON.stringify({ herramienta: tool, consulta: query });
  const fin = (text) => JSON.stringify({ respuesta_final: text });
  // Fake model: agent turns come from `script`; the grounded call (system prompt = SCOPE) is recorded and answered separately.
  const fake = (script) => {
    const grounded = [], agent = [];
    const chat = async (m) => {
      if (m[0].content === core.SCOPE) { grounded.push(m); return "  RESPUESTA FUNDAMENTADA  "; }
      agent.push(m.slice());
      return script.length ? script.shift() : '{"herramienta": "' + TOOL + '", "consulta": "otra vez"}';
    };
    return { chat, grounded, agent };
  };

  {
    const f = fake([act("flujo"), "```json\n" + fin("BORRADOR del agente") + "\n```"]), steps = [];
    const res = await core.runAgent({ question: "q", tools, search, chat: f.chat, onStep: (s) => steps.push(s.type) });
    assert.strictEqual(res.answer, "RESPUESTA FUNDAMENTADA");
    assert.notStrictEqual(res.answer, "BORRADOR del agente");
    assert.strictEqual(res.draft, "BORRADOR del agente");
    assert.strictEqual(res.stoppedBy, "final");
    assert.deepStrictEqual(res.trace.map((s) => s.type), ["llm", "action", "observation", "llm", "draft", "grounded", "final"]);
    assert.deepStrictEqual(steps, res.trace.map((s) => s.type));
    assert.strictEqual(res.trace[4].text, "BORRADOR del agente");
    assert.strictEqual(f.grounded.length, 1);
    assert.deepStrictEqual(f.agent[1].map((m) => m.role), ["system", "user", "assistant", "user"]);
    const g = f.grounded[0];
    assert.strictEqual(g[0].content, core.SCOPE);                      // the same strict prompt as RAG
    assert.deepStrictEqual(g, core.stuffMessages(BANK.flujo.map((h) => h.chunk), "q"));
    assert(g[1].content.includes(core.REFUSAL) && !g[1].content.includes("BORRADOR"));
    assert.strictEqual(res.trace[5].count, 2);
    ok("agent loop: the answer comes from a separate grounded call with the RAG prompt; the draft stays in the trace");
  }
  {
    // Fragments from several tool calls are all passed, without duplicates.
    const f = fake([act("flujo"), act("dup"), fin("borrador")]);
    const res = await core.runAgent({ question: "q", tools, search, chat: f.chat });
    assert.strictEqual(f.grounded.length, 1);
    const ctx = f.grounded[0][1].content;
    for (const t of ["alfa", "beta", "gamma"]) assert.strictEqual(ctx.split(t).length - 1, 1, t + " should appear exactly once");
    assert.strictEqual(res.trace.find((s) => s.type === "grounded").count, 3);
    ok("agent loop: grounded call receives every retrieved fragment, deduplicated");
  }
  {
    // Answer before any search: rejected once; a later search + answer is still grounded, and the memory draft is only traced.
    const f = fake([fin("de memoria"), act("flujo"), fin("con fuentes")]);
    const res = await core.runAgent({ question: "q", tools, search, chat: f.chat });
    assert.strictEqual(res.answer, "RESPUESTA FUNDAMENTADA");
    assert(/sin buscar/.test(res.trace.find((s) => s.type === "invalid").reason));
    assert(/no puedes responder de memoria/.test(f.agent[1][f.agent[1].length - 1].content));
    const drafts = res.trace.filter((s) => s.type === "draft").map((s) => s.text);
    assert.deepStrictEqual(drafts, ["de memoria", "con fuentes"]);
    assert(!f.grounded[0][1].content.includes("de memoria"));
    ok("agent loop: an answer given before any search is rejected, traced as a draft, and never returned");
  }
  {
    // No tool call at all: the guard's direct retrieval over all tools supplies the fragments.
    const f = fake([fin("de memoria 1"), "texto libre sin JSON"]), calls = [];
    const res = await core.runAgent({ question: "capital?", tools: core.TOOLS_TWO, chat: f.chat,
      search: async (tool, q) => { calls.push([tool.name, q]); return search(tool, q); } });
    assert.strictEqual(res.stoppedBy, "fallback");
    assert.strictEqual(res.answer, "RESPUESTA FUNDAMENTADA");
    assert.deepStrictEqual(calls, [["BUSCAR_EN_CIRCUITOS", "capital?"], ["BUSCAR_EN_DISPOSITIVOS", "capital?"]]);
    assert.deepStrictEqual(res.trace.map((s) => s.type), ["llm", "draft", "invalid", "llm", "invalid", "fallback", "observation", "observation", "grounded", "final"]);
    const ctx = f.grounded[0][1].content;
    assert(ctx.includes("directo BUSCAR_EN_CIRCUITOS") && ctx.includes("directo BUSCAR_EN_DISPOSITIVOS") && ctx.includes("Pregunta: capital?"));
    assert(!ctx.includes("de memoria"));
    ok("agent loop: no tool call -> direct retrieval over both volumes feeds the grounded answer");
  }
  {
    // Iteration limit: the loop stops after 4 agent turns, then the grounded call answers from what was retrieved.
    const f = fake([]);
    const res = await core.runAgent({ question: "q", tools, search, chat: f.chat });
    assert.strictEqual(f.agent.length, core.MAX_ITERATIONS);
    assert.strictEqual(res.stoppedBy, "max_iterations");
    assert.strictEqual(res.draft, null);
    assert.strictEqual(res.trace.filter((s) => s.type === "action").length, 4);
    assert.deepStrictEqual(res.trace.slice(-3).map((s) => s.type), ["stopped", "grounded", "final"]);
    assert.strictEqual(res.answer, "RESPUESTA FUNDAMENTADA");
    ok("agent loop stops after 4 iterations, then the grounded call produces the answer");
  }
  {
    const f = fake(["no sé", act("flujo"), fin("ya")]);
    const res = await core.runAgent({ question: "q", tools, search, chat: f.chat });
    assert.deepStrictEqual(res.trace.map((s) => s.type), ["llm", "invalid", "llm", "action", "observation", "llm", "draft", "grounded", "final"]);
    ok("agent loop: one invalid reply is corrected and recovers");
  }
  {
    const f = fake([act("flujo"), "basura", "más basura"]);
    const res = await core.runAgent({ question: "q", tools, search, chat: f.chat });
    assert.strictEqual(res.stoppedBy, "fallback");
    assert.strictEqual(res.answer, "RESPUESTA FUNDAMENTADA");
    assert(res.trace.some((s) => s.type === "fallback"));
    assert(f.grounded[0][1].content.includes("alfa"));   // uses the fragments retrieved before the failure
    assert.strictEqual(res.trace.filter((s) => s.type === "observation").length, 1);  // no extra direct retrieval
    ok("agent loop: invalid output after a tool call is grounded on the fragments already retrieved");
  }
  {
    const f = fake(['{"herramienta": "INVENTADA", "consulta": "x"}', act("flujo"), fin("bien")]);
    const res = await core.runAgent({ question: "q", tools, search, chat: f.chat });
    assert.strictEqual(res.trace[1].type, "invalid");
    assert(/unknown tool/.test(res.trace[1].reason));
    assert.strictEqual(res.answer, "RESPUESTA FUNDAMENTADA");
    ok("agent loop: unknown tool names are rejected as invalid");
  }

  /* ---------------------------------------------------------- Ollama helpers used by the page */
  {
    const cls = core.classifyOllamaProbe;
    assert.strictEqual(cls({ reachable: false, corsOk: false, status: null, models: [] }).state, "not_running");
    assert.strictEqual(cls(null).state, "not_running");
    assert.strictEqual(cls({ reachable: true, corsOk: false, status: null, models: [] }).state, "blocked");       // running, CORS/403
    const bad = cls({ reachable: true, corsOk: true, status: 500, models: [] });
    assert.deepStrictEqual([bad.state, bad.status], ["http_error", 500]);
    assert.strictEqual(cls({ reachable: true, corsOk: true, status: 200, models: ["nomic-embed-text:latest"] }).state, "no_chat_model");
    assert.strictEqual(cls({ reachable: true, corsOk: true, status: 200, models: [] }).state, "no_chat_model");
    const good = cls({ reachable: true, corsOk: true, status: 200, models: ["nomic-embed-text:latest", "llama3.2:1b", "qwen2.5:1.5b"] });
    assert.deepStrictEqual([good.state, good.models], ["ok", ["llama3.2:1b", "qwen2.5:1.5b"]]);
    assert.strictEqual(core.pickDefaultModel(good.models), "qwen2.5:1.5b");
    assert.strictEqual(core.pickDefaultModel(["llama3.2:1b", "mistral"]), "llama3.2:1b");
    assert.strictEqual(core.pickDefaultModel(["mistral"]), "mistral");
    assert.strictEqual(core.pickDefaultModel([]), "");
    const c = core.ollamaCommands();
    for (const origin of ["https://jmontoyaor.github.io", "http://localhost:*", "http://127.0.0.1:*"]) assert(c.unix.includes(origin) && c.windows.includes(origin));
    assert(c.unix.startsWith("OLLAMA_ORIGINS=") && c.unix.endsWith(" ollama serve"));
    assert(c.windows.startsWith("$env:OLLAMA_ORIGINS=") && c.windows.endsWith("; ollama serve"));
    assert.strictEqual(c.pull, "ollama pull qwen2.5:1.5b");
    assert.strictEqual(core.formatSize(137), "137 MB");
    assert.strictEqual(core.formatSize(705), "705 MB");
    assert.strictEqual(core.formatSize(1129), "1.1 GB");
    ok("Ollama helpers: probe classification (not running / CORS blocked / HTTP error / no chat model / ok), model choice, commands, sizes");
  }

  /* ---------------------------------------------------------- modes */
  {
    const embed = async () => Float32Array.from([1, 0]);
    const sent = [];
    const chat = async (m) => { sent.push(m); return "  respuesta  "; };
    const r = await core.runMode("rag", "q?", { index: mini, embed, chat });
    assert.strictEqual(r.answer, "respuesta");
    assert(sent[0][1].content.includes("alfa\n\ndelta\n\nbeta\n\ngamma"));  // both volumes, k = 4
    assert.strictEqual(sent[0][0].role, "system");
    assert.strictEqual(r.trace[0].text, "[Circuitos - pág 3] alfa\n\n[Dispositivos - pág 10] delta\n\n[Circuitos - pág 4] beta\n\n[Dispositivos - pág 9] gamma");
    const c = await core.runMode("classic", "q?", { index: mini, embed, chat });
    assert.strictEqual(c.trace[0].type, "info");
    await assert.rejects(core.runMode("nope", "q", { index: mini, embed, chat }), /Unknown mode/);
    ok("runMode: rag retrieves over both volumes; classic skips retrieval; unknown mode rejected");
  }

  console.log(`\n${passed} test groups passed`);
})().catch((e) => { console.error(e); process.exit(1); });
