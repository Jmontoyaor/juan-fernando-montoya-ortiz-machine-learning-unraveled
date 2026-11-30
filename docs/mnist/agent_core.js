/*
 * Core logic of the "Agentes (RAG)" page: retrieval, tools, prompts and the agent loop.
 * Pure functions, no DOM and no network: the language model and the query embedder are
 * injected (chat(messages) and embed(text)), so the same code runs in the browser
 * (window.AgentCore) and in Node (module.exports) for tests.
 *
 * Embedding format (rag_data.js -> RAG_DATA.embeddings):
 *   { format: "int8", scale: 127, dim, count, data: base64 }
 *   One row per chunk, row-major, L2-normalised vectors quantised as round(v * 127).
 *   Decoding divides by scale, so the cosine error is below 1e-2 per component pair.
 *
 * Corpus: "Lessons In Electric Circuits" by Tony R. Kuphaldt (CC BY 4.0), English text:
 *   circuitos     - Vol. I, DC
 *   dispositivos  - Vol. III, Semiconductors
 * Modes (structure follows the class notebook Agentes_local_TAM):
 *   classic   - "stuff" chain over the first 4 chunks of `circuitos` (no retrieval)
 *   rag       - top-4 chunks over both volumes by cosine similarity, "stuff" chain
 *   agentic1  - tool-calling agent with one tool over both volumes
 *   agentic2  - tool-calling agent with two tools (one per volume)
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.AgentCore = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  var TOP_K = 4;
  var MAX_ITERATIONS = 4;
  var CLASSIC_CHUNKS = 4;
  var BOTH = ["circuitos", "dispositivos"];
  var DOC_LABELS = { circuitos: "Circuitos", dispositivos: "Dispositivos" };

  /* Scope rule shared by every mode. Small models (Llama 3.2 1B) copy a refusal sentence that is stated as a hard rule,
   * even when the fragments answer the question, so the system prompt only sets the topic and the language, and the
   * refusal appears once, at the end of the user turn, as the exception for unrelated questions. */
  var REFUSAL = "No encuentro la respuesta en los libros de circuitos y dispositivos.";
  var SCOPE = "Eres un asistente de circuitos eléctricos y dispositivos electrónicos. " +
    "Responde en español con base en los fragmentos (en inglés) que te da el usuario.";
  /* The notebook's agent instruction plus the topic; the refusal is left to the grounded call. */
  var AGENT_SYSTEM = "Responde en español. Usa las herramientas cuando necesites información del documento. " +
    "Trabajas solo con preguntas de circuitos eléctricos y dispositivos electrónicos; los libros están en inglés.";
  var STOP_MESSAGE = "Agente detenido: se alcanzó el límite de iteraciones sin una respuesta final.";

  function pageLabel(chunk) { return "[" + DOC_LABELS[chunk.doc] + " - pág " + chunk.page + "]"; }

  /* Tool definitions: one tool over both volumes, or one tool per volume (descriptions follow each book's table of contents). */
  var TOOLS_ONE = [{
    name: "BUSCAR_EN_CIRCUITOS_Y_DISPOSITIVOS",
    description: "Busca en los dos libros: el Volumen I (circuitos de corriente continua) y el Volumen III (semiconductores) " +
      "de Lessons In Electric Circuits. Sirve para definiciones y explicaciones sobre circuitos eléctricos y dispositivos electrónicos.",
    docs: BOTH,
    label: pageLabel
  }];
  var TOOLS_TWO = [
    {
      name: "BUSCAR_EN_CIRCUITOS",
      description: "Usa esta herramienta para buscar en el Volumen I (CC) de Lessons In Electric Circuits: " +
        "conceptos básicos de electricidad, ley de Ohm y potencia, circuitos serie y paralelo, divisores de voltaje y de corriente, " +
        "leyes de Kirchhoff, análisis de redes (corrientes de rama, mallas, nodos, Thevenin, Norton, superposición), " +
        "instrumentos de medida, baterías, capacitores e inductores.",
      docs: ["circuitos"],
      label: pageLabel
    },
    {
      name: "BUSCAR_EN_DISPOSITIVOS",
      description: "Usa esta herramienta para buscar en el Volumen III (semiconductores) de Lessons In Electric Circuits: " +
        "amplificadores y decibeles, teoría de estado sólido, uniones P-N, diodos y rectificadores, diodos Zener, " +
        "transistores bipolares (BJT), transistores de efecto de campo (JFET, IGFET) y IGBT, tiristores (SCR, TRIAC) " +
        "y amplificadores operacionales.",
      docs: ["dispositivos"],
      label: pageLabel
    }
  ];

  /* Spanish questions that the books answer (checked by retrieval). The last one is deliberately out of scope. */
  var EXAMPLE_QUERIES = [
    "¿Qué establece la ley de voltaje de Kirchhoff?",
    "¿Qué le pasa a un diodo cuando está polarizado en directa?",
    "¿Cuál es la capital de Francia?"
  ];

  /* ------------------------------------------------------------------ Ollama helpers (pure, used by the page) */

  var OLLAMA_RECOMMENDED = ["qwen2.5:1.5b", "llama3.2:1b"];
  var OLLAMA_ORIGINS_VALUE = "https://jmontoyaor.github.io,http://localhost:*,http://127.0.0.1:*";

  /* Embedding-only models cannot chat: keep them out of the model list. */
  function chatModels(names) {
    return (names || []).filter(function (n) { return !/embed/i.test(n); });
  }

  function pickDefaultModel(names) {
    for (var i = 0; i < OLLAMA_RECOMMENDED.length; i++) if (names.indexOf(OLLAMA_RECOMMENDED[i]) !== -1) return OLLAMA_RECOMMENDED[i];
    return names.length ? names[0] : "";
  }

  /*
   * The browser hides why a request failed (refused connection and CORS/403 are both a TypeError), so the page
   * probes twice: a no-cors request (resolves whenever something answers, even with 403) and a normal one.
   * probe: { reachable, corsOk, status, models }.
   * Returns { state: "not_running" | "blocked" | "http_error" | "no_chat_model" | "ok", models: [chat models] }.
   */
  function classifyOllamaProbe(probe) {
    if (!probe || !probe.reachable) return { state: "not_running", models: [] };
    if (!probe.corsOk) return { state: "blocked", models: [] };
    if (probe.status !== 200) return { state: "http_error", status: probe.status, models: [] };
    var models = chatModels(probe.models);
    return { state: models.length ? "ok" : "no_chat_model", models: models };
  }

  function ollamaCommands() {
    return {
      unix: "OLLAMA_ORIGINS=\"" + OLLAMA_ORIGINS_VALUE + "\" ollama serve",
      windows: "$env:OLLAMA_ORIGINS=\"" + OLLAMA_ORIGINS_VALUE + "\"; ollama serve",
      pull: "ollama pull " + OLLAMA_RECOMMENDED[0]
    };
  }

  function formatSize(mb) { return mb >= 1000 ? (mb / 1000).toFixed(1) + " GB" : Math.round(mb) + " MB"; }

  /* ------------------------------------------------------------------ embeddings */

  function bytesFromBase64(text) {
    if (typeof Buffer !== "undefined") return Uint8Array.from(Buffer.from(text, "base64"));
    var bin = atob(text), bytes = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return bytes;
  }

  function base64FromBytes(bytes) {
    if (typeof Buffer !== "undefined") return Buffer.from(bytes).toString("base64");
    var s = "";
    for (var i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
    return btoa(s);
  }

  /* vectors: Float32Array(count * dim), rows already L2-normalised. */
  function encodeEmbeddings(vectors, dim) {
    var scale = 127, q = new Int8Array(vectors.length);
    for (var i = 0; i < vectors.length; i++) {
      var v = Math.round(vectors[i] * scale);
      q[i] = v > 127 ? 127 : v < -127 ? -127 : v;
    }
    return { format: "int8", scale: scale, dim: dim, count: vectors.length / dim,
             data: base64FromBytes(new Uint8Array(q.buffer, q.byteOffset, q.byteLength)) };
  }

  function decodeEmbeddings(emb) {
    if (!emb || emb.format !== "int8") throw new Error("Unsupported embeddings format");
    var raw = bytesFromBase64(emb.data), q = new Int8Array(raw.buffer, raw.byteOffset, raw.length);
    if (q.length !== emb.dim * emb.count) throw new Error("Embeddings size mismatch: " + q.length + " != " + emb.dim * emb.count);
    var out = new Float32Array(q.length);
    for (var i = 0; i < q.length; i++) out[i] = q[i] / emb.scale;
    return out;
  }

  /* Builds the searchable index from RAG_DATA. */
  function buildIndex(rag) {
    var dim = rag.embeddings.dim, vectors = decodeEmbeddings(rag.embeddings), n = rag.chunks.length;
    if (vectors.length !== n * dim) throw new Error("Chunk and embedding counts differ");
    var norms = new Float32Array(n);
    for (var i = 0; i < n; i++) {
      var s = 0;
      for (var j = 0; j < dim; j++) { var v = vectors[i * dim + j]; s += v * v; }
      norms[i] = Math.sqrt(s) || 1;
    }
    return { dim: dim, chunks: rag.chunks, vectors: vectors, norms: norms, prefix: rag.prefix || { query: "", passage: "" } };
  }

  /* ------------------------------------------------------------------ retrieval */

  /* Top-k chunks by cosine similarity. docs: a doc id, an array of ids or null (all). Returns [{index, score, chunk}]. */
  function topK(index, queryVec, docs, k) {
    var allowed = docs == null ? null : [].concat(docs);
    k = k == null ? TOP_K : k;
    if (queryVec.length !== index.dim) throw new Error("Query dimension " + queryVec.length + " != " + index.dim);
    var qn = 0, j;
    for (j = 0; j < index.dim; j++) qn += queryVec[j] * queryVec[j];
    qn = Math.sqrt(qn) || 1;
    var scored = [];
    for (var i = 0; i < index.chunks.length; i++) {
      if (allowed && allowed.indexOf(index.chunks[i].doc) === -1) continue;
      var dot = 0, base = i * index.dim;
      for (j = 0; j < index.dim; j++) dot += queryVec[j] * index.vectors[base + j];
      scored.push({ index: i, score: dot / (qn * index.norms[i]), chunk: index.chunks[i] });
    }
    scored.sort(function (a, b) { return b.score - a.score || a.index - b.index; });
    return scored.slice(0, k);
  }

  /* Same shape as the notebook: "<label> <text>" blocks joined by a blank line, e.g. "[Circuitos - pág 12] ...". */
  function formatToolOutput(tool, hits) {
    return hits.map(function (h) { return tool.label(h.chunk) + " " + h.chunk.text; }).join("\n\n");
  }

  function findTool(tools, name) {
    var wanted = String(name || "").trim().toLowerCase();
    for (var i = 0; i < tools.length; i++) if (tools[i].name.toLowerCase() === wanted) return tools[i];
    return null;
  }

  /* ------------------------------------------------------------------ prompts */

  /* "Stuff" chain: all fragments concatenated (blank line between them) into the prompt, plus the scope rule. */
  /* The closing instruction is calibrated per model (measured on 4 in-scope + 3 out-of-scope questions with Ollama):
   * "explicit" asks the model to decide the topic first (Qwen2.5 1.5B: 7/7); Llama 3.2 1B mislabels topics with it
   * (3/7), so it gets "lenient", which only names the refusal as the exception for unrelated fragments. */
  var CLOSINGS = {
    explicit: function () {
      return "Primero decide si la pregunta es sobre circuitos eléctricos o dispositivos electrónicos.\n" +
        "- Si NO lo es (por ejemplo geografía, deportes, cocina o historia), responde solo: " + REFUSAL + "\n" +
        "- Si lo es, responde en español en 2 o 3 frases usando la información de los fragmentos.";
    },
    lenient: function () {
      return "Responde en español en 2 o 3 frases usando la información de los fragmentos. " +
        "Solo si los fragmentos no tienen nada que ver con la pregunta, responde: " + REFUSAL;
    }
  };

  function promptStyleFor(modelId) { return /llama/i.test(String(modelId || "")) ? "lenient" : "explicit"; }

  function stuffMessages(contextChunks, question, style) {
    var context = contextChunks.map(function (c) { return c.text; }).join("\n\n");
    return [
      { role: "system", content: SCOPE },
      { role: "user", content: "Fragmentos:\n" + context + "\n\nPregunta: " + question + "\n\n" + (CLOSINGS[style] || CLOSINGS.explicit)() }
    ];
  }

  function classicMessages(index, question, style) {
    var chunks = index.chunks.filter(function (c) { return c.doc === "circuitos"; }).slice(0, CLASSIC_CHUNKS);
    return { messages: stuffMessages(chunks, question, style), chunks: chunks };
  }

  function ragMessages(hits, question, style) {
    return stuffMessages(hits.map(function (h) { return h.chunk; }), question, style);
  }

  /* The notebook relies on native tool calling; small local models are driven here with a strict JSON protocol. */
  function agentSystemPrompt(tools) {
    var list = tools.map(function (t) { return "- " + t.name + ": " + t.description; }).join("\n");
    return AGENT_SYSTEM + "\n\nHerramientas disponibles:\n" + list +
      "\n\nResponde SIEMPRE con UN solo objeto JSON y nada más. Elige UNA de estas dos formas, nunca ambas:\n" +
      "- Para buscar: {\"herramienta\": \"NOMBRE_DE_LA_HERRAMIENTA\", \"consulta\": \"texto a buscar, en inglés\"}\n" +
      "- Para responder: {\"respuesta_final\": \"tu respuesta en español\"}\n" +
      "Los libros están en inglés: escribe la consulta en inglés. " +
      "No respondas de memoria: si la pregunta es de circuitos o dispositivos, busca primero y responde solo cuando tengas los fragmentos.";
  }

  function observationMessage(toolName, output, question) {
    return "Fragmentos de " + toolName + ":\n" + output + (question ? "\n\nPregunta: " + question : "") +
      "\n\nSi estos fragmentos responden la pregunta, responde en español con {\"respuesta_final\": \"...\"}. " +
      "Si te falta información, usa otra herramienta. Responde solo con un objeto JSON.";
  }

  var NO_SEARCH = "Todavía no has buscado en los libros y no puedes responder de memoria. " +
    "Usa ahora una herramienta, con la consulta en inglés: {\"herramienta\": \"NOMBRE_DE_LA_HERRAMIENTA\", \"consulta\": \"texto a buscar\"}.";
  var CORRECTION = "Tu respuesta anterior no era un objeto JSON válido. Responde solo con un objeto JSON: " +
    "{\"herramienta\": \"...\", \"consulta\": \"...\"} o {\"respuesta_final\": \"...\"}.";

  /* ------------------------------------------------------------------ action parsing */

  /* First balanced {...} in the text, string- and escape-aware. Returns the substring or null. */
  function extractFirstJsonObject(text) {
    var s = String(text == null ? "" : text);
    for (var start = s.indexOf("{"); start !== -1; start = s.indexOf("{", start + 1)) {
      var depth = 0, inStr = false, esc = false;
      for (var i = start; i < s.length; i++) {
        var ch = s[i];
        if (inStr) {
          if (esc) esc = false;
          else if (ch === "\\") esc = true;
          else if (ch === "\"") inStr = false;
        } else if (ch === "\"") inStr = true;
        else if (ch === "{") depth++;
        else if (ch === "}") {
          depth--;
          if (depth === 0) {
            var candidate = s.slice(start, i + 1);
            try { JSON.parse(candidate); return candidate; } catch (e) { break; }
          }
        }
      }
    }
    return null;
  }

  /* Returns {type: "tool", tool, query} | {type: "final", answer} | {type: "invalid", reason}. */
  function parseAction(text) {
    var raw = extractFirstJsonObject(String(text == null ? "" : text).replace(/```[a-zA-Z]*/g, " "));
    if (raw === null) return { type: "invalid", reason: "no JSON object found" };
    var obj;
    try { obj = JSON.parse(raw); } catch (e) { return { type: "invalid", reason: "malformed JSON" }; }
    if (obj === null || typeof obj !== "object" || Array.isArray(obj)) return { type: "invalid", reason: "JSON is not an object" };
    if (typeof obj.respuesta_final === "string" && obj.respuesta_final.trim()) return { type: "final", answer: obj.respuesta_final.trim() };
    if (typeof obj.herramienta === "string" && obj.herramienta.trim()) {
      var q = obj.consulta;
      if (typeof q !== "string" || !q.trim()) return { type: "invalid", reason: "missing consulta" };
      return { type: "tool", tool: obj.herramienta.trim(), query: q.trim() };
    }
    return { type: "invalid", reason: "missing herramienta or respuesta_final" };
  }

  /* ------------------------------------------------------------------ agent loop */

  function hitKey(h) { return h.index != null ? "i" + h.index : h.chunk.doc + "|" + h.chunk.page + "|" + h.chunk.text; }

  /*
   * The loop only decides which tool and query to run. The answer shown to the user is always produced by a
   * separate grounded call (same strict prompt as the RAG mode) over all fragments retrieved by the tool calls,
   * deduplicated. Without any tool call, a direct retrieval over all tools' volumes supplies the fragments.
   * The agent's own draft answer is kept only in the trace (step "draft", discarded).
   *
   * opts: { question, tools, search(tool, query) -> Promise<{text, hits}>,
   *         chat(messages) -> Promise<string>, maxIterations, onStep(step) }
   * Every chat call counts as one iteration (the grounded call is extra). Trace step types:
   *   llm, action, observation, invalid, draft, fallback, stopped, grounded, final
   * Result: { answer, trace, stoppedBy: "final" | "max_iterations" | "fallback", draft, iterations }.
   */
  async function runAgent(opts) {
    var tools = opts.tools, max = opts.maxIterations || MAX_ITERATIONS, trace = [];
    var messages = [{ role: "system", content: agentSystemPrompt(tools) }, { role: "user", content: opts.question }];
    var observations = 0, invalidInRow = 0, collected = [], seen = {}, draft = null;
    function push(step) { trace.push(step); if (opts.onStep) opts.onStep(step); }
    function collect(hits) {
      (hits || []).forEach(function (h) { var k = hitKey(h); if (!seen[k]) { seen[k] = true; collected.push(h); } });
    }

    async function finish(stoppedBy, iteration) {
      if (draft !== null) push({ type: "draft", iteration: iteration, text: draft });
      if (!collected.length) {
        push({ type: "fallback", text: "El agente no hizo ninguna búsqueda válida; se hace una recuperación directa en todos los volúmenes." });
        for (var i = 0; i < tools.length; i++) {
          var found = await opts.search(tools[i], opts.question);
          push({ type: "observation", tool: tools[i].name, text: found.text, hits: found.hits || [] });
          collect(found.hits);
        }
      }
      var chunks = collected.map(function (h) { return h.chunk; });
      var answer = String(await opts.chat(stuffMessages(chunks, opts.question, opts.promptStyle))).trim();
      push({ type: "grounded", count: chunks.length, text: answer });
      push({ type: "final", iteration: iteration, text: answer });
      return { answer: answer, trace: trace, stoppedBy: stoppedBy, draft: draft, iterations: iteration };
    }

    for (var iteration = 1; iteration <= max; iteration++) {
      var raw = String(await opts.chat(messages));
      push({ type: "llm", iteration: iteration, text: raw });
      var action = parseAction(raw);

      /* Small models answer from memory: a draft is accepted only after at least one search. */
      var correction = CORRECTION;
      if (action.type === "final" && observations === 0) {
        action = { type: "invalid", reason: "respondió sin buscar en los libros" };
        correction = NO_SEARCH;
        draft = null;
        push({ type: "draft", iteration: iteration, text: parseAction(raw).answer });
      }

      if (action.type === "final") {
        draft = action.answer;
        return await finish("final", iteration);
      }

      if (action.type === "tool") {
        var tool = findTool(tools, action.tool);
        if (!tool) {
          action = { type: "invalid", reason: "unknown tool: " + action.tool };
        } else {
          invalidInRow = 0;
          push({ type: "action", iteration: iteration, tool: tool.name, query: action.query });
          var found = await opts.search(tool, action.query);
          observations++;
          collect(found.hits);
          push({ type: "observation", iteration: iteration, tool: tool.name, text: found.text, hits: found.hits || [] });
          messages.push({ role: "assistant", content: raw });
          messages.push({ role: "user", content: observationMessage(tool.name, found.text, opts.question) });
          continue;
        }
      }

      /* invalid output */
      invalidInRow++;
      push({ type: "invalid", iteration: iteration, reason: action.reason, text: raw });
      if (invalidInRow === 1 && iteration < max) {
        messages.push({ role: "assistant", content: raw });
        messages.push({ role: "user", content: correction });
        continue;
      }
      if (collected.length) push({ type: "fallback", text: "El agente no logró dar una acción válida; la respuesta se genera con los fragmentos ya recuperados." });
      return await finish("fallback", iteration);
    }

    push({ type: "stopped", text: STOP_MESSAGE });
    return await finish("max_iterations", max);
  }

  /* ------------------------------------------------------------------ modes */

  /*
   * ctx: { index, embed(text) -> Promise<Float32Array>, chat(messages) -> Promise<string>, onStep }
   * Returns { answer, trace, stoppedBy }.
   */
  async function runMode(mode, question, ctx) {
    var index = ctx.index, trace = [];
    function push(step) { trace.push(step); if (ctx.onStep) ctx.onStep(step); }

    async function search(tool, query) {
      var qv = await ctx.embed(index.prefix.query + query);
      var hits = topK(index, qv, tool.docs, TOP_K);
      return { text: formatToolOutput(tool, hits), hits: hits };
    }

    if (mode === "classic") {
      var c = classicMessages(index, question, ctx.promptStyle);
      push({ type: "info", text: "Sin recuperación: se pasan al modelo solo los primeros " + c.chunks.length + " fragmentos del Volumen I (circuitos)." });
      push({ type: "context", chunks: c.chunks });
      var a = String(await ctx.chat(c.messages)).trim();
      push({ type: "final", text: a });
      return { answer: a, trace: trace, stoppedBy: "final" };
    }

    if (mode === "rag") {
      var tool = { label: pageLabel };
      var qv = await ctx.embed(index.prefix.query + question);
      var hits = topK(index, qv, BOTH, TOP_K);
      push({ type: "observation", tool: "retriever (k=" + TOP_K + ")", text: formatToolOutput(tool, hits), hits: hits });
      var r = String(await ctx.chat(ragMessages(hits, question, ctx.promptStyle))).trim();
      push({ type: "final", text: r });
      return { answer: r, trace: trace, stoppedBy: "final" };
    }

    if (mode === "agentic1" || mode === "agentic2") {
      var res = await runAgent({
        question: question, tools: mode === "agentic1" ? TOOLS_ONE : TOOLS_TWO, search: search,
        chat: ctx.chat, maxIterations: MAX_ITERATIONS, onStep: ctx.onStep, promptStyle: ctx.promptStyle
      });
      return res;
    }
    throw new Error("Unknown mode: " + mode);
  }

  return {
    OLLAMA_RECOMMENDED: OLLAMA_RECOMMENDED, OLLAMA_ORIGINS_VALUE: OLLAMA_ORIGINS_VALUE, chatModels: chatModels,
    pickDefaultModel: pickDefaultModel, classifyOllamaProbe: classifyOllamaProbe, ollamaCommands: ollamaCommands, formatSize: formatSize,
    DOC_LABELS: DOC_LABELS, SCOPE: SCOPE, REFUSAL: REFUSAL, stuffMessages: stuffMessages, promptStyleFor: promptStyleFor,
    TOP_K: TOP_K, MAX_ITERATIONS: MAX_ITERATIONS, CLASSIC_CHUNKS: CLASSIC_CHUNKS, AGENT_SYSTEM: AGENT_SYSTEM,
    STOP_MESSAGE: STOP_MESSAGE, TOOLS_ONE: TOOLS_ONE, TOOLS_TWO: TOOLS_TWO, EXAMPLE_QUERIES: EXAMPLE_QUERIES,
    encodeEmbeddings: encodeEmbeddings, decodeEmbeddings: decodeEmbeddings, buildIndex: buildIndex,
    topK: topK, formatToolOutput: formatToolOutput, findTool: findTool,
    classicMessages: classicMessages, ragMessages: ragMessages,
    agentSystemPrompt: agentSystemPrompt, observationMessage: observationMessage,
    extractFirstJsonObject: extractFirstJsonObject, parseAction: parseAction,
    runAgent: runAgent, runMode: runMode
  };
});
