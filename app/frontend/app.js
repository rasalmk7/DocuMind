// DocuMind frontend — plain JavaScript, no framework.
const $ = (id) => document.getElementById(id);

// One random session id per page load, so the agent remembers *this* chat.
const sessionId = "web-" + Math.random().toString(36).slice(2, 10);
let mode = "ask"; // "ask" or "agent"

async function refreshStatus() {
  const res = await fetch("/api/status");
  const data = await res.json();
  const el = $("status");
  if (data.gemini_configured) {
    el.textContent = `Gemini answers ON · ${data.documents} document(s) in the library`;
    el.classList.remove("retrieval");
  } else {
    el.textContent = `Retrieval-only mode (no Gemini key) · ${data.documents} document(s) in the library`;
    el.classList.add("retrieval");
  }
}

async function refreshDocs() {
  const res = await fetch("/api/documents");
  const data = await res.json();
  const list = $("doc-list");
  if (data.documents.length === 0) {
    list.innerHTML = "<li>No documents yet — upload one above, or use the samples in data/sample_docs/.</li>";
    return;
  }
  list.innerHTML = data.documents
    .map((d) => `<li>${escapeHtml(d.filename)} — ${d.chunks} chunk(s)</li>`)
    .join("");
}

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
}

function addMessage(text, who) {
  const div = document.createElement("div");
  div.className = who === "user" ? "msg-user" : "msg-bot";
  div.textContent = text;
  $("chat").appendChild(div);
  div.scrollIntoView({ behavior: "smooth", block: "end" });
  return div;
}

function addSources(box, sources) {
  const wrap = document.createElement("div");
  wrap.className = "sources";
  wrap.innerHTML = "<h4>Sources</h4>";
  sources.forEach((s, i) => {
    const div = document.createElement("div");
    div.className = "source";
    div.innerHTML = `<span class="meta">[${i + 1}] ${escapeHtml(s.source)} · chunk ${s.chunk_index} · score ${s.score}</span><br>${escapeHtml(s.text)}`;
    wrap.appendChild(div);
  });
  box.appendChild(wrap);
}

function addTrace(box, trace) {
  const wrap = document.createElement("div");
  wrap.className = "trace";
  wrap.innerHTML = "<h4>How the agent reasoned</h4>";
  trace.forEach((step) => {
    const div = document.createElement("div");
    div.className = "step";
    div.innerHTML =
      `<span class="label">Step ${step.step} — ${escapeHtml(step.action)}</span>` +
      `<pre>Thought: ${escapeHtml(step.thought || "")}\n` +
      `Action input: ${escapeHtml(step.action_input || "")}\n` +
      `Observation: ${escapeHtml(step.observation || "")}</pre>`;
    wrap.appendChild(div);
  });
  box.appendChild(wrap);
}

// --- upload ---
$("upload-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const file = $("file-input").files[0];
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  $("upload-msg").textContent = "Uploading…";
  const res = await fetch("/api/upload", { method: "POST", body: form });
  const data = await res.json();
  if (res.ok) {
    $("upload-msg").textContent = `Uploaded ${data.filename} — ${data.chunks} chunk(s) stored.`;
    $("file-input").value = "";
  } else {
    $("upload-msg").textContent = "Error: " + (data.detail || "upload failed");
  }
  await refreshDocs();
  await refreshStatus();
});

$("clear-btn").addEventListener("click", async () => {
  if (!confirm("Delete all documents from the library?")) return;
  await fetch("/api/clear", { method: "POST" });
  await refreshDocs();
  await refreshStatus();
});

// --- mode toggle ---
function setMode(next) {
  mode = next;
  $("mode-ask").classList.toggle("active", mode === "ask");
  $("mode-agent").classList.toggle("active", mode === "agent");
  $("mode-hint").textContent = mode === "ask"
    ? "Ask mode: retrieves the most relevant chunks, then generates an answer with citations."
    : "Agent mode: the agent reasons step by step and picks tools (search_docs, calculator, list_documents). Try a question that needs maths AND the docs.";
}
$("mode-ask").addEventListener("click", () => setMode("ask"));
$("mode-agent").addEventListener("click", () => setMode("agent"));

// --- chat ---
$("chat-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const input = $("question-input");
  const question = input.value.trim();
  if (!question) return;
  input.value = "";
  addMessage(question, "user");
  const thinking = addMessage("Thinking…", "bot");
  const endpoint = mode === "ask" ? "/api/ask" : "/api/agent";
  const res = await fetch(endpoint, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, session_id: sessionId }),
  });
  const data = await res.json();
  thinking.remove();
  const box = addMessage(data.answer || "(no answer)", "bot");
  if (data.note) {
    const note = document.createElement("div");
    note.className = "note";
    note.textContent = data.note;
    box.appendChild(note);
  }
  if (data.sources && data.sources.length) addSources(box, data.sources);
  if (data.trace && data.trace.length) addTrace(box, data.trace);
});

refreshStatus();
refreshDocs();
