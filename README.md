# DocuMind — RAG + AI Agent Demo

Upload your own documents, ask questions about them, and watch an AI agent
reason step by step. Built as a portfolio project for an AI engineering
role: it proves RAG pipelines, embeddings, vector search, agentic
workflows and full-stack development — with no paid APIs.

## What it does

1. **Upload** a `.txt`, `.md` or `.pdf` file. It is split into chunks,
   embedded locally, and stored in ChromaDB.
2. **Ask mode** — semantic search finds the 5 most relevant chunks. With
   a free Gemini key you get a generated answer with citations like [1],
   [2]; without a key you get the chunks themselves (retrieval-only mode).
3. **Agent mode** — a hand-rolled ReAct loop (no LangChain) that thinks,
   picks tools (`search_docs`, `calculator`, `list_documents`), observes
   the results, and shows you every reasoning step. It remembers the last
   6 turns of your conversation.

## Architecture

```
 Browser (index.html + app.js)
        │  HTTP
        ▼
 FastAPI  (app/main.py) ── routes: /api/upload, /api/ask, /api/agent,
        │                          /api/documents, /api/clear, /api/status
        ├─ app/rag.py ───── chunking → sentence-transformers
        │                   (all-MiniLM-L6-v2) → ChromaDB (./chroma_db)
        ├─ app/llm.py ───── Google Gemini (key from GEMINI_API_KEY only)
        │                   no key → retrieval-only fallback, never breaks
        └─ app/agent.py ─── ReAct loop (max 5 steps) + 3 tools + memory
```

## Setup

### Windows

```bat
cd DocuMind
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Or just double-click `run.bat` — it does the venv, the install and the
server for you, and opens http://127.0.0.1:8000 in your browser
automatically (about 20 seconds after the server starts).

Tip: the default `torch` download is large (~800 MB). For a smaller,
CPU-only install, run this first:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`

### Mac / Linux

```bash
cd DocuMind
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Or run `./run.sh`. Then open http://127.0.0.1:8000

First run downloads the embedding model (~90 MB) — after that it works
offline, except generated answers which need the Gemini key.

## Free Gemini key (optional, for generated answers)

1. Go to **Google AI Studio**: https://aistudio.google.com
2. Sign in with a Google account → **Get API key** → **Create API key**.
3. Set it as an environment variable, then restart the server:
   - Windows (PowerShell): `$env:GEMINI_API_KEY="your-key-here"`
   - Windows (cmd): `set GEMINI_API_KEY=your-key-here`
   - Mac/Linux: `export GEMINI_API_KEY="your-key-here"`
4. The status badge in the app changes from "Retrieval-only mode" to
   "Gemini answers ON". The key is never stored in any file.

## Try it

Upload the samples first — copy the files from `data/sample_docs/` into
the upload box, or use them as-is. Then try:

| Mode  | Question |
|-------|----------|
| Ask   | What is RAG? |
| Ask   | How do vector databases work? |
| Ask   | What is prompt engineering? |
| Agent | What is 17 * 6? |
| Agent | What documents have you got? |
| Agent | What is 17 * 6, and what does the doc say about RAG? |
| Agent | What is RAG? *(then)* And how is it different from fine-tuning? |

## How it works (plain English)

- **Chunking** — a document is split into ~600-character pieces with 100
  characters of overlap, so a fact sitting on a boundary is still whole in
  at least one chunk.
- **Embeddings** — each chunk is turned into a list of 384 numbers by a
  small local model (`all-MiniLM-L6-v2`). Similar meanings → similar
  numbers. No data leaves your machine for this step.
- **Vector database** — ChromaDB stores the vectors on disk, with the
  source filename and chunk index as metadata.
- **Retrieval** — your question is embedded the same way, and ChromaDB
  returns the nearest chunks (cosine similarity). This is semantic
  search: it matches meaning, not just keywords.
- **Generation** — the top 5 chunks are pasted into Gemini's prompt with
  your question, and the model answers *only* from those chunks, citing
  them as [1], [2]. No key? You see the chunks instead — the app never
  breaks.
- **Agent loop** — the agent repeats: Thought → Action (pick a tool) →
  Observation, up to 5 steps. Tools are plain Python functions:
  `search_docs` (RAG retrieval), `calculator` (safe arithmetic — the
  expression is parsed, never `eval()`'d), `list_documents`. The last 6
  turns are kept as conversation memory. Without a key, a small rule-based
  version runs the same tools, so the demo still works offline.

## Tests

```bash
pytest -v
```

Tests use a throwaway Chroma folder and no API key. They cover upload,
retrieval-only answers, the agent's calculator tool, document search, and
clear.

## Interview notes (one line per component)

- **Chunking** — 600 chars with 100 overlap so facts survive chunk boundaries.
- **Embeddings** — `all-MiniLM-L6-v2` turns text into 384-number meaning vectors, locally.
- **ChromaDB** — local persistent vector store; metadata keeps filename + chunk index.
- **Retrieval** — cosine similarity between the question vector and chunk vectors, top 5.
- **Generation** — Gemini answers only from retrieved chunks, with [n] citations.
- **ReAct agent** — Thought → Action → Observation loop, max 5 steps, 3 plain-Python tools.
- **Calculator** — arithmetic is parsed into an AST and evaluated node by node; `eval()` is never used on user input.
- **Memory** — last 6 turns per `session_id`, passed back into the agent's prompt; in offline mode, follow-ups like "what was that again?" are answered from it.
- **Fallback design** — no Gemini key means retrieval-only answers and a rule-based agent; the app never fails for lack of a key.
- **FastAPI** — one file of routes; the UI is static files served by the same server.
