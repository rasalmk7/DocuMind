"""DocuMind — FastAPI backend.

Run from the project root:
    uvicorn app.main:app --reload
Then open http://127.0.0.1:8000 in a browser.
"""
import io
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app import agent, llm, rag

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR / "frontend"

app = FastAPI(
    title="DocuMind",
    description="Local RAG + agent demo — upload docs, ask questions, "
                "watch an agent reason.",
)

app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

ALLOWED_EXTENSIONS = {".txt", ".md", ".pdf"}


class AskRequest(BaseModel):
    question: str


class AgentRequest(BaseModel):
    question: str
    session_id: str = "default"


@app.get("/")
def index():
    """Serve the single-page UI."""
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/api/status")
def status():
    """What the UI needs on load: is Gemini on, and how many docs exist?"""
    return {"gemini_configured": llm.is_configured(),
            "documents": len(rag.list_documents())}


def _extract_text(filename: str, data: bytes) -> str:
    """Pull plain text out of an uploaded file."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    return data.decode("utf-8", errors="replace")


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    """Upload a .txt/.md/.pdf: chunk it, embed it, store it in Chroma."""
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Only {sorted(ALLOWED_EXTENSIONS)} files are supported.")
    data = await file.read()
    text = _extract_text(file.filename, data)
    if not text.strip():
        raise HTTPException(status_code=400,
                            detail="No readable text found in that file.")
    chunks = rag.add_document(file.filename, text)
    return {"filename": file.filename, "chunks": chunks}


@app.post("/api/ask")
def ask(req: AskRequest):
    """Ask mode: retrieve the top 5 chunks, then either generate an answer
    with citations (Gemini key set) or return the chunks themselves
    (retrieval-only mode — the app always works)."""
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question is empty.")
    chunks = rag.search(question, n_results=5)
    if not chunks:
        return {"answer": "No documents have been uploaded yet. Upload a "
                          ".txt, .md or .pdf file first, then ask again.",
                "mode": "empty", "sources": []}
    sources = [{"source": c["source"], "chunk_index": c["chunk_index"],
                "score": c["score"], "text": c["text"]} for c in chunks]
    if llm.is_configured():
        answer = llm.generate_answer(question, chunks)
        if answer:
            return {"answer": answer, "mode": "generated", "sources": sources}
    note = ("Retrieval-only mode: no GEMINI_API_KEY is set, so here are the "
            "most relevant chunks instead of a generated answer. Set a free "
            "Gemini key to enable generated answers with citations.")
    return {"answer": None, "mode": "retrieval", "note": note,
            "sources": sources}


@app.post("/api/agent")
def agent_chat(req: AgentRequest):
    """Agent mode: ReAct loop with tools + conversation memory."""
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question is empty.")
    return agent.run_agent(question, req.session_id)


@app.get("/api/documents")
def documents():
    """List every ingested document with its chunk count."""
    return {"documents": rag.list_documents()}


@app.post("/api/clear")
def clear():
    """Wipe the whole collection."""
    rag.clear_all()
    return {"status": "cleared"}
