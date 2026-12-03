"""DocuMind API tests. They run fully offline — no Gemini key needed.

The app always works without a key (retrieval-only mode), so these tests
prove that path, plus the agent's calculator tool and the document
endpoints. A throwaway Chroma folder is used so real data is untouched.
"""
import os
import tempfile
from pathlib import Path

# Use a throwaway Chroma folder for tests, BEFORE the app is imported.
os.environ["CHROMA_DIR"] = tempfile.mkdtemp(prefix="documind_test_")
os.environ.pop("GEMINI_API_KEY", None)  # force retrieval-only mode

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

client = TestClient(app)
SAMPLE_DOCS = Path(__file__).resolve().parent.parent / "data" / "sample_docs"


def _upload(name: str):
    with open(SAMPLE_DOCS / name, "rb") as f:
        return client.post("/api/upload",
                           files={"file": (name, f, "text/plain")})


def test_upload_txt():
    r = _upload("what-is-rag.txt")
    assert r.status_code == 200
    body = r.json()
    assert body["filename"] == "what-is-rag.txt"
    assert body["chunks"] >= 1


def test_upload_rejects_unsupported_type():
    r = client.post("/api/upload", files={
        "file": ("bad.exe", b"nope", "application/octet-stream")})
    assert r.status_code == 400


def test_ask_retrieval_mode():
    _upload("what-is-rag.txt")
    r = client.post("/api/ask", json={"question": "What is RAG?"})
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "retrieval"  # no Gemini key in tests
    assert body["answer"] is None
    assert "retrieval-only" in body["note"].lower()
    assert body["sources"], "expected at least one retrieved chunk"
    top = body["sources"][0]
    assert top["source"] == "what-is-rag.txt"
    assert "RAG" in top["text"]
    assert 0 <= top["score"] <= 1


def test_agent_calculator():
    r = client.post("/api/agent", json={
        "question": "What is 17 * 6?", "session_id": "test-calc"})
    assert r.status_code == 200
    body = r.json()
    assert "102" in body["answer"]
    actions = [step["action"] for step in body["trace"]]
    assert "calculator" in actions
    calc_step = next(s for s in body["trace"] if s["action"] == "calculator")
    assert "102" in calc_step["observation"]


def test_agent_searches_docs():
    _upload("vector-databases.txt")
    r = client.post("/api/agent", json={
        "question": "What is a vector database?",
        "session_id": "test-search"})
    assert r.status_code == 200
    body = r.json()
    actions = [step["action"] for step in body["trace"]]
    assert "search_docs" in actions
    assert "vector" in body["answer"].lower()


def test_agent_memory_follow_up():
    client.post("/api/agent", json={
        "question": "What is 8 * 7?", "session_id": "test-memory"})
    r = client.post("/api/agent", json={
        "question": "What was that calculation again?",
        "session_id": "test-memory"})
    assert r.status_code == 200
    assert "56" in r.json()["answer"]


def test_documents_and_clear():
    _upload("prompt-engineering.txt")
    r = client.get("/api/documents")
    assert r.status_code == 200
    names = [d["filename"] for d in r.json()["documents"]]
    assert "prompt-engineering.txt" in names

    r = client.post("/api/clear")
    assert r.status_code == 200
    assert r.json()["status"] == "cleared"
    assert client.get("/api/documents").json()["documents"] == []

    # Asking with an empty library gives a friendly message, not an error.
    r = client.post("/api/ask", json={"question": "What is RAG?"})
    assert r.status_code == 200
    assert r.json()["mode"] == "empty"
