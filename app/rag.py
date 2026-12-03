"""RAG core: chunking, embeddings, Chroma vector store, retrieval.

Plain-English flow:
    document text  ->  chunks  ->  embedding vectors  ->  ChromaDB
    question       ->  embedding vector  ->  nearest chunks (semantic search)
"""
import os
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"      # small, free, runs locally (~90 MB download)
COLLECTION_NAME = "documind"
CHUNK_SIZE = 600                     # characters per chunk
CHUNK_OVERLAP = 100                  # characters shared between neighbours

_model = None        # lazy singleton: the embedding model
_client = None       # lazy singleton: the Chroma client
_collection = None   # lazy singleton: the Chroma collection


def project_root() -> Path:
    """Folder that contains the app/ package (works on any OS)."""
    return Path(__file__).resolve().parent.parent


def chroma_path() -> Path:
    """Where Chroma stores its data. Tests override it with CHROMA_DIR."""
    env = os.environ.get("CHROMA_DIR")
    return Path(env) if env else project_root() / "chroma_db"


def get_model() -> SentenceTransformer:
    """Load the embedding model once (downloads it on first use)."""
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def get_collection():
    """Open (or create) the persistent Chroma collection."""
    global _client, _collection
    if _collection is None:
        _client = chromadb.PersistentClient(path=str(chroma_path()))
        _collection = _client.get_or_create_collection(COLLECTION_NAME)
    return _collection


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE,
               overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into ~chunk_size-character chunks with overlap.

    Overlap matters: a fact that sits on a chunk boundary is still
    fully present in at least one chunk. We break at spaces so words
    are never cut in half.
    """
    text = " ".join(text.split())  # collapse all whitespace/newlines
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            space = text.rfind(" ", start, end)
            if space > start + 100:  # only step back if a decent chunk remains
                end = space
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


def embed(texts: list[str]) -> list[list[float]]:
    """Turn text into embedding vectors (one 384-number list per text)."""
    model = get_model()
    return model.encode(texts, show_progress_bar=False).tolist()


def add_document(filename: str, text: str) -> int:
    """Chunk + embed a document and store it in Chroma. Returns chunk count.

    Re-uploading the same filename replaces its old chunks.
    """
    chunks = chunk_text(text)
    if not chunks:
        return 0
    collection = get_collection()
    existing = collection.get(where={"source": filename})
    if existing["ids"]:
        collection.delete(ids=existing["ids"])
    embeddings = embed(chunks)
    ids = [f"{filename}::chunk-{i}" for i in range(len(chunks))]
    metadatas = [{"source": filename, "chunk_index": i}
                 for i in range(len(chunks))]
    collection.add(ids=ids, documents=chunks,
                   metadatas=metadatas, embeddings=embeddings)
    return len(chunks)


def search(query: str, n_results: int = 5) -> list[dict]:
    """Semantic search: embed the question, return the nearest chunks.

    Each result: {"text", "source", "chunk_index", "score"} where score
    is a 0..1 similarity (1 = closest). Chroma returns cosine distance
    (0..2, lower is closer), so we convert it.
    """
    collection = get_collection()
    if collection.count() == 0:
        return []
    query_vec = embed([query])[0]
    results = collection.query(
        query_embeddings=[query_vec],
        n_results=min(n_results, collection.count()),
    )
    out = []
    for doc, meta, dist in zip(results["documents"][0],
                               results["metadatas"][0],
                               results["distances"][0]):
        similarity = max(0.0, min(1.0, 1.0 - dist / 2.0))
        out.append({
            "text": doc,
            "source": meta["source"],
            "chunk_index": meta["chunk_index"],
            "score": round(similarity, 3),
        })
    return out


def list_documents() -> list[dict]:
    """Every ingested file with its chunk count: [{"filename", "chunks"}]."""
    collection = get_collection()
    data = collection.get()
    counts: dict[str, int] = {}
    for meta in data["metadatas"]:
        counts[meta["source"]] = counts.get(meta["source"], 0) + 1
    return [{"filename": name, "chunks": n}
            for name, n in sorted(counts.items())]


def clear_all() -> None:
    """Wipe the whole collection (fresh start)."""
    global _client, _collection
    client = _client or chromadb.PersistentClient(path=str(chroma_path()))
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass  # collection did not exist yet — nothing to wipe
    _client, _collection = None, None
    get_collection()  # recreate an empty collection
