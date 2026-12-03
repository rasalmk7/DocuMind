"""Google Gemini wrapper.

The API key comes ONLY from the GEMINI_API_KEY environment variable —
never from code. If no key is set (or a call fails), every function
returns None and the app falls back to retrieval-only mode. The app
never breaks for lack of a key.
"""
import os

MODEL_NAME = "gemini-1.5-flash"  # free tier model; swap if you prefer another

_client = None  # lazy singleton: the Gemini model object


def is_configured() -> bool:
    """True when a key is available. Checked live, not cached at import,
    so tests can rely on 'no key' behaviour."""
    return bool(os.environ.get("GEMINI_API_KEY"))


def _get_model():
    global _client
    if _client is None:
        import google.generativeai as genai
        genai.configure(api_key=os.environ["GEMINI_API_KEY"])
        _client = genai.GenerativeModel(MODEL_NAME)
    return _client


def _safe_generate(prompt: str) -> str | None:
    """One Gemini call. Returns the text, or None on any failure."""
    if not is_configured():
        return None
    try:
        response = _get_model().generate_content(prompt)
        text = (response.text or "").strip()
        return text or None
    except Exception as e:  # network error, bad key, quota... -> degrade gracefully
        print(f"[llm] Gemini call failed, falling back to retrieval-only: {e}")
        return None


def generate_answer(question: str, chunks: list[dict]) -> str | None:
    """Answer a question using ONLY the retrieved chunks.

    Chunks are numbered [1], [2], ... and the model is told to cite them,
    so every fact in the answer can be traced back to a source.
    """
    numbered = "\n\n".join(
        f"[{i + 1}] (source: {c['source']}, chunk {c['chunk_index']})\n{c['text']}"
        for i, c in enumerate(chunks)
    )
    prompt = (
        "You answer questions using ONLY the sources below. "
        "If the sources do not contain the answer, say so honestly. "
        "Cite every fact with its source number in square brackets, e.g. [1], [2].\n\n"
        f"SOURCES:\n{numbered}\n\nQUESTION: {question}\n\nANSWER:"
    )
    return _safe_generate(prompt)


def agent_step(prompt: str) -> str | None:
    """One ReAct reasoning step: the model replies with Thought/Action lines."""
    return _safe_generate(prompt)
