"""Hand-rolled ReAct agent (no LangChain — plain Python, easy to explain).

Loop: Thought -> Action (pick a tool) -> Observation, up to 5 steps.
Tools: search_docs, calculator, list_documents.
Conversation memory: last 6 turns per session_id, kept in memory.

Two modes, same tools and same trace format:
  * With a Gemini key: the model does the reasoning (real ReAct).
  * Without a key: a small rule-based fallback runs the same tools, so
    the agent demo still works fully offline.
"""
import ast
import re

from app import llm, rag

MAX_STEPS = 5
MEMORY_TURNS = 6  # keep the last 6 turns (user + assistant messages)

TOOLS_DESC = """- search_docs: search the uploaded documents for information. Input: a search query string.
- calculator: evaluate an arithmetic expression like "17 * 6" or "(12 + 8) / 4". Input: the expression.
- list_documents: list the documents that have been uploaded. Input: leave empty."""

# ---------------------------------------------------------------- tools ---

def tool_search_docs(query: str) -> str:
    """RAG retrieval as a tool: returns the top 3 chunks as text."""
    chunks = rag.search(query, n_results=3)
    if not chunks:
        return "No documents have been uploaded yet, or nothing matched."
    lines = []
    for i, c in enumerate(chunks, 1):
        lines.append(f"[{i}] {c['source']} (chunk {c['chunk_index']}, "
                     f"score {c['score']}): {c['text']}")
    return "\n".join(lines)


def _safe_eval(node):
    """Evaluate one node of an arithmetic AST.

    Only numbers and + - * / % ** (and parentheses, which the AST already
    handles) are allowed. No names, no function calls, no attribute
    access — so arbitrary code can never run. This is why we parse the
    expression instead of calling eval() on raw input.
    """
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod, ast.Pow)):
        left, right = _safe_eval(node.left), _safe_eval(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.Mod):
            return left % right
        if isinstance(node.op, ast.Pow):
            return left ** right
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _safe_eval(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    raise ValueError("unsupported expression")


def tool_calculator(expression: str) -> str:
    """Safe arithmetic: parse the expression into a tree, then evaluate it."""
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _safe_eval(tree)
        return f"{expression.strip()} = {result}"
    except ZeroDivisionError:
        return "Error: division by zero."
    except Exception:
        return (f"Error: could not evaluate {expression!r} — only plain "
                "arithmetic (+ - * / % **) is allowed.")


def tool_list_documents() -> str:
    docs = rag.list_documents()
    if not docs:
        return "No documents have been uploaded yet."
    return "\n".join(f"- {d['filename']} ({d['chunks']} chunks)"
                     for d in docs)


TOOLS = {
    "search_docs": tool_search_docs,
    "calculator": tool_calculator,
    "list_documents": tool_list_documents,
}

# -------------------------------------------------------------- memory ---

_memory: dict[str, list[dict]] = {}  # session_id -> last turns


def get_history(session_id: str) -> list[dict]:
    return _memory.get(session_id, [])


def _remember(session_id: str, question: str, answer: str) -> None:
    turns = _memory.setdefault(session_id, [])
    turns.append({"role": "user", "content": question})
    turns.append({"role": "assistant", "content": answer})
    _memory[session_id] = turns[-MEMORY_TURNS:]

# --------------------------------------------------- rule-based fallback ---

_MATH_RE = re.compile(r"(\d+(?:\.\d+)?\s*(?:[+\-*/%]\s*\d+(?:\.\d+)?)+)")
_STOPWORDS = {"what", "is", "the", "a", "an", "and", "or", "of", "to", "in",
              "on", "for", "please", "tell", "me", "do", "does", "can", "you",
              "how", "much", "many", "about", "say", "says", "doc", "docs",
              "document", "documents", "?", ".", ",", "!"}


def _answer_from_memory(question: str, history: list[dict]) -> str | None:
    """Answer follow-ups like 'what was that calculation again?' from the
    conversation memory instead of searching the documents."""
    q = question.lower()
    if not any(w in q for w in ("again", "that", "previous", "before",
                                "earlier")):
        return None
    for turn in reversed(history):
        if turn["role"] != "assistant":
            continue
        m = re.search(r"(\d+(?:\.\d+)?\s*(?:[+\-*/%]\s*\d+(?:\.\d+)?)+"
                      r"\s*=\s*-?\d+(?:\.\d+)?)", turn["content"])
        if m:
            return f"From our conversation: {m.group(1)}."
    return None


def _rule_based(question: str, history: list[dict] | None = None) -> tuple[str, list[dict]]:
    """No-LLM fallback: calculator if the question contains maths, then
    search the docs if anything meaningful is left to ask about."""
    history = history or []
    memory_answer = _answer_from_memory(question, history)
    if memory_answer is not None:
        trace = [{"step": 1,
                  "thought": "This is a follow-up about something we already "
                             "discussed, so I will answer from the "
                             "conversation memory.",
                  "action": "memory",
                  "action_input": question,
                  "observation": memory_answer}]
        return memory_answer, trace
    trace: list[dict] = []
    parts: list[str] = []
    math_match = _MATH_RE.search(question)
    if math_match:
        expr = math_match.group(1)
        obs = tool_calculator(expr)
        trace.append({"step": 1,
                      "thought": "The question contains an arithmetic "
                                 "expression, so I will use the calculator first.",
                      "action": "calculator", "action_input": expr,
                      "observation": obs})
        parts.append(obs)
    rest = _MATH_RE.sub(" ", question)
    words = [w for w in re.findall(r"[a-z]+", rest.lower())
             if w not in _STOPWORDS]
    if words:
        obs = tool_search_docs(question)
        trace.append({"step": len(trace) + 1,
                      "thought": "Now I will search the uploaded documents "
                                 "for information relevant to the question.",
                      "action": "search_docs", "action_input": question,
                      "observation": obs})
        parts.append("From the documents:\n" + obs)
    return "\n\n".join(parts), trace

# ---------------------------------------------------------- LLM reasoning ---


def _grab(text: str, label: str) -> str:
    """Pull one 'Label: ...' line out of the model's reply."""
    m = re.search(rf"^{label}:\s*(.*)$", text,
                  flags=re.MULTILINE | re.IGNORECASE)
    return m.group(1).strip() if m else ""


def _llm_based(question: str, history: list[dict]) -> tuple[str, list[dict]]:
    """Real ReAct: the model reasons step by step and picks tools."""
    history_text = "\n".join(f"{t['role']}: {t['content']}" for t in history) \
        or "(no previous turns)"
    trace: list[dict] = []
    scratchpad = ""
    for step in range(1, MAX_STEPS + 1):
        prompt = (
            "You are DocuMind, a helpful AI agent. Answer the user's question "
            "by reasoning step by step and using tools when needed.\n\n"
            "TOOLS:\n" + TOOLS_DESC + "\n\n"
            "RULES:\n"
            "- For each step, output exactly three lines:\n"
            "  Thought: <your reasoning>\n"
            "  Action: <one of: search_docs, calculator, list_documents, Final Answer>\n"
            "  Action Input: <the tool input, or your final answer>\n"
            "- Use Final Answer when you have enough information. "
            "Do not call tools after it.\n"
            "- If the documents do not contain the answer, say so.\n\n"
            f"CONVERSATION HISTORY (last turns):\n{history_text}\n\n"
            f"QUESTION: {question}\n\n"
            f"REASONING SO FAR:\n{scratchpad or '(none yet)'}\n\n"
            "Next step:"
        )
        raw = llm.agent_step(prompt)
        if raw is None:
            # LLM call failed mid-loop: finish with the offline fallback.
            answer, fb_trace = _rule_based(question, history)
            return answer, trace + fb_trace
        thought = _grab(raw, "Thought")
        action = _grab(raw, "Action")
        action_input = _grab(raw, "Action Input")
        if action.lower().strip() == "final answer":
            return action_input or thought or raw, trace
        tool = TOOLS.get(action.strip())
        if tool is None:
            # Model gave a bad action name: treat its text as the answer.
            return raw, trace
        observation = tool(action_input or "")
        trace.append({"step": step, "thought": thought,
                      "action": action.strip(), "action_input": action_input,
                      "observation": observation})
        scratchpad += (f"\nStep {step}:\nThought: {thought}\n"
                       f"Action: {action}\nAction Input: {action_input}\n"
                       f"Observation: {observation}\n")
    # Ran out of steps: summarise what the tools found.
    if trace:
        final = "Here is what I found:\n" + "\n".join(
            f"- {t['observation']}" for t in trace)
    else:
        final = "I could not find an answer."
    return final, trace

# ----------------------------------------------------------------- entry ---


def run_agent(question: str, session_id: str = "default") -> dict:
    """Run one agent turn. Returns answer + full reasoning trace."""
    history = get_history(session_id)
    if llm.is_configured():
        answer, trace = _llm_based(question, history)
        mode = "agent-llm"
    else:
        answer, trace = _rule_based(question, history)
        mode = "agent-rules"
    _remember(session_id, question, answer)
    return {"answer": answer, "trace": trace,
            "session_id": session_id, "mode": mode}
