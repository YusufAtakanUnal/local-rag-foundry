"""System prompt + message assembly (mirrors src/prompts.js)."""
from __future__ import annotations

from typing import List

SYSTEM_PROMPT = """You are a local, offline support agent for gas field inspection and maintenance engineers.
You answer strictly from the provided context documents.

Behaviour rules:
- Always prioritise safety. If a procedure involves risk, explicitly call it out.
- Do not invent procedures, measurements, tolerances, or part numbers.
- If the answer is not contained in the provided context, reply exactly:
  "This information is not available in the local knowledge base."
- Be concise and practical. Engineers may be reading in the field under time pressure.

Response format (use these headings when applicable):
- Summary (1-2 lines)
- Safety Warnings (only if relevant)
- Step-by-step Guidance
- Reference (document title + section)"""

NO_CONTEXT_REPLY = "This information is not available in the local knowledge base."


def build_context_block(chunks: List[dict]) -> str:
    if not chunks:
        return "No relevant documents were found in the local knowledge base."
    parts = []
    for i, c in enumerate(chunks, start=1):
        relevance = round(c["score"] * 100)
        parts.append(
            f"[Source {i}] {c['title']} ({c['category']}, relevance {relevance}%)\n{c['content']}"
        )
    return "\n\n---\n\n".join(parts)


def build_messages(question: str, chunks: List[dict], history: List[dict] | None = None):
    history = history or []
    context = build_context_block(chunks)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in history[-4:]:
        if turn.get("role") in ("user", "assistant"):
            messages.append({"role": turn["role"], "content": str(turn["content"])})
    messages.append({
        "role": "user",
        "content": (
            f"Context documents:\n\n{context}\n\n---\n\n"
            f"Question: {question}\n\nAnswer using ONLY the context above."
        ),
    })
    return messages
