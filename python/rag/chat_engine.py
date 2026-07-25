"""RAG orchestrator: retrieve -> augment -> generate (mirrors src/chatEngine.js).

Yields event dicts so a CLI or web layer can render/stream them:
    {"type": "sources", "sources": [...]}
    {"type": "token", "text": "..."}
    {"type": "done"}
    {"type": "error", "message": "..."}
"""
from __future__ import annotations

from typing import Iterator, List

import config
from rag.prompts import NO_CONTEXT_REPLY, build_messages


class ChatEngine:
    def __init__(self, store, model):
        self.store = store
        self.model = model

    def ask(self, question: str, history: List[dict] | None = None) -> Iterator[dict]:
        q = (question or "").strip()
        if not q:
            yield {"type": "error", "message": "Empty question."}
            return

        sources = self.store.search(q, config.TOP_K)
        yield {"type": "sources", "sources": [self._view(s) for s in sources]}

        if not sources:
            yield {"type": "token", "text": NO_CONTEXT_REPLY}
            yield {"type": "done"}
            return

        if not self.model.ready:
            top = sources[0]
            notice = (
                f"[!] The local model is not ready ({self.model.message}).\n\n"
                f"Most relevant passage found:\n\n\"{top['content']}\"\n\n"
                f"- {top['title']}"
            )
            yield {"type": "token", "text": notice}
            yield {"type": "done"}
            return

        messages = build_messages(q, sources, history)
        try:
            for delta in self.model.stream_chat(messages):
                yield {"type": "token", "text": delta}
            yield {"type": "done"}
        except Exception as err:  # noqa: BLE001
            yield {"type": "error", "message": str(err)}

    @staticmethod
    def _view(c: dict) -> dict:
        return {
            "doc_id": c["doc_id"],
            "title": c["title"],
            "category": c["category"],
            "chunk_index": c["chunk_index"],
            "score": round(c["score"], 4),
            "content": c["content"],
        }
