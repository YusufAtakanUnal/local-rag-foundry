"""Neural embedding client (curriculum Weeks 2-3), mirrors src/embeddings.js.

Uses a Foundry Local embedding model (e.g. qwen3-embedding-0.6b) through the
OpenAI-compatible endpoint. Optional: used only when config.RETRIEVAL ==
"embeddings"; otherwise the assistant uses TF-IDF. Degrades gracefully — if the
SDKs or model are unavailable, `ready` stays False and callers fall back to
TF-IDF retrieval.
"""
from __future__ import annotations

from typing import List

import config


class EmbeddingClient:
    def __init__(self):
        self.ready = False
        self.message = "Not started"
        self._manager = None
        self._client = None
        self.model_id = None

    def init(self) -> None:
        try:
            from foundry_local import FoundryLocalManager  # type: ignore
            import openai  # type: ignore
        except ImportError:
            self.message = "SDKs not installed; using TF-IDF retrieval instead."
            return
        try:
            self._manager = FoundryLocalManager(config.EMBEDDING_MODEL)
            info = self._manager.get_model_info(config.EMBEDDING_MODEL)
            self.model_id = getattr(info, "id", config.EMBEDDING_MODEL)
            self._client = openai.OpenAI(
                base_url=self._manager.endpoint,
                api_key=getattr(self._manager, "api_key", "not-required") or "not-required",
            )
            self.ready = True
            self.message = f"Embeddings ready · {self.model_id}"
        except Exception as err:  # noqa: BLE001
            self.ready = False
            self.message = f"Embedding model unavailable ({err}); using TF-IDF."

    def embed(self, texts: List[str]) -> List[List[float]]:
        if not self.ready:
            raise RuntimeError(self.message)
        res = self._client.embeddings.create(model=self.model_id, input=texts)
        return [d.embedding for d in res.data]

    def embed_one(self, text: str) -> List[float]:
        return self.embed([text])[0]
