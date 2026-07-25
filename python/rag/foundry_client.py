"""Foundry Local integration (mirrors src/foundryClient.js).

Uses the real foundry-local-sdk: FoundryLocalManager boots the local service,
downloads/loads the model, and exposes an OpenAI-compatible endpoint we talk to
with the `openai` package.

Degrades gracefully: if Foundry Local or the SDKs are unavailable, `ready` stays
False and the CLI still serves retrieval-only results.
"""
from __future__ import annotations

from typing import Iterator, List

import config


class FoundryClient:
    def __init__(self):
        self.state = "idle"
        self.message = "Not started"
        self.model_id = None
        self._manager = None
        self._client = None

    @property
    def ready(self) -> bool:
        return self.state == "ready"

    def init(self) -> None:
        """Start the service and load the model. Safe to call once."""
        try:
            from foundry_local import FoundryLocalManager  # type: ignore
            import openai  # type: ignore
        except ImportError:
            self.state = "unavailable"
            self.message = ("SDKs not installed. Run `pip install -r requirements.txt` "
                            "for answer generation (retrieval works without it).")
            return

        try:
            self.state = "starting"
            self._manager = FoundryLocalManager(config.MODEL_ALIAS)
            info = self._manager.get_model_info(config.MODEL_ALIAS)
            self.model_id = getattr(info, "id", config.MODEL_ALIAS)
            self._client = openai.OpenAI(
                base_url=self._manager.endpoint,
                api_key=getattr(self._manager, "api_key", "not-required") or "not-required",
            )
            self.state = "ready"
            self.message = f"Offline Ready · {self.model_id}"
        except Exception as err:  # noqa: BLE001 - report any startup failure cleanly
            self.state = "unavailable"
            self.message = self._friendly_error(err)

    def stream_chat(self, messages: List[dict]) -> Iterator[str]:
        if not self.ready:
            raise RuntimeError(self.message)
        stream = self._client.chat.completions.create(
            model=self.model_id,
            messages=messages,
            temperature=config.TEMPERATURE,
            max_tokens=config.MAX_TOKENS,
            stream=True,
        )
        for part in stream:
            delta = part.choices[0].delta.content if part.choices else None
            if delta:
                yield delta

    @staticmethod
    def _friendly_error(err: Exception) -> str:
        msg = str(err)
        low = msg.lower()
        if any(k in low for k in ("connect", "refused", "endpoint", "not installed", "path")):
            return ("Foundry Local service is not running. Install it with "
                    "`winget install Microsoft.FoundryLocal`, then retry.")
        return f"Could not start the model: {msg}"
