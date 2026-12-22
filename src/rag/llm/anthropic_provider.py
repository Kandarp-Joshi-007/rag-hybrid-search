"""Anthropic Messages API (Claude). Needs ANTHROPIC_API_KEY."""

from __future__ import annotations

import os
from collections.abc import Iterator

from rag.config import Settings
from rag.llm.base import LLM, LLMError, Message, register

DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-5-5"


class AnthropicChat:
    def __init__(self, model: str, api_key: str, timeout_s: float):
        from anthropic import Anthropic

        self.provider = "anthropic"
        self.model = model
        self._client = Anthropic(api_key=api_key, timeout=timeout_s, max_retries=2)

    @staticmethod
    def _split(messages: list[Message]) -> tuple[str, list[dict]]:
        # Anthropic takes the system prompt as a separate parameter.
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        rest = [{"role": m.role, "content": m.content} for m in messages if m.role != "system"]
        return system, rest

    def complete(self, messages: list[Message], *, temperature: float, max_tokens: int) -> str:
        from anthropic import AnthropicError

        system, msgs = self._split(messages)
        try:
            resp = self._client.messages.create(
                model=self.model,
                system=system,
                messages=msgs,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except AnthropicError as e:
            raise LLMError(f"anthropic request failed: {type(e).__name__}") from e
        return "".join(b.text for b in resp.content if b.type == "text")

    def stream(
        self, messages: list[Message], *, temperature: float, max_tokens: int
    ) -> Iterator[str]:
        from anthropic import AnthropicError

        system, msgs = self._split(messages)
        try:
            with self._client.messages.stream(
                model=self.model,
                system=system,
                messages=msgs,
                temperature=temperature,
                max_tokens=max_tokens,
            ) as stream:
                yield from stream.text_stream
        except AnthropicError as e:
            raise LLMError(f"anthropic request failed: {type(e).__name__}") from e


@register("anthropic")
def _anthropic(s: Settings) -> LLM:
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise LLMError("RAG_LLM_PROVIDER=anthropic needs ANTHROPIC_API_KEY to be set")
    return AnthropicChat(s.llm_model or DEFAULT_ANTHROPIC_MODEL, key, s.llm_timeout_s)
