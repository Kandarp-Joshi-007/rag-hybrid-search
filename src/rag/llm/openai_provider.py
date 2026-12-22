"""OpenAI Chat Completions, plus everything that speaks the same protocol.

The OpenAI wire format is the de facto standard, so one class covers:

    openai             api.openai.com (needs OPENAI_API_KEY)
    ollama             local models, http://localhost:11434/v1 (free, no key)
    openai_compatible  LM Studio, vLLM, llama.cpp server, Groq, OpenRouter, Azure, ...
                       (set RAG_LLM_BASE_URL and, if needed, OPENAI_API_KEY)
"""

from __future__ import annotations

import os
from collections.abc import Iterator

from rag.config import Settings
from rag.llm.base import LLM, LLMError, Message, register

DEFAULT_OPENAI_MODEL = "gpt-6-luna"
DEFAULT_OLLAMA_MODEL = "llama3.2:3b"
DEFAULT_OLLAMA_URL = "http://localhost:11434/v1"


class OpenAIChat:
    def __init__(
        self,
        provider: str,
        model: str,
        api_key: str,
        base_url: str | None,
        timeout_s: float,
    ):
        from openai import OpenAI

        self.provider = provider
        self.model = model
        self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout_s, max_retries=2)

    def _kwargs(self, messages: list[Message], temperature: float, max_tokens: int) -> dict:
        # api.openai.com renamed max_tokens -> max_completion_tokens; Ollama and most
        # OpenAI-compatible servers still expect the original name.
        limit_key = "max_completion_tokens" if self.provider == "openai" else "max_tokens"
        return {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
            limit_key: max_tokens,
        }

    def complete(self, messages: list[Message], *, temperature: float, max_tokens: int) -> str:
        from openai import OpenAIError

        try:
            resp = self._client.chat.completions.create(
                **self._kwargs(messages, temperature, max_tokens)
            )
        except OpenAIError as e:
            raise LLMError(f"{self.provider} request failed: {type(e).__name__}") from e
        return resp.choices[0].message.content or ""

    def stream(
        self, messages: list[Message], *, temperature: float, max_tokens: int
    ) -> Iterator[str]:
        from openai import OpenAIError

        try:
            stream = self._client.chat.completions.create(
                **self._kwargs(messages, temperature, max_tokens), stream=True
            )
            for event in stream:
                if event.choices and (delta := event.choices[0].delta.content):
                    yield delta
        except OpenAIError as e:
            raise LLMError(f"{self.provider} request failed: {type(e).__name__}") from e


@register("openai")
def _openai(s: Settings) -> LLM:
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise LLMError("RAG_LLM_PROVIDER=openai needs OPENAI_API_KEY to be set")
    return OpenAIChat(
        "openai", s.llm_model or DEFAULT_OPENAI_MODEL, key, s.llm_base_url, s.llm_timeout_s
    )


@register("ollama")
def _ollama(s: Settings) -> LLM:
    base = s.llm_base_url or os.environ.get("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_URL
    # Ollama ignores the key, but the SDK requires a non-empty string.
    return OpenAIChat(
        "ollama", s.llm_model or DEFAULT_OLLAMA_MODEL, "ollama", base, s.llm_timeout_s
    )


@register("openai_compatible")
def _compatible(s: Settings) -> LLM:
    if not s.llm_base_url or not s.llm_model:
        raise LLMError("openai_compatible needs RAG_LLM_BASE_URL and RAG_LLM_MODEL")
    key = os.environ.get("OPENAI_API_KEY", "not-needed")
    return OpenAIChat("openai_compatible", s.llm_model, key, s.llm_base_url, s.llm_timeout_s)
