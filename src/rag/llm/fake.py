"""Deterministic offline "LLM" for tests and CI smoke runs.

It answers extractively: picks the source whose text best overlaps the question and
returns its first sentence with a citation. Good enough to exercise parsing,
verification, refusal and streaming without a model.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

from rag.config import Settings
from rag.embeddings import _tokens
from rag.llm.base import LLM, Message, register

_SOURCE = re.compile(r"\[(\d+)\][^\n]*\n(.*?)(?=\n\[\d+\]|\Z)", re.DOTALL)


class FakeLLM:
    provider = "fake"
    model = "extractive-v1"

    def complete(self, messages: list[Message], *, temperature: float, max_tokens: int) -> str:
        sources, _, question = messages[-1].content.rpartition("\n\nQuestion:")
        prompt = sources
        q = set(_tokens(question))
        best: tuple[float, int, str] | None = None
        for num, body in _SOURCE.findall(prompt):
            overlap = len(q & set(_tokens(body))) / (len(q) or 1)
            if best is None or overlap > best[0]:
                best = (overlap, int(num), body.strip())
        if best is None or best[0] < 0.2:
            return "INSUFFICIENT_CONTEXT"
        first = re.split(r"(?<=[.!?])\s+", best[2].replace("\n", " "))[0]
        return f"{first} [{best[1]}]"

    def stream(
        self, messages: list[Message], *, temperature: float, max_tokens: int
    ) -> Iterator[str]:
        text = self.complete(messages, temperature=temperature, max_tokens=max_tokens)
        for word in text.split(" "):
            yield word + " "


@register("fake")
def _fake(_: Settings) -> LLM:
    return FakeLLM()
