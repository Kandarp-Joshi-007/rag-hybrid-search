"""Provider-agnostic LLM interface + registry.

The rest of the code only ever sees ``LLM``. Adding a backend means writing one
class with ``complete`` and ``stream`` and decorating it with ``@register``; it is
then selectable with ``RAG_LLM_PROVIDER=<name>``. No call site changes.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Literal, Protocol

from rag.config import Settings

Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True)
class Message:
    role: Role
    content: str


class LLM(Protocol):
    provider: str
    model: str

    def complete(self, messages: list[Message], *, temperature: float, max_tokens: int) -> str: ...

    def stream(
        self, messages: list[Message], *, temperature: float, max_tokens: int
    ) -> Iterator[str]: ...


class LLMError(RuntimeError):
    """Raised for provider failures, with a message that is safe to show to users."""


ProviderFactory = Callable[[Settings], LLM]
_REGISTRY: dict[str, ProviderFactory] = {}


def register(name: str) -> Callable[[ProviderFactory], ProviderFactory]:
    def deco(factory: ProviderFactory) -> ProviderFactory:
        _REGISTRY[name] = factory
        return factory

    return deco


def available_providers() -> list[str]:
    _load_builtin_providers()
    return sorted(_REGISTRY)


def make_llm(settings: Settings) -> LLM:
    _load_builtin_providers()
    try:
        factory = _REGISTRY[settings.llm_provider]
    except KeyError:
        raise LLMError(
            f"Unknown LLM provider '{settings.llm_provider}'. "
            f"Available: {', '.join(sorted(_REGISTRY))}"
        ) from None
    return factory(settings)


def _load_builtin_providers() -> None:
    # Importing the modules runs their @register decorators.
    from rag.llm import anthropic_provider, fake, openai_provider  # noqa: F401
