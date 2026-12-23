from __future__ import annotations

from collections.abc import Iterator, Sequence

import pytest

from rag.config import Settings
from rag.generation.prompts import REFUSAL_TOKEN, build_answer_prompt
from rag.generation.verify import (
    NLIScorer,
    OverlapScorer,
    Source,
    extract_citations,
    source_windows,
    split_sentences,
    strip_citations,
    verify_answer,
)
from rag.llm.base import LLMError, Message, available_providers, make_llm
from rag.models import Citation
from rag.service import NO_CONTEXT_MSG, UNSUPPORTED_MSG, RAGService

pytestmark = pytest.mark.unit


class ScriptedLLM:
    provider, model = "scripted", "v1"

    def __init__(self, reply: str):
        self.reply = reply
        self.calls = 0

    def complete(self, messages: list[Message], *, temperature: float, max_tokens: int) -> str:
        self.calls += 1
        return self.reply

    def stream(
        self, messages: list[Message], *, temperature: float, max_tokens: int
    ) -> Iterator[str]:
        self.calls += 1
        yield from self.reply.split(" ")


def _with_llm(service: RAGService, llm: ScriptedLLM) -> RAGService:
    return RAGService(service.s, service.retriever, llm, service.scorer)


def _cite(n: int) -> Citation:
    return Citation(n, f"c{n}", "d", "T", (), "")


# ---- citation parsing / verification ------------------------------------------------
def test_extract_and_strip_citations() -> None:
    s = "You get 25 days off [1][3] and a card [2, 3]."
    assert extract_citations(s) == (1, 3, 2)
    assert strip_citations(s) == "You get 25 days off and a card ."


def test_split_sentences_handles_bullets() -> None:
    assert split_sentences("First fact [1]. Second fact [2].\n- third item [1]") == [
        "First fact [1].",
        "Second fact [2].",
        "third item [1]",
    ]


def test_verify_answer_scores_each_citation() -> None:
    answer = "Everyone gets 25 days off a year [1]. Laptops are bought with Brex [2]."
    sources = {
        1: Source("take at least 25 days off a year"),
        2: Source("Laptops are not covered, ask ops"),
    }
    v = verify_answer(answer, {1: _cite(1), 2: _cite(2)}, sources, OverlapScorer(), threshold=0.6)
    assert [c.supported for c in v.sentences] == [True, False]
    assert v.supported_fraction == 0.5
    assert v.citation_precision == 0.5


def test_source_windows_are_short_and_keep_the_heading() -> None:
    src = Source("One a. Two b.\n- Three c", "Payroll > UK")
    assert source_windows(src, 2) == [
        "Payroll > UK. One a.",
        "Payroll > UK. Two b.",
        "Payroll > UK. - Three c",
        "Payroll > UK. One a. Two b.",
        "Payroll > UK. Two b. - Three c",
    ]


def test_source_windows_zero_means_whole_passage() -> None:
    assert source_windows(Source("One a. Two b."), 0) == ["One a. Two b."]
    assert source_windows(Source("One a."), 3) == ["One a."]


def test_verify_counts_uncited_factual_sentences() -> None:
    v = verify_answer(
        "Here is how. The limit is five thousand dollars.", {}, {}, OverlapScorer(), 0.5
    )
    assert v.uncited_sentences == 1 and v.sentences == ()


def test_prompt_numbers_sources(service: RAGService) -> None:
    chunks, _ = service.retrieve("Brex limit", service_opts())
    prompt = build_answer_prompt("Brex limit?", chunks)
    assert prompt.startswith("Sources:\n[1] ")
    assert prompt.rstrip().endswith("Question: Brex limit?")


def service_opts():  # type: ignore[no-untyped-def]
    from rag.service import QueryOptions

    return QueryOptions()


# ---- service behaviour ----------------------------------------------------------------
def test_answer_happy_path(service: RAGService) -> None:
    a = service.answer("What is the Brex User Limit per month?")
    assert not a.refused
    assert a.citations and a.citations[0].doc_id == "people/spending.md"
    assert a.verification and a.verification.citation_precision == 1.0
    assert {"encode", "search", "rerank", "generate", "verify", "total"} <= set(a.timings_ms)


def test_model_refusal_token(service: RAGService) -> None:
    a = _with_llm(service, ScriptedLLM(REFUSAL_TOKEN)).answer("What is the Brex limit?")
    assert a.refused and a.refusal_reason == "model_refused" and a.text == NO_CONTEXT_MSG


def test_unsupported_citation_is_withheld(service: RAGService) -> None:
    llm = ScriptedLLM("The office has a rooftop pool and free sushi [1].")
    a = _with_llm(service, llm).answer("What is the Brex limit?")
    assert a.refused and a.refusal_reason == "citations_unsupported"
    assert a.text == UNSUPPORTED_MSG
    assert a.draft == "The office has a rooftop pool and free sushi [1]."


def test_answer_without_citations_is_refused(service: RAGService) -> None:
    a = _with_llm(service, ScriptedLLM("The limit is five thousand dollars.")).answer("Brex limit?")
    assert a.refused and a.refusal_reason == "no_citations"


def test_low_relevance_gate_skips_llm(service: RAGService) -> None:
    llm = ScriptedLLM("should not be called [1].")
    svc = _with_llm(service, llm)
    svc.s = svc.s.model_copy(update={"min_rerank_score": 100.0})
    a = svc.answer("Brex limit?")
    assert a.refused and a.refusal_reason == "low_relevance" and llm.calls == 0


def test_verification_can_be_disabled(service: RAGService) -> None:
    from rag.service import QueryOptions

    a = _with_llm(service, ScriptedLLM("Rooftop pool [1].")).answer(
        "Brex limit?", QueryOptions(verify=False)
    )
    assert not a.refused and a.verification is None


def test_stream_emits_sources_tokens_then_final(service: RAGService) -> None:
    events = list(service.stream("What is the Brex User Limit per month?"))
    assert events[0]["type"] == "sources"
    assert events[-1]["type"] == "final"
    tokens = "".join(e["text"] for e in events if e["type"] == "token")
    assert tokens.strip() == events[-1]["answer"].text


def test_retrieval_cache_hits(service: RAGService) -> None:
    service.answer("What is the Brex limit?")
    service.answer("what is the brex limit?  ")
    assert service.cache.hits == 1


# ---- provider registry ----------------------------------------------------------------
def test_registry_lists_builtin_providers() -> None:
    assert {"openai", "anthropic", "ollama", "openai_compatible", "fake"} <= set(
        available_providers()
    )


def test_unknown_provider_is_a_clear_error() -> None:
    with pytest.raises(LLMError, match="Unknown LLM provider"):
        make_llm(Settings(llm_provider="nope", _env_file=None))  # type: ignore[call-arg]


@pytest.mark.parametrize(
    ("provider", "env"), [("openai", "OPENAI_API_KEY"), ("anthropic", "ANTHROPIC_API_KEY")]
)
def test_api_providers_need_keys(provider: str, env: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(env, raising=False)
    with pytest.raises(LLMError, match=env):
        make_llm(Settings(llm_provider=provider, _env_file=None))  # type: ignore[call-arg]


def test_ollama_needs_no_key() -> None:
    llm = make_llm(Settings(llm_provider="ollama", _env_file=None))  # type: ignore[call-arg]
    assert llm.provider == "ollama" and llm.model


# ---- NLI scorer -------------------------------------------------------------------------
class _StubNLI(NLIScorer):
    """NLIScorer without the model: a window entails the claim only if it is short enough."""

    def __init__(self, window_sentences: int):
        self._window_sentences = window_sentences

    def _entailment(self, pairs: Sequence[tuple[str, str]], batch_size: int = 16) -> list[float]:
        return [0.9 if claim in window and len(window) < 40 else 0.1 for window, claim in pairs]


def test_nli_finds_support_inside_a_long_passage() -> None:
    long = Source("We like offsites. Notice is 30 days. Hand over your work before you leave.")
    other = Source("Payslips are in Sage.")
    pairs = [(long, "Notice is 30 days"), (other, "Notice is 30 days")]
    assert _StubNLI(window_sentences=3).support(pairs) == [0.9, 0.1]
    assert _StubNLI(window_sentences=0).support(pairs) == [0.1, 0.1]
    assert _StubNLI(window_sentences=3).support([]) == []
