"""RAGService: retrieve -> gate -> generate -> verify, with caching and tracing.

Three layers of "don't make things up":

1. Retrieval gate   - if the best reranked chunk scores below ``min_rerank_score``,
                      refuse *before* calling the LLM (cheap, and stops the model
                      from improvising on irrelevant context).
2. Prompted refusal - the prompt tells the model to answer INSUFFICIENT_CONTEXT
                      when the sources don't contain the answer.
3. Verification     - every cited sentence is checked against its source; if too
                      few are supported, the answer is withheld and the draft is
                      returned separately for debugging.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import Any

from rag.cache import TTLCache
from rag.config import RetrievalMode, Settings
from rag.generation.prompts import REFUSAL_TOKEN, SYSTEM_PROMPT, build_answer_prompt
from rag.generation.verify import Source, SupportScorer, extract_citations, verify_answer
from rag.llm.base import LLM, Message
from rag.models import Answer, Citation, ScoredChunk, Verification
from rag.retrieval.retriever import Retriever
from rag.store import SearchFilter
from rag.tracing import Tracer

NO_CONTEXT_MSG = "I couldn't find anything in the handbook that answers this question."
UNSUPPORTED_MSG = (
    "I found related material, but I couldn't verify an answer against the sources, "
    "so I'm not going to guess."
)


@dataclass(frozen=True)
class QueryOptions:
    mode: RetrievalMode | None = None
    top_k: int | None = None
    flt: SearchFilter | None = None
    verify: bool = True


class RAGService:
    def __init__(
        self,
        settings: Settings,
        retriever: Retriever,
        llm: LLM,
        scorer: SupportScorer | None,
        tracer: Tracer | None = None,
    ):
        self.s = settings
        self.retriever = retriever
        self.llm = llm
        self.scorer = scorer
        self.tracer = tracer or Tracer()
        self.cache: TTLCache[list[ScoredChunk]] = TTLCache(
            settings.cache_max_items, settings.cache_ttl_s
        )

    # ---- retrieval -------------------------------------------------------------------
    def retrieve(self, question: str, opts: QueryOptions) -> tuple[list[ScoredChunk], dict]:
        mode = opts.mode or self.s.retrieval_mode
        top_k = opts.top_k or self.s.top_k
        key = f"{mode}|{top_k}|{opts.flt}|{question.strip().lower()}"
        if (hit := self.cache.get(key)) is not None:
            return hit, {"cache_hit": 1.0}
        with self.tracer.span("retrieve", as_type="retriever", input=question) as span:
            res = self.retriever.retrieve(question, top_k, mode, opts.flt)
            span.update(
                output=[c.chunk.doc_id for c in res.chunks],
                metadata={"mode": mode, "timings_ms": res.timings_ms},
            )
        self.cache.set(key, res.chunks)
        return res.chunks, res.timings_ms

    def _gate(self, chunks: list[ScoredChunk]) -> str | None:
        if not chunks:
            return "no_results"
        top = chunks[0].scores.get("rerank")
        if top is not None and top < self.s.min_rerank_score:
            return "low_relevance"
        return None

    # ---- generation ------------------------------------------------------------------
    def _messages(self, question: str, chunks: list[ScoredChunk]) -> list[Message]:
        return [
            Message("system", SYSTEM_PROMPT),
            Message("user", build_answer_prompt(question, chunks)),
        ]

    @staticmethod
    def _citations(text: str, chunks: list[ScoredChunk]) -> dict[int, Citation]:
        used = sorted({n for n in extract_citations(text) if 1 <= n <= len(chunks)})
        out = {}
        for n in used:
            c = chunks[n - 1].chunk
            out[n] = Citation(
                number=n,
                chunk_id=c.chunk_id,
                doc_id=c.doc_id,
                title=c.title,
                heading_path=c.heading_path,
                snippet=c.text[:300],
                url=c.url,
            )
        return out

    def _finalize(
        self,
        question: str,
        text: str,
        chunks: list[ScoredChunk],
        timings: dict[str, float],
        verify: bool,
    ) -> Answer:
        base = Answer(
            question=question,
            text=text.strip(),
            refused=False,
            refusal_reason=None,
            citations=(),
            verification=None,
            retrieved=tuple(chunks),
            provider=self.llm.provider,
            model=self.llm.model,
            timings_ms=timings,
        )
        if REFUSAL_TOKEN in text:
            return replace(base, text=NO_CONTEXT_MSG, refused=True, refusal_reason="model_refused")

        cites = self._citations(text, chunks)
        verification: Verification | None = None
        if verify and self.scorer is not None and self.s.verifier != "none":
            t = time.perf_counter()
            with self.tracer.span("verify_citations", as_type="evaluator") as span:
                verification = verify_answer(
                    text,
                    cites,
                    {
                        n: Source(chunks[n - 1].chunk.text, chunks[n - 1].chunk.breadcrumb)
                        for n in cites
                    },
                    self.scorer,
                    self.s.support_threshold,
                )
                span.update(
                    output={
                        "supported_fraction": verification.supported_fraction,
                        "citation_precision": verification.citation_precision,
                    }
                )
            timings["verify"] = round((time.perf_counter() - t) * 1000, 1)
            if not cites or verification.supported_fraction < self.s.min_supported_fraction:
                return replace(
                    base,
                    text=UNSUPPORTED_MSG,
                    refused=True,
                    refusal_reason="no_citations" if not cites else "citations_unsupported",
                    citations=tuple(cites.values()),
                    verification=verification,
                    draft=text.strip(),
                )
        return replace(base, citations=tuple(cites.values()), verification=verification)

    def answer(self, question: str, opts: QueryOptions | None = None) -> Answer:
        opts = opts or QueryOptions()
        t0 = time.perf_counter()
        with self.tracer.span("rag_query", input=question) as root:
            chunks, timings = self.retrieve(question, opts)
            timings = dict(timings)
            if reason := self._gate(chunks):
                ans = Answer(
                    question=question,
                    text=NO_CONTEXT_MSG,
                    refused=True,
                    refusal_reason=reason,
                    citations=(),
                    verification=None,
                    retrieved=tuple(chunks),
                    timings_ms=timings,
                )
            else:
                t = time.perf_counter()
                messages = self._messages(question, chunks)
                with self.tracer.span(
                    "generate",
                    as_type="generation",
                    model=self.llm.model,
                    input=messages[-1].content,
                ) as gen:
                    text = self.llm.complete(
                        messages,
                        temperature=self.s.llm_temperature,
                        max_tokens=self.s.llm_max_tokens,
                    )
                    gen.update(output=text)
                timings["generate"] = round((time.perf_counter() - t) * 1000, 1)
                ans = self._finalize(question, text, chunks, timings, opts.verify)
            timings["total"] = round((time.perf_counter() - t0) * 1000, 1)
            root.update(output={"text": ans.text, "refused": ans.refused})
        return ans

    def stream(self, question: str, opts: QueryOptions | None = None) -> Iterator[dict[str, Any]]:
        """Yield events: sources -> token* -> final.

        Tokens are streamed as they arrive for low perceived latency; verification
        needs the full text, so it runs at the end and the ``final`` event is
        authoritative (a client must replace the streamed text if ``refused``).
        """
        opts = opts or QueryOptions()
        t0 = time.perf_counter()
        chunks, timings = self.retrieve(question, opts)
        timings = dict(timings)
        yield {
            "type": "sources",
            "sources": [
                {"n": i, "doc_id": c.chunk.doc_id, "title": c.chunk.title, "score": c.score}
                for i, c in enumerate(chunks, start=1)
            ],
        }
        if reason := self._gate(chunks):
            yield {
                "type": "final",
                "answer": Answer(
                    question,
                    NO_CONTEXT_MSG,
                    True,
                    reason,
                    (),
                    None,
                    tuple(chunks),
                    timings_ms=timings,
                ),
            }
            return
        parts: list[str] = []
        t = time.perf_counter()
        for delta in self.llm.stream(
            self._messages(question, chunks),
            temperature=self.s.llm_temperature,
            max_tokens=self.s.llm_max_tokens,
        ):
            parts.append(delta)
            yield {"type": "token", "text": delta}
        timings["generate"] = round((time.perf_counter() - t) * 1000, 1)
        ans = self._finalize(question, "".join(parts), chunks, timings, opts.verify)
        timings["total"] = round((time.perf_counter() - t0) * 1000, 1)
        yield {"type": "final", "answer": ans}
