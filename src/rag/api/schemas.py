"""Request / response schemas (kept separate from internal dataclasses)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from rag.config import RetrievalMode
from rag.models import Answer


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    mode: RetrievalMode | None = None
    top_k: int | None = Field(None, ge=1, le=20)
    sections: list[str] = Field(default_factory=list, max_length=20)
    verify: bool = True


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    mode: RetrievalMode | None = None
    top_k: int = Field(10, ge=1, le=50)
    sections: list[str] = Field(default_factory=list, max_length=20)


class CitationOut(BaseModel):
    number: int
    doc_id: str
    title: str
    heading_path: list[str]
    snippet: str
    url: str | None


class SentenceCheckOut(BaseModel):
    sentence: str
    cited: list[int]
    supported: bool
    score: float


class VerificationOut(BaseModel):
    supported_fraction: float
    citation_precision: float
    uncited_sentences: int
    sentences: list[SentenceCheckOut]


class SourceOut(BaseModel):
    rank: int
    doc_id: str
    title: str
    heading_path: list[str]
    score: float
    scores: dict[str, float]
    text: str


class QueryResponse(BaseModel):
    question: str
    answer: str
    refused: bool
    refusal_reason: str | None
    citations: list[CitationOut]
    verification: VerificationOut | None
    sources: list[SourceOut]
    draft: str | None
    provider: str | None
    model: str | None
    timings_ms: dict[str, float]

    @classmethod
    def from_answer(cls, a: Answer, include_text: bool = True) -> QueryResponse:
        v = a.verification
        return cls(
            question=a.question,
            answer=a.text,
            refused=a.refused,
            refusal_reason=a.refusal_reason,
            citations=[
                CitationOut(
                    number=c.number,
                    doc_id=c.doc_id,
                    title=c.title,
                    heading_path=list(c.heading_path),
                    snippet=c.snippet,
                    url=c.url,
                )
                for c in a.citations
            ],
            verification=(
                VerificationOut(
                    supported_fraction=v.supported_fraction,
                    citation_precision=v.citation_precision,
                    uncited_sentences=v.uncited_sentences,
                    sentences=[
                        SentenceCheckOut(
                            sentence=s.sentence,
                            cited=list(s.cited),
                            supported=s.supported,
                            score=s.score,
                        )
                        for s in v.sentences
                    ],
                )
                if v
                else None
            ),
            sources=sources_out(a.retrieved, include_text),
            draft=a.draft,
            provider=a.provider,
            model=a.model,
            timings_ms=a.timings_ms,
        )


def sources_out(chunks, include_text: bool = True) -> list[SourceOut]:  # type: ignore[no-untyped-def]
    return [
        SourceOut(
            rank=i,
            doc_id=c.chunk.doc_id,
            title=c.chunk.title,
            heading_path=list(c.chunk.heading_path),
            score=c.score,
            scores=c.scores,
            text=c.chunk.text if include_text else "",
        )
        for i, c in enumerate(chunks, start=1)
    ]


class IngestResponse(BaseModel):
    added: int
    updated: int
    unchanged: int
    deleted: int
    chunks_written: int
    seconds: float


class HealthResponse(BaseModel):
    status: str
    collection: str
    points: int
    llm_provider: str
    llm_model: str
    retrieval_mode: str
    verifier: str
