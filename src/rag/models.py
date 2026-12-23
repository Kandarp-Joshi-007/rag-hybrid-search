"""Plain data types shared across the pipeline.

Frozen dataclasses keep data immutable as it flows ingest -> retrieve -> generate,
which makes the pipeline easy to reason about and to test.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Document:
    doc_id: str  # stable id: path relative to the corpus root, e.g. "people/time-off.md"
    title: str
    text: str
    section: str  # top-level folder, used for metadata filtering / access control
    content_hash: str
    url: str | None = None


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    heading_path: tuple[str, ...]  # e.g. ("Time off", "How to book")
    text: str  # raw chunk text, what we show to users and the LLM
    position: int  # index of the chunk within its document
    content_hash: str  # hash of the parent document, used for incremental ingestion
    url: str | None = None

    @property
    def breadcrumb(self) -> str:
        return " > ".join((self.title, *self.heading_path))

    @property
    def embed_text(self) -> str:
        """Text that is actually embedded / indexed.

        Prepending the document title and heading breadcrumb ("contextual chunk
        header") lets a chunk like "You get 25 days." match a query about
        "vacation policy" even though the chunk itself never says "vacation".
        """
        return f"{self.breadcrumb}\n\n{self.text}"


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    score: float
    # Per-stage scores, kept for debugging and for the eval report.
    scores: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Citation:
    number: int  # the [n] marker used in the answer
    chunk_id: str
    doc_id: str
    title: str
    heading_path: tuple[str, ...]
    snippet: str
    url: str | None = None


@dataclass(frozen=True)
class SentenceCheck:
    sentence: str
    cited: tuple[int, ...]
    supported: bool
    score: float


@dataclass(frozen=True)
class Verification:
    checked: bool
    supported_fraction: float  # fraction of cited sentences whose citations support them
    citation_precision: float  # fraction of (sentence, citation) pairs that are supported
    uncited_sentences: int
    sentences: tuple[SentenceCheck, ...] = ()


@dataclass(frozen=True)
class Answer:
    question: str
    text: str
    refused: bool
    refusal_reason: str | None
    citations: tuple[Citation, ...]
    verification: Verification | None
    retrieved: tuple[ScoredChunk, ...]
    draft: str | None = None  # the model's raw answer when we refused it after verification
    provider: str | None = None
    model: str | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)
