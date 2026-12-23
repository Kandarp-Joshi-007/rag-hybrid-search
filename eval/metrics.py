"""Retrieval metrics and relevance judgement.

Relevance is judged at *chunk* level but defined in a chunking-independent way:
a retrieved chunk is relevant to a question if it comes from one of the gold
documents AND contains one of the question's evidence phrases (after
normalisation). That lets us compare chunking strategies on the same labels.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from rag.models import ScoredChunk

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def normalize(text: str) -> str:
    return _NON_ALNUM.sub(" ", text.lower()).strip()


@dataclass(frozen=True)
class EvalQuestion:
    id: str
    question: str
    category: str
    answerable: bool
    gold_docs: tuple[str, ...]
    evidence: tuple[str, ...]
    reference_answer: str | None
    # "tune" questions may be used to choose settings; "holdout" ones only to report scores.
    split: str = "holdout"

    @classmethod
    def from_json(cls, d: dict) -> EvalQuestion:
        return cls(
            id=d["id"],
            question=d["question"],
            category=d["category"],
            answerable=d["answerable"],
            gold_docs=tuple(d["gold_docs"]),
            evidence=tuple(d["evidence"]),
            reference_answer=d.get("reference_answer"),
            split=d.get("split", "holdout"),
        )


def is_relevant(q: EvalQuestion, chunk_doc_id: str, chunk_text: str) -> bool:
    if chunk_doc_id not in q.gold_docs:
        return False
    text = normalize(chunk_text)
    return any(normalize(e) in text for e in q.evidence)


def relevance_vector(q: EvalQuestion, retrieved: Sequence[ScoredChunk]) -> list[bool]:
    return [is_relevant(q, r.chunk.doc_id, r.chunk.text) for r in retrieved]


def hit_at_k(rel: Sequence[bool], k: int) -> float:
    """1 if any relevant chunk is in the top k. With one evidence-bearing chunk per
    question (the usual case here) this equals recall@k."""
    return 1.0 if any(rel[:k]) else 0.0


def reciprocal_rank(rel: Sequence[bool], k: int = 10) -> float:
    for i, r in enumerate(rel[:k], start=1):
        if r:
            return 1.0 / i
    return 0.0


def doc_hit_at_k(q: EvalQuestion, retrieved: Sequence[ScoredChunk], k: int) -> float:
    return 1.0 if any(r.chunk.doc_id in q.gold_docs for r in retrieved[:k]) else 0.0


def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, round(p / 100 * (len(s) - 1))))
    return s[idx]


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0
