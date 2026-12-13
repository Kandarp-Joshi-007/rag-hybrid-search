"""Cross-encoder reranking.

Bi-encoders (dense retrieval) embed query and chunk *separately*, which is fast but
loses fine-grained interaction. A cross-encoder reads ``[query, chunk]`` together
and outputs one relevance score: much more accurate, but O(candidates) model
calls per query. So we use it only on the ~30 candidates hybrid search returns.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Protocol

from rag.embeddings import _tokens
from rag.models import ScoredChunk


class Reranker(Protocol):
    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


class FastEmbedReranker:
    def __init__(self, model_name: str, cache_dir: str | None = None, batch_size: int = 32):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model_name=model_name, cache_dir=cache_dir)
        self._batch_size = batch_size

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        return [
            float(s) for s in self._model.rerank(query, list(passages), batch_size=self._batch_size)
        ]


class OverlapReranker:
    """Test double: fraction of query terms present in the passage, mapped to a logit-ish range."""

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        q = set(_tokens(query))
        out = []
        for p in passages:
            overlap = len(q & set(_tokens(p))) / (len(q) or 1)
            out.append(overlap * 10 - 5)
        return out


def rerank(
    reranker: Reranker, query: str, candidates: Sequence[ScoredChunk], top_k: int
) -> list[ScoredChunk]:
    if not candidates:
        return []
    scores = reranker.score(query, [c.chunk.embed_text for c in candidates])
    rescored = [
        replace(c, score=s, scores={**c.scores, "rerank": s})
        for c, s in zip(candidates, scores, strict=True)
    ]
    rescored.sort(key=lambda c: c.score, reverse=True)
    return rescored[:top_k]
