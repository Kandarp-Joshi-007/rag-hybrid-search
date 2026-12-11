"""The retriever: one entry point, four modes (so the eval can ablate them).

bm25           lexical only
dense          semantic only
hybrid         dense + bm25 fused with RRF inside Qdrant
hybrid_rerank  hybrid candidates re-scored by a cross-encoder   <- default
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from rag.config import RetrievalMode
from rag.embeddings import DenseEncoder, SparseEncoder
from rag.models import ScoredChunk
from rag.retrieval.rerank import Reranker, rerank
from rag.store import SearchFilter, VectorStore


@dataclass
class RetrievalResult:
    chunks: list[ScoredChunk]
    mode: RetrievalMode
    timings_ms: dict[str, float] = field(default_factory=dict)


class Retriever:
    def __init__(
        self,
        store: VectorStore,
        dense: DenseEncoder,
        sparse: SparseEncoder,
        reranker: Reranker | None,
        candidate_k: int = 30,
    ):
        self.store = store
        self.dense = dense
        self.sparse = sparse
        self.reranker = reranker
        self.candidate_k = candidate_k

    def retrieve(
        self,
        query: str,
        top_k: int,
        mode: RetrievalMode = "hybrid_rerank",
        flt: SearchFilter | None = None,
    ) -> RetrievalResult:
        timings: dict[str, float] = {}
        t = time.perf_counter()

        def lap(name: str) -> None:
            nonlocal t
            now = time.perf_counter()
            timings[name] = round((now - t) * 1000, 1)
            t = now

        if mode == "bm25":
            q = self.sparse.embed_query(query)
            lap("encode")
            chunks = self.store.search_sparse(q, top_k, flt)
            lap("search")
        elif mode == "dense":
            q = self.dense.embed_query(query)
            lap("encode")
            chunks = self.store.search_dense(q, top_k, flt)
            lap("search")
        elif mode in ("hybrid", "hybrid_rerank"):
            dq, sq = self.dense.embed_query(query), self.sparse.embed_query(query)
            lap("encode")
            limit = self.candidate_k if mode == "hybrid_rerank" else top_k
            chunks = self.store.search_hybrid(dq, sq, limit, self.candidate_k, flt)
            lap("search")
            if mode == "hybrid_rerank":
                if self.reranker is None:
                    raise ValueError("hybrid_rerank mode needs a reranker")
                chunks = rerank(self.reranker, query, chunks, top_k)
                lap("rerank")
        else:
            raise ValueError(f"Unknown retrieval mode: {mode}")

        return RetrievalResult(chunks=chunks, mode=mode, timings_ms=timings)
