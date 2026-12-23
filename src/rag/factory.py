"""Wire components together from Settings (the composition root).

Keeping construction here means every other module receives its dependencies
as arguments, which is what makes them easy to unit test with fakes.
"""

from __future__ import annotations

from dataclasses import dataclass

from rag.config import Settings
from rag.embeddings import DenseEncoder, SparseEncoder, make_encoders
from rag.generation.verify import LLMJudgeScorer, NLIScorer, OverlapScorer, SupportScorer
from rag.llm.base import LLM, make_llm
from rag.retrieval.rerank import FastEmbedReranker, OverlapReranker, Reranker
from rag.retrieval.retriever import Retriever
from rag.service import RAGService
from rag.store import VectorStore, make_client
from rag.tracing import Tracer


@dataclass
class Components:
    store: VectorStore
    dense: DenseEncoder
    sparse: SparseEncoder
    reranker: Reranker | None


def _cache(s: Settings) -> str | None:
    return str(s.model_cache_dir) if s.model_cache_dir else None


def build_components(s: Settings, with_reranker: bool = True) -> Components:
    store = VectorStore(make_client(s.qdrant_location, s.qdrant_api_key), s.collection)
    dense, sparse = make_encoders(s)
    reranker: Reranker | None = None
    if with_reranker:
        reranker = (
            OverlapReranker()
            if s.rerank_model == "overlap"
            else FastEmbedReranker(s.rerank_model, _cache(s))
        )
    return Components(store, dense, sparse, reranker)


def build_retriever(s: Settings, c: Components) -> Retriever:
    return Retriever(c.store, c.dense, c.sparse, c.reranker, candidate_k=s.candidate_k)


def build_scorer(s: Settings, llm: LLM) -> SupportScorer | None:
    if s.verifier == "none":
        return None
    if s.verifier == "llm":
        return LLMJudgeScorer(llm)
    if s.nli_model == "overlap":
        return OverlapScorer()
    return NLIScorer(
        s.nli_model, _cache(s), s.nli_revision, window_sentences=s.nli_window_sentences
    )


def build_service(s: Settings, c: Components | None = None) -> RAGService:
    c = c or build_components(s)
    llm = make_llm(s)
    return RAGService(s, build_retriever(s, c), llm, build_scorer(s, llm), Tracer())
