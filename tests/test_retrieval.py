from __future__ import annotations

import pytest

from rag.embeddings import HashingDense, HashingSparse
from rag.factory import Components
from rag.ingest.chunking import MarkdownChunker
from rag.ingest.loaders import iter_documents
from rag.ingest.pipeline import acl_from_rules, ingest
from rag.retrieval.rerank import OverlapReranker
from rag.retrieval.retriever import Retriever
from rag.store import SearchFilter, VectorStore, make_client

pytestmark = pytest.mark.unit


def _retriever(c: Components) -> Retriever:
    return Retriever(c.store, c.dense, c.sparse, c.reranker, candidate_k=10)


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid", "hybrid_rerank"])
def test_every_mode_finds_the_exact_keyword(components: Components, mode: str) -> None:
    res = _retriever(components).retrieve("what does ERR_FLAG_503 mean", 3, mode)  # type: ignore[arg-type]
    assert res.chunks, mode
    assert res.chunks[0].chunk.doc_id == "engineering/incidents.mdx"
    assert "search" in res.timings_ms


def test_rerank_records_stage_scores(components: Components) -> None:
    res = _retriever(components).retrieve("Brex user limit per month", 2, "hybrid_rerank")
    top = res.chunks[0]
    assert top.chunk.doc_id == "people/spending.md"
    assert {"rrf", "rerank"} <= set(top.scores)
    assert res.chunks == sorted(res.chunks, key=lambda c: c.score, reverse=True)


def test_section_filter(components: Components) -> None:
    flt = SearchFilter(sections=("engineering",))
    res = _retriever(components).retrieve("time off days", 5, "hybrid", flt)
    assert res.chunks and all(c.chunk.section == "engineering" for c in res.chunks)


def test_acl_filter_hides_restricted_docs(settings) -> None:  # type: ignore[no-untyped-def]
    store = VectorStore(make_client(":memory:"), "acl")
    comps = Components(store, HashingDense(), HashingSparse(), OverlapReranker())
    ingest(
        iter_documents(settings.corpus_dir),
        MarkdownChunker(80, 10),
        comps.dense,
        comps.sparse,
        store,
        acl=acl_from_rules({"people/*": ["people-ops"]}),
    )
    r = _retriever(comps)
    outsider = r.retrieve("Brex user limit", 5, "hybrid", SearchFilter(user_groups=("eng",)))
    assert all(not c.chunk.doc_id.startswith("people/") for c in outsider.chunks)
    insider = r.retrieve("Brex user limit", 5, "hybrid", SearchFilter(user_groups=("people-ops",)))
    assert insider.chunks[0].chunk.doc_id == "people/spending.md"


def test_hybrid_rerank_requires_reranker(components: Components) -> None:
    r = Retriever(components.store, components.dense, components.sparse, None)
    with pytest.raises(ValueError):
        r.retrieve("x", 3, "hybrid_rerank")
