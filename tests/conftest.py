"""Shared fixtures: a tiny corpus and an in-memory pipeline built from test doubles."""

from __future__ import annotations

from pathlib import Path

import pytest

from rag.config import Settings
from rag.embeddings import HashingDense, HashingSparse
from rag.factory import Components
from rag.generation.verify import OverlapScorer
from rag.ingest.chunking import MarkdownChunker
from rag.ingest.loaders import iter_documents
from rag.ingest.pipeline import ingest
from rag.llm.fake import FakeLLM
from rag.retrieval.rerank import OverlapReranker
from rag.retrieval.retriever import Retriever
from rag.service import RAGService
from rag.store import VectorStore, make_client

DOCS = {
    "people/time-off.md": """---
title: Time off
---
We offer unlimited time off, but expect you to take at least 25 days off a year.

## Booking

Book time off in the Deel app in Slack. You do not need approval from your manager.
""",
    "people/spending.md": """---
title: Spending money
---
Everyone gets a Brex card with a User Limit of $5,000 per month.

## Laptops

Laptops are not bought on Brex. Ask the ops team in #team-people-and-ops.
""",
    "engineering/incidents.mdx": """---
title: Incidents
---
import { Callout } from 'components'

<Callout type="info">Anyone can declare an incident.</Callout>

## Declaring

Type /incident in any Slack channel to declare an incident. The error code ERR_FLAG_503 means
the flags service is down.
""",
}


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    for rel, text in DOCS.items():
        p = tmp_path / "corpus" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return tmp_path / "corpus"


@pytest.fixture
def settings(corpus: Path) -> Settings:
    return Settings(
        corpus_dir=corpus,
        qdrant_location=":memory:",
        dense_model="hashing",
        rerank_model="overlap",
        nli_model="overlap",
        llm_provider="fake",
        min_rerank_score=-4.0,
        _env_file=None,  # type: ignore[call-arg]
    )


@pytest.fixture
def components(settings: Settings) -> Components:
    store = VectorStore(make_client(":memory:"), "test")
    comps = Components(store, HashingDense(), HashingSparse(), OverlapReranker())
    ingest(
        iter_documents(settings.corpus_dir),
        MarkdownChunker(80, 10),
        comps.dense,
        comps.sparse,
        comps.store,
    )
    return comps


@pytest.fixture
def service(settings: Settings, components: Components) -> RAGService:
    retriever = Retriever(
        components.store, components.dense, components.sparse, components.reranker, candidate_k=10
    )
    return RAGService(settings, retriever, FakeLLM(), OverlapScorer())
