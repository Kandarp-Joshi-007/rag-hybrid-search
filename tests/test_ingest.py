from __future__ import annotations

from pathlib import Path

import pytest

from rag.embeddings import HashingDense, HashingSparse
from rag.ingest.chunking import FixedChunker, MarkdownChunker, split_sections
from rag.ingest.loaders import clean_markdown, iter_documents
from rag.ingest.pipeline import acl_from_rules, ingest
from rag.models import Document
from rag.store import VectorStore, make_client

pytestmark = pytest.mark.unit


def _doc(text: str, doc_id: str = "a/b.md") -> Document:
    return Document(doc_id, "Title", text, "a", "h1")


def test_clean_markdown_strips_front_matter_mdx_and_links() -> None:
    raw = """---
title: Hello
---
import X from 'y'

<Callout>Keep **this** text</Callout> and a [link](https://x.y) <Img src="a" />

```python
<not-a-tag> stays in code
```
"""
    text, meta = clean_markdown(raw)
    assert meta == {"title": "Hello"}
    assert "import" not in text
    assert "Keep **this** text" in text
    assert "and a link" in text
    assert "<Img" not in text
    assert "<not-a-tag> stays in code" in text


def test_iter_documents_sets_ids_sections_and_titles(corpus: Path) -> None:
    docs = {d.doc_id: d for d in iter_documents(corpus, url_prefix="https://h.com/handbook")}
    assert set(docs) == {"people/time-off.md", "people/spending.md", "engineering/incidents.mdx"}
    assert docs["people/time-off.md"].title == "Time off"
    assert docs["people/time-off.md"].section == "people"
    assert docs["people/time-off.md"].url == "https://h.com/handbook/people/time-off"


def test_split_sections_tracks_heading_path_and_ignores_code() -> None:
    text = "intro\n\n# A\n\none\n\n## B\n\ntwo\n\n```\n# not a heading\n```\n\n# C\n\nthree"
    sections = split_sections(text)
    assert [s.heading_path for s in sections] == [(), ("A",), ("A", "B"), ("C",)]
    assert "# not a heading" in sections[2].body


def test_markdown_chunker_respects_budget_and_keeps_context() -> None:
    para = " ".join(f"Sentence number {i} is here." for i in range(60))  # ~300 words
    chunks = MarkdownChunker(max_words=80, overlap_words=10).split(_doc(f"# Policy\n\n{para}"))
    assert len(chunks) > 3
    assert all(len(c.text.split()) <= 90 for c in chunks)  # budget + sentence overlap
    assert all(c.heading_path == ("Policy",) for c in chunks)
    assert chunks[0].embed_text.startswith("Title > Policy")
    # overlap is sentence aligned: each chunk after the first starts with a full sentence
    assert all(c.text.startswith("Sentence number") for c in chunks)


def test_chunk_ids_are_deterministic() -> None:
    d = _doc("# A\n\nhello world " * 50)
    assert [c.chunk_id for c in MarkdownChunker().split(d)] == [
        c.chunk_id for c in MarkdownChunker().split(d)
    ]


def test_fixed_chunker_windows() -> None:
    chunks = FixedChunker(max_words=10, overlap_words=2).split(_doc(" ".join(map(str, range(25)))))
    assert [c.text.split()[0] for c in chunks] == ["0", "8", "16"]


def test_chunker_rejects_bad_overlap() -> None:
    with pytest.raises(ValueError):
        MarkdownChunker(max_words=10, overlap_words=10)


def test_incremental_ingest(corpus: Path) -> None:
    store = VectorStore(make_client(":memory:"), "inc")
    dense, sparse, chunker = HashingDense(), HashingSparse(), MarkdownChunker(80, 10)

    first = ingest(iter_documents(corpus), chunker, dense, sparse, store)
    assert (first.added, first.updated, first.unchanged) == (3, 0, 0)
    n = store.count()

    again = ingest(iter_documents(corpus), chunker, dense, sparse, store)
    assert (again.added, again.updated, again.unchanged, again.chunks_written) == (0, 0, 3, 0)
    assert store.count() == n

    (corpus / "people/time-off.md").write_text(
        "---\ntitle: Time off\n---\nNow 30 days minimum off."
    )
    (corpus / "people/spending.md").unlink()
    changed = ingest(iter_documents(corpus), chunker, dense, sparse, store)
    assert (changed.updated, changed.unchanged, changed.deleted) == (1, 1, 1)
    assert set(store.indexed_hashes()) == {"people/time-off.md", "engineering/incidents.mdx"}


def test_acl_rules_first_match_wins() -> None:
    resolve = acl_from_rules({"people/*": ["people-ops"], "*": ["everyone"]})
    assert resolve(_doc("x", "people/pay.md")) == ["people-ops"]
    assert resolve(_doc("x", "eng/x.md")) == ["everyone"]
