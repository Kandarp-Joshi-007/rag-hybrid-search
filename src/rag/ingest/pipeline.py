"""Incremental ingestion.

Re-embedding a whole corpus on every change is slow and costs money with API
embeddings. Instead each point stores the content hash of its source document:

    new doc            -> embed + insert
    changed doc        -> delete its old chunks, embed + insert new ones
    unchanged doc      -> skip
    doc removed on disk -> delete its chunks (only with prune=True)
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path

import yaml

from rag.embeddings import DenseEncoder, SparseEncoder
from rag.ingest.chunking import Chunker
from rag.models import Chunk, Document
from rag.store import VectorStore

log = logging.getLogger(__name__)

AclResolver = Callable[[Document], list[str]]


def default_acl(_: Document) -> list[str]:
    return ["public"]


def acl_from_rules(rules: dict[str, list[str]]) -> AclResolver:
    """Map doc_id glob patterns to groups, e.g. {"people/*": ["people-ops"]}.

    First matching pattern wins; unmatched documents are public. In a real company
    these would come from the source system's permissions (Confluence, Drive, ...).
    """

    def resolve(doc: Document) -> list[str]:
        for pattern, groups in rules.items():
            if fnmatch(doc.doc_id, pattern):
                return list(groups)
        return ["public"]

    return resolve


def load_acl(path: Path | None) -> AclResolver:
    if path is None:
        return default_acl
    rules = yaml.safe_load(path.read_text()) or {}
    return acl_from_rules({str(k): [str(g) for g in v] for k, v in rules.items()})


@dataclass(frozen=True)
class IngestReport:
    added: int
    updated: int
    unchanged: int
    deleted: int
    chunks_written: int
    seconds: float


def ingest(
    docs: Iterable[Document],
    chunker: Chunker,
    dense: DenseEncoder,
    sparse: SparseEncoder,
    store: VectorStore,
    acl: AclResolver = default_acl,
    prune: bool = True,
    batch_docs: int = 64,
) -> IngestReport:
    t0 = time.perf_counter()
    store.ensure_collection(dense.dim)
    existing = store.indexed_hashes()
    seen: set[str] = set()
    added = updated = unchanged = written = 0

    pending: list[tuple[Document, list[Chunk]]] = []

    def flush() -> int:
        if not pending:
            return 0
        chunks = [c for _, cs in pending for c in cs]
        acls = [acl(d) for d, cs in pending for _ in cs]
        texts = [c.embed_text for c in chunks]
        store.delete_docs(d.doc_id for d, _ in pending if d.doc_id in existing)
        if chunks:
            store.upsert(chunks, dense.embed_documents(texts), sparse.embed_documents(texts), acls)
        pending.clear()
        return len(chunks)

    for doc in docs:
        seen.add(doc.doc_id)
        old = existing.get(doc.doc_id)
        if old == doc.content_hash:
            unchanged += 1
            continue
        if old is None:
            added += 1
        else:
            updated += 1
        pending.append((doc, chunker.split(doc)))
        if len(pending) >= batch_docs:
            written += flush()
            log.info("ingest progress: %d docs, %d chunks", added + updated, written)
    written += flush()

    removed = [d for d in existing if d not in seen] if prune else []
    store.delete_docs(removed)

    return IngestReport(
        added=added,
        updated=updated,
        unchanged=unchanged,
        deleted=len(removed),
        chunks_written=written,
        seconds=round(time.perf_counter() - t0, 2),
    )
