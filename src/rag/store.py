"""Qdrant vector store: one collection, two named vectors per point.

    point = {
        "dense": [384 floats],           # semantic
        "bm25":  {indices, values},      # lexical (sparse, IDF applied by Qdrant)
        payload: chunk text + metadata   # doc_id, section, acl, heading_path, ...
    }

Hybrid search runs *inside Qdrant* with the Query API: two ``Prefetch`` legs
(dense, bm25) fused with Reciprocal Rank Fusion. One round trip, no score
normalisation headaches, and metadata filters apply to both legs.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from qdrant_client import QdrantClient, models

from rag.embeddings import SparseVec
from rag.models import Chunk, ScoredChunk

DENSE = "dense"
SPARSE = "bm25"


@dataclass(frozen=True)
class SearchFilter:
    sections: tuple[str, ...] = ()
    doc_ids: tuple[str, ...] = ()
    # Access control: a chunk is visible if it is public or shares a group with the user.
    user_groups: tuple[str, ...] | None = None

    def to_qdrant(self) -> models.Filter | None:
        must: list[models.Condition] = []
        if self.sections:
            must.append(
                models.FieldCondition(key="section", match=models.MatchAny(any=list(self.sections)))
            )
        if self.doc_ids:
            must.append(
                models.FieldCondition(key="doc_id", match=models.MatchAny(any=list(self.doc_ids)))
            )
        if self.user_groups is not None:
            must.append(
                models.FieldCondition(
                    key="acl", match=models.MatchAny(any=["public", *self.user_groups])
                )
            )
        return models.Filter(must=must) if must else None


def make_client(location: str, api_key: str | None = None) -> QdrantClient:
    if location == ":memory:":
        return QdrantClient(location=":memory:")
    if location.startswith("local:"):
        return QdrantClient(path=location.removeprefix("local:"))
    return QdrantClient(url=location, api_key=api_key, timeout=30)


def _payload(chunk: Chunk, acl: Sequence[str]) -> dict:
    return {
        "chunk_id": chunk.chunk_id,
        "doc_id": chunk.doc_id,
        "title": chunk.title,
        "section": chunk.section,
        "heading_path": list(chunk.heading_path),
        "text": chunk.text,
        "position": chunk.position,
        "content_hash": chunk.content_hash,
        "url": chunk.url,
        "acl": list(acl),
    }


def _chunk_from_payload(p: dict) -> Chunk:
    return Chunk(
        chunk_id=p["chunk_id"],
        doc_id=p["doc_id"],
        title=p["title"],
        section=p["section"],
        heading_path=tuple(p.get("heading_path") or ()),
        text=p["text"],
        position=p["position"],
        content_hash=p["content_hash"],
        url=p.get("url"),
    )


def _sparse(v: SparseVec) -> models.SparseVector:
    return models.SparseVector(indices=v.indices, values=v.values)


class VectorStore:
    def __init__(self, client: QdrantClient, collection: str):
        self.client = client
        self.collection = collection

    # ---- schema ---------------------------------------------------------------------
    def ensure_collection(self, dense_dim: int) -> None:
        if self.client.collection_exists(self.collection):
            return
        self.client.create_collection(
            self.collection,
            vectors_config={
                DENSE: models.VectorParams(size=dense_dim, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        # Payload indexes make filtered search fast on a Qdrant server; embedded
        # (local) mode ignores them and warns, so we silence that warning.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            self._create_payload_indexes()

    def _create_payload_indexes(self) -> None:
        for field, schema in (
            ("doc_id", models.PayloadSchemaType.KEYWORD),
            ("section", models.PayloadSchemaType.KEYWORD),
            ("acl", models.PayloadSchemaType.KEYWORD),
        ):
            self.client.create_payload_index(self.collection, field, field_schema=schema)

    def drop(self) -> None:
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)

    # ---- writes ---------------------------------------------------------------------
    def upsert(
        self,
        chunks: Sequence[Chunk],
        dense: Sequence[list[float]],
        sparse: Sequence[SparseVec],
        acls: Sequence[Sequence[str]],
        batch_size: int = 256,
    ) -> None:
        points = [
            models.PointStruct(
                id=c.chunk_id,
                vector={DENSE: d, SPARSE: _sparse(s)},
                payload=_payload(c, acl),
            )
            for c, d, s, acl in zip(chunks, dense, sparse, acls, strict=True)
        ]
        for i in range(0, len(points), batch_size):
            self.client.upsert(self.collection, points=points[i : i + batch_size], wait=True)

    def delete_docs(self, doc_ids: Iterable[str]) -> None:
        ids = list(doc_ids)
        if not ids:
            return
        self.client.delete(
            self.collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[models.FieldCondition(key="doc_id", match=models.MatchAny(any=ids))]
                )
            ),
            wait=True,
        )

    def indexed_hashes(self) -> dict[str, str]:
        """doc_id -> content_hash for everything currently indexed."""
        result: dict[str, str] = {}
        offset = None
        while True:
            points, offset = self.client.scroll(
                self.collection,
                limit=1024,
                offset=offset,
                with_payload=["doc_id", "content_hash"],
                with_vectors=False,
            )
            for p in points:
                result[p.payload["doc_id"]] = p.payload["content_hash"]
            if offset is None:
                return result

    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count

    # ---- reads ----------------------------------------------------------------------
    def _to_scored(self, points: list[models.ScoredPoint], stage: str) -> list[ScoredChunk]:
        return [
            ScoredChunk(_chunk_from_payload(p.payload), float(p.score), {stage: float(p.score)})
            for p in points
        ]

    def search_dense(
        self, vector: list[float], limit: int, flt: SearchFilter | None = None
    ) -> list[ScoredChunk]:
        res = self.client.query_points(
            self.collection,
            query=vector,
            using=DENSE,
            limit=limit,
            query_filter=flt.to_qdrant() if flt else None,
            with_payload=True,
        )
        return self._to_scored(res.points, "dense")

    def search_sparse(
        self, vector: SparseVec, limit: int, flt: SearchFilter | None = None
    ) -> list[ScoredChunk]:
        res = self.client.query_points(
            self.collection,
            query=_sparse(vector),
            using=SPARSE,
            limit=limit,
            query_filter=flt.to_qdrant() if flt else None,
            with_payload=True,
        )
        return self._to_scored(res.points, "bm25")

    def search_hybrid(
        self,
        dense: list[float],
        sparse: SparseVec,
        limit: int,
        candidate_k: int,
        flt: SearchFilter | None = None,
    ) -> list[ScoredChunk]:
        q_filter = flt.to_qdrant() if flt else None
        res = self.client.query_points(
            self.collection,
            prefetch=[
                models.Prefetch(query=dense, using=DENSE, limit=candidate_k, filter=q_filter),
                models.Prefetch(
                    query=_sparse(sparse), using=SPARSE, limit=candidate_k, filter=q_filter
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )
        return self._to_scored(res.points, "rrf")
