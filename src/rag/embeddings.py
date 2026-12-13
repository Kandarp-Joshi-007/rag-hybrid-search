"""Dense and sparse encoders.

* Dense (semantic): ``BAAI/bge-small-en-v1.5`` via fastembed (ONNX, CPU, ~67 MB).
  Captures meaning: "vacation" ~ "time off".
* Sparse (lexical): ``Qdrant/bm25`` via fastembed. Produces term-frequency weights
  with BM25 length normalisation; Qdrant applies the IDF part server-side
  (``Modifier.IDF``), so IDF stays correct as the corpus grows.
  Captures exact terms: error codes, product names, acronyms.

The ``Hashing*`` encoders are dependency-free stand-ins used by unit tests so the
whole pipeline can run without downloading any model.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from rag.config import Settings


@dataclass(frozen=True)
class SparseVec:
    indices: list[int]
    values: list[float]


class DenseEncoder(Protocol):
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class SparseEncoder(Protocol):
    def embed_documents(self, texts: Sequence[str]) -> list[SparseVec]: ...

    def embed_query(self, text: str) -> SparseVec: ...


class FastEmbedDense:
    def __init__(self, model_name: str, cache_dir: str | None = None, batch_size: int = 64):
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)
        self._batch_size = batch_size
        self.dim = len(next(iter(self._model.embed(["probe"]))))

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.embed(list(texts), batch_size=self._batch_size)]

    def embed_query(self, text: str) -> list[float]:
        # query_embed applies the model's query instruction/prefix where one exists.
        return next(iter(self._model.query_embed(text))).tolist()


class FastEmbedSparse:
    def __init__(self, model_name: str, cache_dir: str | None = None, batch_size: int = 256):
        from fastembed import SparseTextEmbedding

        self._model = SparseTextEmbedding(model_name=model_name, cache_dir=cache_dir)
        self._batch_size = batch_size

    def embed_documents(self, texts: Sequence[str]) -> list[SparseVec]:
        return [
            SparseVec(e.indices.tolist(), e.values.tolist())
            for e in self._model.embed(list(texts), batch_size=self._batch_size)
        ]

    def embed_query(self, text: str) -> SparseVec:
        e = next(iter(self._model.query_embed(text)))
        return SparseVec(e.indices.tolist(), e.values.tolist())


# --------------------------------------------------------------------------------------
# Test doubles: deterministic, no downloads.
# --------------------------------------------------------------------------------------
_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    [
        "a",
        "an",
        "the",
        "of",
        "to",
        "and",
        "or",
        "in",
        "on",
        "for",
        "is",
        "are",
        "be",
        "we",
        "you",
        "our",
        "it",
        "at",
        "by",
        "with",
        "as",
    ]
)


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


def _bucket(token: str, size: int) -> int:
    return int.from_bytes(hashlib.blake2b(token.encode(), digest_size=8).digest(), "big") % size


class HashingDense:
    """Bag of words + character trigrams hashed into a fixed-size unit vector."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for tok in _tokens(text):
            v[_bucket(tok, self.dim)] += 1.0
            padded = f"#{tok}#"
            for i in range(len(padded) - 2):
                v[_bucket(padded[i : i + 3], self.dim)] += 0.3
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class HashingSparse:
    """Term frequencies keyed by hashed token id (IDF is applied by Qdrant)."""

    def __init__(self, vocab: int = 2**20):
        self.vocab = vocab

    def _vec(self, text: str, tf: bool) -> SparseVec:
        counts = Counter(_bucket(t, self.vocab) for t in _tokens(text))
        idx = sorted(counts)
        return SparseVec(idx, [float(counts[i]) if tf else 1.0 for i in idx])

    def embed_documents(self, texts: Sequence[str]) -> list[SparseVec]:
        return [self._vec(t, tf=True) for t in texts]

    def embed_query(self, text: str) -> SparseVec:
        return self._vec(text, tf=False)


def make_encoders(settings: Settings) -> tuple[DenseEncoder, SparseEncoder]:
    if settings.dense_model == "hashing":
        return HashingDense(), HashingSparse()
    cache = str(settings.model_cache_dir) if settings.model_cache_dir else None
    return (
        FastEmbedDense(settings.dense_model, cache),
        FastEmbedSparse(settings.sparse_model, cache),
    )
