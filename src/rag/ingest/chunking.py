"""Chunking strategies.

Two strategies so the eval can compare them:

* ``FixedChunker``  - the naive baseline: slide a window of N words with overlap.
  Ignores structure, often cuts sentences and tables in half.
* ``MarkdownChunker`` - structure-aware: split on headings first, then pack whole
  paragraphs (or sentences, for huge paragraphs) up to a word budget, with a small
  overlap. Each chunk remembers its heading path, which is prepended at index time
  (see ``Chunk.embed_text``).

Words are used as a cheap, tokenizer-free proxy for tokens (~1.3 tokens/word for
English). bge-small's limit is 512 tokens, so the default 220 words is safe even
after the heading breadcrumb is added.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from typing import Protocol

from rag.models import Chunk, Document

_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_NAMESPACE = uuid.UUID("6f1c2f1e-8a1b-4b7e-9a39-6d1d1d2c7a10")


def make_chunk_id(doc_id: str, content_hash: str, position: int) -> str:
    # Deterministic UUID: re-ingesting the same document yields the same ids,
    # which makes upserts idempotent.
    return str(uuid.uuid5(_NAMESPACE, f"{doc_id}|{content_hash}|{position}"))


class Chunker(Protocol):
    def split(self, doc: Document) -> list[Chunk]: ...


def _word_count(text: str) -> int:
    return len(text.split())


@dataclass(frozen=True)
class _Section:
    heading_path: tuple[str, ...]
    body: str


def split_sections(text: str) -> list[_Section]:
    """Split Markdown into sections by heading, tracking the heading hierarchy."""
    sections: list[_Section] = []
    stack: list[tuple[int, str]] = []
    buf: list[str] = []
    in_code = False

    def flush() -> None:
        body = "\n".join(buf).strip()
        if body:
            sections.append(_Section(tuple(h for _, h in stack), body))
        buf.clear()

    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        match = None if in_code else _HEADING.match(line)
        if match:
            flush()
            level, title = len(match.group(1)), match.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
        else:
            buf.append(line)
    flush()
    return sections


def _split_long_block(block: str, max_words: int) -> list[str]:
    """Split a single oversized paragraph on sentence boundaries, then hard-wrap."""
    pieces: list[str] = []
    current: list[str] = []
    for sentence in _SENTENCE_SPLIT.split(block):
        words = sentence.split()
        if len(words) > max_words:  # pathological sentence (e.g. a giant table row)
            if current:
                pieces.append(" ".join(current))
                current = []
            for i in range(0, len(words), max_words):
                pieces.append(" ".join(words[i : i + max_words]))
            continue
        if len(current) + len(words) > max_words and current:
            pieces.append(" ".join(current))
            current = []
        current.extend(words)
    if current:
        pieces.append(" ".join(current))
    return pieces


def _tail_words(text: str, n: int) -> str:
    """Return whole trailing sentences totalling at most ~n words (for overlap).

    Overlapping on sentence boundaries means no chunk starts mid-sentence.
    """
    if n <= 0:
        return ""
    sentences = _SENTENCE_SPLIT.split(text.replace("\n", " "))
    picked: list[str] = []
    size = 0
    for sentence in reversed(sentences[1:]):  # never repeat the whole previous chunk
        k = _word_count(sentence)
        if size + k > n:
            break
        picked.insert(0, sentence)
        size += k
    return " ".join(picked)


class MarkdownChunker:
    def __init__(self, max_words: int = 220, overlap_words: int = 40) -> None:
        if overlap_words >= max_words:
            raise ValueError("overlap_words must be smaller than max_words")
        self.max_words = max_words
        self.overlap_words = overlap_words

    def split(self, doc: Document) -> list[Chunk]:
        texts: list[tuple[tuple[str, ...], str]] = []
        for section in split_sections(doc.text):
            blocks: list[str] = []
            for para in re.split(r"\n\s*\n", section.body):
                para = para.strip()
                if not para:
                    continue
                if _word_count(para) > self.max_words:
                    blocks.extend(_split_long_block(para, self.max_words))
                else:
                    blocks.append(para)
            texts.extend((section.heading_path, t) for t in self._pack(blocks))
        return [
            Chunk(
                chunk_id=make_chunk_id(doc.doc_id, doc.content_hash, i),
                doc_id=doc.doc_id,
                title=doc.title,
                section=doc.section,
                heading_path=path,
                text=text,
                position=i,
                content_hash=doc.content_hash,
                url=doc.url,
            )
            for i, (path, text) in enumerate(texts)
        ]

    def _pack(self, blocks: list[str]) -> list[str]:
        chunks: list[str] = []
        current: list[str] = []
        size = 0
        for block in blocks:
            n = _word_count(block)
            if current and size + n > self.max_words:
                chunks.append("\n\n".join(current))
                overlap = _tail_words(chunks[-1], self.overlap_words)
                current = [overlap] if overlap else []
                size = _word_count(overlap)
            current.append(block)
            size += n
        if current:
            text = "\n\n".join(current)
            # Drop a trailing chunk that is pure overlap of the previous one.
            if not chunks or not chunks[-1].endswith(text):
                chunks.append(text)
        return chunks


class FixedChunker:
    """Baseline: fixed-size word windows, no awareness of structure."""

    def __init__(self, max_words: int = 220, overlap_words: int = 40) -> None:
        if overlap_words >= max_words:
            raise ValueError("overlap_words must be smaller than max_words")
        self.max_words = max_words
        self.step = max_words - overlap_words

    def split(self, doc: Document) -> list[Chunk]:
        words = doc.text.split()
        chunks: list[Chunk] = []
        for i, start in enumerate(range(0, max(len(words), 1), self.step)):
            window = words[start : start + self.max_words]
            if not window:
                break
            chunks.append(
                Chunk(
                    chunk_id=make_chunk_id(doc.doc_id, doc.content_hash, i),
                    doc_id=doc.doc_id,
                    title=doc.title,
                    section=doc.section,
                    heading_path=(),
                    text=" ".join(window),
                    position=i,
                    content_hash=doc.content_hash,
                    url=doc.url,
                )
            )
            if start + self.max_words >= len(words):
                break
        return chunks


def make_chunker(kind: str, max_words: int, overlap_words: int) -> Chunker:
    if kind == "markdown":
        return MarkdownChunker(max_words, overlap_words)
    if kind == "fixed":
        return FixedChunker(max_words, overlap_words)
    raise ValueError(f"Unknown chunker: {kind}")
