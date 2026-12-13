"""Load Markdown / MDX files from a folder into `Document`s.

Real internal docs are messy: YAML front matter, MDX components, links and HTML.
We normalise them into clean text *before* chunking, because noise in the index
hurts BM25 (junk tokens) and embeddings (junk semantics) alike.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator
from pathlib import Path

import yaml

from rag.models import Document

SUPPORTED_SUFFIXES = {".md", ".mdx", ".markdown", ".txt"}

_FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_MDX_IMPORT_EXPORT = re.compile(r"^(import|export)\s.*$", re.MULTILINE)
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
# <Component prop="x" /> (self-closing, possibly multi-line) -> removed
_SELF_CLOSING_TAG = re.compile(r"<[A-Za-z][\w.:-]*(?:\s[^<>]*?)?/>", re.DOTALL)
# <Tag ...> and </Tag> -> removed, inner text kept
_OPEN_OR_CLOSE_TAG = re.compile(r"</?[A-Za-z][\w.:-]*(?:\s[^<>]*?)?>", re.DOTALL)
_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_MANY_BLANK_LINES = re.compile(r"\n{3,}")
_CODE_FENCE = re.compile(r"(```.*?```)", re.DOTALL)


def clean_markdown(raw: str) -> tuple[str, dict]:
    """Return (clean_text, front_matter)."""
    meta: dict = {}
    match = _FRONT_MATTER.match(raw)
    if match:
        try:
            loaded = yaml.safe_load(match.group(1))
            meta = loaded if isinstance(loaded, dict) else {}
        except yaml.YAMLError:
            meta = {}
        raw = raw[match.end() :]

    # Clean prose but leave fenced code blocks untouched.
    parts = _CODE_FENCE.split(raw)
    cleaned: list[str] = []
    for i, part in enumerate(parts):
        if i % 2 == 1:  # odd indices are the captured code fences
            cleaned.append(part)
            continue
        part = _HTML_COMMENT.sub("", part)
        part = _MDX_IMPORT_EXPORT.sub("", part)
        part = _SELF_CLOSING_TAG.sub("", part)
        part = _OPEN_OR_CLOSE_TAG.sub("", part)
        part = _IMAGE.sub(r"\1", part)
        part = _LINK.sub(r"\1", part)
        cleaned.append(part)
    text = _MANY_BLANK_LINES.sub("\n\n", "".join(cleaned)).strip()
    return text, meta


def _title_from(meta: dict, text: str, path: Path) -> str:
    title = meta.get("title")
    if isinstance(title, str) and title.strip():
        return title.strip()
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return path.stem.replace("-", " ").replace("_", " ").capitalize()


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def load_document(path: Path, root: Path, url_prefix: str | None = None) -> Document | None:
    raw = path.read_text(encoding="utf-8", errors="replace")
    text, meta = clean_markdown(raw)
    if len(text.split()) < 5:  # skip stubs / redirects
        return None
    rel = path.relative_to(root).as_posix()
    parts = rel.split("/")
    section = parts[0] if len(parts) > 1 else "general"
    url = None
    if url_prefix:
        url = f"{url_prefix.rstrip('/')}/{rel.rsplit('.', 1)[0]}"
    return Document(
        doc_id=rel,
        title=_title_from(meta, text, path),
        text=text,
        section=section,
        content_hash=content_hash(raw),
        url=url,
    )


def iter_documents(root: Path, url_prefix: str | None = None) -> Iterator[Document]:
    root = root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Corpus folder not found: {root}")
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            doc = load_document(path, root, url_prefix)
            if doc is not None:
                yield doc
