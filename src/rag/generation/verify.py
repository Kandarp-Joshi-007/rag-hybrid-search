"""Citation verification.

An LLM can produce "[3]" after a sentence that source 3 never says. We check every
(sentence, cited source) pair with a *support scorer* and report:

* citation_precision  = supported pairs / all pairs
* supported_fraction  = sentences with >=1 supporting citation / cited sentences

Scorers:
* ``NLIScorer`` - a small natural-language-inference cross-encoder
  (DeBERTa-v3-xsmall, ONNX). P(entailment | premise=source, hypothesis=sentence).
  Local, cheap, deterministic. Default. NLI models are trained on premises of a
  sentence or two and score a correct claim near zero when the premise is a whole
  chunk, so each source is read in short overlapping windows and the best one counts.
* ``LLMJudgeScorer`` - asks the configured LLM "SUPPORTED/UNSUPPORTED". Better on
  paraphrase and multi-hop, but slower and costs tokens.

Note that relevance != support: a passage about time off is *relevant* to
"we get 40 days off" but does not *support* it. That is why we use NLI here rather
than the reranker.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from rag.embeddings import _tokens
from rag.generation.prompts import JUDGE_PROMPT
from rag.llm.base import LLM, Message
from rag.models import Citation, SentenceCheck, Verification

_CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(*\-])|\n+")


@dataclass(frozen=True)
class Source:
    """A cited passage. ``heading`` says what it is about, e.g. "Payroll > UK"."""

    text: str
    heading: str = ""


class SupportScorer(Protocol):
    def support(self, pairs: Sequence[tuple[Source, str]]) -> list[float]:
        """For each (premise, hypothesis) return P(premise supports hypothesis) in [0, 1]."""
        ...


def split_sentences(text: str) -> list[str]:
    parts = [p.strip(" -*\t") for p in _SENT.split(text)]
    return [p for p in parts if len(p) > 1]


def extract_citations(sentence: str) -> tuple[int, ...]:
    nums: list[int] = []
    for group in _CITE.findall(sentence):
        nums.extend(int(n) for n in re.split(r"\s*,\s*", group))
    return tuple(dict.fromkeys(nums))  # dedupe, keep order


def strip_citations(sentence: str) -> str:
    return re.sub(r"\s+", " ", _CITE.sub("", sentence)).strip()


def source_windows(source: Source, max_sentences: int) -> list[str]:
    """Every run of 1..max_sentences consecutive sentences, each under the source's heading.

    ``max_sentences=0`` returns the whole passage as a single window.
    """
    prefix = f"{source.heading}. " if source.heading else ""
    units = [u.strip() for u in _SENT.split(source.text) if len(u.strip()) > 1]
    if max_sentences < 1 or not units:
        return [prefix + source.text]
    sizes = range(1, min(max_sentences, len(units)) + 1)
    return [
        prefix + " ".join(units[i : i + size])
        for size in sizes
        for i in range(len(units) - size + 1)
    ]


def verify_answer(
    answer: str,
    citations: dict[int, Citation],
    sources: dict[int, Source],
    scorer: SupportScorer,
    threshold: float,
) -> Verification:
    sentences = split_sentences(answer)
    pairs: list[tuple[Source, str]] = []
    index: list[tuple[int, int]] = []  # (sentence_idx, citation_number)
    cited_by_sentence: list[tuple[int, ...]] = []
    uncited = 0
    for si, sentence in enumerate(sentences):
        nums = tuple(n for n in extract_citations(sentence) if n in citations)
        cited_by_sentence.append(nums)
        claim = strip_citations(sentence)
        if not nums:
            # Short connective sentences ("Here is how:") don't need a citation.
            if len(_tokens(claim)) >= 4:
                uncited += 1
            continue
        for n in nums:
            pairs.append((sources[n], claim))
            index.append((si, n))

    scores = scorer.support(pairs) if pairs else []
    best: dict[int, float] = {}
    supported_pairs = 0
    for (si, _), s in zip(index, scores, strict=True):
        best[si] = max(best.get(si, 0.0), s)
        supported_pairs += s >= threshold

    checks = tuple(
        SentenceCheck(
            sentence=sentences[si],
            cited=cited_by_sentence[si],
            supported=best.get(si, 0.0) >= threshold,
            score=round(best.get(si, 0.0), 4),
        )
        for si in range(len(sentences))
        if cited_by_sentence[si]
    )
    n_cited = len(checks)
    return Verification(
        checked=True,
        supported_fraction=(sum(c.supported for c in checks) / n_cited) if n_cited else 0.0,
        citation_precision=(supported_pairs / len(pairs)) if pairs else 0.0,
        uncited_sentences=uncited,
        sentences=checks,
    )


# --------------------------------------------------------------------------------------
# Scorers
# --------------------------------------------------------------------------------------
class NLIScorer:
    """ONNX NLI cross-encoder run directly with onnxruntime (no torch needed)."""

    def __init__(
        self,
        repo_id: str,
        cache_dir: str | None = None,
        revision: str | None = None,
        max_length: int = 512,
        window_sentences: int = 3,
    ):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        def fetch(name: str) -> str:
            # Pin `revision` to a commit SHA in production so model weights can't change
            # underneath you (RAG_NLI_REVISION).
            return hf_hub_download(  # nosec B615 - revision is configurable
                repo_id, name, cache_dir=cache_dir, revision=revision
            )

        try:
            model_path = fetch("onnx/model_quantized.onnx")
        except Exception:  # some repos only ship the fp32 export
            model_path = fetch("onnx/model.onnx")
        config = json.loads(Path(fetch("config.json")).read_text())
        labels = {int(k): v.lower() for k, v in config["id2label"].items()}
        self._entail = next(i for i, name in labels.items() if name.startswith("entail"))

        self._tok = Tokenizer.from_file(fetch("tokenizer.json"))
        self._tok.enable_truncation(max_length=max_length)
        self._tok.enable_padding()
        self._session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self._inputs = {i.name for i in self._session.get_inputs()}
        self._window_sentences = window_sentences

    def support(self, pairs: Sequence[tuple[Source, str]]) -> list[float]:
        """Best entailment score over the windows of each source."""
        flat = [
            (i, window, claim)
            for i, (source, claim) in enumerate(pairs)
            for window in source_windows(source, self._window_sentences)
        ]
        flat.sort(key=lambda item: len(item[1]))  # similar lengths per batch = less padding
        best = [0.0] * len(pairs)
        scores = self._entailment([(window, claim) for _, window, claim in flat])
        for (i, _, _), score in zip(flat, scores, strict=True):
            best[i] = max(best[i], score)
        return best

    def _entailment(self, pairs: Sequence[tuple[str, str]], batch_size: int = 16) -> list[float]:
        out: list[float] = []
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start : start + batch_size]
            enc = self._tok.encode_batch([(p, h) for p, h in batch])
            feeds = {
                "input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
            }
            if "token_type_ids" in self._inputs:
                feeds["token_type_ids"] = np.array([e.type_ids for e in enc], dtype=np.int64)
            logits = self._session.run(None, {k: v for k, v in feeds.items() if k in self._inputs})[
                0
            ]
            logits = logits - logits.max(axis=1, keepdims=True)
            probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
            out.extend(float(p) for p in probs[:, self._entail])
        return out


class LLMJudgeScorer:
    def __init__(self, llm: LLM):
        self.llm = llm

    def support(self, pairs: Sequence[tuple[Source, str]]) -> list[float]:
        scores = []
        for source, claim in pairs:
            reply = self.llm.complete(
                [Message("user", JUDGE_PROMPT.format(premise=source.text, claim=claim))],
                temperature=0.0,
                max_tokens=5,
            )
            verdict = reply.strip().upper()
            scores.append(1.0 if verdict.startswith("SUPPORTED") else 0.0)
        return scores


class OverlapScorer:
    """Test double: share of the claim's content words found in the premise."""

    def support(self, pairs: Sequence[tuple[Source, str]]) -> list[float]:
        out = []
        for source, claim in pairs:
            c = set(_tokens(claim))
            out.append(len(c & set(_tokens(source.text))) / (len(c) or 1))
        return out
