"""Prompts. Kept in one place so they can be versioned and evaluated like code."""

from __future__ import annotations

from collections.abc import Sequence

from rag.models import ScoredChunk

REFUSAL_TOKEN = "INSUFFICIENT_CONTEXT"  # nosec B105 - a sentinel, not a secret

SYSTEM_PROMPT = f"""You answer questions about a company's internal handbook.

Rules:
1. Use ONLY the numbered sources provided. Do not use outside knowledge.
2. After every sentence that states a fact, cite the source(s) it comes from with
   bracketed numbers, e.g. "Employees get 25 days off [2]." Cite only sources that
   directly support the sentence.
3. If the sources do not contain the answer, reply with exactly {REFUSAL_TOKEN}
   and nothing else.
4. Be concise: answer in at most 5 sentences. No preamble."""

ANSWER_TEMPLATE = """Sources:
{sources}

Question: {question}"""

JUDGE_PROMPT = """You check whether a claim is fully supported by a source passage.

Source passage:
\"\"\"{premise}\"\"\"

Claim:
\"\"\"{claim}\"\"\"

Reply with exactly one word: SUPPORTED if the passage states or directly implies the
claim, otherwise UNSUPPORTED."""


def format_sources(chunks: Sequence[ScoredChunk]) -> str:
    blocks = []
    for i, sc in enumerate(chunks, start=1):
        c = sc.chunk
        where = " > ".join((c.title, *c.heading_path))
        blocks.append(f"[{i}] {where} ({c.doc_id})\n{c.text}")
    return "\n\n".join(blocks)


def build_answer_prompt(question: str, chunks: Sequence[ScoredChunk]) -> str:
    return ANSWER_TEMPLATE.format(sources=format_sources(chunks), question=question.strip())
