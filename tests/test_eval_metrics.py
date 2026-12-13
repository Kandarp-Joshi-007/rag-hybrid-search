from __future__ import annotations

import json
from pathlib import Path

import pytest
from eval.metrics import EvalQuestion, hit_at_k, is_relevant, normalize, reciprocal_rank
from eval.run_eval import check_gate

pytestmark = pytest.mark.unit

Q = EvalQuestion("q1", "?", "semantic", True, ("a.md",), ("$5,000 per month",), "x")


def test_normalize_ignores_punctuation_and_markdown() -> None:
    assert normalize("_At least_ **25** days!") == "at least 25 days"


def test_relevance_needs_gold_doc_and_evidence() -> None:
    assert is_relevant(Q, "a.md", "You get a User Limit of $5,000 per month in Brex.")
    assert not is_relevant(Q, "b.md", "You get a User Limit of $5,000 per month in Brex.")
    assert not is_relevant(Q, "a.md", "Some other text")


def test_rank_metrics() -> None:
    rel = [False, False, True, False]
    assert hit_at_k(rel, 1) == 0.0 and hit_at_k(rel, 3) == 1.0
    assert reciprocal_rank(rel) == pytest.approx(1 / 3)
    assert reciprocal_rank([False] * 5) == 0.0


def test_gate() -> None:
    results = {"retrieval": {"markdown": {"modes": {"hybrid": {"summary": {"hit@5": 0.8}}}}}}
    assert check_gate(results, {"retrieval.markdown.modes.hybrid.summary.hit@5": 0.75}) == []
    assert check_gate(results, {"retrieval.markdown.modes.hybrid.summary.hit@5": 0.9})
    assert check_gate(results, {"retrieval.fixed.modes.hybrid.summary.hit@5": 0.1})


def test_question_file_is_well_formed() -> None:
    path = Path(__file__).parents[1] / "eval" / "questions.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)) >= 50
    for r in rows:
        q = EvalQuestion.from_json(r)
        assert (q.gold_docs and q.evidence) if q.answerable else not q.gold_docs
