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


def test_every_question_has_a_split_with_both_kinds() -> None:
    path = Path(__file__).parents[1] / "eval" / "questions.jsonl"
    qs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    kinds = {(q["split"], q["answerable"]) for q in qs}
    assert kinds == {("tune", True), ("tune", False), ("holdout", True), ("holdout", False)}


def test_support_pairs_match_the_questions() -> None:
    root = Path(__file__).parents[1] / "eval"
    qs = {
        q["id"]: q
        for q in map(json.loads, (root / "questions.jsonl").read_text("utf-8").splitlines())
    }
    pairs = [json.loads(x) for x in (root / "support_pairs.jsonl").read_text("utf-8").splitlines()]
    false_ids = [p["question_id"] for p in pairs if not p["supported"]]
    true_ids = [p["question_id"] for p in pairs if p["supported"]]
    assert sorted(false_ids) == sorted(qs)
    assert sorted(true_ids) == sorted(i for i, q in qs.items() if q["answerable"])


def test_checked_in_thresholds_can_fail() -> None:
    path = Path(__file__).parents[1] / "eval" / "thresholds.json"
    assert all(v > 0 for v in json.loads(path.read_text()).values())
