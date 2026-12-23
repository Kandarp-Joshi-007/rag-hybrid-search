"""Evaluation harness.

Retrieval ablation (no LLM needed, deterministic, runs in CI):

    python -m eval.run_eval --modes bm25 dense hybrid hybrid_rerank --chunkers fixed markdown

End-to-end generation eval (uses the configured LLM provider):

    python -m eval.run_eval --generate

Citation checker on labelled true/false claims (no LLM needed, runs in CI):

    python -m eval.run_eval --skip-retrieval --checker

CI gate (exit code 1 if any metric falls below eval/thresholds.json):

    python -m eval.run_eval --gate eval/thresholds.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from eval.metrics import (
    EvalQuestion,
    doc_hit_at_k,
    hit_at_k,
    is_relevant,
    mean,
    percentile,
    reciprocal_rank,
    relevance_vector,
)
from rag.config import Settings, get_settings
from rag.factory import build_components, build_retriever, build_scorer, build_service
from rag.generation.verify import Source
from rag.ingest.chunking import make_chunker
from rag.ingest.loaders import iter_documents
from rag.ingest.pipeline import ingest
from rag.llm.base import make_llm
from rag.service import QueryOptions

log = logging.getLogger("eval")
ROOT = Path(__file__).parent
ALL_MODES = ["bm25", "dense", "hybrid", "hybrid_rerank"]
KS = (1, 3, 5, 10)


def load_questions(path: Path) -> list[EvalQuestion]:
    with path.open() as f:
        return [EvalQuestion.from_json(json.loads(line)) for line in f if line.strip()]


def check_labels(questions: list[EvalQuestion], s: Settings) -> list[str]:
    """Every evidence phrase must exist in at least one of its gold docs."""
    from eval.metrics import normalize

    docs = {d.doc_id: normalize(d.text) for d in iter_documents(s.corpus_dir)}
    problems = []
    for q in questions:
        for g in q.gold_docs:
            if g not in docs:
                problems.append(f"{q.id}: gold doc missing from corpus: {g}")
        if q.answerable and not any(
            normalize(e) in docs.get(g, "") for e in q.evidence for g in q.gold_docs
        ):
            problems.append(f"{q.id}: no evidence phrase found in gold docs")
    return problems


# --------------------------------------------------------------------------------------
def prepare_index(
    s: Settings, chunker: str, with_reranker: bool = True
) -> tuple[Settings, Any, Any]:
    """Index the corpus into a per-chunker collection (incremental: cheap if up to date)."""
    s = s.model_copy(update={"chunker": chunker, "collection": f"{s.collection}_{chunker}"})
    comps = build_components(s, with_reranker=with_reranker)
    report = ingest(
        iter_documents(s.corpus_dir, s.url_prefix),
        make_chunker(chunker, s.chunk_max_words, s.chunk_overlap_words),
        comps.dense,
        comps.sparse,
        comps.store,
    )
    log.info("[%s] ingest: %s", chunker, report)
    return s, comps, report


def eval_retrieval(
    s: Settings, chunker: str, modes: list[str], questions: list[EvalQuestion]
) -> dict:
    s, comps, report = prepare_index(s, chunker, with_reranker="hybrid_rerank" in modes)
    retriever = build_retriever(s, comps)
    answerable = [q for q in questions if q.answerable]

    results: dict[str, Any] = {}
    for mode in modes:
        per_q = []
        latencies = []
        for q in answerable:
            t = time.perf_counter()
            res = retriever.retrieve(q.question, max(KS), mode)  # type: ignore[arg-type]
            latencies.append((time.perf_counter() - t) * 1000)
            rel = relevance_vector(q, res.chunks)
            per_q.append(
                {
                    "id": q.id,
                    "category": q.category,
                    **{f"hit@{k}": hit_at_k(rel, k) for k in KS},
                    "mrr@10": reciprocal_rank(rel, 10),
                    "doc_hit@5": doc_hit_at_k(q, res.chunks, 5),
                    "top_doc": res.chunks[0].chunk.doc_id if res.chunks else None,
                }
            )
        summary = _summarise(per_q)
        summary["latency_ms_p50"] = round(percentile(latencies, 50), 1)
        summary["latency_ms_p95"] = round(percentile(latencies, 95), 1)
        for cat in sorted({q["category"] for q in per_q}):
            summary[f"by_category/{cat}"] = _summarise([q for q in per_q if q["category"] == cat])
        results[mode] = {"summary": summary, "per_question": per_q}
        log.info("[%s/%s] %s", chunker, mode, {k: v for k, v in summary.items() if "/" not in k})
    return {"chunks": report.chunks_written, "modes": results}


def _summarise(per_q: list[dict]) -> dict[str, float]:
    keys = [f"hit@{k}" for k in KS] + ["mrr@10", "doc_hit@5"]
    out = {k: round(mean([q[k] for q in per_q]), 4) for k in keys}
    out["n"] = len(per_q)
    return out


# --------------------------------------------------------------------------------------
def eval_checker(s: Settings, questions: list[EvalQuestion], pairs_path: Path) -> dict:
    """Does the citation checker accept true claims and reject false ones?

    A true claim is checked against the chunk holding the question's evidence; the matching
    false claim changes one fact and is checked against the same chunk. Claims about
    unanswerable questions are checked against every chunk of a related document.
    """
    scorer = build_scorer(s, make_llm(s))
    if scorer is None:
        raise ValueError("--checker needs RAG_VERIFIER=nli or llm")
    by_id = {q.id: q for q in questions}
    chunker = make_chunker(s.chunker, s.chunk_max_words, s.chunk_overlap_words)
    chunks = {d.doc_id: chunker.split(d) for d in iter_documents(s.corpus_dir)}
    rows: list[dict[str, Any]] = []
    pairs: list[tuple[Source, str]] = []
    owner: list[int] = []
    for line in pairs_path.read_text(encoding="utf-8").splitlines():
        p = json.loads(line)
        if (q := by_id.get(p["question_id"])) is None:
            continue
        if q.answerable:
            found = [c for g in q.gold_docs for c in chunks[g] if is_relevant(q, c.doc_id, c.text)][
                :1
            ]
        else:
            found = chunks[p["doc_id"]]
        if not found:
            raise ValueError(f"{q.id}: no chunk to check the claim against")
        for c in found:
            pairs.append((Source(c.text, c.breadcrumb), p["claim"]))
            owner.append(len(rows))
        rows.append({**p, "split": q.split, "score": 0.0})
    for i, score in zip(owner, scorer.support(pairs), strict=True):
        rows[i]["score"] = max(rows[i]["score"], round(score, 4))
    for r in rows:
        r["accepted"] = r["score"] >= s.support_threshold

    def summarise(subset: list[dict[str, Any]]) -> dict[str, float]:
        true = [r for r in subset if r["supported"]]
        false = [r for r in subset if not r["supported"]]
        return {
            "true_claims": len(true),
            "true_accepted_rate": round(mean([float(r["accepted"]) for r in true]), 4),
            "false_claims": len(false),
            "false_rejected_rate": round(mean([float(not r["accepted"]) for r in false]), 4),
        }

    summary = {"all": summarise(rows)}
    for split in ("tune", "holdout"):
        summary[split] = summarise([r for r in rows if r["split"] == split])
    return {"summary": summary, "per_claim": rows}


# --------------------------------------------------------------------------------------
def eval_generation(s: Settings, questions: list[EvalQuestion], judge: bool) -> dict:
    s, comps, _ = prepare_index(s, s.chunker)
    svc = build_service(s, comps)
    judge_llm = svc.llm if judge else None
    rows = []
    for q in questions:
        a = svc.answer(q.question, QueryOptions())
        v = a.verification
        rel = relevance_vector(q, a.retrieved) if q.answerable else []
        cited_relevant = any(c.number - 1 < len(rel) and rel[c.number - 1] for c in a.citations)
        row: dict[str, Any] = {
            "id": q.id,
            "category": q.category,
            "split": q.split,
            "answerable": q.answerable,
            "refused": a.refused,
            "refusal_reason": a.refusal_reason,
            "answer": a.text,
            "draft": a.draft,
            "supported_fraction": v.supported_fraction if v else None,
            "citation_precision": v.citation_precision if v else None,
            "cites_relevant_chunk": cited_relevant,
            "latency_ms": a.timings_ms.get("total"),
        }
        if judge_llm and q.answerable and not a.refused and q.reference_answer:
            row["correct"] = _judge_correct(judge_llm, q, a.text)
        rows.append(row)
        log.info("[gen] %s refused=%s %s", q.id, a.refused, a.text[:90].replace("\n", " "))

    summary: dict[str, Any] = {"provider": svc.llm.provider, "model": svc.llm.model}
    summary |= _summarise_generation(rows)
    for split in ("tune", "holdout"):
        if subset := [r for r in rows if r["split"] == split]:
            summary[f"by_split/{split}"] = _summarise_generation(subset)
    return {"summary": summary, "per_question": rows}


def _summarise_generation(rows: list[dict[str, Any]]) -> dict[str, float]:
    ans = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]
    answered = [r for r in ans if not r["refused"]]
    verified = [r for r in answered if r["citation_precision"] is not None]
    # Faithfulness is computed over the model's *drafts* too (refused-after-verification),
    # so it measures the generator, not just what the guardrail let through.
    drafted = [r for r in rows if r["supported_fraction"] is not None]
    summary = {
        "answer_rate": round(len(answered) / len(ans), 4) if ans else 0.0,
        "correct_refusal_rate": round(mean([1.0 if r["refused"] else 0.0 for r in unans]), 4),
        "faithfulness": round(mean([r["supported_fraction"] for r in drafted]), 4),
        "citation_precision": round(mean([r["citation_precision"] for r in verified]), 4),
        "answers_citing_relevant_chunk": round(
            mean([1.0 if r["cites_relevant_chunk"] else 0.0 for r in answered]), 4
        ),
        "latency_ms_p50": round(percentile([r["latency_ms"] or 0 for r in rows], 50), 1),
        "latency_ms_p95": round(percentile([r["latency_ms"] or 0 for r in rows], 95), 1),
    }
    judged = [r["correct"] for r in rows if "correct" in r]
    if judged:
        summary["answer_correctness"] = round(mean([1.0 if c else 0.0 for c in judged]), 4)
    return summary


def _judge_correct(llm: Any, q: EvalQuestion, answer: str) -> bool:
    from rag.llm.base import Message

    prompt = (
        "Does the candidate answer agree with the reference answer on the key facts? "
        "Extra correct detail is fine. Reply with exactly YES or NO.\n\n"
        f"Question: {q.question}\nReference: {q.reference_answer}\nCandidate: {answer}"
    )
    reply = llm.complete([Message("user", prompt)], temperature=0.0, max_tokens=3)
    return reply.strip().upper().startswith("YES")


# --------------------------------------------------------------------------------------
def to_markdown(results: dict) -> str:
    lines = []
    if "retrieval" in results:
        lines += [
            "### Retrieval ablation",
            "",
            "| Chunker | Mode | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 | Doc hit@5 | p50 ms |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for chunker, r in results["retrieval"].items():
            for mode, m in r["modes"].items():
                s = m["summary"]
                cells = [f"{s[k]:.3f}" for k in ("hit@1", "hit@3", "hit@5", "hit@10", "mrr@10")]
                cells += [f"{s['doc_hit@5']:.3f}", f"{s['latency_ms_p50']:.0f}"]
                lines.append(f"| {chunker} | {mode} | " + " | ".join(cells) + " |")
        lines += ["", "#### Hit@5 by question type", ""]
        cats = sorted(
            {
                k.split("/", 1)[1]
                for r in results["retrieval"].values()
                for m in r["modes"].values()
                for k in m["summary"]
                if k.startswith("by_category/")
            }
        )
        lines += ["| Chunker | Mode | " + " | ".join(cats) + " |", "|---|---|" + "---|" * len(cats)]
        for chunker, r in results["retrieval"].items():
            for mode, m in r["modes"].items():
                vals = [f"{m['summary'][f'by_category/{c}']['hit@5']:.3f}" for c in cats]
                lines.append(f"| {chunker} | {mode} | " + " | ".join(vals) + " |")
    if "checker" in results:
        lines += [
            "",
            "### Citation checker",
            "",
            "| Questions | True claims accepted | False claims rejected |",
            "|---|---|---|",
        ]
        for split, c in results["checker"]["summary"].items():
            lines.append(
                f"| {split} | {c['true_accepted_rate']:.3f} (n={c['true_claims']}) "
                f"| {c['false_rejected_rate']:.3f} (n={c['false_claims']}) |"
            )
    if "generation" in results:
        g = results["generation"]["summary"]
        lines += [
            "",
            f"### End-to-end ({g['provider']} / {g['model']})",
            "",
            "| Metric | All | Tune | Holdout |",
            "|---|---|---|---|",
        ]
        tune, holdout = g.get("by_split/tune", {}), g.get("by_split/holdout", {})
        lines += [
            f"| {k} | {v} | {tune.get(k, '-')} | {holdout.get(k, '-')} |"
            for k, v in g.items()
            if k not in ("provider", "model") and "/" not in k
        ]
    return "\n".join(lines) + "\n"


def check_gate(results: dict, thresholds: dict) -> list[str]:
    failures = []
    for path, minimum in thresholds.items():
        node: Any = results
        for part in path.split("."):
            node = node.get(part) if isinstance(node, dict) else None
        if node is None:
            failures.append(f"{path}: missing from results")
        elif node < minimum:
            failures.append(f"{path}: {node:.4f} < {minimum}")
    return failures


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--questions", type=Path, default=ROOT / "questions.jsonl")
    p.add_argument("--modes", nargs="+", default=ALL_MODES, choices=ALL_MODES)
    p.add_argument("--chunkers", nargs="+", default=["markdown"], choices=["markdown", "fixed"])
    p.add_argument("--generate", action="store_true", help="also run end-to-end answer eval")
    p.add_argument("--judge", action="store_true", help="LLM-judge answer correctness")
    p.add_argument("--checker", action="store_true", help="also test the citation checker")
    p.add_argument("--pairs", type=Path, default=ROOT / "support_pairs.jsonl")
    p.add_argument("--skip-retrieval", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="only use the first N questions")
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--gate", type=Path, help="thresholds JSON; exit 1 if any is not met")
    args = p.parse_args(argv)

    s = get_settings()
    questions = load_questions(args.questions)
    if args.limit:
        questions = questions[: args.limit]
    if problems := check_labels(questions, s):
        print("Label problems:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 2

    results: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "config": {
            "dense_model": s.dense_model,
            "sparse_model": s.sparse_model,
            "rerank_model": s.rerank_model,
            "chunk_max_words": s.chunk_max_words,
            "chunk_overlap_words": s.chunk_overlap_words,
            "candidate_k": s.candidate_k,
            "verifier": s.verifier,
            "nli_model": s.nli_model,
            "nli_window_sentences": s.nli_window_sentences,
            "support_threshold": s.support_threshold,
            "questions": len(questions),
        },
    }
    if not args.skip_retrieval:
        results["retrieval"] = {
            c: eval_retrieval(s, c, args.modes, questions) for c in args.chunkers
        }
    if args.checker:
        results["checker"] = eval_checker(s, questions, args.pairs)
    if args.generate:
        results["generation"] = eval_generation(s, questions, args.judge)

    args.out.mkdir(parents=True, exist_ok=True)
    stamp = results["timestamp"].replace(":", "").replace("-", "")
    (args.out / f"eval_{stamp}.json").write_text(json.dumps(results, indent=2))
    (args.out / "latest.json").write_text(json.dumps(results, indent=2))
    md = to_markdown(results)
    (args.out / "latest.md").write_text(md)
    print(md)

    if args.gate:
        failures = check_gate(results, json.loads(args.gate.read_text()))
        if failures:
            print("EVAL GATE FAILED:\n  " + "\n  ".join(failures), file=sys.stderr)
            return 1
        print("Eval gate passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
