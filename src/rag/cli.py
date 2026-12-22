"""Command line entry point: `rag ingest | ask | search | serve | providers`."""

from __future__ import annotations

import argparse
import json
import logging
import sys

from rag.config import get_settings


def _ingest(args: argparse.Namespace) -> int:
    from rag.factory import build_components
    from rag.ingest.chunking import make_chunker
    from rag.ingest.loaders import iter_documents
    from rag.ingest.pipeline import ingest, load_acl

    s = get_settings()
    comps = build_components(s, with_reranker=False)
    if args.reset:
        comps.store.drop()
    report = ingest(
        iter_documents(s.corpus_dir, s.url_prefix),
        make_chunker(s.chunker, s.chunk_max_words, s.chunk_overlap_words),
        comps.dense,
        comps.sparse,
        comps.store,
        acl=load_acl(s.acl_rules_file),
    )
    print(json.dumps(report.__dict__, indent=2))
    return 0


def _ask(args: argparse.Namespace) -> int:
    from rag.factory import build_service
    from rag.service import QueryOptions

    svc = build_service(get_settings())
    opts = QueryOptions(mode=args.mode)
    if args.stream:
        for ev in svc.stream(args.question, opts):
            if ev["type"] == "token":
                print(ev["text"], end="", flush=True)
            elif ev["type"] == "final":
                a = ev["answer"]
                print()
                if a.refused:
                    print(f"\n[refused: {a.refusal_reason}] {a.text}")
        return 0
    a = svc.answer(args.question, opts)
    print(a.text)
    if a.refused:
        print(f"\n[refused: {a.refusal_reason}]")
        if a.draft:
            print(f"[withheld draft] {a.draft}")
    for c in a.citations:
        print(f"  [{c.number}] {c.title} > {' > '.join(c.heading_path)} ({c.doc_id})")
    if a.verification:
        v = a.verification
        print(
            f"\nverification: supported={v.supported_fraction:.2f} "
            f"citation_precision={v.citation_precision:.2f}"
        )
    print(f"timings_ms: {a.timings_ms}")
    return 0


def _search(args: argparse.Namespace) -> int:
    from rag.factory import build_components, build_retriever

    s = get_settings()
    comps = build_components(s, with_reranker=args.mode == "hybrid_rerank")
    res = build_retriever(s, comps).retrieve(args.query, args.k, args.mode)
    for i, c in enumerate(res.chunks, start=1):
        crumbs = " > ".join((c.chunk.title, *c.chunk.heading_path))
        print(f"{i:2d}. {c.score:8.4f}  {c.chunk.doc_id}  [{crumbs}]")
    print(f"timings_ms: {res.timings_ms}")
    return 0


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("rag.api.app:app_factory", factory=True, host=args.host, port=args.port)
    return 0


def _providers(_: argparse.Namespace) -> int:
    from rag.llm.base import available_providers

    print("\n".join(available_providers()))
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(prog="rag")
    sub = p.add_subparsers(dest="cmd", required=True)

    i = sub.add_parser("ingest", help="index the corpus (incremental)")
    i.add_argument("--reset", action="store_true", help="drop the collection first")
    i.set_defaults(fn=_ingest)

    modes = ["bm25", "dense", "hybrid", "hybrid_rerank"]
    a = sub.add_parser("ask", help="answer a question with citations")
    a.add_argument("question")
    a.add_argument("--mode", choices=modes)
    a.add_argument("--stream", action="store_true")
    a.set_defaults(fn=_ask)

    se = sub.add_parser("search", help="retrieval only, no LLM")
    se.add_argument("query")
    se.add_argument("--mode", choices=modes, default="hybrid_rerank")
    se.add_argument("-k", type=int, default=10)
    se.set_defaults(fn=_search)

    sv = sub.add_parser("serve", help="run the HTTP API")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    sv.set_defaults(fn=_serve)

    pr = sub.add_parser("providers", help="list LLM providers")
    pr.set_defaults(fn=_providers)

    args = p.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
