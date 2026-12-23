# CLAUDE.md

Guidance for Claude Code (and humans) working in this repository.

## What this is

Production-style RAG over a company handbook: Qdrant hybrid retrieval (dense + BM25
sparse, fused with RRF) → cross-encoder rerank → grounded answer with numbered
citations → NLI citation verification → refusal when unsupported. An eval harness
measures every stage and gates CI.

## Layout

- `src/rag/ingest/` loading, cleaning, chunking, incremental ingestion
- `src/rag/embeddings.py`, `store.py`, `retrieval/` dense/sparse encoders, Qdrant, retriever, reranker
- `src/rag/llm/` provider registry (ollama, openai, anthropic, openai_compatible, fake)
- `src/rag/generation/` prompts and citation verification
- `src/rag/service.py` orchestration (gate → generate → verify), caching, tracing
- `src/rag/api/` FastAPI app (`create_app`), SSE streaming, demo UI
- `eval/` labelled questions, metrics, ablation runner, CI thresholds

## Commands

```bash
pip install -e ".[dev]"
python scripts/fetch_corpus.py        # pinned public corpus -> data/corpus
rag ingest                            # incremental indexing
rag ask "How many days off do we take?"
rag serve                             # http://127.0.0.1:8000
pytest                                # unit tests, no models or network
python -m eval.run_eval --chunkers markdown fixed   # retrieval ablation
python -m eval.run_eval --skip-retrieval --checker  # citation checker on true/false claims
python -m eval.run_eval --generate --judge          # end-to-end with the configured LLM
ruff check . && black --check . && bandit -q -r src
```

## Development workflow (from ECC)

This repo follows the [ECC](https://github.com/affaan-m/ecc) rules copied into
`.claude/rules/` (Python style, FastAPI, testing, security, git workflow). In short:

- Type hints on every function; frozen dataclasses for data passed between stages.
- Format with black, lint with ruff, scan with bandit. Line length 100.
- Tests first for behaviour changes; mark tests `unit` (no network/models) or `integration`.
- Keep routers thin; build heavy objects once (lifespan) and inject with `Depends`.
- Conventional commits: `feat:`, `fix:`, `refactor:`, `docs:`, `test:`, `chore:`, `perf:`, `ci:`.
- Never commit secrets; configuration comes from `RAG_*` env vars (see `.env.example`).

## Rules specific to this project

- Any change to chunking, retrieval, prompts or verification must be accompanied by an
  eval run; paste the before/after table in the PR. CI fails if `eval/thresholds.json`
  is not met.
- Choose settings on `"split": "tune"` questions only; report `holdout` scores separately.
- Do not add LangChain/LlamaIndex: the point is that every stage is explicit and testable.
- New LLM backends implement `complete` + `stream` and register with `@register("name")`.
- Keep `eval/questions.jsonl` labels valid: `python -m eval.run_eval` refuses to run if an
  evidence phrase is missing from its gold document.
