# RAG Hybrid Search

**Question answering over a real company handbook, with hybrid retrieval, reranking,
verified citations, and an eval harness that gates CI.**

Most RAG demos are "chat with one PDF". This project focuses on the parts that matter
in production and that interviewers ask about: how documents are chunked, how retrieval
is measured and improved, how answers are kept grounded, and what happens when the
answer isn't in the docs.

<!-- RESULTS:START -->
## Results

Measured on 66 hand-labelled questions, on a laptop (Ryzen 7 4800H, 16 GB RAM, RTX 3050 Laptop
4 GB). See [Evaluation](#evaluation) for what each metric means.

**Retrieval** (58 answerable questions, run 11 December 2026)

| Chunker | Mode | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 | Doc hit@5 | p50 ms |
|---|---|---|---|---|---|---|---|---|
| markdown | bm25 | 0.448 | 0.655 | 0.724 | 0.828 | 0.567 | 0.897 | 68 |
| markdown | dense | 0.448 | 0.603 | 0.707 | 0.759 | 0.544 | 0.862 | 18 |
| markdown | hybrid | 0.466 | 0.707 | 0.810 | 0.845 | 0.598 | 0.931 | 91 |
| markdown | hybrid_rerank | 0.534 | 0.741 | 0.810 | 0.897 | 0.641 | 0.897 | 1566 |
| fixed | bm25 | 0.431 | 0.707 | 0.793 | 0.828 | 0.578 | 0.879 | 66 |
| fixed | dense | 0.448 | 0.690 | 0.759 | 0.776 | 0.579 | 0.810 | 16 |
| fixed | hybrid | 0.569 | 0.776 | 0.828 | 0.845 | 0.675 | 0.914 | 98 |
| fixed | hybrid_rerank | 0.603 | 0.741 | 0.810 | 0.879 | 0.688 | 0.897 | 1923 |

- Hybrid search beats BM25 or dense alone on Hit@5 with both chunkers. Reranking raises MRR@10
  further, but leaves Hit@5 flat or slightly lower and takes about 1.5 to 2 s per query on CPU.
- The fixed-size chunker scores a higher MRR@10 than the default heading-aware one. With
  reranking the gap is small: it ranks better on 15 questions, worse on 13 and ties on 30.

**End to end** (`qwen2.5:7b` Q4_K_M through Ollama with a 4096-token context, markdown chunker,
hybrid + rerank, run 23 December 2026). "Before" is the same setup on 22 December, when the citation
checker compared each sentence with the whole cited passage. It now compares the sentence with short
windows of the passage, under the passage's heading, and needs a score of 0.7 instead of 0.5. Holdout
is the 33 questions that were not used to choose those settings.

| Metric | Before, all | After, all | Before, holdout | After, holdout |
|---|---|---|---|---|
| Correct refusals (unanswerable) | 8 of 8 | 8 of 8 | 4 of 4 | 4 of 4 |
| Answered (answerable) | 18 of 58 | 43 of 58 | 10 of 29 | 20 of 29 |
| Answered and judged correct | 14 | 37 | 7 | 15 |
| Answered and judged wrong | 4 | 6 | 3 | 5 |
| Withheld by the citation checker | 37 | 12 | 16 | 6 |
| Answers citing a relevant chunk | 12 of 18 | 32 of 43 | 6 of 10 | 12 of 20 |

After the change, faithfulness is 0.776, citation precision is 0.880, and latency is 8.7 s p50 and
17.7 s p95.

**Citation checker alone**, on 124 claims with a known answer: one true claim per answerable question,
and one false claim per question that usually changes a single fact.

| Metric | Before, all | After, all | Before, holdout | After, holdout |
|---|---|---|---|---|
| True claims accepted | 28 of 58 | 50 of 58 | 15 of 29 | 23 of 29 |
| False claims rejected | 66 of 66 | 64 of 66 | 33 of 33 | 32 of 33 |

- **The checker is still imperfect.** It withholds some correct answers, and it now accepts 2 of the 66
  false claims.
- **The 8 refusals don't test the checker.** Those questions are all stopped earlier, by the relevance
  gate or by the LLM. The false claims are what test it.
- **Treat the correctness counts as weak evidence.** The same 7B model wrote the answers and judged
  them. The claims were written with an AI assistant and checked against the handbook text, and the
  holdout set is small.
<!-- RESULTS:END -->

## Architecture

```mermaid
flowchart LR
    subgraph Ingest
      A[Markdown / MDX docs] --> B[Clean: front matter, MDX, links]
      B --> C[Heading-aware chunker<br/>+ title/heading breadcrumb]
      C --> D1[Dense embed<br/>bge-small-en-v1.5]
      C --> D2[Sparse BM25<br/>term weights]
      D1 & D2 --> Q[(Qdrant<br/>named vectors + payload)]
    end
    subgraph Query
      U[Question] --> E1[Dense query] & E2[BM25 query]
      E1 & E2 --> F[Qdrant prefetch x2<br/>+ RRF fusion]
      Q -.-> F
      F --> G[Cross-encoder rerank<br/>MiniLM-L6, top 30 to top 6]
      G --> H{Top score<br/>above threshold?}
      H -- no --> R1[Refuse: no relevant context]
      H -- yes --> I[LLM with numbered sources<br/>Ollama / OpenAI / Anthropic]
      I --> J[NLI check of every<br/>sentence-citation pair]
      J -- supported --> K[Answer + citations]
      J -- unsupported --> R2[Refuse, keep draft for debugging]
    end
```

| Stage | Choice | Why |
|---|---|---|
| Corpus | [PostHog company handbook](https://github.com/PostHog/posthog.com/tree/master/contents/handbook), 401 files, pinned commit | A real company's internal docs (HR, engineering, incidents, sales), MIT licensed, reproducible |
| Chunking | Split on headings, pack paragraphs to ~220 words, sentence-aligned overlap, prepend `Title > H2 > H3` | Keeps sections intact; the breadcrumb lets a chunk saying "You get 25 days" match "vacation policy" |
| Dense | `BAAI/bge-small-en-v1.5` (ONNX via fastembed) | Strong small model, CPU-only, no torch |
| Sparse | Qdrant BM25 sparse vectors with server-side IDF | Exact terms (error codes, names, versions) that embeddings blur |
| Fusion | Reciprocal Rank Fusion inside Qdrant's Query API | No score normalisation; one round trip; filters apply to both legs |
| Rerank | Cross-encoder `ms-marco-MiniLM-L-6-v2` on 30 candidates | Reads query and chunk together, so it's far more precise than bi-encoders |
| Grounding | Numbered sources, mandatory `[n]` citations, `INSUFFICIENT_CONTEXT` escape hatch | Makes claims checkable |
| Verification | NLI cross-encoder (DeBERTa-v3-xsmall) scores P(entailment) for each sentence against 1 to 3 sentence windows of its cited source | Relevance is not support; an NLI model checks support, locally and for free |
| Refusal | Three layers: retrieval score gate, prompted refusal, failed verification | Says "I don't know" instead of guessing |
| LLM | Provider registry: `ollama` (default, free), `openai`, `anthropic`, `openai_compatible` | Swap with one env var; no LangChain |
| Store | Qdrant (embedded for dev/CI, server in Docker) | Native sparse + dense hybrid, payload filters |
| Ops | Incremental ingestion by content hash, metadata/ACL filters, TTL cache, SSE streaming, Langfuse tracing, API key auth | The boring parts that make it production-shaped |

## Quickstart

```bash
git clone https://github.com/Kandarp-Joshi-007/rag-hybrid-search && cd rag-hybrid-search
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env                                    # pick your LLM provider

python scripts/fetch_corpus.py                          # 401 handbook files, pinned commit
rag ingest                                              # ~5.5k chunks; re-runs only touch changed files
rag search "ERR_FLAG_503" --mode bm25                   # retrieval only, no LLM
ollama pull llama3.2:3b                                 # or set an API key in .env
rag ask "Do I need my manager's approval to take time off?"
rag serve                                               # UI + API at http://127.0.0.1:8000
```

### Docker

```bash
cp .env.example .env
python scripts/fetch_corpus.py
docker compose up --build -d
docker compose exec api rag ingest
open http://localhost:8000
```

The API container reaches Ollama on your machine through `host.docker.internal`.

### Choosing an LLM

| `RAG_LLM_PROVIDER` | Needs | Notes |
|---|---|---|
| `ollama` (default) | [Ollama](https://ollama.com) running locally | Free and private. `llama3.2:3b` or `qwen2.5:7b` work well |
| `openai` | `OPENAI_API_KEY` | Default model `gpt-6-luna`; set `RAG_LLM_MODEL` to change |
| `anthropic` | `ANTHROPIC_API_KEY` | Default model `claude-sonnet-5-5` |
| `openai_compatible` | `RAG_LLM_BASE_URL`, `RAG_LLM_MODEL` | LM Studio, vLLM, llama.cpp, Groq, OpenRouter, Azure... |
| `fake` | nothing | Deterministic extractive stub used by tests |

A ChatGPT or Claude subscription is not an API key: the apps and the APIs are billed
separately. Adding a backend means one class with `complete()` and `stream()` and a
`@register("name")` decorator ([`src/rag/llm/base.py`](src/rag/llm/base.py)).

## API

| Method | Path | What it does |
|---|---|---|
| `GET` | `/` | Minimal chat UI with streaming and the verification breakdown |
| `GET` | `/health` | Collection size, provider, model, mode |
| `POST` | `/search` | Retrieval only: `{"query", "mode", "top_k", "sections"}` |
| `POST` | `/query` | Full answer with citations, verification and per-stage timings |
| `POST` | `/query/stream` | Server-sent events: `sources`, then `token`s, then an authoritative `final` |
| `POST` | `/ingest` | Incremental re-index of `RAG_CORPUS_DIR` |

`X-User-Groups: people-ops` limits results to documents that group may see (rules in
`acl_rules.example.yaml`). That header is for the demo only; production would take groups from
a verified JWT. Set `RAG_API_KEY` to require `X-API-Key`.

Example response (abridged, illustrative):

```json
{
  "answer": "Time off is unlimited, but everyone is expected to take at least 25 days a year [1]. You don't need your manager's approval [2].",
  "refused": false,
  "citations": [{"number": 1, "doc_id": "people/time-off.md", "title": "Time off", "heading_path": []}],
  "verification": {"supported_fraction": 1.0, "citation_precision": 1.0, "sentences": [...]},
  "timings_ms": {"encode": 9.1, "search": 14.2, "rerank": 96.3, "generate": 1840.0, "verify": 61.7}
}
```

## Evaluation

`eval/questions.jsonl` holds **66 hand-labelled questions** over the handbook:

- **58 answerable**, each tagged `lexical` (exact names, numbers, versions, commands) or
  `semantic` (paraphrased: "Do I need my manager to sign off before I go on holiday?").
- **8 unanswerable** (dress code, pet insurance, ...) to measure refusals.

Each question is marked `tune` or `holdout`. Settings may be chosen on `tune` questions only.
`eval/support_pairs.jsonl` holds the true and false claims that test the citation checker.

Relevance doesn't depend on chunking: a retrieved chunk counts as relevant if it comes
from a gold document **and** contains one of the question's evidence phrases. That is
what lets us compare chunkers on the same labels. The runner refuses to start if any
evidence phrase is missing from its document.

| Metric | Meaning |
|---|---|
| Hit@k | A relevant chunk is in the top k (equals recall@k with one evidence chunk per question) |
| MRR@10 | 1 / rank of the first relevant chunk |
| Doc hit@5 | The right document is in the top 5, even if not the exact passage |
| Faithfulness | Share of cited sentences that the NLI model finds supported by their source |
| Citation precision | Share of (sentence, citation) pairs that are supported |
| Correct refusal rate | Share of unanswerable questions that were refused |
| Answer rate | Share of answerable questions that were answered, not refused |
| True claims accepted / false claims rejected | How often the citation checker is right on claims with a known answer (`--checker`) |
| Answer correctness | LLM judge: does the answer agree with the reference answer (`--judge`) |

```bash
python -m eval.run_eval --chunkers markdown fixed     # retrieval ablation; the first run also builds both indexes
python -m eval.run_eval --skip-retrieval --checker    # citation checker on true and false claims, no LLM needed
python -m eval.run_eval --skip-retrieval --generate --judge
```

CI runs the retrieval ablation and the checker test on every pull request, and fails if scores drop
below [`eval/thresholds.json`](eval/thresholds.json). The floors sit slightly under the measured scores.
The results table goes to the job summary.

## Project structure

```
src/rag/
  config.py            all settings (RAG_* env vars)
  models.py            frozen dataclasses passed between stages
  ingest/              loaders, chunkers, incremental pipeline, ACLs
  embeddings.py        dense + sparse encoders (and offline test doubles)
  store.py             Qdrant schema, hybrid query, filters
  retrieval/           retriever (4 modes) and cross-encoder reranker
  llm/                 provider registry: ollama, openai, anthropic, openai_compatible, fake
  generation/          prompts, citation parsing, NLI / LLM-judge verification
  service.py           gate, generate, verify; cache and tracing
  api/                 FastAPI app, SSE streaming, static UI
eval/                  questions, metrics, ablation runner, CI thresholds
tests/                 unit tests that run offline in about 2 s
```

## Limitations and next steps

- **Verification checks entailment per sentence.** It can't catch a wrong answer built from
  correctly cited but irrelevant facts. The LLM judge (`RAG_VERIFIER=llm`) and the
  answer-correctness eval cover part of that gap.
- **Streaming shows tokens before verification.** The `final` event is authoritative, so the
  UI replaces the text if the answer is withheld. A strict mode could buffer instead.
- **ACLs come from path rules.** A real deployment would sync permissions from the source
  system (Confluence, Google Drive) and read groups from a verified token.
- **Ideas:** query rewriting / HyDE for vague questions, a learned sparse model (SPLADE)
  instead of BM25, parent-document retrieval, semantic caching, and an eval set grown from
  production traces in Langfuse.

## Credits

- Corpus: [PostHog handbook](https://github.com/PostHog/posthog.com) (`/contents`, MIT).
- Development workflow and coding rules adapted from [ECC](https://github.com/affaan-m/ecc) (MIT).
