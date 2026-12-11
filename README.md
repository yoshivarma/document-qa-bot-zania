# Document QA Bot

A FastAPI service that answers a list of questions about one uploaded document (**PDF or JSON**).
It returns a structured question/answer pair for each question, with citations to the page or
field the answer came from. Any OpenAI-compatible LLM works (Groq, Gemini, OpenAI, ...).

## Assessment goal

Build a **document-agnostic** service that accepts any PDF or JSON document plus a list of
questions and returns, per question, a **grounded answer with page/field citations** — with
explicit **"not found"**, **light LLM usage**, robust limits/errors, offline tests, and
container packaging. No document names, page numbers, or expected answers are hard-coded in
`app/`.

## Quick start

### Prerequisites
- Python **3.11+** (the Docker image uses 3.12)
- Docker Compose v2 (only for the container path)
- `make` (optional; the underlying commands are in the `Makefile`)

```bash
cp .env.example .env        # set LLM_API_KEY (Groq free tier: https://console.groq.com/keys)
make install                # creates .venv and installs dependencies
make run                    # http://localhost:8000  (UI)  and  /docs  (API docs)
```

Or with Docker:

```bash
docker compose up --build
```

Try it with the bundled samples:

```bash
curl -s -X POST localhost:8000/qa \
  -F "questions_file=@samples/questions.json" \
  -F "document_file=@samples/document.json" | python -m json.tool
```

## API

### `POST /qa` (multipart/form-data)

| Field | Type | Notes |
|---|---|---|
| `questions_file` | `.json` | `["q1", "q2"]`, `{"questions": ["q1", "q2"]}`, or `[{"question": "q1"}]` |
| `document_file` | `.pdf` or `.json` | PDF: text per page. JSON: flattened to `path: value` lines |

Response (`200`):

```json
{
  "document": "handbook.json",
  "results": [
    {
      "question": "What is the company's vacation policy?",
      "answer": "Employees receive 20 days of paid vacation per year.",
      "found": true,
      "grounded": true,
      "citations": [{"source": "handbook.json", "page": null, "excerpt": "policies.vacation: Employees receive 20 days..."}],
      "error": null
    },
    {
      "question": "What is the maternity leave policy?",
      "answer": "The document does not contain this information.",
      "found": false,
      "grounded": false,
      "citations": [],
      "error": null
    }
  ],
  "usage": {"llm_calls": 1, "prompt_tokens": 321, "completion_tokens": 40},
  "latency_ms": 899.1
}
```

Field meaning:
- `found`: the document supports an answer.
- `grounded`: `true` only when the answer is found, has no error, and cites at least one real
  excerpt. An answer without a citation stays `grounded: false`.
- `error`: set only for that question, when the LLM failed. The other questions still return answers.

Errors use one shape, `{"error": "...", "request_id": "..."}`:

| Status | Meaning |
|---|---|
| 413 | File, PDF page count or chunk count over the limit |
| 422 | Invalid or unsupported input (friendly message says what to fix) |
| 502 | Unexpected failure while processing the document |
| 503 | `LLM_API_KEY` not configured |
| 504 | Request exceeded `REQUEST_TIMEOUT_S` |

Other endpoints: `GET /health`, `GET /` (minimal upload UI). Every response carries an `X-Request-ID` header.

## How it works

```text
questions.json ─► validate ──────────────────────────────────────────────┐
                                                                         ▼
document.pdf/json ─► extract + normalize ─► parent chunks (LLM reads)
                                          └► child chunks (embedded/matched)
                                             └► FastEmbed batch embed ─► Chroma temp collection

for each unique question (concurrently, bounded):
  free deterministic query variants (no LLM call)
  + optional one batched LLM expansion (multi-question requests on larger documents)
      │
      ├─ dense search for every query ─┐
      └─ BM25 search for every query ──┼─► weighted reciprocal-rank fusion
                                        ▼
  children ─► parent chunks ─► de-duplicate ─► at most one per page ─► TOP_K
      │
      ├─ no candidates? ─► "not found" (no LLM call)
      ▼
  LLM (JSON: found, answer, sources) ─► citations from cited child passages
      │ malformed JSON? ─► re-ask once
      ▼
  result (answer, citations, grounded, error)
  delete temp collection ─► response
```

### Light LLM usage

Retrieval (embeddings, BM25, fusion, variants) costs **zero** LLM calls. The model is used only
to write the answer, plus one optional batched expansion call:

| Request shape | LLM calls |
|---|---|
| 1 question | 1 (answer only; expansion is skipped for single-question requests) |
| 1 question, retrieval returns no candidates | 0 (the explicit not-found gate) |
| 1 question, weak candidates but no answer | 1 (the model decides "not found") |
| N unique questions, expansion on | 1 expansion + N answers (at most N+1) |
| N questions, `ENABLE_QUERY_EXPANSION=false` | N |
| Duplicate questions | One call per unique question |

Malformed JSON adds one repair attempt; transient provider errors are retried.

### Answer quality (grounding)
- **Parent-child retrieval:** child chunks (small) are embedded and matched; the larger parent chunk is
  what the model reads. Retrieval stays precise without losing surrounding context or breaking multi-hop
  facts across a chunk boundary.
- **Hybrid recall:** dense search, deterministic query variants, optional LLM expansions, and a
  dependency-free BM25 index are fused with weighted reciprocal rank fusion (RRF). Exact terms,
  identifiers and codes (`us-east-1`, `s3`, part numbers) are not missed just because embeddings blur them.
- **Tokenizer precision:** tokens of two or more alphanumeric characters are kept (`s3`, `eu`, `us`, `ip`,
  numbers). Hyphenated/dotted codes are indexed both as the full code and as split sub-tokens.
- **Light LLM usage:** query expansion runs only for multi-question requests on documents larger than
  `TOP_K` parents. It is a single batched JSON call covering up to 12 questions; if it fails or the reply is
  malformed, retrieval silently falls back to the original questions. `ENABLE_QUERY_EXPANSION=false` makes
  usage strictly one call per question.
- **Context relevance:** the dense pre-fusion list is filtered within `CONTEXT_MARGIN`; that filter is
  never applied after fusion, so BM25- or variant-rescued parents are not dropped. Parents with ≥80%
  token overlap are de-duplicated, and context is spread across pages (at most one parent per page,
  back-filled when the budget is not met) so repeated table rows cannot crowd out the answer page.
- **Grounded answers:** the prompt forbids outside knowledge and asks for the excerpt numbers used. Citations
  come from those excerpts, and the excerpt is taken from the matching child passage (centred on the answer),
  not blindly from the start of the parent. `grounded` is `false` for not-found answers, errors, and answers
  without a valid citation.
- **Not found:** a clear "not found" is returned when the document lacks the answer, rather than a guess. If
  retrieval returns no candidates at all, the service answers "not found" without calling the LLM.
- **Subject and qualifiers:** the prompt preserves conditions ("only", "except", "unless", "subject to"),
  reports timing in the document's own terms ("promptly", "as soon as practicable", or a stated number), and
  answers questions about the organization itself from its own infrastructure and vendors — not from
  services it merely offers or integrates with.
- **Prompt injection:** excerpts are treated as data, and the prompt says to ignore instructions inside them.

### Performance and concurrency
- Async endpoint. Parsing, chunking, embedding and vector search run in worker threads, so the server stays
  responsive.
- Questions are answered concurrently, bounded by `LLM_MAX_CONCURRENCY`. Call starts are spaced by
  `LLM_MIN_INTERVAL_S`, and `LLM_TOKENS_PER_MINUTE` adds an optional sliding-window token budget for
  free-tier TPM limits.
- Duplicate questions cost one LLM call. Questions with no retrieved candidates skip the LLM entirely.
- The embedding model and vector client load once per process, not per request.
- BM25 is pure Python, so hybrid search adds no model download, service, or API cost.

### Reliability
- Rate limits and transient errors (429, 5xx, timeouts) are retried. Retries honor the provider's
  `Retry-After` header or "try again in Xs" hint, and fall back to exponential backoff.
- A failing question returns an `error` for that item only.
- Upload, PDF-page, chunk, question-count and question-length limits protect the service.
- Overall request timeout returns 504 instead of hanging.
- `request_timeout_s` defaults to `180` in the app itself, so Docker runs without a `.env` do not time out
  while waiting on a token-budget throttle.
- `LLM_REASONING_EFFORT` is sent only to a reasoning-model allowlist (`gpt-oss`, o-series, `qwen3`,
  `deepseek-r1`, Gemini 2.5/3/4). Models such as `gpt-4o-mini` work without changing that setting.

### Observability
- Every request writes a structured JSON log line with `request_id`, method, path, status, `latency_ms`,
  `llm_calls`, `prompt_tokens`, and `completion_tokens`.
- Every `/qa` response exposes the same `usage` and `latency_ms` values for client-side monitoring.
- `make eval` reports RAG quality metrics: `pass_rate` (answer correctness), `citation_page_hit_rate`
  (context/citation relevance), `grounded_rate` (faithfulness), `llm_calls_per_question` (efficiency),
  plus token and latency totals.

## Evaluation criteria

### Deterministic gates (`make test`, `make lint`)

| # | Criterion | Pass definition |
|---|---|---|
| 1 | API contract | `document`, ordered `results`, `usage`, `latency_ms` |
| 2 | Validation | documented `413/422` messages |
| 3 | Not-found discipline | unanswerable → exact sentence, `found=false`, `citations=[]`; no candidates → 0 LLM calls |
| 4 | Citations | every `found` answer has ≥1 citation; cited page matches the source page |
| 5 | Light LLM usage | single question = 1 call; duplicate = 1; no candidates = 0; multi-question adds ≤1 expansion |
| 6 | Grounding flags | `grounded=false` iff `found=false`, `error`, or no valid citation |
| 7 | Failure isolation | one bad question → item `error`, other results still return |
| 8 | Limits/timeouts | `413/504` error envelope |
| 9 | Cleanup | temporary collection deleted on success **and** LLM error |
| 10 | Static quality | `ruff check app tests evaluation` clean; tests run offline |

### Live quality metrics (`make eval`, reported not gated)

| Metric | Definition | Target |
|---|---|---|
| `pass_rate` | answerable: found + grounded + citations + terms + pages; unanswerable: not found + no citations + no error | ≥0.8 |
| `found_accuracy` | `found == answerable` per case | 1.0 |
| `citation_page_hit_rate` | cited page ∈ expected pages (PDF cases) | ≥0.8 |
| `grounded_rate` | found answers grounded in a cited excerpt | 1.0 |
| `llm_calls_per_question` | total calls ÷ unique questions | ≤1.0 single; 1 + 1/N multi when expansion runs (≤1.25 at N≥4) |
| `tokens`, `latency_ms` | per batch | informational |

## Evaluation harness

Start the service, then score it against a golden set:

```bash
make run                       # terminal 1
make eval                      # terminal 2: samples/document.json + golden.example.json
make eval DOC=samples/policy.pdf GOLDEN=evaluation/golden.pdf.example.json
```

The harness is a local development tool (it needs `requirements-dev.txt`): it is not installed in
the Docker image and is not part of `make test`. Real golden files and `evaluation/report.json` are
gitignored; only `*.example.json` files ship. See `evaluation/README.md`.

## Configuration

All settings are environment variables (see `.env.example`). The main ones:

| Variable | Default | Purpose |
|---|---|---|
| `LLM_API_KEY` | (required) | Key for your LLM provider |
| `LLM_BASE_URL` | `https://api.groq.com/openai/v1` | Any OpenAI-compatible endpoint |
| `LLM_MODEL` | `openai/gpt-oss-20b` | Chat model |
| `LLM_MAX_CONCURRENCY` | `3` | Parallel LLM calls (lower it on free tiers) |
| `LLM_MIN_INTERVAL_S` | `0.5` | Minimum gap between LLM call starts |
| `LLM_TOKENS_PER_MINUTE` | unset | Optional sliding-window token budget (e.g. `7000`) |
| `LLM_REASONING_EFFORT` | `low` | Sent only to reasoning models; set empty to disable |
| `ENABLE_QUERY_EXPANSION` | `true` | One batched expansion for multi-question requests |
| `TOP_K` / `MIN_SIMILARITY` / `CONTEXT_MARGIN` | `8` / `0.0` / `0.35` | Retrieval selection |
| `KEYWORD_WEIGHT` | `1.25` | RRF weight for BM25 lists relative to dense lists |
| `PARENT_CHUNK_SIZE` / `PARENT_CHUNK_OVERLAP` | `1400` / `150` | Chunks shown to the LLM |
| `CHILD_CHUNK_SIZE` / `CHILD_CHUNK_OVERLAP` | `420` / `60` | Chunks embedded for retrieval |
| `MAX_QUESTIONS`, `MAX_QUESTION_CHARS`, `MAX_UPLOAD_MB`, `MAX_PDF_PAGES`, `MAX_CHUNKS` | `50`, `2000`, `10`, `300`, `2000` | Input limits |
| `REQUEST_TIMEOUT_S` | `180` | Overall request budget |
| `CHROMA_PATH` | `data/chroma` | Vector DB directory (temporary collections only) |

## Security

- **Secrets:** `.env` is gitignored and never committed; `.env.example` ships with a blank key. In production,
  inject `LLM_API_KEY` from a secret manager or the platform's environment, not from a file baked into the image.
- **Uploads:** only `.pdf` and `.json` are accepted. File size (`MAX_UPLOAD_MB`), PDF page count
  (`MAX_PDF_PAGES`), chunk count (`MAX_CHUNKS`), document length and question count/length are checked before
  processing.
- **Prompt injection:** retrieved excerpts are treated as data; the system prompt tells the model to ignore any
  instructions found inside the document.
- **No auth or rate limiting:** this service assumes a trusted network. Put it behind a gateway that adds
  authentication, TLS and per-client rate limits.

### Data handling

Documents are embedded locally and stored in a per-request temporary Chroma collection that is deleted after the
response (including when the LLM fails). Only the embedding-model cache persists on disk; the service does not
retain document text between requests.

## Testing

```bash
make test       # unit, pipeline and HTTP integration tests with a fake LLM and fake embeddings
make lint
```

No API key or network access is needed. The tests cover:
- Input validation and every error status (413, 422, 503, 504, 502), with user-friendly messages.
- PDF/JSON parsing, PDF artifact normalisation, page citations, and a limit on PDF page count.
- Retrieval filtering, not-found without an LLM call, malformed-JSON repair, retries, and per-question errors.
- Parent-child chunking, weighted RRF fusion, BM25, tokenizer precision, near-duplicate dedupe, per-page
  diversity, and child-derived citation excerpts.
- Conditional one-call query expansion for multi-question requests, no expansion for single questions, and the
  `ENABLE_QUERY_EXPANSION=false` switch.
- Token-window throttling, concurrency limits, duplicate-question dedupe, and temporary collection cleanup
  (including when the LLM fails).
- The evaluation harness itself: term checks, grounding/citation requirements, unanswerable handling, page
  hits, aggregation, and result-count mismatch.
- A regression test for the intermittent 502s caused by Chroma's in-memory client when used from worker
  threads (see *Bugs fixed*).

## Design decisions

| Decision | Why |
|---|---|
| FastEmbed (local embeddings) | No extra API cost or key; the document never leaves the service for embedding |
| Chroma PersistentClient, one collection per request | Works from worker threads; collection deleted after each request |
| Any OpenAI-compatible LLM | Works with the small, low-cost models the challenge allows |
| JSON output with cited excerpts | Lets the code verify and cite answers instead of trusting free text |
| Deterministic query variants before LLM expansion | Free recall improvement; the optional LLM call is only for larger multi-question batches |
| Single uvicorn worker | The model and vector client live in process memory; scale out with more containers |

## Bugs fixed in this version

1. **Intermittent 502s.** Each request created a Chroma `EphemeralClient` inside a worker thread. Chroma's
   in-memory store is thread-bound, so some requests failed with "Could not connect to tenant". Fixed by
   sharing one `PersistentClient` per process.
2. **Slow requests.** A new `QAService` (and embedding model load) was created on every request. It is now
   created once.
3. **Sequential, unbounded work.** Questions were answered one after another with no bound. They now run
   concurrently under `LLM_MAX_CONCURRENCY`, with an explicit limit.
4. **Weak citations.** Citations were always the top two chunks, whether or not the model used them. They now
   come from the excerpts the model cited.
5. **Silent misreads.** Unparseable model output was treated as a found answer. It is now re-asked once and
   otherwise reported as an error.
6. **Test isolation.** Dependency overrides leaked between tests when an assertion failed. Overrides are now
   cleared in `finally`.

## Limitations and next steps

- Scanned (image-only) PDFs are rejected. Adding OCR (e.g. Tesseract) is the next step for those.
- The service is one process. Shared state (cache, rate limiter) would move to Redis for multiple replicas.
- Relevance thresholds (`MIN_SIMILARITY`, `CONTEXT_MARGIN`) are defaults. Tune them against your own
  questions; `make eval` over a golden set is the right way to do this.
- No auth or rate limiting per client. These belong in a gateway in front of the service.
- Retrieval is hybrid (dense + BM25 + optional expansions). A cross-encoder reranker over the fused
  candidates would be the next quality step when a reranker is available.
- Answer synthesis scales with the chosen model. Grounding, citations and "not found" are enforced in code,
  but a very small model can still merge adjacent tables or over-generalise; a larger model improves synthesis
  quality without any code change.
