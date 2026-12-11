# Evaluation harness

This harness scores a **running** service against a small golden set. It is a local
development tool, not part of the Docker image or the automated test suite.

## Run it

```bash
make run                       # terminal 1: start the API
make eval                      # terminal 2: samples/document.json + golden.example.json
make eval DOC=samples/policy.pdf GOLDEN=evaluation/golden.pdf.example.json
```

or directly:

```bash
python -m evaluation.run_eval --doc any.pdf --golden path/to/golden.json
```

## Metrics

| Metric | Meaning |
|---|---|
| `pass_rate` | Share of questions that pass every check below |
| `found_accuracy` | Share where `found` matches `answerable` |
| `citation_page_hit_rate` | Share where a citation page is in `expect_pages` (PDF cases only) |
| `grounded_rate` | Share of found answers grounded in a cited excerpt |
| `llm_calls_per_question` | Total LLM calls divided by unique questions |

An answer passes when it is grounded, cites at least one excerpt, contains every
`expect_all` term, contains one of `expect_any`, and contains no `forbidden` term. An
unanswerable case passes when the bot says "not found" and cites nothing.

## Golden format

```json
{
  "question": "required",
  "answerable": true,
  "expect_all": ["term that must appear"],
  "expect_any": ["one of these", "or this"],
  "forbidden": ["term that must not appear"],
  "expect_pages": [12, 13]
}
```

Keep real golden sets in gitignored files (`evaluation/golden*.json` except
`*.example.json`); the shipped examples are generic and match the bundled samples.
