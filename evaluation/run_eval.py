"""Score a running QA service against a golden set. Works with any LLM provider behind the API.

Start the service first (``make run`` or ``docker compose up``), then:

    python -m evaluation.run_eval --doc samples/document.json \
        --golden evaluation/golden.example.json

Golden entry fields (all optional except "question"):
    answerable       false for questions the document cannot answer (the bot must say "not found")
    expect_all       every one of these strings must appear in the answer
    expect_any       at least one of these strings must appear in the answer
    forbidden        none of these may appear in the answer
    expect_pages     at least one citation must come from one of these PDF pages

Matching ignores case and treats all dash characters alike.
"""

import argparse
import json
import unicodedata
from pathlib import Path
from statistics import mean

import httpx

_DASHES = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2212"), "-")


def _norm(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "").translate(_DASHES).casefold()


def judge(entry: dict, result: dict) -> tuple[bool, str]:
    """Return (passed, reason) for one answer."""
    if result.get("error"):
        return False, f"error: {result['error']}"

    answerable = entry.get("answerable", True)
    if not answerable:
        if result.get("found"):
            return False, "answered an unanswerable question"
        if result.get("citations"):
            return False, "cited excerpts for an unanswerable question"
        return True, ""

    if not result.get("found"):
        return False, "said 'not found' for an answerable question"
    if not result.get("grounded"):
        return False, "answer was not grounded in a cited excerpt"
    if not result.get("citations"):
        return False, "answer has no citations"

    answer = _norm(result.get("answer"))
    missing = [s for s in entry.get("expect_all", []) if _norm(s) not in answer]
    any_of = entry.get("expect_any", [])
    any_ok = not any_of or any(_norm(s) in answer for s in any_of)
    forbidden = [s for s in entry.get("forbidden", []) if _norm(s) in answer]
    problems = []
    if missing:
        problems.append(f"missing {missing}")
    if not any_ok:
        problems.append(f"none of {any_of} present")
    if forbidden:
        problems.append(f"forbidden terms present {forbidden}")
    return (not problems), "; ".join(problems)


def _rate(values) -> float | None:
    values = [value for value in values if value is not None]
    return round(mean(values), 3) if values else None


def evaluate(client: httpx.Client, doc_path: str, golden: list[dict], *, timeout: float | None = 900) -> dict:
    """Run one request and score every answer. Raises on transport or server errors."""
    doc = Path(doc_path)
    post_kwargs = {} if timeout is None else {"timeout": timeout}
    try:
        response = client.post(
            "/qa",
            files={
                "questions_file": (
                    "q.json",
                    json.dumps([g["question"] for g in golden]).encode(),
                    "application/json",
                ),
                "document_file": (doc.name, doc.read_bytes()),
            },
            **post_kwargs,
        )
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        detail = exc.response.text[:300]
        raise RuntimeError(f"server returned HTTP {exc.response.status_code}: {detail}") from exc

    body = response.json()
    results = body.get("results", [])
    if len(results) != len(golden):
        raise RuntimeError(f"expected {len(golden)} results, got {len(results)}")

    rows = []
    for entry, result in zip(golden, results):
        passed, reason = judge(entry, result)
        expected_pages = entry.get("expect_pages")
        cited = [c.get("page") for c in result.get("citations", [])]
        page_hit = None
        if expected_pages and result.get("found"):
            page_hit = any(page in expected_pages for page in cited)
        rows.append(
            {
                "question": entry["question"],
                "answerable": entry.get("answerable", True),
                "pass": passed,
                "reason": reason,
                "found": result.get("found"),
                "page_hit": page_hit,
                "cited_pages": cited,
                "grounded": result.get("grounded") if result.get("found") else None,
                "answer": result.get("answer", ""),
            }
        )

    usage = body.get("usage", {})
    unique_questions = len({g["question"] for g in golden}) or 1
    return {
        "n": len(rows),
        "pass_rate": _rate([r["pass"] for r in rows]),
        "found_accuracy": _rate([r["found"] == r["answerable"] for r in rows]),
        "citation_page_hit_rate": _rate([r["page_hit"] for r in rows]),
        "grounded_rate": _rate([r["grounded"] for r in rows]),
        "llm_calls_per_question": round(usage.get("llm_calls", 0) / unique_questions, 2),
        "latency_ms": body.get("latency_ms"),
        "llm_calls": usage.get("llm_calls", 0),
        "tokens": usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0),
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--doc", default="samples/document.json")
    parser.add_argument("--golden", default="evaluation/golden.example.json")
    parser.add_argument("--out", default="evaluation/report.json")
    parser.add_argument("--timeout", type=float, default=900)
    args = parser.parse_args()

    golden = json.loads(Path(args.golden).read_text())
    try:
        report = evaluate(httpx.Client(base_url=args.url), args.doc, golden, timeout=args.timeout)
    except (RuntimeError, httpx.RequestError) as exc:
        print(f"Evaluation could not run: {exc}")
        print("Is the service running? Start it with 'make run' or 'docker compose up'.")
        raise SystemExit(1) from exc

    for row in report["rows"]:
        mark = "PASS" if row["pass"] else "FAIL"
        print(f"{mark}  {row['question'][:75]}")
        if not row["pass"]:
            print(f"      why:    {row['reason']}")
            print(f"      answer: {row['answer'][:200]}")
    summary = {key: value for key, value in report.items() if key != "rows"}
    print("\n" + json.dumps(summary))
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"Full report written to {args.out}")


if __name__ == "__main__":
    main()
