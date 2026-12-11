"""Tests for the golden-set evaluation harness (offline, fake LLM)."""

import io
import json

from evaluation.run_eval import evaluate, judge


def _res(answer, *, found=True, grounded=True, error=None, citations=None):
    return {
        "answer": answer,
        "found": found,
        "grounded": grounded,
        "error": error,
        "citations": citations if citations is not None else [{"source": "d.pdf", "page": 1, "excerpt": "x"}],
    }


def test_judge_checks_required_alternative_and_forbidden_terms():
    entry = {"expect_all": ["US-EAST-1"], "expect_any": ["AWS", "Amazon"], "forbidden": ["Heroku"]}
    assert judge(entry, _res("AWS in US\u2011EAST\u20111"))[0]  # unicode hyphens are normalised
    assert "missing" in judge(entry, _res("AWS only"))[1]
    assert "none of" in judge(entry, _res("Hosted in US-EAST-1"))[1]
    assert "forbidden" in judge(entry, _res("AWS US-EAST-1 and Heroku"))[1]


def test_judge_requires_grounding_and_citations():
    entry = {"expect_all": ["20 days"]}
    assert not judge(entry, _res("20 days", grounded=False))[0]
    assert "grounded" in judge(entry, _res("20 days", grounded=False))[1]
    assert not judge(entry, _res("20 days", citations=[]))[0]
    assert "citations" in judge(entry, _res("20 days", citations=[]))[1]


def test_judge_unanswerable_and_errors():
    assert judge({"answerable": False}, _res("n/a", found=False, grounded=False, citations=[]))[0]
    assert not judge({"answerable": False}, _res("Blue", found=True))[0]
    assert not judge({"answerable": False}, _res("n/a", found=False, grounded=False))[0]  # citations
    assert not judge({}, _res("", found=False))[0]
    assert "error" in judge({}, _res("", found=False, error="boom"))[1]


def test_evaluate_scores_a_real_request(client, tmp_path):
    doc = tmp_path / "d.json"
    doc.write_text(json.dumps({"policies": {"vacation": "Employees receive 20 days of paid vacation per year."}}))
    golden = [
        {"question": "What is the vacation policy?", "expect_all": ["20 days"]},
        {"question": "What is the maternity policy?", "answerable": False},
        {"question": "What is the vacation policy again?", "forbidden": ["20 days"]},
    ]
    report = evaluate(client, str(doc), golden, timeout=None)
    assert [row["pass"] for row in report["rows"]] == [True, True, False]
    assert report["pass_rate"] == round(2 / 3, 3)
    assert report["found_accuracy"] == 1.0
    assert report["grounded_rate"] == 1.0
    assert report["llm_calls_per_question"] == round(report["llm_calls"] / 3, 2)
    assert report["tokens"] > 0


def test_evaluate_reports_page_hits(client, tmp_path):
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    pdf = canvas.Canvas(buf, pagesize=letter)
    pdf.drawString(72, 720, "Vacation policy: Employees receive 20 days of paid vacation per year.")
    pdf.showPage()
    pdf.save()
    doc = tmp_path / "d.pdf"
    doc.write_bytes(buf.getvalue())

    report = evaluate(
        client,
        str(doc),
        [{"question": "What is the vacation policy?", "expect_pages": [1]}],
        timeout=None,
    )
    assert report["citation_page_hit_rate"] == 1.0


class _FakeResponse:
    def __init__(self, results):
        self._results = results

    def raise_for_status(self):
        return None

    def json(self):
        return {
            "results": self._results,
            "usage": {"llm_calls": 2, "prompt_tokens": 10, "completion_tokens": 5},
            "latency_ms": 1.0,
        }


class _FakeClient:
    def __init__(self, results):
        self.results = results

    def post(self, *_args, **_kwargs):
        return _FakeResponse(self.results)


def test_evaluate_rejects_a_result_count_mismatch(tmp_path):
    doc = tmp_path / "d.json"
    doc.write_text("{}")
    try:
        evaluate(_FakeClient([]), str(doc), [{"question": "What is the vacation policy?"}], timeout=None)
    except RuntimeError as exc:
        assert "expected 1 results" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected a result-count error")
