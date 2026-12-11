import io
import json

import pytest
from fastapi.testclient import TestClient
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from app.config import get_settings
from app.main import app, get_service
from tests.conftest import FakeLLM

NOT_FOUND = "The document does not contain this information."
JSON_DOC = json.dumps({"policies": {"vacation": "Employees receive 20 days of paid vacation per year."}}).encode()


def _pdf(*pages: str) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    for text in pages:
        c.drawString(72, 720, text)
        c.showPage()
    c.save()
    return buf.getvalue()


def _post(client, questions, name, raw, qname="questions.json"):
    payload = questions if isinstance(questions, bytes) else json.dumps(questions).encode()
    return client.post(
        "/qa",
        files={
            "questions_file": (qname, payload, "application/json"),
            "document_file": (name, raw),
        },
    )


def test_json_document_with_multiple_questions(client):
    resp = _post(
        client,
        ["What is the vacation policy?", "What is the maternity policy?"],
        "handbook.json",
        JSON_DOC,
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["document"] == "handbook.json"
    assert [r["question"] for r in body["results"]] == [
        "What is the vacation policy?",
        "What is the maternity policy?",
    ]
    assert "20 days" in body["results"][0]["answer"] and body["results"][0]["found"]
    assert body["results"][0]["citations"] and body["results"][0]["error"] is None
    assert body["results"][1]["answer"] == NOT_FOUND and not body["results"][1]["found"]
    assert body["results"][1]["citations"] == []
    # MIN_SIMILARITY=0.0 lets weak candidates through, so the model still decides "not found".
    assert body["usage"]["llm_calls"] == 2
    assert body["latency_ms"] > 0
    assert resp.headers["X-Request-ID"]


def test_pdf_document_returns_page_citation(client):
    resp = _post(
        client,
        {"questions": ["What is the vacation policy?"]},
        "policy.pdf",
        _pdf("Vacation policy: Employees receive 20 days of paid vacation per year."),
    )
    assert resp.status_code == 200
    citation = resp.json()["results"][0]["citations"][0]
    assert citation["page"] == 1 and citation["source"] == "policy.pdf"


def test_pdf_citation_points_to_the_page_that_holds_the_answer(client):
    resp = _post(
        client,
        {"questions": ["What is the vacation policy?"]},
        "handbook.pdf",
        _pdf(
            "Welcome to the employee handbook.",
            "Vacation policy: Employees receive 20 days of paid vacation per year.",
        ),
    )
    assert resp.status_code == 200
    result = resp.json()["results"][0]
    assert result["found"]
    assert [c["page"] for c in result["citations"]] == [2]


def test_repeated_requests_all_succeed(client):
    """Regression for the intermittent 502s seen with per-request Chroma clients."""
    for _ in range(5):
        assert _post(client, ["What is the vacation policy?"], "d.json", JSON_DOC).status_code == 200


def test_question_level_failure_does_not_fail_the_request(client, service):
    service.llm = FakeLLM(error=RuntimeError("upstream exploded"))
    resp = _post(client, ["What is the vacation policy?"], "d.json", JSON_DOC)
    assert resp.status_code == 200
    item = resp.json()["results"][0]
    assert item["error"] and item["answer"] == "" and not item["found"]
    assert "exploded" not in item["error"]  # internals never leak to the client


@pytest.mark.parametrize(
    "questions,name,raw,status,message",
    [
        (["q"], "notes.txt", b"hello", 422, "Unsupported document type"),
        (["q"], "doc.pdf", b"garbage", 422, "Could not read PDF"),
        (["q"], "doc.json", b"{bad", 422, "valid UTF-8 JSON"),
        ([], "doc.json", b"{}", 422, "non-empty JSON list"),
        (["x" * 2001], "doc.json", b'{"a": 1}', 422, "exceeds 2000 characters"),
        (["q"] * 51, "doc.json", b'{"a": 1}', 422, "Too many questions"),
        (["q"], "doc.json", b"", 422, "is empty"),
    ],
)
def test_validation_errors_are_friendly(client, questions, name, raw, status, message):
    resp = _post(client, questions, name, raw)
    assert resp.status_code == status
    body = resp.json()
    assert message in body["error"] and body["request_id"]


def test_questions_file_must_be_json(client):
    resp = _post(client, ["q"], "d.json", JSON_DOC, qname="questions.txt")
    assert resp.status_code == 422 and "must be a .json file" in resp.json()["error"]


def test_missing_file_is_a_validation_error(client):
    resp = client.post("/qa", files={"questions_file": ("q.json", b'["q"]', "application/json")})
    assert resp.status_code == 422 and "questions_file" in resp.json()["error"]


def test_pdf_page_limit_is_413(client, settings):
    too_many = _pdf(*["page"] * (settings.max_pdf_pages + 1))
    resp = _post(client, ["q"], "big.pdf", too_many)
    assert resp.status_code == 413 and "too many pages" in resp.json()["error"]


def test_oversized_upload_is_413(client, settings):
    big = b"x" * (settings.max_upload_mb * 1024 * 1024 + 1)
    resp = _post(client, ["q"], "d.json", big)
    assert resp.status_code == 413 and "upload limit" in resp.json()["error"]


def test_timeout_returns_504(client, service, settings):
    async def slow(*_a, **_k):
        import asyncio

        await asyncio.sleep(1)

    service.answer_questions = slow
    app.dependency_overrides[get_settings] = lambda: settings.model_copy(update={"request_timeout_s": 0.05})
    resp = _post(client, ["q"], "d.json", JSON_DOC)
    assert resp.status_code == 504 and "timed out" in resp.json()["error"]


def test_unexpected_pipeline_failure_is_502_without_internals(client, service):
    async def boom(*_a, **_k):
        raise RuntimeError("secret internal detail")

    service.answer_questions = boom
    resp = _post(client, ["q"], "d.json", JSON_DOC)
    assert resp.status_code == 502 and "secret" not in resp.json()["error"]


def test_missing_api_key_is_503(settings):
    no_key = settings.model_copy(update={"llm_api_key": None})
    app.dependency_overrides[get_settings] = lambda: no_key
    app.dependency_overrides.pop(get_service, None)
    try:
        resp = _post(TestClient(app), ["q"], "d.json", JSON_DOC)
    finally:
        app.dependency_overrides.clear()
    assert resp.status_code == 503 and "LLM_API_KEY" in resp.json()["error"]


def test_health_and_ui():
    client = TestClient(app)
    assert client.get("/health").json() == {"status": "ok"}
    assert "Document QA Bot" in client.get("/").text


def test_request_id_is_echoed():
    resp = TestClient(app).get("/health", headers={"X-Request-ID": "abc123"})
    assert resp.headers["X-Request-ID"] == "abc123"
