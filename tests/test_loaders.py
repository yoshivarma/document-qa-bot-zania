import io
import json

import pytest
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from app.loaders import DocumentError, load_document, load_questions, normalize_pdf_text


def _pdf(text: str) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.drawString(72, 720, text)
    c.showPage()
    c.save()
    return buf.getvalue()


def test_load_questions_accepts_both_shapes():
    assert load_questions(json.dumps(["  X?  "]).encode(), max_questions=5, max_question_chars=50) == ["X?"]
    assert load_questions(
        json.dumps({"questions": ["Y?"]}).encode(),
        max_questions=5,
        max_question_chars=50,
    ) == ["Y?"]


@pytest.mark.parametrize(
    "raw,message",
    [
        (b"{}", "non-empty JSON list"),
        (b"not json", "valid UTF-8 JSON"),
        (json.dumps([1, 2]).encode(), "must be a non-empty string"),
        (json.dumps(["  "]).encode(), "must be a non-empty string"),
        (json.dumps(["q"] * 3).encode(), "Too many questions"),
        (json.dumps(["x" * 60]).encode(), "exceeds 50 characters"),
    ],
)
def test_load_questions_rejects_bad_input(raw, message):
    with pytest.raises(DocumentError, match=message):
        load_questions(raw, max_questions=2, max_question_chars=50)


def test_json_document_is_flattened_with_paths():
    docs = load_document(
        "doc.json",
        b'{"a": {"b": 1}, "items": ["x", null, true]}',
        max_pdf_pages=10,
        max_document_chars=10000,
    )
    text = docs[0].page_content
    assert "a.b: 1" in text and "items[0]: x" in text and "items[1]: null" in text and "items[2]: true" in text


def test_pdf_keeps_page_numbers():
    docs = load_document("policy.pdf", _pdf("Hello policy"), max_pdf_pages=10, max_document_chars=10000)
    assert docs[0].metadata == {"source": "policy.pdf", "page": 1}


@pytest.mark.parametrize(
    "name,raw,message",
    [
        ("notes.txt", b"hello", "Unsupported document type"),
        ("doc.json", b"{bad", "valid UTF-8 JSON"),
        ("doc.pdf", b"not a pdf", "Could not read PDF"),
    ],
)
def test_bad_documents_are_rejected(name, raw, message):
    with pytest.raises(DocumentError, match=message):
        load_document(name, raw, max_pdf_pages=10, max_document_chars=10000)


def test_pdf_page_limit_is_413():
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    for _ in range(3):
        c.drawString(72, 720, "page")
        c.showPage()
    c.save()
    with pytest.raises(DocumentError) as exc:
        load_document("p.pdf", buf.getvalue(), max_pdf_pages=2, max_document_chars=10000)
    assert exc.value.status_code == 413


def test_pdf_normalization_repairs_extraction_artifacts():
    text = normalize_pdf_text("Amazon  Web  services\nEU -CENTRAL-1\ncom-\npany")
    assert "Amazon Web services" in text
    assert "EU-CENTRAL-1" in text
    assert "company" in text


def test_load_questions_accepts_dict_shaped_items():
    raw = json.dumps([{"question": "Q1?"}, {"query": "Q2?"}, {"text": "Q3?"}]).encode()
    assert load_questions(raw, max_questions=5, max_question_chars=50) == ["Q1?", "Q2?", "Q3?"]


def test_json_leaf_newlines_are_flattened_and_sections_separated():
    docs = load_document(
        "doc.json",
        json.dumps({"a": {"note": "line one\nline two"}, "b": {"x": "y"}}).encode(),
        max_pdf_pages=10,
        max_document_chars=10000,
    )
    text = docs[0].page_content
    assert "a.note: line one line two" in text
    assert "\n\n" in text


def test_json_document_overflow_is_checked_incrementally():
    raw = json.dumps({"a": "x" * 100, "b": "y" * 100}).encode()
    with pytest.raises(DocumentError) as exc:
        load_document("doc.json", raw, max_pdf_pages=10, max_document_chars=50)
    assert exc.value.status_code == 413
