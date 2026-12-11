from __future__ import annotations

import json
import re
from collections.abc import Iterator
from io import BytesIO
from typing import Any

from langchain_core.documents import Document
from pypdf import PdfReader
from pypdf.errors import PyPdfError

MAX_JSON_DEPTH = 60
QUESTION_KEYS = ("question", "query", "text")

_HORIZONTAL_SPACE_RE = re.compile(r"[^\S\n]+")
_LINE_WRAP_HYPHEN_RE = re.compile(r"(\w)-\s*\n\s*(\w)")
_SPACED_HYPHEN_RE = re.compile(r"(?<=\w)[^\S\n]+-(?=\w)")
_EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")


def normalize_pdf_text(text: str) -> str:
    """Undo common PDF text-extraction artifacts before chunking.

    - Join words split by a line-wrap hyphen ("com-\\npany" -> "company").
    - Collapse runs of horizontal whitespace that table extraction inserts.
    - Re-attach spaces around hyphens in codes ("EU -CENTRAL-1" -> "EU-CENTRAL-1").
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _LINE_WRAP_HYPHEN_RE.sub(r"\1\2", text)
    text = _HORIZONTAL_SPACE_RE.sub(" ", text)
    text = _SPACED_HYPHEN_RE.sub("-", text)
    text = _EXCESS_NEWLINES_RE.sub("\n\n", text)
    return text.strip()


class DocumentError(ValueError):
    """Raised for invalid or unsupported user input."""

    def __init__(self, message: str, status_code: int = 422):
        super().__init__(message)
        self.status_code = status_code


def load_questions(raw: bytes, *, max_questions: int, max_question_chars: int) -> list[str]:
    """Parse questions from JSON bytes.

    Accepted formats:
    - ["question 1", "question 2"]
    - {"questions": ["question 1", "question 2"]}
    - [{"question": "q1"}, {"query": "q2"}, {"text": "q3"}]
    """
    try:
        payload = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise DocumentError("Questions file must be valid UTF-8 JSON.") from exc

    if isinstance(payload, dict):
        payload = payload.get("questions")

    if not isinstance(payload, list) or not payload:
        raise DocumentError("Questions file must contain a non-empty JSON list of questions.")

    if len(payload) > max_questions:
        raise DocumentError(f"Too many questions: {len(payload)} (max {max_questions}).")

    questions: list[str] = []
    for i, item in enumerate(payload, start=1):
        if isinstance(item, dict):
            item = next((item[key] for key in QUESTION_KEYS if key in item), None)
        if not isinstance(item, str) or not item.strip():
            raise DocumentError(f"Question {i} must be a non-empty string.")
        question = item.strip()
        if len(question) > max_question_chars:
            raise DocumentError(f"Question {i} exceeds {max_question_chars} characters.")
        questions.append(question)
    return questions


def load_document(
    filename: str,
    raw: bytes,
    *,
    max_pdf_pages: int,
    max_document_chars: int,
) -> list[Document]:
    """Load a PDF or JSON file into LangChain Documents."""
    name = (filename or "document").strip()
    lower = name.lower()
    if lower.endswith(".pdf"):
        return _load_pdf(
            name,
            raw,
            max_pdf_pages=max_pdf_pages,
            max_document_chars=max_document_chars,
        )
    if lower.endswith(".json"):
        return _load_json(name, raw, max_document_chars=max_document_chars)
    raise DocumentError("Unsupported document type. Upload a .pdf or .json file.")


def _load_pdf(name: str, raw: bytes, *, max_pdf_pages: int, max_document_chars: int) -> list[Document]:
    try:
        reader = PdfReader(BytesIO(raw))
    except Exception as exc:
        # DependencyError (e.g. AES-encrypted PDF missing crypto deps) is not a PyPdfError.
        if "cryptography" in str(exc).lower() or exc.__class__.__name__ == "DependencyError":
            raise DocumentError(
                "This PDF requires crypto support to decrypt/read. Install pypdf crypto dependencies (pypdf[crypto])."
            ) from exc
        if isinstance(exc, (PyPdfError, ValueError, OSError)):
            raise DocumentError("Could not read PDF file. The file may be corrupt.") from exc
        raise

    if reader.is_encrypted:
        try:
            if not reader.decrypt(""):
                raise DocumentError("Encrypted PDFs are not supported.")
        except DocumentError:
            raise
        except Exception as exc:
            raise DocumentError("Encrypted PDFs are not supported.") from exc

    if len(reader.pages) == 0:
        raise DocumentError("PDF contains no pages.")
    if len(reader.pages) > max_pdf_pages:
        raise DocumentError(
            f"PDF has too many pages ({len(reader.pages)}). Max allowed is {max_pdf_pages}.",
            status_code=413,
        )

    docs: list[Document] = []
    total_chars = 0
    for page_num, page in enumerate(reader.pages, start=1):
        text = normalize_pdf_text(page.extract_text() or "")
        if not text:
            continue
        total_chars += len(text)
        if total_chars > max_document_chars:
            raise DocumentError(
                f"Document text exceeds max size ({max_document_chars} characters).",
                status_code=413,
            )
        docs.append(Document(page_content=text, metadata={"source": name, "page": page_num}))

    if not docs:
        raise DocumentError("No extractable text found in PDF. Scanned/image PDFs are not supported in this MVP.")
    return docs


def _load_json(name: str, raw: bytes, *, max_document_chars: int) -> list[Document]:
    try:
        payload = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise DocumentError("Document JSON must be valid UTF-8 JSON.") from exc

    blocks: list[str] = []
    total_chars = 0
    for section in _json_sections(payload):
        block = "\n".join(section)
        total_chars += len(block) + (2 if blocks else 0)  # account for the "\n\n" separator
        if total_chars > max_document_chars:
            raise DocumentError(
                f"Document text exceeds max size ({max_document_chars} characters).",
                status_code=413,
            )
        blocks.append(block)

    if not blocks:
        raise DocumentError("JSON document did not contain any readable values.")
    return [Document(page_content="\n\n".join(blocks), metadata={"source": name})]


def _json_sections(node: Any) -> Iterator[list[str]]:
    """Yield one group of `path: value` lines per top-level record.

    Blank lines between top-level records make the flattened document easier to read
    (and to split into coherent chunks) than one long unbroken list of leaves.
    """
    if isinstance(node, dict) and node:
        for key, value in node.items():
            lines = list(_flatten_json(value, str(key)))
            if lines:
                yield lines
        return
    lines = list(_flatten_json(node))
    if lines:
        yield lines


def _flatten_json(node: Any, prefix: str = "", depth: int = 0) -> Iterator[str]:
    if depth > MAX_JSON_DEPTH:
        raise DocumentError("JSON document is too deeply nested.")

    if isinstance(node, dict):
        for key, value in node.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            yield from _flatten_json(value, path, depth + 1)
        return
    if isinstance(node, list):
        for idx, value in enumerate(node):
            path = f"{prefix}[{idx}]"
            yield from _flatten_json(value, path, depth + 1)
        return

    if node is None:
        value = "null"
    elif isinstance(node, bool):
        value = "true" if node else "false"
    else:
        value = str(node).strip()
    # Leaf strings can contain newlines; flatten them so one value stays on its path line.
    value = " ".join(value.split())
    if value:
        key = prefix or "value"
        yield f"{key}: {value}"
