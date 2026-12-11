from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from starlette.responses import Response

from app.config import Settings, get_settings
from app.loaders import DocumentError, load_questions
from app.observability import configure_logging, request_id_var
from app.rag import QAService
from app.schemas import ErrorResponse, QAResponse

logger = logging.getLogger("qa-bot")
STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    configure_logging(get_settings().log_level)
    yield


app = FastAPI(
    title="Document QA Bot",
    version="0.2.0",
    description="Question answering over PDF/JSON documents using RAG.",
    lifespan=lifespan,
)


# --------------------------------------------------------------------------- #
# Dependencies
# --------------------------------------------------------------------------- #
_service_lock = threading.Lock()
_service: QAService | None = None


def get_service(settings: Settings = Depends(get_settings)) -> QAService:
    """One service per process. The embedding model loads once, not on every request."""
    if not settings.api_key:
        raise HTTPException(status_code=503, detail="LLM_API_KEY is not configured.")
    global _service
    with _service_lock:
        if _service is None:
            _service = QAService(settings)
    return _service


# --------------------------------------------------------------------------- #
# Middleware and error handling
# --------------------------------------------------------------------------- #
def _error(status_code: int, message: str) -> JSONResponse:
    body = ErrorResponse(error=message, request_id=request_id_var.get())
    return JSONResponse(status_code=status_code, content=body.model_dump())


@app.middleware("http")
async def request_context(request: Request, call_next):
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    token = request_id_var.set(rid)
    start = time.perf_counter()
    status = 500
    try:
        response: Response = await call_next(request)
        status = response.status_code
        response.headers["X-Request-ID"] = rid
        return response
    finally:
        logger.info(
            "request",
            extra={
                "ctx": {
                    "method": request.method,
                    "path": request.url.path,
                    "status": status,
                    "latency_ms": round((time.perf_counter() - start) * 1000, 1),
                }
            },
        )
        request_id_var.reset(token)


@app.exception_handler(DocumentError)
async def document_error_handler(_: Request, exc: DocumentError) -> JSONResponse:
    return _error(exc.status_code, str(exc))


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_: Request, __: RequestValidationError) -> JSONResponse:
    return _error(
        422,
        "Invalid request. Upload both 'questions_file' and 'document_file' as multipart fields.",
    )


@app.exception_handler(HTTPException)
async def http_error_handler(_: Request, exc: HTTPException) -> JSONResponse:
    detail = exc.detail if isinstance(exc.detail, str) else "Request failed."
    return _error(exc.status_code, detail)


@app.exception_handler(Exception)
async def unhandled_error_handler(_: Request, exc: Exception) -> JSONResponse:
    logger.exception("unhandled error")
    return _error(500, "Internal server error.")


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.get("/", include_in_schema=False)
async def ui() -> FileResponse:
    index = STATIC_DIR / "index.html"
    if not index.exists():
        raise HTTPException(status_code=404, detail="UI not found.")
    return FileResponse(index)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post(
    "/qa",
    response_model=QAResponse,
    responses={
        413: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
        504: {"model": ErrorResponse},
    },
)
async def qa(
    questions_file: UploadFile = File(...),
    document_file: UploadFile = File(...),
    settings: Settings = Depends(get_settings),
    service: QAService = Depends(get_service),
) -> QAResponse:
    started = time.perf_counter()
    if not (questions_file.filename or "").lower().endswith(".json"):
        raise DocumentError("questions_file must be a .json file.")

    questions_raw = await _read_upload(questions_file, settings.max_upload_mb)
    document_raw = await _read_upload(document_file, settings.max_upload_mb)
    questions = load_questions(
        questions_raw,
        max_questions=settings.max_questions,
        max_question_chars=settings.max_question_chars,
    )
    document_name = document_file.filename or "document"

    try:
        results, usage = await asyncio.wait_for(
            service.answer_questions(document_name, document_raw, questions),
            timeout=settings.request_timeout_s,
        )
    except TimeoutError as exc:
        logger.warning("qa request timed out", extra={"ctx": {"questions": len(questions)}})
        raise HTTPException(
            status_code=504,
            detail="Request timed out. Try fewer questions or a smaller document.",
        ) from exc
    except (DocumentError, HTTPException):
        raise
    except Exception as exc:
        logger.exception("qa request failed")
        raise HTTPException(
            status_code=502,
            detail="Failed to process the document or reach the LLM provider.",
        ) from exc

    latency_ms = round((time.perf_counter() - started) * 1000, 1)
    logger.info(
        "qa completed",
        extra={
            "ctx": {
                "document": document_name,
                "questions": len(questions),
                "llm_calls": usage.llm_calls,
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "latency_ms": latency_ms,
            }
        },
    )
    return QAResponse(document=document_name, results=results, usage=usage, latency_ms=latency_ms)


async def _read_upload(upload: UploadFile, max_upload_mb: int) -> bytes:
    max_bytes = max_upload_mb * 1024 * 1024
    name = upload.filename or "upload"
    data = await upload.read(max_bytes + 1)  # read one byte past the limit to detect overflow
    if len(data) > max_bytes:
        raise DocumentError(
            f"File '{name}' exceeds the {max_upload_mb} MB upload limit.",
            status_code=413,
        )
    if not data:
        raise DocumentError(f"File '{name}' is empty.")
    return data
