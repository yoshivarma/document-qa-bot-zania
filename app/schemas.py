from pydantic import BaseModel, Field


class Citation(BaseModel):
    source: str
    page: int | None = Field(default=None, description="1-based page number for PDFs")
    excerpt: str = Field(description="Supporting excerpt from the document")


class QAResult(BaseModel):
    question: str
    answer: str
    found: bool = Field(description="False when the document does not support an answer")
    grounded: bool = Field(
        default=False,
        description="True only when found, without error, and backed by at least one cited excerpt",
    )
    citations: list[Citation] = Field(default_factory=list)
    error: str | None = Field(default=None, description="Set when this question could not be answered")


class Usage(BaseModel):
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0


class QAResponse(BaseModel):
    document: str
    results: list[QAResult]
    usage: Usage = Field(default_factory=Usage)
    latency_ms: float = 0.0


class ErrorResponse(BaseModel):
    error: str
    request_id: str | None = None
