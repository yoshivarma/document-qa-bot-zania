from functools import lru_cache

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables / .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # LLM provider (any OpenAI-compatible endpoint: Groq, Gemini, OpenAI, ...)
    llm_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("LLM_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"),
    )
    llm_base_url: str = Field(
        default="https://api.groq.com/openai/v1",
        validation_alias=AliasChoices("LLM_BASE_URL", "GROQ_BASE_URL", "OPENAI_BASE_URL"),
    )
    llm_model: str = Field(default="openai/gpt-oss-20b")
    llm_timeout_s: float = Field(default=30.0, gt=0, le=300)
    llm_max_retries: int = Field(default=3, ge=0, le=8)
    llm_max_concurrency: int = Field(default=3, ge=1, le=10)
    llm_min_interval_s: float = Field(default=0.5, ge=0.0, le=30.0)
    llm_max_completion_tokens: int = Field(default=1024, ge=64, le=4096)
    llm_tokens_per_minute: int | None = Field(
        default=None,
        ge=0,
        le=2_000_000,
        description="Optional proactive sliding-window token budget (e.g. 7000 on an 8000 TPM tier).",
    )
    llm_reasoning_effort: str | None = Field(
        default="low",
        description="Reasoning effort sent only to models that support it. Ignored otherwise.",
    )
    enable_query_expansion: bool = Field(
        default=True,
        description="One batched LLM expansion call for multi-question requests on larger documents.",
    )

    # Embeddings and vector store
    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5")
    fastembed_cache_dir: str | None = Field(default=None)
    chroma_path: str = Field(default="data/chroma")

    # Chunking and retrieval
    # Parent chunks are what the LLM sees; child chunks are what gets embedded and matched.
    parent_chunk_size: int = Field(default=1400, ge=200, le=8000)
    parent_chunk_overlap: int = Field(default=150, ge=0, le=2000)
    child_chunk_size: int = Field(default=420, ge=100, le=4000)
    child_chunk_overlap: int = Field(default=60, ge=0, le=1000)
    top_k: int = Field(default=8, ge=1, le=20)
    min_similarity: float = Field(default=0.0, ge=0.0, le=1.0)
    context_margin: float = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
        description="Dense pre-fusion filter: drop chunks this far below the best dense match.",
    )
    keyword_weight: float = Field(
        default=1.25,
        ge=0.25,
        le=4.0,
        description="RRF weight for BM25 lexical lists relative to dense lists.",
    )
    max_context_chars: int = Field(default=12000, ge=1000, le=100000)

    # Input limits
    max_questions: int = Field(default=50, ge=1, le=200)
    max_question_chars: int = Field(default=2000, ge=10, le=5000)
    max_upload_mb: int = Field(default=10, ge=1, le=100)
    max_pdf_pages: int = Field(default=300, ge=1, le=5000)
    max_document_chars: int = Field(default=2_000_000, ge=1000)
    max_chunks: int = Field(default=2000, ge=1, le=20000)

    # Runtime
    request_timeout_s: float = Field(default=180.0, gt=0, le=300)
    log_level: str = Field(default="INFO")

    @field_validator("llm_tokens_per_minute", mode="before")
    @classmethod
    def _blank_int_to_none(cls, value: object) -> object:
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        return value

    @field_validator("llm_reasoning_effort", mode="before")
    @classmethod
    def _blank_effort_to_none(cls, value: object) -> object:
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        return value

    @model_validator(mode="after")
    def _check_consistency(self) -> "Settings":
        if self.parent_chunk_overlap >= self.parent_chunk_size:
            raise ValueError("PARENT_CHUNK_OVERLAP must be smaller than PARENT_CHUNK_SIZE")
        if self.child_chunk_overlap >= self.child_chunk_size:
            raise ValueError("CHILD_CHUNK_OVERLAP must be smaller than CHILD_CHUNK_SIZE")
        if self.child_chunk_size > self.parent_chunk_size:
            raise ValueError("CHILD_CHUNK_SIZE must not exceed PARENT_CHUNK_SIZE")
        upper = self.log_level.upper().strip()
        if upper not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError("LOG_LEVEL must be DEBUG, INFO, WARNING, ERROR or CRITICAL")
        self.log_level = upper
        if self.llm_reasoning_effort is not None:
            effort = self.llm_reasoning_effort.lower().strip()
            if effort not in {"low", "medium", "high"}:
                raise ValueError("LLM_REASONING_EFFORT must be low, medium, high or empty")
            self.llm_reasoning_effort = effort
        return self

    @property
    def api_key(self) -> str | None:
        if self.llm_api_key is None:
            return None
        value = self.llm_api_key.get_secret_value().strip()
        if not value or value.lower() in {"changeme", "your-key-here"}:
            return None
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()
