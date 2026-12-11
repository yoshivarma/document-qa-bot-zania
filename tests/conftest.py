import asyncio
import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage, HumanMessage

from app.config import Settings, get_settings
from app.main import app, get_service
from app.rag import QAService


class FakeEmbeddings(Embeddings):
    """Deterministic embeddings for tests (no model download).

    The last dimension is always positive so no vector is all zeros.
    """

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)

    @staticmethod
    def _vec(text: str) -> list[float]:
        t = text.lower()
        return [
            float(t.count("vacation") + t.count("pto") + t.count("time off")),
            float(t.count("sick")),
            float(t.count("remote") + t.count("work from home")),
            0.05 + (len(t) % 7) / 10.0,
        ]


class FakeLLM:
    """Fake chat model.

    By default it answers from keywords in the context, citing excerpt 1 like a faithful model.
    `scripted` replies are consumed first, in order; an Exception item is raised instead.
    """

    def __init__(self, *, scripted=None, error=None, delay=0.0, answer=None):
        self.scripted = list(scripted or [])
        self.error = error
        self.delay = delay
        self.answer = answer
        self.calls = 0
        self.in_flight = 0
        self.max_in_flight = 0

    async def ainvoke(self, messages):
        self.calls += 1
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            if self.delay:
                await asyncio.sleep(self.delay)
            if self.error is not None:
                raise self.error
            if self.scripted:
                item = self.scripted.pop(0)
                if isinstance(item, Exception):
                    raise item
                content = item if isinstance(item, str) else json.dumps(item)
            else:
                content = json.dumps(self._default_payload(messages))
            return AIMessage(
                content=content,
                usage_metadata={
                    "input_tokens": 100,
                    "output_tokens": 20,
                    "total_tokens": 120,
                },
            )
        finally:
            self.in_flight -= 1

    def _default_payload(self, messages):
        if self.answer is not None:
            return {"found": True, "answer": self.answer, "sources": [1]}
        human = next(m.content for m in messages if isinstance(m, HumanMessage) and "Context:" in m.content)
        question = human.rsplit("Question:", 1)[-1].strip().lower()
        context = human.lower()
        if "vacation" in question and "vacation" in context:
            return {
                "found": True,
                "answer": "Employees receive 20 days of paid vacation per year.",
                "sources": [1],
            }
        if "sick" in question and "sick" in context:
            return {
                "found": True,
                "answer": "Employees receive 10 paid sick days per year.",
                "sources": [1],
            }
        return {
            "found": False,
            "answer": "The document does not contain this information.",
            "sources": [],
        }


GOOD = {
    "found": True,
    "answer": "Employees receive 20 days of paid vacation per year.",
    "sources": [1],
}


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None,  # tests are hermetic: never depend on a developer's local .env
        llm_api_key="test-key",
        llm_base_url="https://example.test/v1",
        llm_model="test-model",
        embedding_model="fake",
        chroma_path=str(tmp_path / "chroma"),
        max_upload_mb=2,
        max_pdf_pages=10,
        request_timeout_s=30,
        llm_min_interval_s=0,
        llm_max_retries=1,
        llm_max_concurrency=3,
    )


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def service(settings, llm) -> QAService:
    svc = QAService(settings)
    svc.llm = llm
    svc.embeddings = FakeEmbeddings()
    return svc


@pytest.fixture
def client(service, settings):
    """HTTP client wired to the real API with a fake LLM and deterministic embeddings."""
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_service] = lambda: service
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()  # always clean up, even when an assertion fails
