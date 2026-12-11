"""Configuration parsing and model-capability guards."""

from app.config import Settings
from app.rag import _is_reasoning_model


def test_blank_optional_settings_are_treated_as_none(monkeypatch):
    monkeypatch.setenv("LLM_TOKENS_PER_MINUTE", "")
    monkeypatch.setenv("LLM_REASONING_EFFORT", "")
    settings = Settings(_env_file=None)
    assert settings.llm_tokens_per_minute is None
    assert settings.llm_reasoning_effort is None


def test_retrieval_defaults_match_the_documented_design():
    settings = Settings(_env_file=None)
    assert settings.top_k == 8
    assert settings.context_margin == 0.35
    assert settings.keyword_weight == 1.25
    assert settings.request_timeout_s == 180.0
    assert settings.enable_query_expansion is True


def test_reasoning_effort_is_only_sent_to_reasoning_models():
    assert _is_reasoning_model("openai/gpt-oss-20b")
    assert _is_reasoning_model("o3-mini")
    assert _is_reasoning_model("qwen3-32b")
    assert _is_reasoning_model("deepseek-r1")
    assert _is_reasoning_model("gemini-2.5-flash")
    assert not _is_reasoning_model("gpt-4o-mini")
    assert not _is_reasoning_model("llama-3.3-70b-versatile")
