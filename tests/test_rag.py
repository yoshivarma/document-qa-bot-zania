import asyncio
import json

import pytest

from app.loaders import DocumentError
from app.rag import (
    NOT_FOUND_ANSWER,
    RetrievedChunk,
    TokenWindow,
    build_citations,
    dedupe_chunks,
    fit_context,
    get_chroma_client,
    is_retryable,
    limit_per_page,
    parse_llm_json,
    result_from_parsed,
    retry_delay_seconds,
    select_context,
    valid_sources,
)
from app.retrieval import BM25Index, reciprocal_rank_fusion, token_overlap
from tests.conftest import GOOD

DOC = json.dumps({"policies": {"vacation": "Employees receive 20 days of paid vacation per year."}}).encode()


def chunk(text, score, page=None):
    return RetrievedChunk(text=text, source="d.json", page=page, score=score)


# ---- pure helpers ----------------------------------------------------------
def test_select_context_keeps_close_matches_only():
    cands = [chunk("best", 0.80), chunk("close", 0.75), chunk("weak", 0.50)]
    assert [c.text for c in select_context(cands, min_similarity=0.0, margin=0.10)] == [
        "best",
        "close",
    ]
    assert [c.text for c in select_context(cands, min_similarity=0.78, margin=0.10)] == ["best"]
    assert select_context([], min_similarity=0.0, margin=0.1) == []


def test_fit_context_respects_budget_and_truncates_last():
    chunks = [chunk("a" * 50, 0.9), chunk("b" * 50, 0.8), chunk("c" * 50, 0.7)]
    kept = fit_context(chunks, max_chars=80)
    assert len(kept) == 2 and kept[1].text.endswith("[...truncated]")


@pytest.mark.parametrize(
    "content,expected",
    [
        ('{"found": true, "answer": "x", "sources": [1]}', True),
        ('```json\n{"found": true, "answer": "x"}\n```', True),
        ('Here you go: {"answer": "x", "found": false} thanks', True),
        ("plain prose with no json", False),
        ('["answer", "found"]', False),
        ('{"unrelated": 1}', False),
    ],
)
def test_parse_llm_json(content, expected):
    assert (parse_llm_json(content) is not None) == expected


def test_valid_sources_filters_out_of_range_bools_and_duplicates():
    assert valid_sources([1, "2", 2, 9, True, 0, "x"], num_chunks=3) == [1, 2]
    assert valid_sources("1", num_chunks=3) == []


def test_citations_are_deduplicated_and_truncated():
    long_text = "word " * 200
    cites = build_citations([chunk(long_text, 0.9), chunk(long_text, 0.8)])
    assert len(cites) == 1
    assert len(cites[0].excerpt) <= 300


def test_result_uses_cited_chunk_and_flags_missing_citations():
    chunks = [chunk("first excerpt", 0.9, page=1), chunk("second excerpt", 0.8, page=2)]
    cited = result_from_parsed("Q?", {"found": True, "answer": "A", "sources": [2]}, chunks)
    assert cited.grounded and cited.citations[0].page == 2

    uncited = result_from_parsed("Q?", {"found": True, "answer": "A", "sources": []}, chunks)
    assert not uncited.grounded and uncited.citations[0].page == 1


def test_model_not_found_is_normalised():
    res = result_from_parsed("Q?", {"found": "false", "answer": "guess"}, [chunk("x", 0.9)])
    assert res.answer == NOT_FOUND_ANSWER and not res.found


def test_retry_delay_honours_provider_hint_and_backs_off():
    assert retry_delay_seconds(Exception("Please try again in 1.5s"), 0) == 1.5
    assert retry_delay_seconds(Exception("try again in 250ms"), 0) == 0.5  # floor
    assert retry_delay_seconds(Exception("no hint"), 2) == 8.0


def test_retryable_classification():
    assert is_retryable(Exception("429 rate limit reached"))
    assert is_retryable(Exception("connection reset"))
    assert not is_retryable(RuntimeError("bad request: invalid schema"))


def test_hallucination_guards_dedupe_and_lexical_recall():
    a = "The vendor will notify without undue delay."
    b = "The vendor will notify without undue delay!"
    assert token_overlap(a, b) > 0.8
    kept = dedupe_chunks([chunk(a, 0.9), chunk(b, 0.8), chunk("Unrelated text", 0.7)])
    assert [c.text for c in kept] == [a, "Unrelated text"]

    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a"]])
    assert fused["a"] > fused["c"] and fused["b"] > fused["c"]

    index = BM25Index(["vacation policy is generous", "the host region is us-east-1", "remote work is allowed"])
    assert index.search("us-east-1", 2)[0][0] == 1


def test_build_citations_prefers_child_excerpt_and_centers_on_answer():
    parent = RetrievedChunk(
        text="x" * 1000,
        source="doc.pdf",
        page=2,
        score=0.9,
        excerpt="Data is retained for 90 days, after which it is deleted.",
    )
    cites = build_citations([parent], answer="retention period")
    assert cites[0].page == 2
    assert "90 days" in cites[0].excerpt and len(cites[0].excerpt) <= 300


def test_not_found_answers_are_not_grounded():
    res = result_from_parsed("Q?", {"found": False, "answer": "guess", "sources": [1]}, [chunk("x", 0.9)])
    assert not res.found and not res.grounded


def test_limit_per_page_prefers_distinct_pages_and_backfills():
    chunks = [
        chunk("p5 first", 0.9, page=5),
        chunk("p5 second", 0.8, page=5),
        chunk("p7 only", 0.7, page=7),
        chunk("p9 only", 0.6, page=9),
    ]
    kept = limit_per_page(chunks, max_per_page=1, limit=3)
    assert [c.text for c in kept] == ["p5 first", "p7 only", "p9 only"]

    # Fewer distinct pages than the budget: fill with the deferred same-page chunks.
    kept = limit_per_page(chunks[:2], max_per_page=1, limit=3)
    assert [c.text for c in kept] == ["p5 first", "p5 second"]

    # JSON chunks (page=None) are never capped.
    json_chunks = [chunk("a", 0.9), chunk("b", 0.8), chunk("c", 0.7)]
    assert len(limit_per_page(json_chunks, max_per_page=1)) == 3


# ---- service behaviour with a fake LLM ------------------------------------
async def test_irrelevant_question_skips_llm(settings, llm):
    strict = settings.model_copy(update={"min_similarity": 1.0})
    from app.rag import QAService
    from tests.conftest import FakeEmbeddings

    svc = QAService(strict)
    svc.llm, svc.embeddings = llm, FakeEmbeddings()
    results, usage = await svc.answer_questions("d.json", DOC, ["What is the maternity policy?"])
    assert results[0].answer == NOT_FOUND_ANSWER and llm.calls == 0 and usage.llm_calls == 0


async def test_malformed_json_is_repaired_once(service, llm):
    llm.scripted = ["definitely not json", GOOD]
    results, usage = await service.answer_questions("d.json", DOC, ["Vacation?"])
    assert results[0].found and results[0].error is None
    assert llm.calls == 2 and usage.llm_calls == 2


async def test_malformed_json_twice_becomes_item_error(service, llm):
    llm.scripted = ["nope", "still nope"]
    results, _ = await service.answer_questions("d.json", DOC, ["Vacation?"])
    assert not results[0].found and results[0].answer == "" and "unreadable" in results[0].error


async def test_non_retryable_error_is_isolated_per_question(service, llm):
    llm.error = RuntimeError("bad request")
    results, _ = await service.answer_questions("d.json", DOC, ["Q1?", "Q2?"])
    assert len(results) == 2 and all(r.error for r in results)


async def test_retryable_error_then_success(service, llm):
    llm.scripted = [Exception("429 rate limit, try again in 0.01s"), GOOD]
    results, _ = await service.answer_questions("d.json", DOC, ["Vacation?"])
    assert results[0].found and results[0].error is None and llm.calls == 2


async def test_duplicate_questions_cost_one_llm_call(service, llm):
    results, usage = await service.answer_questions("d.json", DOC, ["Vacation?", "Vacation?"])
    assert len(results) == 2 and results[0] == results[1]
    assert llm.calls == 1 and usage.llm_calls == 1


async def test_large_document_uses_one_batched_expansion_call(settings, llm):
    from app.rag import QAService
    from tests.conftest import FakeEmbeddings

    cfg = settings.model_copy(
        update={
            "parent_chunk_size": 200,
            "parent_chunk_overlap": 0,
            "child_chunk_size": 100,
            "child_chunk_overlap": 0,
            "top_k": 1,
        }
    )
    svc = QAService(cfg)
    svc.llm, svc.embeddings = llm, FakeEmbeddings()
    llm.scripted = [
        {"expansions": [["paid time off", "vacation days"], ["annual leave"]]},
        GOOD,
    ]
    doc = json.dumps({"text": "vacation policy " * 200}).encode()
    results, usage = await svc.answer_questions(
        "big.json", doc, ["What is the vacation policy?", "How many vacation days do employees get?"]
    )
    assert all(result.found for result in results)
    assert usage.llm_calls == 3  # exactly one batched expansion + one answer per question


async def test_single_question_never_triggers_expansion(settings, llm):
    from app.rag import QAService
    from tests.conftest import FakeEmbeddings

    cfg = settings.model_copy(
        update={
            "parent_chunk_size": 200,
            "parent_chunk_overlap": 0,
            "child_chunk_size": 100,
            "child_chunk_overlap": 0,
            "top_k": 1,
        }
    )
    svc = QAService(cfg)
    svc.llm, svc.embeddings = llm, FakeEmbeddings()
    doc = json.dumps({"text": "vacation policy " * 200}).encode()
    results, usage = await svc.answer_questions("big.json", doc, ["What is the vacation policy?"])
    assert results[0].found
    assert usage.llm_calls == 1  # no batched expansion for a single question


async def test_query_expansion_can_be_disabled(settings, llm):
    from app.rag import QAService
    from tests.conftest import FakeEmbeddings

    cfg = settings.model_copy(
        update={
            "enable_query_expansion": False,
            "parent_chunk_size": 200,
            "parent_chunk_overlap": 0,
            "child_chunk_size": 100,
            "child_chunk_overlap": 0,
            "top_k": 1,
        }
    )
    svc = QAService(cfg)
    svc.llm, svc.embeddings = llm, FakeEmbeddings()
    doc = json.dumps({"text": "vacation policy " * 200}).encode()
    results, usage = await svc.answer_questions(
        "big.json", doc, ["What is the vacation policy?", "How many vacation days do employees get?"]
    )
    assert all(result.found for result in results)
    assert usage.llm_calls == 2  # exactly one answer per question


async def test_questions_run_concurrently_up_to_the_limit(service, llm):
    llm.delay = 0.05
    await service.answer_questions("d.json", DOC, ["Vacation?", "Vacation policy?", "vacation days?"])
    assert llm.max_in_flight == 3  # settings.llm_max_concurrency


async def test_concurrency_limit_is_enforced(settings, llm):
    from app.rag import QAService
    from tests.conftest import FakeEmbeddings

    svc = QAService(settings.model_copy(update={"llm_max_concurrency": 1}))
    svc.llm, svc.embeddings = llm, FakeEmbeddings()
    llm.delay = 0.02
    await svc.answer_questions("d.json", DOC, ["Vacation?", "Vacation policy?", "vacation days?"])
    assert llm.max_in_flight == 1


async def test_temporary_collections_are_deleted(service, settings):
    await service.answer_questions("d.json", DOC, ["Vacation?"])
    client = get_chroma_client(settings.chroma_path)
    names = [getattr(c, "name", c) for c in client.list_collections()]
    assert not [n for n in names if str(n).startswith("qa-")]


async def test_parallel_documents_do_not_fail(service):
    """Regression: a per-request EphemeralClient created in worker threads raised intermittent
    'Could not connect to tenant' errors (surfaced to users as 502)."""
    docs = [
        json.dumps({"policies": {"vacation": f"Employees receive {n} days of paid vacation."}}).encode()
        for n in range(8)
    ]
    outcomes = await asyncio.gather(
        *(service.answer_questions(f"d{n}.json", d, ["What is the vacation policy?"]) for n, d in enumerate(docs)),
        return_exceptions=True,
    )
    assert not [o for o in outcomes if isinstance(o, BaseException)]
    assert all(results[0].found for results, _ in outcomes)


async def test_oversized_document_is_rejected(settings, llm):
    from app.rag import QAService
    from tests.conftest import FakeEmbeddings

    svc = QAService(settings.model_copy(update={"max_chunks": 1, "chunk_size": 200, "chunk_overlap": 0}))
    svc.llm, svc.embeddings = llm, FakeEmbeddings()
    big = json.dumps({"text": "vacation " * 500}).encode()
    with pytest.raises(DocumentError) as exc:
        await svc.answer_questions("big.json", big, ["Vacation?"])
    assert exc.value.status_code == 413


def test_not_found_has_no_citations():
    res = result_from_parsed("Q?", {"found": False, "answer": "guess", "sources": [1]}, [chunk("x", 0.9)])
    assert res.citations == [] and not res.grounded


async def test_token_window_waits_when_budget_is_spent():
    import time

    window = TokenWindow(tokens_per_minute=10, window_s=0.2)
    await window.acquire(10)
    started = time.monotonic()
    await window.acquire(10)
    assert time.monotonic() - started >= 0.15


async def test_token_window_without_limit_never_waits():
    import time

    window = TokenWindow(tokens_per_minute=None)
    started = time.monotonic()
    await window.acquire(10_000)
    assert time.monotonic() - started < 0.1


async def test_collection_is_deleted_when_the_llm_fails(service, settings, llm):
    llm.error = RuntimeError("upstream exploded")
    results, _ = await service.answer_questions("d.json", DOC, ["Vacation?"])
    assert results[0].error
    client = get_chroma_client(settings.chroma_path)
    names = [getattr(c, "name", c) for c in client.list_collections()]
    assert not [n for n in names if str(n).startswith("qa-")]
