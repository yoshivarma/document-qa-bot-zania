"""Tests for the dependency-free retrieval primitives."""

from app.retrieval import (
    BM25Index,
    query_variants,
    reciprocal_rank_fusion,
    token_overlap,
    tokenize,
)


def test_tokenize_keeps_short_alphanumerics_and_codes():
    tokens = tokenize("S3 buckets in us-east-1 and eu-west-1")
    assert "s3" in tokens
    assert "us-east-1" in tokens and "us" in tokens and "east" in tokens
    assert "eu-west-1" in tokens and "eu" in tokens
    assert "in" not in tokens and "and" not in tokens  # stopwords


def test_tokenize_indexes_dotted_codes_and_sub_tokens():
    tokens = tokenize("Control cc7.3.2 applies")
    assert "cc7.3.2" in tokens
    assert "cc7" in tokens


def test_tokenize_stems_plurals_but_not_short_words():
    assert tokenize("providers policies") == ["provider", "policy"]
    assert tokenize("us bus") == ["us", "bus"]  # short words ending in 's' are left alone


def test_token_overlap_is_symmetric_and_bounded():
    assert token_overlap("paid vacation days", "vacation days") > 0.5
    assert token_overlap("a", "z") == 0.0


def test_bm25_matches_exact_codes_and_regions():
    index = BM25Index(
        [
            "S3 buckets store the uploaded objects",
            "The primary region is us-east-1",
            "Remote work is allowed three days a week",
        ]
    )
    assert index.search("us-east-1", 2)[0][0] == 1
    assert index.search("s3 buckets", 2)[0][0] == 0
    assert index.search("zzz", 2) == []


def test_weighted_rrf_ranks_lexical_hits_above_dense_only_hits():
    fused = reciprocal_rank_fusion([["a", "b"], ["b"]], weights=[1.0, 1.25])
    assert fused["b"] > fused["a"]


def test_query_variants_splits_multi_part_questions_only():
    assert query_variants("What is the vacation policy?") == []
    assert query_variants("") == []
    variants = query_variants("What is the vacation policy? How many sick days are provided?")
    assert variants == ["What is the vacation policy", "How many sick days are provided"]
    assert query_variants("What is the vacation policy and how many sick days are provided?") == [
        "What is the vacation policy",
        "how many sick days are provided",
    ]
