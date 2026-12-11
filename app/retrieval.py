"""Dependency-free retrieval primitives: tokenizer, BM25, RRF and query variants.

These are deliberately pure Python and model-free so they are cheap, deterministic and
easy to unit test. The service in ``app.rag`` combines them with dense vector search.
"""

from __future__ import annotations

import math
import re
from collections import Counter

RRF_K = 20  # reciprocal-rank-fusion constant; smaller values weight the top ranks more
BM25_K1 = 1.5
BM25_B = 0.75
MAX_VARIANTS = 3

# Keep short but meaningful alphanumerics (s3, eu, us, ip, numbers) and common English
# stopwords out of the index. "us" is intentionally kept because it is also a region code.
_STOPWORDS = frozenset(
    """
    a an and are as at be been being but by for from had has have he her his i if in into is it
    its of on or our she that the their them there these they this those to was we were what
    when where which who will with would you your
    """.split()
)

# A code is one or more alphanumeric runs joined by '-' or '.', e.g. us-east-1 or cc7.3.2.
_CODE_RE = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")
_CODE_SPLIT_RE = re.compile(r"[-.]")


def _stem(word: str) -> str:
    """Very light plural stemming so 'providers' and 'provider' match."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("sses"):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    """Lower-case tokens with light stemming.

    Hyphenated/dotted codes are indexed twice: once as the full code (so ``us-east-1``
    matches exactly) and once as their parts (so a query for ``us`` or ``east`` still
    finds the passage). Tokens shorter than two characters are dropped unless they are
    part of a code.
    """
    tokens: list[str] = []
    for match in _CODE_RE.finditer((text or "").lower()):
        whole = match.group(0)
        parts = [part for part in _CODE_SPLIT_RE.split(whole) if part]
        if len(parts) > 1:
            tokens.append(whole)
        for part in parts:
            if len(part) < 2 or part in _STOPWORDS:
                continue
            tokens.append(_stem(part))
    return tokens


def token_overlap(a: str, b: str) -> float:
    """Jaccard overlap of the token sets of two texts, in 0..1."""
    ta, tb = set(tokenize(a)), set(tokenize(b))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    *,
    k: int = RRF_K,
    weights: list[float] | None = None,
) -> dict[str, float]:
    """Fuse ranked id lists: score = sum(weight / (k + rank)) across lists."""
    scores: dict[str, float] = {}
    for index, ranked in enumerate(ranked_lists):
        weight = weights[index] if weights is not None and index < len(weights) else 1.0
        if weight <= 0:
            continue
        seen: set[str] = set()
        for rank, key in enumerate(ranked, start=1):
            if key in seen:
                continue
            seen.add(key)
            scores[key] = scores.get(key, 0.0) + weight / (k + rank)
    return scores


class BM25Index:
    """Small BM25 index over child chunks (lexical recall for exact terms and codes)."""

    def __init__(self, texts: list[str], *, k1: float = BM25_K1, b: float = BM25_B) -> None:
        self._k1 = k1
        self._b = b
        self._tokens = [tokenize(text) for text in texts]
        self._count = len(self._tokens)
        total = sum(len(tokens) for tokens in self._tokens)
        self._avgdl = total / self._count if self._count else 0.0
        doc_freq: Counter[str] = Counter()
        for tokens in self._tokens:
            doc_freq.update(set(tokens))
        self._idf = {term: math.log(1.0 + (self._count - freq + 0.5) / (freq + 0.5)) for term, freq in doc_freq.items()}
        self._tf = [Counter(tokens) for tokens in self._tokens]
        self._lengths = [len(tokens) for tokens in self._tokens]

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        """Return (chunk_index, score) for the best lexical matches, highest first."""
        if self._count == 0 or k <= 0:
            return []
        terms = tokenize(query)
        if not terms:
            return []
        avgdl = self._avgdl or 1.0
        results: list[tuple[int, float]] = []
        for idx, frequencies in enumerate(self._tf):
            length = self._lengths[idx] or 1
            score = 0.0
            for term in terms:
                freq = frequencies.get(term)
                if not freq:
                    continue
                denom = freq + self._k1 * (1.0 - self._b + self._b * length / avgdl)
                score += self._idf.get(term, 0.0) * (freq * (self._k1 + 1.0)) / denom
            if score > 0:
                results.append((idx, score))
        results.sort(key=lambda item: (-item[1], item[0]))
        return results[:k]


def query_variants(question: str) -> list[str]:
    """Split a multi-part question into free alternative queries (no LLM call).

    Handles sentence/semicolon boundaries and long ``and`` clauses. Short fragments and
    the original question are dropped; at most ``MAX_VARIANTS`` are returned.
    """
    text = " ".join((question or "").split())
    if not text:
        return []
    core = text.strip(" ?;.!")
    if not core:
        return []

    pieces = re.split(r"[?;!.]\s+|\n+|;\s*", text)
    expanded: list[str] = []
    for piece in pieces:
        piece = piece.strip(" ?;.!")
        if not piece:
            continue
        if " and " in piece.lower():
            left, right = re.split(r"\s+and\s+", piece, maxsplit=1, flags=re.IGNORECASE)
            if len(left.split()) >= 4 and len(right.split()) >= 4:
                expanded.extend([left, right])
                continue
        expanded.append(piece)

    variants: list[str] = []
    for piece in expanded:
        piece = " ".join(piece.split())
        if len(piece.split()) < 3 or piece.casefold() == core.casefold():
            continue
        if piece not in variants:
            variants.append(piece)
    return variants[:MAX_VARIANTS]
