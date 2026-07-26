"""TF-IDF math utilities (pure Python, no dependencies).

We avoid neural embeddings so retrieval runs with zero model downloads and zero
latency. For a small, domain-specific corpus this keyword-overlap approach is
reliable and fully transparent.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, Iterable, List

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "then", "else", "of", "to",
    "in", "on", "at", "for", "with", "by", "from", "as", "is", "are", "was",
    "were", "be", "been", "being", "this", "that", "these", "those", "it",
    "its", "into", "about", "you", "your", "we", "our", "i", "he", "she",
    "they", "them", "his", "her", "do", "does", "did", "so", "not", "no",
}

_TOKEN_RE = re.compile(r"[^a-z0-9\s]")


def tokenize(text: str) -> List[str]:
    """Lowercase word tokens, punctuation and stopwords removed."""
    if not text:
        return []
    cleaned = _TOKEN_RE.sub(" ", text.lower())
    return [t for t in cleaned.split() if len(t) > 1 and t not in STOPWORDS]


def term_frequency(text: str) -> Counter:
    """Raw term-frequency counter for a piece of text."""
    return Counter(tokenize(text))


def compute_idf(tf_maps: Iterable[Counter]) -> Dict[str, float]:
    """idf(t) = ln(1 + N / df(t)) over a corpus of term-frequency counters."""
    tf_maps = list(tf_maps)
    df: Counter = Counter()
    for tf in tf_maps:
        df.update(tf.keys())
    n = len(tf_maps) or 1
    return {term: math.log(1 + n / count) for term, count in df.items()}


def tfidf_vector(tf: Counter, idf: Dict[str, float]) -> Dict[str, float]:
    """Weight a term-frequency counter by idf. Unseen terms fall back to idf=1."""
    return {term: freq * idf.get(term, 1.0) for term, freq in tf.items()}


def cosine_similarity(a: Dict[str, float], b: Dict[str, float]) -> float:
    """Cosine similarity between two sparse vectors (dicts). Returns [0, 1]."""
    if not a or not b:
        return 0.0
    small, large = (a, b) if len(a) <= len(b) else (b, a)
    dot = sum(weight * large.get(term, 0.0) for term, weight in small.items())
    if dot == 0:
        return 0.0
    mag_a = math.sqrt(sum(w * w for w in a.values()))
    mag_b = math.sqrt(sum(w * w for w in b.values()))
    return dot / (mag_a * mag_b)


def cosine_dense(a: List[float], b: List[float]) -> float:
    """Cosine similarity between two dense numeric vectors (neural embeddings)."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = mag_a = mag_b = 0.0
    for x, y in zip(a, b):
        dot += x * y
        mag_a += x * x
        mag_b += y * y
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (math.sqrt(mag_a) * math.sqrt(mag_b))
