"""Word-overlap measures that separate copying from rewording."""
from typing import Dict, List, Set, Tuple

from rapidfuzz.distance import Levenshtein

from ..processing.normalize import lexical_tokens


def shingles(tokens: List[str], size: int) -> Set[Tuple[str, ...]]:
    if len(tokens) < size:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i:i + size]) for i in range(len(tokens) - size + 1)}


def containment(query: str, source: str, size: int = 5) -> float:
    """Share of the query's word n-grams found in the source."""
    q, s = lexical_tokens(query), lexical_tokens(source)
    if len(q) < size:
        return 1.0 if q and f" {' '.join(q)} " in f" {' '.join(s)} " else 0.0
    grams = shingles(q, size)
    return len(grams & shingles(s, size)) / len(grams)


def overlap_report(query: str, source: str) -> Dict[str, float]:
    q, s = lexical_tokens(query), lexical_tokens(source)
    union = set(q) | set(s)
    return {"ngram_containment": round(containment(query, source), 2),
            "jaccard": round(len(set(q) & set(s)) / len(union), 2) if union else 0.0,
            "levenshtein_ratio": round(Levenshtein.normalized_similarity(" ".join(q), " ".join(s)), 2)}
